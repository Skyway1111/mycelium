#include "kernel.cuh"
#include "registers.cuh"
#include "wave.cuh"
#include "extra.cuh"
#include "grouped.cuh"
#include "collect.cuh"
#include "shared.cuh"
#include "high.cuh"
#include "wrapped.cuh"
#include "quick.cuh"
#include "cache.cuh"
#include "stream.cuh"
#include "stream_fast.cuh"
#include "matrix.hpp"
#include "phase_bins.cuh"
#include "build/tuned.cuh"
#include "filters.cuh"
#include "torus_gpu.cuh"
#include <iostream>
#include <memory>
#include <sstream>

struct Layout { Basis basis{}; int inner=0; bool generic=false; };
Layout layout(const Basis& src,int dim,int k){
    auto kernel=[&](bool hi){
        Pivots p;std::vector<U> v;
        for(int j=0;j<dim&&int(v.size())<k;j++){
            U t=1ull<<j;
            if(!p.insert((hi?src[j].h:src[j].l)&mask(64-k),t))v.push_back(t);
        }
        // Choose the varying low cross bit as the last axis of a shore.
        auto word=[&](U t){auto x=at(src,t);return hi?x.h:x.l;};
        int free=v.size();
        for(int bit=0;bit<std::max(1,k-6);bit++){
            auto pick=std::find_if(v.begin(),v.begin()+free,[&](U t){return (word(t)>>(64-k+bit))&1;});
            if(pick==v.begin()+free)continue;
            std::iter_swap(pick,v.begin()+--free);
            for(int i=0;i<free;i++)if((word(v[i])>>(64-k+bit))&1)v[i]^=v[free];
        }
        return v;
    };
    auto p=kernel(true),q=kernel(false);
    Layout r;Pivots set;int n=0;
    auto add=[&](U t){U c=0;if(set.insert(t,c))r.basis[n++]=at(src,t);};
    for(auto t:p)add(t);for(auto t:q)add(t);
    if(n!=2*k)return {src,8,true};
    r.inner=n;for(int i=0;i<dim;i++)add(1ull<<i);
    if(n!=dim)throw std::runtime_error("section basis");
    return r;
}
struct Case {Basis section{};Pair origin{};U plant{},other{};bool planted{},multi{};};
Case fixture(U seed,int bits,std::string family){
    Model m(64);auto b=random_matrix(64,seed);U u=randword(seed);U h=m.f(u+G),l=m.f(u);
    bool multi=family=="multi";
    U other=m.u(h^1ull)-G;
    if(multi){
        Pivots test;U d=0;
        b.col[0]=l^m.f(other);if(!test.insert(b.col[0],d))throw std::runtime_error("collision basis");
        for(int j=1;j<64;j++){while(!test.insert(b.col[j],d))b.col[j]=randword(seed);}
    }
    Basis orig{};
    if(family=="singular"){
        auto a=random_matrix(64,seed);
        for(int j=0;j<64;j++)orig[j]={j>=2?a.col[j]:0,j==2||j==3?0:b.col[j]};
    }else if(family=="same"){for(int j=0;j<64;j++)orig[j]={1ull<<j,1ull<<j};}
    else if(family=="left"){for(int j=0;j<64;j++)orig[j]={1ull<<j,0};}
    else if(family=="regular"||family=="empty"||multi){for(int j=0;j<64;j++)orig[j]={1ull<<j,b.col[j]};}
    else throw std::runtime_error("unknown geometry");
    Split macro(64,8,orig);
    auto section=macro.shared?orig:macro.axes;
    Pair org=Pair{h,l}^at(section,randword(seed)&mask(bits));
    if(family=="empty")org=org^section[bits];
    return {section,org,u,other,family!="empty",multi};
}
std::vector<U> brute(const Case& c,int bits){
    Model m(64);std::vector<U> v;
    #pragma omp parallel for schedule(static)
    for(U page=0;page<(1ull<<(bits-10));page++){
        Pair p=c.origin^at(c.section,page<<10);
        for(unsigned j=0;j<1024;j++){
            U u=m.u(p.h)-G;
            if(m.f(u)==p.l){
                #pragma omp critical
                v.push_back(u);
            }
            if(j<1023)p=p^c.section[std::countr_zero(j+1)];
        }
    }
    std::sort(v.begin(),v.end());return v;
}
struct Method{std::string name;int k;};
Method parse(const std::string& n){
    if(n.starts_with("C6")||n=="P6635"||n=="R6"||n=="R6b16")return {n,6};
    if(n.starts_with("J7")||n.starts_with("T7")||n.starts_with("M7")||n.starts_with("S7")||n=="R7"||n=="R7b16"||n=="R7n4"||n=="R7lift1"||n=="B7d256"||n=="B7d512")return {n,7};
    if(n.starts_with("J8")||n.starts_with("T8")||n.starts_with("M8")||n=="B8d256"||n=="B8d512")return {n,8};
    throw std::runtime_error("unknown method "+n);
}
struct Device {
    Method m;Layout chart;Tables* t;Pair* delta=nullptr;U* maskTable=nullptr;Output* out;Tables host{};int sm,grid,block,regs,spill;bool configured=false;
    Device(Method method,const Case& c,int bits):m(method),chart(layout(c.section,bits,m.k)){
        const int k=m.k,inner=chart.inner,n=chart.generic?256:(1<<k);
        for(int i=0;i<n;i++){host.p[i]=at(chart.basis,i);if(!chart.generic)host.q[i]=at(chart.basis,U(i)<<k);}
        for(int j=0;j<8;j++)for(int i=1;i<256;i++){
            int b=inner+8*j+std::countr_zero(unsigned(i));
            host.outer[j][i]=host.outer[j][i&(i-1)]^(b<bits?chart.basis[b]:Pair{});
        }
        CK(cudaMalloc(&t,sizeof(host)));CK(cudaMemcpy(t,&host,sizeof(host),cudaMemcpyHostToDevice));CK(cudaMalloc(&out,sizeof(Output)));
        bool usesDelta=m.name[0]!='B'&&m.name[0]!='T'&&m.name[0]!='J'&&
            m.name!="S7split"&&m.name!="S7mixsep"&&m.name!="S7padsep"&&m.name!="M7split"&&m.name!="M8split";
        if(!chart.generic&&usesDelta){
            std::vector<Pair> d(n*n);
            for(int j=0;j<n;j++)for(int i=0;i<n;i++)d[j*n+i]=host.p[i]^host.q[j];
            CK(cudaMalloc(&delta,d.size()*sizeof(Pair)));CK(cudaMemcpy(delta,d.data(),d.size()*sizeof(Pair),cudaMemcpyHostToDevice));
        }
        if(!chart.generic&&m.name[0]=='J'){
            std::ifstream in("build/lookup-"+std::to_string(k)+"-"+m.name.back()+".bin",std::ios::binary);
            std::vector<U> words(64*64*64);size_t bytes=words.size()*sizeof(U);
            if(!in.read(reinterpret_cast<char*>(words.data()),bytes)||in.peek()!=EOF)throw std::runtime_error("torus table");
            CK(cudaMalloc(&maskTable,bytes));CK(cudaMemcpy(maskTable,words.data(),bytes,cudaMemcpyHostToDevice));
        }
        cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));sm=prop.multiProcessorCount;
        grid=sm*48;block=256;
    }
    ~Device(){if(maskTable)CK(cudaFree(maskTable));if(delta)CK(cudaFree(delta));CK(cudaFree(t));CK(cudaFree(out));}
    void reset(){CK(cudaMemcpyToSymbol(localBase,host.outer[0],64*sizeof(Pair)));CK(cudaMemset(out,0,sizeof(Output)));}
    void run(Pair org,U tiles){
        auto record=[&](auto kernel){if(configured)return;cudaFuncAttributes a;CK(cudaFuncGetAttributes(&a,kernel));regs=a.numRegs;spill=a.localSizeBytes;};
        #define RUNREG(K,N,B,L,O) {auto fun=registerTile<K,N,B,L,O>;record(fun);fun<<<grid,block,block*8>>>(t,delta,org,tiles,out);}
        #define RUNBIN(K,D) {auto fun=binaryTile<K,D>;record(fun);int bytes=4*(D/32)*(1<<K)*4;if(!configured)CK(cudaFuncSetAttribute(fun,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));fun<<<grid,128,bytes>>>(t,org,tiles,out);}
        if(chart.generic){record(genericKernel);genericKernel<<<grid,block>>>(t,org,tiles,out);}
        else if(m.name=="P6635"){auto fun=streamFastOptKernel<3,1,256,4>;record(fun);fun<<<grid,block,block*8>>>(t,delta,org,tiles,out);}
        #define RUNC6(T,C) {auto fun=tunedP6<T,C>;record(fun);fun<<<grid,block,block*8>>>(t,delta,org,tiles,out);}
        else if(m.name=="C6mixed")RUNC6(1,0)
        else if(m.name=="C6small")RUNC6(2,0)
        else if(m.name=="C6half")RUNC6(3,0)
        else if(m.name=="C6cold")RUNC6(1,1)
        else if(m.name=="R6")RUNREG(6,3,32,false,4)
        else if(m.name=="R6b16")RUNREG(6,3,16,false,4)
        #define RUNSH(N,S,R,G) {auto fun=sharedTile7<N,S,R,G>;record(fun);fun<<<grid,128*G>>>(t,delta,org,tiles,out);}
        #define TUNESH(S,B,C,V) {auto fun=sharedTile7<3,S,true,1,B,C,V>;record(fun);fun<<<grid,128>>>(t,delta,org,tiles,out);}
        else if(m.name=="S7soa")TUNESH(2,32,0,0)
        else if(m.name=="S7c2")TUNESH(2,32,2,0)
        else if(m.name=="S7c3")TUNESH(2,32,3,0)
        else if(m.name=="S7split")TUNESH(2,32,0,1)
        else if(m.name=="S7cold")TUNESH(2,32,0,2)
        else if(m.name=="S7b64")TUNESH(2,64,0,0)
        else if(m.name=="S7b64c2")TUNESH(2,64,2,0)
        else if(m.name=="S7b64c3")TUNESH(2,64,3,0)
        else if(m.name=="S7mix")TUNESH(6,30,0,0)
        else if(m.name=="S7mixc2")TUNESH(6,30,2,0)
        else if(m.name=="S7mixsep")TUNESH(6,30,0,1)
        else if(m.name=="S7padsep")TUNESH(6,32,0,1)
        else if(m.name=="S7")RUNSH(3,4,true,1)
        else if(m.name=="S7pad")RUNSH(3,6,true,1)
        else if(m.name=="S7g2")RUNSH(3,4,true,2)
        else if(m.name=="S7flat")RUNSH(3,4,false,1)
        else if(m.name=="S7n4")RUNSH(4,4,true,1)
        #define RUNMAC(K,S,R) {auto fun=macroTile<K,S,R>;record(fun);fun<<<grid,(1<<K)>>>(t,delta,org,tiles,out);}
        else if(m.name=="M7")RUNMAC(7,false,true)
        else if(m.name=="M7split")RUNMAC(7,true,true)
        else if(m.name=="M8")RUNMAC(8,false,true)
        else if(m.name=="M8split")RUNMAC(8,true,true)
        else if(m.name=="R7")RUNREG(7,3,32,true,3)
        else if(m.name=="R7b16")RUNREG(7,3,16,true,3)
        else if(m.name=="R7n4")RUNREG(7,4,32,true,3)
        else if(m.name=="R7lift1")RUNREG(7,3,32,false,3)
        #define STRICT(K,D,C) {auto fun=binaryTile<K,D,true,C>;record(fun);int bytes=2*(D/32)*(1<<K)*4;if(!configured)CK(cudaFuncSetAttribute(fun,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));fun<<<grid,128,bytes>>>(t,org,tiles,out);}
        else if(m.name=="T7d256")STRICT(7,256,false)
        else if(m.name=="T7d512")STRICT(7,512,false)
        else if(m.name=="T8d256")STRICT(8,256,false)
        else if(m.name=="T8d512")STRICT(8,512,false)
        else if(m.name=="T7d256c")STRICT(7,256,true)
        else if(m.name=="T7d512c")STRICT(7,512,true)
        else if(m.name=="T8d256c")STRICT(8,256,true)
        else if(m.name=="T8d512c")STRICT(8,512,true)
        #define JOINT(K,E) {auto fun=spatialTile<K,E>;record(fun);fun<<<grid,128>>>(t,maskTable,org,tiles,out);}
        else if(m.name=="J7e3")JOINT(7,3)
        else if(m.name=="J7e4")JOINT(7,4)
        else if(m.name=="J8e3")JOINT(8,3)
        else if(m.name=="J8e4")JOINT(8,4)
        else if(m.name=="B7d256")RUNBIN(7,256)
        else if(m.name=="B7d512")RUNBIN(7,512)
        else if(m.name=="B8d256")RUNBIN(8,256)
        else if(m.name=="B8d512")RUNBIN(8,512)
        else throw std::runtime_error("launch");
        CK(cudaGetLastError());configured=true;
    }
};
int stress(char**argv){
    auto m=parse(argv[2]);U seed=std::stoull(argv[3]);auto c=fixture(seed,20,"regular");Device dev(m,c,20);
    if(dev.chart.generic)throw std::runtime_error("stress wants a regular chart");
    int k=m.k,p=64-k,n=1<<k,groups=1<<std::max(0,k-6);Model model(64);
    for(int dense=0;dense<2;dense++){
        for(int i=0;i<n;i++){
            unsigned low=i/64;
            dev.host.p[i].h=dense?0:U((randword(seed)&~(groups-1ull))|low)<<p;
            dev.host.q[i].l=dense?0:U((randword(seed)&~(groups-1ull))|low)<<p;
        }
        for(int i=0;i<n;i++){
            int j=(i*57+31)&(n-1);U u=dense?123:randword(seed);
            dev.host.p[i].l=model.f(u)^dev.host.q[j].l;
            dev.host.q[j].h=model.f(u+G)^dev.host.p[i].h;
        }
        std::vector<Pair> delta(n*n);std::vector<U> reference;
        for(int j=0;j<n;j++)for(int i=0;i<n;i++){
            auto v=delta[j*n+i]=dev.host.p[i]^dev.host.q[j];U u=model.u(v.h)-G;
            if(model.f(u)==v.l)reference.push_back(u);
        }
        CK(cudaMemcpy(dev.t,&dev.host,sizeof(dev.host),cudaMemcpyHostToDevice));
        if(dev.delta)CK(cudaMemcpy(dev.delta,delta.data(),delta.size()*sizeof(Pair),cudaMemcpyHostToDevice));
        dev.reset();dev.run({},1);Output o;CK(cudaMemcpy(&o,dev.out,sizeof(o),cudaMemcpyDeviceToHost));
        if(o.count!=reference.size())throw std::runtime_error("stress hit count "+m.name);
        if(dense){if(!std::all_of(o.seeds,o.seeds+256,[](U x){return x==123;}))throw std::runtime_error("overflow sample");}
        else{std::sort(reference.begin(),reference.end());std::sort(o.seeds,o.seeds+o.count);
             if(!std::equal(reference.begin(),reference.end(),o.seeds))throw std::runtime_error("stress set");}
        printf("%s,%s,%d,%zu,%llu\n",m.name.c_str(),argv[3],dense,reference.size(),o.count);
    }return 0;
}
int scanFile(char**argv){
    Method method=parse(argv[2]);std::ifstream input(argv[3]);std::array<Row,64> rows;
    bool minecraft=std::string(argv[1])=="--minecraft";
    for(auto& row:rows){
        if(!(input>>std::hex>>row.l>>row.h>>row.rhs)||row.rhs<0||row.rhs>1)throw std::runtime_error("invalid matrix row");
        if(minecraft){row.l^=row.l<<31;row.h^=row.h<<31;}
    }
    std::string tail;if(input>>tail)throw std::runtime_error("extra row");
    U first=std::stoull(argv[4],nullptr,0);int bits=std::stoi(argv[5]);
    if(bits<0||bits>64||(first&mask(bits)))throw std::runtime_error("unaligned section");
    auto g=solve(rows);Split macro(64,8,g.axes);Case c;c.section=macro.shared?g.axes:macro.axes;Model f(64);
    auto emit=[&](U u){
        U l=f.f(u),h=f.f(u+G);
        for(auto& r:rows)if(((std::popcount(l&r.l)^std::popcount(h&r.h))&1)!=r.rhs)throw std::runtime_error("row check");
        if(minecraft)printf("%lld\n",std::bit_cast<long long>(u^0x6a09e667f3bcc909ull));else printf("%016llx\n",u);
    };
    // A layout depends only on dimension; every aligned block of that dimension reuses it.
    std::array<std::unique_ptr<Device>,41> engines;
    auto visit=[&](auto&& self,U start,int dim)->void{
        Pair origin=g.base^at(c.section,start);
        if(dim<16){
            Pair v=origin;U n=1ull<<dim;
            for(U j=0;j<n;j++){
                U u=f.u(v.l);if(f.f(u+G)==v.h)emit(u);
                if(j+1<n)v=v^c.section[std::countr_zero(j+1)];
            }return;
        }
        auto& dev=engines[dim];if(!dev)dev=std::make_unique<Device>(method,c,dim);
        dev->reset();dev->run(origin,1ull<<(dim-dev->chart.inner));Output out;
        CK(cudaMemcpy(&out,dev->out,sizeof(out),cudaMemcpyDeviceToHost));
        if(out.count>256){self(self,start,dim-1);self(self,start+(1ull<<(dim-1)),dim-1);}
        else for(U i=0;i<out.count;i++)emit(out.seeds[i]);
    };
    int chunk=std::min(bits,40);using Big=unsigned __int128;
    for(Big i=0;i<(Big(1)<<bits);i+=Big(1)<<chunk){visit(visit,first+U(i),chunk);fflush(stdout);}
    return 0;
}
int main(int argc,char**argv)try{
    if(argc==4&&std::string(argv[1])=="--stress")return stress(argv);
    if(argc==6&&(std::string(argv[1])=="--scan"||std::string(argv[1])=="--minecraft"))return scanFile(argv);
    if(argc!=7)throw std::runtime_error("comma-separated-methods section-bits seed family verify reps");
    std::istringstream names(argv[1]);int bits=std::stoi(argv[2]),reps=std::stoi(argv[6]);U seed=std::stoull(argv[3]);
    if(bits<16||bits>58||reps<1)throw std::runtime_error("invalid section");
    auto c=fixture(seed,bits,argv[4]);bool check=std::stoi(argv[5]);
    auto oracle=check?brute(c,bits):std::vector<U>{};
    std::vector<std::unique_ptr<Device>> methods;std::string s;
    while(std::getline(names,s,','))methods.emplace_back(std::make_unique<Device>(parse(s),c,bits));
    cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
    for(auto& d:methods){d->reset();d->run(c.origin,std::min(1ull<<15,1ull<<(bits-d->chart.inner)));CK(cudaDeviceSynchronize());}
    std::vector<U> reference;
    for(int rep=0;rep<reps;rep++){
        for(int j=0;j<methods.size();j++){
            int ix=rep%2?int(methods.size())-1-j:j;auto& d=*methods[ix];d.reset();
            CK(cudaEventRecord(a));d.run(c.origin,1ull<<(bits-d.chart.inner));CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));
            float ms;CK(cudaEventElapsedTime(&ms,a,b));Output out;CK(cudaMemcpy(&out,d.out,sizeof(out),cudaMemcpyDeviceToHost));
            if(out.count>256)throw std::runtime_error("output overflow on bounded experiment");
            std::vector<U> hits(out.seeds,out.seeds+out.count);std::sort(hits.begin(),hits.end());
            if(check&&oracle!=hits)throw std::runtime_error("CPU mismatch "+d.m.name);
            if(c.planted&&!std::binary_search(hits.begin(),hits.end(),c.plant))throw std::runtime_error("lost planted seed "+d.m.name);
            if(c.multi&&!std::binary_search(hits.begin(),hits.end(),c.other))throw std::runtime_error("lost second seed "+d.m.name);
            if(!rep&&!j)reference=hits;
            if(reference!=hits)throw std::runtime_error("changed section results");
            printf("%s,%d,%llu,%s,%d,%d,%d,%d,%d,%d,%zu,%.7f,%.6f,%llu\n",d.m.name.c_str(),bits,seed,argv[4],int(check),rep,int(d.chart.generic),d.regs,d.spill,ix,hits.size(),ms,std::ldexp(1.,bits)/(ms*1e9),out.leaves);fflush(stdout);
        }
    }
    CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
