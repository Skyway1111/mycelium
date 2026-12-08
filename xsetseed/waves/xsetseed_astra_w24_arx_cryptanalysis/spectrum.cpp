#include "transforms.hpp"
#include <cmath>
#include <string>

void lowwalsh(int n,bool more=false) {
    Mix m(n);
    for(U out=more?4:1;out<=(more?15:3);++out) {
        int top=m.b+int(std::bit_width(out))-1;
        int size=1<<top;
        std::vector<int32_t> table(size);
        for(int v=0;v<size;++v) {
            U y=K1*U(v)&m.mask, x=K2*(y^(y>>m.b));
            table[v]=1-2*int(parity(out&x));
        }
        walsh(table.data(),size);
        auto best=maximum(table);
        U vmask=(U(1)<<top)|best.mask, raw=(vmask^(vmask<<m.a))&m.mask;
        int check=0;
        for(int v=0;v<size;++v) {
            U u=m.seed(v,1);
            check+=1-2*int(parity(m.f(u)&out)^parity(raw&u));
        }
        assert(check==table[best.mask]);
        std::cout<<"lowwalsh "<<n<<" "<<out<<" "<<size<<" "<<best.value<<" "<<best.count<<" "<<std::hex<<raw<<std::dec<<"\n";
    }
    if(more)return;
    // All nonlinear terms of F_0 are confined to the low b input bits of v.
    size_t size=size_t(1)<<m.b;
    std::vector<uint8_t> anf(size);
    for(size_t v=0;v<size;++v) {
        U y=K1*v; anf[v]=(y^(y>>m.b))&1;
    }
    mobius(anf);
    int degree=1; size_t terms=1; // linear pivot v_b
    for(size_t s=0;s<size;++s) if(anf[s]) {degree=std::max(degree,std::popcount(s)); ++terms;}
    std::cout<<"lowanf "<<n<<" "<<degree<<" "<<terms<<"\n";
}

void nibble_anf(int n){
    Mix m(n);int top=m.b+3;
    size_t length=size_t(1)<<top;
    std::vector<uint8_t> table(length);
    for(size_t v=0;v<length;++v){U y=v*K1&m.mask;table[v]=(K2*(y^(y>>m.b)))&15;}
    mobius(table);
    std::array<std::array<U,16>,64> counts{};
    for(size_t s=0;s<length;++s)++counts[std::popcount(s)][table[s]];
    for(int mask=1;mask<16;++mask){
        U terms=mask>>3;int degree=1;
        for(int d=0;d<=top;++d)for(int key=0;key<16;++key)if(counts[d][key]&&parity(mask&key)){
            degree=std::max(degree,d);terms+=counts[d][key];
        }
        std::cout<<"nibbleanf "<<n<<" "<<mask<<" "<<degree<<" "<<terms<<"\n";
    }
}
void full(int n) {
    Mix m(n); Matrix matrix(n);
    size_t size=size_t(1)<<n;
    std::vector<int32_t> hist(size);
    std::vector<uint32_t> a(size),b(size);
    for(size_t u=0;u<size;++u) {
        Wide q=m.graph(u); U h=matrix(q);
        ++hist[h]; a[u]=q; b[u]=h;
    }
    walsh(hist.data(),size);
    auto best=maximum(hist,1);
    Wide sq=0;
    for(size_t i=1;i<size;++i) sq+=int64_t(hist[i])*hist[i];
    assert(sq<=UINT64_MAX);
    int check=0;
    for(auto h:b) check+=1-2*int(parity(h&best.mask));
    assert(check==hist[best.mask]);
    std::cout<<"rowwalsh "<<n<<" "<<best.value<<" "<<best.count<<" "<<std::hex<<best.mask<<std::dec<<" "<<U(sq)<<"\n";
    for(auto* truth : {&a,&b}) {
        mobius(*truth);
        std::vector<uint32_t> bydegree(n+1);
        std::vector<U> counts(n);
        for(size_t s=0;s<size;++s){
            auto v=(*truth)[s]; bydegree[std::popcount(s)]|=v;
            while(v) {++counts[std::countr_zero(v)];v &= v-1;}
        }
        std::cout<<"degrees "<<n<<" "<<(truth==&a?"F":"H");
        for(int j=0;j<n;++j){
            int d=n;
            while(d>=0 && !(bydegree[d]&(1u<<j)))--d;
            std::cout<<" "<<d;
        }
        std::cout<<"\nterms "<<n<<" "<<(truth==&a?"F":"H");
        for(auto c:counts) std::cout<<" "<<c;
        std::cout<<"\n";
        mobius(*truth);
        for(size_t u=0;u<size;++u) assert((*truth)[u]==(truth==&a?m.f(u):matrix(m.graph(u))));
    }
}
void diagonal(int n) {
    Mix m(n); int size=1<<n;
    std::vector<int32_t> hist(size);
    for(int u=0;u<size;++u)++hist[m.f(u)^m.f((u+G)&m.mask)];
    walsh(hist.data(),size);auto z=maximum(hist,1);
    int check=0;
    for(int u=0;u<size;++u)check+=1-2*int(parity((m.f(u)^m.f((u+G)&m.mask))&z.mask));
    assert(check==hist[z.mask]);
    std::cout<<"diagonal "<<n<<" "<<z.value<<" "<<z.count<<" "<<std::hex<<z.mask<<std::dec<<"\n";
}
void globals(int n,bool pair_only=false) {
    Mix m(n); int size=1<<n;
    std::vector<unsigned> graph(size),perm(size);
    for(int u=0;u<size;++u) {perm[u]=m.f(u); graph[perm[u]]=m.f((u+G)&m.mask);}
    for(auto t:{&perm,&graph}) {
        if(pair_only && t==&perm)continue;
        int best=0,in=0,out=0; long long count=0;
        Wide fourth=0;
        #pragma omp parallel
        {
            std::vector<int32_t> work(size);
            int local=0,li=0,lo=0; long long lc=0;
            Wide e=0;
            #pragma omp for schedule(static)
            for(int beta=1;beta<size;++beta) {
                for(int x=0;x<size;++x) work[x]=1-2*int(parity((*t)[x]&beta));
                walsh(work.data(),size);
                auto z=maximum(work,1);
                if(z.value>local) {local=z.value;li=z.mask;lo=beta;lc=0;}
                if(z.value==local) lc+=z.count;
                for(int v:work){U q=int64_t(v)*v; e+=Wide(q)*q;}
            }
            #pragma omp critical
            {
                if(local>best || (local==best && (!out || lo<out))) {
                    if(local>best) count=0;
                    best=local; in=li; out=lo;
                }
                if(local==best) count+=lc;
                fourth+=e;
            }
        }
        int check=0;
        for(int x=0;x<size;++x)check+=1-2*int(parity(x&in)^parity((*t)[x]&out));
        assert(std::abs(check)==best);
        std::cout<<"global "<<n<<" "<<(t==&perm?"F":"Q")<<" "<<best<<" "<<count<<" "<<std::hex<<in<<" "<<out<<std::dec<<" "<<U(fourth>>64)<<" "<<U(fourth)<<"\n";
    }
}
int main(int argc,char**argv){
    if(argc<3)return 2;
    std::string mode=argv[1];
    for(int i=2;i<argc;++i){int n=std::stoi(argv[i]); if(mode=="low"||mode=="low4")lowwalsh(n,mode=="low4");else if(mode=="diagonal")diagonal(n);else if(mode=="nibbleanf")nibble_anf(n);else if(mode=="full")full(n);else if(mode=="global"||mode=="pair")globals(n,mode=="pair");else return 1;}
}
