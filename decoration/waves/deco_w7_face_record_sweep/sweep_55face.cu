#include "../deco_w1_free_chunk_lattice/lattice.hpp"
#include "../deco_w4_mega_diamond_vein/rng.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

constexpr U target=7641999375205503142ULL, silver=0x6a09e667f3bcc909ULL, gold=0x9e3779b97f4a7c15ULL;
constexpr U m1=0xbf58476d1ce4e5b9ULL, m2=0x94d049bb133111ebULL;
constexpr int radius=1874998, threads=128;
constexpr unsigned slab=1u<<28, cap=1u<<23;
enum Track { Double=1, Triple=2, Buried=4, Fossil=8, Contact=16, FossilFirst=32, WidePair=64, WestSingle=128 };
struct Hit { U world; int cx,cz; unsigned flags; };
struct Candidate { U world; unsigned flags; };
__constant__ U digit[32];
__device__ U finish(U v){ v=(v^(v>>27))*m2;return v^(v>>31); }
__device__ U anchor(U v){return ((v^(v>>30))&~U(511))*m1;}
__device__ U lower(U v){return ((v^(v>>30))&15)*m1;}
__device__ Raw fromState(U a,U b){Raw r(0);r.a=a;r.b=b;return r;}
__device__ bool rarity(const Raw& r){return ((Raw::rot(r.a+r.b,17)+r.a)>>40)<1864136;}
__device__ bool rough(U d,int dx,int dz){
    Raw r(d+60020);if(!rarity(r))return false;
    r.next();int x=dx+int(r.bits(4)),z=dz+int(r.bits(4));
    if(x< -8 || x>13 || z<3 || z>21)return false;
    int y=-144+bounded(r,81);y+=bounded(r,81);
    return y>=-65 && y<=-45;
}
template<bool tiled,bool westOnly>
__global__ void first(U start,unsigned n,U* out,unsigned* used){
    unsigned tid=blockDim.x*blockIdx.x+threadIdx.x;
    constexpr int stride=tiled?32:1;
    unsigned off=tid*stride;
    if(off>=n)return;
    U base=(start+off)*16+((target^silver)&15);
    U hi=(base+gold)&~U(511);
    U a0=0,b0=0,b1=0;
    if constexpr(tiled){
        a0=anchor(base)+lower(base);
        U low=(base+gold)&15;
        b0=anchor(hi)+lower(hi+low);b1=anchor(hi+512)+lower(hi+512+low);
    }
    #pragma unroll 1
    for(int j=0;j<stride;j++){
        U u=base+16*j,w=u^silver;
        Raw r(0);
        if constexpr(tiled){
            unsigned k=(j+unsigned(((base&15)+gold)>>4))&31;
            bool carry=((u+gold)&~U(511))!=hi;
            U h=hi+512*unsigned(carry);
            r=fromState(finish(a0+digit[j^((base>>34)&31)]),finish((carry?b1:b0)+digit[k^((h>>34)&31)]));
        }else r=Raw(w);
        U a=r.odd(),m=w^target;
        bool good=rough((m-16*a)^w,-16,0);
        if constexpr(!westOnly){U b=r.odd();good|=rough((m+16*b)^w,0,16);}
        if(good){unsigned i=atomicAdd(used,1);if(i<cap)out[i]=w;}
    }
}
// Compact western rarity passes within a warp before any position advances.
template<int stride,bool cut=false,bool cache=false> __global__ void compactWest(U start,unsigned n,U* out,unsigned* used){
    __shared__ unsigned short queue[threads*stride];
    __shared__ ulonglong2 states[cache?threads*stride:1];
    unsigned lane=threadIdx.x&31,warp=threadIdx.x/32;
    unsigned off=(blockIdx.x*threads+threadIdx.x)*stride;U base=(start+off)*16+((target^silver)&15);
    constexpr U span=stride*16, mask=span-1;
    U hi=(base+gold)&~mask;
    auto high=[&](U v){return ((v^(v>>30))&~mask)*m1;};
    U a=high(base)+lower(base),b=high(hi)+lower(hi+((base+gold)&15));
    U c=high(hi+span)+lower(hi+span+((base+gold)&15));unsigned passes=0;
    #pragma unroll 4
    for(unsigned j=0;j<stride;j++){
        U u=base+16*j,w=u^silver,h=(u+gold)&~mask;
        unsigned k=((u+gold)>>4)&(stride-1);
        Raw r=fromState(finish(a+digit[j^((base>>34)&(stride-1))]),finish((h==hi?b:c)+digit[k^((h>>34)&(stride-1))]));
        U d=((w^target)-16*r.odd())^w;Raw large(d+60020);
        bool ok=rarity(large);passes|=unsigned(ok)<<j;
        if constexpr(cache)if(ok)states[warp*32*stride+j*32+lane]=make_ulonglong2(large.a,large.b);
    }
    if(off>=n)passes=0;
    unsigned own=__popc(passes),prefix=own;
    for(int d=1;d<32;d*=2){int v=__shfl_up_sync(~0u,prefix,d);if(lane>=d)prefix+=v;}
    unsigned total=__shfl_sync(~0u,prefix,31),pos=prefix-own;
    auto cells=queue+warp*stride*32;
    for(;passes;passes&=passes-1)cells[pos++]=lane*stride+__ffs(passes)-1;
    __syncwarp();
    for(unsigned j=lane;j<total;j+=32){
        U w=(((start+off-lane*stride+cells[j])*16)+((target^silver)&15))^silver;
        Raw large(0);
        if constexpr(cache){
            unsigned slot=cells[j];auto ab=states[warp*32*stride+(slot%stride)*32+slot/stride];
            large.a=ab.x;large.b=ab.y;
        }else{Raw r(w);U d=((w^target)-16*r.odd())^w;large=Raw(d+60020);}
        large.next();auto p=position(large,20);
        bool keep=cut?(p.x>=11 && p.z>=5 && p.y>=-63 && p.y<=-49):(p.x>=8 && p.z>=3 && p.y>=-65 && p.y<=-45);
        if(keep){
            unsigned slot=atomicAdd(used,1);if(slot<cap)out[slot]=w;
        }
    }
}
HD bool inside(Pos p,bool wide){
    return wide?(p.x>=-8 && p.x<=13 && p.z>=3 && p.z<=21 && p.y>=-65 && p.y<=-45):
                (p.x>=-5 && p.x<=10 && p.z>=5 && p.z<=19 && p.y>=-63 && p.y<=-49);
}
HD int distance(Pos p,Pos q){
    int x=abs(p.x-q.x),y=abs(p.y-q.y),z=abs(p.z-q.z);
    return x>y?(x>z?x:z):(y>z?y:z);
}
HD unsigned tracks(U w,bool extra=false){
    Raw r(w);U a=r.odd(),b=r.odd(),m=w^target;
    U seeds[]={(m-16*a)^w,(m+16*b)^w,(m-16*a+16*b)^w};
    int dx[]={-16,0,-16},dz[]={0,16,16};
    Pos large[3];unsigned tight=0,wide=0;
    for(int j=0;j<3;j++){
        Raw l(seeds[j]+salt(20));if(!gate(l,20))continue;
        auto p=position(l,20);p.x+=dx[j];p.z+=dz[j];large[j]=p;
        if(inside(p,true))wide|=1<<j;
        if(inside(p,false))tight|=1<<j;
    }
    unsigned flags=((tight&(tight-1))?Double:0)|(wide==7?Triple:0);
    if(extra){
        if((tight&1) && large[0].x>=-3 && large[0].z>=7 && large[0].y>=-62 && large[0].y<=-54)flags|=Contact;
        for(int j=0;j<3;j++)for(int k=j+1;k<3;k++)
            if((wide&(1u<<j)) && (wide&(1u<<k)) && distance(large[j],large[k])<=7)flags|=WidePair;
    }
    if(!(tight&3))return flags;
    for(int j=0;j<3;j++){
        Raw f(seeds[j]+salt(1));
        if(gate(f,1)){
            auto p=position(f,1);p.x+=dx[j];p.z+=dz[j];
            if(p.x>=-7 && p.x<=14 && p.z>=1 && p.z<=21 && p.y<=-27)flags|=Fossil;
        }
        if(flags&Buried)continue;
        Raw b(seeds[j]+salt(21));
        for(int k=0;k<4;k++){
            auto p=position(b,21);p.x+=dx[j];p.z+=dz[j];
            for(int l=0;l<3;l++)if((tight&(1u<<l)) && distance(p,large[l])<=4 && inside(p,true))flags|=Buried;
            if(flags&Buried || k==3)break;
            b.next();bounded(b,3);bounded(b,3);
            for(int t=0;t<16;t++)b.next();
        }
    }
    return flags;
}
__global__ void rarityPairs(U start,unsigned n,U* worlds,unsigned* used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U w=(((start+i)*16)+((target^silver)&15))^silver,m=w^target;
    Raw world(w);U a=world.odd(),b=world.odd(),x=m-16*a,z=m+16*b;
    Raw west((x^w)+60020),south((z^w)+60020);
    bool W=rarity(west),S=rarity(south);if(!(W||S))return;
    if(!(W&&S)){Raw sw(((x+16*b)^w)+60020);if(!rarity(sw))return;}
    unsigned k=atomicAdd(used,1);if(k<cap)worlds[k]=w;
}
HD bool fossilSite(U d,int dx,int dz){
    Raw r(d+salt(1));if(!gate(r,1))return false;
    auto p=position(r,1);int rot=bounded(r,4),idx=bounded(r,8),bury=bounded(r,10);
    constexpr int widths[]={3,5,7,9,6,7,5,4},lengths[]={13,13,13,13,7,5,5,4};
    int w=rot%2?lengths[idx]:widths[idx],z=rot%2?widths[idx]:lengths[idx];
    int low=p.y-15-bury;if(low> -51)return false;
    int x0=dx+p.x-w/2,z0=dz+p.z-z/2;
    return x0<=10 && x0+w-1>=1 && z0<=14 && z0+z-1>=5;
}
HD bool hasFossilSite(U w){
    Raw r(w);U a=r.odd(),b=r.odd(),m=w^target;
    return fossilSite((m-16*a)^w,-16,0) || fossilSite((m+16*b)^w,0,16) || fossilSite((m-16*a+16*b)^w,-16,16);
}
__global__ void fossilSearch(U start,unsigned n,U* out,unsigned* used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U w=(((start+i)*16)+((target^silver)&15))^silver;
    if(hasFossilSite(w)){unsigned k=atomicAdd(used,1);if(k<cap)out[k]=w;}
}
__global__ void refine(const U* worlds,const unsigned* used,Candidate* out,unsigned* count,int variant){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<min(*used,cap);i+=blockDim.x*gridDim.x){
        U w=worlds[i];unsigned f=tracks(w,variant>0);
        if(variant==2)f=(f&(Double|Triple|WidePair))?f:0;
        if(variant==3)f|=FossilFirst;
        if(f){unsigned j=atomicAdd(count,1);if(j<cap)out[j]={w,f};}
    }
}
__global__ void locate(const Candidate* c,const unsigned* size,Hit* hits,unsigned* count){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<min(*size,cap);i+=blockDim.x*gridDim.x){
        auto [w,flags]=c[i];auto ab=lattice::Coefficients::for_seed(w);
        auto q=lattice::Query::prepare(ab,radius);
        for(auto p:q.enumerate((target^w)>>4,radius)){
            unsigned j=atomicAdd(count,1);if(j<cap)hits[j]={w,int(p.x),int(p.z),flags};
        }
    }
}
__global__ void locateWest(const U* worlds,const unsigned* size,Hit* hits,unsigned* count,bool every){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<min(*size,cap);i+=blockDim.x*gridDim.x){
        U w=worlds[i];auto ab=lattice::Coefficients::for_seed(w);
        auto q=lattice::Query::prepare(ab,radius);
        for(auto p:q.enumerate((target^w)>>4,radius)){
            unsigned f=tracks(w,true)|(every?WestSingle:0);if(!f)continue;
            unsigned j=atomicAdd(count,1);if(j<cap)hits[j]={w,int(p.x),int(p.z),f};
        }
    }
}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>T* alloc(size_t n){T* p;check(cudaMalloc(&p,n*sizeof(T)));return p;}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    U start=strtoull(argv[1],nullptr,0),count=strtoull(argv[2],nullptr,0);
    if(!count || (start|count)%32 || start>=lattice::modulus || count>lattice::modulus-start)return 2;
    std::string mode=argv[3];if(mode!="tile" && mode!="linear" && mode!="west" && mode!="warp" && mode!="warp8" && mode!="contact" && mode!="pair" && mode!="fossil" && mode!="post" && mode!="cache" && mode!="allwest" && mode!="audit")return 2;
    U deltas[32];for(int j=0;j<32;j++)deltas[j]=16*j*m1;
    check(cudaMemcpyToSymbol(digit,deltas,sizeof(deltas)));
    auto worlds=alloc<U>(cap);auto candidates=alloc<Candidate>(cap);auto hits=alloc<Hit>(cap);auto used=alloc<unsigned>(3);
    bool post=mode=="post" || mode=="cache" || mode=="allwest";
    int variant=(mode=="contact" || post)?1:mode=="pair"?2:mode=="fossil"?3:0;
    U scanned=0,warm=0,qualified=0,realized=0;std::vector<Hit> host;
    bool profile=std::getenv("PROFILE")!=nullptr;cudaEvent_t events[4];double ms[3]={};
    if(profile)for(auto& e:events)check(cudaEventCreate(&e));
    auto t=std::chrono::steady_clock::now();
    while(scanned<count){
        unsigned n=std::min<U>(variant==2?slab/2:slab,count-scanned),c[3];U base=start+scanned;
        check(cudaMemset(used,0,12));unsigned tiledBlocks=(n+threads*32-1)/(threads*32);
        if(profile)check(cudaEventRecord(events[0]));
        if(mode=="tile" || mode=="audit")first<true,false><<<tiledBlocks,threads>>>(base,n,worlds,used);
        else if(mode=="post" || mode=="allwest")compactWest<32,true><<<tiledBlocks,threads>>>(base,n,worlds,used);
        else if(mode=="cache")compactWest<8,true,true><<<(n+8*threads-1)/(8*threads),threads>>>(base,n,worlds,used);
        else if(mode=="pair")rarityPairs<<<(n+threads-1)/threads,threads>>>(base,n,worlds,used);
        else if(mode=="fossil")fossilSearch<<<(n+threads-1)/threads,threads>>>(base,n,worlds,used);
        else if(mode=="contact" || mode=="warp")compactWest<32><<<tiledBlocks,threads>>>(base,n,worlds,used);
        else if(mode=="warp8")compactWest<8><<<(n+8*threads-1)/(8*threads),threads>>>(base,n,worlds,used);
        else if(mode=="west")first<true,true><<<tiledBlocks,threads>>>(base,n,worlds,used);
        else first<false,false><<<(n+threads-1)/threads,threads>>>(base,n,worlds,used);
        if(profile)check(cudaEventRecord(events[1]));
        if(!post)refine<<<2048,128>>>(worlds,used,candidates,used+1,variant);
        if(profile)check(cudaEventRecord(events[2]));
        if(post)locateWest<<<2048,128>>>(worlds,used,hits,used+2,mode=="allwest");
        else locate<<<512,128>>>(candidates,used+1,hits,used+2);
        if(profile)check(cudaEventRecord(events[3]));
        check(cudaMemcpy(c,used,12,cudaMemcpyDeviceToHost));
        if(profile)for(int i=0;i<3;i++){float t;check(cudaEventElapsedTime(&t,events[i],events[i+1]));ms[i]+=t;}
        if(*std::max_element(c,c+3)>cap)throw std::runtime_error("queue overflow");
        if(mode=="audit"){
            std::vector<Candidate> found(c[1]);check(cudaMemcpy(found.data(),candidates,c[1]*sizeof(Candidate),cudaMemcpyDeviceToHost));
            std::sort(found.begin(),found.end(),[](auto a,auto b){return a.world<b.world;});
            std::vector<Candidate> ref;
            for(U j=0;j<n;j++){U w=((base+j)*16+((target^silver)&15))^silver;unsigned f=tracks(w);if(f)ref.push_back({w,f});}
            std::sort(ref.begin(),ref.end(),[](auto a,auto b){return a.world<b.world;});
            if(found.size()!=ref.size())throw std::runtime_error("candidate count mismatch");
            for(unsigned j=0;j<ref.size();j++)if(found[j].world!=ref[j].world || found[j].flags!=ref[j].flags)throw std::runtime_error("candidate mismatch");
        }
        if(c[2]){
            host.resize(c[2]);check(cudaMemcpy(host.data(),hits,c[2]*sizeof(Hit),cudaMemcpyDeviceToHost));
            for(auto h:host){
                if(lattice::Coefficients::for_seed(h.world).forward(h.world,h.cx,h.cz)!=target || (tracks(h.world,variant>0)|(mode=="allwest"?WestSingle:0)|(variant==3 && hasFossilSite(h.world)?FossilFirst:0))!=h.flags)throw std::runtime_error("forward/flags mismatch");
                printf("%ld\t%d\t%d\t%u\n",int64_t(h.world),h.cx,h.cz,h.flags);
            }
        }
        scanned+=n;warm+=c[0];qualified+=post?c[0]:c[1];realized+=c[2];
    }
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    fprintf(stderr,"%s\t%lu\t%lu\t%lu\t%lu\t%lu\t%.6f\t%.6f\n",mode.c_str(),start,count,warm,qualified,realized,sec,count/sec/1e9);
    if(profile)fprintf(stderr,"first_ms=%.3f refine_ms=%.3f locate_ms=%.3f\n",ms[0],ms[1],ms[2]);
    return ferror(stdout);
}
