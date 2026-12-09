#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include "screen.cuh"
constexpr U silver=0x6a09e667f3bcc909ULL,gold=0x9e3779b97f4a7c15ULL;
constexpr U m1=0xbf58476d1ce4e5b9ULL,m2=0x94d049bb133111ebULL;
constexpr int stride=32,threads=128,tile=threads*stride,feature=FOSSIL?1:20;
constexpr unsigned slab=1u<<29, hotCap=1u<<19, warmCap=slab/128;
__constant__ U digit[stride];
__device__ U finishMix(U v){v=(v^(v>>27))*m2;return v^(v>>31);}
__device__ U anchor(U base){return ((base^(base>>30))&~U(31))*m1;}

__device__ __forceinline__ unsigned rarityMask(U base){
    U hi=(base+gold)&~U(31),a=anchor(base),b=anchor(hi),c=anchor(hi+32);
    unsigned mask=0;
    #pragma unroll
    for(int j=0;j<32;j++){
        constexpr unsigned carry=gold&31;
        const U h=j+carry<32?hi:hi+32;
        U lo=finishMix(a+digit[j^((base>>30)&31)]);
        U high=finishMix((j+carry<32?b:c)+digit[((j+carry)&31)^((h>>30)&31)]);
        U out=Raw::rot(lo+high,17)+lo;
        mask|=unsigned((out>>40)<(FOSSIL?262144u:1864136u))<<j;
    }
    return mask;
}
// Each lane covers 32 contiguous u values. G's low five bits split the translated group in two.
__global__ void rarity(U start,unsigned n,unsigned short* offsets,unsigned short* sizes){
    unsigned tid=threadIdx.x,off=blockIdx.x*tile+tid*stride;
    unsigned mask=rarityMask(start+off);
    if(off>=n)mask=0;
    unsigned prefix=__popc(mask),own=prefix,lane=tid&31;
    for(int delta=1;delta<32;delta*=2){int t=__shfl_up_sync(~0u,prefix,delta);if(lane>=delta)prefix+=t;}
    __shared__ unsigned ends[threads/32];
    if(lane==31)ends[tid/32]=prefix;
    __syncthreads();
    unsigned pos=prefix-own;
    for(int w=0;w<int(tid/32);w++)pos+=ends[w];
    if(tid==threads-1)sizes[blockIdx.x]=pos+own;
    for(;mask;mask&=mask-1)offsets[blockIdx.x*tile+pos++]=tid*stride+__ffs(mask)-1;
}
struct Warm {unsigned offset,position;};
__device__ int reserve(bool keep,unsigned* size){
    unsigned mask=__ballot_sync(__activemask(),keep);
    if(!keep)return -1;
    unsigned lane=threadIdx.x&31,leader=__ffs(mask)-1,first=0;
    if(lane==leader)first=atomicAdd(size,__popc(mask));
    return __shfl_sync(mask,first,leader)+__popc(mask&((1u<<lane)-1));
}
__global__ void centers(U start,const unsigned short* offsets,const unsigned short* sizes,Warm* warm,unsigned* used,bool broad){
    unsigned count=sizes[blockIdx.x];
    for(unsigned j=threadIdx.x;j<count;j+=blockDim.x){
        unsigned off=blockIdx.x*tile+offsets[blockIdx.x*tile+j];
        U d=((start+off)^silver)-salt(feature);Pos p{};
        int slot=reserve(nearStart(d,p,broad),used);
        if(unsigned(slot)<warmCap)warm[slot]={off,unsigned(p.x+16*p.z+256*(p.y+64))};
    }
}
__global__ void fusedCenters(U start,unsigned n,Warm* warm,unsigned* used,bool broad){
    unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
    unsigned tileBase=blockIdx.x*tile,off=tileBase+tid*stride;
    unsigned mask=rarityMask(start+off);
    if(off>=n)mask=0;
    unsigned prefix=__popc(mask),own=prefix;
    for(int delta=1;delta<32;delta*=2){int t=__shfl_up_sync(~0u,prefix,delta);if(lane>=delta)prefix+=t;}
    unsigned count=__shfl_sync(~0u,prefix,31);
    __shared__ unsigned short offsets[tile];
    auto slots=offsets+warp*32*stride;
    unsigned pos=prefix-own;
    for(;mask;mask&=mask-1)slots[pos++]=tid*stride+__ffs(mask)-1;
    __syncwarp();
    for(unsigned j=lane;j<count;j+=32){
        unsigned offset=tileBase+slots[j];U d=((start+offset)^silver)-salt(feature);
        Pos p{};int slot=reserve(nearStart(d,p,broad),used);
        if(unsigned(slot)<warmCap)warm[slot]={offset,unsigned(p.x+16*p.z+256*(p.y+64))};
    }
}
// Compact a second time after the triangular-height draw, before mixing the buried and medium streams.
__global__ void pureCenters(U start,unsigned n,Warm* warm,unsigned* used,bool broad){
    unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
    unsigned tileBase=blockIdx.x*tile,off=tileBase+tid*stride;
    unsigned mask=rarityMask(start+off);
    if(off>=n)mask=0;
    unsigned prefix=__popc(mask),own=prefix;
    for(int delta=1;delta<32;delta*=2){int t=__shfl_up_sync(~0u,prefix,delta);if(lane>=delta)prefix+=t;}
    unsigned count=__shfl_sync(~0u,prefix,31);
    constexpr unsigned capacityPerWarp=256;
    if(count>capacityPerWarp){
        for(;mask;mask&=mask-1){
            unsigned offset=off+__ffs(mask)-1;U d=((start+offset)^silver)-salt(20);Pos p{};
            int slot=reserve(nearStart(d,p,broad),used);
            if(unsigned(slot)<warmCap)warm[slot]={offset,unsigned(p.x+16*p.z+256*(p.y+64))};
        }
        return;
    }
    __shared__ unsigned queue[threads/32*capacityPerWarp];
    auto slots=queue+warp*capacityPerWarp;
    unsigned pos=prefix-own;
    for(;mask;mask&=mask-1)slots[pos++]=tid*stride+__ffs(mask)-1;
    __syncwarp();
    unsigned compact=0;
    for(unsigned batch=0;batch<count;batch+=32){
        unsigned j=batch+lane,src=0,packed=0;bool keep=false;
        if(j<count){
            src=slots[j];U d=((start+tileBase+src)^silver)-salt(20);
            Raw r(d+salt(20));r.next();auto p=position(r,20);
            keep=p.y>=-58 && p.y<=-38;
            packed=p.x+16*p.z+256*(p.y+64);
        }
        unsigned good=__ballot_sync(~0u,keep);
        if(keep)slots[compact+__popc(good&((1u<<lane)-1))]=src+(packed<<12);
        compact+=__popc(good);
    }
    __syncwarp();
    for(unsigned j=lane;j<compact;j+=32){
        unsigned entry=slots[j],offset=tileBase+(entry&4095),packed=entry>>12;
        U d=((start+offset)^silver)-salt(20);
        Pos p{int(packed&15),int(packed>>8)-64,int((packed>>4)&15)};
        Raw b(d+salt(21)),m(d+salt(19));bool keep=dist(position(b,21),p)<=6 || dist(position(m,19),p)<=6;
        int slot=reserve(keep,used);if(unsigned(slot)<warmCap)warm[slot]={offset,packed};
    }
}
template<bool broad> __global__ void shortlist(U start,const Warm* warm,unsigned* used,U* hot){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<min(used[0],warmCap);i+=gridDim.x*blockDim.x){
        auto w=warm[i];U d=((start+w.offset)^silver)-salt(feature);
        Pos p{int(w.position&15),int(w.position>>8)-64,int((w.position>>4)&15)};
        int slot=reserve(refine<broad>(d,p).pass,used+1);
        if(unsigned(slot)<hotCap)hot[slot]=d;
    }
}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>T* allocate(size_t n){T* p;check(cudaMalloc(&p,sizeof(T)*n));return p;}
__global__ void inspect(U d,Stats* info,bool broad){
    Pos p;if(!nearStart(d,p,broad)){*info={};return;}
    *info=broad?refine<true,true>(d,p):refine<false,true>(d,p);
}
__global__ void auditTiles(const U* inputs,unsigned* masks,unsigned n){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)masks[i]=rarityMask(inputs[i]);
}
int main(int argc,char**argv){
    if(argc<3 || argc>4){fprintf(stderr,"usage: miner ALIGNED_U_START COUNT [broad|focused] | audit DECORATION [broad|focused] | audit-tiles COUNT\n");return 2;}
    bool broad=argc==3 || std::string(argv[3])=="broad";
    if(!broad && std::string(argv[3])!="focused")return 2;
    U deltas[32];for(unsigned j=0;j<32;j++)deltas[j]=m1*j;
    check(cudaMemcpyToSymbol(digit,deltas,sizeof(deltas)));
    if(std::string(argv[1])=="audit-tiles"){
        unsigned n=strtoul(argv[2],nullptr,0);if(!n || n>(1u<<20))return 2;
        std::vector<U> inputs(n);std::vector<unsigned> masks(n);
        for(unsigned i=0;i<n;i++){
            U v=Raw::mix(i);
            switch(i&3){
                case 0:v=(v&~((1ULL<<30)-1))+int(i%7-3)*32;break;
                case 1:v=(v&~((1ULL<<30)-1))-gold+int(i%7-3)*32;break;
                case 2:if(i<32)v=~U(i)*32;break;
            }
            inputs[i]=v&~U(31);
        }
        auto a=allocate<U>(n);auto b=allocate<unsigned>(n);
        check(cudaMemcpy(a,inputs.data(),n*8,cudaMemcpyHostToDevice));
        auditTiles<<<(n+127)/128,128>>>(a,b,n);
        check(cudaMemcpy(masks.data(),b,n*4,cudaMemcpyDeviceToHost));
        U hits=0;
        for(unsigned i=0;i<n;i++)for(int j=0;j<32;j++){
            Raw ref((inputs[i]+j)^silver);bool pass=gate(ref,feature);
            if(pass!=bool((masks[i]>>j)&1))throw std::runtime_error("scalar gate mismatch");
            hits+=pass;
        }
        printf("feature=%d scalar_seeds=%lu gate_hits=%lu mismatches=0\n",feature,U(n)*32,hits);return 0;
    }
    if(std::string(argv[1])=="audit"){
        U d=strtoull(argv[2],nullptr,0),base=((d+salt(feature))^silver)&~U(31);
        auto sizes=allocate<unsigned short>(1),off=allocate<unsigned short>(tile);
        rarity<<<1,threads>>>(base,32,off,sizes);
        unsigned short count;check(cudaMemcpy(&count,sizes,2,cudaMemcpyDeviceToHost));
        std::vector<unsigned short> passes(count);check(cudaMemcpy(passes.data(),off,count*2,cudaMemcpyDeviceToHost));
        for(unsigned j=0;j<32;j++){Raw r(((base+j)^silver));if(gate(r,feature)!=(std::find(passes.begin(),passes.end(),j)!=passes.end()))throw std::runtime_error("rarity tile mismatch");}
        auto result=allocate<Stats>(1);inspect<<<1,1>>>(d,result,broad);Stats s;check(cudaMemcpy(&s,result,sizeof(s),cudaMemcpyDeviceToHost));
        Raw r(d+salt(feature));bool g=gate(r,feature);printf("%ld\t%d\t%d\t%d\t%d\t%d\t%d\n",int64_t(d),g,s.buried,s.medium,s.small,s.overlay,s.pass);
        return 0;
    }
    U start=strtoull(argv[1],nullptr,0),count=strtoull(argv[2],nullptr,0);
    if((start|count)&31 || !count || count-1>~start)return 2;
    bool split=std::getenv("SPLIT_GATE"),profile=std::getenv("PROFILE_KERNELS");
    auto offsets=split?allocate<unsigned short>(slab):nullptr,sizes=split?allocate<unsigned short>(slab/tile):nullptr;
    cudaEvent_t e[4]{};float ms[3]{};
    if(profile)for(auto& event:e)check(cudaEventCreate(&event));
    auto warm=allocate<Warm>(warmCap);auto hot=allocate<U>(hotCap);auto used=allocate<unsigned>(2);
    std::vector<U> host(hotCap);U total=0,refined=0;auto t=std::chrono::steady_clock::now();
    for(U base=0;base<count;){
        unsigned n=std::min<U>(slab,count-base),blocks=(n+tile-1)/tile,c[2];
        check(cudaMemset(used,0,8));
        if(profile)check(cudaEventRecord(e[0]));
        if(split){
            rarity<<<blocks,threads>>>(start+base,n,offsets,sizes);
            if(profile)check(cudaEventRecord(e[1]));
            centers<<<blocks,128>>>(start+base,offsets,sizes,warm,used,broad);
        }else{
            if(profile)check(cudaEventRecord(e[1]));
            if(!FOSSIL && !std::getenv("SINGLE_COMPACTION"))pureCenters<<<blocks,threads>>>(start+base,n,warm,used,broad);
            else fusedCenters<<<blocks,threads>>>(start+base,n,warm,used,broad);
        }
        if(profile)check(cudaEventRecord(e[2]));
        if(broad)shortlist<true><<<1024,128>>>(start+base,warm,used,hot);
        else shortlist<false><<<1024,128>>>(start+base,warm,used,hot);
        if(profile)check(cudaEventRecord(e[3]));
        check(cudaMemcpy(c,used,8,cudaMemcpyDeviceToHost));
        if(c[0]>warmCap || c[1]>hotCap)throw std::runtime_error("survivor overflow");
        if(c[1]){check(cudaMemcpy(host.data(),hot,c[1]*8,cudaMemcpyDeviceToHost));if(fwrite(host.data(),8,c[1],stdout)!=c[1])return 1;}
        if(profile)for(int k=0;k<3;k++){float t;check(cudaEventElapsedTime(&t,e[k],e[k+1]));ms[k]+=t;}
        base+=n;total+=c[1];refined+=c[0];
    }
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    if(profile)fprintf(stderr,"rarity_ms=%.3f centers_ms=%.3f shortlist_ms=%.3f\n",ms[0],ms[1],ms[2]);
    fprintf(stderr,"start=%lu seeds=%lu refined=%lu candidates=%lu seconds=%.6f billion_per_second=%.6f\n",start,count,refined,total,seconds,count/seconds/1e9);
}
