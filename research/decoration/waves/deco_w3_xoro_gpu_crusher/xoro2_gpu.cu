#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using Word = unsigned long long;
constexpr unsigned threads = 128;
#define CUDA(call) do { auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(status)); std::exit(1); } } while(0)

template<int lane> struct Query {
    Word base;
    template<int bit> __device__ __forceinline__ unsigned bit_value() const {
        if constexpr (bit < lane || bit >= lane+5) return -unsigned((base >> bit) & 1);
        else if constexpr (bit == lane) return 0xaaaaaaaa;
        else if constexpr (bit == lane+1) return 0xcccccccc;
        else if constexpr (bit == lane+2) return 0xf0f0f0f0;
        else if constexpr (bit == lane+3) return 0xff00ff00;
        else return 0xffff0000;
    }
    template<int n> __device__ __forceinline__ unsigned bit() const {return bit_value<n>();}
};

#include "gpu.inc"

template<int lane,class F> struct CachedQuery : Query<lane> {
    const F* features;
    template<int i> __device__ __forceinline__ unsigned feature() const {
        return -unsigned((features->word[i/32]>>(i%32))&1);
    }
};

__global__ void prepare_features(const unsigned* keys,unsigned count,Features* features) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid<count) {
        unsigned key=keys[tid];
        Features f=summarize(Query<64>{key});
        f.live=deep36(Query<31>{key},~0u);
        features[tid]=f;
    }
}

template<typename T> struct Queue {
    T* keys = nullptr;
    unsigned* size = nullptr;
    unsigned capacity = 0;

    void reserve(unsigned n) {
        if (keys) CUDA(cudaFree(keys));
        capacity=n;
        CUDA(cudaMalloc(&keys,sizeof(T)*n));
        if (!size) CUDA(cudaMalloc(&size,sizeof(unsigned)));
    }
    void clear() const { CUDA(cudaMemset(size,0,sizeof(unsigned))); }
    unsigned count() const {
        unsigned n;
        CUDA(cudaMemcpy(&n,size,sizeof(n),cudaMemcpyDeviceToHost));
        return n;
    }
    void release() { CUDA(cudaFree(keys)); CUDA(cudaFree(size)); }

    template<int offset> __device__ void append(T base,unsigned mask) const {
        // All lanes call this, including inactive tail lanes.
        const unsigned lane=threadIdx.x & 31;
        const unsigned total=__reduce_add_sync(0xffffffff,__popc(mask));
        if (!total) return;
        unsigned end=__popc(mask);
        #pragma unroll
        for (int d=1;d<32;d*=2) {
            unsigned other=__shfl_up_sync(0xffffffff,end,d);
            if (lane>=d) end+=other;
        }
        unsigned start=lane==0?atomicAdd(size,total):0;
        start=__shfl_sync(0xffffffff,start,0);
        unsigned index=start+end-__popc(mask);
        while (mask) {
            if (index<capacity) keys[index]=base|(T(__ffs(mask)-1)<<offset);
            mask &= mask-1;
            ++index;
        }
    }
};

__global__ void prefix24(unsigned begin, unsigned groups, Queue<unsigned> output) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned base=tid+begin;
    unsigned live=tid<groups ? prune24(Query<19>{base},~0u) : 0;
    output.append<19>(base,live);
}
struct Pack { unsigned base,live; };
__global__ void prefix31(const unsigned* keys,unsigned count,Queue<Pack> output) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned base=0,live=0;
    if (tid/4<count) {
        base=keys[tid/4]|((tid%4)<<24);
        live=prune31(Query<26>{base},~0u);
        if(live) live=deep31(Query<26>{base},live);
    }
    unsigned mask=__ballot_sync(0xffffffff,live!=0);
    if(!mask) return;
    unsigned lane=threadIdx.x&31;
    unsigned start=lane==0?atomicAdd(output.size,unsigned(__popc(mask))):0;
    start=__shfl_sync(0xffffffff,start,0);
    unsigned index=start+__popc(mask&((1u<<lane)-1));
    if(live && index<output.capacity)output.keys[index]={base,live};
}
__global__ void finish31(const Pack* packs,unsigned count,Queue<unsigned> output) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    Pack p=tid<count?packs[tid]:Pack{0,0};
    unsigned live=p.live?strong31(Query<26>{p.base},p.live):0;
    output.append<26>(p.base,live);
}
__global__ void suffix(const unsigned* keys,unsigned count,const Features* features,Queue<Word> output,Word* totals) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned key=tid<count?keys[tid]:0;
    unsigned mask=tid<count?features[tid].live:0;
    unsigned size=__popc(mask),end=size;
    const unsigned lane=threadIdx.x%32;
    #pragma unroll
    for(int delta=1;delta<32;delta*=2) {
        unsigned prev=__shfl_up_sync(0xffffffff,end,delta);
        if(lane>=delta) end+=prev;
    }
    const unsigned total=__shfl_sync(0xffffffff,end,31);
    if(!total) return;
    __shared__ unsigned short children[threads*32];
    auto* work=children+1024*(threadIdx.x/32);
    unsigned pos=end-size;
    while(mask) {
        work[pos++]=lane*32+__ffs(mask)-1;
        mask&=mask-1;
    }
    __syncwarp();
    unsigned visited=0;
    for(unsigned offset=0;offset<total;offset+=32) {
        unsigned i=offset+lane;
        unsigned id=i<total?work[i]:0;
        Word base=__shfl_sync(0xffffffff,key,id/32)|(Word(id%32)<<31);
        CachedQuery<36,Features> q{{base},features+(tid&~31u)+id/32};
        unsigned live=i<total?prune40(q,~0u):0;
        visited+=__popc(live);
        if(live) live=prune41(q,live);
        output.append<36>(base,live);
    }
    unsigned reached=__reduce_add_sync(0xffffffff,visited);
    if(!lane){atomicAdd(totals,Word(total));atomicAdd(totals+1,Word(reached));}
}

using State = std::array<Word,2>;
struct Hit { Word lo,hi,transcript; };
__device__ Word rotate(Word x,int n){return (x<<n)|(x>>(64-n));}
__global__ void prepare_cold(const Word* keys,unsigned count,ColdFeatures* summaries){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)summaries[i]=summarize_cold(Query<64>{keys[i]});
}
__global__ void verify(const Word* keys,unsigned count,const ColdFeatures* summaries,Word first,Word second,Queue<Hit> hit) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    Word s[2]={};
    recover(CachedQuery<64,ColdFeatures>{{keys[i]},summaries+i},s);
    Word lo=s[0],hi=rotate(first-lo,47)-lo,t=lo^hi;
    Word l=rotate(lo,49)^t^(t<<21), h=rotate(t,28);
    if (rotate(l+h,17)+l==second) {
        unsigned at=atomicAdd(hit.size,1u);
        if(at<hit.capacity) hit.keys[at]={lo,hi,keys[i]};
    }
}

template<class T,class F> unsigned fill(Queue<T>& q,F launch){
    for(;;) {
        q.clear(); launch(); CUDA(cudaGetLastError());
        unsigned n=q.count();
        if (n<=q.capacity) return n;
        q.reserve(n);
    }
}
unsigned blocks(Word n){ return (n+threads-1)/threads; }

Word number(const char* s) {
    char* end;
    errno=0;
    Word value=std::strtoull(s,&end,0);
    if (!*s || *s=='-' || *end || errno==ERANGE) throw std::runtime_error("invalid numeric input");
    return value;
}

bool canonical(const Hit& hit){
    Word raw[6]={hit.lo,hit.hi};
    Word lo=hit.lo,hi=hit.hi;
    for(int k=0;k<2;++k) {
        Word sum=lo+hi,r=std::rotl(sum,17),out=r+lo,t=lo^hi;
        raw[2+2*k]=(lo&hi)|((lo|hi)&~sum);
        raw[3+2*k]=(lo&r)|((lo|r)&~out);
        lo=std::rotl(lo,49)^t^(t<<21);hi=std::rotl(t,28);
    }
    Word p=0;
    for(int i=0;i<41;++i) {
        unsigned parity=0;
        for(int j=0;j<6;++j) parity^=std::popcount(raw[j]&coordinates[i][j]);
        p|=Word(parity&1)<<i;
    }
    return p==hit.transcript;
}

template<class Kernel> void resources(const char* name,Kernel fn,int max_threads){
    cudaFuncAttributes attr;
    int blocks;
    CUDA(cudaFuncGetAttributes(&attr,fn));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,threads,0));
    std::printf("%s registers %d local_bytes %zu shared_bytes %zu blocks_per_sm %d occupancy %.2f%%\n",
                name,attr.numRegs,attr.localSizeBytes,attr.sharedSizeBytes,blocks,
                100.0*blocks*threads/max_threads);
}

int main(int argc,char** argv) try {
    if(argc==2 && !std::strcmp(argv[1],"--info")){
        cudaDeviceProp p;
        CUDA(cudaGetDeviceProperties(&p,0));
        std::printf("%s sm_%d%d SMs %d threads_per_sm %d threads_per_block %u\n",
                    p.name,p.major,p.minor,p.multiProcessorCount,p.maxThreadsPerMultiProcessor,threads);
        resources("prefix24",prefix24,p.maxThreadsPerMultiProcessor);
        resources("prefix31",prefix31,p.maxThreadsPerMultiProcessor);
        resources("finish31",finish31,p.maxThreadsPerMultiProcessor);
        resources("prepare_features",prepare_features,p.maxThreadsPerMultiProcessor);
        resources("suffix",suffix,p.maxThreadsPerMultiProcessor);
        resources("prepare_cold",prepare_cold,p.maxThreadsPerMultiProcessor);
        resources("verify",verify,p.maxThreadsPerMultiProcessor);
        return 0;
    }
    if(argc!=3 && argc!=5) throw std::runtime_error("usage: xoro2_gpu output0 output1 [begin19 count19]");
    Word first=number(argv[1]),second=number(argv[2]);
    Word begin=argc==5?number(argv[3]):0, groups=argc==5?number(argv[4]):(1<<19);
    if(begin>=(1<<19)||!groups||groups>(1<<19)-begin) throw std::runtime_error("invalid prefix range");
    unsigned obs[std::size(observation_masks)];
    for (size_t i=0;i<std::size(obs);++i) {
        auto& m=observation_masks[i];
        obs[i]=-unsigned((std::popcount(first&m[0])^std::popcount(second&m[1]))&1);
    }
    CUDA(cudaMemcpyToSymbol(observed,obs,sizeof(obs)));
    Queue<unsigned> p24,p31;
    Queue<Pack> packs; packs.reserve(1u<<21);
    Queue<Word> tail;
    Queue<Hit> hits; hits.reserve(128);
    p24.reserve(1u<<20); p31.reserve(1u<<24); tail.reserve(1u<<22);
    Features* features;
    CUDA(cudaMalloc(&features,(1u<<20)*sizeof(Features)));
    ColdFeatures* cold;
    constexpr unsigned cold_chunk=1<<18;
    CUDA(cudaMalloc(&cold,cold_chunk*sizeof(ColdFeatures)));
    Word* visited41;
    CUDA(cudaMalloc(&visited41,2*sizeof(Word)));
    Word total24=0,total31=0,total36=0,total41=0,total_tail=0;
    std::vector<State> result;
    using Clock=std::chrono::steady_clock;
    std::array<double,4> elapsed{};
    auto prev=Clock::now();
    auto stamp=[&](int j){auto now=Clock::now();elapsed[j]+=std::chrono::duration<double>(now-prev).count();prev=now;};
    constexpr unsigned batch=1<<16;
    for (Word at=begin; at<begin+groups; at+=batch) {
        unsigned n=std::min<Word>(batch,begin+groups-at);
        unsigned c24=fill(p24,[&]{prefix24<<<blocks(n),threads>>>(at,n,p24);});
        stamp(0); total24+=c24;
        if (!c24) continue;
        unsigned np=fill(packs,[&]{prefix31<<<blocks(Word(c24)*4),threads>>>(p24.keys,c24,packs);});
        if(!np)continue;
        unsigned c31=fill(p31,[&]{finish31<<<blocks(np),threads>>>(packs.keys,np,p31);});
        stamp(1); total31+=c31;
        if(!c31) continue;
        unsigned offset=0;
        while(offset<c31) {
            // A parent contributes at most 1024 leaf transcripts. Bound each
            // launch so its 32-bit queue counter stays exact even on retries.
            unsigned parents=std::min(1u<<20,c31-offset),ct;
            for(;;) {
                CUDA(cudaMemset(visited41,0,2*sizeof(Word)));
                tail.clear();
                prepare_features<<<blocks(parents),threads>>>(p31.keys+offset,parents,features);
                suffix<<<blocks(parents),threads>>>(p31.keys+offset,parents,features,tail,visited41);
                CUDA(cudaGetLastError());
                ct=tail.count();
                if(ct<=tail.capacity)break;
                if(ct>(1u<<23))parents/=2;
                else tail.reserve(ct);
            }
            offset+=parents;
            Word v[2];
            CUDA(cudaMemcpy(v,visited41,sizeof(v),cudaMemcpyDeviceToHost));
            total36+=v[0]; total41+=v[1]; total_tail+=ct;
            stamp(2);
            if(!ct)continue;
            for(unsigned j=0;j<ct;j+=cold_chunk) {
                unsigned n=std::min(cold_chunk,ct-j);
                prepare_cold<<<blocks(n),threads>>>(tail.keys+j,n,cold);
                unsigned nh=fill(hits,[&]{verify<<<blocks(n),threads>>>(tail.keys+j,n,cold,first,second,hits);});
                std::vector<Hit> h(nh);
                if(nh) CUDA(cudaMemcpy(h.data(),hits.keys,nh*sizeof(Hit),cudaMemcpyDeviceToHost));
                for(auto s:h) if(canonical(s)) result.push_back({s.lo,s.hi});
            }
            stamp(3);
        }
    }
    p24.release();p31.release();packs.release();tail.release();hits.release();CUDA(cudaFree(visited41));CUDA(cudaFree(features));CUDA(cudaFree(cold));
    std::printf("phase_seconds %.6f %.6f %.6f %.6f\n",elapsed[0],elapsed[1],elapsed[2],elapsed[3]);
    std::sort(result.begin(),result.end());
    result.erase(std::unique(result.begin(),result.end()),result.end());
    for (auto s:result) std::printf("%016llx %016llx\n",s[0],s[1]);
    std::printf("live24 %llu live31 %llu live36 %llu candidates %llu\n",total24,total31,total36,total_tail);
    std::printf("counts");
    for(int d=0;d<=41;d++) {
        Word nodes=0;
        if(d<19) nodes=((begin+groups-1)>>(19-d))-(begin>>(19-d))+1;
        else if(d<=24) nodes=groups<<(d-19);
        else if(d<=31) nodes=total24<<(d-24);
        else if(d<=36) nodes=total31<<(d-31);
        else if(d<=40) nodes=total36<<(d-36);
        else nodes=total41;
        std::printf(" %llu",nodes);
    }
    std::puts("");
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
