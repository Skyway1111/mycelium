#pragma once
#include "matrix.hpp"

// Cut-7 (128x128) 2-bit-lifted 30/30/32 SMEM-bitmap kernel (S7smem)
// and GPU one-sided projection kernel for rank-deficient halves.
template<int K,int F,int N,int LIFT> struct LiftedPhase {
    static constexpr unsigned q=fastFreq<K,F,N>();
    static constexpr U unit=1ull<<(64-K);
    static constexpr unsigned r=unsigned(radius(K,q)>>(32+LIFT-K))+q+3;
    static constexpr unsigned off=unsigned((q*center)>>(32+LIFT-K));
    static constexpr unsigned maskL=(1u<<LIFT)-1u;
    static constexpr unsigned coefficient(int shift){
        return unsigned((((U(q)*I1<<(64-K-shift))+(unit>>1))>>(64-K))&maskL);
    }
    static constexpr unsigned a=coefficient(0),b=coefficient(27),c=coefficient(54);
    static constexpr unsigned parity=(a&1)|((b&1)<<1)|((c&1)<<2);
};

template<int F,int N,int stride,int B0,int B1,int B2>
__device__ __forceinline__ void writeTwoMaps7(Second l,unsigned *buf,unsigned pg){
    using P=LiftedPhase<7,F,N,2>;
    constexpr int bins=(F==0?B0:(F==1?B1:B2));
    constexpr unsigned span=(U(P::r)*2*bins+0xffffffffull)>>32;
    unsigned lane=threadIdx.x&31;
    unsigned tag=l.value*P::q+((P::a*l.d0+P::b*l.d1+P::c*l.d2)<<30);
    unsigned idx=(bins==32)?(tag>>27):__umulhi(tag,unsigned(bins));
    unsigned p=prefix<5>(idx&31);
    unsigned prior=(bins==32)?((lane-1-span)&31):(lane<=span?lane+bins-1-span:lane-1-span);
    unsigned m=p^__shfl_sync(~0u,p,prior)^unsigned(-int(lane<=span));
    unsigned f=__ballot_sync(~0u,__popc(l.s&P::parity)&1);
    constexpr unsigned half=bins/2;
    unsigned anti=__shfl_sync(~0u,m,(bins==32)?(lane^16):(lane>=half?lane-half:lane+half));
    buf[((F*2+0)*32+lane)*stride+pg]=m;
    buf[((F*2+1)*32+lane)*stride+pg]=m^((m^anti)&f);
    if constexpr(F+1<N)writeTwoMaps7<F+1,N,stride,B0,B1,B2>(l,buf,pg);
}

template<int F,int N,int stride,int B0,int B1,int B2>
__device__ __forceinline__ void readTwoMaps7(Second h,const unsigned* buf,unsigned pc,unsigned (&v)[4]){
    using P=LiftedPhase<7,F,N,2>;
    constexpr int bins=(F==0?B0:(F==1?B1:B2));
    constexpr unsigned half=bins/2;
    unsigned tag=h.value*P::q+((P::a*h.d0+P::b*h.d1+P::c*h.d2)<<30);
    unsigned t=tag-P::off+P::r;
    unsigned b=(bins==32)?(t>>27):__umulhi(t,unsigned(bins));
    unsigned flip=__popc(h.s&P::parity)&1;
    unsigned alt=(bins==32)?(b^(pc*flip*16)):((pc&flip)?(b>=half?b-half:b+half):b);
    const unsigned *p=buf+(F*2+h.cross)*32*stride;
    uint2 a=*(const uint2*)(p+b*stride);
    uint2 c=*(const uint2*)(p+alt*stride+2);
    if constexpr(!F){v[0]=a.x;v[1]=a.y;v[2]=c.x;v[3]=c.y;}
    else{v[0]&=a.x;v[1]&=a.y;v[2]&=c.x;v[3]&=c.y;}
    if constexpr(F+1<N)readTwoMaps7<F+1,N,stride,B0,B1,B2>(h,buf,pc,v);
}

// Record-setting RTX 5080 kernel: S7smem (9.41 T/s paired 2^40, 22.7 days, 63 regs, 0 spills).
template<int B0=30,int B1=30,int B2=32,int stride=6,int batchB=64,int occ=6>
__global__ __launch_bounds__(128,occ) void cut7SmemKernel(
    const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
    __shared__ __align__(16) unsigned bm[3*2*32*stride];
    __shared__ unsigned queues[4][64];
    __shared__ Pair sp[128],sq[128];
    unsigned row=threadIdx.x,lane=row&31;
    Pair p=tab->p[row],q=tab->q[row];
    sp[row]=p;sq[row]=q;
    __syncthreads();
    unsigned pc=(sp[64].h>>57)&1;
    auto queue=queues[row>>5];
    for(U begin=U(blockIdx.x)*batchB;begin<tiles;begin+=U(gridDim.x)*batchB){
        Pair batch=start(tab,begin,org);
        unsigned filled=0,head=0,n=min(U(batchB),tiles-begin);
        auto check=[&](unsigned id){
            Pair base=join(batch,localBase[id>>14]);
            Pair v=join(join(base,sp[id&127]),sq[(id>>7)&127]);
            verify(v.h,v.l,out);
        };
        for(unsigned ix=0;ix<n;ix++){
            Pair base=join(batch,localBase[ix]);
            writeTwoMaps7<0,3,stride,B0,B1,B2>(secondCoord<7>(base.l^p.l,p.h),bm,row>>5);
            auto h=secondCoord<7>(base.h^q.h,q.l);
            __syncthreads();
            unsigned v[4];readTwoMaps7<0,3,stride,B0,B1,B2>(h,bm,pc,v);
            unsigned a=v[0]|v[1],b=v[2]|v[3],low=v[1]|v[3];
            unsigned dup=(a&b)|(v[0]&v[1])|(v[2]&v[3]),bits=(a|b)^dup;
            unsigned origin=(ix<<14)|(row<<7);
            if(__any_sync(~0u,dup)){
                #pragma unroll
                for(int j=0;j<4;j++)for(unsigned z=v[j]&dup;z;z&=z-1)check(origin|(j<<5)|(__ffs(z)-1));
            }
            for(unsigned live;(live=__ballot_sync(~0u,bits));){
                if(bits){unsigned bit=bits&-bits;queue[(head+filled+__popc(live&((1u<<lane)-1)))&63]=
                    origin|(__ffs(bits)-1)|(unsigned(bool(bit&low))<<5)|(unsigned(bool(bit&b))<<6);bits^=bit;}
                filled+=__popc(live);__syncwarp();
                if(filled>=32){check(queue[(head+lane)&63]);filled-=32;head^=32;__syncwarp();}
            }
            __syncthreads();
        }
        if(lane<filled)check(queue[(head+lane)&63]);__syncwarp();
        __syncthreads();
    }
}

// Build a cut-7 chart inside any dim-dimensional fiber basis (dim <= 64).
// Eliminates cross-bit (64-k) onto axis 6 on each shore for exact 2-bit lift.
struct CutLayout {
    Basis basis{};
    int inner=0;
    bool regular=false;
};

inline CutLayout buildCutLayout(const std::vector<Pair>& src,int k){
    int dim=int(src.size());
    if(dim<2*k||dim>64)return {};
    auto atVec=[&](U bits){
        Pair r{};
        while(bits){r=r^src[std::countr_zero(bits)];bits&=bits-1;}
        return r;
    };
    auto kernel=[&](bool hi){
        Pivots p;std::vector<U> v;
        for(int j=0;j<dim&&int(v.size())<k;j++){
            U t=1ull<<j;
            if(!p.insert((hi?src[j].h:src[j].l)&mask(64-k),t))v.push_back(t);
        }
        auto word=[&](U t){auto x=atVec(t);return hi?x.h:x.l;};
        int free=int(v.size());
        for(int bit=0;bit<std::max(1,k-6);bit++){
            auto pick=std::find_if(v.begin(),v.begin()+free,[&](U t){return (word(t)>>(64-k+bit))&1;});
            if(pick==v.begin()+free)continue;
            std::iter_swap(pick,v.begin()+--free);
            for(int i=0;i<free;i++)if((word(v[i])>>(64-k+bit))&1)v[i]^=v[free];
        }
        return v;
    };
    auto p=kernel(true),q=kernel(false);
    CutLayout r{};Pivots set;int n=0;
    auto add=[&](U t){U c=0;if(set.insert(t,c))r.basis[n++]=atVec(t);};
    for(auto t:p)add(t);
    for(auto t:q)add(t);
    if(n!=2*k)return r;
    r.inner=n;r.regular=true;
    for(int i=0;i<dim;i++)add(1ull<<i);
    return r;
}

// Fast GPU one-sided projection solver for rank-deficient halves (exact 2^r probes).
struct ProjTables {
    U outer[8][256];
    U inner[256];
    U rowL[128],rowH[128];
    int rowRhs[128];
    int numRows;
};

__device__ __forceinline__ U fwdMix(U u){
    U v=(u^(u>>30))*K1;
    return (v^(v>>27))*K2;
}

template<bool useRight>
__global__ void projKernel(const ProjTables* __restrict__ pt,U base,U blocks,Output* out){
    int nrows=pt->numRows;
    for(U blk=U(blockIdx.x)*blockDim.x+threadIdx.x;blk<blocks;blk+=U(gridDim.x)*blockDim.x){
        U cur=base;
        #pragma unroll
        for(int j=0;j<7;j++)cur^=pt->outer[j][(blk>>(8*j))&255];
        #pragma unroll 4
        for(int i=0;i<256;i++){
            U x=cur^pt->inner[i];
            U u,l,h;
            if constexpr(useRight){
                h=x;u=undo(mid(h)*I1)-G;l=fwdMix(u);
            }else{
                l=x;u=undo(mid(l)*I1);h=fwdMix(u+G);
            }
            bool ok=true;
            for(int r=0;r<nrows;r++){
                if(((__popcll(l&pt->rowL[r])^__popcll(h&pt->rowH[r]))&1)!=pt->rowRhs[r]){ok=false;break;}
            }
            if(ok){
                U idx=atomicAdd(&out->count,1ull);
                if(idx<256)out->seeds[idx]=u;
            }
        }
    }
}
