#include "common.hpp"
#include <cuda_runtime.h>
#include <string>
#include <fstream>
#include <chrono>
#include <omp.h>
#define CK(x) do{auto err=(x);if(err!=cudaSuccess){fprintf(stderr,"%s at %d\n",cudaGetErrorString(err),__LINE__);exit(2);}}while(0)
constexpr U bound=(25781699552ull+23610424336ull)/2;
constexpr U center=G+(25781699552ull-23610424336ull)/2;
struct Output{U count,seeds[256],leaves;};
struct Tables{Pair outer[8][256];Pair p[256],q[256];};
__constant__ Pair axesDev[64];
__device__ __forceinline__ U mid(U x){U z=x*I2;return z^(z>>27)^(z>>54);}
__device__ __forceinline__ U undo(U x){return x^(x>>30)^(x>>60);}
__device__ __forceinline__ void verify(U h,U l,Output* out){
 U yh=mid(h),yl=mid(l);
 if(unsigned(((yh-yl)*I1-(center-bound))>>32)>unsigned((2*bound)>>32))return;
 U u=undo(yl*I1);
 if(undo(yh*I1)==u+G){U i=atomicAdd(&out->count,1ull);if(i<256)out->seeds[i]=u;}
}
__device__ __forceinline__ Pair join(Pair a,Pair b){return {a.h^b.h,a.l^b.l};}
__device__ __forceinline__ Pair start(const Tables* tab,U tile,Pair base){
 #pragma unroll
 for(int j=0;j<7;j++){base=join(base,tab->outer[j][(tile>>(8*j))&255]);}
 return base;
}
template<int K> __device__ __forceinline__ unsigned coord(U x){
 constexpr U top=~0ull<<(64-K);
 return unsigned(((mid(x)&~(top|(top>>27)|(top>>54)))*I1)>>(32-K));
}
constexpr U radius(int k,U q){
 U m=~0ull>>k,r=q*bound;
 for(int j:{27,54}){U a=(q*I1<<(64-k-j))&m;r+=((1ull<<k)-1)*std::min(a,(-a)&m);}
 return r;
}
template<int K,int F,int N> constexpr unsigned freq(){
 
 if constexpr(F==0)return 15289;
 if constexpr(F==1)return 304715;
 if constexpr(F==2)return K==5?911594:(K==6&&N==4?317453:926883);
 return K==5?1838477:(K==6?1838477:274137);
}
template<int K,int F,int N> struct Phase32{
 static constexpr unsigned q=freq<K,F,N>();
 static constexpr unsigned r=unsigned(radius(K,q)>>(32-K))+q+3;
 static constexpr unsigned off=unsigned((U(q)*center)>>(32-K));
};
// In lane b compute the cumulative bit mask for bins zero through b.
template<int B> __device__ __forceinline__ unsigned prefix(unsigned bin){
 unsigned lane=threadIdx.x&31,mask=~0u;
 #pragma unroll
 for(int b=0;b<B;b++){unsigned plane=__ballot_sync(~0u,!(bin&(1u<<b)));
 unsigned side=0u-((lane>>b)&1u);
 asm("lop3.b32 %0,%1,%2,%3,0xe8;":"=r"(mask):"r"(mask),"r"(plane),"r"(side));}
 return mask;
}
template<int K,int F,int N,int B> __device__ __forceinline__ unsigned query(unsigned h,unsigned mask){
 using P=Phase32<K,F,N>;unsigned t=h*P::q-P::off;
 unsigned lo=((t-P::r)>>(32-B))-1u,hi=(t+P::r)>>(32-B);
 unsigned a=__shfl_sync(~0u,mask,lo&((1u<<B)-1)),b=__shfl_sync(~0u,mask,hi);
 return (a^b)^unsigned(-int((lo&((1u<<B)-1))>=hi));
}
template<int K,int N,int B,int F=0>
__device__ __forceinline__ void masks(unsigned l,unsigned(&map)[N]){
 map[F]=prefix<B>((l*Phase32<K,F,N>::q)>>(32-B));
 if constexpr(F+1<N)masks<K,N,B,F+1>(l,map);
}
template<int K,int N,int B,int F=0>
__device__ __forceinline__ unsigned match(unsigned h,unsigned(&map)[N]){
 unsigned m=query<K,F,N,B>(h,map[F]);
 if constexpr(F+1<N)m&=match<K,N,B,F+1>(h,map);
 return m;
}
struct Lifted {unsigned value,z0,z1,z2,cross;};
template<int POS> __device__ __forceinline__ unsigned toSign(U z){
 if constexpr(POS>=31)return unsigned(z>>(POS-31));else return unsigned(z)<<(31-POS);
}
template<int K> __device__ __forceinline__ Lifted liftCoord(U x,U cross){
 constexpr U top=~0ull<<(64-K);U z=x*I2,y=z^(z>>27)^(z>>54);
 return {unsigned(((y&~(top|(top>>27)|(top>>54)))*I1)>>(33-K)),
  toSign<64-K>(z),toSign<64-K-27>(z),toSign<64-K-54>(z),toSign<64-K>(cross)};
}
template<int K,int F,int N> struct LiftPhase{
 static constexpr unsigned q=freq<K,F,N>();
 static constexpr unsigned r=unsigned(radius(K,q)>>(33-K))+q+3;
 static constexpr unsigned off=unsigned((U(q)*center)>>(33-K));
 static constexpr U half=1ull<<(64-K);
 static constexpr unsigned b(int shift){return unsigned((((U(q)*I1<<(64-K-shift))+(half>>1))>>(64-K))&1);}
 static constexpr unsigned all=b(0)^b(27)^b(54),lo=b(54),midbit=b(54)^b(27);
 __device__ static __forceinline__ unsigned tag(Lifted p){
  unsigned correction=0;
  if constexpr(all)correction=p.z0^p.cross;
  if constexpr(midbit)correction^=p.z1;
  if constexpr(lo)correction^=p.z2;
  return p.value*q^(correction&0x80000000u);
 }
};
template<int K,int N,int B,int F=0>
__device__ __forceinline__ void liftMasks(Lifted l,unsigned(&map)[N]){
 map[F]=prefix<B>(LiftPhase<K,F,N>::tag(l)>>(32-B));
 if constexpr(F+1<N)liftMasks<K,N,B,F+1>(l,map);
}
template<int K,int N,int B,int F=0>
__device__ __forceinline__ unsigned liftMatch(Lifted h,unsigned(&map)[N]){
 using P=LiftPhase<K,F,N>;unsigned t=P::tag(h)-P::off;
 unsigned lo=(((t-P::r)>>(32-B))-1)&((1u<<B)-1),hi=(t+P::r)>>(32-B);
 unsigned m=__shfl_sync(~0u,map[F],lo)^__shfl_sync(~0u,map[F],hi)^unsigned(-int(lo>=hi));
 if constexpr(F+1<N)m&=liftMatch<K,N,B,F+1>(h,map);
 return m;
}
#include "lift2.cuh"
#include "tile.cuh"
// A warp handles a set of 32-column strips. Pages of the right side reuse the same masks.
template<int L,int H,int N,int B,int MODE=0,bool STATS=false>
__global__ void warpKernel(const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
 constexpr int K=L>H?L:H,LP=1<<(L-5),HP=1<<(H-5);
 unsigned lane=threadIdx.x&31,warpid=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 constexpr int batch=32;
 U acc=0;
 for(U begin=U(warpid)*batch;begin<tiles;begin+=U(gridDim.x)*(blockDim.x/32)*batch){
  Pair batchBase=start(tab,begin,org),base=batchBase;unsigned fill=0,head=0;extern __shared__ unsigned ring[];unsigned* ids=ring+(threadIdx.x/32)*64; unsigned count=unsigned(min(U(batch),tiles-begin));
  for(unsigned ix=0;ix<count;ix++){
   base=join(batchBase,localBase[ix]);
   #pragma unroll
   for(int page=0;page<LP;page++){
    Pair p=tab->p[32*page+lane];unsigned map[N];GateMask sm[N];
    if constexpr(MODE==5||MODE==7)windows<K,N>(liftCoord<K>(base.l^p.l,p.h),map);else if constexpr(MODE==3||MODE==4||MODE==8||MODE==9)secondMasks<K,N,B,(MODE==8?3:(MODE==9?4:MODE))>(secondCoord<K>(base.l^p.l,p.h),sm);else if constexpr(MODE>=2)liftMasks<K,N,B>(liftCoord<K>(base.l^p.l,p.h),map);else masks<K,N,B>(coord<K>(base.l^p.l),map);
    #pragma unroll
    for(int rr=0;rr<HP;rr++){
     Pair q=tab->q[32*rr+lane],v=join(base,q);unsigned bits;
     if constexpr(MODE==5||MODE==7)bits=winMatch<K,N>(liftCoord<K>(v.h,q.l),map);else if constexpr(MODE==3||MODE==4||MODE==8||MODE==9)bits=secondMatch<K,N,B,(MODE==8?3:(MODE==9?4:MODE))>(secondCoord<K>(v.h,q.l),sm);else if constexpr(MODE>=2)bits=liftMatch<K,N,B>(liftCoord<K>(v.h,q.l),map);else bits=match<K,N,B>(coord<K>(v.h),map);
     if constexpr(STATS)acc+=__popc(bits);
     if constexpr(MODE==6||MODE==7||MODE==8||MODE==9){
      unsigned live;
      while((live=__ballot_sync(~0u,bits))){
       if(bits){unsigned rank=__popc(live&((1u<<lane)-1));ids[(head+fill+rank)&63]=(ix<<(L+H))|((32*rr+lane)<<L)|(32*page+__ffs(bits)-1);bits&=bits-1;}
       fill+=__popc(live);__syncwarp();
       if(fill>=32){
        unsigned id=ids[head+lane];Pair a=join(batchBase,localBase[id>>(L+H)]);
        Pair v2=join(join(a,tab->q[(id>>L)&((1<<H)-1)]),tab->p[id&((1<<L)-1)]);
        verify(v2.h,v2.l,out);fill-=32;head^=32;__syncwarp();
       }
      }
     }else if constexpr(MODE==1){
      // Combine the sparse row masks in a warp-private shared queue.
      extern __shared__ unsigned packed[];unsigned *queue=packed+32*(threadIdx.x/32);
      while(__any_sync(~0u,bits)){
       unsigned live=__ballot_sync(~0u,bits),n=__popc(live);
       if(bits){unsigned rowMask=(1u<<lane)-1u;queue[__popc(live&rowMask)]=lane*32+__ffs(bits)-1;bits&=bits-1;}
       __syncwarp();
       if(lane<n){unsigned id=queue[lane];verify(base.h^tab->q[32*rr+id/32].h^tab->p[32*page+id%32].h,base.l^tab->q[32*rr+id/32].l^tab->p[32*page+id%32].l,out);}
       __syncwarp();
      }
     }else{
      while(bits){unsigned j=__ffs(bits)-1;bits&=bits-1;
       Pair other=tab->p[32*page+j];verify(v.h^other.h,v.l^other.l,out);}
     }
    }
   }
  }
  if constexpr(MODE==6||MODE==7||MODE==8||MODE==9){if(lane<fill){
   unsigned id=ids[head+lane];Pair a=join(batchBase,localBase[id>>(L+H)]);
   Pair v2=join(join(a,tab->q[(id>>L)&((1<<H)-1)]),tab->p[id&((1<<L)-1)]);verify(v2.h,v2.l,out);
  }__syncwarp();}
 }
 if constexpr(STATS){for(int i=16;i;i>>=1)acc+=__shfl_down_sync(~0u,acc,i);if(!lane)atomicAdd(&out->leaves,acc);}
}
template<int K,int N,int F=0>
__device__ __forceinline__ void makeBuckets(unsigned l,unsigned* table,unsigned lane,int stride){
 using P=Phase32<K,F,N>;unsigned mask=prefix<5>((l*P::q)>>27);
 // A row with bin b may lie anywhere from b*2^27 to (b+1)*2^27-1.
 constexpr unsigned distance=(U(P::r)+(1u<<27)-1)>>27;
 unsigned lo=(lane-distance-1)&31,hi=(lane+distance)&31;
 unsigned a=__shfl_sync(~0u,mask,lo),b=__shfl_sync(~0u,mask,hi);
 table[lane]=(distance>=16)?~0u:((a^b)^unsigned(-int(lo>=hi)));
 if constexpr(F+1<N)makeBuckets<K,N,F+1>(l,table+stride,lane,stride);
}
template<int K,int N,int F=0>
__device__ __forceinline__ unsigned bucketMatch(unsigned h,const unsigned* table,int stride){
 using P=Phase32<K,F,N>;unsigned m=table[(h*P::q-P::off)>>27];
 if constexpr(F+1<N)m&=bucketMatch<K,N,F+1>(h,table+stride,stride);
 return m;
}
template<int K,int N,bool STATS=false> __global__ void sharedKernel(const Tables* tab,Pair org,U tiles,Output* out){
 constexpr int size=1<<K,pages=size/32;
 __shared__ unsigned table[N][pages][32];
 unsigned row=threadIdx.x,lane=row&31;U acc=0;
 Pair p=tab->p[row],q=tab->q[row];
 for(U tile=blockIdx.x;tile<tiles;tile+=gridDim.x){
  Pair base=start(tab,tile,org),v=join(base,q);
  makeBuckets<K,N>(coord<K>(base.l^p.l),&table[0][row/32][0],lane,size);
  unsigned h=coord<K>(v.h);
  __syncthreads();
  #pragma unroll
  for(int i=0;i<pages;i++){
   unsigned bits=bucketMatch<K,N>(h,&table[0][i][0],size);
   if constexpr(STATS)acc+=__popc(bits);
   while(bits){unsigned j=__ffs(bits)-1;bits&=bits-1;Pair p2=tab->p[32*i+j];verify(v.h^p2.h,v.l^p2.l,out);}
  }
  __syncthreads();
 }
 if constexpr(STATS){for(int i=16;i;i>>=1)acc+=__shfl_down_sync(~0u,acc,i);if(!lane)atomicAdd(&out->leaves,acc);}
}
__global__ void genericKernel(const Tables* tab,Pair org,U tiles,Output* out){
 for(U tile=U(blockIdx.x)*blockDim.x+threadIdx.x;tile<tiles;tile+=U(gridDim.x)*blockDim.x){
  Pair v=start(tab,tile,org);
  #pragma unroll 4
  for(int i=0;i<256;i++)verify(v.h^tab->p[i].h,v.l^tab->p[i].l,out);
 }
}
