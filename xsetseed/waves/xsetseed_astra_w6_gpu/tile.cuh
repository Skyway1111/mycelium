__constant__ Pair localBase[64];
template<int K,int F,int N> __device__ __forceinline__ unsigned fixedWindow(Lifted l){
 using P=LiftPhase<K,F,N>;unsigned mask=prefix<5>(P::tag(l)>>27),lane=threadIdx.x&31;
 constexpr unsigned width=1+(2ull*P::r+(1u<<27)-1)/(1u<<27);
 unsigned lower=(lane-width)&31;
 return mask^__shfl_sync(~0u,mask,lower)^unsigned(-int(lane<width));
}
template<int K,int F,int N> __device__ __forceinline__ unsigned windowID(Lifted h){
 using P=LiftPhase<K,F,N>;
 constexpr unsigned span=(2ull*P::r+(1u<<27)-1)/(1u<<27);
 return (P::tag(h)-P::off-P::r+(span<<27))>>27;
}
template<int K,int N,int F=0> __device__ __forceinline__ void windows(Lifted l,unsigned(&m)[N]){
 m[F]=fixedWindow<K,F,N>(l);
 if constexpr(F+1<N)windows<K,N,F+1>(l,m);
}
template<int K,int N,int F=0> __device__ __forceinline__ unsigned winMatch(Lifted h,unsigned(&m)[N]){
 unsigned b=__shfl_sync(~0u,m[F],windowID<K,F,N>(h));
 if constexpr(F+1<N)b&=winMatch<K,N,F+1>(h,m);
 return b;
}
template<int K,int N,int F=0> __device__ __forceinline__ void storeWindows(Lifted l,unsigned* m,int col){
 m[F*(1<<K)+col]=fixedWindow<K,F,N>(l);
 if constexpr(F+1<N)storeWindows<K,N,F+1>(l,m,col);
}
template<int K,int N,int F=0> __device__ __forceinline__ void probeWindows(Lifted h,unsigned* m,unsigned(&bits)[1<<(K-5)]){
 constexpr int pages=1<<(K-5);
 unsigned* src=m+F*(1<<K)+windowID<K,F,N>(h)*pages;
 if constexpr(pages==1){if constexpr(F==0)bits[0]=*src;else bits[0]&=*src;}
 if constexpr(pages==2){uint2 v=*(const uint2*)src;if constexpr(F==0){bits[0]=v.x;bits[1]=v.y;}else{bits[0]&=v.x;bits[1]&=v.y;}}
 if constexpr(pages>=4){
  #pragma unroll
  for(int j=0;j<pages;j+=4){
   uint4 v=*(const uint4*)(src+j);
   if constexpr(F==0){bits[j]=v.x;bits[j+1]=v.y;bits[j+2]=v.z;bits[j+3]=v.w;}
   else{bits[j]&=v.x;bits[j+1]&=v.y;bits[j+2]&=v.z;bits[j+3]&=v.w;}
  }
 }
 if constexpr(F+1<N)probeWindows<K,N,F+1>(h,m,bits);
}
template<int K,int N> __global__ void tileKernel(const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
 constexpr int size=1<<K,pages=size/32;unsigned row=threadIdx.x&(size-1),g=threadIdx.x/size;
 extern __shared__ uint4 work[];unsigned* m=(unsigned*)work+g*N*size;
 Pair p=tab->p[row],q=tab->q[row];
 for(U begin=U(blockIdx.x)*blockDim.x/size*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x/size*32){
  U tile=begin+g*32;bool active=tile<tiles;Pair batch=start(tab,tile,org);
  // All groups execute every barrier, including the tail of a short slice.
  unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]),v=join(base,q);
   storeWindows<K,N>(liftCoord<K>(base.l^p.l,p.h),m,(row&31)*pages+row/32);
   Lifted h=liftCoord<K>(v.h,q.l);unsigned bits[pages];
   __syncthreads();probeWindows<K,N>(h,m,bits);__syncthreads();
   if(active&&ix<tiles-tile){
    #pragma unroll
    for(int j=0;j<pages;j++)while(bits[j]){int i=__ffs(bits[j])-1;bits[j]&=bits[j]-1;Pair p2=tab->p[j*32+i];verify(v.h^p2.h,v.l^p2.l,out);}
   }
  }
 }
}
