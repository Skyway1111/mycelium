// Hoisted-right-anchor stream kernel: computes each right anchor and its N bin indices
// ONCE per 64x64 tile (instead of twice across j=0..1), cutting anchor+tag work by 33%,
// packs bin indices into 1 register per right anchor, and fuses optional in-warp carry filtering.
template<int K,int N,int bins,int F=0>
__device__ __forceinline__ void packBins(Lifted a,unsigned& packed){
 using P=LiftPhase<K,F,N>;
 unsigned b=Window<K,N,F,bins,0>::bin(P::tag(a)-P::off);
 packed|=(b<<(F*5));
 if constexpr(F+1<N)packBins<K,N,bins,F+1>(a,packed);
}
template<int N,int F=0>
__device__ __forceinline__ unsigned matchPacked(unsigned packed,const unsigned(&m)[N]){
 unsigned v=__shfl_sync(~0u,m[F],(packed>>(F*5))&31u);
 if constexpr(F+1<N)v&=matchPacked<N,F+1>(packed,m);
 return v;
}

template<int N,int carry,int exact,int bins,bool regPQ=false,int lb=256,int occ=2,bool stats=false>
__global__ __launch_bounds__(lb,occ) void streamFastKernel(
 const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* __restrict__ out){
 extern __shared__ unsigned queueBuf[];
 unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 unsigned* queue=queueBuf+(threadIdx.x/32)*64;
 Pair rp0,rp1,rq0,rq1;
 if constexpr(regPQ){rp0=tab->p[lane];rp1=tab->p[32+lane];rq0=tab->q[lane];rq1=tab->q[32+lane];}
 U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
  Pair batch=start(tab,begin,org);
  unsigned fill=0,head=0,n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);
   unsigned bp0=0,bp1=0,hy0=0,hy1=0;
   {
    Pair q0=regPQ?rq0:tab->q[lane],q1=regPQ?rq1:tab->q[32+lane];
    if constexpr(carry==0){
     packBins<6,N,bins>(liftCoord<6>(base.h^q0.h,q0.l),bp0);
     packBins<6,N,bins>(liftCoord<6>(base.h^q1.h,q1.l),bp1);
    }else{
     auto h0=anchor<6>(base.h^q0.h,q0.l);packBins<6,N,bins>(h0.l,bp0);hy0=h0.y&(carry==1?3:15);
     auto h1=anchor<6>(base.h^q1.h,q1.l);packBins<6,N,bins>(h1.l,bp1);hy1=h1.y&(carry==1?3:15);
    }
   }
   unsigned bs[4];
   #pragma unroll
   for(int j=0;j<2;j++){
    Pair p=regPQ?(j?rp1:rp0):tab->p[32*j+lane];
    unsigned m[N],cm=0;
    if constexpr(carry==0){
     cacheMaps<6,N,bins,exact>(liftCoord<6>(base.l^p.l,p.h),m);
    }else{
     auto a=anchor<6>(base.l^p.l,p.h);
     cacheMaps<6,N,bins,exact>(a.l,m);
     if constexpr(carry==1)cm=tinyCarry<6>(a.y);
     else cm=carryMap<6>(a.y);
    }
    unsigned v0=matchPacked<N>(bp0,m);
    unsigned v1=matchPacked<N>(bp1,m);
    if constexpr(carry){
     v0&=__shfl_sync(~0u,cm,hy0);
     v1&=__shfl_sync(~0u,cm,hy1);
    }
    bs[2*j]=v0;bs[2*j+1]=v1;
    if constexpr(stats)acc+=__popc(v0)+__popc(v1);
   }
   unsigned a=bs[0]|bs[1],b=bs[2]|bs[3],bits=a|b,dup=(a&b)|(bs[0]&bs[1])|(bs[2]&bs[3]),low=bs[1]|bs[3];
   if(__any_sync(~0u,dup)){
    #pragma unroll
    for(int i=0;i<4;i++){
     unsigned z=bs[i]&dup;
     while(z){unsigned col=__ffs(z)-1;z&=z-1;cachedVerify<6,32>(delta,batch,ix,i&1,(i/2)*32+col,lane,out);}
    }
   }
   bits^=dup;
   unsigned live;
   while((live=__ballot_sync(~0u,bits))){
    unsigned col=__ffs(bits)-1,mask=bits&-bits;
    unsigned slot=(bool(b&mask)<<1)|bool(low&mask);
    unsigned id=(ix<<12)|((lane+32*(slot&1))<<6)|((slot/2)*32+col);
    if(bits){unsigned rank=__popc(live&((1u<<lane)-1));queue[(head+fill+rank)&63]=id;bits^=mask;}
    fill+=__popc(live);__syncwarp();
    if(fill>=32){Pair v=join(batch,delta[queue[(head+lane)&63]]);verify(v.h,v.l,out);head^=32;fill-=32;__syncwarp();}
   }
  }
  if(lane<fill){Pair v=join(batch,delta[queue[(head+lane)&63]]);verify(v.h,v.l,out);}__syncwarp();
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}

// Independent tight 4-phase frequencies for K=6: {15289, 304715, 926883, 317453}
// Spans at bins=32: {4, 4, 4, 6} -> (5/32)^3*(7/32) = 3.42 leaves/tile (28.5% fewer than Wave 3D N=4).
template<int K,int F,int N> constexpr unsigned fastFreq(){
 if constexpr(F==0)return 15289;
 if constexpr(F==1)return 304715;
 if constexpr(F==2)return 926883;
 return 317453;
}
template<int K,int F,int N> struct FastLiftPhase{
 static constexpr unsigned q=fastFreq<K,F,N>();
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
template<int K,int N,int F,int bins,int exact> struct FastWindow{
 using P=FastLiftPhase<K,F,N>;static constexpr unsigned r=P::r,span=(2ull*r*bins+0xffffffffull)>>32;
 __device__ static __forceinline__ unsigned bin(unsigned a){if constexpr(bins==32)return a>>27;else if constexpr(bins==16)return a>>28;else return __umulhi(a,bins);}
 __device__ static __forceinline__ unsigned map(Lifted a){
  unsigned lane=threadIdx.x&31,t=P::tag(a),idx=bin(t-r),p=prefix<bins==16?4:5>(idx);
  unsigned end=lane&(bins-1),src=(end+bins-span-1)&(bins-1);
  unsigned w=p^__shfl_sync(~0u,p,src)^unsigned(-int(end<=span));
  if constexpr(exact){
   unsigned prior=(end+bins-span)&(bins-1);
   unsigned boundary=__shfl_sync(~0u,p,prior)^__shfl_sync(~0u,p,src)^unsigned(-int(prior==0));
   unsigned shortArc=__ballot_sync(~0u,(bin(t+r)+bins-idx)&(bins-1)<span);
   w^=boundary&shortArc;
  }
  return w;
 }
};
template<int K,int N,int bins,int exact,int F=0> __device__ __forceinline__ void fastMaps(Lifted a,unsigned(&m)[N]){
 m[F]=FastWindow<K,N,F,bins,exact>::map(a);if constexpr(F+1<N)fastMaps<K,N,bins,exact,F+1>(a,m);
}
template<int K,int N,int bins,int F=0> __device__ __forceinline__ void fastPackBins(Lifted a,unsigned& packed){
 using P=FastLiftPhase<K,F,N>;
 unsigned b=FastWindow<K,N,F,bins,0>::bin(P::tag(a)-P::off);
 packed|=(b<<(F*5));
 if constexpr(F+1<N)fastPackBins<K,N,bins,F+1>(a,packed);
}

// Tuned hoisted 4-strip warp-streamed 64x64 kernel:
// - mode=0 (copies=32): 2 MB L2-resident pre-XORed delta, batch=32
// - mode=1 (copies=1):  64 KB L1-resident delta + SMEM localBase[64], batch=64
// - mode=2 (copies=0):  ZERO delta (100% SMEM smP[64], smQ[64], smLocal[64]), batch=64
template<int N,int mode,int lb=256,int occ=4,bool stats=false>
__global__ __launch_bounds__(lb,occ) void streamFastOptKernel(
 const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* __restrict__ out){
 constexpr unsigned B=(mode==0?32u:64u);
 extern __shared__ unsigned smem[];
 __shared__ Pair smLocal[B];
 __shared__ Pair smP[64],smQ[64];
 if constexpr(mode>=1){
  if(threadIdx.x<B)smLocal[threadIdx.x]=localBase[threadIdx.x];
  if constexpr(mode==2){
   if(threadIdx.x<64){smP[threadIdx.x]=tab->p[threadIdx.x];smQ[threadIdx.x]=tab->q[threadIdx.x];}
  }
  __syncthreads();
 }
 unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 unsigned* queue=smem+(threadIdx.x/32)*64;
 U acc=0;
 auto runVerify=[&](Pair batch,unsigned id){
  Pair v;
  if constexpr(mode==2){
   v=join(join(batch,smLocal[id>>12]),join(smP[id&63u],smQ[(id>>6)&63u]));
  }else if constexpr(mode==1){
   v=join(join(batch,smLocal[id>>12]),delta[id&4095u]);
  }else{
   v=join(batch,delta[id]);
  }
  verify(v.h,v.l,out);
 };
 for(U begin=U(warp)*B;begin<tiles;begin+=U(gridDim.x)*(blockDim.x/32)*B){
  Pair batch=start(tab,begin,org);
  unsigned fill=0,head=0,n=min(U(B),tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);
   unsigned bp0=0,bp1=0;
   {
    Pair q0=(mode==2)?smQ[lane]:tab->q[lane];
    Pair q1=(mode==2)?smQ[32+lane]:tab->q[32+lane];
    fastPackBins<6,N,32>(liftCoord<6>(base.h^q0.h,q0.l),bp0);
    fastPackBins<6,N,32>(liftCoord<6>(base.h^q1.h,q1.l),bp1);
   }
   unsigned bs[4];
   #pragma unroll
   for(int j=0;j<2;j++){
    Pair p=(mode==2)?smP[32*j+lane]:tab->p[32*j+lane];
    unsigned m[N];
    fastMaps<6,N,32,0>(liftCoord<6>(base.l^p.l,p.h),m);
    unsigned v0=matchPacked<N>(bp0,m);
    unsigned v1=matchPacked<N>(bp1,m);
    bs[2*j]=v0;bs[2*j+1]=v1;
    if constexpr(stats)acc+=__popc(v0)+__popc(v1);
   }
   unsigned a=bs[0]|bs[1],b=bs[2]|bs[3],bits=a|b,dup=(a&b)|(bs[0]&bs[1])|(bs[2]&bs[3]),low=bs[1]|bs[3];
   unsigned tile_base=(ix<<12)|(lane<<6);
   if(__any_sync(~0u,dup)){
    #pragma unroll
    for(int i=0;i<4;i++){
     unsigned z=bs[i]&dup;
     while(z){
      unsigned col=__ffs(z)-1;z&=z-1;
      unsigned id=tile_base|((i&1)?2048u:0u)|((i&2)?32u:0u)|col;
      runVerify(batch,id);
     }
    }
   }
   bits^=dup;
   unsigned live;
   while((live=__ballot_sync(~0u,bits))){
    if(bits){
     unsigned col=__ffs(bits)-1,mask=bits&-bits;
     unsigned id=tile_base|((low&mask)?2048u:0u)|((b&mask)?32u:0u)|col;
     unsigned rank=__popc(live&((1u<<lane)-1));
     queue[(head+fill+rank)&63]=id;bits^=mask;
    }
    fill+=__popc(live);__syncwarp();
    if(fill>=32){runVerify(batch,queue[(head+lane)&63]);head^=32;fill-=32;__syncwarp();}
   }
  }
  if(lane<fill)runVerify(batch,queue[(head+lane)&63]);
  __syncwarp();
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
