struct Joint {Second p;unsigned gamma,y;};
template<int K> __device__ __forceinline__ Joint joint(U x,U cross){
 U y=mid(x);return {secondCoord<K>(x,cross),unsigned((y>>(64-K-27))^(y>>(64-K-54)))&((1<<K)-1),unsigned(y)};
}
struct DualMap {unsigned window,sign;};
template<int K,int N,int F,int bins=32> struct Two:SecondPhase<K,F,N>{
 using P=SecondPhase<K,F,N>;
 static constexpr unsigned span=(4ull*P::r*bins+0xffffffffull)>>32;
 __device__ static __forceinline__ unsigned bin(unsigned t){if constexpr(bins==32)return t>>27;else return __umulhi(t,bins);}
 __device__ static __forceinline__ DualMap map(Joint a){
  unsigned lane=threadIdx.x&31,t=P::tag(a.p);
  unsigned m=prefix<5>(bin(t<<1));unsigned at=(lane<1+span?lane+bins-span-1:lane-span-1);
  unsigned w=m^__shfl_sync(~0u,m,at)^unsigned(-int(lane<=span));
  unsigned sign=__ballot_sync(~0u,t>>31),quarter=__ballot_sync(~0u,t&(1u<<30));
  unsigned s=__ballot_sync(~0u,__popc(a.p.s&P::flags)&1),c=__ballot_sync(~0u,a.p.cross);
  // Lane index packs the expected sign, alternate half-circle cut and cross parities.
  unsigned sg=sign^((lane&2)?quarter:0)^((lane&4)?s:0)^((lane&8)?c:0)^unsigned(-int(!(lane&1)));
  return {w,sg};
 }
 __device__ static __forceinline__ unsigned match(Joint a,DualMap m){
  unsigned t=P::tag(a.p)-P::off;
  // With non-power-of-two bins the upper endpoint is safe for the fixed span.
  unsigned b=bin((t+P::r)<<1);unsigned w=__shfl_sync(~0u,m.window,b);
  unsigned shift=!( (t^(t<<1))&(1u<<30));
  unsigned sign=(t>>31)^(shift&((t>>30)&1));
  unsigned idx=sign|(shift<<1)|(a.p.cross<<2)|((__popc(a.p.s&P::flags)&1)<<3);
  unsigned sg=__shfl_sync(~0u,m.sign,idx);
  if constexpr(P::r>=(1u<<29)){unsigned d=(t+(shift?(1u<<30):0))&0x7fffffffu;if(d<P::r||d>=0x80000000u-P::r)sg=~0u;}
  return w&sg;
 }
};
template<int K,int N,int F=0> __device__ __forceinline__ void dualMaps(Joint a,DualMap(&m)[N]){m[F]=Two<K,N,F>::map(a);if constexpr(F+1<N)dualMaps<K,N,F+1>(a,m);}
template<int K,int N,int F=0> __device__ __forceinline__ unsigned dualMatch(Joint a,DualMap(&m)[N]){unsigned b=Two<K,N,F>::match(a,m[F]);if constexpr(F+1<N)b&=dualMatch<K,N,F+1>(a,m);return b;}
