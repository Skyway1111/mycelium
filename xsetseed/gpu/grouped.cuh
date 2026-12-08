struct GroupMap {unsigned base,flipped;};
template<int K,int N,int F,int binsize=32> struct GroupPhase:SecondPhase<K,F,N>{
 using P=SecondPhase<K,F,N>;
 static constexpr unsigned bins=binsize,span=(2ull*P::r*bins+0xffffffffull)>>32;
 __device__ static __forceinline__ unsigned bin(unsigned t){if constexpr(bins==32)return t>>27;else if constexpr(bins==16)return t>>28;else return __umulhi(t,bins);}
 __device__ static __forceinline__ GroupMap map(Second a){
  unsigned lane=threadIdx.x&31,p=prefix<bins==16?4:5>(bin(P::tag(a))),src=lane<=span?lane+bins-1-span:lane-1-span;
  unsigned m=p^__shfl_sync(~0u,p,src)^unsigned(-int((lane%bins)<=span));
  unsigned anti=__shfl_sync(~0u,m,((lane%bins)+bins/2)%bins);
  unsigned s=__ballot_sync(~0u,__popc(a.s&P::flags)&1);
  return {m,m^((m^anti)&s)};
 }
 __device__ static __forceinline__ unsigned match(Second h,unsigned pc,GroupMap m){
  unsigned t=P::tag(h)-P::off;
  t^=(pc&__popc(h.s&P::flags))<<31;
  unsigned w=h.cross?m.flipped:m.base;
  // The upper endpoint bin is at most span above the lower endpoint.
  return __shfl_sync(~0u,w,bin(t+P::r));
 }
};
template<int K,int N,int bins,int F=0> __device__ __forceinline__ void groupMaps(Second a,GroupMap(&m)[N]){
 m[F]=GroupPhase<K,N,F,bins>::map(a);
 if constexpr(F+1<N)groupMaps<K,N,bins,F+1>(a,m);
}
template<int K,int N,int bins,int F=0> __device__ __forceinline__ unsigned groupMatch(Second h,unsigned c,GroupMap(&m)[N]){
 unsigned v=GroupPhase<K,N,F,bins>::match(h,c,m[F]);
 if constexpr(F+1<N)v&=groupMatch<K,N,bins,F+1>(h,c,m);
 return v;
}
