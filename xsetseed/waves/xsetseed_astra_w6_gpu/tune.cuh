template<int K,int N,int F,int scheme> struct Tuned:LiftPhase<K,F,N>{
 using P=LiftPhase<K,F,N>;static constexpr unsigned r=P::r;
 static constexpr unsigned choose(){unsigned nbest=32,wbest=1+((2ull*r*32+0xffffffffull)>>32);
  if(scheme==1||scheme==3){for(unsigned n=16;n<=32;n++){unsigned w=1+((2ull*r*n+0xffffffffull)>>32);if(w*nbest<wbest*n){nbest=n;wbest=w;}}}
  return scheme==2?24:nbest;
 }
 static constexpr unsigned bins=choose(),span=(2ull*r*bins+0xffffffffull)>>32;
 __device__ static __forceinline__ unsigned bin(unsigned t){if constexpr(bins==32)return t>>27;else return __umulhi(t,bins);}
 __device__ static __forceinline__ unsigned make(Lifted a){unsigned lane=threadIdx.x&31;
  if constexpr(scheme==4){unsigned t=P::tag(a),low=prefix<5>(t>>26&31),flag=__ballot_sync(~0u,t>>31);
   // Built separately in the 64-bin specialization below.
   return low^flag;
  }
  unsigned idx=bin(P::tag(a)),p=prefix<5>(idx);unsigned src=lane<=span?lane+bins-span-1:lane-span-1;
  return p^__shfl_sync(~0u,p,src)^unsigned(-int(lane<=span));
 }
 __device__ static __forceinline__ unsigned probe(Lifted h,unsigned m){unsigned t=P::tag(h)-P::off;
  if constexpr(bins==32)return __shfl_sync(~0u,m,(t-r+(span<<27))>>27);
  else return __shfl_sync(~0u,m,bin(t+r));}
};
template<int K,int N,int scheme,int F=0> __device__ __forceinline__ void tuneMaps(Lifted a,unsigned(&m)[N][2]){
 using T=Tuned<K,N,F,scheme>;using P=LiftPhase<K,F,N>;
 if constexpr(scheme!=4)m[F][0]=T::make(a);
 else{
  unsigned t=P::tag(a)>>26,lane=threadIdx.x&31,pre=prefix<5>(t&31),high=__ballot_sync(~0u,t&32),lo=pre&~high,hi=pre|~high;
  constexpr unsigned span=(2ull*P::r+((1u<<26)-1))>>26,w=span+1;
  unsigned s=(lane-w)&31;
  unsigned a0=__shfl_sync(~0u,lo,s),a1=__shfl_sync(~0u,hi,s);bool wrap=lane<w;
  m[F][0]=lo^(wrap?~a1:a0);m[F][1]=hi^(wrap?a0:a1);
 }
 if constexpr(F+1<N)tuneMaps<K,N,scheme,F+1>(a,m);
}
template<int K,int N,int scheme,int F=0> __device__ __forceinline__ unsigned tuneMatch(Lifted a,unsigned(&m)[N][2]){
 using T=Tuned<K,N,F,scheme>;using P=LiftPhase<K,F,N>;unsigned v;
 if constexpr(scheme!=4)v=T::probe(a,m[F][0]);
 else{unsigned i=(P::tag(a)-P::off+P::r)>>26;unsigned lo=__shfl_sync(~0u,m[F][0],i&31),hi=__shfl_sync(~0u,m[F][1],i&31);v=i&32?hi:lo;}
 if constexpr(F+1<N)v&=tuneMatch<K,N,scheme,F+1>(a,m);
 return v;
}
