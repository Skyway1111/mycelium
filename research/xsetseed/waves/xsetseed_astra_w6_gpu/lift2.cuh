struct Second {unsigned value,d0,d1,d2,cross,s;};
template<int K> __device__ __forceinline__ Second secondCoord(U x,U cross){
 constexpr U top=~0ull<<(64-K);U y=mid(x);
 unsigned c=unsigned(cross>>(64-K))&3, a=unsigned(y>>(64-K))&3;
 unsigned b=unsigned(y>>(64-K-27))&3,d=unsigned(y>>(64-K-54))&3,xp=unsigned(x>>(64-K))&1;
 return {unsigned(((y&~(top|(top>>27)|(top>>54)))*I1)>>(34-K)),a-unsigned(I2)*c,b-unsigned(I2)*c,d-unsigned(I2)*c,c&1,
          xp|(((xp^a^b)&1)<<1)|(((xp^a^d)&1)<<2)};
}
struct GateMask {unsigned prefix,sign,quarter,s,cross;};
template<int K,int F,int N> struct SecondPhase{
 static constexpr unsigned q=freq<K,F,N>(),r=unsigned(radius(K,q)>>(34-K))+q+3;
 static constexpr unsigned off=unsigned((U(q)*center)>>(34-K));
 static constexpr U unit=1ull<<(64-K);
 __host__ __device__ static constexpr unsigned b(int shift){return unsigned((((U(q)*I1<<(64-K-shift))+(unit>>1))>>(64-K))&3);}
 static constexpr unsigned flags=(b(0)&1)|((b(27)&1)<<1)|((b(54)&1)<<2);
 __device__ static __forceinline__ unsigned tag(Second p){
  constexpr unsigned a=b(0),b1=b(27),c=b(54);return p.value*q+((a*p.d0+b1*p.d1+c*p.d2)<<30);
 }
};
template<int K,int N,int B,int MODE,int F=0>
__device__ __forceinline__ void secondMasks(Second l,GateMask(&m)[N]){
 using P=SecondPhase<K,F,N>;unsigned t=P::tag(l);
 m[F].prefix=prefix<B>((MODE==4?t<<1:t)>>(32-B));
 m[F].s=__ballot_sync(~0u,__popc(l.s&P::flags)&1);
 m[F].cross=__ballot_sync(~0u,l.cross);
 if constexpr(MODE==4){m[F].sign=__ballot_sync(~0u,t>>31);m[F].quarter=__ballot_sync(~0u,t&(1u<<30));}
 if constexpr(F+1<N)secondMasks<K,N,B,MODE,F+1>(l,m);
}
template<int K,int N,int B,int MODE,int F=0>
__device__ __forceinline__ unsigned secondMatch(Second h,GateMask(&m)[N]){
 using P=SecondPhase<K,F,N>;unsigned t=P::tag(h)-P::off;
 unsigned flips=((__popc(h.s&P::flags)&1)?m[F].cross:0)^(h.cross?m[F].s:0);
 unsigned hi,lo,result;
 if constexpr(MODE==4){

  lo=((((t-P::r)<<1)>>(32-B))-1)&((1u<<B)-1);hi=((t+P::r)<<1)>>(32-B);
  unsigned range=__shfl_sync(~0u,m[F].prefix,lo)^__shfl_sync(~0u,m[F].prefix,hi)^unsigned(-int(lo>=hi));
  bool shift=bool(t&(1u<<30))==bool(t&(1u<<29));
  unsigned mismatch=m[F].sign^(shift?m[F].quarter:0)^flips;
  bool right=(t>>31)^(shift&&(t&(1u<<30)));
  result=range&(right?mismatch:~mismatch);
  if constexpr(P::r>=(1u<<29)){unsigned d=(t+(shift?(1u<<30):0))&0x7fffffffu;if(d<P::r||d>=0x80000000u-P::r)result=range;}
 }else{
  lo=(((t-P::r)>>(32-B))-1)&((1u<<B)-1);hi=(t+P::r)>>(32-B);
  constexpr unsigned half=1u<<(B-1);
  unsigned a=__shfl_sync(~0u,m[F].prefix,lo)^__shfl_sync(~0u,m[F].prefix,hi)^unsigned(-int(lo>=hi));
  unsigned b=__shfl_sync(~0u,m[F].prefix,lo^half)^__shfl_sync(~0u,m[F].prefix,hi^half)^unsigned(-int((lo^half)>=(hi^half)));
  result=(a&~flips)|(b&flips);
 }
 if constexpr(F+1<N)result&=secondMatch<K,N,B,MODE,F+1>(h,m);
 return result;
}
