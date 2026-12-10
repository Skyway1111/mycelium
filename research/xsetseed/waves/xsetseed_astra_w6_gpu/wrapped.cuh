__device__ int2 profileTable[4][4][256];
constexpr unsigned palette[4]={15289,304715,18295,425558};
void setupWrapped(){
 using S=__int128_t;
 static int2 table[4][4][256];
 for(int k=5;k<=8;k++){
  U unit=1ull<<(64-k),period=2*unit;const int scale=33-k;
  auto centered=[](U x,U m)->S{return S(x&(m-1))-(x&(m/2)?S(m):0);};
  for(int f=0;f<4;f++){
   U q=palette[f];S e1=centered(q*I1<<(64-k-27),unit),e2=centered(q*I1<<(64-k-54),unit);
   for(int g=0;g<(1<<k);g++){S lo=g*e2,hi=lo;
    for(int j=0;j<k;j++){
     S step=centered(U((e1+((g>>j)&1?-e2:e2))*(S(1)<<j)),period);
     lo+=std::min(S(0),step);hi+=std::max(S(0),step);
    }
    S width=1+((hi-lo+((S(1)<<scale)-1))>>scale);
    table[k-5][f][g]=make_int2(int(lo>>scale),width>=0x7fffffffull?0x7fffffff:int(width));
   }
  }
 }
 CK(cudaMemcpyToSymbol(profileTable,table,sizeof(table)));
}
template<int K,int F> struct BitPhase{
 static constexpr unsigned q=palette[F];static constexpr U unit=1ull<<(64-K);
 __host__ __device__ static constexpr int b(int s){return (((q*I1<<(64-K-s))+unit/2)>>(64-K))&1;}
 __device__ static __forceinline__ unsigned tag(Lifted p){unsigned corr=0;
  if constexpr(b(0)^b(27)^b(54))corr=p.z0^p.cross;if constexpr(b(27)^b(54))corr^=p.z1;if constexpr(b(54))corr^=p.z2;
  return p.value*q^(corr&0x80000000u);
 }
 static constexpr unsigned noise=unsigned((q*bound)>>(33-K))+q+4,off=(q*center)>>(33-K);
};
template<int K,int N,int F=0> __device__ __forceinline__ void bitMaps(Extra a,unsigned(&m)[N][4]){
 using P=BitPhase<K,F>;auto r=profileTable[K-5][F][a.gamma];unsigned t=P::tag(a.l)+r.x;
 unsigned lo=t>>27,hi=(t+unsigned(r.y))>>27;
 m[F][0]=prefix<5>(lo);m[F][1]=prefix<5>(hi);m[F][2]=__ballot_sync(~0u,lo>hi);
 m[F][3]=__ballot_sync(~0u,unsigned(r.y)>=0x70000000u-P::noise);
 if constexpr(F+1<N)bitMaps<K,N,F+1>(a,m);
}
template<int K,int N,int F=0> __device__ __forceinline__ unsigned bitMatch(Extra a,unsigned(&m)[N][4]){
 using P=BitPhase<K,F>;auto r=profileTable[K-5][F][a.gamma];unsigned t=P::tag(a.l)+r.x-P::off;
 unsigned lo=(((t-P::noise)>>27)-1)&31,hi=(t+unsigned(r.y)+P::noise)>>27;
 unsigned v=__shfl_sync(~0u,m[F][0],hi)^__shfl_sync(~0u,m[F][1],lo)^m[F][2]^unsigned(-int(lo>=hi));
 // Wide intervals can cover both complementary gaps after binning. Disable this
 // direction for such profiles; its scalar admissibility bound still holds.
 v|=m[F][3];if(unsigned(r.y)>=0x70000000u-P::noise)v=~0u;
 if constexpr(F+1<N)v&=bitMatch<K,N,F+1>(a,m);
 return v;
}
