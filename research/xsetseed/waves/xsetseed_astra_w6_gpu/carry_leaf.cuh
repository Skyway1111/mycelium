template<int K> __device__ __forceinline__ unsigned packLow(U x){
 U z=x*I2,y=z^(z>>27)^(z>>54);constexpr unsigned mask=(1<<K)-1;
 return (unsigned(y)&2047)|((unsigned(x>>(64-K))&mask)<<11)|((unsigned(z>>(64-K))&mask)<<(11+K));
}
template<int K> __device__ __forceinline__ unsigned actualLow(unsigned a,unsigned delta){
 constexpr unsigned mask=(1<<K)-1;unsigned x=a>>11,z=a>>(11+K);
 unsigned change=(z^(z+unsigned(I2)*(delta-2*(x&delta))))&mask;
 return (a&2047)^(change<<(10-K));
}
__device__ unsigned carry8[2048],carry9[8192];
void setupLow(){
 std::vector<unsigned> full(1<<17);CK(cudaMemcpyFromSymbol(full.data(),carryWords,full.size()*4));
 for(int b:{8,9}){int mask=(1<<b)-1;std::vector<unsigned> v(1<<(2*b-5));
  for(unsigned h=0;h<2048;h++)for(unsigned l=0;l<2048;l++)if(full[(h<<6)+(l>>5)]&(1u<<(l&31))){
   unsigned k=((h&mask)<<b)|(l&mask);v[k>>5]|=1u<<(k&31);}
  if(b==8){CK(cudaMemcpyToSymbol(carry8,v.data(),v.size()*4));}else{CK(cudaMemcpyToSymbol(carry9,v.data(),v.size()*4));}
 }
}
template<int K,int n> __device__ __forceinline__ void liftedLeaf(Pair base,Pair q,Pair p,unsigned la,unsigned ha,Output* out){
 constexpr unsigned mask=(1<<n)-1;unsigned l=actualLow<K>(la,q.l>>(64-K))&mask,h=actualLow<K>(ha,p.h>>(64-K))&mask;
 unsigned key=(h<<n)|l;unsigned word=n==8?carry8[key>>5]:n==9?carry9[key>>5]:carryWords[key>>5];
 if(word&(1u<<(key&31))){Pair v=join(join(base,p),q);verify(v.h,v.l,out);}
}
