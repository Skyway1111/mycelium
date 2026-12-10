struct Extra {Lifted l;unsigned y,gamma;};
template<int K> __device__ __forceinline__ Extra anchor(U x,U cross){
 U y=mid(x);
 return {liftCoord<K>(x,cross),unsigned(y),unsigned((y>>(64-K-27))^(y>>(64-K-54)))&((1<<K)-1)};
}
template<int K> struct Coarse;
#include "coarse.inc"
__device__ unsigned carryWords[1<<17];
__device__ unsigned keyRows[4][32];
void loadCarry(){
 std::vector<unsigned> full(1<<17);std::ifstream in("carry11.bin",std::ios::binary);
 if(!in.read((char*)full.data(),full.size()*4))throw std::runtime_error("missing carry11.bin");
 CK(cudaMemcpyToSymbol(carryWords,full.data(),full.size()*4));
 unsigned rows[4][32]{};
 for(int i=0;i<32;i++){
  rows[0][i]=Coarse<5>::rows[i];rows[1][i]=Coarse<6>::rows[i&15];
  rows[2][i]=Coarse<7>::rows[i&7];rows[3][i]=Coarse<8>::rows[i&3];
 }
 CK(cudaMemcpyToSymbol(keyRows,rows,sizeof(rows)));
}
// Transpose the low-key acceptance rows. Every lane supplies one left column.
template<int K> __device__ __forceinline__ unsigned keyMap(unsigned y){
 constexpr int b=10-K,n=1<<b;
 unsigned lane=threadIdx.x&31,t=keyRows[K-5][lane&(n-1)];
 // A column has one bit per possible right key.
 unsigned col=0;
 #pragma unroll
 for(int i=0;i<n;i++){unsigned row=__shfl_sync(~0u,t,i);col|=((row>>(y&(n-1)))&1)<<i;}
 if constexpr(b<5){col|=col<<n;if constexpr(b<4){col|=col<<(2*n);if constexpr(b<3)col|=col<<(4*n);}}
 #pragma unroll
 for(int j=0;j<5;j++){unsigned delta=1<<j,mask=0xffffffffu/((1u<<delta)+1);
  unsigned x=__shfl_xor_sync(~0u,col,delta);
  if(lane&delta)col=(col&~mask)|((x>>delta)&mask);
  else col=(col&mask)|((x&mask)<<delta);
 }
 return col;
}
// For each column key store its transposed row directly, removing the first transpose.
__device__ unsigned keyCols[4][32];
template<int K> __device__ __forceinline__ unsigned carryMap(unsigned y){
 constexpr int b=10-K;
 unsigned lane=threadIdx.x&31,col=keyCols[K-5][y&((1<<b)-1)];
 #pragma unroll
 for(int j=0;j<5;j++){
  unsigned delta=1<<j,mask=0xffffffffu/((1u<<delta)+1),x=__shfl_xor_sync(~0u,col,delta);
  if(lane&delta)col=(col&~mask)|((x>>delta)&mask);else col=(col&mask)|((x&mask)<<delta);
 }
 return col;
}
void setupCarry(){loadCarry();unsigned cols[4][32]{};
 for(int k=5;k<=8;k++)for(int i=0;i<32;i++)for(int h=0;h<32;h++){
  int m=(1<<(10-k))-1;U row=k==5?Coarse<5>::rows[h]:k==6?Coarse<6>::rows[h&m]:k==7?Coarse<7>::rows[h&m]:Coarse<8>::rows[h&m];
  cols[k-5][i]|=unsigned(row>>(i&m)&1)<<h;
 }CK(cudaMemcpyToSymbol(keyCols,cols,sizeof(cols)));
}
template<int K,int F,int N> struct WPhase:LiftPhase<K,F,N>{
 using P=LiftPhase<K,F,N>;static constexpr U q=P::q,unit=1ull<<(64-K);
 static constexpr long long e(int s){U c=q*I1<<(64-K-s);return (long long)(c<<(K))>>K;}
 static constexpr U abs64(long long a){return a<0?-a:a;}
 static constexpr U plus=abs64(e(27)+e(54)),minus=abs64(e(27)-e(54));
 // Centered coherent residuals for these short directions fit inside each bit period.
 static constexpr int shift=33-K;
 __device__ static __forceinline__ unsigned halfwidth(unsigned g){
  constexpr int scale=shift+1;
  // Round both slopes up before evaluating the profile, including q-truncation.
  return unsigned((plus+((1ull<<scale)-1))>>scale)*(((1<<K)-1)-g)+
         unsigned((minus+((1ull<<scale)-1))>>scale)*g;
 }
 static constexpr unsigned noise=unsigned((q*bound)>>shift)+q+5;
};
template<int K,int N,int B,int mode,int F=0> __device__ __forceinline__ void maps(Extra a,unsigned(&m)[N][3]){
 using P=WPhase<K,F,N>;unsigned t=P::tag(a.l);unsigned lane=threadIdx.x&31;
 if constexpr(mode==2){
  unsigned r=P::halfwidth(a.gamma);unsigned lo=(t-r)>>(32-B),hi=(t+r)>>(32-B);
  m[F][0]=prefix<B>(lo);m[F][1]=prefix<B>(hi);m[F][2]=__ballot_sync(~0u,lo>hi);
 }else if constexpr(mode==1)m[F][0]=prefix<B>(t>>(32-B));
 else{
  constexpr unsigned bins=1u<<B,span=(2ull*P::r+(1u<<(32-B))-1)>>(32-B);
  unsigned p=prefix<B>(t>>(32-B));
  m[F][0]=span+1>=bins?~0u:p^__shfl_sync(~0u,p,(lane-span-1)&(bins-1))^unsigned(-int((lane&(bins-1))<=span));
 }
 if constexpr(F+1<N)maps<K,N,B,mode,F+1>(a,m);
}
template<int K,int N,int B,int mode,int F=0> __device__ __forceinline__ unsigned queryMap(Extra a,unsigned(&m)[N][3]){
 using P=WPhase<K,F,N>;constexpr unsigned bins=1<<B; unsigned t=P::tag(a.l)-P::off,live;
 if constexpr(mode==0){constexpr unsigned span=(2ull*P::r+(1u<<(32-B))-1)>>(32-B);
  live=__shfl_sync(~0u,m[F][0],(t-P::r+(span<<(32-B)))>>(32-B));
 }else{
  constexpr unsigned maxleft=(P::plus>P::minus?P::plus:P::minus)*((1<<K)-1);
  unsigned r=P::halfwidth(a.gamma)+P::noise;
  if constexpr(mode==1)r+=unsigned(maxleft>>(34-K))+2;
  unsigned lo=(((t-r)>>(32-B))-1)&(bins-1),hi=(t+r)>>(32-B);
  live=__shfl_sync(~0u,m[F][0],hi)^__shfl_sync(~0u,m[F][mode==2?1:0],lo)^unsigned(-int(lo>=hi));
  if constexpr(mode==2)live^=m[F][2];
 }
 if constexpr(F+1<N)live&=queryMap<K,N,B,mode,F+1>(a,m);
 return live;
}
template<int bits> __device__ __forceinline__ void leaf(Pair v,Output* out){
 if constexpr(bits){
  U yl=mid(v.l),yh=mid(v.h);unsigned key=((yh&2047)<<11)|(yl&2047);
  if(!(carryWords[key>>5]&(1u<<(key&31))))return;
 }
 verify(v.h,v.l,out);
}
template<int L,int H,int N,int B,int mode,int carry,int strategy=0,bool stats=false>
__global__ __launch_bounds__(512) void wave(const Tables* __restrict__ tab,Pair org,U tiles,Output* __restrict__ out){
 constexpr int K=L>H?L:H,lp=1<<(L-5),hp=1<<(H-5),step=8,nbits=L+H-5+3;
 unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
  Pair batch=start(tab,begin,org);U stack=1;unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);
   #pragma unroll
   for(int j=0;j<lp;j++){
    Pair p=tab->p[32*j+lane];auto left=anchor<K>(base.l^p.l,p.h);
    unsigned m[N][3],c=0;maps<K,N,B,mode>(left,m);
    if constexpr(carry&1)c=carryMap<K>(left.y);
    #pragma unroll
    for(int i=0;i<hp;i++){
     Pair q=tab->q[32*i+lane];auto right=anchor<K>(base.h^q.h,q.l);
     unsigned bits=queryMap<K,N,B,mode>(right,m);
     if constexpr(carry&1)bits&=__shfl_sync(~0u,c,right.y&((1<<(10-K))-1));
     if constexpr(stats)acc+=__popc(bits);
     while(bits){
      unsigned col=j*32+__ffs(bits)-1;bits&=bits-1;
      unsigned id=((ix&7)<<(L+H-5))|(i<<L)|col;
      if(strategy==1||stack>>(64-nbits))leaf<carry&2>(join(join(base,q),tab->p[col]),out);
      else stack=(stack<<nbits)|id;
     }
    }
   }
   if constexpr(strategy!=1)if((ix&7)==7||ix+1==n){while(stack!=1){
    unsigned id=stack;stack>>=nbits;
    Pair a=join(batch,localBase[(ix&~7u)|((id>>(L+H-5))&7)]);
    Pair q=tab->q[lane+32*((id>>L)&(hp-1))];
    leaf<carry&2>(join(join(a,q),tab->p[id&((1<<L)-1)]),out);
   }}
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
