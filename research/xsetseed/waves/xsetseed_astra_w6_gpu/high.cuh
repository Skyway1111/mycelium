struct Digits {unsigned value,a,b,c,x,z,cross,gamma,y;};
template<int K,int lift> __device__ __forceinline__ Digits digits(U x,U cross){
 constexpr int w=64-K;constexpr U top=~0ull<<w;U z=x*I2,y=z^(z>>27)^(z>>54);
 return {unsigned(((y&~(top|(top>>27)|(top>>54)))*I1)>>(32+lift-K)),unsigned(y>>w),
 unsigned(y>>(w-27)),unsigned(y>>(w-54)),unsigned(x>>w),unsigned(z>>w),unsigned(cross>>w),
 unsigned((y>>(w-27))^(y>>(w-54)))&((1<<K)-1),unsigned(y)};
}
template<int K,int N,int F,int lift,int Bins> struct TopPhase{
 static constexpr unsigned q=freq<K,F,N>(),nb=1<<lift,cm=nb/2-1;static constexpr U unit=1ull<<(64-K);
 static constexpr unsigned coefficient(int sh){return ((q*I1<<(64-K-sh))+(unit>>1))>>(64-K);}
 static constexpr unsigned a=coefficient(0)&(nb-1),b=coefficient(27)&(nb-1),c=coefficient(54)&(nb-1);
 static constexpr unsigned parity=(a^b^c)&1,r=unsigned(radius(K,q)>>(32+lift-K))+q+3,
 off=unsigned((q*center)>>(32+lift-K)),span=(2ull*r*Bins+0xffffffffull)>>32;
 __device__ static __forceinline__ unsigned tag(Digits d,unsigned page){
  unsigned dx=page&cm,newz=d.z+unsigned(I2)*(dx-2*(dx&d.x)),change=newz^d.z;
  unsigned top=a*(d.a^change)+b*(d.b^change)+c*(d.c^change);
  if constexpr(parity)top^=d.cross&(nb>>1);
  return d.value*q+(top<<(32-lift));
 }
 __device__ static __forceinline__ unsigned bin(unsigned t){if constexpr(Bins==32)return t>>27;else if constexpr(Bins==16)return t>>28;else return __umulhi(t,Bins);}
 __device__ static __forceinline__ unsigned window(Digits d,unsigned cross){
  unsigned lane=threadIdx.x&31,p=prefix<Bins==16?4:5>(bin(tag(d,cross)));unsigned l=lane%Bins;
  return p^__shfl_sync(~0u,p,(l+Bins-1-span)%Bins)^unsigned(-int(l<=span));
 }
};
template<int K,int N,int lift,int bins,int lp,int F=0> __device__ __forceinline__ void highWrite(Digits a,unsigned* buf,int page){
 using P=TopPhase<K,N,F,lift,bins>;unsigned lane=threadIdx.x&31;
 #pragma unroll
 for(unsigned c=0;c<P::nb/2;c++){unsigned m=P::window(a,c);if(lane<bins)buf[((F*(P::nb/2)+c)*bins+lane)*lp+page]=m;}
 if constexpr(F+1<N)highWrite<K,N,lift,bins,lp,F+1>(a,buf,page);
}
template<int K,int N,int lift,int bins,int lp,int F=0> __device__ __forceinline__ void highRead(Digits h,const unsigned* buf,const unsigned* pages,unsigned(&bits)[lp]){
 using P=TopPhase<K,N,F,lift,bins>;const unsigned *p=buf+(F*(P::nb/2)+(h.cross&P::cm))*bins*lp;
 #pragma unroll
 for(int j=0;j<lp;j++){unsigned b=P::bin(P::tag(h,pages[j])-P::off+P::r);unsigned v=p[b*lp+j];
  if constexpr(F==0)bits[j]=v;else bits[j]&=v;
 }
 if constexpr(F+1<N)highRead<K,N,lift,bins,lp,F+1>(h,buf,pages,bits);
}
template<int L,int H,int N,int lift,int bins,int style> __global__ void highKernel(const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
 constexpr int K=L>H?L:H,lp=1<<(L-5),left=1<<L,right=1<<H,nmaps=1<<(lift-1);
 constexpr int buffers=(N*nmaps*bins*lp*8+left*16+128>49152)?1:2;
 __shared__ unsigned win[buffers][N*nmaps*bins*lp],pages[lp];__shared__ Pair ps[left];
 unsigned row=threadIdx.x;Pair p=tab->p[row&(left-1)],q=tab->q[row&(right-1)];
 if(row<left){ps[row]=p;if(!(row&31))pages[row/32]=p.h>>(64-K);}
 for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);if constexpr(buffers==1)__syncthreads();unsigned *buf=win[ix%buffers];U h=base.h^q.h;
   if(row<left)highWrite<K,N,lift,bins,lp>(digits<K,lift>(base.l^p.l,p.h),buf,row/32);
   __syncthreads();if(row<right){
    unsigned bits[lp];highRead<K,N,lift,bins,lp>(digits<K,lift>(h,q.l),buf,pages,bits);
    unsigned dup=0,active=0,label[L-5]{};
    #pragma unroll
    for(int i=0;i<lp;i++){dup|=bits[i]&active;active|=bits[i];
     #pragma unroll
     for(int b=0;b<L-5;b++)if(i&(1<<b))label[b]|=bits[i];
    }
    active^=dup;
    while(active){unsigned col=__ffs(active)-1,bit=active&-active;active^=bit;
     #pragma unroll
     for(int b=0;b<L-5;b++)col|=unsigned(bool(bit&label[b]))<<(5+b);
     Pair v=style?ps[col]:tab->p[col];verify(h^v.h,base.l^q.l^v.l,out);
    }
    if(dup){
     #pragma unroll
     for(int i=0;i<lp;i++){unsigned z=bits[i]&dup;while(z){unsigned col=i*32+__ffs(z)-1;z&=z-1;
      Pair v=style?ps[col]:tab->p[col];verify(h^v.h,base.l^q.l^v.l,out);}}
    }
   }
  }
 }
}
