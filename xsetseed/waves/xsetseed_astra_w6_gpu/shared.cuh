template<int K,int N,int pages,int F=0> __device__ __forceinline__ void writeGroup(Second a,unsigned* buf,unsigned page){
 auto m=GroupPhase<K,N,F>::map(a);unsigned lane=threadIdx.x&31;
 unsigned opposite=__shfl_sync(~0u,m.base,lane^16),oppositeF=__shfl_sync(~0u,m.flipped,lane^16);
 unsigned *p=buf+F*128*pages+lane*pages+page;
 p[0]=m.base;p[32*pages]=m.flipped;
 p[64*pages]=a.cross?opposite:m.base;p[96*pages]=a.cross?oppositeF:m.flipped;
 if constexpr(F+1<N)writeGroup<K,N,pages,F+1>(a,buf,page);
}
template<int K,int N,int pages,int F=0> __device__ __forceinline__ void readGroup(Second h,const unsigned* buf,unsigned(&bits)[pages]){
 using P=SecondPhase<K,F,N>;unsigned b=(P::tag(h)-P::off+P::r)>>27;
 unsigned flag=h.cross|((__popc(h.s&P::flags)&1)<<1);
 const unsigned* src=buf+((F*4+flag)*32+b)*pages;
 #pragma unroll
 for(int i=0;i<pages;i++){if constexpr(F==0)bits[i]=src[i];else bits[i]&=src[i];}
 if constexpr(F+1<N)readGroup<K,N,pages,F+1>(h,buf,bits);
}
template<int L,int H,int N,int style,int carry,bool stats=false>
__global__ void sharedGroup(const Tables* __restrict__ tab,Pair org,U tiles,Output* __restrict__ out){
 constexpr int K=L>H?L:H,lp=1<<(L-5),left=1<<L,right=1<<H,threads=left>right?left:right;
 __shared__ unsigned win[2][N*128*lp];
 __shared__ U leftX[left],cross[left]; 
 unsigned row=threadIdx.x;Pair p=tab->p[row&(left-1)],q=tab->q[row&(right-1)];if(row<left)cross[row]=p.h;
 U acc=0;
 for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);
   unsigned *buf=win[ix&1];if(row<left)writeGroup<K,N,lp>(secondCoord<K>(base.l^p.l,p.h),buf,row/32);
   unsigned c=0;
   if constexpr(carry&1){__shared__ unsigned cmap[2][32][lp];if(row<left)cmap[ix&1][row&31][row/32]=carryMap<K>(unsigned(mid(base.l^p.l)));
    __syncthreads();if(row<right)c=cmap[ix&1][unsigned(mid(base.h^q.h))&((1<<(10-K))-1)][0];
   }else __syncthreads();
   if(row<right){
    unsigned bits[lp];U h=base.h^q.h;readGroup<K,N,lp>(secondCoord<K>(h,q.l),buf,bits);
    if constexpr(carry&1)bits[0]&=c;
    if constexpr(stats)for(unsigned v:bits)acc+=__popc(v);
    if constexpr(style==0){
     #pragma unroll
     for(int i=0;i<lp;i++)while(bits[i]){unsigned col=i*32+__ffs(bits[i])-1;bits[i]&=bits[i]-1;
      auto b=tab->p[col];leaf<carry&2>({h^b.h,(base.l^q.l)^b.l},out);}
    }else{
     unsigned active=0,dup=0,label[K-5]{};
     #pragma unroll
     for(int i=0;i<lp;i++){dup|=bits[i]&active;active|=bits[i];
      #pragma unroll
      for(int b=0;b<L-5;b++)if(i&(1<<b))label[b]|=bits[i];
     }
     active^=dup;
     while(active){unsigned col=__ffs(active)-1,bit=active&-active;active^=bit;
      #pragma unroll
      for(int b=0;b<L-5;b++)col|=unsigned(bool(bit&label[b]))<<(5+b);
      auto v=tab->p[col];leaf<carry&2>({h^v.h,(base.l^q.l)^v.l},out);
     }
     if(dup){
      #pragma unroll
      for(int i=0;i<lp;i++){unsigned d=bits[i]&dup;while(d){unsigned col=i*32+__ffs(d)-1;d&=d-1;
       auto v=tab->p[col];leaf<carry&2>({h^v.h,(base.l^q.l)^v.l},out);}}
     }
    }
   }
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!(row&31))atomicAdd(&out->leaves,acc);}
}
