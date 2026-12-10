template<int P> struct alignas(P>=4?16:P*4) Vec {unsigned x[P];};
template<int K,int N,int lp,int variant,int F=0>
__device__ __forceinline__ void putCompact(Second a,Vec<lp>* buf,unsigned page){
 using P=SecondPhase<K,F,N>;constexpr int span=(2ull*P::r+((1<<27)-1))>>27;
 unsigned lane=threadIdx.x&31;
 unsigned t=P::tag(a),p=prefix<5>(t>>27),m=p^__shfl_sync(~0u,p,(lane-span-1)&31)^unsigned(-int(lane<=span));
 unsigned sg=__ballot_sync(~0u,__popc(a.s&P::flags)&1);constexpr int stride=variant==0?33:64;
 Vec<lp>* dest=buf+F*stride;dest[lane].x[page]=m;
 if constexpr(variant==0){if(!lane)dest[32].x[page]=sg;}
 else{unsigned opp=__shfl_sync(~0u,m,lane^16);dest[32+lane].x[page]=m^((opp^m)&sg);}
 if constexpr(F+1<N)putCompact<K,N,lp,variant,F+1>(a,buf,page);
}
template<int K,int N,int lp,int variant,int F=0> __device__ __forceinline__ void getCompact(Second a,const Vec<lp>* buf,Vec<lp> cross,unsigned(&bits)[lp]){
 using P=SecondPhase<K,F,N>;constexpr int stride=variant==0?33:64;unsigned b=(P::tag(a)-P::off+P::r)>>27;
 const Vec<lp>* src=buf+F*stride;unsigned parity=__popc(a.s&P::flags)&1;
 if constexpr(variant!=0)src+=a.cross*32;
 Vec<lp> v=src[b],alt=src[b^16],s;
 if constexpr(variant==0)s=src[32];
 #pragma unroll
 for(int j=0;j<lp;j++){unsigned flip=parity?cross.x[j]:0;
  if constexpr(variant==0)flip^=a.cross?s.x[j]:0;
  unsigned value=v.x[j]^((v.x[j]^alt.x[j])&flip);
  if constexpr(F==0)bits[j]=value;else bits[j]&=value;
 }
 if constexpr(F+1<N)getCompact<K,N,lp,variant,F+1>(a,buf,cross,bits);
}
template<int K,int N,int variant,int collectStyle,int carry,int bounds=128,int occ=1,bool stats=false>
__global__ __launch_bounds__(bounds,occ) void compactGroup(const Tables* __restrict__ tab,Pair org,U tiles,Output* __restrict__ out){
 constexpr int lp=1<<(K-5),size=1<<K,stride=variant==0?33:64;
 __shared__ Vec<lp> win[2][N*stride],cmap[2][32];__shared__ Vec<lp> pageCross;
 unsigned row=threadIdx.x;Pair p=tab->p[row],q=tab->q[row];
 if(!(row&31))pageCross.x[row>>5]=-unsigned((p.h>>(64-K))&1);U acc=0;
 for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){Pair base=join(batch,localBase[ix]);U h=base.h^q.h,l=base.l^p.l;
   auto buf=win[ix&1];auto a=secondCoord<K>(l,p.h),b=secondCoord<K>(h,q.l);
   putCompact<K,N,lp,variant>(a,buf,row>>5);
   if constexpr(carry==1)cmap[ix&1][row&31].x[row>>5]=carryMap<K>(unsigned(mid(l)));
   if constexpr(carry==2)cmap[ix&1][row&31].x[row>>5]=tinyCarry<K>(unsigned(mid(l)));
   __syncthreads();
   unsigned bits[lp];getCompact<K,N,lp,variant>(b,buf,pageCross,bits);
   if constexpr(carry){Vec<lp> c=cmap[ix&1][unsigned(mid(h))&(carry==1?((1<<(10-K))-1):3)];
    #pragma unroll
    for(int j=0;j<lp;j++)bits[j]&=c.x[j];}
   unsigned active=0,dup=0,labels[K-5]{};
   #pragma unroll
   for(int j=0;j<lp;j++){unsigned z=bits[j];if constexpr(stats)acc+=__popc(z);
    unsigned overlap=z&active;active|=z;dup|=overlap;
    if constexpr(collectStyle){bits[j]=overlap;z^=overlap;}
    #pragma unroll
    for(int i=0;i<K-5;i++)if(j&(1<<i))labels[i]|=z;
   }
   if constexpr(!collectStyle)active^=dup;
   while(active){unsigned col=__ffs(active)-1,bit=active&-active;active^=bit;
    #pragma unroll
    for(int i=0;i<K-5;i++)col|=unsigned(bool(labels[i]&bit))<<(5+i);
    Pair entry=tab->p[col];verify(h^entry.h,base.l^q.l^entry.l,out);
   }
   if(dup){
    #pragma unroll
    for(int j=0;j<lp;j++){unsigned z=bits[j];if constexpr(!collectStyle)z&=dup;
     while(z){unsigned col=32*j+__ffs(z)-1;z&=z-1;Pair entry=tab->p[col];verify(h^entry.h,base.l^q.l^entry.l,out);}}
   }
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!(row&31))atomicAdd(&out->leaves,acc);}
}
