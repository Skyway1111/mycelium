__global__ void makeDeltas(const Tables* t,Pair* dest,int l,int h,int copies){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;unsigned area=1u<<(l+h);if(i>=copies*area)return;
 unsigned left=i&((1<<l)-1),right=(i>>l)&((1<<h)-1);
 dest[i]=join(join(t->p[left],t->q[right]),localBase[i>>(l+h)]);
}
template<int K,int N,int F,int bins,int exact> struct Window{
 using P=LiftPhase<K,F,N>;static constexpr unsigned r=P::r,span=(2ull*r*bins+0xffffffffull)>>32;
 __device__ static __forceinline__ unsigned bin(unsigned a){if constexpr(bins==32)return a>>27;else if constexpr(bins==16)return a>>28;else return __umulhi(a,bins);}
 __device__ static __forceinline__ unsigned map(Lifted a){
  unsigned lane=threadIdx.x&31,t=P::tag(a),idx=bin(t-r),p=prefix<bins==16?4:5>(idx);
  unsigned end=lane%bins,src=(end+bins-span-1)%bins;
  unsigned w=p^__shfl_sync(~0u,p,src)^unsigned(-int(end<=span));
  if constexpr(exact){
   unsigned prior=(end+bins-span)%bins;
   unsigned boundary=__shfl_sync(~0u,p,prior)^__shfl_sync(~0u,p,src)^unsigned(-int(prior==0));
   unsigned shortArc=__ballot_sync(~0u,(bin(t+r)+bins-idx)%bins<span);
   w^=boundary&shortArc;
  }
  return w;
 }
 __device__ static __forceinline__ unsigned query(Lifted h,unsigned p){return __shfl_sync(~0u,p,bin(P::tag(h)-P::off));}
};
template<int K,int N,int bins,int exact,int F=0> __device__ __forceinline__ void cacheMaps(Lifted a,unsigned(&m)[N]){
 m[F]=Window<K,N,F,bins,exact>::map(a);if constexpr(F+1<N)cacheMaps<K,N,bins,exact,F+1>(a,m);
}
template<int K,int N,int bins,int exact,int F=0> __device__ __forceinline__ unsigned cacheMatch(Lifted a,unsigned(&m)[N]){
 unsigned v=Window<K,N,F,bins,exact>::query(a,m[F]);if constexpr(F+1<N)v&=cacheMatch<K,N,bins,exact,F+1>(a,m);return v;
}
template<int K,int copies> __device__ __forceinline__ void cachedVerify(const Pair* delta,Pair batch,unsigned tile,unsigned i,unsigned col,unsigned lane,Output* out){
 unsigned pos=((i*32+lane)<<K)|col;
 if constexpr(copies==1)batch=join(batch,localBase[tile]);else pos|=(tile%(copies))<<(2*K);
 if constexpr(copies>1&&copies<32)batch=join(batch,localBase[tile&~(copies-1)]);
 Pair v=join(batch,delta[pos]);verify(v.h,v.l,out);
}
template<int K,int N,int copies,int group,int style,int bins,int exact,int cr,int lb,int occ,bool stats=false>
__global__ __launch_bounds__(lb,occ) void cacheKernel(const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* __restrict__ out){
 constexpr int lp=1<<(K-5),slotbits=2*(K-5),step=8,nbits=2*K-5+3;
 unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
  Pair batch=start(tab,begin,org);int n=min(32ull,tiles-begin);U stack=1;
  for(int ix=0;ix<n;ix+=group){
   unsigned active=0,lab[slotbits+3]{};
   #pragma unroll
   for(int tile=0;tile<group;tile++){if(ix+tile>=n)break;Pair base=join(batch,localBase[ix+tile]);
    #pragma unroll
    for(int j=0;j<lp;j++){
     Pair p=tab->p[32*j+lane];auto a=anchor<K>(base.l^p.l,p.h);unsigned m[N];
     cacheMaps<K,N,bins,exact>(a.l,m);unsigned c=0;
     if constexpr(cr==1)c=tinyCarry<K>(a.y);if constexpr(cr==2)c=carryMap<K>(a.y);
     #pragma unroll
     for(int i=0;i<lp;i++){
      Pair q=tab->q[32*i+lane];auto h=anchor<K>(base.h^q.h,q.l);
      unsigned bits=cacheMatch<K,N,bins,exact>(h.l,m);
      if constexpr(cr)bits&=__shfl_sync(~0u,c,h.y&(cr==1?3:((1<<(10-K))-1)));
      if constexpr(stats)acc+=__popc(bits);
      if constexpr(style==0){
       while(bits){unsigned col=j*32+__ffs(bits)-1;bits&=bits-1;unsigned id=(((ix+tile)&7)<<(2*K-5))|(i<<K)|col;
        if(stack>>(64-nbits))cachedVerify<K,copies>(delta,batch,ix+tile,i,col,lane,out);
        else stack=(stack<<nbits)|id;
       }
      }else{
       unsigned old=bits&active,fresh=bits^old;active|=bits;
       int id=(tile*lp+j)*lp+i;
       #pragma unroll
       for(int b=0;b<slotbits+3;b++)if(id&(1<<b))lab[b]|=fresh;
       while(old){unsigned col=j*32+__ffs(old)-1;old&=old-1;cachedVerify<K,copies>(delta,batch,ix+tile,i,col,lane,out);}
      }
     }
    }
   }
   if constexpr(style==0){if((ix+group)%step==0||ix+group>=n)while(stack!=1){
    unsigned id=stack;stack>>=nbits;cachedVerify<K,copies>(delta,batch,(ix&~7)|((id>>(2*K-5))&7),(id>>K)&(lp-1),id&((1<<K)-1),lane,out);
   }}else{
    while(active){unsigned col=__ffs(active)-1,bit=active&-active,id=0;active^=bit;
     #pragma unroll
     for(int b=0;b<slotbits+3;b++)id|=unsigned(bool(lab[b]&bit))<<b;
     cachedVerify<K,copies>(delta,batch,ix+(id>>slotbits),id&(lp-1),32*((id>>(K-5))&(lp-1))+col,lane,out);
    }
   }
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
