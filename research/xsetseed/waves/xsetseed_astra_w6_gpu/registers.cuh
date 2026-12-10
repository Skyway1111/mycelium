template<int K,int N,int LOG,bool EXACT,bool STATS=false,int L=K,int H=K> __global__ void registerQueue(const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
 constexpr int pagesL=1<<(L-5),pagesH=1<<(H-5),size=1<<L,step=1<<LOG,bitsPer=L+H-5+LOG;
 const unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*(blockDim.x/32)*32){
  Pair batch=start(tab,begin,org);U stack=1;unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);
   #pragma unroll
   for(int j=0;j<pagesL;j++){
    Pair p=tab->p[32*j+lane];unsigned m[N];Lifted l=liftCoord<K>(base.l^p.l,p.h);
    if constexpr(EXACT)liftMasks<K,N,5>(l,m);else windows<K,N>(l,m);
    #pragma unroll
    for(int i=0;i<pagesH;i++){
     Pair q=tab->q[32*i+lane];Lifted h=liftCoord<K>(base.h^q.h,q.l);
     unsigned bits;if constexpr(EXACT)bits=liftMatch<K,N,5>(h,m);else bits=winMatch<K,N>(h,m);
     if constexpr(STATS)acc+=__popc(bits);
     while(bits){unsigned col=32*j+__ffs(bits)-1;bits&=bits-1;
      unsigned id=((ix&(step-1))<<(L+H-5))|(i<<L)|col;
      if(stack>>(64-bitsPer)){Pair v=join(join(base,q),tab->p[col]);verify(v.h,v.l,out);}
      else stack=(stack<<bitsPer)|id;
     }
    }
   }
   if((ix+1)%step==0||ix+1==n){while(stack!=1){
    unsigned id=unsigned(stack);stack>>=bitsPer;
    unsigned jj=(ix&~(step-1))|((id>>(L+H-5))&(step-1));
    Pair a=join(batch,localBase[jj]),q=tab->q[lane+32*((id>>L)&(pagesH-1))];
    Pair v=join(join(a,q),tab->p[id&(size-1)]);verify(v.h,v.l,out);
   }}
  }
 }
 if constexpr(STATS){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
