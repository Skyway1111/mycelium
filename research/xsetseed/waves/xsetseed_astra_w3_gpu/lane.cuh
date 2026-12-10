template<int K,int N,int BATCH,int DEPTH,int PLANES>
__global__ void laneQueue(const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
 constexpr int pages=1<<(K-5),size=1<<K;
 const unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 extern __shared__ unsigned mem[];unsigned* slots=mem+(threadIdx.x/32)*32*DEPTH+lane;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*(blockDim.x/32)*32){
  Pair batch=start(tab,begin,org);unsigned used=0,n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);
   #pragma unroll
   for(int j=0;j<pages;j++){
    Pair p=tab->p[32*j+lane];unsigned m[N];GateMask ms[N];
    if constexpr(PLANES==0)windows<K,N>(liftCoord<K>(base.l^p.l,p.h),m);
    else if constexpr(PLANES==1)liftMasks<K,N,5>(liftCoord<K>(base.l^p.l,p.h),m);
    else secondMasks<K,N,5,3>(secondCoord<K>(base.l^p.l,p.h),ms);
    #pragma unroll
    for(int i=0;i<pages;i++){
     Pair q=tab->q[32*i+lane];unsigned bits;
     if constexpr(PLANES==0)bits=winMatch<K,N>(liftCoord<K>(base.h^q.h,q.l),m);
     else if constexpr(PLANES==1)bits=liftMatch<K,N,5>(liftCoord<K>(base.h^q.h,q.l),m);
     else bits=secondMatch<K,N,5,3>(secondCoord<K>(base.h^q.h,q.l),ms);
     while(bits){unsigned col=32*j+__ffs(bits)-1;bits&=bits-1;
      unsigned id=(ix<<(2*K))|((32*i+lane)<<K)|col;
      if(used<DEPTH)slots[32*used++]=id;
      else{Pair v=join(join(base,q),tab->p[col]);verify(v.h,v.l,out);}
     }
    }
   }
   if((ix+1)%BATCH==0||ix+1==n){
    for(int z=0;z<used;z++){unsigned id=slots[z*32];Pair a=join(batch,localBase[id>>(2*K)]);
     Pair v=join(join(a,tab->p[id&(size-1)]),tab->q[(id>>K)&(size-1)]);verify(v.h,v.l,out);}
    used=0;
   }
  }
 }
}
