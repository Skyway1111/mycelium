template<int K,int N,int MODE,bool STATS=false>
__global__ void packedTile(const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
 constexpr int pages=1<<(K-5),size=1<<K,cap=256;
 unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 extern __shared__ unsigned storage[];unsigned* queue=storage+(threadIdx.x/32)*cap;
 U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*(blockDim.x/32)*32){
  Pair batch=start(tab,begin,org);
  for(unsigned ix=0;ix<min(32ull,tiles-begin);ix++){
   Pair base=join(batch,localBase[ix]);unsigned bs[pages][pages];
   #pragma unroll
   for(int j=0;j<pages;j++){
    Pair p=tab->p[32*j+lane];unsigned m[N];GateMask ms[N];
    if constexpr(MODE==0)windows<K,N>(liftCoord<K>(base.l^p.l,p.h),m);
    if constexpr(MODE==1)liftMasks<K,N,5>(liftCoord<K>(base.l^p.l,p.h),m);
    if constexpr(MODE==2||MODE==3)secondMasks<K,N,5,MODE==2?3:4>(secondCoord<K>(base.l^p.l,p.h),ms);
    #pragma unroll
    for(int i=0;i<pages;i++){
     Pair q=tab->q[32*i+lane];
     if constexpr(MODE==0)bs[j][i]=winMatch<K,N>(liftCoord<K>(base.h^q.h,q.l),m);
     if constexpr(MODE==1)bs[j][i]=liftMatch<K,N,5>(liftCoord<K>(base.h^q.h,q.l),m);
     if constexpr(MODE==2||MODE==3)bs[j][i]=secondMatch<K,N,5,MODE==2?3:4>(secondCoord<K>(base.h^q.h,q.l),ms);
    }
   }
   unsigned n=0;
   #pragma unroll
   for(int j=0;j<pages;j++){
    #pragma unroll
    for(int i=0;i<pages;i++)n+=__popc(bs[j][i]);
   }
   if constexpr(STATS)acc+=n;
   unsigned sum=n;
   #pragma unroll
   for(int d=1;d<32;d*=2){unsigned val=__shfl_up_sync(~0u,sum,d);if(lane>=d)sum+=val;}
   unsigned total=__shfl_sync(~0u,sum,31),dst=sum-n;
   #pragma unroll
   for(int j=0;j<pages;j++){
    #pragma unroll
    for(int i=0;i<pages;i++){
     unsigned bits=bs[j][i];
     while(bits){unsigned col=32*j+__ffs(bits)-1;bits&=bits-1;unsigned id=((32*i+lane)<<K)|col;
      if(dst<cap)queue[dst]=id;else{Pair v=join(join(base,tab->p[col]),tab->q[id>>K]);verify(v.h,v.l,out);}
      dst++;
     }
    }
   }
   __syncwarp();
   for(unsigned z=lane;z<min(total,cap+0u);z+=32){unsigned id=queue[z];Pair v=join(join(base,tab->p[id&(size-1)]),tab->q[id>>K]);verify(v.h,v.l,out);}
   __syncwarp();
  }
 }
 if constexpr(STATS){for(int i=16;i;i>>=1)acc+=__shfl_down_sync(~0u,acc,i);if(!lane)atomicAdd(&out->leaves,acc);}
}
