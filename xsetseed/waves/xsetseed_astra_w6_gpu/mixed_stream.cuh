// Share one compact stream of IDs across the warp. A lane emits one entry per
// ballot pass irrespective of which of the four 32-column strips supplied it.
template<int N,int select,int strategy,int carry,int exact,int bins,int lb=256,int occupancy=1,bool stats=false>
__global__ __launch_bounds__(lb,occupancy) void mixedKernel(const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* __restrict__ out){
 extern __shared__ unsigned queueBuf[];unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 unsigned* queue=queueBuf+(threadIdx.x/32)*64;U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
  Pair batch=start(tab,begin,org);unsigned fill=0,head=0,n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);unsigned bs[4];
   #pragma unroll
   for(int j=0;j<2;j++){
    Pair p=tab->p[32*j+lane];auto a=anchor<6>(base.l^p.l,p.h);unsigned m[N];GroupMap gm[N];mixedMaps<6,N,select,exact>(a,secondCoord<6>(base.l^p.l,p.h),m,gm);unsigned cm=0;
    if constexpr(carry==1)cm=tinyCarry<6>(a.y);if constexpr(carry==2)cm=carryMap<6>(a.y);
    #pragma unroll
    for(int i=0;i<2;i++){Pair q=tab->q[32*i+lane];auto h=anchor<6>(base.h^q.h,q.l);unsigned v=mixedMatch<6,N,select,exact>(h,secondCoord<6>(base.h^q.h,q.l),unsigned(p.h>>58)&1,m,gm);
     if constexpr(carry)v&=__shfl_sync(~0u,cm,h.y&(carry==1?3:15));bs[2*j+i]=v;if constexpr(stats)acc+=__popc(v);
    }
   }
   unsigned a=bs[0]|bs[1],b=bs[2]|bs[3],bits=a|b,dup=(a&b)|(bs[0]&bs[1])|(bs[2]&bs[3]),low=bs[1]|bs[3];
   if(dup){
    #pragma unroll
    for(int i=0;i<4;i++){unsigned z=bs[i]&dup;while(z){unsigned col=__ffs(z)-1;z&=z-1;
      cachedVerify<6,32>(delta,batch,ix,i&1,(i/2)*32+col,lane,out);}}
   }
   bits^=dup;
   if constexpr(strategy==0){
    unsigned live;
    while((live=__ballot_sync(~0u,bits))){
     unsigned col=__ffs(bits)-1,mask=bits&-bits;
     unsigned slot=(bool(b&mask)<<1)|bool(low&mask);unsigned id=(ix<<12)|((lane+32*(slot&1))<<6)|((slot/2)*32+col);
     if(bits){unsigned rank=__popc(live&((1u<<lane)-1));queue[(head+fill+rank)&63]=id;bits^=mask;}
     fill+=__popc(live);__syncwarp();
     if(fill>=32){Pair v=join(batch,delta[queue[(head+lane)&63]]);verify(v.h,v.l,out);head^=32;fill-=32;__syncwarp();}
    }
   }else{
    // The common path packs a whole row into one word and consumes only full warps.
    unsigned live=__ballot_sync(~0u,bits);
    unsigned col=__ffs(bits)-1,mask=bits&-bits,slot=(bool(b&mask)<<1)|bool(low&mask);
    unsigned id=(ix<<12)|((lane+32*(slot&1))<<6)|((slot/2)*32+col);
    if(bits){unsigned rank=__popc(live&((1u<<lane)-1));queue[(head+fill+rank)&63]=id;bits^=mask;}
    fill+=__popc(live);__syncwarp();
    if(fill>=32){Pair v=join(batch,delta[queue[(head+lane)&63]]);verify(v.h,v.l,out);head^=32;fill-=32;__syncwarp();}
    while(bits){col=__ffs(bits)-1;mask=bits&-bits;bits^=mask;slot=(bool(b&mask)<<1)|bool(low&mask);
     cachedVerify<6,32>(delta,batch,ix,slot&1,(slot/2)*32+col,lane,out);}
   }
  }
  if(lane<fill){Pair v=join(batch,delta[queue[(head+lane)&63]]);verify(v.h,v.l,out);}__syncwarp();
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
