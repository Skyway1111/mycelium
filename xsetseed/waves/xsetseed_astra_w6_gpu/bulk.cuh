struct WarpQueue {
 unsigned* ids;unsigned head=0,fill=0,lane;const Pair* delta;Pair batch;Output* out;
 template<int burst> __device__ __forceinline__ void append(unsigned id,unsigned ballot){
  if(id!=~0u)ids[(head+fill+__popc(ballot&((1u<<lane)-1)))&127]=id;
  fill+=__popc(ballot);
  if(fill>=burst){__syncwarp();
   #pragma unroll
   for(int j=0;j<burst;j+=32){Pair v=join(batch,delta[ids[(head+j+lane)&127]]);verify(v.h,v.l,out);}
   fill-=burst;head=(head+burst)&127;
   if constexpr(burst==64)__syncwarp();
  }
 }
 __device__ __forceinline__ void drain(){__syncwarp();for(int i=lane;i<fill;i+=32){Pair v=join(batch,delta[ids[(head+i)&127]]);verify(v.h,v.l,out);}__syncwarp();}
};
template<int N,int group,int scheme,int carry,int burst,int lb,int occ,bool stats=false>
__global__ __launch_bounds__(lb,occ) void bulkKernel(const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* __restrict__ out){
 extern __shared__ unsigned buf[];unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);
  WarpQueue queue{buf+(threadIdx.x/32)*128,0,0,lane,delta,batch,out};
  for(unsigned ix=0;ix<n;ix+=group){unsigned active=0,lab[2+__builtin_ctz(group)]{};
   #pragma unroll
   for(int tile=0;tile<group;tile++){if(ix+tile>=n)break;Pair base=join(batch,localBase[ix+tile]);
    #pragma unroll
    for(int j=0;j<2;j++){Pair p=tab->p[32*j+lane];auto a=anchor<6>(base.l^p.l,p.h);unsigned m[N][2];tuneMaps<6,N,scheme>(a.l,m);
     unsigned cm=0;if constexpr(carry==1)cm=tinyCarry<6>(a.y);if constexpr(carry==2)cm=carryMap<6>(a.y);
     #pragma unroll
     for(int i=0;i<2;i++){Pair q=tab->q[32*i+lane];auto h=anchor<6>(base.h^q.h,q.l);unsigned v=tuneMatch<6,N,scheme>(h.l,m);
      if constexpr(carry)v&=__shfl_sync(~0u,cm,h.y&(carry==1?3:15));if constexpr(stats)acc+=__popc(v);
      unsigned old=active&v;active|=v;unsigned fresh=v^old;int id=4*tile+2*j+i;
      #pragma unroll
      for(int b=0;b<2+__builtin_ctz(group);b++)if(id&(1<<b))lab[b]|=fresh;
      while(old){unsigned col=__ffs(old)-1;old&=old-1;cachedVerify<6,32>(delta,batch,ix+tile,i,32*j+col,lane,out);}
     }
    }
   }
   unsigned live;
   while((live=__ballot_sync(~0u,active))){
    unsigned col=__ffs(active)-1,bit=active&-active;active^=bit;unsigned slot=0;
    #pragma unroll
    for(int b=0;b<2+__builtin_ctz(group);b++)slot|=unsigned(bool(lab[b]&bit))<<b;
    unsigned id=((ix+slot/4)<<12)|((lane+32*(slot&1))<<6)|(32*((slot>>1)&1)+col);
    queue.append<burst>(bit?id:~0u,live);
   }
  }
  queue.drain();
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
template<int K,int N,int C,int burst,int occ,bool stats=false>
__global__ __launch_bounds__(1<<K,occ) void bulkShared(const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* __restrict__ out){
 constexpr int size=1<<K,lp=size/32;__shared__ unsigned win[2][N*128*lp],cm[2][32][lp],ids[lp][128];
 unsigned row=threadIdx.x,lane=row&31;Pair p=tab->p[row],q=tab->q[row];U acc=0;
 for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);WarpQueue queue{ids[row/32],0,0,lane,delta,batch,out};
  for(unsigned ix=0;ix<n;ix++){Pair base=join(batch,localBase[ix]);U l=base.l^p.l,h=base.h^q.h;
   auto tbl=win[ix&1];writeGroup<K,N,lp>(secondCoord<K>(l,p.h),tbl,row/32);
   if constexpr(C)cm[ix&1][lane][row/32]=C==1?tinyCarry<K>(unsigned(mid(l))):carryMap<K>(unsigned(mid(l)));
   __syncthreads();unsigned bits[lp];readGroup<K,N,lp>(secondCoord<K>(h,q.l),tbl,bits);
   unsigned active=0,lab[K-5]{};
   #pragma unroll
   for(int j=0;j<lp;j++){unsigned v=bits[j];if constexpr(C)v&=cm[ix&1][unsigned(mid(h))&(C==1?3:((1<<(10-K))-1))][j];
    if constexpr(stats)acc+=__popc(v);unsigned old=active&v;active|=v;unsigned fresh=v^old;
    #pragma unroll
    for(int b=0;b<K-5;b++)if(j&(1<<b))lab[b]|=fresh;
    while(old){unsigned col=__ffs(old)-1;old&=old-1;cachedVerify<K,32>(delta,batch,ix,row/32,32*j+col,lane,out);}
   }
   unsigned live;
   while((live=__ballot_sync(~0u,active))){unsigned col=__ffs(active)-1,bit=active&-active;active^=bit;
    #pragma unroll
    for(int b=0;b<K-5;b++)col|=unsigned(bool(lab[b]&bit))<<(5+b);
    unsigned id=((ix*size+row)<<K)|col;queue.append<burst>(bit?id:~0u,live);
   }
  }
  queue.drain();
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
