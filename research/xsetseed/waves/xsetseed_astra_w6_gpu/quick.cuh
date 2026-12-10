__device__ __noinline__ void recordExact(U h,U l,Output* out){
 U u=undo(l*I1);if(undo(h*I1)==u+G){U i=atomicAdd(&out->count,1ull);if(i<256)out->seeds[i]=u;}
}
__device__ __forceinline__ void confirm(Pair v,Output* out){
 U h=mid(v.h),l=mid(v.l);
 if(unsigned(((h-l)*I1-(center-bound))>>32)<=unsigned(2*bound>>32))recordExact(h,l,out);
}
template<int K> __device__ __forceinline__ unsigned tinyCarry(unsigned y){
 unsigned lane=threadIdx.x&31;
 unsigned p0=__ballot_sync(~0u,y&1),p1=__ballot_sync(~0u,y&2);
 // Forbidden two-bit pair has left residue 2-right modulo four.
 unsigned opposite=(2-lane)&3;
 return (p0^unsigned(-int(opposite&1)))|(p1^unsigned(-int(opposite>>1)));
}
template<int K,int N,int bins,int F=0> __device__ __forceinline__ void fixedMaps(Lifted a,unsigned(&m)[N]){
 using P=LiftPhase<K,F,N>;unsigned lane=threadIdx.x&31;
 constexpr unsigned span=(2ull*P::r*bins+0xffffffffull)>>32;
 unsigned t=P::tag(a),idx=bins==32?t>>27:__umulhi(t,bins),p=prefix<bins==16?4:5>(idx);
 m[F]=p^__shfl_sync(~0u,p,((lane%bins)+bins-span-1)%bins)^unsigned(-int((lane%bins)<=span));
 if constexpr(F+1<N)fixedMaps<K,N,bins,F+1>(a,m);
}
template<int K,int N,int bins,int F=0> __device__ __forceinline__ unsigned fixedMatch(Lifted a,unsigned(&m)[N]){
 using P=LiftPhase<K,F,N>;unsigned t=P::tag(a)-P::off+P::r;unsigned b=__shfl_sync(~0u,m[F],bins==32?t>>27:__umulhi(t,bins));
 if constexpr(F+1<N)b&=fixedMatch<K,N,bins,F+1>(a,m);return b;
}
template<int way,int group,int N,int bins,int cr,int mode,int lb=256,int occupancy=1,bool stats=false>
__global__ __launch_bounds__(lb,occupancy) void quick(const Tables* __restrict__ tab,Pair org,U tiles,Output* __restrict__ out){
 constexpr int slots=4*group,bits=2+__builtin_ctz(group);
 __shared__ Pair ps[64],qs[64],origins[32];unsigned tid=threadIdx.x;
 for(int i=tid;i<64;i+=blockDim.x){ps[i]=tab->p[i];qs[i]=tab->q[i];if(i<32)origins[i]=localBase[i];}
 __syncthreads();unsigned lane=tid&31,warp=(blockIdx.x*blockDim.x+tid)/32;U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix+=group){
   unsigned active=0,dup=0,label[bits]{},rows[slots],anySpill=0; 
   #pragma unroll
   for(int tile=0;tile<group;tile++){
    Pair base=join(batch,localBase[ix+tile]);
    #pragma unroll
    for(int j=0;j<2;j++){
     Pair p=ps[32*j+lane];auto a=anchor<6>(base.l^p.l,p.h);unsigned m[N],wm[N][4];unsigned cm=0;
     if constexpr(mode==1)bitMaps<6,N>(a,wm);else fixedMaps<6,N,bins>(a.l,m);
     if constexpr(cr==1)cm=tinyCarry<6>(a.y);if constexpr(cr==2)cm=carryMap<6>(a.y);
     #pragma unroll
     for(int i=0;i<2;i++){
      Pair q=qs[32*i+lane];auto h=anchor<6>(base.h^q.h,q.l);unsigned v;
      if constexpr(mode==1)v=bitMatch<6,N>(h,wm);else v=fixedMatch<6,N,bins>(h.l,m);
      if constexpr(cr)v&=__shfl_sync(~0u,cm,h.y&(cr==1?3:15));
      if(ix+tile>=n)v=0;
      if constexpr(stats)acc+=__popc(v);
      int slot=tile*4+j*2+i;unsigned overlap=active&v;active|=v;
      if constexpr(way==0){rows[slot]=overlap;anySpill|=overlap;v^=overlap;}
      if constexpr(way==1){rows[slot]=v;dup|=overlap;}
      #pragma unroll
      for(int b=0;b<bits;b++)if(slot&(1<<b))label[b]|=v;

     }
    }
   }
   if constexpr(way==1)active^=dup;
   while(active){unsigned col=__ffs(active)-1,bit=active&-active;active^=bit;unsigned slot=0;
    #pragma unroll
    for(int b=0;b<bits;b++)slot|=unsigned(bool(label[b]&bit))<<b;
    Pair a=join(batch,origins[ix+slot/4]);Pair v=join(join(a,qs[32*(slot&1)+lane]),ps[32*((slot>>1)&1)+col]);confirm(v,out);
   }
   if((way==1?dup:anySpill)){
    #pragma unroll 1
    for(int slot=0;slot<slots;slot++){unsigned z=rows[slot];if constexpr(way==1)z&=dup;
     while(z){unsigned col=__ffs(z)-1;z&=z-1;Pair a=join(batch,origins[ix+slot/4]);
      confirm(join(join(a,qs[32*(slot&1)+lane]),ps[32*((slot>>1)&1)+col]),out);}
    }
   }
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
