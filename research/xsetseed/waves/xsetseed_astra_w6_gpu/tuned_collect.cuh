// One common row verifier per tile. Each exceptional column is cleared from all
// but its first mask, so a column label represents exactly one pending pair.
template<int L,int H,int N,int group,int style,int carry,int mode=0,int B=5,bool stats=false,int lb=512,int occ=1>
__global__ __launch_bounds__(lb,occ) void tunedCollect(const Tables* __restrict__ tab,Pair org,U tiles,Output* __restrict__ out){
 constexpr int K=L>H?L:H,lp=1<<(L-5),hp=1<<(H-5),slots=lp*hp,slotbits=L+H-10;
 unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
  Pair batch=start(tab,begin,org);int n=min(32ull,tiles-begin);
  for(int ix=0;ix<n;ix+=group){
   unsigned pending=0,labels[slotbits+3]{},active=0;U queue=0;
   #pragma unroll
   for(int tile=0;tile<group;tile++){
    if(ix+tile>=n)break;
    Pair base=join(batch,localBase[ix+tile]);
    #pragma unroll
    for(int j=0;j<lp;j++){
     Pair p=tab->p[32*j+lane];auto a=anchor<K>(base.l^p.l,p.h);
     unsigned tm[N][2];unsigned m[N][3];DualMap dm[N];GroupMap gm[N];if constexpr(mode>=5)tuneMaps<K,N,mode-5>(a.l,tm);else if constexpr(mode==4)groupMaps<K,N,32>(secondCoord<K>(base.l^p.l,p.h),gm);else if constexpr(mode==3)dualMaps<K,N>(joint<K>(base.l^p.l,p.h),dm);else maps<K,N,B,mode>(a,m);
     unsigned cmap=0;if constexpr(carry&1)cmap=carryMap<K>(a.y);
     #pragma unroll
     for(int i=0;i<hp;i++){
      Pair q=tab->q[32*i+lane];auto h=anchor<K>(base.h^q.h,q.l);
      unsigned bits;if constexpr(mode>=5)bits=tuneMatch<K,N,mode-5>(h.l,tm);else if constexpr(mode==4)bits=groupMatch<K,N,32>(secondCoord<K>(base.h^q.h,q.l),unsigned(p.h>>(64-K))&1,gm);else if constexpr(mode==3)bits=dualMatch<K,N>(joint<K>(base.h^q.h,q.l),dm);else bits=queryMap<K,N,B,mode>(h,m);
      if constexpr(carry&1)bits&=__shfl_sync(~0u,cmap,h.y&((1<<(10-K))-1));
      if constexpr(stats)acc+=__popc(bits);
      unsigned slot=(tile*lp+j)*hp+i,extra;
      if constexpr(style==0){
       extra=bits&pending;unsigned fresh=bits&~pending;pending|=bits;
       #pragma unroll
       for(int b=0;b<slotbits+3;b++)if((slot>>b)&1)labels[b]|=fresh;
      }else{
       extra=bits&(bits-1);unsigned col=__ffs(bits)-1;
       if constexpr(style==1){if(bits)queue=(queue<<5)|(col&31);active|=unsigned(bool(bits))<<(group*slots-1-slot);}
       if constexpr(style==2){queue|=U(col&31)<<(5*slot);active|=unsigned(bool(bits))<<slot;}
       if constexpr(style==3){if(bits)queue=(queue<<(5+slotbits+__builtin_ctz(group)))|(slot*32+col);}
      }
      while(extra){unsigned col=__ffs(extra)-1;extra&=extra-1;leaf<carry&2>(join(join(base,q),tab->p[32*j+col]),out);}
     }
    }
   }
   if constexpr(style==0){
    while(pending){unsigned bit=pending&-pending,col=__ffs(pending)-1,slot=0;pending^=bit;
     #pragma unroll
     for(int b=0;b<slotbits+3;b++) slot|=unsigned(bool(labels[b]&bit))<<b;
     Pair a=join(batch,localBase[ix+slot/slots]),q=tab->q[32*(slot&(hp-1))+lane];
     leaf<carry&2>(join(join(a,q),tab->p[32*((slot/hp)&(lp-1))+col]),out);
    }
   }else if constexpr(style<=2){
    while(active){unsigned idx=__ffs(active)-1;active&=active-1;unsigned slot=style==1?group*slots-1-idx:idx;
     unsigned col;if constexpr(style==1){col=queue&31;queue>>=5;}else col=(queue>>(5*slot))&31;
     Pair a=join(batch,localBase[ix+slot/slots]),q=tab->q[32*(slot&(hp-1))+lane];
     leaf<carry&2>(join(join(a,q),tab->p[32*((slot/hp)&(lp-1))+col]),out);
    }
   }
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
