template<int F,int N,int SCHEME> struct FastPhase{
 static constexpr unsigned q=F==0?15289:(F==1?304715:(F==2?(N==3?926883:(SCHEME&1?12738:317453)):1838477));
 static constexpr unsigned r=unsigned(radius(6,q)>>27)+q+3;
 static constexpr U m=1ull<<58;
 static constexpr unsigned off=unsigned((U(q)*center)>>27);
 static constexpr unsigned b(int shift){return (((U(q)*I1<<(58-shift))+(m>>1))>>58)&1;}
 static constexpr unsigned all=b(0)^b(27)^b(54),lo=b(54),midbit=b(54)^b(27);
 static constexpr unsigned chooseBins(){
  unsigned best=32,width=1+((2ull*r*32+0xffffffffull)>>32);
  if constexpr(SCHEME&2){
   for(unsigned n=16;n<32;n++){unsigned w=1+((2ull*r*n+0xffffffffull)>>32);
    if(w*best<width*n){best=n;width=w;}}
  }
  return best;
 }
 static constexpr unsigned bins=chooseBins(),width=1+((2ull*r*bins+0xffffffffull)>>32);
 __device__ static __forceinline__ unsigned tag(Lifted p){
  unsigned corr=0;if constexpr(all)corr=p.z0^p.cross;if constexpr(midbit)corr^=p.z1;if constexpr(lo)corr^=p.z2;
  return p.value*q^(corr&0x80000000u);
 }
 __device__ static __forceinline__ unsigned bin(unsigned t){if constexpr(bins==32)return t>>27;else return __umulhi(t,bins);}
 __device__ static __forceinline__ unsigned map(Lifted x){
  unsigned lane=threadIdx.x&31,p=prefix<5>(bin(tag(x)));
  unsigned source=lane<width?lane+bins-width:lane-width;
  return p^__shfl_sync(~0u,p,source)^unsigned(-int(lane<width));
 }
};
template<int F,int N,int S> __device__ __forceinline__ void intersect4(Lifted p0,Lifted p1,Lifted q0,Lifted q1,unsigned(&bits)[4]){
 using T=FastPhase<F,N,S>;
 unsigned m0=T::map(p0),m1=T::map(p1),i0=T::bin(T::tag(q0)-T::off+T::r),i1=T::bin(T::tag(q1)-T::off+T::r);
 unsigned w0=__shfl_sync(~0u,m0,i0),w1=__shfl_sync(~0u,m1,i0),w2=__shfl_sync(~0u,m0,i1),w3=__shfl_sync(~0u,m1,i1);
 if constexpr(F==0){bits[0]=w0;bits[1]=w1;bits[2]=w2;bits[3]=w3;}
 else{bits[0]&=w0;bits[1]&=w1;bits[2]&=w2;bits[3]&=w3;}
 if constexpr(F+1<N)intersect4<F+1,N,S>(p0,p1,q0,q1,bits);
}
template<int N,int S,int LOG,bool STATS=false>
__global__ void fast64(const Tables* __restrict__ tab,Pair org,U tiles,Output* __restrict__ out){
 constexpr unsigned step=1u<<LOG,sz=7+LOG;
 unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 Pair p0=tab->p[lane],p1=tab->p[lane+32],q0=tab->q[lane],q1=tab->q[lane+32];U acc=0;
 for(U begin=U(warp)*32;begin<tiles;begin+=U(gridDim.x)*(blockDim.x/32)*32){
  Pair batch=start(tab,begin,org);U stack=1;unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);unsigned bs[4];
   intersect4<0,N,S>(liftCoord<6>(base.l^p0.l,p0.h),liftCoord<6>(base.l^p1.l,p1.h),
                     liftCoord<6>(base.h^q0.h,q0.l),liftCoord<6>(base.h^q1.h,q1.l),bs);
   #pragma unroll
   for(int slot=0;slot<4;slot++){
    unsigned bits=bs[slot];if constexpr(STATS)acc+=__popc(bits);
    while(bits){unsigned col=__ffs(bits)-1;bits&=bits-1;
     unsigned id=((ix&(step-1))<<7)|(32*slot+col);
     if(stack>>(64-sz)){Pair v=join(join(base,slot&2?q1:q0),tab->p[id&63]);verify(v.h,v.l,out);}
     else stack=(stack<<sz)|id;
    }
   }
   if((ix+1)%step==0||ix+1==n){while(stack!=1){unsigned id=unsigned(stack);stack>>=sz;
    Pair a=join(batch,localBase[(ix&~(step-1))|((id>>7)&(step-1))]);
    Pair v=join(join(a,id&64?q1:q0),tab->p[id&63]);verify(v.h,v.l,out);
   }}
  }
 }
 if constexpr(STATS){for(int i=16;i;i>>=1)acc+=__shfl_down_sync(~0u,acc,i);if(!lane)atomicAdd(&out->leaves,acc);}
}
