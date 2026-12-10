// Four independent two-bit violation counters occupy each unsigned i8 dot.
// Even and odd left lanes of each group of eight already have the required bit spacing.
template<int K,int N,int chunks,int F> struct TensorAxis{
 static constexpr int count=chunks==1?(F==0?16:8):(chunks==2?(F==0?32:16):32);
 static constexpr int offset=F==0?0:(chunks==1?16+(F-1)*8:chunks==2?32+(F-1)*16:32*F);
 using P=WPhase<K,F,N>;
};
template<int K,int chunks,int F=0> __device__ __forceinline__ void tensorLeft(Extra a,unsigned char* table,unsigned row){
 using D=TensorAxis<K,3,chunks,F>;using P=typename D::P;constexpr int B=__builtin_ctz(D::count);
 unsigned lane=threadIdx.x&31,bin=P::tag(a.l)>>(32-B),m=~0u;
 #pragma unroll
 for(int j=0;j<B;j++){unsigned z=__ballot_sync(~0u,bin&(1<<j));m&=(lane&(1<<j))?z:~z;}
 if(lane<D::count){
  #pragma unroll
  for(int j=0;j<4;j++)table[((row/32)*4+j)*chunks*32+D::offset+lane]=m>>(8*j);
 }
 if constexpr(F<2)tensorLeft<K,chunks,F+1>(a,table,row);
}
template<int K,int chunks,int F=0> __device__ __forceinline__ void tensorRight(Extra a,unsigned(&words)[chunks]){
 using D=TensorAxis<K,3,chunks,F>;using P=typename D::P;constexpr int B=__builtin_ctz(D::count);
 constexpr U maxleft=(P::plus>P::minus?P::plus:P::minus)*((1<<K)-1);
 unsigned r=P::halfwidth(a.gamma)+P::noise+unsigned(maxleft>>(34-K))+2,t=P::tag(a.l)-P::off;
 unsigned lo=(t-r)>>(32-B),hi=(t+r)>>(32-B),n=((hi-lo)&(D::count-1))+1;
 unsigned mask=(n==32?~0u:(1u<<n)-1u);
 unsigned allowed=(mask<<lo)|(mask>>((D::count-lo)&31));constexpr unsigned field=unsigned((1ull<<D::count)-1);
 words[D::offset/32]|=((~allowed)&field)<<(D::offset%32);
 if constexpr(F<2)tensorRight<K,chunks,F+1>(a,words);
}
__device__ __forceinline__ unsigned spread4(unsigned x){return ((x&15)*0x204081u)&0x01010101;}
__device__ __forceinline__ void mma(unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1,unsigned(&d)[4]){
 asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":
 "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
template<int K,int chunks,int panels,bool stats=false> __global__ void tensorKernel(const Tables* __restrict__ tab,Pair org,U tiles,Output* out){
 constexpr int size=1<<K;constexpr int warps=panels/32;
 __shared__ __align__(16) unsigned char left[2][size/8*32*chunks];
 __shared__ unsigned right[2][chunks][size];
 unsigned tid=threadIdx.x,lane=tid&31,g=lane>>2,f=lane&3;U acc=0;
 for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){Pair base=join(batch,localBase[ix]);auto l=left[ix&1];auto r=right[ix&1];
   for(unsigned row=tid;row<size;row+=panels){
    Pair p=tab->p[row],q=tab->q[row];tensorLeft<K,chunks>(anchor<K>(base.l^p.l,p.h),l,row);
    unsigned w[chunks]{};tensorRight<K,chunks>(anchor<K>(base.h^q.h,q.l),w);
    #pragma unroll
    for(int c=0;c<chunks;c++)r[c][row]=w[c];
   }
   __syncthreads();
   #pragma unroll
   for(unsigned tile=tid/32;tile<size*size/512;tile+=warps){
    unsigned colBase=(tile/(size/8))*64,rowBase=(tile%(size/8))*8,d[4]{};
    #pragma unroll
    for(int c=0;c<chunks;c++){
     auto a=(const unsigned*)(l+((colBase/8+g/2)*chunks+c)*32)+f;
     unsigned b=r[c][rowBase+g]>>(4*f),shift=g&1;
     mma((a[0]>>shift)&0x55555555u,(a[4*chunks*8]>>shift)&0x55555555u,
         (a[4]>>shift)&0x55555555u,(a[4*chunks*8+4]>>shift)&0x55555555u,spread4(b),spread4(b>>16),d);
    }
    unsigned a=__byte_perm(d[0],d[1],0x0040),b=__byte_perm(d[2],d[3],0x0040),v=__byte_perm(a,b,0x5410);
    unsigned live=~(v|(v>>1))&0x55555555;
    if constexpr(stats)acc+=__popc(live);
    while(live){unsigned id=__ffs(live)-1;live&=live-1;unsigned cell=id>>3;
     unsigned col=colBase+(g/2)*8+(g&1)+(cell/2)*32+(id&6),row=rowBase+2*f+(cell&1);
     Pair v=join(join(base,tab->p[col]),tab->q[row]);verify(v.h,v.l,out);
    }
   }
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!lane)atomicAdd(&out->leaves,acc);}
}
