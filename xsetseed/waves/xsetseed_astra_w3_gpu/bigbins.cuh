template<int K,int N,int B,int F=0> __device__ __forceinline__ void writePrefixes(Lifted l,unsigned *table,int page,unsigned lane){
 using P=LiftPhase<K,F,N>;constexpr int pages=1<<(K-5),bins=1<<B;unsigned bin=P::tag(l)>>(32-B),low=prefix<5>(bin&31);
 unsigned p5=__ballot_sync(~0u,bin&32u),p6=0;if constexpr(B==7)p6=__ballot_sync(~0u,bin&64u);
 #pragma unroll
 for(int h=0;h<bins/32;h++){
  unsigned p=h&1?(low|~p5):(low&~p5);
  if constexpr(B==7)p=h&2?(p|~p6):(p&~p6);
  table[F*bins*pages+(32*h+lane)*pages+page]=p;
 }
 if constexpr(F+1<N)writePrefixes<K,N,B,F+1>(l,table,page,lane);
}
template<int P> __device__ __forceinline__ void vecRead(unsigned* src,unsigned(&x)[P]){
 if constexpr(P==2){uint2 a=*(uint2*)src;x[0]=a.x;x[1]=a.y;}
 if constexpr(P>=4){
  #pragma unroll
  for(int j=0;j<P;j+=4){uint4 a=*(uint4*)(src+j);x[j]=a.x;x[j+1]=a.y;x[j+2]=a.z;x[j+3]=a.w;}
 }
}
template<int K,int N,int B,int F=0> __device__ __forceinline__ void readPrefixes(Lifted h,unsigned* table,unsigned(&bits)[1<<(K-5)]){
 using P=LiftPhase<K,F,N>;constexpr unsigned pages=1<<(K-5),bins=1<<B;unsigned t=P::tag(h)-P::off,lo=(((t-P::r)>>(32-B))-1)&(bins-1),hi=(t+P::r)>>(32-B);
 unsigned a[pages],b[pages];vecRead(table+(F*bins+lo)*pages,a);vecRead(table+(F*bins+hi)*pages,b);
 #pragma unroll
 for(int i=0;i<pages;i++){unsigned live=a[i]^b[i]^unsigned(-int(lo>=hi));if constexpr(F==0)bits[i]=live;else bits[i]&=live;}
 if constexpr(F+1<N)readPrefixes<K,N,B,F+1>(h,table,bits);
}
template<int K,int N,int B> __global__ void gridKernel(const Tables* tab,Pair org,U tiles,Output* out){
 constexpr int size=1<<K,pages=size/32;unsigned row=threadIdx.x;__shared__ unsigned table[(1<<B)*pages*N];
 Pair p=tab->p[row],q=tab->q[row];
 for(U startTile=U(blockIdx.x)*32;startTile<tiles;startTile+=U(gridDim.x)*32){Pair batch=start(tab,startTile,org);
  for(int ix=0;ix<min(32ull,tiles-startTile);ix++){Pair base=join(batch,localBase[ix]),v=join(base,q);
   writePrefixes<K,N,B>(liftCoord<K>(base.l^p.l,p.h),table,row/32,row&31);__syncthreads();
   unsigned bits[pages];readPrefixes<K,N,B>(liftCoord<K>(v.h,q.l),table,bits);__syncthreads();
   #pragma unroll
   for(int j=0;j<pages;j++)while(bits[j]){int col=32*j+__ffs(bits[j])-1;bits[j]&=bits[j]-1;Pair other=tab->p[col];verify(v.h^other.h,v.l^other.l,out);}
  }
 }
}
