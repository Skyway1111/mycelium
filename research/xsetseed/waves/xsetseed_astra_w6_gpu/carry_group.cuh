template<int L,int H,int N,int style,int carry,bool stats=false>
__global__ void carryGroup(const Tables* __restrict__ tab,Pair org,U tiles,Output* __restrict__ out){
 constexpr int K=L>H?L:H,lp=1<<(L-5),left=1<<L,right=1<<H,threads=left>right?left:right;
 __shared__ unsigned win[2][N*128*lp];
 __shared__ unsigned lo[2][left]; 
 unsigned row=threadIdx.x;Pair p=tab->p[row&(left-1)],q=tab->q[row&(right-1)];
 U acc=0;
 for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
  Pair batch=start(tab,begin,org);unsigned n=min(32ull,tiles-begin);
  for(unsigned ix=0;ix<n;ix++){
   Pair base=join(batch,localBase[ix]);
   unsigned *buf=win[ix&1]; if(row<left)lo[ix&1][row]=packLow<K>(base.l^p.l);if(row<left)writeGroup<K,N,lp>(secondCoord<K>(base.l^p.l,p.h),buf,row/32);
   unsigned c=0;
   if constexpr(false){__shared__ unsigned cmap[2][32][lp];if(row<left)cmap[ix&1][row&31][row/32]=carryMap<K>(unsigned(mid(base.l^p.l)));
    __syncthreads();if(row<right)c=cmap[ix&1][unsigned(mid(base.h^q.h))&((1<<(10-K))-1)][0];
   }else __syncthreads();
   if(row<right){
    unsigned bits[lp];U h=base.h^q.h; unsigned ha=packLow<K>(h);readGroup<K,N,lp>(secondCoord<K>(h,q.l),buf,bits);
    if constexpr(false)bits[0]&=c;
    if constexpr(stats)for(unsigned v:bits)acc+=__popc(v);
    if constexpr(style==0){
     #pragma unroll
     for(int i=0;i<lp;i++)while(bits[i]){unsigned col=i*32+__ffs(bits[i])-1;bits[i]&=bits[i]-1;
      auto b=tab->p[col];liftedLeaf<K,carry>(base,q,b,lo[ix&1][col],ha,out);}
    }else{
     unsigned active=0,dup=0,label[K-5]{};
     #pragma unroll
     for(int i=0;i<lp;i++){dup|=bits[i]&active;active|=bits[i];
      #pragma unroll
      for(int b=0;b<L-5;b++)if(i&(1<<b))label[b]|=bits[i];
     }
     active^=dup;
     while(active){unsigned col=__ffs(active)-1,bit=active&-active;active^=bit;
      #pragma unroll
      for(int b=0;b<L-5;b++)col|=unsigned(bool(bit&label[b]))<<(5+b);
      auto v=tab->p[col];liftedLeaf<K,carry>(base,q,v,lo[ix&1][col],ha,out);
     }
     if(dup){
      #pragma unroll
      for(int i=0;i<lp;i++){unsigned d=bits[i]&dup;while(d){unsigned col=i*32+__ffs(d)-1;d&=d-1;
       auto v=tab->p[col];liftedLeaf<K,carry>(base,q,v,lo[ix&1][col],ha,out);}}
     }
    }
   }
  }
 }
 if constexpr(stats){for(int d=16;d;d>>=1)acc+=__shfl_down_sync(~0u,acc,d);if(!(row&31))atomicAdd(&out->leaves,acc);}
}
