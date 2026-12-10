__device__ U forward(U v){v=(v^(v>>30))*K1;return (v^(v>>27))*K2;}
__device__ U prng(U v){v=forward(v);return v^(v>>31);}
template<int K,int N> __global__ void auditKernel(unsigned* errs){
 unsigned id=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31,rot=(id>>5)&31,other=id^rot;
 constexpr U top=~0ull<<(64-K);U u=prng(G*id),u2=prng(G*other);
 U ph=prng(id+1838477ull)&top,ql=prng(id+317453ull)&top;
 U l=forward(u)^(prng(other+317453ull)&top),h=forward(u2+G)^(prng(other+1838477ull)&top);
 Lifted left=liftCoord<K>(l,ph),right=liftCoord<K>(h,ql);
 unsigned m[N];windows<K,N>(left,m);unsigned live=winMatch<K,N>(right,m);
 if(!(live&(1u<<(lane^rot))))atomicAdd(errs,1);
 if constexpr(K==6&&N==4){
  unsigned expected=~0u;
  #pragma unroll
  for(int i=0;i<N;i++){
   U q=i==0?15289:i==1?304715:i==2?317453:1838477;
   unsigned tag[2];U half=1ull<<(64-K);
   #pragma unroll
   for(int t=0;t<2;t++){U z=(t?h:l)*I2,y=z^(z>>27)^(z>>54),cross=t?ql:ph,c=y&~(top|(top>>27)|(top>>54));
    unsigned parity=0;
    #pragma unroll
    for(int j=0;j<=54;j+=27){
     U coef=q*I1<<(64-K-j);parity^=unsigned((coef+half/2)>>(64-K))&unsigned((y>>(64-K-j))^(cross>>(64-K)))&1;
    }
    tag[t]=unsigned((c*I1)>>(33-K))*unsigned(q)^(parity<<31);
   }
   U rb=q*bound;
   for(int j=27;j<=54;j+=27){U e=(q*I1<<(64-K-j))&(half-1);rb+=((1ull<<K)-1)*min(e,(-e)&(half-1));}
   unsigned rad=unsigned(rb>>(33-K))+q+3,span=(2ull*rad+(1u<<27)-1)>>27;
   unsigned last=(tag[1]-unsigned((q*center)>>(33-K))-rad+(span<<27))>>27,keep=0;
   for(unsigned j=0;j<32;j++){unsigned bin=__shfl_sync(~0u,tag[0],j)>>27;keep|=unsigned(((last-bin)&31)<=span)<<j;}
   expected&=keep;
  }
  unsigned wrong=__popc(expected^live);if(wrong)atomicAdd(errs+1,wrong);
 }
}
int audit(){
 unsigned *dev;CK(cudaMalloc(&dev,2*sizeof(unsigned)));unsigned total=0;
 for(int k=5;k<=8;k++){CK(cudaMemset(dev,0,2*sizeof(unsigned)));
  switch(k){case 5:auditKernel<5,3><<<8192,256>>>(dev);break;case 6:auditKernel<6,4><<<8192,256>>>(dev);break;
  case 7:auditKernel<7,4><<<8192,256>>>(dev);break;case 8:auditKernel<8,2><<<8192,256>>>(dev);break;}
  unsigned errors[2];CK(cudaMemcpy(errors,dev,sizeof(errors),cudaMemcpyDeviceToHost));total+=errors[0]+errors[1];
  printf("{\"k\":%d,\"plantings\":2097152,\"misses\":%u,\"scalar_pair_masks\":%u,\"mask_errors\":%u}\n",k,errors[0],k==6?67108864:0,errors[1]);
 }
 Basis scratch{};Device gpu(scratch,spec("C6645"));Tables t{};Model f(64);std::array<U,64> seeds;U seed=75241;
 for(int i=0;i<64;i++){t.p[i].h=randword(seed)&(~0ull<<58);t.q[i].l=randword(seed)&(~0ull<<58);}
 for(int i=0;i<64;i++){U u=seeds[i]=randword(seed);int row=i^39;t.p[i].l=f.f(u)^t.q[row].l;t.q[row].h=f.f(u+G)^t.p[i].h;}
 CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.clear();gpu.launch({},1,128,1);auto a=gpu.result();
 std::sort(seeds.begin(),seeds.end());if(a.count<=256)std::sort(a.seeds,a.seeds+a.count);
 bool mismatch=a.count!=64||!std::equal(seeds.begin(),seeds.end(),a.seeds);total+=mismatch;
 for(int i=0;i<64;i++){t.p[i]={0,f.f(123)};t.q[i]={f.f(123+G),0};}
 CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.clear();gpu.launch({},32,128,1);a=gpu.result();total+=a.count!=131072;
 printf("{\"permuted_hits_expected\":64,\"permuted_set_mismatch\":%d,\"dense_queue_expected\":131072,\"dense_queue_hits\":%llu}\n",int(mismatch),a.count);
 CK(cudaFree(dev));return !!total;
}
