#include "kernel.cuh"
#include "registers.cuh"
#include "wave.cuh"
#include "extra.cuh"
#include "grouped.cuh"
#include "collect.cuh"
#include "shared.cuh"
#include "high.cuh"
#include "wrapped.cuh"
#include "quick.cuh"
#include "cache.cuh"
#include "stream.cuh"
#include "stream_fast.cuh"
#include <iostream>
#include <tuple>
#include "matrix.hpp"
struct Spec {int l,h,n,b;char type;};
Spec spec(const std::string& method){
 if(method=="general")return {8,0,0,0,'g'};
 if(method.size()!=5)throw std::runtime_error("method example F6645");
 Spec s{method[1]-'0',method[2]-'0',method[3]-'0',method[4]-'0',method[0]};
 if(s.l<5||s.l>8||s.h<5||s.h>8)throw std::runtime_error("invalid rectangle");
 return s;
}
Basis chart(const Basis& orig,Spec& s){
 if(s.type=='g')return orig;
 if(s.l==s.h){Split g(64,s.l,orig);if(!g.shared)return g.axes;}
 s=spec("general");return orig;
}
struct Device{
 Tables* tab;Pair *delta;Output* out;int sm;Spec s;
 Device(const Basis& basis,Spec spec):s(spec){
  setupCarry();setupWrapped();Tables t{};int inner=s.l+s.h;
  for(int i=0;i<(1<<s.l);i++)t.p[i]=at(basis,i);
  for(int i=0;i<(1<<s.h);i++)t.q[i]=at(basis,U(i)<<s.l);
  for(int j=0;j<8;j++)for(int i=1;i<256;i++){int col=inner+8*j+std::countr_zero(unsigned(i));t.outer[j][i]=t.outer[j][i&(i-1)]^(col<64?basis[col]:Pair{});}
  CK(cudaMemcpyToSymbol(localBase,t.outer[0],64*sizeof(Pair)));
  CK(cudaMemcpyToSymbol(axesDev,basis.data()+inner,(64-inner)*sizeof(Pair)));
  CK(cudaMalloc(&tab,sizeof(t)));CK(cudaMalloc(&out,sizeof(Output)));CK(cudaMemcpy(tab,&t,sizeof(t),cudaMemcpyHostToDevice));
  if(s.type!='g'){unsigned copies=(s.type=='P'||s.type=='R')?1u:32u;unsigned nc=(copies<<(s.l+s.h));CK(cudaMalloc(&delta,nc*sizeof(Pair)));makeDeltas<<<(nc+255)/256,256>>>(tab,delta,s.l,s.h,copies);}
  else delta=nullptr;
  cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));sm=p.multiProcessorCount;
 }
 ~Device(){if(delta)CK(cudaFree(delta));CK(cudaFree(out));CK(cudaFree(tab));}
 void clear(){CK(cudaMemset(out,0,sizeof(Output)));}
 Output result(){Output r;CK(cudaMemcpy(&r,out,sizeof(r),cudaMemcpyDeviceToHost));return r;}
 void rebuildDeltas(){
  if(s.type=='g')return;
  unsigned copies=(s.type=='P'||s.type=='R')?1u:32u;
  unsigned nc=(copies<<(s.l+s.h));
  makeDeltas<<<(nc+255)/256,256>>>(tab,delta,s.l,s.h,copies);
  CK(cudaGetLastError());
 }
 void launch(Pair org,U tiles,int block,int bp){
  int grid=sm*bp;
  if(s.l==6&&s.n==3&&s.type=='P')streamFastOptKernel<3,1,256,4><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.l==6&&s.n==3&&s.type=='G')streamFastKernel<3,0,0,32,false,256,4><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.l==6&&s.n==3&&s.type=='R')streamFastOptKernel<3,1,128,8><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.l==6&&s.n==3&&s.type=='K')streamFastKernel<3,1,0,32,false,256,3><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.l==6&&s.n==4&&s.type=='F')streamFastKernel<4,0,0,32,false,256,3><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.type=='g')genericKernel<<<grid,block>>>(tab,org,tiles,out);
  else throw std::runtime_error("unbuilt method");
  CK(cudaGetLastError());
 }
};
int scan(int argc,char**argv){
 if(argc!=5)return 2;
 std::ifstream input(argv[2]);std::array<Row,64> rows;
 for(auto&r:rows){if(!(input>>std::hex>>r.l>>r.h>>r.rhs)||r.rhs<0||r.rhs>1)throw std::runtime_error("expected 64 hexadecimal rows");}
 std::string extra;if(input>>extra)throw std::runtime_error("extra matrix rows");
 U first=std::stoull(argv[3],nullptr,0);int bits=std::stoi(argv[4]);
 if(bits<0||bits>64||(first&mask(bits)))throw std::runtime_error("unaligned slice");
 auto g=solve(rows);Spec s=spec(std::string(argv[1])=="--scan-carry"?"K6635":"P6635");
 Basis basis=chart(g.axes,s);Device dev(basis,s);int inner=s.l+s.h;Model f(64);
 auto emit=[&](U u){U h=f.f(u+G),l=f.f(u);for(auto r:rows)if(((std::popcount(l&r.l)^std::popcount(h&r.h))&1)!=r.rhs)throw std::runtime_error("matrix check failed");printf("%016llx\n",u);};
 auto batch=[&](auto&& self,U start,int p)->void{
  Pair org=g.base^at(basis,start);
  if(p<inner){for(unsigned i=0;i<(1u<<p);i++){auto v=org^at(basis,i);U u=f.u(v.l);if(f.f(u+G)==v.h)emit(u);}return;}
  dev.clear();dev.launch(org,1ull<<(p-inner),256,48);auto r=dev.result();
  if(r.count>256){self(self,start,p-1);self(self,start+(1ull<<(p-1)),p-1);}
  else for(U i=0;i<r.count;i++)emit(r.seeds[i]);
 };
 int chunk=std::min(bits,40);using Wide=unsigned __int128;
 for(Wide i=0;i<(Wide(1)<<bits);i+=Wide(1)<<chunk){batch(batch,first+U(i),chunk);fflush(stdout);}
 return 0;
}
int audit();
int main(int argc,char**argv){
 if(argc>1&&(std::string(argv[1])=="--scan"||std::string(argv[1])=="--scan-carry"))return scan(argc,argv);
 if(argc==2&&std::string(argv[1])=="--audit")return audit();
 if(argc!=9){fprintf(stderr,"method bits seed threads blocks_per_sm reps verify deficiency\n");return 2;}
 auto s=spec(argv[1]);int bits=atoi(argv[2]),block=atoi(argv[4]),bp=atoi(argv[5]),reps=atoi(argv[6]),check=atoi(argv[7]),d=atoi(argv[8]);
 if(bits<s.l+s.h||bits>64||block<32||block%32||bp<1||reps<1||(check&&bits>38)||d<0||d>32)return 2;
 U seed=strtoull(argv[3],nullptr,0);Model f(64);auto b=random_matrix(64,seed);U planted=randword(seed);
 Pair org{f.f(planted+G),f.f(planted)};Basis orig{};std::array<Row,64> rows{};
 if(!d){for(int j=0;j<64;j++)orig[j]={1ull<<j,b.col[j]};}
 else{auto mix=random_matrix(64,seed),lmat=random_matrix(64,seed);
  for(int j=0;j<64;j++){U l=lin(mix.col,lmat.col[j]&mask(64-d)),h=lin(mix.col,b.col[j]&~mask(d));
   for(int i=0;i<64;i++){rows[i].l|=((l>>i)&1)<<j;rows[i].h|=((h>>i)&1)<<j;}}
  for(auto&r:rows)r.rhs=(std::popcount(r.h&org.h)^std::popcount(r.l&org.l))&1;
  orig=solve(rows).axes;
 }
 auto basis=chart(orig,s);if(s.type=='g'&&std::string(argv[1])!="general")throw std::runtime_error("degenerate benchmark chart");
 org=org^at(basis,randword(seed)&mask(bits));Device dev(basis,s);U tiles=1ull<<(bits-s.l-s.h);
 dev.clear();dev.launch(org,std::min(tiles,1ull<<15),block,bp);CK(cudaDeviceSynchronize());
 cudaEvent_t a,z;CK(cudaEventCreate(&a));CK(cudaEventCreate(&z));Output result{};
 for(int i=0;i<reps;i++){dev.clear();CK(cudaEventRecord(a));dev.launch(org,tiles,block,bp);CK(cudaEventRecord(z));CK(cudaEventSynchronize(z));float ms;CK(cudaEventElapsedTime(&ms,a,z));result=dev.result();
  if(result.count>256||std::find(result.seeds,result.seeds+result.count,planted)==result.seeds+result.count)throw std::runtime_error("planting lost or overflow");
  printf("{\"method\":\"%s\",\"bits\":%d,\"seed\":%s,\"d\":%d,\"block\":%d,\"bp\":%d,\"rep\":%d,\"ms\":%.8f,\"Bps\":%.5f,\"hits\":%llu,\"leaves\":%llu}\n",argv[1],bits,argv[3],d,block,bp,i,ms,std::ldexp(1.,bits)/(ms*1e6),result.count,result.leaves);fflush(stdout);
 }
 if(check){std::vector<U> ref;auto begin=std::chrono::steady_clock::now();
  #pragma omp parallel for schedule(static)
  for(U group=0;group<(1ull<<(bits-10));group++){Pair v=org^at(basis,group<<10);
   for(int i=0;i<1024;i++){U u=f.u(v.h)-G;if(f.f(u)==v.l){
    #pragma omp critical
    ref.push_back(u);}
    if(i<1023)v=v^basis[std::countr_zero(unsigned(i+1))];}}
  std::sort(ref.begin(),ref.end());std::sort(result.seeds,result.seeds+result.count);
  if(ref.size()!=result.count||!std::equal(ref.begin(),ref.end(),result.seeds))throw std::runtime_error("CPU mismatch");
  printf("{\"verified\":\"%s\",\"bits\":%d,\"seed\":%s,\"d\":%d,\"hits\":%zu,\"cpu_s\":%.5f}\n",argv[1],bits,argv[3],d,ref.size(),std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());
 }
}
#define audit audit_legacy
#include "audit.cuh"
#undef audit
int audit(){
 unsigned *dev;CK(cudaMalloc(&dev,2*sizeof(unsigned)));unsigned total=0;
 for(int k=5;k<=8;k++){CK(cudaMemset(dev,0,2*sizeof(unsigned)));
  switch(k){case 5:auditKernel<5,3><<<8192,256>>>(dev);break;case 6:auditKernel<6,4><<<8192,256>>>(dev);break;
  case 7:auditKernel<7,4><<<8192,256>>>(dev);break;case 8:auditKernel<8,2><<<8192,256>>>(dev);break;}
  unsigned errors[2];CK(cudaMemcpy(errors,dev,sizeof(errors),cudaMemcpyDeviceToHost));total+=errors[0]+errors[1];
  printf("{\"k\":%d,\"plantings\":2097152,\"misses\":%u,\"scalar_pair_masks\":%u,\"mask_errors\":%u}\n",k,errors[0],k==6?67108864:0,errors[1]);
 }
 Basis scratch{};Device gpu(scratch,spec("P6635"));Tables t{};Model f(64);std::array<U,64> seeds;U seed=75241;
 for(int i=0;i<64;i++){t.p[i].h=randword(seed)&(~0ull<<58);t.q[i].l=randword(seed)&(~0ull<<58);}
 for(int i=0;i<64;i++){U u=seeds[i]=randword(seed);int row=i^39;t.p[i].l=f.f(u)^t.q[row].l;t.q[row].h=f.f(u+G)^t.p[i].h;}
 CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.rebuildDeltas();gpu.clear();gpu.launch({},1,256,1);auto a=gpu.result();
 std::sort(seeds.begin(),seeds.end());if(a.count<=256)std::sort(a.seeds,a.seeds+a.count);
 bool mismatch=a.count!=64||!std::equal(seeds.begin(),seeds.end(),a.seeds);total+=mismatch;
 for(int i=0;i<64;i++){t.p[i]={0,f.f(123)};t.q[i]={f.f(123+G),0};}
 CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.rebuildDeltas();gpu.clear();gpu.launch({},64,256,1);a=gpu.result();total+=a.count!=262144;
 printf("{\"method\":\"P6635\",\"permuted_hits_expected\":64,\"permuted_set_mismatch\":%d,\"dense_queue_expected\":262144,\"dense_queue_hits\":%llu}\n",int(mismatch),a.count);
 CK(cudaFree(dev));return !!total;
}
