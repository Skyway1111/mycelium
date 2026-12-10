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
#include <bit>
#include "matrix.hpp"
#include "cut7.cuh"

struct Spec {int l,h,n,b;char type;};
Spec spec(const std::string& method){
 if(method=="general")return {8,0,0,0,'g'};
 if(method.size()!=5)throw std::runtime_error("method example S7735 or P6635");
 Spec s{method[1]-'0',method[2]-'0',method[3]-'0',method[4]-'0',method[0]};
 if(s.l<5||s.l>8||s.h<5||s.h>8)throw std::runtime_error("invalid rectangle");
 return s;
}
Basis chart(const Basis& orig,Spec& s){
 if(s.type=='g')return orig;
 if(s.type=='S'&&s.l==7&&s.h==7){
  std::vector<Pair> v(orig.begin(),orig.end());
  auto lay=buildCutLayout(v,7);
  if(lay.regular)return lay.basis;
 }
 if(s.l==s.h){Split g(64,s.l,orig);if(!g.shared)return g.axes;}
 s=spec("general");return orig;
}
struct Device{
 Tables* tab;Pair *delta;Output* out;int sm;Spec s;
 Device(const Basis& basis,Spec spec,int dim=64):s(spec){
  setupCarry();setupWrapped();Tables t{};int inner=s.l+s.h;
  for(int i=0;i<(1<<s.l);i++)t.p[i]=at(basis,i);
  for(int i=0;i<(1<<s.h);i++)t.q[i]=at(basis,U(i)<<s.l);
  for(int j=0;j<8;j++)for(int i=1;i<256;i++){
   int col=inner+8*j+std::countr_zero(unsigned(i));
   t.outer[j][i]=t.outer[j][i&(i-1)]^(col<dim?basis[col]:Pair{});
  }
  CK(cudaMemcpyToSymbol(localBase,t.outer[0],64*sizeof(Pair)));
  CK(cudaMemcpyToSymbol(axesDev,basis.data()+inner,std::max(0,dim-inner)*sizeof(Pair)));
  CK(cudaMalloc(&tab,sizeof(t)));CK(cudaMalloc(&out,sizeof(Output)));CK(cudaMemcpy(tab,&t,sizeof(t),cudaMemcpyHostToDevice));
  if(s.type!='g'&&s.type!='S'){
   unsigned copies=(s.type=='P'||s.type=='R')?1u:32u;
   unsigned nc=(copies<<(s.l+s.h));
   CK(cudaMalloc(&delta,nc*sizeof(Pair)));
   makeDeltas<<<(nc+255)/256,256>>>(tab,delta,s.l,s.h,copies);
  }else delta=nullptr;
  cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));sm=p.multiProcessorCount;
 }
 ~Device(){if(delta)CK(cudaFree(delta));CK(cudaFree(out));CK(cudaFree(tab));}
 void clear(){CK(cudaMemset(out,0,sizeof(Output)));}
 Output result(){Output r;CK(cudaMemcpy(&r,out,sizeof(r),cudaMemcpyDeviceToHost));return r;}
 void rebuildDeltas(){
  if(s.type=='g'||s.type=='S')return;
  unsigned copies=(s.type=='P'||s.type=='R')?1u:32u;
  unsigned nc=(copies<<(s.l+s.h));
  makeDeltas<<<(nc+255)/256,256>>>(tab,delta,s.l,s.h,copies);
  CK(cudaGetLastError());
 }
 void launch(Pair org,U tiles,int block,int bp){
  int grid=sm*bp;
  if(s.l==7&&s.n==3&&s.type=='S')cut7SmemKernel<30,30,32,6,64,6><<<grid,128>>>(tab,org,tiles,out);else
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

static std::vector<Row> readRows(const char* path,bool minecraft){
 std::ifstream input(path);
 if(!input)throw std::runtime_error(std::string("cannot open ")+path);
 std::vector<Row> rows;Row r{};
 while(input>>std::hex>>r.l>>r.h>>r.rhs){
  if(r.rhs<0||r.rhs>1)throw std::runtime_error("rhs must be 0 or 1");
  if(minecraft){r.l^=r.l<<31;r.h^=r.h<<31;}
  rows.push_back(r);
 }
 if(rows.empty())throw std::runtime_error("empty matrix file");
 return rows;
}

static bool checkRows(const std::vector<Row>& rows,U l,U h){
 for(const auto& r:rows)if(((std::popcount(l&r.l)^std::popcount(h&r.h))&1)!=r.rhs)return false;
 return true;
}

static void emitSeed(U u,const std::vector<Row>& rows,bool minecraft){
 Model f(64);
 if(!checkRows(rows,f.f(u),f.f(u+G)))throw std::runtime_error("matrix check failed");
 if(minecraft)printf("%lld\n",std::bit_cast<long long>(u^0x6a09e667f3bcc909ull));
 else printf("%016llx\n",u);
}

static void runCpuProjection(const SideProjection& sp,bool useRight,const std::vector<Row>& rows,bool minecraft){
 int d=int(sp.axes.size());
 Model f(64);
 std::vector<U> found;
 if(d<=10){
  U x=sp.base;U n=1ull<<d;
  for(U i=0;i<n;i++){
   U u=useRight?(f.u(x)-G):f.u(x);
   if(checkRows(rows,f.f(u),f.f(u+G)))found.push_back(u);
   if(i+1<n)x^=sp.axes[std::countr_zero(i+1)];
  }
 }else{
  U pages=1ull<<(d-10);
  #pragma omp parallel for schedule(static)
  for(U pg=0;pg<pages;pg++){
   U x=sp.base;
   for(U m=pg<<10;m;m&=m-1)x^=sp.axes[std::countr_zero(m)];
   for(unsigned i=0;i<1024;i++){
    U u=useRight?(f.u(x)-G):f.u(x);
    if(checkRows(rows,f.f(u),f.f(u+G))){
     #pragma omp critical
     found.push_back(u);
    }
    if(i<1023)x^=sp.axes[std::countr_zero(i+1)];
   }
  }
 }
 std::sort(found.begin(),found.end());
 for(U u:found)emitSeed(u,rows,minecraft);
}

static void runGpuProjection(const SideProjection& sp,bool useRight,const std::vector<Row>& rows,bool minecraft){
 int d=int(sp.axes.size());
 // Deduplicate rows to <= 128 independent rows via Gaussian elimination
 std::vector<Row> red=rows;
 int m=int(red.size()),r=0;
 auto bit=[](const Row& a,int j){return ((j<64?a.l:a.h)>>(j&63))&1;};
 for(int j=0;j<128&&r<m;j++){
  int p=r;while(p<m&&!bit(red[p],j))p++;
  if(p==m)continue;
  std::swap(red[p],red[r]);
  for(int i=0;i<m;i++)if(i!=r&&bit(red[i],j)){red[i].l^=red[r].l;red[i].h^=red[r].h;red[i].rhs^=red[r].rhs;}
  r++;
 }
 ProjTables host{};
 host.numRows=r;
 for(int i=0;i<r;i++){host.rowL[i]=red[i].l;host.rowH[i]=red[i].h;host.rowRhs[i]=red[i].rhs;}
 for(int i=0;i<256;i++){
  U v=0;for(int b=0;b<8;b++)if((i>>b)&1)v^=sp.axes[b];
  host.inner[i]=v;
 }
 for(int j=0;j<8;j++)for(int i=1;i<256;i++){
  int col=8+8*j+std::countr_zero(unsigned(i));
  host.outer[j][i]=host.outer[j][i&(i-1)]^(col<d?sp.axes[col]:0ull);
 }
 ProjTables* devPt;Output* devOut;
 CK(cudaMalloc(&devPt,sizeof(host)));CK(cudaMemcpy(devPt,&host,sizeof(host),cudaMemcpyHostToDevice));
 CK(cudaMalloc(&devOut,sizeof(Output)));
 cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));
 int grid=prop.multiProcessorCount*48;
 auto visit=[&](auto&& self,U startIdx,int bits)->void{
  U base=sp.base;
  for(U m=startIdx;m;m&=m-1)base^=sp.axes[std::countr_zero(m)];
  if(bits<=20){
   SideProjection sub;sub.base=base;sub.axes.assign(sp.axes.begin(),sp.axes.begin()+bits);
   runCpuProjection(sub,useRight,rows,minecraft);
   return;
  }
  CK(cudaMemset(devOut,0,sizeof(Output)));
  U blocks=1ull<<(bits-8);
  if(useRight)projKernel<true><<<grid,256>>>(devPt,base,blocks,devOut);
  else projKernel<false><<<grid,256>>>(devPt,base,blocks,devOut);
  CK(cudaGetLastError());
  Output res;CK(cudaMemcpy(&res,devOut,sizeof(res),cudaMemcpyDeviceToHost));
  if(res.count>256){self(self,startIdx,bits-1);self(self,startIdx+(1ull<<(bits-1)),bits-1);}
  else{
   std::sort(res.seeds,res.seeds+res.count);
   for(U i=0;i<res.count;i++)emitSeed(res.seeds[i],rows,minecraft);
  }
 };
 int chunk=std::min(d,38);using Wide=unsigned __int128;
 for(Wide i=0;i<(Wide(1)<<d);i+=Wide(1)<<chunk){visit(visit,U(i),chunk);fflush(stdout);}
 CK(cudaFree(devPt));CK(cudaFree(devOut));
}

int solveAdaptive(int argc,char**argv){
 bool minecraft=false;const char* path=nullptr;
 for(int i=2;i<argc;i++){
  if(std::string(argv[i])=="--minecraft")minecraft=true;
  else path=argv[i];
 }
 if(!path){fprintf(stderr,"usage: stream_fast --solve <matrix.txt> [--minecraft]\n");return 2;}
 auto rows=readRows(path,minecraft);
 auto g=solveGeneral(rows);
 if(!g.consistent){fprintf(stderr,"[adaptive] inconsistent system (0 solutions)\n");return 0;}
 int d_fiber=int(g.axes.size());
 auto projL=projectSide(g,false),projH=projectSide(g,true);
 int dL=int(projL.axes.size()),dH=int(projH.axes.size());
 bool useRight=dH<dL;
 const auto& bestProj=useRight?projH:projL;
 int d_best=int(bestProj.axes.size());
 fprintf(stderr,"[adaptive] rows=%zu rank=%d fiber=%d proj=(L:%d,H:%d) ",rows.size(),g.rank,d_fiber,dL,dH);
 if(d_best<=28){
  fprintf(stderr,"-> cpu-projection (2^%d probes)\n",d_best);
  runCpuProjection(bestProj,useRight,rows,minecraft);
  return 0;
 }
 if(d_best<d_fiber&&d_best<=62){
  fprintf(stderr,"-> gpu-projection (2^%d probes, side=%c)\n",d_best,useRight?'H':'L');
  runGpuProjection(bestProj,useRight,rows,minecraft);
  return 0;
 }
 if(d_fiber<=64){
  auto lay7=buildCutLayout(g.axes,7);
  if(lay7.regular){
   fprintf(stderr,"-> gpu-S7735 (cut-7 9.41 T/s, 2^%d fiber)\n",d_fiber);
   Spec s=spec("S7735");Device dev(lay7.basis,s,d_fiber);int inner=14;Model f(64);
   auto batch=[&](auto&& self,U start,int p)->void{
    Pair org=g.base^at(lay7.basis,start);
    if(p<inner){
     Pair v=org;U n=1ull<<p;
     for(U i=0;i<n;i++){
      U u=f.u(v.l);if(f.f(u+G)==v.h)emitSeed(u,rows,minecraft);
      if(i+1<n)v=v^lay7.basis[std::countr_zero(i+1)];
     }return;
    }
    dev.clear();dev.launch(org,1ull<<(p-inner),128,48);auto r=dev.result();
    if(r.count>256){self(self,start,p-1);self(self,start+(1ull<<(p-1)),p-1);}
    else{std::sort(r.seeds,r.seeds+r.count);for(U i=0;i<r.count;i++)emitSeed(r.seeds[i],rows,minecraft);}
   };
   int chunk=std::min(d_fiber,40);using Wide=unsigned __int128;
   for(Wide i=0;i<(Wide(1)<<d_fiber);i+=Wide(1)<<chunk){batch(batch,U(i),chunk);fflush(stdout);}
   return 0;
  }
  fprintf(stderr,"-> gpu-projection-fallback (2^%d probes, side=%c)\n",d_best,useRight?'H':'L');
  runGpuProjection(bestProj,useRight,rows,minecraft);
  return 0;
 }
 fprintf(stderr,"-> gpu-projection (underdetermined fiber=%d, 2^%d probes)\n",d_fiber,d_best);
 runGpuProjection(bestProj,useRight,rows,minecraft);
 return 0;
}

int scan(int argc,char**argv){
 if(argc!=5)return 2;
 std::string mode=argv[1];
 bool minecraft=(mode=="--minecraft");
 auto rows=readRows(argv[2],minecraft);
 if(rows.size()!=64)throw std::runtime_error("expected 64 hexadecimal rows (use --solve for arbitrary row count)");
 std::array<Row,64> arr;for(int i=0;i<64;i++)arr[i]=rows[i];
 U first=std::stoull(argv[3],nullptr,0);int bits=std::stoi(argv[4]);
 if(bits<0||bits>64||(first&mask(bits)))throw std::runtime_error("unaligned slice");
 auto g=solve(arr);
 Spec s=spec(mode=="--scan-carry"?"K6635":(mode=="--scan-p6"?"P6635":"S7735"));
 Basis basis=chart(g.axes,s);Device dev(basis,s);int inner=s.l+s.h;Model f(64);
 int blk=(s.type=='S')?128:256;
 auto batch=[&](auto&& self,U start,int p)->void{
  Pair org=g.base^at(basis,start);
  if(p<inner){for(unsigned i=0;i<(1u<<p);i++){auto v=org^at(basis,i);U u=f.u(v.l);if(f.f(u+G)==v.h)emitSeed(u,rows,minecraft);}return;}
  dev.clear();dev.launch(org,1ull<<(p-inner),blk,48);auto r=dev.result();
  if(r.count>256){self(self,start,p-1);self(self,start+(1ull<<(p-1)),p-1);}
  else for(U i=0;i<r.count;i++)emitSeed(r.seeds[i],rows,minecraft);
 };
 int chunk=std::min(bits,40);using Wide=unsigned __int128;
 for(Wide i=0;i<(Wide(1)<<bits);i+=Wide(1)<<chunk){batch(batch,first+U(i),chunk);fflush(stdout);}
 return 0;
}

int audit();
int main(int argc,char**argv){
 if(argc>1&&std::string(argv[1])=="--solve")return solveAdaptive(argc,argv);
 if(argc>1&&(std::string(argv[1])=="--scan"||std::string(argv[1])=="--scan-p6"||std::string(argv[1])=="--scan-carry"||std::string(argv[1])=="--minecraft"))return scan(argc,argv);
 if(argc==2&&std::string(argv[1])=="--audit")return audit();
 if(argc!=9){fprintf(stderr,"usage:\n  stream_fast --solve <matrix.txt> [--minecraft]\n  stream_fast --scan|--minecraft <matrix64.txt> <first> <bits>\n  stream_fast --audit\n  stream_fast <method> <bits> <seed> <threads> <blocks_per_sm> <reps> <verify> <deficiency>\n");return 2;}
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
 // Audit P6635
 {
  Basis scratch{};Device gpu(scratch,spec("P6635"));Tables t{};Model f(64);std::array<U,64> seeds;U seed=75241;
  for(int i=0;i<64;i++){t.p[i].h=randword(seed)&(~0ull<<58);t.q[i].l=randword(seed)&(~0ull<<58);}
  for(int i=0;i<64;i++){U u=seeds[i]=randword(seed);int row=i^39;t.p[i].l=f.f(u)^t.q[row].l;t.q[row].h=f.f(u+G)^t.p[i].h;}
  CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.rebuildDeltas();gpu.clear();gpu.launch({},1,256,1);auto a=gpu.result();
  std::sort(seeds.begin(),seeds.end());if(a.count<=256)std::sort(a.seeds,a.seeds+a.count);
  bool mismatch=a.count!=64||!std::equal(seeds.begin(),seeds.end(),a.seeds);total+=mismatch;
  for(int i=0;i<64;i++){t.p[i]={0,f.f(123)};t.q[i]={f.f(123+G),0};}
  CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.rebuildDeltas();gpu.clear();gpu.launch({},64,256,1);a=gpu.result();total+=a.count!=262144;
  printf("{\"method\":\"P6635\",\"permuted_hits_expected\":64,\"permuted_set_mismatch\":%d,\"dense_queue_expected\":262144,\"dense_queue_hits\":%llu}\n",int(mismatch),a.count);
 }
 // Audit S7735 (cut-7 128x128 SMEM-bitmap champion)
 {
  Basis scratch{};Device gpu(scratch,spec("S7735"));Tables t{};Model f(64);std::array<U,128> seeds;U seed=918273;
  for(int i=0;i<128;i++){
   unsigned bit57=(i>=64)?1u:0u;
   t.p[i].h=((randword(seed)&(~1ull))|bit57)<<57;
   t.q[i].l=((randword(seed)&(~1ull))|bit57)<<57;
  }
  for(int i=0;i<128;i++){U u=seeds[i]=randword(seed);int row=(i*57+31)&127;t.p[i].l=f.f(u)^t.q[row].l;t.q[row].h=f.f(u+G)^t.p[i].h;}
  CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.clear();gpu.launch({},1,128,1);auto a=gpu.result();
  std::sort(seeds.begin(),seeds.end());if(a.count<=256)std::sort(a.seeds,a.seeds+a.count);
  bool mismatch=a.count!=128||!std::equal(seeds.begin(),seeds.end(),a.seeds);total+=mismatch;
  for(int i=0;i<128;i++){t.p[i]={0,f.f(123)};t.q[i]={f.f(123+G),0};}
  CK(cudaMemcpy(gpu.tab,&t,sizeof(t),cudaMemcpyHostToDevice));gpu.clear();gpu.launch({},16,128,1);a=gpu.result();total+=a.count!=262144;
  printf("{\"method\":\"S7735\",\"permuted_hits_expected\":128,\"permuted_set_mismatch\":%d,\"dense_queue_expected\":262144,\"dense_queue_hits\":%llu}\n",int(mismatch),a.count);
 }
 CK(cudaFree(dev));return !!total;
}
