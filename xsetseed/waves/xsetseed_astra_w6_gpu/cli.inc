int scan(int argc,char**argv){
 if(argc!=5)return 2;
 std::ifstream input(argv[2]);std::array<Row,64> rows;
 for(auto&r:rows){if(!(input>>std::hex>>r.l>>r.h>>r.rhs)||r.rhs<0||r.rhs>1)throw std::runtime_error("expected 64 hexadecimal rows");}
 std::string extra;if(input>>extra)throw std::runtime_error("extra matrix rows");
 U first=std::stoull(argv[3],nullptr,0);int bits=std::stoi(argv[4]);
 if(bits<0||bits>64||(first&mask(bits)))throw std::runtime_error("unaligned slice");
 auto g=solve(rows);bool legacy=std::string(argv[1])=="--scan-w2";Spec s=spec(legacy?"C5535":"C6645");Basis basis=chart(g.axes,s);Device dev(basis,s);int inner=s.l+s.h;Model f(64);
 auto emit=[&](U u){U h=f.f(u+G),l=f.f(u);for(auto r:rows)if(((std::popcount(l&r.l)^std::popcount(h&r.h))&1)!=r.rhs)throw std::runtime_error("matrix check failed");printf("%016llx\n",u);};
 auto batch=[&](auto&& self,U start,int p)->void{
  Pair org=g.base^at(basis,start);
  if(p<inner){for(unsigned i=0;i<(1u<<p);i++){auto v=org^at(basis,i);U u=f.u(v.l);if(f.f(u+G)==v.h)emit(u);}return;}
  dev.clear();dev.launch(org,1ull<<(p-inner),512,32);auto r=dev.result();
  if(r.count>256){self(self,start,p-1);self(self,start+(1ull<<(p-1)),p-1);}
  else for(U i=0;i<r.count;i++)emit(r.seeds[i]);
 };
 int chunk=std::min(bits,40);using Wide=unsigned __int128;
 for(Wide i=0;i<(Wide(1)<<bits);i+=Wide(1)<<chunk){batch(batch,first+U(i),chunk);fflush(stdout);}
 return 0;
}
int audit();
int main(int argc,char**argv){
 if(argc>1&&(std::string(argv[1])=="--scan"||std::string(argv[1])=="--scan-w2"))return scan(argc,argv);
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
