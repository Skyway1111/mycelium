// Enumerate a left-prefix shard, building exact syndrome tables on first use.
#define SHARED_CORE
#include "verify.cpp"
#include <fstream>
#include <string>
int main(int argc,char**argv){
 if(argc!=9){std::cerr<<"solve N H columns.hex target_hex base_start_hex base_bits count|list indexed|paired\n";return 2;}
 int n=atoi(argv[1]),h=atoi(argv[2]),bits=atoi(argv[6]);
 if(n<8||n>64||h<1||h>=31||bits<0||bits>n-h)return 2;
 Model s(n,-1);int r=n-h,e=r-s.b;if(h>s.a||h>s.b||e<0)return 2;
 std::ifstream in(argv[3]);std::vector<U> left(n),right(n);
 for(int i=0;i<n;++i)if(!(in>>std::hex>>left[i]>>right[i]))return 2;
 for(int j=0;j<(n+7)/8;++j)for(int x=1;x<256;++x){int i=j*8+std::countr_zero((unsigned)x);
    s.L[j][x]=s.L[j][x&(x-1)]^(i<n?left[i]&s.m:0);s.H[j][x]=s.H[j][x&(x-1)]^(i<n?right[i]&s.m:0);}
 U target=strtoull(argv[4],nullptr,16)&s.m,start=strtoull(argv[5],nullptr,16),N=U(1)<<bits;
 if(start>(U(1)<<r)-N)return 2;
 bool list=std::string(argv[7])=="list",paired=std::string(argv[8])=="paired";
 if(paired&&(n!=64||h!=1))return 2;
 using Key=std::array<U,8>;using Record=std::pair<U,U>;
 std::map<Key,std::vector<Record>> dict;Grouping grouping(s,h);__uint128_t count=0;
 auto emit=[&](U u){if(list)std::cout<<std::hex<<u<<"\n";++count;};
 for(U i=0;i<N;++i){
    U v0=start+i;
    if(paired){
       // In this mode start and length designate base RAW words with top bit zero.
       U u=v0,rightRaw=u+G,T=(U(1)<<63)|(U(1)<<33)|8;
       auto base=[&](U raw,const Model::Bytes&tab){U v=raw^(raw>>30),y=K*v,w=y^(y>>27),x=J*w;
           return std::array<U,3>{w,x,s.mat(tab,x)};};
       auto mate=[&](auto z,const Model::Bytes&tab){static constexpr U step[2]={ (U(1)<<63)+(J<<36),(U(1)<<63)-(J<<36)};
           U diff=z[1]^(z[1]+step[(z[0]>>36)&1]);U result=z[2];
           for(int j=4;j<8;++j)result^=tab[j][uint8_t(diff>>(8*j))];
           return result;};
       auto l=base(u,s.L),rr=base(rightRaw,s.H);
       if((l[2]^rr[2])==target)emit(u);
       U um=u^T;
       U rhs=(((u^rightRaw)&((U(1)<<33)|8))==0)?mate(rr,s.H):s.mat(s.H,s.mix(um+G));
       if((mate(l,s.L)^rhs)==target)emit(um);
       continue;
    }
    U raw=revshift(v0,s.a)&s.m;auto l=context(s,v0,h);
    for(auto &group:grouping.groups(raw)){
       U q0=group.q0,rep=revshift(v0|(q0<<r),s.a)&s.m,z=(rep+G)&s.m,vr=z^(z>>s.a);
       U off=((vr>>r)-q0)&mask(h);auto rr=context(s,vr&mask(r),h);
       Key key{group.id,l.C,l.c,l.d,rr.C,rr.c,rr.d,off};
       auto [it,newkey]=dict.try_emplace(key);auto &rows=it->second;
       if(newkey){
          for(U q:group.members){
             U a=upper(s,l,q,h),b=upper(s,rr,(q+off)&mask(h),h);
             rows.emplace_back(s.mat(s.L,a<<e)^s.mat(s.H,b<<e),q);}
          std::sort(rows.begin(),rows.end());
       }
       U rhs=target^s.mat(s.L,l.low)^s.mat(s.H,rr.low);
       auto beg=std::lower_bound(rows.begin(),rows.end(),Record{rhs,0}),end=std::upper_bound(rows.begin(),rows.end(),Record{rhs,~U(0)});
       if(list)for(auto j=beg;j!=end;++j)emit(revshift(v0|(j->second<<r),s.a)&s.m);
       else count+=end-beg;
    }
 }
 if(count>>64)std::cerr<<"18446744073709551616\n";else std::cerr<<U(count)<<"\n";
}
