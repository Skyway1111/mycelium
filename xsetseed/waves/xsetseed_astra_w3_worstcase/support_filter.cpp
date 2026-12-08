// Enumerate every possible D in the unscaled window for high-only output xor.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <vector>
using U=uint64_t;
constexpr U G=0x9e3779b97f4a7c15ULL,K=0xbf58476d1ce4e5b9ULL,J=0x94d049bb133111ebULL,W=(1ULL<<35)-2;
U inv(U a){U x=1;for(int i=0;i<6;++i)x*=2-a*x;return x;}
bool signed_ok(int val,int m){int t=m-val;return t>=0&&t<=2*m&&!(t&1)&&!((t/2)&~m);}
int main(int argc,char**argv){
 if(argc!=2)return 2;U tau=strtoull(argv[1],nullptr,0);int p=std::countr_zero(tau),s=64-p;
 if(p<46||p>=64)return 2;int H=1<<s,h=H-1,drop=std::max(0,54-p),lp=std::max(0,p-54),bottom=h>>drop;
 U ik=inv(K),ij=inv(J);std::vector<std::pair<U,int>> tail;
 for(int d=-bottom;d<=bottom;++d)tail.emplace_back(ik*(U(d)<<lp),d);
 std::sort(tail.begin(),tail.end());std::set<U> ds;U triples=0;int beta=tau>>p;
 std::set<int> deltas;
 for(int sub=beta;;sub=(sub-1)&beta){deltas.insert(ij*(beta-2*sub)&h);if(!sub)break;}
 for(int dt:deltas){
    std::set<int> masks;for(int t=0;t<H;++t)masks.insert(t^((t+dt)&h));
    for(int dm=-h;dm<=h;++dm){
      U base=ik*((U(dt)<<p)+(U(dm)<<(p-27))),lower=G-W-base,upper=G+W-base;
      auto scan=[&](U lo,U hi){
        auto it=std::lower_bound(tail.begin(),tail.end(),std::pair<U,int>{lo,-bottom});
        while(it!=tail.end()&&it->first<=hi){
          for(int mask:masks)if(signed_ok(dm,mask)&&signed_ok(it->second,mask>>drop)){
             ds.insert(base+it->first);++triples;break;}
          ++it;
        }
      };
      if(lower<=upper)scan(lower,upper);else{scan(lower,~U(0));scan(0,upper);}
    }
 }
 std::cout<<"{\"tau\":"<<tau<<",\"possible_modular_deltas\":"<<deltas.size()<<",\"triples\":"<<triples<<",\"D\":[";
 bool prev=false;for(U d:ds){std::cout<<(prev?",":"")<<d;prev=true;}std::cout<<"]}\n";
}
