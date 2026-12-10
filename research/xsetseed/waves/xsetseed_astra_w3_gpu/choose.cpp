#include "common.hpp"
#include <fstream>
#include <tuple>
#include <omp.h>
using Bits=std::array<U,128>;
struct Gate {U q,rad; Bits bits;};
int main(){
 for(int k=5;k<=8;k++){
  std::ifstream file("params.txt");std::vector<Gate> v;int width;U q,r;double frac;
  while(file>>width>>q>>r>>frac)if(width==k){Gate g{q,r,{}};U s=319772021,m=(1ull<<(64-k))-1,binwidth=(m+1)/32;
   for(int i=0;i<8192;i++){U h=randword(s)*q&m,l=(randword(s)*q&m)/binwidth*binwidth;
    if(((h+r-l)&m)<=2*r+binwidth-1 || 2*r+binwidth>=m+1) g.bits[i/64]|=1ull<<(i%64);}
   v.push_back(g);}
  // For k=5 the first 64 radii are a bounded shortlist. For k>=6 search every useful radius.
  if(k==5&&v.size()>64)v.resize(64);
  unsigned best3=~0u,best4=~0u;std::array<U,4> q3{},q4{};
  #pragma omp parallel for schedule(dynamic)
  for(int i=0;i<int(v.size());i++){for(int j=i+1;j<int(v.size());j++){
   Bits pair;for(int b=0;b<128;b++)pair[b]=v[i].bits[b]&v[j].bits[b];
   for(int a=j+1;a<int(v.size());a++){Bits tri;unsigned n=0;for(int b=0;b<128;b++){tri[b]=pair[b]&v[a].bits[b];n+=std::popcount(tri[b]);}
    #pragma omp critical
    {if(n<best3||(n==best3&&std::array<U,4>{v[i].q,v[j].q,v[a].q,0}<q3)){best3=n;q3={v[i].q,v[j].q,v[a].q,0};}}
    for(int z=a+1;z<int(v.size());z++){unsigned h=0;for(int b=0;b<128;b++)h+=std::popcount(tri[b]&v[z].bits[b]);
     if(h<=__atomic_load_n(&best4,__ATOMIC_RELAXED)){
      #pragma omp critical
      {if(h<best4||(h==best4&&std::array<U,4>{v[i].q,v[j].q,v[a].q,v[z].q}<q4)){__atomic_store_n(&best4,h,__ATOMIC_RELAXED);q4={v[i].q,v[j].q,v[a].q,v[z].q};}}}
    }
   }
  }}
  for(auto [n,a]:{std::pair{best3,q3},std::pair{best4,q4}})printf("%d %zu %u %llu %llu %llu %llu\n",k,v.size(),n,a[0],a[1],a[2],a[3]);
 }
}
