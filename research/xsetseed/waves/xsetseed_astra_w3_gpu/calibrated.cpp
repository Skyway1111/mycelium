#include "common.hpp"
#include <omp.h>
#include <fstream>
struct Gate {U q;std::array<U,256> accepted{};};
U b(U q,int j){return ((q*I1+(j?(1ull<<(j-1)):0))>>j)&1;}
int main(){
 int k=6;U m=1ull<<(64-k),mask=m*2-1,w=m/16;
 std::ifstream file("params.txt");int K;U q,r;double fr;std::vector<Gate> v;
 while(file>>K>>q>>r>>fr)if(K==k){
  U s=82332312;Gate gate{q};unsigned flags=b(q,0)|b(q,27)*2|b(q,54)*4;
  U span=(2*r+w-1)/w,top=~0ull<<(64-k),clear=~(top|(top>>27)|(top>>54));
  auto tag=[&](){U x=randword(s),offset=randword(s)>>(64-k),z=x*I2,y=z^(z>>27)^(z>>54);
   unsigned parity=(y>>(64-k)&1)|((y>>(64-k-27)&1)<<1)|((y>>(64-k-54)&1)<<2);
   parity^=(offset&1)*7;return ((y&clear)*(q*I1)+(std::popcount(parity&flags)&1)*m)&mask;};
  for(int i=0;i<16384;i++){U h=tag(),l=tag(),lo=((h-q*(G+(25781699552ull-23610424336ull)/2)-r)&mask)/w,bin=l/w;
   if(((bin-lo)&31)<=span)gate.accepted[i/64]|=1ull<<(i%64);}
  v.push_back(gate);
 }
 // Keep the exact winners for each frequency count in the predeclared calibration sample.
 unsigned best[2]={~0u,~0u};std::array<U,4> ans[2]{};
 auto update=[&](int idx,unsigned h,std::array<U,4> tuple){if(h<=__atomic_load_n(best+idx,__ATOMIC_RELAXED)){
  #pragma omp critical
  {if(h<best[idx]||(h==best[idx]&&tuple<ans[idx])){__atomic_store_n(best+idx,h,__ATOMIC_RELAXED);ans[idx]=tuple;}}}};
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<int(v.size());i++)for(int j=i+1;j<int(v.size());j++){std::array<U,256> pp;
  for(int z=0;z<256;z++)pp[z]=v[i].accepted[z]&v[j].accepted[z];
  for(int a=j+1;a<int(v.size());a++){std::array<U,256> tt;unsigned h=0;
   for(int z=0;z<256;z++){tt[z]=pp[z]&v[a].accepted[z];h+=std::popcount(tt[z]);}
   update(0,h,{v[i].q,v[j].q,v[a].q,0});
   for(int c=a+1;c<int(v.size());c++){unsigned h=0;for(int z=0;z<256;z++)h+=std::popcount(tt[z]&v[c].accepted[z]);
    update(1,h,{v[i].q,v[j].q,v[a].q,v[c].q});}
  }
 }
 for(int i=0;i<2;i++)printf("%u / 16384 : %llu %llu %llu %llu\n",best[i],ans[i][0],ans[i][1],ans[i][2],ans[i][3]);
}
