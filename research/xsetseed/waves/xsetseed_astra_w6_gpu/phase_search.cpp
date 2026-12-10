#include "common.hpp"
#include <cmath>
#include <iostream>
#include <set>
using S=long long;
constexpr U noise=(25781699552ull+23610424336ull)/2;
int main(){
 for(int k=5;k<=8;k++){
  U unit=1ull<<(64-k), period=unit*2,maskp=period-1;
  std::vector<std::pair<double,unsigned>> scores;
  for(unsigned q=1;q<2000000;q++){
   U width=0;
   for(int r=0;r<k;r++){
    U c1=(q*I1<<(64-k-27+r))&maskp,c2=(q*I1<<(64-k-54+r))&maskp;
    // At r=0 extract the separable parity contribution at half period.
    if(!r){if((c1+unit/2)&unit)c1-=unit;if((c2+unit/2)&unit)c2-=unit;}
    U plus=(c1+c2)&maskp,minus=(c1-c2)&maskp;
    width+=std::max(std::min(plus,(-plus)&maskp),std::min(minus,(-minus)&maskp));
    if(width>=unit)break;
   }
   double score=(double(width)+double(q)*noise)/double(period);
   if(score<0.48)scores.emplace_back(score,q);
  }
  std::sort(scores.begin(),scores.end());
  std::cout<<k<<": ";for(int n=0;n<std::min<int>(scores.size(),35);n++)std::cout<<scores[n].second<<'/'<<scores[n].first<<' ';std::cout<<'\n';
 }
}
