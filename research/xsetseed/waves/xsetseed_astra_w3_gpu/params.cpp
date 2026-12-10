#include "common.hpp"
#include <tuple>
#include <cmath>
using W=unsigned __int128;
int main(){for(int k=5;k<=8;k++){
 U m=1ull<<(64-k), B=(25781699552ull+23610424336ull)/2;std::vector<std::pair<U,U>> qs;
 for(U q=1;q*B<m/2;q++){
 W r=q*B;for(int j:{27,54}){U u=(q*I1<<(64-k-j))&(m-1);r+=W((1ull<<k)-1)*std::min(u,(-u)&(m-1));}
 if(r<m/2)qs.emplace_back(U(r),q);
 }
 std::sort(qs.begin(),qs.end());for(auto [r,q]:qs) printf("%d %llu %llu %.10f\n",k,q,r,double(r)/m);
}}
