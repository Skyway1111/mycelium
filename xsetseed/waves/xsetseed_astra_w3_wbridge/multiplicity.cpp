#include "chart.hpp"
#include <iostream>
#include <iomanip>
int main(){
    constexpr unsigned k=11,a=30;constexpr U gap=mask(a-k),g=(G>>k)&gap,cap=1ull<<(64-2*k);
    std::vector<U> count(1u<<(2*k));
    for(U i=0;i<=mask(k);i++)for(U j=0;j<=mask(k);j++){
        U v=i^j,t=i+(G&mask(k)),c=t>>k,d=g+c;
        for(U h=0;h<2;h++){
            U w=((t^(j+(G>>a)+h))&mask(k));
            count[v|(w<<k)]+=(h?d:gap+1-d)<<(64-a-k);
        }
    }
    unsigned __int128 upper=0,all=0;U words=0,small=0;
    for(U c:count){upper+=std::min(c,cap);all+=c;words+=c!=0;small+=c&&c<cap;}
    if(all!=((unsigned __int128)1<<64)||words!=387216)throw std::runtime_error("invalid census");
    std::cout<<"{\"words\":"<<words<<",\"below_cap\":"<<small<<",\"upper\":"<<(U)upper<<"}\n";
}
