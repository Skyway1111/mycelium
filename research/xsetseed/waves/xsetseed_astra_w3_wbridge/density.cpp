#include "chart.hpp"
#include <iostream>
#include <cmath>
#include <iomanip>
using W=__int128_t;
using Intv=std::pair<U,U>;
std::vector<Intv> clip(const std::vector<Intv>& old,U m,U q,U r){
    if(r>=m/2)return old;
    std::vector<Intv> next;size_t i=0;
    for(U j=0;j<=q;j++){
        W top=W(j)*m+r,bot=W(j)*m-r;
        U lo=bot<=0?0:U((bot+q-1)/q),hi=U(std::min<W>(m-1,top/q));
        if(lo>hi)continue;
        while(i<old.size()&&old[i].second<lo)i++;
        for(size_t t=i;t<old.size()&&old[t].first<=hi;t++)
            next.emplace_back(std::max(lo,old[t].first),std::min(hi,old[t].second));
    }
    return next;
}
int main(){
    int k;U q[3],r[3];
    while(std::cin>>k>>q[0]>>r[0]>>q[1]>>r[1]>>q[2]>>r[2]){
        U m=1ull<<(64-k),period=1ull<<37;
        std::vector<Intv> intervals{{0,m-1}};
        for(int i=0;i<3;i++)intervals=clip(intervals,m,q[i],r[i]);
        std::vector<std::pair<U,int>> events;long floor=0;
        auto extra=[&](U l,U h){if(l<h){events.emplace_back(l,1);events.emplace_back(h,-1);}};
        U total=0;
        for(auto [l,h]:intervals){
            U len=h-l+1;total+=len;floor+=len/period;U tail=len%period,start=l%period;
            if(start+tail<=period)extra(start,start+tail);
            else{extra(start,period);extra(0,start+tail-period);}
        }
        std::sort(events.begin(),events.end());long least=m/period,most=0;U last=0;
        auto take=[&](){least=std::min(least,floor);most=std::max(most,floor);};
        for(auto [pos,v]:events){if(pos>last)take();last=pos;floor+=v;}
        if(last<period)take();
        std::cout<<k<<' '<<total<<' '<<m<<' '<<least<<' '<<most<<' '<<m/period<<'\n';
    }
}
