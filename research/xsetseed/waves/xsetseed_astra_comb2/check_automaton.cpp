#include <cassert>
#include <cstdlib>
#include "incremental.h"
#include <iostream>
#include <random>
using Word=std::array<int,8>;
Word words(int n,int s,int u,int o){
    int m=(1<<n)-1,h=(u+o)&m,v=u^(u>>s),w=h^(h>>s),d=(w-v)&m;
    return {u,h,v,w,o,d,u^o^h,v^d^w};
}
int main(){
    std::mt19937 rng(813214);
    int probes=0,inconsistent=0,forced=0;
    for(int n:{6,7,8,10,12})for(int s:{(n*30+32)/64,(n*27+32)/64}){
        Round round{n,s,{}};
        for(int w=0;w<8;w++)for(int i=0;i<n;i++)round.vars[w].push_back(2+w*n+i);
        CachedRound cached;cached.init(round);int m=(1<<n)-1;
        for(int t=0;t<100;t++){
            int o=rng()&m;auto truth=words(n,s,rng()&m,o);
            Word known{},val{},saw0{},saw1{};
            std::vector<int8_t> st(2+n*8,-1);
            for(int w=0;w<8;w++){
                known[w]=(rng()&rng())&m; if(w==4 && (n>=10 || t%2==0))known[w]=m;
                val[w]=truth[w]&known[w];
                if(t%4==0 && w==5)val[w]^=rng()&known[w];
                for(int i=0;i<n;i++)if(known[w]>>i&1)st[2+w*n+i]=val[w]>>i&1;
            }
            int count=0;
            for(int off=0;off<=m;off++)if((off&known[4])==val[4])for(int u=0;u<=m;u++){
                auto x=words(n,s,u,off);
                bool ok=true;for(int w=0;w<8;w++)if((x[w]&known[w])!=val[w]){ok=false;break;}
                if(!ok)continue;
                count++;for(int w=0;w<8;w++){saw1[w]|=x[w];saw0[w]|=~x[w];}
            }
            auto cached_state=st;std::vector<int> cached_units;bool cached_ok=cached.propagate(cached_state,cached_units);
            std::vector<int> units;bool ok=round.propagate(st,units);assert(cached_ok==ok && (!ok || cached_state==st));assert(ok==bool(count));
            if(ok)for(int w=0;w<8;w++)for(int i=0;i<n;i++){
                int expected=(saw0[w]&saw1[w]&(1<<i))?-1:(saw1[w]>>i&1);
                assert(st[2+w*n+i]==expected);
            }
            probes++;inconsistent+=!ok;forced+=units.size();
        }
    }
    std::cout<<"{\"cases\":"<<probes<<",\"inconsistent\":"<<inconsistent<<",\"new_forced_literals\":"<<forced<<"}\n";
}
