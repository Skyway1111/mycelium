#include <cstdlib>
#include <cassert>
#include <iostream>
#include <random>
#include "incremental.h"
int main(){
    std::mt19937_64 rng(230147);int cases=0,dead=0;uint64_t pushes=0,pops=0;
    for(int n:{4,5,6,7,8})for(int rep=0;rep<3;rep++){
        uint64_t m=(uint64_t(1)<<(2*n))-1;std::vector<LinearRow> rows;ReversibleGauss g;
        for(int i=0;i<n;i++)rows.push_back({rng()&m,bool(rng()&1)});
        g.init(rows);
        for(int j=0;j<100;j++){
            uint64_t k=rng()&m,val=rng()&k,free=m^k,one=0,zero=0,sub=0;int sol=0;
            do{uint64_t cand=val|sub;bool ok=true;for(auto r:rows)if((std::popcount(cand&uint64_t(r.mask))&1)!=r.b){ok=false;break;}
                if(ok){sol++;one|=cand;zero|=~cand;}sub=(sub-free)&free;
            }while(sub);
            bool conflict=false;uint64_t mask=0,value=0;
            for(auto e:g.restrict_to(k,val)){
                if(!e.unknown){conflict|=e.b;continue;}
                if(!(e.unknown&(e.unknown-1))){mask|=uint64_t(e.unknown);if(e.b)value|=uint64_t(e.unknown);}
            }
            assert(conflict==!sol);if(sol){assert(mask==(free&~(one&zero)));assert(value==(one&mask));}
            cases++;dead+=conflict;
        }
        pushes+=g.pushes;pops+=g.pops;
    }
    std::cout<<"{\"cases\":"<<cases<<",\"inconsistent\":"<<dead<<",\"assignments\":"<<pushes<<",\"rollbacks\":"<<pops<<"}\n";
}
