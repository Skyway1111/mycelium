#include "cms_headers/cryptominisat.h"
#include <chrono>
#include <cstdio>
using namespace CMSat;
int main(){
    SATSolver sl;
    int n,variables,clauses,parities;
    if(scanf("%d%d%d%d",&n,&variables,&clauses,&parities)!=4)return 1;
    sl.new_vars(variables);
    auto lits=[](int size){
        std::vector<Lit> v;
        for(int j=0;j<size;j++){int x;if(scanf("%d",&x)!=1)exit(2);v.emplace_back(abs(x)-1,x<0);}
        return v;
    };
    for(int i=0;i<clauses;i++){int size;if(scanf("%d",&size)!=1)return 2;sl.add_clause(lits(size));}
    for(int i=0;i<parities;i++){int size,rhs;if(scanf("%d%d",&size,&rhs)!=2)return 2;sl.add_xor_clause(lits(size),rhs);}
    int j=0;printf("{\"checks\":[");auto start=std::chrono::steady_clock::now();
    while(true){
        auto answer=sl.solve();
        double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        printf("%s{\"seconds\":%.9f,\"conflicts\":%lu",j++?",":"",secs,sl.get_sum_conflicts());
        if(answer==l_False){printf(",\"status\":\"unsat\"}]}\n");return 0;}
        if(answer!=l_True)return 3;
        uint64_t y=0;std::vector<Lit> block;
        for(int i=0;i<n;i++){bool b=sl.get_model()[1+i]==l_True;y|=uint64_t(b)<<i;block.emplace_back(1+i,b);}
        printf(",\"status\":\"sat\",\"solution\":%lu}",y);sl.add_clause(block);
    }
}

