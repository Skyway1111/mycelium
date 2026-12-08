#include "../../gpu/common.hpp"
#include <random>
#include <iostream>
int main(){
    Model model(64);std::mt19937_64 rng(24501);
    for(int k=7;k<=10;k++){
        unsigned n=1u<<k;int p=64-k;
        for(int test=0;test<2048;test++){
            U lo=rng(),hi=rng();
            if(test&1){U seed=rng();lo=model.f(seed);hi=model.f(seed+G);}
            unsigned pl=rng()&(n-1),qh=rng()&(n-1);
            U baseL=lo^(U(qh)<<p),baseH=hi^(U(pl)<<p),u=0,v=0;
            std::vector<U> A(n),B(n);
            for(unsigned s=0;s<n;s++){A[s]=model.u(baseL^(U(s)<<p));B[s]=model.u(baseH^(U(s)<<p))-G;}
            for(int j=0;j<64;j++){
                // Sparse one-hot selectors reduce the two dot-product blocks to two bit reads.
                unsigned ac=(A[qh]>>j)&1,bc=(B[pl]>>j)&1,matches=ac+(1-bc);
                u|=U(matches!=1)<<j;
            }
            v=model.u(lo)^(model.u(hi)-G);
            if(u!=v||(test&1&&u))return 1;
        }
        std::cout<<k<<','<<2*n<<','<<64*(2*n/256)<<",2048\n";
    }
}
