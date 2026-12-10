#include "common.hpp"
int main(){
    for(int n:{12,16,20,24,28,64}){
        U seed=123;auto b=random_matrix(n,seed);Model f(n);
        for(int r=std::max(0,n/2-2);r<=n/2+2;r++){
            Pivots piv;int dim=0;for(int i=r;i<n;i++){U z=0;dim+=!piv.insert(b.col[i]&mask(r),z);}
            U varying=f.m&~mask(r),uncertain=0;for(int j=0;j<n;j+=f.b)uncertain|=varying>>j;
            printf("{\"n\":%d,\"r\":%d,\"free\":%d,\"known_y_bits\":%d}\n",n,r,dim,std::popcount(f.m&~uncertain));
        }
    }
}
