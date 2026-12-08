#include <bits/stdc++.h>
namespace wave23 {
#include "build/distribution.hpp"
}
#define main local_spatial_counter
#define Center LocalCenter
#include "spatial.cpp"
#undef Center
#undef main
int main(){
    U s=0x42cb;
    for(int k=7;k<=10;k++){
        BaseLaw a(k);wave23::Distribution b(k,1);
        for(int n=0;n<8192;n++){
            U where=randword(s)&((1ull<<(64-k))-1);
            if(n<16)where=U(n)<<37;
            if(n==16)where=1ull<<(64-k);
            auto x=a.below(where);auto y=b.below(where);
            if(x.all!=y.all||x.stride!=y.keep)return 1;
        }
        std::cout<<k<<",8192\n";
    }
}
