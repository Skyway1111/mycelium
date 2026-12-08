#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>
using U=uint64_t;
struct Basis{
    std::array<U,64> piv{};std::vector<U> orig;
    bool add(U x){
        U y=x;
        while(y){int i=std::bit_width(y)-1;if(piv[i])y^=piv[i];else{piv[i]=y;orig.push_back(x);return true;}}
        return false;
    }
};
int main(){
    int n;std::cin>>n;if(n<1||n>28)return 2;
    std::vector<U> rows(n);for(auto& x:rows)std::cin>>x;
    std::vector<Basis> bucket(2*n+1);
    U word=0;
    for(unsigned t=1;t<(1u<<n);t++){
        word^=rows[std::countr_zero(t)];
        auto &b=bucket[std::popcount(word)];
        if(int(b.orig.size())<n)b.add(word);
    }
    Basis all;for(auto& b:bucket)for(U w:b.orig)if(all.add(w))std::cout<<w<<'\n';
    return all.orig.size()!=size_t(n);
}
