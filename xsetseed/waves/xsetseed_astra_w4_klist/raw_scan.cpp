#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
using W=std::uint64_t;

int main(){
    int n,r;
    W d,k1,k2,g,t;
    if(!(std::cin>>n>>r>>std::hex>>d>>k1>>k2>>g>>t) || n>28)return 2;
    int a=(30*n+32)/64,b=(27*n+32)/64;
    W mask=(W(1)<<n)-1,rm=(W(1)<<r)-1;
    std::array<W,28>L{},H{};
    for(int i=0;i<n;++i) {
        W l,h;std::cin>>l>>h;
        for(int j=0;j<n;++j){L[j]|=((l>>j)&1)<<i;H[j]|=((h>>j)&1)<<i;}
    }
    auto first=[&](W u){return k1*(u^(u>>a))&mask;};
    for(W u=0;u<=mask;++u) {
        W yl=first(u),yh=first((u+g)&mask);
        if(((yh-yl)&rm)!=(d&rm))continue;
        W x=k2*(yl^(yl>>b))&mask,y=k2*(yh^(yh>>b))&mask,syndrome=0;
        for(int j=0;j<n;++j){
            if((x>>j)&1)syndrome^=L[j];
            if((y>>j)&1)syndrome^=H[j];
        }
        if(syndrome==t)std::cout<<std::hex<<u<<"\n";
    }
}
