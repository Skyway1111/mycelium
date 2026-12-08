#include <bit>
#include <string>
#include <cstdint>
#include <iostream>
#include <vector>
using U=uint64_t;
int main(int argc,char**argv){
    int n,d;U fixed,values;
    if(!(std::cin>>n>>d>>fixed>>values))return 1;
    const U mask=n==64?~U(0):(U(1)<<n)-1;
    const int a=(30*n+32)/64,b=(27*n+32)/64;
    std::vector<U> l(n),h(n);std::vector<int> t(n);
    for(int i=0;i<n;i++)std::cin>>l[i]>>h[i]>>t[i];
    auto f=[&](U u){U y=((u^(u>>a))*0xbf58476d1ce4e5b9ULL)&mask;return ((y^(y>>b))*0x94d049bb133111ebULL)&mask;};
    const U offset=argc>1?std::stoull(argv[1]):0x9e3779b97f4a7c15ULL;
    auto eval=[&](U x){return argc>1?((x^(x>>b))*0x94d049bb133111ebULL)&mask:f(x);};
    U free=mask^fixed,sub=0;
    do {
        U u=sub|values,L=eval(u),H=eval((u+offset)&mask);
        int i=0;
        while(i<n && (std::popcount((l[i]&L)^(h[i]&H))&1)==t[i])i++;
        if(i==n) std::cout<<u<<'\n';
        sub=(sub-free)&free;
    } while(sub);
}
