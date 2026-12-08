#include <bit>
#include <cstdint>
#include <iostream>
using U=std::uint64_t;
U mask(int n) {return n==64?~U(0):(U(1)<<n)-1;}
int main() {
    for(int n=12;n<=64;++n) {
        if(n>28 && n!=64) continue;
        int a=(30*n+32)/64,b=(27*n+32)/64,k=std::max(2,b/2),span=n==64?21:n;
        U base=n==64?0x69f23b2c87500000ULL & ~mask(span):0;
        U m=mask(n),h=mask(k),g=std::min<U>(5,h);
        U exceptions=0;
        for(U i=0;i<=mask(span);++i) {
            U u=base+i, v=(u+g)&m;
            U x=u^(u>>a), y=v^(v>>a), d=(y-x)&m;
            bool cross=(u&h)>h-g;
            if(cross) ++exceptions;
            else if((x>>k)!=(y>>k)||std::min(d,(-d)&m)>h) return 1;
        }
        U exceptional_enumerated=0;
        for(U block=0;block<(U(1)<<(span-k));++block)
            for(U j=0;j<g;++j) {
                U u=base+(block<<k)+h-j;
                if((u>>k)==(((u+g)&m)>>k)) return 1;
                ++exceptional_enumerated;
            }
        if(exceptional_enumerated!=exceptions) return 1;
        std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"g\":"<<g
                 <<",\"span\":"<<span<<",\"crossings\":"<<exceptions<<"}\n";
    }
}
