#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using U = std::uint64_t;

// Count distinct reachable triples modulo 2^r, weighted by ordered sign profiles.
struct Count {
    int r,types,keep,stamp=0;
    std::vector<int> seen;
    std::vector<std::vector<int>> levels;
    U numerator=0;
    Count(int length,int alphabet):r(length),types(alphabet),keep(((1<<r)-1)*(1+(1<<(r+1))+(1<<(2*r+2)))),seen(1<<(3*r+3)),levels(r+1) { levels[0]={0}; }
    int direction(int a) const {return 1+((a&1)<<(r+1))+((a>>1)<<(2*r+2));}
    void visit(int i,U weight) {
        if(i==r) {numerator+=weight*levels[i].size();return;}
        for(int a=0;a<types;++a) for(int b=0;b<=a;++b) {
            int x=direction(a)<<i,y=direction(b)<<i;
            auto& next=levels[i+1]; next.clear(); ++stamp;
            for(int p:levels[i]) for(int v:{p,p+x,p+y,p+x+y}) {
                // Each digit is at most (2^r-1)+2*2^(r-1), which fits its padded lane.
                int z=v&keep;
                if(seen[z]!=stamp) {seen[z]=stamp;next.push_back(z);}
            }
            visit(i+1,weight*(a==b?1:2));
        }
    }
};
int main(int argc,char** argv) {
    int limit=argc>1?std::stoi(argv[1]):5;
    if(limit<1||limit>6) return 2;
    for(int r=1;r<=limit;++r) for(int types:{2,4}) {
        Count count(r,types); count.visit(0,1);
        U denom=U(1)<<((types==2?2:4)*r);
        if(r==1 && count.numerator!=(types==2?12u:56u)) throw std::runtime_error("one-bit count");
        std::cout<<"{\"r\":"<<r<<",\"types\":"<<types<<",\"numerator\":"<<count.numerator<<",\"denominator\":"<<denom<<"}\n";
    }
}
