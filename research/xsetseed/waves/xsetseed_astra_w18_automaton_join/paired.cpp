// Integer histograms of lower/upper conditional growth for iid stride columns.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
using V=std::array<unsigned,16>;
using Count=std::uint64_t;
constexpr unsigned scale=1<<16;
using Hist=std::array<Count,4*scale+2>;
std::array<std::array<std::array<unsigned,4>,16>,4> lookup{};
Hist lower{},upper{};

inline V step(const V& x,unsigned d) {
    V y{};
    for(unsigned i=1;i<16;++i) {
        auto j=lookup[d][i];
        y[i]=x[j[0]]+x[j[1]]+x[j[2]]+x[j[3]];
    }
    return y;
}
void visit(unsigned k,const V& a,const V& b) {
    if(k) {
        for(unsigned d=0;d<4;++d) visit(k-1,step(a,d),step(b,d));
        return;
    }
    unsigned lo=1,hi=1;
    for(unsigned j=2;j<16;++j) {
        if(Count(b[j])*a[lo]<Count(b[lo])*a[j])lo=j;
        if(Count(b[j])*a[hi]>Count(b[hi])*a[j])hi=j;
    }
    ++lower[Count(b[lo])*scale/a[lo]];
    ++upper[(Count(b[hi])*scale+a[hi]-1)/a[hi]];
}
int main(int argc,char**argv) {
    unsigned B=argc==2?std::atoi(argv[1]):11;
    if(B>13)return 2;
    for(unsigned d=0;d<4;++d)for(unsigned st=1;st<16;++st)
        for(unsigned c=0;c<2;++c)for(unsigned e=0;e<2;++e)if(st&(1u<<(2*c+e)))
            for(unsigned x=0;x<2;++x)for(unsigned y=0;y<2;++y) {
                unsigned X=x+(d>>1)+c, Y=y+(d&1)+e;
                lookup[d][st][(x^y)+2*((X^Y)&1)]|=1u<<(2*(X/2)+(Y/2));
            }
    V one;one.fill(1);one[0]=0;
    for(unsigned d=0;d<4;++d)visit(B,one,step(one,d));
    for(unsigned i=0;i<lower.size();++i)if(lower[i]||upper[i])
        std::cout<<i<<' '<<lower[i]<<' '<<upper[i]<<'\n';
}
