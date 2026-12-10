#include "tile.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <random>
#include <unordered_map>
using namespace deco;

template<int X,int Z> U decoration(U s) {
    U u=s^silver;
    auto [a,b]=ab({mix(u),mix(u+gold)});
    return s^(16*(U(X)*a+U(Z)*b));
}
template<int X,int Z,unsigned Dbits> void discover() {
    constexpr unsigned q=5+std::countr_zero(U(X)|U(Z));
    constexpr U flip=(16*(U(X)+U(Z)))&mask(q), distinguished=~U(0)>>Dbits;
    auto next=[](U s) {return decoration<X,Z>(s)^flip;};
    struct Trail {U start, length;};
    std::unordered_map<U,Trail> completed;
    std::mt19937_64 rng(13);
    constexpr unsigned lanes=64;
    std::array<U,lanes> s,start,since{};
    auto fresh=[&]() {return (rng()&~mask(q))|8;};
    for(unsigned i=0;i<lanes;++i) s[i]=start[i]=fresh();
    for(U clock=1;clock<=(U(1)<<28);++clock) {
        for(auto &seed:s) seed=next(seed);
        bool timeout=(clock&mask(Dbits+4))==0;
        if(!timeout && *std::min_element(s.begin(),s.end())>distinguished) continue;
        for(unsigned i=0;i<lanes;++i) {
            U length=clock-since[i];
            if(s[i]>distinguished) {
                if(timeout && length>(U(1)<<(Dbits+4))) {s[i]=start[i]=fresh();since[i]=clock;}
                continue;
            }
            auto [it,inserted]=completed.emplace(s[i],Trail{start[i],length});
            if(!inserted) {
                U a=start[i],b=it->second.start,al=length,bl=it->second.length;
                while(al>bl) {a=next(a);--al;}
                while(bl>al) {b=next(b);--bl;}
                while(a!=b && al) {
                    U aa=next(a),bb=next(b);
                    if(aa==bb && ((a^b)>>q&1)) {
                        U d=decoration<X,Z>(a);
                        assert((d==decoration<X,Z>(b)));
                        std::cout<<"collision x="<<X<<" z="<<Z<<" s1="<<a<<" s2="<<b<<" D="<<d
                                 <<" bit="<<q<<" discovery_steps="<<clock*lanes<<"\n"<<std::flush;
                        return;
                    }
                    a=aa;b=bb;--al;
                }
            }
            s[i]=start[i]=fresh();since[i]=clock;
        }
    }
    throw std::runtime_error("discovery budget exhausted");
}
int main(int argc,char**argv) {
    std::string mode=argc>1?argv[1]:"high";
    if(mode=="high") discover<(1<<20),-(1<<20),8>();
    if(mode=="generic") discover<5,7,16>();
    if(mode=="diagonals") {discover<1,1,16>();discover<1,-1,16>();}
    if(mode=="unequal") discover<1,(1<<20),16>();
    if(mode=="axes") {discover<1,0,16>();discover<0,1,16>();}
}
