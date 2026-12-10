// Shared CPU arithmetic from ../xsetseed_astra_w2_invgraph/common.hpp
#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <algorithm>
using U=unsigned long long;
constexpr U G=0x9e3779b97f4a7c15ull,K1=0xbf58476d1ce4e5b9ull,K2=0x94d049bb133111ebull;
constexpr U inv(U k){U v=1;for(int i=0;i<6;i++)v*=2-k*v;return v;}
constexpr U I1=inv(K1),I2=inv(K2);
constexpr U mask(int n){return n==64?~0ull:(1ull<<n)-1;}
U randword(U& s){s+=G; U v=s;v=(v^(v>>30))*K1;v=(v^(v>>27))*K2;return v^(v>>31);}
struct Pair {U h=0,l=0; Pair operator^(Pair b)const{return {h^b.h,l^b.l};}};
using Basis=std::array<Pair,64>;
U lin(const std::array<U,64>& c,U x){U v=0;while(x){v^=c[std::countr_zero(x)];x&=x-1;}return v;}
struct Model{
    int n,a,b;U m;
    Model(int width):n(width),a((30*n+32)/64),b((27*n+32)/64),m(mask(n)){}
    U unshift(U x,int s)const{for(int i=s;i<n;i*=2)x^=x>>i;return x;}
    U f(U u)const{u&=m;U y=(u^(u>>a))*K1&m;return (y^(y>>b))*K2&m;}
    U y(U x)const{return unshift(x*I2&m,b);}
    U u(U x)const{return unshift(y(x)*I1&m,a);}
};
Pair at(const Basis& basis,U bits){Pair p;while(bits){p=p^basis[std::countr_zero(bits)];bits&=bits-1;}return p;}
struct Pivots {
    std::array<U,64> pivot{},comb{};
    bool insert(U x,U &rep){while(x){int j=63-std::countl_zero(x);
        if(!pivot[j]){pivot[j]=x;comb[j]=rep;return true;}x^=pivot[j];rep^=comb[j];}
        return false;
    }
};
struct Split {
    Basis axes{};int k,shared=0,inner=0;
    Split(int n,int bits,const Basis& original):k(bits){
        auto top_kernel=[&](bool left){
            Pivots image;std::vector<U> free;
            for(int i=0;i<n&&int(free.size())<k;i++){U coeff=1ull<<i;
                if(!image.insert((left?original[i].l:original[i].h)&mask(n-k),coeff))free.push_back(coeff);}
            if(int(free.size())!=k)throw std::runtime_error("short projection kernel");return free;
        };
        auto h=top_kernel(false),l=top_kernel(true);
        Pivots both,ordered;std::vector<U> intersection;
        for(U v:h){U tag=0;both.insert(v,tag);}
        for(U v:l){U tag=v;if(!both.insert(v,tag))intersection.push_back(tag);}
        auto add=[&](U v){U dummy=0;if(ordered.insert(v,dummy))axes[inner++]=at(original,v);};
        for(U v:intersection)add(v);
        shared=inner;
        for(U v:h)add(v);
        for(U v:l)add(v);
        if(inner!=2*k-shared)throw std::runtime_error("invalid chart");
        int r=inner;for(int i=0;i<n;i++)add(1ull<<i);
        if(inner!=n)throw std::runtime_error("invalid complement");inner=r;
    }
};
