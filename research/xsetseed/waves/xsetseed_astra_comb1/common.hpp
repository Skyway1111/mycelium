#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using U=uint64_t; using I=uint32_t;
constexpr U G=0x9e3779b97f4a7c15ull, K1=0xbf58476d1ce4e5b9ull, K2=0x94d049bb133111ebull;
constexpr U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
constexpr U inverse(U x){U a=1;for(int j=0;j<6;j++)a*=2-x*a;return a;}
constexpr U undo(U x,int s){for(int i=s;i<64;i*=2)x^=x>>i;return x;}
U rev(U x){ // Reverse bit order, independent of machine byte order.
    x=((x&0x5555555555555555ull)<<1)|((x>>1)&0x5555555555555555ull);
    x=((x&0x3333333333333333ull)<<2)|((x>>2)&0x3333333333333333ull);
    x=((x&0x0f0f0f0f0f0f0f0full)<<4)|((x>>4)&0x0f0f0f0f0f0f0f0full);
    return __builtin_bswap64(x);
}
struct Mix{
    int n,a,b; U m;
    Mix(int n):n(n),a((30*n+32)/64),b((27*n+32)/64),m(mask(n)){}
    U middle(U u)const{u&=m;return K1*(u^(u>>a))&m;}
    U w(U u)const{U y=middle(u);return y^(y>>b);}
    U x(U u)const{return K2*w(u)&m;}
    U unw(U w)const{return undo(inverse(K1)*undo(w,b)&m,a);}
    U unx(U x)const{return unw(inverse(K2)*x&m);}
};
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point s){return std::chrono::duration<double>(Clock::now()-s).count();}
struct Matrix{
    int n;U target=0,plant=0;
    std::array<U,64> high{},left{},rows{}, piv{};
    std::array<U,65> ready{};
    std::array<std::array<U,256>,8> lt{},ht{};
    U apply(U x) const{U r=0;for(int i=0;i<n;i++)r|=U(std::popcount(x&rows[i])%2)<<i;return r;}
    Matrix(Mix f,const std::string& fn):n(f.n){
        std::ifstream in(fn);in>>plant;for(int i=0;i<n;i++)in>>rows[i];assert(in);
        target=f.x(plant)^apply(f.x(plant+G));
        for(int i=0;i<n;i++){
            U h=rows[i],l=U(1)<<i;
            while(h){int p=std::bit_width(h)-1;if(!high[p]){high[p]=h;left[p]=l;piv[i]=p;break;}
                h^=high[p];l^=left[p];}
            assert(h);ready[i+1]=ready[i]|(U(1)<<piv[i]);
        }
        for(int p=0;p<n;p++)for(int j=0;j<(n+7)/8;j++)for(int a=0;a<256;a++){
            U w=U(a)<<(8*j);lt[j][a]|=U(std::popcount(w&left[p])%2)<<p;
            ht[j][a]|=U(std::popcount(w&high[p])%2)<<p;
        }
    }
    U fail(U xl,U xh)const{
        U v=0;xl^=target;for(int j=0;j<(n+7)/8;j++,xl>>=8,xh>>=8)v^=lt[j][xl&255]^ht[j][xh&255];
        return v;
    }
};
template<class T> void csv_vec(std::ostream& f,const T& a){bool first=true;for(auto v:a){if(!first)f<<',';first=false;f<<v;}f<<'\n';}

