// Shared CPU arithmetic from ../xsetseed_astra_comb1/common.hpp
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
