#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using W=std::uint64_t;
constexpr W K1=0xbf58476d1ce4e5b9ULL, K2=0x94d049bb133111ebULL, G=0x9e3779b97f4a7c15ULL;
W shift(W x,int b) { return x^(x>>b); }
W low(int bits) { return bits==64 ? ~W(0) : (W(1)<<bits)-1; }

// Guess the two limb-boundary carries. Equal labels determine the other input bits in each column.
bool witness(W delta,W left,W right,int k,int b,W& result) {
    int h=k-b;
    for(unsigned guess=0;guess<(h?4u:2u);++guess) {
        std::array<W,8> paths{};
        unsigned live=1u<<(2*guess);
        for(int j=0;j<b && live;++j) {
            int lanes=j<h?3:2;
            unsigned next=0;
            std::array<W,8> newpaths{};
            unsigned l=(left>>j)&1, r=(right>>j)&1;
            unsigned ll=(left>>(j+b))&1, rr=(right>>(j+b))&1;
            unsigned digits=((delta>>j)&1)+2*((delta>>(b+j))&1);
            if(lanes==3) digits+=4*((delta>>(2*b+j))&1);
            for(unsigned states=live;states;states&=states-1) {
                int c=std::countr_zero(states);
                unsigned flips=c^digits;
                if((l^((flips^(flips>>1))&1))!=r) continue;
                if(lanes==3 && (ll^(((flips>>1)^(flips>>2))&1))!=rr) continue;
                for(unsigned t=0;t<=1;++t) {
                    unsigned s=t+2*(l^t);
                    W word=paths[c] | (W(t)<<j) | (W(l^t)<<(b+j));
                    if(lanes==3) {s+=4*(ll^l^t); word |= W(ll^l^t)<<(2*b+j);}
                    unsigned nc=((s&c)|(s&digits)|(c&digits)) & (j+1<h?7:3);
                    next|=1u<<nc; newpaths[nc]=word;
                }
            }
            paths=newpaths; live=next;
        }
        // At h=0 only the carry into limb one has been guessed.
        for(unsigned states=live;states;states&=states-1) {
            int c=std::countr_zero(states);
            if((unsigned(c)&(h?3u:1u))!=guess) continue;
            result=paths[c]; return true;
        }
    }
    return false;
}

int main(int argc,char** argv) {
    if(argc<2 || argc>3) return 2;
    int n=std::atoi(argv[1]), trials=argc==3?std::atoi(argv[2]):32;
    if(n<12 || n>64) return 2;
    int a=(30*n+32)/64,b=(27*n+32)/64,k=n/2;
    W mask=low(n), km=low(k), ym=low(k+b);
    std::mt19937_64 rng(0xad9091+n), labels(0xcc53+n);
    unsigned brute=0, passed=0, max_draws=0;
    std::uint64_t total=0;
    for(int i=0;i<trials;++i) {
        W l=labels()&km,r=labels()&km;
        unsigned limit=n<40?8192:4194304;
        for(unsigned j=1;j<=limit;++j) {
            W u=rng()&mask, d=(shift((u+G)&mask,a)-shift(u,a))&mask;
            W delta=K1*d&mask,y=0;
            bool ok=witness(delta,l,r,k,b,y);
            if(i<8 && j<=16 && n<=20) {
                bool raw=false;
                for(W z=0;z<=ym && !raw;++z) raw=(shift(z,b)&km)==l && (shift((z+delta)&ym,b)&km)==r;
                if(raw!=ok) return 3;
                ++brute;
            }
            ++total;
            if(!ok) continue;
            if((shift(y,b)&km)!=l || (shift((y+delta)&mask,b)&km)!=r ||
               ((K2*shift(y,b))&km)!=((K2*l)&km) ||
               ((K2*shift((y+delta)&mask,b))&km)!=((K2*r)&km)) return 1;
            ++passed;
            max_draws=std::max(max_draws,j); break;
        }
    }
    std::cout<<"{\"n\":"<<n<<",\"random_pairs\":"<<trials<<",\"witnessed\":"<<passed
             <<",\"physical_offset_draws\":"<<total<<",\"largest_successful_draw\":"<<max_draws
             <<",\"DP_comparisons_to_exhaustive_y\":"<<brute<<"}\n";
}
