#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using Word = std::uint64_t;
Word lowmask(int bits) { return bits == 64 ? ~Word(0) : (Word(1) << bits) - 1; }
Word shift(Word x, int b) { return x ^ (x >> b); }
Word unshift(Word x, int b) {
    for (int d = b; d < 64; d *= 2) x ^= x >> d;
    return x;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    int n = std::atoi(argv[1]), a = (30*n+32)/64, b = (27*n+32)/64, k=n/2;
    if (n < 12 || n > 64) return 2;
    Word mask=lowmask(n), km=lowmask(k), limb=Word(1)<<a, square=limb*limb;
    Word g=(square-limb)&mask, k1=(Word(1)<<(n-1))+1, half=k1-1;
    Word block=Word(1)<<k, centered=Word(1)<<(2*b);
    std::array<Word,2> left{},right{};
    for(int j=0;j<2;++j) {
        Word hl=centered+j*block, hr=(hl+square-block+half)&mask;
        left[j]=unshift(shift(hl,b)&~km,b);
        right[j]=unshift(shift(hr,b)&~km,b);
    }
    std::vector<Word> decoded;
    if(n<=28) {
        decoded.resize(block);
        for(Word i=0;i<block;++i) decoded[i]=unshift(i,b);
    }
    Word checks=0, switches=0;
    auto verify=[&](Word wl, Word wh, Word dl, Word dh) {
        int j=((dl^dh^left[0]^right[0])&1)==0;
        Word yl=left[j]^dl, yh=right[j]^dh;
        Word physical=((square-1-(yh-yl-half))&mask)>>1;
        Word u=(physical&(limb-1))+(physical>>a)*square;
        Word d=(shift((u+g)&mask,a)-shift(u,a))&mask;
        if (physical >= (Word(1)<<(n-a)) ||
            ((yl+k1*d)&mask)!=yh || (shift(yl,b)&km)!=wl || (shift(yh,b)&km)!=wh) {
            std::cerr<<"failed at "<<n<<" "<<wl<<" "<<wh<<"\n";
            std::exit(1);
        }
        ++checks; switches+=j;
    };
    if(n<=28) {
        for(Word l=0;l<block;++l) for(Word h=0;h<block;++h)
            verify(l,h,decoded[l],decoded[h]);
    } else {
        std::mt19937_64 gen(5843+n);
        for(int i=0;i<65536;++i) {
            Word l=gen()&km,h=gen()&km;
            verify(l,h,unshift(l,b),unshift(h,b));
        }
    }
    std::cout<<"{\"n\":"<<n<<",\"a\":"<<a<<",\"b\":"<<b<<",\"k\":"<<k
             <<",\"mode\":\""<<(n<=28?"all pairs":"sample")<<"\",\"pairs\":"<<checks
             <<",\"second_base\":"<<switches<<",\"physical_progression_size\":"<<(Word(1)<<(n-a))<<"}\n";
}
