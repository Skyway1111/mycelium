// Independent forward scanner on an affine raw-seed section. All input words are decimal.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>

using Word = std::uint64_t;
using Table = std::array<std::array<Word,256>,8>;

Word syndrome(const Table& map, Word x) {
    Word result=0;
    for (unsigned byte=0; x; ++byte, x>>=8)
        result ^= map[byte][x&255u];
    return result;
}

int main() {
    unsigned n,d,required;
    Word k1,k2,g,target,base,lmask,lval,rmask,rval;
    if (!(std::cin >> n >> k1 >> k2 >> g >> target >> base >> d >> required
                  >> lmask >> lval >> rmask >> rval) || d>=63 || n>64 || n<3) return 2;
    const Word mask=~Word(0)>>(64-n);
    const unsigned a=(30*n+32)/64, b=(27*n+32)/64;
    const Word equal=required?~Word(0)>>(64-required):0;
    std::vector<Word> dirs(d);
    for (auto& v:dirs) std::cin>>v;
    std::array<Table,2> tables{};
    for (auto& table:tables) {
        for (unsigned i=0;i<n;++i) {
            Word column;
            std::cin>>column;
            for (unsigned v=0;v<(1u<<(i%8));++v)
                table[i/8][v+(1u<<(i%8))]=table[i/8][v]^column;
        }
    }
    auto output=[&](Word v) {
        Word y=v*k1 & mask;
        return ((y^(y>>b))*k2) & mask;
    };
    Word u=base;
    for (Word t=0;t<(Word(1)<<d);++t) {
        if (t) u ^= dirs[std::countr_zero(t)];
        Word other=(u+g)&mask, v=u^(u>>a), z=other^(other>>a);
        if ((v^z)&equal) continue;
        Word x=output(v), y=output(z);
        if ((x&lmask)!=lval || (y&rmask)!=rval) continue;
        if ((syndrome(tables[0],x)^syndrome(tables[1],y))==target) std::cout<<u<<'\n';
    }
    return !std::cin;
}
