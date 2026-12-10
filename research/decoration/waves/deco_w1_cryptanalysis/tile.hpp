// All operations are unsigned modulo 2^64. A tile visits raw u, before the silver XOR.
#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <utility>

namespace deco {
using U = std::uint64_t;
constexpr U silver = 0x6a09e667f3bcc909ULL, gold = 0x9e3779b97f4a7c15ULL;
constexpr U k1 = 0xbf58476d1ce4e5b9ULL, k2 = 0x94d049bb133111ebULL;
constexpr U mask(unsigned n) { return n == 64 ? ~U(0) : (U(1) << n) - 1; }
inline U mix(U u) {
    U y = (u ^ (u >> 30)) * k1;
    U z = (y ^ (y >> 27)) * k2;
    return z ^ (z >> 31);
}
struct State {
    U l, h;
    void advance() {
        U t = l ^ h;
        l = std::rotl(l, 49) ^ t ^ (t << 21);
        h = std::rotl(t, 28);
    }
    U out() const { return std::rotl(l+h,17) + l; }
};
inline std::pair<U,U> ab(State st) {
    auto word = [&]() {
        U high = st.out() >> 32;
        st.advance();
        U low = st.out() >> 32;
        st.advance();
        return ((high << 32) + low - ((low >> 31) << 32)) | 1;
    };
    U a = word();
    return {a,word()};
}
struct Anchor {
    U product;
    unsigned top, middle;
};

template<unsigned B> struct Tile {
    static_assert(B >= 1 && B <= 10);
    static constexpr unsigned n = 1U << B, j = 60-B, m = j-30, width = 64-j;
    static constexpr U field = U(n-1), digits = field << j | field << m;
    static constexpr unsigned tmask = (1U << width)-1;
    std::array<U,1U << width> mul;
    Tile() {
        for (unsigned i=0;i<mul.size();++i) mul[i]=(k2*i) << (j-27);
    }
    static Anchor anchor(U outside, unsigned key) {
        U folded = (outside ^ (outside >> 30)) & mask(j);
        U y = ((folded & ~(field << m)) | (U(key) << m)) * k1;
        U yl = y & mask(j);
        U w = yl ^ (yl >> 27);
        return {k2 * (w & ~(U(tmask) << (j-27))),
                unsigned(y >> j),unsigned(yl >> (j-27)) & tmask};
    }
    U emit(const Anchor &a, unsigned top_offset) const {
        unsigned t = (a.top + top_offset) & tmask;
        U z = a.product + (mul[t] << 27) + mul[a.middle ^ t];
        return z ^ (z >> 31);
    }
    // The four endpoint carry cases cover an aligned raw rectangle, including wrap at bit 64.
    template<class F> void visit(U base,F f) const {
        base &= ~digits;
        std::array<std::array<Anchor,n>,5> anchors;
        std::array<U,4> outside;
        U translated = base+gold;
        unsigned p0 = unsigned(translated >> m) & field;
        for(unsigned c=0;c<2;++c) {
            U pivot = (translated & ~(field << m)) + (U(c) << (m+B));
            for(unsigned d=0;d<2;++d)
                outside[2*c+d] = (pivot & ~(field << j)) + (U(d) << (j+B));
        }
        for(unsigned k=0;k<n;++k) {
            anchors[0][k]=anchor(base,k);
            for(unsigned i=0;i<4;++i) anchors[1+i][k]=anchor(outside[i],k);
        }
        for(unsigned p=0;p<n;++p) {
            unsigned c=(p+p0)>>B, p2=(p+p0)&field;
            U pivot=(translated & ~(field << m)) + (U(c) << (m+B));
            unsigned q0=unsigned(pivot >> j)&field;
            unsigned top1=unsigned(k1)*unsigned(base>>j), top2=unsigned(k1)*unsigned(pivot>>j);
            for(unsigned q=0;q<n;++q,top1+=unsigned(k1),top2+=unsigned(k1)) {
                unsigned qsum=q0+q, q2=qsum&field, idx=2*c+(qsum>>B);
                U u=base | (U(p)<<m) | (U(q)<<j);
                U lo=emit(anchors[0][p^q],top1);
                U hi=emit(anchors[1+idx][p2^q2],top2);
                f(u,State{lo,hi});
            }
        }
    }
};
}
