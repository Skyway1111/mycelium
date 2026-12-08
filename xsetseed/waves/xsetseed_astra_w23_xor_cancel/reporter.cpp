#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Word = std::uint64_t;
using Count = unsigned __int128;
struct Pair { Word l = 0, h = 0; };
using Basis = std::vector<Pair>;
Pair operator^(Pair a, Pair b) { return {a.l ^ b.l, a.h ^ b.h}; }
Word mask(int width) { return width == 64 ? ~Word(0) : (Word(1) << width) - 1; }

template<class F> void span(const Basis& basis, F visit) {
    Pair v;
    for (Word i = 0;;) {
        visit(v);
        ++i;
        if (!i || std::countr_zero(i) >= int(basis.size())) return;
        v = v ^ basis[std::countr_zero(i)];
    }
}

struct Split { Basis fixed, free; };
Split freeze(const Basis& basis, Pair sites) {
    std::array<Pair, 128> pivots{};
    Split result;
    for (Pair v : basis) {
        for (;;) {
            const Word lo = sites.l & v.l, hi = sites.h & v.h;
            if (!(lo | hi)) { result.free.push_back(v); break; }
            const int k = hi ? 64 + std::countr_zero(hi) : std::countr_zero(lo);
            if (!(pivots[k].l | pivots[k].h)) {
                pivots[k] = v;
                result.fixed.push_back(v);
                break;
            }
            v = v ^ pivots[k];
        }
    }
    return result;
}

using Key = std::vector<Word>;
struct Hash {
    std::size_t operator()(const Key& key) const {
        Word h = 0;
        for (Word v : key) h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Reporter {
    int n, a, b, pl, ph, core, selection, common;
    Word K1, K2, G, I, J, full, center, lo0, hi0, lo1, hi1;
    int digit;
    Pair origin;
    Basis cosets, A, B;
    std::vector<int> score, sites;
    std::vector<std::vector<Word>> checks;
    bool affine;
    Pair retained;
    bool separates(Pair base) const {
        for (const auto& row : checks) {
            Word sum = 0;
            for (std::size_t i = 0; i < sites.size(); ++i) {
                int j = sites[i];
                bool bit = j < n ? (base.l >> j) & 1 : (base.h >> (j-n)) & 1;
                sum += bit ? -row[i] : row[i];
            }
            if (sum & full) return false;
        }
        return true;
    }
    Word difference(Pair z, Pair sites) const {
        return (z.h & sites.h) - (z.l & sites.l);
    }
    std::vector<std::pair<int,int>> terms;
    std::vector<std::pair<Word,int>> freq;
    std::array<Count,5> stats{};

    Word undo(Word x, int shift) const {
        Word result = x;
        for (int s = shift; s < n; s += shift) result ^= x >> s;
        return result;
    }

    Word forward(Word u) const {
        u &= full;
        Word y = K1 * (u ^ (u >> a)) & full;
        return K2 * (y ^ (y >> b)) & full;
    }

    Word anchor(Word x, int p) const {
        Word low = x & mask(p), product = J * low & mask(p);
        return I * (J * low + undo(product, b) - product);
    }

    Key address(Word x) const {
        Key key{x & mask(common)};
        x = (x & full) >> common;
        for (auto [f,s] : freq) key.push_back(((f * x) & mask(n - common)) >> s);
        return key;
    }

    template<class F> void neighbors(Key& key, std::size_t i, F& visit) const {
        if (i == freq.size()) { visit(key); return; }
        Word old = key[i + 1], m = mask(n - common - freq[i].second);
        neighbors(key, i + 1, visit);
        if (m) {
            key[i + 1] = (old + 1) & m;
            neighbors(key, i + 1, visit);
            if (m > 1) {
                key[i + 1] = (old - 1) & m;
                neighbors(key, i + 1, visit);
            }
            key[i + 1] = old;
        }
    }

    bool outside(Word x, Word lo, Word hi) const {
        x &= mask(digit);
        return x < lo || x >= hi;
    }

    bool exceptional(Word u) const {
        return digit && (outside(u,lo0,hi0) || outside(u >> a,lo1,hi1));
    }

    Word invert(Word x) const {
        return undo(I * undo(J * x & full, b) & full, a);
    }

    void exceptions() {
        Word fixed, value, target;
        std::cin >> fixed >> value >> target;
        std::array<std::array<Word,64>,2> obs{};
        for (auto& cols : obs) for (int j = 0; j < n; ++j) std::cin >> cols[j];
        auto evaluate = [&](Word u, Word x) {
            if ((x & fixed) != value) return;
            Word y = forward(u + G), syn = 0;
            for (Word z = x; z; z &= z-1) syn ^= obs[0][std::countr_zero(z)];
            for (Word z = y; z; z &= z-1) syn ^= obs[1][std::countr_zero(z)];
            if (syn == target) std::cout << u << '\n';
        };
        auto free_bits = [&](Word sites) {
            Basis result;
            for (Word z = full & ~sites; z; z &= z-1) result.push_back({z & -z, 0});
            return result;
        };
        const Word Q = Word(1) << digit;
        Count bad = Count(lo0 + Q-hi0 + lo1 + Q-hi1) << (n-digit);
        if ((Count(1) << (n-std::popcount(fixed))) < bad) {
            span(free_bits(fixed), [&](Pair v) {
                ++stats[4];
                Word x = value | v.l, u = invert(x);
                if (exceptional(u)) evaluate(u,x);
            });
        } else {
            for (int side = 0; side < 2; ++side) {
                int off = side ? a : 0;
                Basis base = free_bits(mask(digit) << off);
                Word lo = side ? lo1 : lo0, hi = side ? hi1 : hi0;
                for (auto [begin,end] : {std::pair{Word(0),lo}, std::pair{hi,Q}}) {
                    for (Word x = begin; x < end; ++x) span(base, [&](Pair v) {
                        ++stats[4];
                        Word u = v.l | (x << off);
                        if (!side || !outside(u,lo0,hi0)) evaluate(u,forward(u));
                    });
                }
            }
        }
    }

    void verify(Pair pair) {
        ++stats[3];
        Word seed = invert(pair.l);
        if (!exceptional(seed) && forward(seed + G) == pair.h) std::cout << seed << '\n';
    }

    void join(Pair root, const Basis& aa, const Basis& bb, Pair ownedA, Pair ownedB, bool axes = false) {
        ++stats[0];
        stats[1] += Count(1) << aa.size();
        stats[2] += Count(1) << bb.size();
        if (freq.empty() && !common) {
            span(aa, [&](Pair u) { span(bb, [&](Pair v) { verify(root ^ u ^ v); }); });
            return;
        }
        std::unordered_map<Key,Basis,Hash> table;
        const Word IJ = I * J;
        span(bb, [&](Pair v) {
            Pair z = root ^ v;
            Word d = difference(z,ownedB);
            table[address(anchor(z.h, ph) + IJ*d)].push_back(v);
        });
        span(aa, [&](Pair u) {
            Pair z = root ^ u;
            Word d = difference(z,ownedA) - (axes ? difference(root,ownedA) : 0);
            Key key = address(anchor(z.l, pl) - IJ*d + center);
            auto hit = [&](const Key& near) {
                auto it = table.find(near);
                if (it != table.end()) for (Pair v : it->second) verify(z ^ v);
            };
            neighbors(key, 0, hit);
        });
    }

    void solve() {
        Pair variesA, variesB;
        for (Pair v : A) { variesA.l |= v.l; variesA.h |= v.h; }
        for (Pair v : B) { variesB.l |= v.l; variesB.h |= v.h; }
        span(cosets, [&](Pair c) {
            Pair base = origin ^ c;
            if (core && score[(base.l ^ base.h) >> (n-core)] != selection) return;
            if (affine && separates(base)) {
                join(base, A, B, retained, retained, true);
                return;
            }
            Pair ownedA, ownedB, pinsA, pinsB;
            int sizeA = int(A.size()), sizeB = int(B.size());
            for (auto [l,h] : terms) {
                const Word left = l < 0 ? 0 : Word(1) << l;
                const Word right = h < 0 ? 0 : Word(1) << h;
                if (l == h && !((base.l ^ base.h) & left)) continue;
                bool vA = left ? (variesA.l & left) != 0 : (variesA.h & right) != 0;
                bool vB = left ? (variesB.l & left) != 0 : (variesB.h & right) != 0;
                if (l == h && l == n-1) vA = vB = false;
                bool onA = !vB || (vA && sizeB >= sizeA);
                Pair& owned = onA ? ownedA : ownedB;
                owned.l |= left;
                owned.h |= right;
                if (vA && vB) {
                    Pair& pins = onA ? pinsB : pinsA;
                    if (left) pins.l |= left;
                    else pins.h |= right;
                    --(onA ? sizeB : sizeA);
                }
            }
            Split sa = freeze(A, pinsA), sb = freeze(B, pinsB);
            span(sa.fixed, [&](Pair u) {
                span(sb.fixed, [&](Pair v) { join(base ^ u ^ v, sa.free, sb.free, ownedA, ownedB); });
            });
        });
    }
};

void count_out(Count x) {
    if (x >= 10) count_out(x / 10);
    std::cerr << char('0' + x % 10);
}

int main() {
    std::ios::sync_with_stdio(false);
    Reporter r;
    std::string mode;
    std::cin >> mode >> r.n >> r.a >> r.b >> r.K1 >> r.K2 >> r.G >> r.I >> r.J;
    std::cin >> r.center >> r.digit >> r.lo0 >> r.hi0 >> r.lo1 >> r.hi1;
    r.full = mask(r.n);
    if (mode == "exception") { r.exceptions(); count_out(r.stats[4]); return 0; }
    std::cin >> r.pl >> r.ph >> r.core >> r.selection >> r.common >> r.origin.l >> r.origin.h;
    std::size_t size;
    std::cin >> size;
    r.score.resize(size);
    for (int& x : r.score) std::cin >> x;
    std::cin >> size;
    r.freq.resize(size);
    for (auto& [f,s] : r.freq) std::cin >> f >> s;
    std::cin >> size;
    r.terms.resize(size);
    for (auto& [l,h] : r.terms) std::cin >> l >> h;
    std::cin >> r.affine >> size;
    r.sites.resize(size);
    for (int& j : r.sites) {
        std::cin >> j;
        if (j < r.n) r.retained.l |= Word(1) << j;
        else r.retained.h |= Word(1) << (j-r.n);
    }
    std::cin >> size;
    r.checks.resize(size, std::vector<Word>(r.sites.size()));
    for (auto& row : r.checks) for (Word& x : row) std::cin >> x;
    for (Basis* basis : {&r.cosets, &r.A, &r.B}) {
        std::cin >> size;
        basis->resize(size);
        for (Pair& v : *basis) std::cin >> v.l >> v.h;
    }
    if (!std::cin) return 2;
    r.solve();
    for (Count x : r.stats) { count_out(x); std::cerr << ' '; }
    std::cerr << '\n';
}
