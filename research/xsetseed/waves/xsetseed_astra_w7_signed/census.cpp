#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Word = uint32_t;
constexpr Word K = 0x1ce4e5b9, G = 0x7f4a7c15;
Word mask(int n) { return (Word(1) << n) - 1; }

struct Quotient {
    std::vector<Word> keys;
    int dimension;
    Quotient(int n, int b, int k, int d) : keys(1u << d), dimension(d) {
        std::array<Word, 32> pivot{}, column{};
        for (int j = n-k; j < n; j++) {
            Word v = 0;
            for (int i = j; i >= 0; i -= b) if (i < d) v |= 1u << i;
            while (v) {
                int i = std::bit_width(v)-1;
                if (!pivot[i]) { pivot[i] = v; --dimension; break; }
                v ^= pivot[i];
            }
        }
        for (int i = 0; i < d; i++) {
            Word v = 1u << i;
            for (int j = d-1; j >= 0; j--) if (v >> j & 1) v ^= pivot[j];
            for (int j = 0, z = 0; j < d; j++) if (!pivot[j])
                column[i] |= ((v >> j) & 1) << z++;
        }
        for (Word i = 1; i < keys.size(); i++)
            keys[i] = keys[i & (i-1)] ^ column[std::countr_zero(i)];
    }
};

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    int n = std::atoi(argv[1]);
    if (n < 12 || n > 28) return 2;
    int a = (30*n+32)/64, b = (27*n+32)/64, k = std::max(1,a/4);
    int q = (23*n+32)/64, p = a+q, s = n-2*a, tail = q-s;
    Quotient left(n,b,k,p), right(n,b,k+1,q);
    Word B = 1u << left.dimension, C = 1u << right.dimension;
    using Count = uint16_t;
    if ((uint64_t(1) << (p-left.dimension)) * (1u << s) * 4 > UINT16_MAX
        || (1u << (n-left.dimension)) > UINT16_MAX) return 3;
    std::vector<Count> seed(size_t(B)*C), raw(seed.size()), cover(seed.size());
    std::vector<Word> seed_stamp(1u << q, UINT32_MAX), cover_stamp = seed_stamp;
    std::vector<std::vector<Word>> lows(1u << s);
    for (Word x = 0; x <= mask(s); x++) {
        std::vector<bool> seen(1u << s);
        for (Word v = 0; v <= mask(s); v++) for (Word c = 0; c <= 1; c++) {
            Word u = x ^ v;
            Word y = ((u+G) ^ (v+(G>>a)+c)) & mask(s);
            if (!seen[y]) { seen[y] = true; lows[x].push_back(y); }
        }
    }
    std::vector<Word> short_keys(1u << q);
    for (Word y = 0; y <= mask(q); y++) short_keys[y] = right.keys[(K*y)&mask(q)];
    std::vector<Count> pre(128u << q);
    for (Word x = 0; x <= mask(p); x++) {
        size_t base = size_t(left.keys[(K*x)&mask(p)])*C;
        for (Word hi = 0; hi <= mask(n-p); hi++) {
            Word v = x | (hi << p);
            Word u = v;
            for (int shift = a; shift < n; shift *= 2) u ^= u >> shift;
            Word h = (u+G)&mask(n);
            Word y = (h^(h>>a))&mask(q);
            ++seed[base+short_keys[y]];
            if (seed_stamp[y] != x) {
                seed_stamp[y] = x;
                ++raw[base+short_keys[y]];
            }
        }
        Word upper = x >> (a+s), lower = (x >> s) ^ upper;
        for (Word lo : lows[x&mask(s)]) for (Word c = 0; c <= 1; c++)
            for (Word e = 0; e <= 1; e++) {
                Word suffix = ((lower+(G>>s)+c) ^ (upper+(G>>(a+s))+e)) & mask(tail);
                Word y = lo | (suffix << s);
                if (cover_stamp[y] != x) {
                    cover_stamp[y] = x;
                    ++cover[base+short_keys[y]];
                    if (base/C < 128) ++pre[((base/C)<<q)+y];
                }
            }
    }
    auto write = [&](const std::vector<Count>& counts, const char *name) {
        std::ofstream out(std::string(name)+".bin", std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(reinterpret_cast<const char*>(counts.data()), counts.size()*sizeof(Count));
    };
    for (size_t i = 0; i < raw.size(); i++) {
        if (raw[i] > seed[i] || raw[i] > cover[i]) throw std::logic_error("cover inclusion");
    }
    write(seed, "seed"); write(raw,"raw"); write(cover,"cover");
    write(pre,"pre");
    write(std::vector<Count>(short_keys.begin(), short_keys.end()),"short_keys");
    std::cout << B << ' ' << C << '\n';
}
