#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
using Word = std::uint64_t;
using Wide = __int128;
Word mask(int n) { return n == 64 ? ~Word(0) : (Word(1) << n) - 1; }

// Check the relation for two supplied words, one bit pair per column.
bool accepts(int n, std::int64_t a, std::int64_t b, Word h, Word l, Word target) {
    Wide carry = 0;
    for (int i = 0; i < n; ++i) {
        Wide value = carry + Wide(a) * ((h >> i) & 1)
                           - Wide(b) * ((l >> i) & 1) - ((target >> i) & 1);
        if (value % 2 != 0) return false;
        carry = value / 2;
    }
    return true;
}

int main() {
    std::mt19937_64 rng(20261205);
    using Clock = std::chrono::steady_clock;
    for (int n : {12,16,20,24,32,40,48,56,64}) {
        Word m = mask(n);
        for (int r : {1,2,17,n-1}) {
            if (r >= n) continue;
            auto a = std::int64_t(1), b = std::bit_cast<std::int64_t>(Word(1) << r);
            std::size_t cases = n <= 20 ? 1U << n : 1U << 16;
            auto begin = Clock::now();
            std::size_t accepted = 0;
            for (std::size_t i = 0; i < cases; ++i) {
                Word x = n <= 20 ? i : rng() & m;
                Word top = x >> (n-r), h = ((x << r) & m) | top;
                accepted += accepts(n,a,b,h,x,top);
                assert(!accepts(n,a,b,h,x,top ^ (Word(1) << (n-1))));
            }
            assert(accepted == cases);
            std::cout << "{\"n\":" << n << ",\"r\":" << r << ",\"pairs\":" << cases
                      << ",\"seconds\":" << std::chrono::duration<double>(Clock::now()-begin).count() << "}\n";
        }
        for (int i = 0; i < 10000; ++i) {
            auto a = std::bit_cast<std::int64_t>(rng()), b = std::bit_cast<std::int64_t>(rng());
            Word l = rng() & m, h = rng() & m;
            Word target = (Word(a)*h-Word(b)*l)&m;
            assert(accepts(n,a,b,h,l,target));
            assert(!accepts(n,a,b,h,l,target ^ (Word(1) << (i%n))));
        }
        for (std::int64_t a : std::array<std::int64_t,6>{0,-1,1,2,INT64_MIN,INT64_MAX})
            for (std::int64_t b : std::array<std::int64_t,6>{0,-1,1,2,INT64_MIN,INT64_MAX}) {
                Word h = rng() & m, l = rng() & m;
                assert(accepts(n,a,b,h,l,(Word(a)*h-Word(b)*l)&m));
            }
    }
}
