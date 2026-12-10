#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using U = uint64_t;
using Wide = __uint128_t;
constexpr U K1 = 0xbf58476d1ce4e5b9ULL;
constexpr U K2 = 0x94d049bb133111ebULL;
constexpr U G = 0x9e3779b97f4a7c15ULL;

inline U low(int bits) { return bits == 64 ? ~U(0) : (U(1) << bits) - 1; }
inline U parity(U x) { return std::popcount(x) & 1; }
inline U unshift(U x, int s) {
    for (; s < 64; s *= 2) x ^= x >> s;
    return x;
}
inline U odd_inverse(U k) {
    U t = 1;
    for (int j = 0; j < 6; ++j) t *= 2 - k*t;
    return t;
}
inline int pivot(Wide x) {
    U high = x >> 64;
    return high ? 127 - std::countl_zero(high) : 63 - std::countl_zero(U(x));
}
struct Basis {
    std::array<Wide,128> pivots{};
    int size = 0;
    Wide reduce(Wide x) const {
        while (x) {
            auto p = pivots[pivot(x)];
            if (!p) break;
            x ^= p;
        }
        return x;
    }
    bool add(Wide x) {
        x = reduce(x);
        if (!x) return false;
        pivots[pivot(x)] = x;
        ++size;
        return true;
    }
};

struct Mix {
    int n, a, b;
    U mask;
    explicit Mix(int width): n(width), a((30*n+32)/64), b((27*n+32)/64), mask(low(n)) {}
    U v(U u) const { return u ^ (u >> a); }
    U y(U u) const { return K1 * v(u) & mask; }
    U w(U u) const { U z=y(u); return z ^ (z >> b); }
    U f(U u) const { return K2 * w(u) & mask; }
    U seed(U value, int basis) const {
        static const U i1=odd_inverse(K1), i2=odd_inverse(K2);
        if (basis == 4) value = value * i2 & mask;
        if (basis >= 3) value = unshift(value, b);
        if (basis >= 2) value = value * i1 & mask;
        if (basis >= 1) value = unshift(value, a);
        return value;
    }
    Wide graph(U u) const { return Wide(f((u+G)&mask)) << 64 | f(u); }
};

struct Matrix {
    int n, bytes;
    std::array<std::array<U,256>,16> table{};
    explicit Matrix(int width, U index=0): n(width), bytes((n+7)/8) {
        std::mt19937_64 rng(0x51defaceabacULL + n + 129*index);
        for (int side=0; side<2; ++side) {
            Basis independent;
            std::array<U,64> cols{};
            for (int i=0; i<n; ++i) {
                do { cols[i]=rng() & low(n); } while (!independent.add(cols[i]));
            }
            for (int j=0; j<bytes; ++j) {
                auto &t=table[side*8+j];
                for (int k=1; k<256; ++k)
                    t[k]=t[k&(k-1)] ^ cols[8*j+std::countr_zero(unsigned(k))];
            }
        }
    }
    U operator()(Wide x) const {
        U l=x, h=x>>64, value=0;
        for (int j=0; j<bytes; ++j) {
            value ^= table[j][l&255] ^ table[8+j][h&255];
            l >>= 8; h >>= 8;
        }
        return value;
    }
};
