#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define LATTICE_HD __host__ __device__
#else
#define LATTICE_HD
#endif

namespace lattice {
using u64 = std::uint64_t;
using i64 = std::int64_t;
using wide = __int128;
constexpr u64 modulus = u64{1} << 60, mask = modulus - 1;
constexpr i64 max_radius = 1875000;

LATTICE_HD inline u64 rotate(u64 x, int r) { return (x << r) | (x >> (64 - r)); }
LATTICE_HD inline u64 mix(u64 x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    u64 lo, hi;
    LATTICE_HD u64 next() {
        u64 value = rotate(lo + hi, 17) + lo;
        hi ^= lo;
        lo = rotate(lo, 49) ^ hi ^ (hi << 21);
        hi = rotate(hi, 28);
        return value;
    }
    LATTICE_HD u64 odd_long() {
        u64 high = next() & 0xffffffff00000000ULL;
        u64 low = next() >> 32;
        return (high + (low ^ 0x80000000ULL) - 0x80000000ULL) | 1;
    }
};
struct Coefficients {
    u64 a, b;
    LATTICE_HD static Coefficients for_seed(u64 seed) {
        u64 x = seed ^ 0x6a09e667f3bcc909ULL;
        Rng rng{mix(x), mix(x + 0x9e3779b97f4a7c15ULL)};
        return {rng.odd_long(), rng.odd_long()};
    }
    LATTICE_HD u64 forward(u64 seed, i64 x, i64 z) const {
        return seed ^ ((a * u64(x) + b * u64(z)) << 4);
    }
};
LATTICE_HD inline u64 inverse(u64 odd) {
    u64 x = (3 * odd) ^ 2;  // Five correct low bits for every odd input.
    for (int i = 0; i < 4; ++i) x *= 2 - odd * x;
    return x;
}

struct Vec { i64 x, z; };
LATTICE_HD inline wide dot(Vec a, Vec b) { return wide(a.x) * b.x + wide(a.z) * b.z; }
LATTICE_HD inline i64 abs64(i64 x) { return x < 0 ? -x : x; }
LATTICE_HD inline i64 centered(u64 n) {
    constexpr i64 half = modulus / 2;
    return i64((n + half) & mask) - half;
}
struct Basis { Vec v, w; };
LATTICE_HD inline Basis reduce(u64 q) {
    // Euclid on x first. This avoids wide division while the remainder is large.
    Vec w{i64(modulus), 0}, v{i64(q), -1};
    while (v.x > (i64{1} << 30)) {
        i64 k = w.x / v.x;
        Vec next{w.x - k * v.x, w.z - k * v.z};
        w = v;
        v = next;
    }
    for (;;) {
        wide n = dot(v, v);
        if (dot(w, w) < n) {
            Vec old = w;
            w = v;
            v = old;
            continue;
        }
        wide d = dot(v, w);
        if (2 * d <= n && -2 * d <= n) break;
        i64 k = i64((d + (d < 0 ? -n / 2 : n / 2)) / n);
        w = {i64(w.x - wide(k) * v.x), i64(w.z - wide(k) * v.z)};
    }
    if (wide(v.x) * w.z < wide(v.z) * w.x) w = {-w.x, -w.z};
    return {v, w};
}

LATTICE_HD inline i64 floor_div(i64 n, i64 positive) {
    return n / positive - (n % positive < 0);
}
LATTICE_HD inline bool clip(i64 p, i64 step, i64 radius, i64 &lo, i64 &hi) {
    if (!step) return abs64(p) <= radius;
    if (step < 0) { p = -p; step = -step; }
    i64 first = -floor_div(radius + p, step);
    i64 last = floor_div(radius - p, step);
    if (lo < first) lo = first;
    if (last < hi) hi = last;
    return lo <= hi;
}

struct Points {
    Vec first{}, step{};
    i64 count = 0;
    struct Iterator {
        Vec p, step;
        i64 left;
        LATTICE_HD Vec operator*() const { return p; }
        LATTICE_HD void operator++() { p.x += step.x; p.z += step.z; --left; }
        LATTICE_HD bool operator!=(const Iterator &other) const { return left != other.left; }
    };
    LATTICE_HD Iterator begin() const { return {first, step, count}; }
    LATTICE_HD Iterator end() const { return {{}, {}, 0}; }
};

struct Query {
    Basis basis;
    u64 row_key, column_key, row_bound, column_bound;
    LATTICE_HD static Query prepare(Coefficients ab, i64 radius) {
        u64 inv = inverse(ab.a);
        Basis basis = reduce(ab.b * inv & mask);
        Vec v = basis.v, w = basis.w;
        wide bound = wide(radius) * (abs64(w.x) + abs64(w.z));
        return {basis, -u64(v.z) * inv, u64(w.z) * inv,
                u64(radius * (abs64(v.x) + abs64(v.z))),
                bound >= modulus / 2 ? modulus / 2 : u64(bound)};
    }
    // The signed residue t determines the only possible lattice row.
    LATTICE_HD Points on_row(u64 rhs, i64 t, i64 radius) const {
        i64 u = centered(column_key * rhs);
        if (u64(abs64(u)) > column_bound) return {};
        Vec v = basis.v, w = basis.w;
        i64 x = i64((wide(u) * v.x + wide(t) * w.x) >> 60);
        i64 z = i64((wide(u) * v.z + wide(t) * w.z) >> 60);
        if (column_bound < modulus / 2) {
            return {{x, z}, v, abs64(x) <= radius && abs64(z) <= radius};
        }
        i64 lo = -(i64{1} << 61), hi = -lo;
        if (!clip(x, v.x, radius, lo, hi) || !clip(z, v.z, radius, lo, hi)) return {};
        x += lo * v.x;
        z += lo * v.z;
        return {{x, z}, v, hi - lo + 1};
    }
    LATTICE_HD Points enumerate(u64 rhs, i64 radius) const {
        i64 t = centered(rhs * row_key);
        return u64(abs64(t)) <= row_bound ? on_row(rhs, t, radius) : Points{};
    }
};
} // namespace lattice
