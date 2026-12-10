// Independent counting oracles for small squares and full-height column sweeps.
#include "lattice.hpp"
#include <array>
#include <cstdlib>
#include <iostream>
#include <map>

using namespace lattice;

static u64 checks = 0, points = 0, state = 0xdec018;
static u64 random64() { return mix(state += 0x9e3779b97f4a7c15ULL); }
static void require(bool ok) { if (!ok) std::abort(); }

static void check_basis(Query q, Coefficients ab) {
    Vec v = q.basis.v, w = q.basis.w;
    require((ab.a * u64(v.x) + ab.b * u64(v.z)) % modulus == 0);
    require((ab.a * u64(w.x) + ab.b * u64(w.z)) % modulus == 0);
    require(wide(v.x) * w.z - wide(v.z) * w.x == modulus);
    require(dot(v, v) <= dot(w, w));
    wide d = 2 * dot(v, w);
    require(d >= -dot(v, v) && d <= dot(v, v));
    require(q.row_bound < modulus / 2 && ab.a * inverse(ab.a) == 1);
}

static void compare(const Query &q, Coefficients ab, u64 rhs, i64 r, i64 expected) {
    auto matches = q.enumerate(rhs, r);
    require(matches.count == expected);
    Vec last{};
    i64 i = 0;
    for (Vec p : matches) {
        require(abs64(p.x) <= r && abs64(p.z) <= r);
        require(((ab.a * u64(p.x) + ab.b * u64(p.z)) & mask) == rhs);
        if (i++) require(p.x != last.x || p.z != last.z);
        last = p;
    }
    require(i == expected);
    points += i;
    ++checks;
}

static void small(Coefficients ab, i64 r) {
    Query q = Query::prepare(ab, r);
    check_basis(q, ab);
    std::map<u64, i64> brute;
    for (i64 z = -r; z <= r; ++z)
        for (i64 x = -r; x <= r; ++x)
            ++brute[(ab.a * u64(x) + ab.b * u64(z)) & mask];
    for (auto [rhs, count] : brute) compare(q, ab, rhs, r, count);
    for (int i = 0; i < 8; ++i) {
        u64 rhs = random64() & mask;
        compare(q, ab, rhs, r, brute[rhs]);
    }
}

static void tall(Coefficients ab, i64 r, i64 x0, i64 z0) {
    Query q = Query::prepare(ab, r);
    check_basis(q, ab);
    u64 rhs = (ab.a * u64(x0) + ab.b * u64(z0)) & mask;
    // Solve independently for x in each z row. Width < modulus gives at most one.
    u64 inv = inverse(ab.a), x = inv * (rhs + u64(r) * ab.b), step = inv * ab.b;
    i64 count = 0;
    for (i64 z = -r; z <= r; ++z, x -= step) count += abs64(centered(x)) <= r;
    compare(q, ab, rhs, r, count);
}

int main() {
    for (unsigned i = 0; i < 4096; ++i)
        small(Coefficients::for_seed(random64()), i % 11);
    for (u64 q = 1; q < 256; q += 2)
        for (u64 offset : {u64(0), modulus / 2, modulus / 4, modulus / 8}) {
            small({1, q + offset}, 17);
            small({1, -q - offset}, 17);
        }
    for (u64 a : {u64(1), ~u64(0), (u64{1} << 63) | 1}) {
        for (u64 q : {u64(1), mask, modulus / 2 - 1, modulus / 4 + 3,
                      u64(1073741825), u64(0xc001b33f51d)}) {
            Coefficients ab{a, a * q};
            tall(ab, max_radius, -max_radius, max_radius);
            tall(ab, max_radius, max_radius, max_radius);
            tall(ab, max_radius, 0, 0);
        }
    }
    for (i64 r : {64, 625, 1000, 10000, 100000, 1875000})
        for (int i = 0; i < 8; ++i)
            tall(Coefficients::for_seed(random64()), r, (i & 1) ? -r : r, (i & 2) ? -r : r);
    std::cout << checks << " exact target counts, " << points << " in-box tuples verified\n";
}
