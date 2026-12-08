#pragma once

#include "lattice.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace app {
using namespace lattice;
using Clock = std::chrono::steady_clock;
using u128 = unsigned __int128;
using Targets = std::array<std::vector<u64>, 16>;

inline u64 number(std::string_view text, bool signed_seed = false) {
    bool neg = signed_seed && !text.empty() && text.front() == '-';
    if (neg) text.remove_prefix(1);
    u64 n = 0;
    auto result = std::from_chars(text.data(), text.data() + text.size(), n);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
        (neg && n > (u64{1} << 63)))
        throw std::runtime_error("invalid decimal integer " + std::string(text));
    return neg ? -n : n;
}
inline Targets targets(std::string_view arg) {
    Targets buckets;
    auto add = [&](u64 d) { buckets[d & 15].push_back(d >> 4); };
    if (!arg.empty() && arg.front() == '@') {
        std::ifstream input{std::string(arg.substr(1))};
        if (!input) throw std::runtime_error("cannot open target file");
        std::string token;
        while (input >> token) add(number(token, true));
        if (input.bad()) throw std::runtime_error("error reading targets");
    } else add(number(arg, true));
    bool any = false;
    for (auto &b : buckets) {
        std::sort(b.begin(), b.end());
        b.erase(std::unique(b.begin(), b.end()), b.end());
        any |= !b.empty();
    }
    if (!any) throw std::runtime_error("empty target list");
    return buckets;
}
struct Options {
    Targets buckets;
    i64 radius;
    u64 start, count;
    bool summary = false, first = false, non_origin = false;
};
struct Stats {
    u128 worlds = 0, pairs = 0, hits = 0;
    double first_ms = -1;
};
inline std::string decimal(u128 value) {
    std::string s;
    do { s.push_back(char('0' + value % 10)); value /= 10; } while (value);
    std::reverse(s.begin(), s.end());
    return s;
}
inline void hit(u64 target, u64 world, i64 x, i64 z, i64 radius, bool summary) {
    if (abs64(x) > radius || abs64(z) > radius ||
        Coefficients::for_seed(world).forward(world, x, z) != target) {
        std::fputs("forward verification failed\n", stderr);
        std::abort();
    }
    if (!summary)
        std::printf("%lld %lld %lld %lld\n", (long long)i64(target), (long long)i64(world),
                    (long long)x, (long long)z);
}
inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

template<class Find>
int run(int argc, char **argv, Find find) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "origin") {
            auto b = targets(argv[2]);
            for (unsigned nibble = 0; nibble < b.size(); ++nibble)
                for (u64 high : b[nibble]) {
                    u64 d = (high << 4) | nibble;
                    hit(d, d, 0, 0, 0, false);
                }
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) != "find") {
            u64 s = number(argv[1], true);
            i64 x = i64(number(argv[2], true)), z = i64(number(argv[3], true));
            auto ab = Coefficients::for_seed(s);
            std::cout << "a = " << i64(ab.a) << "\nb = " << i64(ab.b)
                      << "\ndecorationSeed = " << i64(ab.forward(s, x, z)) << '\n';
            return 0;
        }
        if (argc < 6 || std::string_view(argv[1]) != "find")
            throw std::runtime_error(
                "usage: finder WORLD CHUNK_X CHUNK_Z\n"
                "       finder origin DECORATION|@FILE\n"
                "       finder find DECORATION|@FILE RADIUS START COUNT [--non-origin] [--first] [--summary]\n"
                "START and COUNT address the upper 60 world bits in each populated nibble bucket.");
        Options opt{targets(argv[2]), i64(number(argv[3])), number(argv[4]), number(argv[5])};
        if (opt.radius < 0 || opt.radius > max_radius ||
            opt.start > modulus || opt.count > modulus - opt.start)
            throw std::runtime_error("radius or 60-bit search interval out of range");
        for (int i = 6; i < argc; ++i) {
            std::string_view flag(argv[i]);
            if (flag == "--summary") opt.summary = true;
            else if (flag == "--first") opt.first = true;
            else if (flag == "--non-origin") opt.non_origin = true;
            else throw std::runtime_error("unrecognized option " + std::string(flag));
        }
        auto start = Clock::now();
        Stats stats;
        if (!opt.non_origin && (opt.first || opt.radius == 0)) {
            for (unsigned n = 0; n < 16; ++n) {
                const auto &b = opt.buckets[n];
                auto i = std::lower_bound(b.begin(), b.end(), opt.start);
                for (; i != b.end() && *i < opt.start + opt.count; ++i) {
                    u64 d = (*i << 4) | n;
                    hit(d, d, 0, 0, 0, opt.summary);
                    if (!stats.hits++) stats.first_ms = 1000 * seconds(start);
                    if (opt.first) break;
                }
                if (opt.first && stats.hits) break;
            }
        }
        if (opt.radius > 0 && !(opt.first && stats.hits)) stats = find(opt, start);
        double elapsed = seconds(start);
        std::cerr << std::setprecision(9) << "worlds=" << decimal(stats.worlds)
                  << " pairs=" << decimal(stats.pairs) << " hits=" << decimal(stats.hits)
                  << " seconds=" << elapsed << " first_ms=" << stats.first_ms
                  << " pairs_per_second=" << double(stats.pairs) / elapsed << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
} // namespace app
