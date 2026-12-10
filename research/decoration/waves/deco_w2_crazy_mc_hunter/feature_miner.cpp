#include "cli.hpp"
#include <bit>
#include <cinttypes>
#include <omp.h>

using namespace app;
using u32 = std::uint32_t;

static Rng seeded(u64 feature) {
    u64 u = feature ^ 0x6a09e667f3bcc909ULL;
    return {mix(u), mix(u + 0x9e3779b97f4a7c15ULL)};
}

static u32 direct_int(Rng &rng, u32 bound) {
    if (!bound || bound > INT32_MAX) throw std::runtime_error("invalid bound");
    u64 product = u64(u32(rng.next())) * bound;
    if (u32(product) < bound) {
        const u32 limit = -bound % bound;
        while (u32(product) < limit) product = u64(u32(rng.next())) * bound;
    }
    return product >> 32;
}

struct Worldgen {
    Rng state;
    u32 bits(int n) { return state.next() >> (64 - n); }
    u32 bounded(u32 bound) {
        if (!bound || bound > INT32_MAX) throw std::runtime_error("invalid bound");
        u32 value = bits(31);
        if (std::has_single_bit(bound)) return (u64(value) * bound) >> 31;
        for (;;) {
            u32 result = value % bound;
            if (value - result + bound - 1 <= INT32_MAX) return result;
            value = bits(31);
        }
    }
    u64 double53() {
        u64 high = bits(26);
        return (high << 27) | bits(27);
    }
};

struct Geode {
    u32 rarity24, x, z, points, crack24;
    int y;
    u64 crack_size53;
};

// Prefix through GeodeFeature's generateCrackChance decision, conditional on biome placement.
static bool sealed_geode(u64 feature, Geode &g) {
    Worldgen rng{seeded(feature)};
    g.rarity24 = rng.bits(24);
    if (!(g.rarity24 * 0x1p-24f < 1.0f / 24.0f)) return false;
    g.x = rng.bounded(16);
    g.z = rng.bounded(16);
    g.y = -58 + int(rng.bounded(89));
    if (g.y < 28) return false;
    g.points = 3 + rng.bounded(2);
    if (g.points != 4) return false;
    g.crack_size53 = rng.double53();
    g.crack24 = rng.bits(24);
    return g.crack24 * 0x1p-24 >= 0.95;
}

static void write_roll(u64 feature, u64 salt, const Geode &g) {
    std::printf("%" PRId64 "\t%" PRId64 "\t%d\t%u\t%u\t%u\t%u\t%" PRIu64 "\t%u\n",
                i64(feature - salt), i64(feature), g.y, g.x, g.z, g.points,
                g.rarity24, g.crack_size53, g.crack24);
}

static constexpr char header[] =
    "decorationSeed\tfeatureSeed\tscoreY\toffsetX\toffsetZ\tpoints\trarity24\tcrackSize53\tcrack24";

int main(int argc, char **argv) {
    try {
        if (argc >= 2 && std::string_view(argv[1]) == "draws" && argc == 4) {
            auto seed = number(argv[2], true);
            Rng direct = seeded(seed);
            Worldgen wrapped{seeded(seed)};
            auto b = number(argv[3]);
            if (!b || b > INT32_MAX) throw std::runtime_error("invalid bound");
            for (int i = 0; i < 16; ++i)
                std::printf("%u\t%u\n", direct_int(direct, b), wrapped.bounded(b));
            return 0;
        }
        if (argc < 4) throw std::runtime_error(
            "usage: feature_miner mine FIRST_FEATURE COUNT [--stride N] [--step N] [--index N]\n"
            "       feature_miner box WORLD RADIUS [--step N] [--index N]\n"
            "       feature_miner draws SEED BOUND");
        std::string_view mode = argv[1];
        u64 first = number(argv[2], true), count = number(argv[3]), stride = 1, step = 2, index = 2;
        for (int i = 4; i < argc; i += 2) {
            if (i + 1 == argc) throw std::runtime_error("option requires a value");
            std::string_view flag = argv[i];
            u64 v = number(argv[i + 1]);
            if (flag == "--stride" && mode == "mine") stride = v;
            else if (flag == "--step") step = v;
            else if (flag == "--index") index = v;
            else throw std::runtime_error("unknown option");
        }
        if (step > INT32_MAX || index > INT32_MAX || !stride) throw std::runtime_error("invalid options");
        u64 salt = index + u64(i64(std::bit_cast<int32_t>(u32(step * 10000))));
        u64 side = 0;
        if (mode == "box") {
            if (count > u64(max_radius)) throw std::runtime_error("invalid radius");
            side = 2 * count + 1;
            count = side * side;
        } else if (mode != "mine") throw std::runtime_error("unknown mode");
        else if (std::countr_zero(stride) && count > (u64(1) << (64 - std::countr_zero(stride))))
            throw std::runtime_error("stride repeats within shard");
        auto ab = Coefficients::for_seed(first);
        u64 accepted = 0;
        std::puts(header);
        auto start = Clock::now();
        #pragma omp parallel for reduction(+:accepted) schedule(static)
        for (u64 i = 0; i < count; ++i) {
            u64 feature = first + i * stride;
            if (side) {
                i64 x = i64(i % side) - i64(side / 2), z = i64(i / side) - i64(side / 2);
                if (!x && !z) continue;
                feature = ab.forward(first, x, z) + salt;
            }
            Geode g;
            if (sealed_geode(feature, g)) {
                write_roll(feature, salt, g);
                ++accepted;
            }
        }
        double elapsed = seconds(start);
        u64 tested = count - (side != 0);
        std::fprintf(stderr, "trials=%" PRIu64 " accepted=%" PRIu64
                     " seconds=%.6f trials_per_second=%.3f threads=%d\n",
                     tested, accepted, elapsed, tested / elapsed, omp_get_max_threads());
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
