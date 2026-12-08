#include "cli.hpp"
#include <atomic>
#if defined(__AVX2__) || defined(__AVX512DQ__)
#include <immintrin.h>
#endif

using namespace app;

#if defined(__AVX512DQ__)
constexpr size_t lanes_per_vector = 8;
static inline unsigned row_lanes(const u64 *d, u64 high, u64 key, u64 bound) {
    auto rhs = _mm512_xor_si512(_mm512_set1_epi64(high), _mm512_loadu_si512(d));
    auto prod = _mm512_mullo_epi64(rhs, _mm512_set1_epi64(key));
    auto t = _mm512_srai_epi64(_mm512_slli_epi64(prod, 4), 4);
    return _mm512_cmp_epi64_mask(_mm512_abs_epi64(t), _mm512_set1_epi64(bound), _MM_CMPINT_LE);
}
#elif defined(__AVX2__)
constexpr size_t lanes_per_vector = 4;
static inline unsigned row_lanes(const u64 *d, u64 high, u64 key, u64 bound) {
    auto rhs = _mm256_xor_si256(_mm256_set1_epi64x(high),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d)));
    auto k = _mm256_set1_epi64x(key);
    auto cross = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(rhs, 32), k),
                                  _mm256_mul_epu32(rhs, _mm256_set1_epi64x(key >> 32)));
    auto prod = _mm256_add_epi64(_mm256_mul_epu32(rhs, k), _mm256_slli_epi64(cross, 32));
    auto offset = _mm256_and_si256(_mm256_add_epi64(prod, _mm256_set1_epi64x(bound)),
                                   _mm256_set1_epi64x(mask));
    auto miss = _mm256_cmpgt_epi64(offset, _mm256_set1_epi64x(2 * bound));
    return unsigned(~_mm256_movemask_pd(_mm256_castsi256_pd(miss))) & 15;
}
#endif

template<class Emit>
static inline void batch(const Query &q, u64 high, const std::vector<u64> &b, i64 r, Emit emit) {
    size_t i = 0;
#if defined(__AVX512DQ__) || defined(__AVX2__)
    for (; i + lanes_per_vector <= b.size(); i += lanes_per_vector) {
        unsigned lanes = row_lanes(b.data() + i, high, q.row_key, q.row_bound);
        while (lanes) {
            size_t j = i + __builtin_ctz(lanes);
            u64 rhs = high ^ b[j];
            for (Vec p : q.on_row(rhs, centered(rhs * q.row_key), r)) emit(b[j], p.x, p.z);
            lanes &= lanes - 1;
        }
    }
#endif
    for (; i < b.size(); ++i)
        for (Vec p : q.enumerate(high ^ b[i], r)) emit(b[i], p.x, p.z);
}

static Stats find_worlds(const Options &opt, Clock::time_point start) {
    Stats stats;
    std::vector<unsigned> active;
    for (unsigned n = 0; n < 16; ++n) if (!opt.buckets[n].empty()) active.push_back(n);
    std::atomic<u64> next{0};
    std::atomic<bool> done{false};
    const u64 granularity = std::max<u64>(1, 128 / active.size());
    #pragma omp parallel
    {
        u128 worlds = 0, pairs = 0;
        while (!done.load(std::memory_order_relaxed)) {
            u64 begin = next.fetch_add(granularity, std::memory_order_relaxed);
            if (begin >= opt.count) break;
            u64 end = std::min(begin + granularity, opt.count);
            for (u64 i = begin; i < end && !done.load(std::memory_order_relaxed); ++i) {
                u64 high = opt.start + i;
                for (unsigned n : active) {
                    u64 s = (high << 4) | n;
                    const auto &b = opt.buckets[n];
                    Query q = Query::prepare(Coefficients::for_seed(s), opt.radius);
                    batch(q, high, b, opt.radius, [&](u64 target, i64 x, i64 z) {
                        if (opt.non_origin && x == 0 && z == 0) return;
                        #pragma omp critical(lattice_hits)
                        {
                            if (!done.load(std::memory_order_relaxed)) {
                                hit((target << 4) | n, s, x, z, opt.radius, opt.summary);
                                if (!stats.hits++) stats.first_ms = 1000 * seconds(start);
                                if (opt.first) done.store(true, std::memory_order_relaxed);
                            }
                        }
                    });
                    ++worlds;
                    pairs += b.size();
                    if (opt.first && done.load(std::memory_order_relaxed)) break;
                }
            }
        }
        #pragma omp critical(lattice_totals)
        { stats.worlds += worlds; stats.pairs += pairs; }
    }
    return stats;
}

int main(int argc, char **argv) { return run(argc, argv, find_worlds); }
