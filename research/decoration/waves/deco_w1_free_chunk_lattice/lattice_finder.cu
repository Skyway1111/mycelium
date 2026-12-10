#include "cli.hpp"
#include <cuda_runtime.h>

using namespace app;
constexpr unsigned capacity = 65536, threads = 128;
struct Match { u64 d, s; i64 x, z; };

struct DeviceEmit {
    Match *out;
    unsigned *used;
    u64 d, s;
    bool non_origin;
    __device__ void operator()(i64 x, i64 z) const {
        if (non_origin && !x && !z) return;
        unsigned pos = atomicAdd(used, 0u);
        while (pos <= capacity) {
            unsigned old = atomicCAS(used, pos, pos + 1);
            if (old == pos) {
                if (pos < capacity) out[pos] = {d, s, x, z};
                return;
            }
            pos = old;
        }
    }
};

template<bool warp_per_seed>
__global__ void search(const u64 *targets, size_t size, u64 start, unsigned count,
                       unsigned nibble, i64 radius, bool non_origin, Match *out, unsigned *used) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = warp_per_seed ? id / 32 : id;
    if (i >= count) return;
    u64 high = start + i, s = (high << 4) | nibble;
    Query q;
    unsigned lane = 0;
    if constexpr (warp_per_seed) {
        __shared__ Query shared[threads / 32];
        lane = threadIdx.x % 32;
        unsigned warp = threadIdx.x / 32;
        if (!lane) shared[warp] = Query::prepare(Coefficients::for_seed(s), radius);
        __syncwarp();
        q = shared[warp];
    } else q = Query::prepare(Coefficients::for_seed(s), radius);
    for (size_t j = lane; j < size; j += warp_per_seed ? 32 : 1) {
        u64 target = targets[j];
        DeviceEmit emit{out, used, (target << 4) | nibble, s, non_origin};
        for (Vec p : q.enumerate(high ^ target, radius)) emit(p.x, p.z);
    }
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> struct DeviceArray {
    T *ptr = nullptr;
    explicit DeviceArray(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~DeviceArray() { cudaFree(ptr); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
};
static Stats gpu_find(const Options &opt, Clock::time_point start) {
    Stats stats;
    DeviceArray<Match> out(capacity);
    DeviceArray<unsigned> used(1);
    auto record = [&](Match m) {
        if (opt.first && stats.hits) return;
        hit(m.d, m.s, m.x, m.z, opt.radius, opt.summary);
        if (!stats.hits++) stats.first_ms = 1000 * seconds(start);
    };
    for (unsigned n = 0; n < 16; ++n) {
        const auto &b = opt.buckets[n];
        if (b.empty()) continue;
        DeviceArray<u64> targets(b.size());
        check(cudaMemcpy(targets.ptr, b.data(), b.size() * sizeof(u64), cudaMemcpyHostToDevice));
        unsigned tile = unsigned(std::max<size_t>(1, std::min<size_t>(65536, (1u << 24) / b.size())));
        for (u64 offset = 0; offset < opt.count; offset += tile) {
            unsigned count = unsigned(std::min<u64>(opt.count - offset, tile));
            u64 high = opt.start + offset;
            check(cudaMemset(used.ptr, 0, sizeof(unsigned)));
            if (b.size() >= 32)
                search<true><<<(32 * count + threads - 1) / threads, threads>>>(
                    targets.ptr, b.size(), high, count, n, opt.radius, opt.non_origin, out.ptr, used.ptr);
            else
                search<false><<<(count + threads - 1) / threads, threads>>>(
                    targets.ptr, b.size(), high, count, n, opt.radius, opt.non_origin, out.ptr, used.ptr);
            check(cudaGetLastError());
            unsigned valid;
            check(cudaMemcpy(&valid, used.ptr, sizeof(valid), cudaMemcpyDeviceToHost));
            if (valid <= capacity || opt.first) {
                if (opt.first) valid = std::min(valid, 1u);
                if (valid) {
                    std::vector<Match> matches(valid);
                    check(cudaMemcpy(matches.data(), out.ptr, valid * sizeof(Match), cudaMemcpyDeviceToHost));
                    for (Match m : matches) record(m);
                }
            } else {
                // A dense tile is rare. Replay it once without a capacity limit.
                for (u64 h = high; h < high + count; ++h) {
                    u64 s = (h << 4) | n;
                    Query q = Query::prepare(Coefficients::for_seed(s), opt.radius);
                    for (u64 target : b) {
                        for (Vec p : q.enumerate(h ^ target, opt.radius))
                            if (!opt.non_origin || p.x || p.z) record({(target << 4) | n, s, p.x, p.z});
                    }
                }
            }
            stats.worlds += count;
            stats.pairs += u128(count) * b.size();
            if (opt.first && stats.hits) return stats;
        }
    }
    return stats;
}

int main(int argc, char **argv) { return run(argc, argv, gpu_find); }
