#include "cli.hpp"
#include <cuda_runtime.h>

using namespace app;
constexpr unsigned columns = 32, rows = 256, cut = 9, matrix = columns * rows;
constexpr u64 lowmask = (u64{1} << cut) - 1, silver = 0x6a09e667f3bcc909ULL;
constexpr u64 golden = 0x9e3779b97f4a7c15ULL, m1 = 0xbf58476d1ce4e5b9ULL;
constexpr unsigned threads = 256, warps = threads / 32, stripe = 4096, capacity = 65536;

// A 256-row matrix shares both low-fragment M1 products for every column.
struct Fragments {
    u64 a_high[rows], b_high[rows + 1];
    u64 a_low[columns], b_low[2][columns];
    unsigned last;
};

__global__ void fragments(Fragments *tables, u64 aligned, unsigned nibble) {
    unsigned k = threadIdx.x;
    u64 start = (aligned + u64(blockIdx.x) * matrix) << 4;
    u64 tile = (start ^ silver) & ~(u64(matrix * 16) - 1);
    u64 bstart = (tile + golden) & ~lowmask;
    auto &f = tables[blockIdx.x];
    u64 a = tile + (u64(k) << cut), b = bstart + (u64(k) << cut);
    f.a_high[k] = ((a ^ (a >> 30)) & ~lowmask) * m1;
    f.b_high[k] = ((b ^ (b >> 30)) & ~lowmask) * m1;
    if (!k) {
        b += u64(rows) << cut;
        f.b_high[rows] = ((b ^ (b >> 30)) & ~lowmask) * m1;
        f.last = unsigned(((u64(1) << 30) - 1 - (bstart & ((u64(1) << 30) - 1))) >> cut);
    }
    if (k < columns) {
        u64 low = (k << 4) | ((nibble ^ silver) & 15), blow = (low + golden) & lowmask;
        f.a_low[k] = ((low ^ (tile >> 30)) & lowmask) * m1;
        for (unsigned crossed = 0; crossed <= 1; ++crossed)
            f.b_low[crossed][k] = ((blow ^ ((bstart >> 30) + crossed)) & lowmask) * m1;
    }
}

__device__ __forceinline__ u64 finish(u64 p) {
    p = (p ^ (p >> 27)) * 0x94d049bb133111ebULL;
    return p ^ (p >> 31);
}

struct Keys { u64 row, row_bound, column, column_bound; };

__global__ void prepare(const Fragments *tables, Keys *keys, u64 start, unsigned count,
                        unsigned nibble, i64 radius, u64 column_limit) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u64 seed = ((start + i) << 4) | nibble, u = seed ^ silver;
    const auto &f = tables[(unsigned(start % matrix) + i) / matrix];
    unsigned j = unsigned(u >> cut) & (rows - 1), k = unsigned(u >> 4) & (columns - 1);
    unsigned b = j + (((u & lowmask) + (golden & lowmask)) >> cut);
    Rng rng{finish(f.a_high[j] + f.a_low[k]), finish(f.b_high[b] + f.b_low[b > f.last][k])};
    u64 inv = inverse(rng.odd_long());
    Vec v{i64(rng.odd_long() * inv & mask), -1}, w{i64(modulus), 0};
    while (v.x > (i64{1} << 30)) {
        i64 q = __float2uint_rz(__fdividef(float(w.x), float(v.x)));
        i64 residual = w.x - q * v.x;
        if (residual < 0 || residual >= v.x) {
            q = u64(w.x) / u64(v.x);
            residual = w.x - q * v.x;
        }
        Vec next{residual, w.z - q * v.z};
        w = v;
        v = next;
    }
    // Any integer Gauss shear preserves the lattice. Only the cheaper dual box matters here.
    double dot = double(w.x) * v.x + double(w.z) * v.z;
    double norm = double(v.x) * v.x + double(v.z) * v.z;
    i64 kproj = __double2ll_rn(dot / norm);
    w.x -= kproj * v.x;
    w.z -= kproj * v.z;
    u64 vl = abs64(v.x) + abs64(v.z), wl = abs64(w.x) + abs64(w.z);
    if (wl < vl) { Vec t = w; w = v; v = t; u64 l = wl; wl = vl; vl = l; }
    keys[i] = {-u64(v.z) * inv, vl * radius, u64(w.z) * inv,
               wl > column_limit ? modulus / 2 : wl * radius};
}

struct Candidate { u64 d, world; };
__global__ void screen(const u64 *targets, size_t size, const Keys *keys, u64 start, unsigned count,
                       unsigned nibble, Candidate *out, unsigned *used) {
    __shared__ u64 tile[threads];
    unsigned lane = threadIdx.x & 31, i = blockIdx.x * warps + threadIdx.x / 32;
    bool active = i < count;
    u64 high = start + i;
    Keys q = active ? keys[i] : Keys{};
    size_t begin = size_t(blockIdx.y) * stripe, end = min(size, begin + stripe);
    for (size_t base = begin; base < end; base += threads) {
        if (base + threadIdx.x < end) tile[threadIdx.x] = targets[base + threadIdx.x];
        __syncthreads();
        if (active) {
            #pragma unroll
            for (unsigned j = lane; j < threads; j += 32) {
                if (base + j >= end) break;
                u64 d = tile[j], rhs = high ^ d;
                if (((rhs * q.row + q.row_bound) & mask) > 2 * q.row_bound) continue;
                if (((rhs * q.column + q.column_bound) & mask) > 2 * q.column_bound) continue;
                unsigned slot = atomicAdd(used, 1u);
                if (slot < capacity) out[slot] = {(d << 4) | nibble, (high << 4) | nibble};
            }
        }
        __syncthreads();
    }
}

static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<class T> struct Array {
    T *ptr;
    explicit Array(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Array() { cudaFree(ptr); }
    Array(const Array &) = delete;
    Array &operator=(const Array &) = delete;
};

static Stats find_gpu(const Options &o, Clock::time_point timer) {
    Stats s;
    Array<Candidate> out(capacity);
    Array<unsigned> used(1);
    auto recover = [&](Candidate c) {
        auto q = Query::prepare(Coefficients::for_seed(c.world), o.radius);
        for (auto p : q.enumerate((c.world ^ c.d) >> 4, o.radius)) {
            if (o.non_origin && !p.x && !p.z) continue;
            hit(c.d, c.world, p.x, p.z, o.radius, o.summary);
            if (!s.hits++) s.first_ms = seconds(timer) * 1000;
            if (o.first) break;
        }
    };
    for (unsigned n = 0; n < 16; ++n) {
        const auto &bucket = o.buckets[n];
        if (bucket.empty()) continue;
        // Bound each launch below 2^31 pairs, including result-counter increments.
        for (size_t tb = 0; tb < bucket.size(); tb += 1u << 20) {
            size_t m = std::min<size_t>(bucket.size() - tb, 1u << 20);
            Array<u64> targets(m);
            check(cudaMemcpy(targets.ptr, bucket.data() + tb, m * sizeof(u64), cudaMemcpyHostToDevice));
            unsigned slab = unsigned(std::min<size_t>(131072, (1u << 30) / m));
            Array<Keys> keys(std::min<u64>(slab, o.count) + 1);
            Array<Fragments> tables((slab + 2 * matrix - 2) / matrix);
            for (u64 offset = 0; offset < o.count; offset += slab) {
                u64 h = o.start + offset, aligned = h - h % matrix;
                unsigned count = unsigned(std::min<u64>(o.count - offset, slab));
                unsigned matrices = (h % matrix + count + matrix - 1) / matrix;
                fragments<<<matrices, rows>>>(tables.ptr, aligned, n);
                check(cudaGetLastError());
                prepare<<<(count + threads - 1) / threads, threads>>>(tables.ptr, keys.ptr, h, count,
                    n, o.radius, (modulus / 2) / u64(o.radius));
                check(cudaGetLastError());
                check(cudaMemset(used.ptr, 0, sizeof(unsigned)));
                dim3 grid((count + warps - 1) / warps, unsigned((m + stripe - 1) / stripe));
                screen<<<grid, threads>>>(targets.ptr, m, keys.ptr, h, count, n, out.ptr, used.ptr);
                check(cudaGetLastError());
                unsigned valid;
                check(cudaMemcpy(&valid, used.ptr, sizeof(valid), cudaMemcpyDeviceToHost));
                s.worlds += count;
                s.pairs += u128(count) * m;
                if (valid <= capacity) {
                    std::vector<Candidate> candidates(valid);
                    if (valid) check(cudaMemcpy(candidates.data(), out.ptr, valid * sizeof(Candidate),
                                                cudaMemcpyDeviceToHost));
                    for (auto c : candidates) { recover(c); if (o.first && s.hits) return s; }
                } else {
                    for (u64 hi = h; hi < h + count; ++hi)
                        for (size_t j = tb; j < tb + m; ++j) {
                            recover({(bucket[j] << 4) | n, (hi << 4) | n});
                            if (o.first && s.hits) return s;
                        }
                }
            }
        }
    }
    return s;
}

int main(int argc, char **argv) { return run(argc, argv, find_gpu); }
