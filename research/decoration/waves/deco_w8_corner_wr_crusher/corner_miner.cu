#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#define FOSSIL 0
#include "../deco_w6_super_template_hunt/screen.cuh"

using W = uint32_t;
constexpr U SILVER = 0x6a09e667f3bcc909ULL;
constexpr U GOLD   = 0x9e3779b97f4a7c15ULL;
constexpr U M1     = 0xbf58476d1ce4e5b9ULL;
constexpr U M2     = 0x94d049bb133111ebULL;

// B = 6 double-multiply-free compensated SplitMix64 tile (N = 64, 4096 seeds/tile).
// Forcing bits 22..23 of `base` to 11 guarantees carry_into_24 = 1 on (base + GOLD),
// and since ((GOLD >> 24) & 63) == 63, the translated P offset is identically 0 -> ZERO
// carry-exception rows across the entire 64x64 tile!
constexpr int B = 6;
constexpr int N = 1 << B;           // 64
constexpr int M_POS = 30 - B;       // 24
constexpr int J_POS = 60 - B;       // 54
constexpr int S_POS = J_POS - 27;   // 27
constexpr int WID = B + 4;          // 10
constexpr W TOP = (1u << WID) - 1u; // 1023
constexpr U FIELD = N - 1;          // 63
constexpr U MASK_J = (1ULL << J_POS) - 1ULL;

constexpr int BLOCK = 128;          // 2 tiles (groups of 64 lanes) per block
constexpr unsigned WARM_CAP = 1u << 24;
constexpr unsigned HOT_CAP  = 1u << 19;

struct Anchor { U z; W top, mid; };
struct Warm { U d; unsigned packed; };

__host__ __device__ __forceinline__ U tileOutside(U ti) {
    U lo = ti & ((1ULL << 22) - 1ULL);
    U mid = (ti >> 22) & ((1ULL << 24) - 1ULL);
    U hi = (ti >> 46) & 0xfULL;
    return lo | (3ULL << 22) | (mid << 30) | (hi << 60);
}

__device__ __forceinline__ Anchor buildAnchor(U outside, W key, W topVal) {
    U v = ((outside ^ (outside >> 30)) & MASK_J & ~(FIELD << M_POS)) | (U(key) << M_POS);
    U y = v * M1;
    U yl = y & MASK_J;
    U base = (yl ^ (yl >> 27)) & ~(U(TOP) << S_POS);
    W top = W(y >> J_POS) + W(M1) * topVal;
    U z = base * M2 + ((U(top) * M2) << J_POS);
    return {z, top, W(yl >> S_POS) & TOP};
}

__device__ __forceinline__ U combineMix(U anchorZ, W key, W commonHi) {
    constexpr U MUL = M2 << S_POS;
    constexpr W MUL_LO = W(MUL);
    constexpr W MUL_HI = W(MUL >> 32);
    U z = (anchorZ + U(key) * MUL_LO) + (U(key * MUL_HI + commonHi) << 32);
    return z ^ (z >> 31);
}

__device__ int reserveSlot(bool keep, unsigned* size) {
    unsigned mask = __ballot_sync(__activemask(), keep);
    if (!keep) return -1;
    unsigned lane = threadIdx.x & 31, leader = __ffs(mask) - 1, first = 0;
    if (lane == leader) first = atomicAdd(size, __popc(mask));
    return __shfl_sync(mask, first, leader) + __popc(mask & ((1u << lane) - 1));
}

// Audit kernel: verify bit-exact parity of compensated-tile (lo, hi) against Raw::mix.
__global__ void auditKernel(U tileStart, unsigned* errors) {
    __shared__ uint4 anchorRows[2][BLOCK];
    W lane = threadIdx.x & (N - 1);
    W group = threadIdx.x - lane;
    U ti = tileStart + U(blockIdx.x) * (BLOCK / N) + (group >> B);
    U base = tileOutside(ti);
    U tr = base + GOLD;
    U pivot = tr & ~(FIELD << J_POS);
    W q0 = W(tr >> J_POS) & (N - 1);

    Anchor a = buildAnchor(base, lane, W(base >> J_POS));
    #pragma unroll
    for (W d = 0; d < 2; d++) {
        U out = pivot + (U(d) << (J_POS + B));
        Anchor h = buildAnchor(out, lane, W(tr >> J_POS));
        anchorRows[d][threadIdx.x] = make_uint4(W(h.z), W(h.z >> 32), h.top, h.mid);
    }
    __syncthreads();

    constexpr W M1_32 = W(M1);
    constexpr W COMM_STEP = W((M1 * M2 << J_POS) >> 32);
    for (W q = 0; q < N; q++) {
        W p = q ^ lane;
        W qs = q + q0;
        W slot = group + ((p ^ qs) & (N - 1));
        uint4 h = anchorRows[qs >> B][slot];
        W ia = (a.mid ^ (a.top + q * M1_32)) & TOP;
        W ib = (h.w ^ (h.z + q * M1_32)) & TOP;
        W common = q * COMM_STEP;
        U lo = combineMix(a.z, ia, common);
        U hi = combineMix(U(h.x) | (U(h.y) << 32), ib, common);
        U u = base | (U(p) << M_POS) | (U(q) << J_POS);
        if (lo != Raw::mix(u) || hi != Raw::mix(u + GOLD)) atomicAdd(errors, 1u);
    }
}

// Stage 1: Double-multiply-free rarity + chunk-corner + buried/medium proximity filter.
// Zero 64-bit multiplies in the inner loop!
__global__ __launch_bounds__(BLOCK, 6)
void cornerStage1(U tileStart, int cornerMax, int minY, int maxY, Warm* warm, unsigned* used) {
    __shared__ uint4 anchorRows[2][BLOCK];
    W lane = threadIdx.x & (N - 1);
    W group = threadIdx.x - lane;
    U ti = tileStart + U(blockIdx.x) * (BLOCK / N) + (group >> B);
    U base = tileOutside(ti);
    U tr = base + GOLD;
    U pivot = tr & ~(FIELD << J_POS);
    W q0 = W(tr >> J_POS) & (N - 1);

    Anchor a = buildAnchor(base, lane, W(base >> J_POS));
    #pragma unroll
    for (W d = 0; d < 2; d++) {
        U out = pivot + (U(d) << (J_POS + B));
        Anchor h = buildAnchor(out, lane, W(tr >> J_POS));
        anchorRows[d][threadIdx.x] = make_uint4(W(h.z), W(h.z >> 32), h.top, h.mid);
    }
    __syncthreads();

    constexpr W M1_32 = W(M1);
    constexpr W COMM_STEP = W((M1 * M2 << J_POS) >> 32);

    // Two 32-step halves so rarity survivors pack into a single 32-bit mask per thread.
    #pragma unroll 1
    for (W half = 0; half < N; half += 32) {
        W rmask = 0u;
        #pragma unroll 8
        for (W bit = 0; bit < 32; bit++) {
            W q = half + bit;
            W qs = q + q0;
            W slot = group + (((q ^ lane) ^ qs) & (N - 1));
            uint4 h = anchorRows[qs >> B][slot];
            W ia = (a.mid ^ (a.top + q * M1_32)) & TOP;
            W ib = (h.w ^ (h.z + q * M1_32)) & TOP;
            W common = q * COMM_STEP;
            U lo = combineMix(a.z, ia, common);
            U hi = combineMix(U(h.x) | (U(h.y) << 32), ib, common);
            U out = Raw::rot(lo + hi, 17) + lo;
            if ((out >> 40) < 1864136u) rmask |= (1u << bit);
        }
        // Check corner (x, z) + y on rarity survivors directly (zero 64-bit multiplies!).
        while (rmask) {
            W bit = __ffs(rmask) - 1;
            rmask &= rmask - 1u;
            W q = half + bit;
            W p = q ^ lane;
            W qs = q + q0;
            W slot = group + ((p ^ qs) & (N - 1));
            uint4 h = anchorRows[qs >> B][slot];
            W ia = (a.mid ^ (a.top + q * M1_32)) & TOP;
            W ib = (h.w ^ (h.z + q * M1_32)) & TOP;
            W common = q * COMM_STEP;
            Raw r(0);
            r.a = combineMix(a.z, ia, common);
            r.b = combineMix(U(h.x) | (U(h.y) << 32), ib, common);
            r.next(); // consume rarity draw
            int x = int(r.bits(4));
            if (x > cornerMax && x < 15 - cornerMax) continue;
            int z = int(r.bits(4));
            if (z > cornerMax && z < 15 - cornerMax) continue;
            int y = -144 + bounded(r, 81);
            y += bounded(r, 81);
            if (y < minY || y > maxY) continue;
            U u = base | (U(p) << M_POS) | (U(q) << J_POS);
            U d = (u ^ SILVER) - salt(20);
            unsigned idx = atomicAdd(used, 1u);
            if (idx < WARM_CAP) {
                warm[idx] = {d, unsigned(x + 16 * z + 256 * (y + 64))};
            }
        }
    }
}

// Stage 2: Quick buried/medium proximity check + exact Wave-6 refine on warm corner candidates.
template<bool broad>
__global__ void cornerRefine(const Warm* warm, unsigned* used, U* hot) {
    unsigned n = min(used[0], WARM_CAP);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        Warm w = warm[i];
        Pos p{int(w.packed & 15), int(w.packed >> 8) - 64, int((w.packed >> 4) & 15)};
        Raw b(w.d + salt(21)), m(w.d + salt(19));
        bool pass = (dist(position(b, 21), p) <= 6 || dist(position(m, 19), p) <= 6) && refine<broad>(w.d, p).pass;
        int slot = reserveSlot(pass, used + 1);
        if (unsigned(slot) < HOT_CAP) hot[slot] = w.d;
    }
}

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: corner_miner audit | corner_miner TILE_START NUM_TILES [cornerMax=2] [broad|focused]\n");
        return 2;
    }
    if (std::string(argv[1]) == "audit") {
        unsigned* d_err = nullptr;
        check(cudaMalloc(&d_err, sizeof(unsigned)));
        check(cudaMemset(d_err, 0, sizeof(unsigned)));
        // 256 tiles x 4096 seeds = 1,048,576 points
        auditKernel<<<128, BLOCK>>>(0x123456789ULL, d_err);
        check(cudaDeviceSynchronize());
        unsigned h_err = 0;
        check(cudaMemcpy(&h_err, d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
        fprintf(stderr, "audit 1,048,576 compensated-tile SplitMix64 points: errors=%u\n", h_err);
        cudaFree(d_err);
        return h_err ? 1 : 0;
    }
    if (argc < 3) return 2;
    U tileStart = strtoull(argv[1], nullptr, 0);
    U numTiles  = strtoull(argv[2], nullptr, 0);
    int cornerMax = argc >= 4 ? atoi(argv[3]) : 2;
    bool broad = argc < 5 || std::string(argv[4]) == "broad";

    Warm* d_warm = nullptr;
    U* d_hot = nullptr;
    unsigned* d_used = nullptr;
    check(cudaMalloc(&d_warm, sizeof(Warm) * WARM_CAP));
    check(cudaMalloc(&d_hot, sizeof(U) * HOT_CAP));
    check(cudaMalloc(&d_used, sizeof(unsigned) * 2));
    std::vector<U> hostHot;

    constexpr U SLAB_TILES = 1ULL << 20; // 1M tiles = 4.29B seeds/slab
    U totalSeeds = 0, totalWarm = 0, totalHot = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (U done = 0; done < numTiles; done += SLAB_TILES) {
        U batch = std::min(SLAB_TILES, numTiles - done);
        check(cudaMemset(d_used, 0, sizeof(unsigned) * 2));
        unsigned grid = unsigned((batch + (BLOCK / N) - 1) / (BLOCK / N));
        cornerStage1<<<grid, BLOCK>>>(tileStart + done, cornerMax, -58, -46, d_warm, d_used);
        unsigned h_used[2] = {};
        check(cudaMemcpy(h_used, d_used, sizeof(unsigned), cudaMemcpyDeviceToHost));
        if (h_used[0] > WARM_CAP) fprintf(stderr, "WARN: warm overflow %u > %u\n", h_used[0], WARM_CAP);
        unsigned nWarm = std::min(h_used[0], WARM_CAP);
        if (nWarm) {
            unsigned rgrid = std::min(4096u, (nWarm + 127) / 128);
            if (broad) cornerRefine<true><<<rgrid, 128>>>(d_warm, d_used, d_hot);
            else       cornerRefine<false><<<rgrid, 128>>>(d_warm, d_used, d_hot);
            check(cudaMemcpy(h_used, d_used, sizeof(unsigned) * 2, cudaMemcpyDeviceToHost));
        }
        unsigned nHot = std::min(h_used[1], HOT_CAP);
        if (nHot) {
            hostHot.resize(nHot);
            check(cudaMemcpy(hostHot.data(), d_hot, sizeof(U) * nHot, cudaMemcpyDeviceToHost));
            fwrite(hostHot.data(), sizeof(U), nHot, stdout);
            fflush(stdout);
        }
        totalSeeds += batch * N * N;
        totalWarm += nWarm;
        totalHot += nHot;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "corner_miner: seeds=%.3fB warm=%llu hot=%llu secs=%.3f rate=%.2f B/s (cornerMax=%d %s)\n",
            totalSeeds / 1e9, (unsigned long long)totalWarm, (unsigned long long)totalHot,
            secs, totalSeeds / secs / 1e9, cornerMax, broad ? "broad" : "focused");
    cudaFree(d_warm); cudaFree(d_hot); cudaFree(d_used);
    return 0;
}
