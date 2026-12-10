#include "../deco_w1_free_chunk_lattice/lattice.hpp"
#include "../deco_w4_mega_diamond_vein/rng.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using W = uint32_t;
constexpr U SILVER = 0x6a09e667f3bcc909ULL;
constexpr U GOLD   = 0x9e3779b97f4a7c15ULL;
constexpr U M1     = 0xbf58476d1ce4e5b9ULL;
constexpr U M2     = 0x94d049bb133111ebULL;

// B = 6 double-multiply-free compensated SplitMix64 tile (N = 64, 4096 compatible worlds/tile).
// Preserves low 4 bits u & 15 == (target ^ SILVER) & 15 across the entire tile, and forces
// bits 22..23 = 11 for zero carry-class exceptions on (base + GOLD).
constexpr int B = 6;
constexpr int N = 1 << B;           // 64
constexpr int M_POS = 30 - B;       // 24
constexpr int J_POS = 60 - B;       // 54
constexpr int S_POS = J_POS - 27;   // 27
constexpr int WID = B + 4;          // 10
constexpr W TOP = (1u << WID) - 1u; // 1023
constexpr U FIELD = N - 1;          // 63
constexpr U MASK_J = (1ULL << J_POS) - 1ULL;

constexpr int BLOCK = 128;
constexpr int RADIUS = 1874998;
constexpr unsigned CAP = 1u << 23;

enum Flags : unsigned {
    F_DOUBLE = 1,
    F_TRIPLE = 2,
    F_BURIED = 4,
    F_TIGHT_PRIMARY = 8,
};

struct Box {
    int x0, x1, y0, y1, z0, z1;
    HD bool contains(Pos p) const {
        return p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1 && p.z >= z0 && p.z <= z1;
    }
};

struct Anchor { U z; W top, mid; };
struct Cand { U world; unsigned flags; };
struct Hit  { U world; int cx, cz; unsigned flags; };

__host__ __device__ __forceinline__ U tileOutside(U ti, U low4) {
    U lo = (ti & ((1ULL << 18) - 1ULL)) << 4;
    U mid = (ti >> 18) & ((1ULL << 24) - 1ULL);
    U hi = (ti >> 42) & 0xfULL;
    return low4 | lo | (3ULL << 22) | (mid << 30) | (hi << 60);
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

__device__ __forceinline__ bool rarityLarge(const Raw& r) {
    return ((Raw::rot(r.a + r.b, 17) + r.a) >> 40) < 1864136u;
}

HD int cheb(Pos a, Pos b) {
    int dx = abs(a.x - b.x), dy = abs(a.y - b.y), dz = abs(a.z - b.z);
    return dx > dy ? (dx > dz ? dx : dz) : (dy > dz ? dy : dz);
}

// Stage 1: Compensated-tile world generation (0 multiplies for world RNG!) + primary neighbor
// rarity + tight corner box check.
// When primaryAxis == 0: tests X-neighbor (dx = 16*sx, dz = 0) using only `a = r.odd()`.
// When primaryAxis == 1: tests Z-neighbor (dx = 0, dz = 16*sz) using `b = r.odd()`.
__global__ __launch_bounds__(BLOCK, 6)
void sweepStage1(U tileStart, U target, int sx, int sz, int primaryAxis, Box tightBox, U* outWorlds, unsigned* used) {
    __shared__ uint4 anchorRows[2][BLOCK];
    W lane = threadIdx.x & (N - 1);
    W group = threadIdx.x - lane;
    U ti = tileStart + U(blockIdx.x) * (BLOCK / N) + (group >> B);
    U low4 = (target ^ SILVER) & 15ULL;
    U base = tileOutside(ti, low4);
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
    int dx = primaryAxis == 0 ? 16 * sx : 0;
    int dz = primaryAxis == 0 ? 0 : 16 * sz;
    U stepMult = primaryAxis == 0 ? U(16 * int64_t(sx)) : U(16 * int64_t(sz));

    #pragma unroll 1
    for (W half = 0; half < N; half += 32) {
        W rmask = 0u;
        #pragma unroll 4
        for (W bit = 0; bit < 32; bit++) {
            W q = half + bit;
            W p = q ^ lane;
            W qs = q + q0;
            W slot = group + ((p ^ qs) & (N - 1));
            uint4 h = anchorRows[qs >> B][slot];
            W ia = (a.mid ^ (a.top + q * M1_32)) & TOP;
            W ib = (h.w ^ (h.z + q * M1_32)) & TOP;
            W common = q * COMM_STEP;
            Raw rw(0);
            rw.a = combineMix(a.z, ia, common);
            rw.b = combineMix(U(h.x) | (U(h.y) << 32), ib, common);
            U coef = rw.odd();
            if (primaryAxis == 1) coef = rw.odd();
            U w = (base | (U(p) << M_POS) | (U(q) << J_POS)) ^ SILVER;
            U d1 = ((w ^ target) + stepMult * coef) ^ w;
            Raw l1(d1 + 60020ULL);
            if (rarityLarge(l1)) rmask |= (1u << bit);
        }
        while (rmask) {
            W bit = __ffs(rmask) - 1;
            rmask &= rmask - 1u;
            W q = half + bit;
            W p = q ^ lane;
            U w = (base | (U(p) << M_POS) | (U(q) << J_POS)) ^ SILVER;
            W qs = q + q0;
            W slot = group + ((p ^ qs) & (N - 1));
            uint4 h = anchorRows[qs >> B][slot];
            W ia = (a.mid ^ (a.top + q * M1_32)) & TOP;
            W ib = (h.w ^ (h.z + q * M1_32)) & TOP;
            W common = q * COMM_STEP;
            Raw rw(0);
            rw.a = combineMix(a.z, ia, common);
            rw.b = combineMix(U(h.x) | (U(h.y) << 32), ib, common);
            U coef = rw.odd();
            if (primaryAxis == 1) coef = rw.odd();
            U d1 = ((w ^ target) + stepMult * coef) ^ w;
            Raw l1(d1 + 60020ULL);
            l1.next();
            Pos pos = position(l1, 20);
            pos.x += dx; pos.z += dz;
            if (tightBox.contains(pos)) {
                unsigned idx = atomicAdd(used, 1u);
                if (idx < CAP) outWorlds[idx] = w;
            }
        }
    }
}

// Stage 2: Check ALL 3 touching corner neighbors (X, Z, XZ) for Double/Triple Large or Buried cluster.
__device__ unsigned classify3(U w, U target, int sx, int sz, Box tightBox, Box wideBox) {
    Raw r(w);
    U a = r.odd(), b = r.odd();
    U m = w ^ target;
    U stepX = U(16 * int64_t(sx));
    U stepZ = U(16 * int64_t(sz));
    U seeds[3] = {
        (m + stepX * a) ^ w,
        (m + stepZ * b) ^ w,
        (m + stepX * a + stepZ * b) ^ w,
    };
    int dxs[3] = {16 * sx, 0, 16 * sx};
    int dzs[3] = {0, 16 * sz, 16 * sz};

    Pos lpos[3];
    unsigned tightMask = 0, wideMask = 0;
    for (int j = 0; j < 3; j++) {
        Raw l(seeds[j] + salt(20));
        if (!gate(l, 20)) continue;
        Pos p = position(l, 20);
        p.x += dxs[j]; p.z += dzs[j];
        lpos[j] = p;
        if (wideBox.contains(p)) wideMask |= (1u << j);
        if (tightBox.contains(p)) tightMask |= (1u << j);
    }

    int nTight = __popc(tightMask);
    int nWide  = __popc(wideMask);
    unsigned flags = 0;
    if (nTight >= 2 || (nTight >= 1 && nWide >= 2)) flags |= F_DOUBLE;
    if (nWide == 3) flags |= F_TRIPLE;

    // Also check buried reinforcement across all 3 touching neighbors!
    if (nTight >= 1) {
        int bHits = 0;
        for (int j = 0; j < 3; j++) {
            Raw br(seeds[j] + salt(21));
            for (int k = 0; k < 4; k++) {
                Pos p = position(br, 21);
                p.x += dxs[j]; p.z += dzs[j];
                if (tightBox.contains(p)) {
                    bHits++;
                    if (bHits >= 2) break;
                }
                if (k != 3) {
                    br.next(); bounded(br, 3); bounded(br, 3);
                    for (int t = 0; t < 16; t++) br.next();
                }
            }
            if (bHits >= 2) { flags |= F_BURIED; break; }
        }
    }
    return flags;
}

__global__ void sweepRefine(const U* worlds, const unsigned* used, U target, int sx, int sz,
                            Box tightBox, Box wideBox, bool keepAllPrimary, Cand* outCands, unsigned* outCount) {
    unsigned n = min(*used, CAP);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        U w = worlds[i];
        unsigned f = classify3(w, target, sx, sz, tightBox, wideBox);
        if (keepAllPrimary) f |= F_TIGHT_PRIMARY;
        if (f) {
            unsigned slot = atomicAdd(outCount, 1u);
            if (slot < CAP) outCands[slot] = {w, f};
        }
    }
}

__global__ void sweepLocate(const Cand* cands, const unsigned* used, U target, Hit* hits, unsigned* outCount) {
    unsigned n = min(*used, CAP);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        auto [w, f] = cands[i];
        auto ab = lattice::Coefficients::for_seed(w);
        auto q = lattice::Query::prepare(ab, RADIUS);
        for (auto p : q.enumerate((target ^ w) >> 4, RADIUS)) {
            unsigned slot = atomicAdd(outCount, 1u);
            if (slot < CAP) hits[slot] = {w, int(p.x), int(p.z), f};
        }
    }
}

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

int main(int argc, char** argv) {
    if (argc < 11) {
        fprintf(stderr, "usage: corner_sweep TARGET SX SZ AXIS TILE_START NUM_TILES X0 X1 Y0 Y1 Z0 Z1 [all]\n");
        return 2;
    }
    U target = strtoull(argv[1], nullptr, 0);
    int sx = atoi(argv[2]), sz = atoi(argv[3]), axis = atoi(argv[4]);
    U tileStart = strtoull(argv[5], nullptr, 0);
    U numTiles  = strtoull(argv[6], nullptr, 0);
    Box tight{atoi(argv[7]), atoi(argv[8]), atoi(argv[9]), atoi(argv[10]), atoi(argv[11]), atoi(argv[12])};
    Box wide{tight.x0 - 3, tight.x1 + 3, tight.y0 - 3, tight.y1 + 3, tight.z0 - 3, tight.z1 + 3};
    bool keepAll = argc >= 14 && std::string(argv[13]) == "all";

    U* d_worlds = nullptr;
    Cand* d_cands = nullptr;
    Hit* d_hits = nullptr;
    unsigned* d_used = nullptr;
    check(cudaMalloc(&d_worlds, sizeof(U) * CAP));
    check(cudaMalloc(&d_cands,  sizeof(Cand) * CAP));
    check(cudaMalloc(&d_hits,   sizeof(Hit) * CAP));
    check(cudaMalloc(&d_used,   sizeof(unsigned) * 3));
    std::vector<Hit> hostHits;

    constexpr U SLAB_TILES = 1ULL << 19; // 512k tiles = 2.15B compatible worlds/slab
    U totalWorlds = 0, totalWarm = 0, totalQual = 0, totalReal = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (U done = 0; done < numTiles; done += SLAB_TILES) {
        U batch = std::min(SLAB_TILES, numTiles - done);
        check(cudaMemset(d_used, 0, sizeof(unsigned) * 3));
        unsigned grid = unsigned((batch + (BLOCK / N) - 1) / (BLOCK / N));
        sweepStage1<<<grid, BLOCK>>>(tileStart + done, target, sx, sz, axis, tight, d_worlds, d_used);
        sweepRefine<<<2048, 128>>>(d_worlds, d_used, target, sx, sz, tight, wide, keepAll, d_cands, d_used + 1);
        sweepLocate<<<1024, 128>>>(d_cands, d_used + 1, target, d_hits, d_used + 2);
        unsigned h_used[3] = {};
        check(cudaMemcpy(h_used, d_used, sizeof(unsigned) * 3, cudaMemcpyDeviceToHost));
        if (h_used[0] > CAP || h_used[1] > CAP || h_used[2] > CAP)
            fprintf(stderr, "WARN: overflow %u %u %u\n", h_used[0], h_used[1], h_used[2]);
        unsigned nHit = std::min(h_used[2], CAP);
        if (nHit) {
            hostHits.resize(nHit);
            check(cudaMemcpy(hostHits.data(), d_hits, sizeof(Hit) * nHit, cudaMemcpyDeviceToHost));
            for (const auto& h : hostHits) {
                if (lattice::Coefficients::for_seed(h.world).forward(h.world, h.cx, h.cz) != target)
                    throw std::runtime_error("lattice forward mismatch!");
                printf("%ld\t%d\t%d\t%u\n", int64_t(h.world), h.cx, h.cz, h.flags);
            }
            fflush(stdout);
        }
        totalWorlds += batch * N * N;
        totalWarm += h_used[0];
        totalQual += h_used[1];
        totalReal += nHit;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "corner_sweep: worlds=%.3fB warm=%llu qual=%llu realized=%llu secs=%.3f rate=%.2f B/s\n",
            totalWorlds / 1e9, (unsigned long long)totalWarm, (unsigned long long)totalQual,
            (unsigned long long)totalReal, secs, totalWorlds / secs / 1e9);
    cudaFree(d_worlds); cudaFree(d_cands); cudaFree(d_hits); cudaFree(d_used);
    return 0;
}
