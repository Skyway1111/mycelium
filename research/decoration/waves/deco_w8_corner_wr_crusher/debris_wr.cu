#include "../deco_w1_free_chunk_lattice/lattice.hpp"
#include "../deco_w4_mega_diamond_vein/rng.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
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

// Exact Mojang 1.21 Nether topological global feature salts (verified via NetherProbe --salts)
constexpr U SALT_LARGE = 70021ULL; // minecraft:ore_ancient_debris_large (size=3, trapezoid 8..24)
constexpr U SALT_SMALL = 70022ULL; // minecraft:ore_debris_small         (size=2, uniform 8..119)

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

struct Anchor { U z; W top, mid; };
struct DebrisCand { U world; int f6, f26; };
struct DebrisHit  { U world; int cx, cz, f6, f26; };

__host__ __device__ __forceinline__ U tileOutsideAll(U ti) {
    U lo = ti & ((1ULL << 22) - 1ULL);
    U mid = (ti >> 22) & ((1ULL << 24) - 1ULL);
    U hi = (ti >> 46) & 0xfULL;
    return lo | (3ULL << 22) | (mid << 30) | (hi << 60);
}

__host__ __device__ __forceinline__ U tileOutsideLow4(U ti, U low4) {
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

// Exact Java Math.round((nextFloat() - nextFloat()) * i)
HD int scatterOff(Raw& r, int i) {
    float a = fraction(r);
    float b = fraction(r);
    return int(floorf((a - b) * float(i) + 0.5f));
}

// Exact Mojang 1.21 ScatteredOreFeature for one chunk (at block offset ox, oz), appending unique points.
HD void simDebrisChunk(U d, int ox, int oz, Pos* pts, int& n) {
    auto addUnique = [&](Pos p) {
        for (int k = 0; k < n; k++) if (pts[k] == p) return;
        if (n < 24) pts[n++] = p;
    };
    // Large (70021): size=3, trapezoid [8..24] -> 8 + bounded(9) + bounded(9)
    {
        Raw r(d + SALT_LARGE);
        int x = ox + int(r.bits(4));
        int z = oz + int(r.bits(4));
        int y = 8 + bounded(r, 9) + bounded(r, 9);
        int cnt = int(r.bits(2)); // bounded(4)
        for (int i = 0; i < cnt; i++) {
            int dx = scatterOff(r, i), dy = scatterOff(r, i), dz = scatterOff(r, i);
            addUnique({x + dx, y + dy, z + dz});
        }
    }
    // Small (70022): size=2, uniform [8..119] -> 8 + bounded(112)
    {
        Raw r(d + SALT_SMALL);
        int x = ox + int(r.bits(4));
        int z = oz + int(r.bits(4));
        int y = 8 + bounded(r, 112);
        int cnt = bounded(r, 3);
        for (int i = 0; i < cnt; i++) {
            int dx = scatterOff(r, i), dy = scatterOff(r, i), dz = scatterOff(r, i);
            addUnique({x + dx, y + dy, z + dz});
        }
    }
}

HD void bestComponents(const Pos* pts, int n, int& best6, int& best26) {
    best6 = 0; best26 = 0;
    for (int mode = 0; mode < 2; mode++) {
        bool face = (mode == 0);
        unsigned visited = 0;
        for (int s = 0; s < n; s++) {
            if (visited & (1u << s)) continue;
            unsigned qmask = 1u << s;
            visited |= qmask;
            int cnt = 0;
            while (qmask) {
                int i = 0;
                while (!((qmask >> i) & 1u)) i++;
                qmask &= ~(1u << i);
                cnt++;
                Pos a = pts[i];
                for (int j = 0; j < n; j++) {
                    if (visited & (1u << j)) continue;
                    int dx = abs(a.x - pts[j].x), dy = abs(a.y - pts[j].y), dz = abs(a.z - pts[j].z);
                    bool adj = face ? (dx + dy + dz == 1) : (dx <= 1 && dy <= 1 && dz <= 1);
                    if (adj) { visited |= (1u << j); qmask |= (1u << j); }
                }
            }
            if (face) { if (cnt > best6) best6 = cnt; }
            else      { if (cnt > best26) best26 = cnt; }
        }
    }
}

// Mode 1: Mine a 5-block all-face SE-corner template D0 (all 5 blocks touching (15, y0, 15) and overhanging E/S!).
__global__ __launch_bounds__(BLOCK, 6)
void mineTemplateKernel(U tileStart, int targetY, U* outSeeds, unsigned* used) {
    __shared__ uint4 anchorRows[2][BLOCK];
    W lane = threadIdx.x & (N - 1);
    W group = threadIdx.x - lane;
    U ti = tileStart + U(blockIdx.x) * (BLOCK / N) + (group >> B);
    U base = tileOutsideAll(ti);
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

    // Inner loop tests u = (d + SALT_LARGE) ^ SILVER for x == 15 first (1/16), then z == 15 (1/256)!
    #pragma unroll 1
    for (W q = 0; q < N; q++) {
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
        if (r.bits(4) != 15u) continue;
        if (r.bits(4) != 15u) continue;
        int y = 8 + bounded(r, 9) + bounded(r, 9);
        if (y != targetY) continue;
        if (r.bits(2) != 3u) continue; // require all 3 large blocks
        U u = base | (U(p) << M_POS) | (U(q) << J_POS);
        U d = (u ^ SILVER) - SALT_LARGE;
        // Now check small (70022) lands right on (14..15, targetY+-1, 14..15) with cnt == 2!
        Raw rs(d + SALT_SMALL);
        int sx = int(rs.bits(4)), sz = int(rs.bits(4));
        if (sx < 14 || sz < 14) continue;
        int sy = 8 + bounded(rs, 112);
        if (abs(sy - targetY) > 1) continue;
        if (bounded(rs, 3) != 2) continue;
        Pos pts[24]; int n = 0;
        simDebrisChunk(d, 0, 0, pts, n);
        if (n < 5) continue;
        int b6 = 0, b26 = 0;
        bestComponents(pts, n, b6, b26);
        // Require ALL 5 blocks face-connected AND at least one block overhanging into x=16 or z=16!
        bool overhangE = false, overhangS = false;
        for (int k = 0; k < n; k++) {
            if (pts[k].x >= 16) overhangE = true;
            if (pts[k].z >= 16) overhangS = true;
        }
        if (b6 == 5 && overhangE && overhangS) {
            unsigned slotOut = atomicAdd(used, 1u);
            if (slotOut < 1024u) outSeeds[slotOut] = d;
        }
    }
}

// Mode 2 Stage 1: Compensated-tile world sweep (0 multiplies for world RNG!) checking E neighbor large
// lands tightly at the SE corner (x in 0..2, z in 13..15, y in targetY-2..targetY+2, cnt >= 2).
__global__ __launch_bounds__(BLOCK, 6)
void sweepDebrisStage1(U tileStart, U target, int targetY, U* outWorlds, unsigned* used) {
    __shared__ uint4 anchorRows[2][BLOCK];
    W lane = threadIdx.x & (N - 1);
    W group = threadIdx.x - lane;
    U ti = tileStart + U(blockIdx.x) * (BLOCK / N) + (group >> B);
    U low4 = (target ^ SILVER) & 15ULL;
    U base = tileOutsideLow4(ti, low4);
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

    #pragma unroll 1
    for (W q = 0; q < N; q++) {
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
        U aCoef = rw.odd();
        U w = (base | (U(p) << M_POS) | (U(q) << J_POS)) ^ SILVER;
        U dE = ((w ^ target) + 16ULL * aCoef) ^ w;
        Raw lE(dE + SALT_LARGE);
        if (lE.bits(4) > 2u) continue;   // E local x in 0..2 (3/16)
        if (lE.bits(4) < 13u) continue;  // E local z in 13..15 (3/16 -> 3.5% pass!)
        int yE = 8 + bounded(lE, 9) + bounded(lE, 9);
        if (abs(yE - targetY) > 2) continue;
        if (lE.bits(2) < 2u) continue;   // require >= 2 blocks from E large
        // Now check S neighbor immediately (fast reject before global queue!)
        U bCoef = rw.odd();
        U dS = ((w ^ target) + 16ULL * bCoef) ^ w;
        Raw lS(dS + SALT_LARGE);
        bool sHit = (lS.bits(4) >= 13u && lS.bits(4) <= 2u && abs(8 + bounded(lS, 9) + bounded(lS, 9) - targetY) <= 2 && lS.bits(2) >= 2u);
        if (!sHit) {
            // Also allow E + SE pair!
            U dSE = ((w ^ target) + 16ULL * aCoef + 16ULL * bCoef) ^ w;
            Raw lSE(dSE + SALT_LARGE);
            if (lSE.bits(4) > 2u || lSE.bits(4) > 2u) continue;
            int ySE = 8 + bounded(lSE, 9) + bounded(lSE, 9);
            if (abs(ySE - targetY) > 2 || lSE.bits(2) < 2u) continue;
        }
        unsigned idx = atomicAdd(used, 1u);
        if (idx < CAP) outWorlds[idx] = w;
    }
}

// Mode 2 Stage 2: Exact 4-chunk (D0, E, S, SE) Ancient Debris simulation + exact 6/26-connected BFS!
__global__ void sweepDebrisRefine(const U* worlds, const unsigned* used, U target, int minFace, int min26,
                                  DebrisCand* outCands, unsigned* outCount) {
    unsigned n = min(*used, CAP);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        U w = worlds[i];
        Raw rw(w);
        U a = rw.odd(), b = rw.odd(), m = w ^ target;
        Pos pts[24]; int cnt = 0;
        simDebrisChunk(target, 0, 0, pts, cnt);
        simDebrisChunk((m + 16ULL * a) ^ w, 16, 0, pts, cnt);
        simDebrisChunk((m + 16ULL * b) ^ w, 0, 16, pts, cnt);
        simDebrisChunk((m + 16ULL * a + 16ULL * b) ^ w, 16, 16, pts, cnt);
        if (cnt < minFace && cnt < min26) continue;
        int f6 = 0, f26 = 0;
        bestComponents(pts, cnt, f6, f26);
        if (f6 >= minFace || f26 >= min26) {
            unsigned slot = atomicAdd(outCount, 1u);
            if (slot < CAP) outCands[slot] = {w, f6, f26};
        }
    }
}

__global__ void sweepDebrisLocate(const DebrisCand* cands, const unsigned* used, U target,
                                  DebrisHit* hits, unsigned* outCount) {
    unsigned n = min(*used, CAP);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        auto c = cands[i];
        auto ab = lattice::Coefficients::for_seed(c.world);
        auto q = lattice::Query::prepare(ab, RADIUS);
        for (auto p : q.enumerate((target ^ c.world) >> 4, RADIUS)) {
            unsigned slot = atomicAdd(outCount, 1u);
            if (slot < CAP) hits[slot] = {c.world, int(p.x), int(p.z), c.f6, c.f26};
        }
    }
}

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: debris_wr mine [targetY=15] [numTiles=4194304] | sweep TARGET TARGET_Y TILE_START NUM_TILES [minFace=11] [min26=12]\n");
        return 2;
    }
    std::string mode = argv[1];
    if (mode == "mine") {
        int targetY = argc >= 3 ? atoi(argv[2]) : 15;
        U numTiles = argc >= 4 ? strtoull(argv[3], nullptr, 0) : (1ULL << 22);
        U* d_out = nullptr; unsigned* d_used = nullptr;
        check(cudaMalloc(&d_out, sizeof(U) * 1024));
        check(cudaMalloc(&d_used, sizeof(unsigned)));
        check(cudaMemset(d_used, 0, sizeof(unsigned)));
        auto t0 = std::chrono::steady_clock::now();
        unsigned grid = unsigned((numTiles + (BLOCK / N) - 1) / (BLOCK / N));
        mineTemplateKernel<<<grid, BLOCK>>>(12345ULL, targetY, d_out, d_used);
        check(cudaDeviceSynchronize());
        unsigned h_used = 0;
        check(cudaMemcpy(&h_used, d_used, sizeof(unsigned), cudaMemcpyDeviceToHost));
        unsigned n = std::min(h_used, 1024u);
        std::vector<U> seeds(n);
        if (n) check(cudaMemcpy(seeds.data(), d_out, sizeof(U) * n, cudaMemcpyDeviceToHost));
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "debris_mine: seeds=%.3fB found=%u secs=%.3f rate=%.2f B/s\n",
                (numTiles * N * N) / 1e9, h_used, secs, (numTiles * N * N) / secs / 1e9);
        for (unsigned i = 0; i < std::min(n, 20u); i++) {
            Pos pts[24]; int cnt = 0, b6 = 0, b26 = 0;
            simDebrisChunk(seeds[i], 0, 0, pts, cnt);
            bestComponents(pts, cnt, b6, b26);
            printf("%lu\tface6=%d\tall26=%d\tpts=", seeds[i], b6, b26);
            for (int k = 0; k < cnt; k++) printf("(%d,%d,%d)%s", pts[k].x, pts[k].y, pts[k].z, k + 1 == cnt ? "\n" : " ");
        }
        cudaFree(d_out); cudaFree(d_used);
        return 0;
    }
    if (mode == "sweep" && argc >= 6) {
        U target = strtoull(argv[2], nullptr, 0);
        int targetY = atoi(argv[3]);
        U tileStart = strtoull(argv[4], nullptr, 0);
        U numTiles  = strtoull(argv[5], nullptr, 0);
        int minFace = argc >= 7 ? atoi(argv[6]) : 11;
        int min26   = argc >= 8 ? atoi(argv[7]) : 12;

        U* d_worlds = nullptr; DebrisCand* d_cands = nullptr; DebrisHit* d_hits = nullptr; unsigned* d_used = nullptr;
        check(cudaMalloc(&d_worlds, sizeof(U) * CAP));
        check(cudaMalloc(&d_cands,  sizeof(DebrisCand) * CAP));
        check(cudaMalloc(&d_hits,   sizeof(DebrisHit) * CAP));
        check(cudaMalloc(&d_used,   sizeof(unsigned) * 3));
        std::vector<DebrisHit> hostHits;

        constexpr U SLAB_TILES = 1ULL << 19; // 2.15B worlds/slab
        U totalW = 0, totalWarm = 0, totalQual = 0, totalReal = 0;
        auto t0 = std::chrono::steady_clock::now();
        printf("world\tcx\tcz\tface6\tall26\n");
        for (U done = 0; done < numTiles; done += SLAB_TILES) {
            U batch = std::min(SLAB_TILES, numTiles - done);
            check(cudaMemset(d_used, 0, sizeof(unsigned) * 3));
            unsigned grid = unsigned((batch + (BLOCK / N) - 1) / (BLOCK / N));
            sweepDebrisStage1<<<grid, BLOCK>>>(tileStart + done, target, targetY, d_worlds, d_used);
            sweepDebrisRefine<<<2048, 128>>>(d_worlds, d_used, target, minFace, min26, d_cands, d_used + 1);
            sweepDebrisLocate<<<1024, 128>>>(d_cands, d_used + 1, target, d_hits, d_used + 2);
            unsigned h_used[3] = {};
            check(cudaMemcpy(h_used, d_used, sizeof(unsigned) * 3, cudaMemcpyDeviceToHost));
            unsigned nHit = std::min(h_used[2], CAP);
            if (nHit) {
                hostHits.resize(nHit);
                check(cudaMemcpy(hostHits.data(), d_hits, sizeof(DebrisHit) * nHit, cudaMemcpyDeviceToHost));
                for (const auto& h : hostHits) {
                    if (lattice::Coefficients::for_seed(h.world).forward(h.world, h.cx, h.cz) != target)
                        throw std::runtime_error("debris lattice mismatch!");
                    printf("%ld\t%d\t%d\t%d\t%d\n", int64_t(h.world), h.cx, h.cz, h.f6, h.f26);
                }
                fflush(stdout);
            }
            totalW += batch * N * N;
            totalWarm += h_used[0];
            totalQual += h_used[1];
            totalReal += nHit;
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "debris_sweep: worlds=%.3fB warm=%llu qual=%llu realized=%llu secs=%.3f rate=%.2f B/s\n",
                totalW / 1e9, (unsigned long long)totalWarm, (unsigned long long)totalQual,
                (unsigned long long)totalReal, secs, totalW / secs / 1e9);
        cudaFree(d_worlds); cudaFree(d_cands); cudaFree(d_hits); cudaFree(d_used);
        return 0;
    }
    return 2;
}
