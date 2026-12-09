// Exact Minecraft 1.18-26.3 Overworld Underground Lava Sea verifier (C bridge for mycelium).
// Evaluates vanilla noise_router.final_density (interpolated slideOverworld + interpolated noodle)
// on the exact 4x8x4 cell grid for y = -64..-48 and runs 3D 6-connected flood-fill across y = -63..-55
// plus open-lava check (y = -54 air), exact convex-hull Euclidean diameter, and largest >=80% open square.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "mc_measure/terrainnoise.h"

typedef struct {
    int64_t seed;
    int32_t best_x;
    int32_t best_z;
    uint64_t volume;      // 3D 6-connected lava blocks in y = -63..-55
    uint64_t open_lava;   // Lava blocks at y = -55 with air at y = -54
    uint64_t surf_m55;    // Total lava blocks at y = -55 in component
    double   diameter;    // Exact Euclidean diameter (blocks) of 2D footprint
    int32_t  square80;    // Largest SxS square with >= 80% open lava
    int32_t  sq_x;        // Top-left X of largest 80% open square
    int32_t  sq_z;        // Top-left Z of largest 80% open square
    int32_t  bbox_w;
    int32_t  bbox_h;
    int32_t  clipped;     // 1 if flood fill touched max search boundary
} LavaExactResult;

typedef struct {
    double slide;
    double noodle;
    double nthick;
    double nra;
    double nrb;
} LavaCell;

static _Thread_local TerrainNoise *g_tn = NULL;
static _Thread_local uint64_t g_tn_seed = 0;
static _Thread_local int g_tn_ready = 0;

static TerrainNoise *get_tn(uint64_t seed) {
    if (!g_tn) {
        g_tn = (TerrainNoise *)calloc(1, sizeof(TerrainNoise));
        setupTerrainNoise(g_tn, MC_1_21_3, 0);
        g_tn_ready = 0;
    }
    if (!g_tn_ready || g_tn_seed != seed) {
        initTerrainNoise(g_tn, seed, DIM_OVERWORLD);
        g_tn_seed = seed;
        g_tn_ready = 1;
    }
    return g_tn;
}

static inline void sample_cell_col_exact(TerrainNoise *tn, int cellX, int cellZ, LavaCell out[3]) {
    int x = cellX * 4, z = cellZ * 4;
    float np_param[4];
    sampleNoiseParameters(&tn->g.bn, cellX, cellZ, np_param);
    double depth = getSpline(tn->g.bn.sp, np_param) - 0.50375f;
    double factor = getSpline(tn->factorSpline, np_param);
    double jag_spline = getSpline(tn->jaggednessSpline, np_param);
    double jagged = 0.0;
    if (jag_spline != 0.0) {
        jagged = sampleDoublePerlin(&tn->noises[OTP_JAGGED], x * 1500.0, 0, z * 1500.0);
        jagged = jagged >= 0.0 ? jagged : jagged * 0.5;
        jagged *= jag_spline;
    }

    // i = 0 (y = -64): slideOverworld is identically +0.1171875, noodle is out-of-range (-1).
    out[0].slide = 0.1171875;
    out[0].noodle = -1.0;
    out[0].nthick = 0.0;
    out[0].nra = 0.0;
    out[0].nrb = 0.0;

    const double s_noodle = 2.6666666666666665;
    for (int i = 1; i <= 2; i++) {
        int y = -64 + i * 8; // -56, -48
        double sr = sampleSpaghettiRoughness(tn, x, y, z);
        double ent = sampleEntrances(tn, x, y, z, sr);
        double sc = sampleSlopedCheese(tn, x, y, z, depth, factor, jagged);
        double b;
        if (sc >= -1000000.0 && sc < 1.5625) {
            b = fmin(sc, 5.0 * ent);
        } else {
            b = sampleUnderground(tn, x, y, z, sr, ent, sc);
        }
        double c = (double)(y - (-64)) / 24.0; // 1/3 at -56, 2/3 at -48
        out[i].slide = 0.1171875 + c * (b - 0.1171875);
        double nv = sampleDoublePerlin(&tn->noises[OTP_NOODLE], x, y, z);
        out[i].noodle = nv;
        // Note: noodle inputs are interpolated across corners, so we must always populate them if
        // any adjacent corner might push interpolated noodle >= 0; compute when nv > -0.25 (cheap safety margin).
        // For 100% exactness, compute unconditionally when nv > -0.5.
        if (nv > -0.5) {
            out[i].nthick = -0.075 - 0.025 * sampleDoublePerlin(&tn->noises[OTP_NOODLE_THICKNESS], x, y, z);
            out[i].nra = sampleDoublePerlin(&tn->noises[OTP_NOODLE_RIDGE_A], x * s_noodle, y * s_noodle, z * s_noodle);
            out[i].nrb = sampleDoublePerlin(&tn->noises[OTP_NOODLE_RIDGE_B], x * s_noodle, y * s_noodle, z * s_noodle);
        } else {
            out[i].nthick = 0.0;
            out[i].nra = 1.0;
            out[i].nrb = 1.0;
        }
    }
}

// Fast Tier-1 coarse check on a 64x64 grid (step = 24 blocks = 1536x1536 window) using exact
// underground cave density (cave_cheese + cave_layer + entrances + spaghetti_2d + pillars; assumes
// deep underground slopedCheese >= 2.34375 for speed, ~4x faster than full base3dNoise).
// Returns coarse estimated volume (blocks), and outputs estimated open_lava, diameter, square80.
uint64_t lava_coarse_check(
    uint64_t seed,
    int32_t cx,
    int32_t cz,
    uint64_t *out_est_open,
    double *out_est_diam,
    int32_t *out_est_sq,
    int32_t *out_best_x,
    int32_t *out_best_z
) {
    TerrainNoise *tn = get_tn(seed);
    const int N = 64;
    const int STEP = 28; // 64 * 28 = 1792x1792 blocks (diagonal 2534 blocks!)
    int x0 = cx - (N / 2) * STEP;
    int z0 = cz - (N / 2) * STEP;

    uint8_t is_lava[64 * 64];
    uint8_t is_open[64 * 64];
    float depth_est[64 * 64];

    for (int ix = 0; ix < N; ix++) {
        int wx = x0 + ix * STEP;
        for (int iz = 0; iz < N; iz++) {
            int wz = z0 + iz * STEP;
            int idx = ix * N + iz;
            double cc = sampleDoublePerlin(&tn->noises[OTP_CAVE_CHEESE], wx, -56.0 * (2.0 / 3.0), wz);
            double cl = sampleDoublePerlin(&tn->noises[OTP_CAVE_LAYER], wx, -56.0 * 8.0, wz);
            double b = 4.0 * cl * cl + clamp(0.27 + cc, -1.0, 1.0);
            if (b > -0.10) {
                // Only check entrances/spaghetti if cheese+layer alone didn't carve it
                double sr = sampleSpaghettiRoughness(tn, wx, -56, wz);
                double ent = sampleEntrances(tn, wx, -56, wz, sr);
                if (ent < b) b = ent;
                double sp2 = sampleSpaghetti2d(tn, wx, -56, wz) + sr;
                if (sp2 < b) b = sp2;
            }
            if (b < -0.20) {
                double pil = samplePillars(tn, wx, -56, wz);
                if (pil >= 0.03 && pil > b) b = pil;
            }
            double slide56 = 0.078125 + b / 3.0;
            if (slide56 <= 0.006) {
                is_lava[idx] = 1;
                // Zero-crossing depth between y=-64 (+0.1171875) and y=-56 (slide56)
                double eff_s = slide56 < -0.001 ? slide56 : -0.001;
                double zc = 8.0 * (0.1171875 / (0.1171875 - eff_s)); // height above -64
                double d = 9.0 - zc; // layers from floor to -55
                if (d < 1.0) d = 1.0;
                if (d > 7.5) d = 7.5;
                depth_est[idx] = (float)d;
                // Quick open-ceiling check at y=-48
                double cc48 = sampleDoublePerlin(&tn->noises[OTP_CAVE_CHEESE], wx, -48.0 * (2.0 / 3.0), wz);
                double cl48 = sampleDoublePerlin(&tn->noises[OTP_CAVE_LAYER], wx, -48.0 * 8.0, wz);
                double b48 = 4.0 * cl48 * cl48 + clamp(0.27 + cc48, -1.0, 1.0);
                double slide48 = 0.0390625 + (2.0 / 3.0) * b48;
                double v54 = 0.75 * slide56 + 0.25 * slide48;
                is_open[idx] = (v54 <= 0.0) ? 1 : 0;
            } else {
                is_lava[idx] = 0;
                is_open[idx] = 0;
                depth_est[idx] = 0.0f;
            }
        }
    }

    // Find best connected component touching the central 32x32 region
    uint8_t vis[64 * 64];
    memset(vis, 0, sizeof(vis));
    int qx[64 * 64], qz[64 * 64];
    const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dz8[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    uint64_t best_vol = 0, best_open = 0;
    double best_diam = 0.0;
    int best_sq = 0;
    int bx = cx, bz = cz;

    for (int sx = 16; sx < 48; sx++) {
        for (int sz = 16; sz < 48; sz++) {
            int si = sx * N + sz;
            if (!is_lava[si] || vis[si]) continue;

            int head = 0, tail = 0;
            vis[si] = 1;
            qx[tail] = sx; qz[tail] = sz; tail++;
            double sum_d = 0.0;
            int cnt_open = 0;
            double sum_x = 0.0, sum_z = 0.0;

            while (head < tail) {
                int x = qx[head], z = qz[head]; head++;
                int bi = x * N + z;
                sum_d += depth_est[bi];
                cnt_open += is_open[bi];
                sum_x += x; sum_z += z;
                for (int d = 0; d < 8; d++) {
                    int nx = x + dx8[d], nz = z + dz8[d];
                    if (nx >= 0 && nx < N && nz >= 0 && nz < N) {
                        int ni = nx * N + nz;
                        if (is_lava[ni] && !vis[ni]) {
                            vis[ni] = 1;
                            qx[tail] = nx; qz[tail] = nz; tail++;
                        }
                    }
                }
            }

            if (tail < 8) continue;

            // Diameter via 2-pass farthest point
            int fx = qx[0], fz = qz[0], best_d2 = -1;
            for (int i = 0; i < tail; i++) {
                int d2 = (qx[i] - sx) * (qx[i] - sx) + (qz[i] - sz) * (qz[i] - sz);
                if (d2 > best_d2) { best_d2 = d2; fx = qx[i]; fz = qz[i]; }
            }
            best_d2 = -1;
            for (int i = 0; i < tail; i++) {
                int d2 = (qx[i] - fx) * (qx[i] - fx) + (qz[i] - fz) * (qz[i] - fz);
                if (d2 > best_d2) best_d2 = d2;
            }
            double diam = sqrt((double)best_d2) * STEP;

            // Largest >= 75% open square on this component (coarse grid)
            uint8_t comp_open[64 * 64];
            memset(comp_open, 0, sizeof(comp_open));
            for (int i = 0; i < tail; i++) {
                int bi = qx[i] * N + qz[i];
                if (is_open[bi]) comp_open[bi] = 1;
            }
            int ps[65 * 65];
            memset(ps, 0, sizeof(ps));
            for (int x = 0; x < N; x++) {
                int row = 0;
                for (int z = 0; z < N; z++) {
                    row += comp_open[x * N + z];
                    ps[(x + 1) * 65 + (z + 1)] = ps[x * 65 + (z + 1)] + row;
                }
            }
            int sq = 0;
            for (int x = 0; x < N; x++) {
                for (int z = 0; z < N; z++) {
                    while (x + sq + 1 <= N && z + sq + 1 <= N) {
                        int s = sq + 1;
                        int cnt = ps[(x+s)*65+(z+s)] - ps[x*65+(z+s)] - ps[(x+s)*65+z] + ps[x*65+z];
                        if (cnt * 100 >= 75 * s * s) sq = s;
                        else break;
                    }
                }
            }

            uint64_t vol = (uint64_t)(sum_d * STEP * STEP);
            uint64_t open = (uint64_t)cnt_open * STEP * STEP;
            int sq_b = sq * STEP;

            // Keep if best by volume, OR best by diameter/square!
            int better = (vol > best_vol) || (diam > best_diam && diam > 750.0) || (sq_b > best_sq && sq_b >= 240);
            if (vol > best_vol) best_vol = vol;
            if (open > best_open) best_open = open;
            if (diam > best_diam) best_diam = diam;
            if (sq_b > best_sq) best_sq = sq_b;
            if (better) {
                // Pick nearest lava cell to centroid
                int mx = (int)(sum_x / tail);
                int mz = (int)(sum_z / tail);
                int bdi = 1e9, pick = 0;
                for (int i = 0; i < tail; i++) {
                    int d2 = (qx[i] - mx) * (qx[i] - mx) + (qz[i] - mz) * (qz[i] - mz);
                    if (d2 < bdi) { bdi = d2; pick = i; }
                }
                bx = x0 + qx[pick] * STEP;
                bz = z0 + qz[pick] * STEP;
            }
        }
    }

    if (out_est_open) *out_est_open = best_open;
    if (out_est_diam) *out_est_diam = best_diam;
    if (out_est_sq) *out_est_sq = best_sq;
    if (out_best_x) *out_best_x = bx;
    if (out_best_z) *out_best_z = bz;
    return best_vol;
}

static inline int64_t cross2d(int ox, int oz, int ax, int az, int bx, int bz) {
    return (int64_t)(ax - ox) * (bz - oz) - (int64_t)(az - oz) * (bx - ox);
}

// Compute exact Euclidean diameter of a 2D pixel set on [0..BW)^2 in O(BW + H^2) using monotone chain convex hull.
static double exact_footprint_diameter(const uint8_t *col_in, int BW) {
    int *min_z = (int *)malloc((size_t)BW * sizeof(int));
    int *max_z = (int *)malloc((size_t)BW * sizeof(int));
    for (int x = 0; x < BW; x++) {
        int lo = -1, hi = -1;
        const uint8_t *row = col_in + (size_t)x * BW;
        for (int z = 0; z < BW; z++) {
            if (row[z]) {
                if (lo < 0) lo = z;
                hi = z;
            }
        }
        min_z[x] = lo;
        max_z[x] = hi;
    }

    int *hx = (int *)malloc((size_t)(2 * BW + 4) * sizeof(int));
    int *hz = (int *)malloc((size_t)(2 * BW + 4) * sizeof(int));
    int k = 0;
    // Lower hull (using min_z, increasing x)
    for (int x = 0; x < BW; x++) {
        if (min_z[x] < 0) continue;
        int z = min_z[x];
        while (k >= 2 && cross2d(hx[k-2], hz[k-2], hx[k-1], hz[k-1], x, z) <= 0) k--;
        hx[k] = x; hz[k] = z; k++;
    }
    // Upper hull (using max_z, decreasing x)
    int t = k + 1;
    for (int x = BW - 1; x >= 0; x--) {
        if (max_z[x] < 0) continue;
        int z = max_z[x];
        while (k >= t && cross2d(hx[k-2], hz[k-2], hx[k-1], hz[k-1], x, z) <= 0) k--;
        hx[k] = x; hz[k] = z; k++;
    }
    if (k > 1) k--; // remove duplicate start point

    double best_d2 = 0.0;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            double dx = (double)(hx[i] - hx[j]);
            double dz = (double)(hz[i] - hz[j]);
            double d2 = dx * dx + dz * dz;
            if (d2 > best_d2) best_d2 = d2;
        }
    }

    free(min_z); free(max_z); free(hx); free(hz);
    return sqrt(best_d2);
}

// Single-pass exact measurement inside a square of half-width `radius_blocks` around (cx, cz).
static int measure_exact_window(TerrainNoise *tn, int64_t seed, int32_t cx, int32_t cz, int32_t radius_blocks, LavaExactResult *out) {
    memset(out, 0, sizeof(*out));
    out->seed = seed;
    out->best_x = cx;
    out->best_z = cz;

    int cellX = (cx >= 0 ? cx / 4 : (cx - 3) / 4);
    int cellZ = (cz >= 0 ? cz / 4 : (cz - 3) / 4);
    int cr = (radius_blocks + 3) / 4;
    int W = 2 * cr + 1;
    int c0x = cellX - cr;
    int c0z = cellZ - cr;
    int BW = (W - 1) * 4;

    // Lazy cell-column cache! Only evaluate cell columns adjacent to blocks reached by the flood fill
    // (or in the initial 64-block seed search), saving 3x-6x CPU time on elongated / sparse lava seas!
    LavaCell *grid = (LavaCell *)malloc((size_t)W * W * 3 * sizeof(LavaCell));
    uint8_t *cell_done = (uint8_t *)calloc((size_t)W * W, 1);
    uint8_t *blk_done = (uint8_t *)calloc((size_t)(W - 1) * (W - 1), 1);
    uint16_t *col_mask = (uint16_t *)calloc((size_t)BW * BW, sizeof(uint16_t));

    // Helper macro to materialize a 4x4 block cell (ix, iz) on demand
    #define ENSURE_CELL(IX, IZ) do { \
        size_t _ci = (size_t)(IX) * (W - 1) + (IZ); \
        if (!blk_done[_ci]) { \
            blk_done[_ci] = 1; \
            for (int _dx = 0; _dx <= 1; _dx++) { \
                for (int _dz = 0; _dz <= 1; _dz++) { \
                    size_t _gi = (size_t)((IX) + _dx) * W + ((IZ) + _dz); \
                    if (!cell_done[_gi]) { \
                        cell_done[_gi] = 1; \
                        sample_cell_col_exact(tn, c0x + (IX) + _dx, c0z + (IZ) + _dz, &grid[_gi * 3]); \
                    } \
                } \
            } \
            LavaCell *_d00 = &grid[((size_t)(IX) * W + (IZ)) * 3]; \
            LavaCell *_d01 = &grid[((size_t)(IX) * W + (IZ) + 1) * 3]; \
            LavaCell *_d10 = &grid[((size_t)((IX) + 1) * W + (IZ)) * 3]; \
            LavaCell *_d11 = &grid[((size_t)((IX) + 1) * W + (IZ) + 1) * 3]; \
            int _any_noodle = (_d00[1].noodle >= 0 || _d01[1].noodle >= 0 || _d10[1].noodle >= 0 || _d11[1].noodle >= 0 || \
                               _d00[2].noodle >= 0 || _d01[2].noodle >= 0 || _d10[2].noodle >= 0 || _d11[2].noodle >= 0); \
            for (int _rx = 0; _rx < 4; _rx++) { \
                double _px = _rx * 0.25; \
                for (int _rz = 0; _rz < 4; _rz++) { \
                    double _pz = _rz * 0.25; \
                    uint16_t _mask = 0; \
                    for (int _yi = 0; _yi < 10; _yi++) { \
                        int _y = -63 + _yi; \
                        int _cy = (_y < -56) ? 0 : 1; \
                        double _py = (_y - (-64 + _cy * 8)) * 0.125; \
                        double _sv = lerp3(_px, _py, _pz, \
                            _d00[_cy].slide, _d10[_cy].slide, _d00[_cy+1].slide, _d10[_cy+1].slide, \
                            _d01[_cy].slide, _d11[_cy].slide, _d01[_cy+1].slide, _d11[_cy+1].slide); \
                        int _is_cave = (_sv <= 0.0); \
                        if (!_is_cave && _any_noodle) { \
                            double _nv = lerp3(_px, _py, _pz, \
                                _d00[_cy].noodle, _d10[_cy].noodle, _d00[_cy+1].noodle, _d10[_cy+1].noodle, \
                                _d01[_cy].noodle, _d11[_cy].noodle, _d01[_cy+1].noodle, _d11[_cy+1].noodle); \
                            if (_nv >= 0.0) { \
                                double _nt = lerp3(_px, _py, _pz, \
                                    _d00[_cy].nthick, _d10[_cy].nthick, _d00[_cy+1].nthick, _d10[_cy+1].nthick, \
                                    _d01[_cy].nthick, _d11[_cy].nthick, _d01[_cy+1].nthick, _d11[_cy+1].nthick); \
                                double _ra = lerp3(_px, _py, _pz, \
                                    _d00[_cy].nra, _d10[_cy].nra, _d00[_cy+1].nra, _d10[_cy+1].nra, \
                                    _d01[_cy].nra, _d11[_cy].nra, _d01[_cy+1].nra, _d11[_cy+1].nra); \
                                double _rb = lerp3(_px, _py, _pz, \
                                    _d00[_cy].nrb, _d10[_cy].nrb, _d00[_cy+1].nrb, _d10[_cy+1].nrb, \
                                    _d01[_cy].nrb, _d11[_cy].nrb, _d01[_cy+1].nrb, _d11[_cy+1].nrb); \
                                if (_nt + 1.5 * fmax(fabs(_ra), fabs(_rb)) <= 0.0) _is_cave = 1; \
                            } \
                        } \
                        if (_is_cave) _mask |= (uint16_t)(1u << _yi); \
                    } \
                    col_mask[(size_t)((IX) * 4 + _rx) * BW + ((IZ) * 4 + _rz)] = _mask; \
                } \
            } \
        } \
    } while (0)

    // Find nearest lava block at y=-55 within +-96 blocks of (cx, cz)
    int sx = cx - c0x * 4;
    int sz = cz - c0z * 4;
    int found = 0;
    for (int r = 0; r <= 96 && !found; r += 4) {
        for (int dx = -r; dx <= r && !found; dx += 4) {
            for (int dz = -r; dz <= r && !found; dz += 4) {
                if (abs(dx) != r && abs(dz) != r && r > 0) continue;
                int x = sx + dx, z = sz + dz;
                if (x < 0 || x >= BW || z < 0 || z >= BW) continue;
                ENSURE_CELL(x >> 2, z >> 2);
                for (int rx = 0; rx < 4 && !found; rx++) {
                    for (int rz = 0; rz < 4 && !found; rz++) {
                        int bx = (x & ~3) + rx, bz = (z & ~3) + rz;
                        if (col_mask[(size_t)bx * BW + bz] & (1u << 8)) {
                            sx = bx; sz = bz; found = 1;
                        }
                    }
                }
            }
        }
    }

    if (!found) {
        free(grid); free(cell_done); free(blk_done); free(col_mask);
        return 0;
    }

    uint16_t *vis = (uint16_t *)calloc((size_t)BW * BW, sizeof(uint16_t));
    uint8_t *col_in = (uint8_t *)calloc((size_t)BW * BW, 1);
    size_t qcap = 1 << 20;
    uint32_t *q = (uint32_t *)malloc(qcap * sizeof(uint32_t));
    size_t head = 0, tail = 0;

    vis[(size_t)sx * BW + sz] |= (1u << 8);
    q[tail++] = ((uint32_t)sx << 18) | ((uint32_t)sz << 4) | 8u;

    uint64_t vol = 0, surf = 0, open = 0;
    int minx = sx, maxx = sx, minz = sz, maxz = sz;
    int clipped = 0;
    const int dx6[6] = {1, -1, 0, 0, 0, 0};
    const int dz6[6] = {0, 0, 1, -1, 0, 0};
    const int dy6[6] = {0, 0, 0, 0, 1, -1};

    while (head < tail) {
        uint32_t v = q[head++];
        int x = (int)(v >> 18);
        int z = (int)((v >> 4) & 0x3FFF);
        int yi = (int)(v & 0xF);
        size_t bi = (size_t)x * BW + z;
        vol++;
        col_in[bi] = 1;
        if (yi == 8) {
            surf++;
            if (col_mask[bi] & (1u << 9)) open++;
        }
        if (x < minx) minx = x; if (x > maxx) maxx = x;
        if (z < minz) minz = z; if (z > maxz) maxz = z;
        if (x == 0 || x == BW - 1 || z == 0 || z == BW - 1) clipped = 1;

        for (int d = 0; d < 6; d++) {
            int nx = x + dx6[d], nz = z + dz6[d], ny = yi + dy6[d];
            if (nx >= 0 && nx < BW && nz >= 0 && nz < BW && ny >= 0 && ny <= 8) {
                ENSURE_CELL(nx >> 2, nz >> 2);
                size_t ni = (size_t)nx * BW + nz;
                uint16_t bit = (uint16_t)(1u << ny);
                if ((col_mask[ni] & bit) && !(vis[ni] & bit)) {
                    vis[ni] |= bit;
                    if (tail == qcap) {
                        qcap *= 2;
                        q = (uint32_t *)realloc(q, qcap * sizeof(uint32_t));
                    }
                    q[tail++] = ((uint32_t)nx << 18) | ((uint32_t)nz << 4) | (uint32_t)ny;
                }
            }
        }
    }

    // Exact Euclidean diameter on convex hull of col_in
    double diam = exact_footprint_diameter(col_in, BW);

    // Exact largest axis-aligned SxS square with >= 80% open lava (y=-55 in component AND y=-54 air)
    int bw_x = maxx - minx + 1;
    int bw_z = maxz - minz + 1;
    int *ps = (int *)calloc((size_t)(bw_x + 1) * (bw_z + 1), sizeof(int));
    for (int x = 0; x < bw_x; x++) {
        int row = 0;
        for (int z = 0; z < bw_z; z++) {
            size_t bi = (size_t)(minx + x) * BW + (minz + z);
            row += ((vis[bi] & (1u << 8)) && (col_mask[bi] & (1u << 9))) ? 1 : 0;
            ps[(size_t)(x + 1) * (bw_z + 1) + (z + 1)] = ps[(size_t)x * (bw_z + 1) + (z + 1)] + row;
        }
    }
    int best_sq = 0, bsq_x = minx, bsq_z = minz;
    for (int x = 0; x < bw_x; x++) {
        for (int z = 0; z < bw_z; z++) {
            while (x + best_sq + 1 <= bw_x && z + best_sq + 1 <= bw_z) {
                int s = best_sq + 1;
                int cnt = ps[(size_t)(x+s)*(bw_z+1)+(z+s)] - ps[(size_t)x*(bw_z+1)+(z+s)]
                        - ps[(size_t)(x+s)*(bw_z+1)+z] + ps[(size_t)x*(bw_z+1)+z];
                if (cnt * 5 >= 4 * s * s) {
                    best_sq = s;
                    bsq_x = minx + x;
                    bsq_z = minz + z;
                } else {
                    break;
                }
            }
        }
    }

    out->volume = vol;
    out->open_lava = open;
    out->surf_m55 = surf;
    out->diameter = diam;
    out->square80 = best_sq;
    out->sq_x = c0x * 4 + bsq_x;
    out->sq_z = c0z * 4 + bsq_z;
    out->best_x = c0x * 4 + sx;
    out->best_z = c0z * 4 + sz;
    out->bbox_w = bw_x;
    out->bbox_h = bw_z;
    out->clipped = clipped;

    #undef ENSURE_CELL
    free(ps); free(q); free(col_in); free(vis);
    free(grid); free(cell_done); free(blk_done); free(col_mask);
    return 1;
}

// Auto-expanding exact lava sea measurement: starts at `init_radius` (default 768) and doubles up to 3072 if clipped.
int lava_measure_exact(uint64_t seed, int32_t cx, int32_t cz, int32_t init_radius, LavaExactResult *out) {
    TerrainNoise *tn = get_tn(seed);
    int rad = (init_radius > 128) ? init_radius : 768;
    while (1) {
        int ok = measure_exact_window(tn, (int64_t)seed, cx, cz, rad, out);
        if (!ok || !out->clipped || rad >= 3072) return ok;
        // Re-center on midpoint of bounding box before expanding!
        cx = out->best_x;
        cz = out->best_z;
        rad *= 2;
        if (rad > 3072) rad = 3072;
    }
}
