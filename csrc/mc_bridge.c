// Thread-safe Minecraft 26.3 exact biome verifier & river-bridging flood-fill
// matching ImAchievers/MC-Measure cell-for-cell across all 56 Overworld + 4 Nether biomes.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>

#include "mc_measure/generator.h"
#include "mc_measure/tables/btree263.h"

#define LUT_THREADS 8

static const int LUT_AXIS[5] = {0, 1, 2, 3, 5};
static int32_t g_cut[5][64];
static int g_ncut[5];
static long g_cells = 0;
static uint8_t *g_lut = NULL;
static atomic_long g_lutnext;
static pthread_once_t g_lut_once = PTHREAD_ONCE_INIT;

static const uint8_t BRIDGE[256] = {
    [plains] = 1,
    [desert] = 1,
    [forest] = 1,
    [dark_forest] = 1,
    [taiga] = 1,
    [snowy_taiga] = 1,
    [snowy_tundra] = 1,
    [savanna] = 1,
    [badlands] = 1,
    [wooded_badlands_plateau] = 1,
    [beach] = 1,
    [snowy_beach] = 1,
    [stone_shore] = 1,
    [grove] = 1,
    [snowy_slopes] = 1,
};

static int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static void *lut_worker(void *arg) {
    (void)arg;
    long i;
    while ((i = atomic_fetch_add(&g_lutnext, 4096)) < g_cells) {
        long end = i + 4096 < g_cells ? i + 4096 : g_cells;
        for (; i < end; i++) {
            uint64_t np[6];
            long r = i;
            for (int a = 4; a >= 0; a--) {
                int c = (int)(r % (g_ncut[a] + 1));
                r /= g_ncut[a] + 1;
                np[LUT_AXIS[a]] = (uint64_t)(int64_t)(c ? g_cut[a][c - 1] : g_cut[a][0] - 1);
            }
            np[4] = (uint64_t)(int64_t)-15000;
            g_lut[i] = (uint8_t)climateToBiome(MC_26_3, np, NULL);
        }
    }
    return NULL;
}

static void build_lut_once(void) {
    int n = (int)(sizeof(btree263_nodes) / sizeof(uint64_t));
    int32_t *e = (int32_t *)malloc((size_t)(2 * n) * sizeof(int32_t));
    g_cells = 1;
    for (int a = 0; a < 5; a++) {
        int m = 0;
        for (int i = 0; i < n; i++) {
            if ((btree263_nodes[i] >> 48) < (uint64_t)n) continue;
            int p = (int)((btree263_nodes[i] >> (8 * LUT_AXIS[a])) & 0xff);
            e[m++] = btree263_param[p][0];
            e[m++] = btree263_param[p][1] + 1;
        }
        qsort(e, (size_t)m, sizeof(int32_t), cmp_i32);
        g_ncut[a] = 0;
        for (int i = 0; i < m; i++) {
            if (!i || e[i] != e[i - 1]) g_cut[a][g_ncut[a]++] = e[i];
        }
        g_cells *= g_ncut[a] + 1;
    }
    free(e);
    g_lut = (uint8_t *)malloc((size_t)g_cells);
    atomic_store(&g_lutnext, 0);
    pthread_t th[LUT_THREADS];
    for (int t = 0; t < LUT_THREADS; t++) pthread_create(&th[t], NULL, lut_worker, NULL);
    for (int t = 0; t < LUT_THREADS; t++) pthread_join(th[t], NULL);
}

void mc_init_lut(void) {
    pthread_once(&g_lut_once, build_lut_once);
}

static inline int lut_biome_263(const int64_t *np) {
    if (np[4] > 0) return climateToBiome(MC_26_3, (const uint64_t *)np, NULL);
    long idx = 0;
    for (int a = 0; a < 5; a++) {
        int64_t v = np[LUT_AXIS[a]];
        int c = 0;
        while (c < g_ncut[a] && v >= g_cut[a][c]) c++;
        if (c == 0 || c == g_ncut[a]) return climateToBiome(MC_26_3, (const uint64_t *)np, NULL);
        idx = idx * (g_ncut[a] + 1) + c;
    }
    return (int)g_lut[idx];
}

static inline int sample_q_overworld(const Generator *g, int qx, int qy, int qz) {
    int64_t np[6];
    sampleBiomeNoise(&g->bn, np, qx, qy, qz, NULL, SAMPLE_NO_BIOME);
    return lut_biome_263(np);
}

static inline int under_river_q(const Generator *g, int qx, int qy, int qz) {
    int64_t np[6];
    sampleBiomeNoise(&g->bn, np, qx, qy, qz, NULL, SAMPLE_NO_BIOME);
    if (np[5] > 500 || np[5] < -500) return -1;
    np[5] = np[5] >= 0 ? 501 : -501;
    return lut_biome_263(np);
}

static inline int sample_q(const Generator *g, int dim, int qx, int qy, int qz) {
    if (dim == DIM_NETHER) {
        return getNetherBiome(&g->nn, qx, qy, qz, NULL);
    }
    return sample_q_overworld(g, qx, qy, qz);
}

int mc_biome_at_q(uint64_t seed, int large, int dim, int qx, int qy, int qz) {
    mc_init_lut();
    Generator g;
    setupGenerator(&g, MC_26_3, large ? LARGE_BIOMES : 0);
    applySeed(&g, dim, seed);
    return sample_q(&g, dim, qx, qy, qz);
}

// Row-major w*h grid at quart (qx0 + i*step, qy, qz0 + j*step); seeds the generator once.
void mc_biome_grid(uint64_t seed, int large, int dim, int qx0, int qz0, int qy, int step, int w, int h, int32_t *out) {
    mc_init_lut();
    Generator g;
    setupGenerator(&g, MC_26_3, large ? LARGE_BIOMES : 0);
    applySeed(&g, dim, seed);
    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++)
            out[(size_t)j * w + i] = sample_q(&g, dim, qx0 + i * step, qy, qz0 + j * step);
}

#include "connectivity.inc"

// Fast open-addressed hash set of 64-bit packed (qx, qz) coordinates for coarse flood
typedef struct {
    uint64_t *keys;
    size_t cap;
    size_t len;
    int has_minus_one;
} VisSet;

static inline uint64_t pack_i32(int32_t x, int32_t z) {
    return ((uint64_t)(uint32_t)x << 32) | (uint32_t)z;
}

static inline uint64_t mix_key(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void vs_init(VisSet *s, size_t cap) {
    s->cap = cap;
    s->len = 0;
    s->has_minus_one = 0;
    s->keys = (uint64_t *)malloc(cap * sizeof(uint64_t));
    memset(s->keys, 0xFF, cap * sizeof(uint64_t)); // sentinel = UINT64_MAX
}

static void vs_free(VisSet *s) {
    free(s->keys);
    s->keys = NULL;
}

static int vs_insert(VisSet *s, uint64_t k) {
    if (k == UINT64_MAX) {
        if (s->has_minus_one) return 0;
        s->has_minus_one = 1;
        return 1;
    }
    if ((s->len + 1) * 10 >= s->cap * 7) {
        size_t ncap = s->cap * 2;
        uint64_t *nk = (uint64_t *)malloc(ncap * sizeof(uint64_t));
        memset(nk, 0xFF, ncap * sizeof(uint64_t));
        size_t m = ncap - 1;
        for (size_t i = 0; i < s->cap; i++) {
            uint64_t ok = s->keys[i];
            if (ok == UINT64_MAX) continue;
            size_t j = (size_t)mix_key(ok) & m;
            while (nk[j] != UINT64_MAX) j = (j + 1) & m;
            nk[j] = ok;
        }
        free(s->keys);
        s->keys = nk;
        s->cap = ncap;
    }
    size_t m = s->cap - 1;
    size_t j = (size_t)mix_key(k) & m;
    while (s->keys[j] != UINT64_MAX) {
        if (s->keys[j] == k) return 0;
        j = (j + 1) & m;
    }
    s->keys[j] = k;
    s->len++;
    return 1;
}

static inline int is_match_or_bridge(const Generator *g, int dim, int target, int bridge, int b0, int b1, int qx, int qy, int qz, int *is_real) {
    int bm = sample_q(g, dim, qx, qy, qz);
    if (bm == target) {
        *is_real = 1;
        return 1;
    }
    *is_real = 0;
    if (dim == DIM_OVERWORLD && bridge && (bm == river || bm == frozen_river || bm == b0 || bm == b1)) {
        return under_river_q(g, qx, qy, qz) == target;
    }
    return 0;
}

// Fast coarse 2D flood-fill on step_q 1:4 grid (finds largest component in a small search neighborhood,
// returns estimated blocks^2 and writes guaranteed in-biome seed coordinate to out_bx/out_bz).
uint64_t mc_coarse_area(
    uint64_t seed,
    int large,
    int dim,
    int target,
    int sample_y,
    int32_t center_bx,
    int32_t center_bz,
    int step_q,
    int search_rad,
    int probe_stride,
    uint32_t max_cells,
    int32_t *out_bx,
    int32_t *out_bz
) {
    mc_init_lut();
    const Generator *g = generator_at(seed, large, dim);

    if (probe_stride < 1) probe_stride = 1;
    int qy = sample_y >> 2;
    int cqx = (center_bx >> 2) / step_q;
    int cqz = (center_bz >> 2) / step_q;
    int bridge = (dim == DIM_OVERWORLD && target >= 0 && target < 256) ? BRIDGE[target] : 0;
    int b0 = river, b1 = frozen_river;
    if (target == grove) { b0 = snowy_taiga; b1 = taiga; }
    else if (target == snowy_slopes) { b0 = snowy_tundra; b1 = ice_spikes; }

    VisSet vis;
    vs_init(&vis, 4096);
    int32_t *qx_stk = (int32_t *)malloc((size_t)(max_cells + 64) * sizeof(int32_t));
    int32_t *qz_stk = (int32_t *)malloc((size_t)(max_cells + 64) * sizeof(int32_t));

    uint64_t best_real = 0;
    int32_t best_x = center_bx, best_z = center_bz;

    for (int dz = -search_rad; dz <= search_rad; dz++) {
        for (int dx = -search_rad; dx <= search_rad; dx++) {
            int32_t sx = cqx + dx * probe_stride;
            int32_t sz = cqz + dz * probe_stride;
            uint64_t pk = pack_i32(sx, sz);
            if (!vs_insert(&vis, pk)) continue;

            int bm = sample_q(g, dim, sx * step_q, qy, sz * step_q);
            if (bm != target) continue;

            size_t sp = 0;
            qx_stk[sp] = sx;
            qz_stk[sp] = sz;
            sp++;

            uint64_t real_cnt = 1;
            uint64_t total_steps = 1;
            int32_t seed_x = sx * step_q * 4;
            int32_t seed_z = sz * step_q * 4;

            while (sp > 0 && total_steps < max_cells) {
                sp--;
                int32_t cx = qx_stk[sp], cz = qz_stk[sp];
                static const int DX[4] = {1, -1, 0, 0};
                static const int DZ[4] = {0, 0, 1, -1};
                for (int k = 0; k < 4; k++) {
                    int32_t nx = cx + DX[k], nz = cz + DZ[k];
                    if (!vs_insert(&vis, pack_i32(nx, nz))) continue;
                    int is_real = 0;
                    if (is_match_or_bridge(g, dim, target, bridge, b0, b1, nx * step_q, qy, nz * step_q, &is_real)) {
                        if (is_real) real_cnt++;
                        total_steps++;
                        if (sp < max_cells) {
                            qx_stk[sp] = nx;
                            qz_stk[sp] = nz;
                            sp++;
                        }
                    }
                }
            }

            if (real_cnt > best_real) {
                best_real = real_cnt;
                best_x = seed_x;
                best_z = seed_z;
            }
            // If we already found a massive component covering most of the center, no need to keep scanning
            if (best_real >= (uint64_t)max_cells / 2) goto done;
        }
    }

done:
    free(qx_stk);
    free(qz_stk);
    vs_free(&vis);
    if (out_bx) *out_bx = best_x;
    if (out_bz) *out_bz = best_z;
    return best_real * (uint64_t)step_q * (uint64_t)step_q * 16ULL;
}

// Multi-target coarse probe: calls applySeed ONCE and probes up to 8 biomes sharing a CRT collision basin!
void mc_coarse_multi(
    uint64_t seed,
    int large,
    int dim,
    int n_targets,
    const int *target_ids,
    const int *target_ys,
    int32_t center_bx,
    int32_t center_bz,
    int step_q,
    int search_rad,
    int probe_stride,
    uint32_t max_cells,
    uint64_t *out_areas,
    int32_t *out_bx,
    int32_t *out_bz
) {
    mc_init_lut();
    if (n_targets <= 0) return;
    if (n_targets > 8) n_targets = 8;
    if (probe_stride < 1) probe_stride = 1;

    for (int t = 0; t < n_targets; t++) {
        out_areas[t] = 0;
        out_bx[t] = center_bx;
        out_bz[t] = center_bz;
    }

    const Generator *g = generator_at(seed, large, dim);

    int cqx = (center_bx >> 2) / step_q;
    int cqz = (center_bz >> 2) / step_q;
    uint64_t cell_area = (uint64_t)step_q * (uint64_t)step_q * 16ULL;

    // Group distinct sample_y values (at most 2 per channel, e.g. 256 and -64/-12/0)
    int uniq_y[8];
    int n_uy = 0;
    for (int t = 0; t < n_targets; t++) {
        int found = 0;
        for (int u = 0; u < n_uy; u++) {
            if (uniq_y[u] == target_ys[t]) { found = 1; break; }
        }
        if (!found) uniq_y[n_uy++] = target_ys[t];
    }

    VisSet vis;
    vs_init(&vis, 4096);
    int32_t *qx_stk = (int32_t *)malloc((size_t)(max_cells + 64) * sizeof(int32_t));
    int32_t *qz_stk = (int32_t *)malloc((size_t)(max_cells + 64) * sizeof(int32_t));

    for (int u = 0; u < n_uy; u++) {
        int sy = uniq_y[u];
        int qy = sy >> 2;
        // Pass 1: sample 7x7 probe grid ONCE for this Y plane (49 samples total for up to 7 biomes!)
        int32_t p_sx[64], p_sz[64];
        int8_t p_ti[64];
        int n_p = 0;
        uint8_t seen_ti = 0;
        for (int dz = -search_rad; dz <= search_rad && n_p < 64; dz++) {
            for (int dx = -search_rad; dx <= search_rad && n_p < 64; dx++) {
                int32_t sx = cqx + dx * probe_stride;
                int32_t sz = cqz + dz * probe_stride;
                int bm = sample_q(g, dim, sx * step_q, qy, sz * step_q);
                int ti = -1;
                for (int t = 0; t < n_targets; t++) {
                    if (target_ys[t] == sy && target_ids[t] == bm) {
                        ti = t;
                        break;
                    }
                }
                if (ti >= 0) {
                    p_sx[n_p] = sx;
                    p_sz[n_p] = sz;
                    p_ti[n_p] = (int8_t)ti;
                    n_p++;
                    seen_ti |= (uint8_t)(1u << ti);
                }
            }
        }
        // Pass 2: for each target biome that actually appeared on this Y plane, flood-fill with clean VisSet
        for (int ti = 0; ti < n_targets; ti++) {
            if (!(seen_ti & (1u << ti))) continue;
            memset(vis.keys, 0xFF, vis.cap * sizeof(uint64_t));
            vis.len = 0;
            vis.has_minus_one = 0;
            int target = target_ids[ti];
            int bridge = (dim == DIM_OVERWORLD && target >= 0 && target < 256) ? BRIDGE[target] : 0;
            int b0 = river, b1 = frozen_river;
            if (target == grove) { b0 = snowy_taiga; b1 = taiga; }
            else if (target == snowy_slopes) { b0 = snowy_tundra; b1 = ice_spikes; }

            for (int pi = 0; pi < n_p; pi++) {
                if (p_ti[pi] != ti) continue;
                int32_t sx = p_sx[pi], sz = p_sz[pi];
                if (!vs_insert(&vis, pack_i32(sx, sz))) continue;

                size_t sp = 0;
                qx_stk[sp] = sx;
                qz_stk[sp] = sz;
                sp++;

                uint64_t real_cnt = 1;
                uint64_t total_steps = 1;
                int32_t seed_x = sx * step_q * 4;
                int32_t seed_z = sz * step_q * 4;

                while (sp > 0 && total_steps < max_cells) {
                    sp--;
                    int32_t cx = qx_stk[sp], cz = qz_stk[sp];
                    static const int DX[4] = {1, -1, 0, 0};
                    static const int DZ[4] = {0, 0, 1, -1};
                    for (int k = 0; k < 4; k++) {
                        int32_t nx = cx + DX[k], nz = cz + DZ[k];
                        if (!vs_insert(&vis, pack_i32(nx, nz))) continue;
                        int is_real = 0;
                        if (is_match_or_bridge(g, dim, target, bridge, b0, b1, nx * step_q, qy, nz * step_q, &is_real)) {
                            if (is_real) real_cnt++;
                            total_steps++;
                            if (sp < max_cells) {
                                qx_stk[sp] = nx;
                                qz_stk[sp] = nz;
                                sp++;
                            }
                        }
                    }
                }

                uint64_t area = real_cnt * cell_area;
                if (area > out_areas[ti]) {
                    out_areas[ti] = area;
                    out_bx[ti] = seed_x;
                    out_bz[ti] = seed_z;
                }
                if (real_cnt >= (uint64_t)max_cells / 2) break;
            }
        }
    }

    free(qx_stk);
    free(qz_stk);
    vs_free(&vis);
}

// Fast 1:4 tile-cached exact 4-connected flood-fill matching ImAchievers/MC-Measure cell-for-cell!
// Uses 64x64 bitset pages (512 bytes/page) so a 100M-block^2 biome uses < 4 MB RAM.
#define PAGE_BITS 6
#define PAGE_DIM 64
#define PAGE_MASK 63
#define PAGE_WORDS 64

typedef struct {
    int32_t px, pz;
    uint64_t vis[PAGE_WORDS];
} BitPage;

typedef struct {
    BitPage *pages;
    size_t len, cap;
    int64_t *hkey;
    int32_t *hidx;
    size_t hcap;
    int32_t cache_px, cache_pz, cache_idx;
} PageSet;

static void ps_init(PageSet *ps) {
    ps->len = 0;
    ps->cap = 1024;
    ps->pages = (BitPage *)malloc(ps->cap * sizeof(BitPage));
    ps->hcap = 4096;
    ps->hkey = (int64_t *)malloc(ps->hcap * sizeof(int64_t));
    ps->hidx = (int32_t *)malloc(ps->hcap * sizeof(int32_t));
    for (size_t i = 0; i < ps->hcap; i++) ps->hidx[i] = -1;
    ps->cache_px = INT_MIN;
    ps->cache_pz = INT_MIN;
    ps->cache_idx = -1;
}

static void ps_free(PageSet *ps) {
    free(ps->pages);
    free(ps->hkey);
    free(ps->hidx);
}

static void ps_grow_hash(PageSet *ps) {
    size_t nc = ps->hcap * 2, m = nc - 1;
    int64_t *nk = (int64_t *)malloc(nc * sizeof(int64_t));
    int32_t *ni = (int32_t *)malloc(nc * sizeof(int32_t));
    for (size_t i = 0; i < nc; i++) ni[i] = -1;
    for (size_t i = 0; i < ps->hcap; i++) {
        if (ps->hidx[i] < 0) continue;
        size_t j = (size_t)mix_key((uint64_t)ps->hkey[i]) & m;
        while (ni[j] >= 0) j = (j + 1) & m;
        nk[j] = ps->hkey[i];
        ni[j] = ps->hidx[i];
    }
    free(ps->hkey);
    free(ps->hidx);
    ps->hkey = nk;
    ps->hidx = ni;
    ps->hcap = nc;
}

static inline int ps_mark(PageSet *ps, int32_t qx, int32_t qz) {
    int32_t px = qx >> PAGE_BITS;
    int32_t pz = qz >> PAGE_BITS;
    int32_t idx;
    if (px == ps->cache_px && pz == ps->cache_pz) {
        idx = ps->cache_idx;
    } else {
        int64_t k = (int64_t)pack_i32(px, pz);
        size_t m = ps->hcap - 1;
        size_t j = (size_t)mix_key((uint64_t)k) & m;
        idx = -1;
        while (ps->hidx[j] >= 0) {
            if (ps->hkey[j] == k) { idx = ps->hidx[j]; break; }
            j = (j + 1) & m;
        }
        if (idx < 0) {
            if ((ps->len + 1) * 10 >= ps->hcap * 7) ps_grow_hash(ps);
            if (ps->len == ps->cap) {
                ps->cap *= 2;
                ps->pages = (BitPage *)realloc(ps->pages, ps->cap * sizeof(BitPage));
            }
            idx = (int32_t)ps->len++;
            ps->pages[idx].px = px;
            ps->pages[idx].pz = pz;
            memset(ps->pages[idx].vis, 0, sizeof(ps->pages[idx].vis));
            m = ps->hcap - 1;
            j = (size_t)mix_key((uint64_t)k) & m;
            while (ps->hidx[j] >= 0) j = (j + 1) & m;
            ps->hkey[j] = k;
            ps->hidx[j] = idx;
        }
        ps->cache_px = px;
        ps->cache_pz = pz;
        ps->cache_idx = idx;
    }
    uint32_t lx = (uint32_t)(qx & PAGE_MASK);
    uint32_t lz = (uint32_t)(qz & PAGE_MASK);
    uint64_t bit = 1ULL << lx;
    if (ps->pages[idx].vis[lz] & bit) return 0;
    ps->pages[idx].vis[lz] |= bit;
    return 1;
}

uint64_t mc_measure_exact(
    uint64_t seed,
    int large,
    int dim,
    int target,
    int sample_y,
    int32_t start_bx,
    int32_t start_bz,
    uint64_t max_cells,
    int bounded,
    const volatile uint8_t *cancel_flag,
    int32_t *out_min_bx,
    int32_t *out_max_bx,
    int32_t *out_min_bz,
    int32_t *out_max_bz
) {
    mc_init_lut();
    const Generator *g = generator_at(seed, large, dim);

    int qy = sample_y >> 2;
    int32_t scx = start_bx >> 2;
    int32_t scz = start_bz >> 2;
    const int32_t WB_MIN = -7500000;
    const int32_t WB_MAX =  7499999;

    // Snap to nearest matching 1:4 cell within radius 24 if needed (matches MC-Measure!)
    if ((bounded && (scx < WB_MIN || scx > WB_MAX || scz < WB_MIN || scz > WB_MAX)) ||
        sample_q(g, dim, scx, qy, scz) != target) {
        int found = 0;
        for (int r = 1; r <= 24 && !found; r++) {
            for (int dx = -r; dx <= r && !found; dx++) {
                for (int dz = -r; dz <= r && !found; dz++) {
                    if (abs(dx) != r && abs(dz) != r) continue;
                    int32_t nx = scx + dx, nz = scz + dz;
                    if (bounded && (nx < WB_MIN || nx > WB_MAX || nz < WB_MIN || nz > WB_MAX)) continue;
                    if (sample_q(g, dim, nx, qy, nz) == target) {
                        scx = nx;
                        scz = nz;
                        found = 1;
                    }
                }
            }
        }
        if (!found) return 0;
    }

    int bridge = (dim == DIM_OVERWORLD && target >= 0 && target < 256) ? BRIDGE[target] : 0;
    int b0 = river, b1 = frozen_river;
    if (target == grove) { b0 = snowy_taiga; b1 = taiga; }
    else if (target == snowy_slopes) { b0 = snowy_tundra; b1 = ice_spikes; }

    PageSet ps;
    ps_init(&ps);
    ps_mark(&ps, scx, scz);

    size_t scap = 1 << 18, sp = 0;
    int32_t *sx = (int32_t *)malloc(scap * sizeof(int32_t));
    int32_t *sz = (int32_t *)malloc(scap * sizeof(int32_t));

    sx[sp] = scx;
    sz[sp] = scz;
    sp++;

    uint64_t count = 0;
    int32_t x0 = scx, x1 = scx, z0 = scz, z1 = scz;
    static const int DX[4] = {0, 0, -1, 1};
    static const int DZ[4] = {-1, 1, 0, 0};

    uint64_t iters = 0;
    while (sp > 0) {
        if (cancel_flag && ((++iters & 4095ULL) == 0) && *cancel_flag) {
            count = 0;
            break;
        }
        sp--;
        int32_t x = sx[sp], z = sz[sp];
        int is_real = 0;
        if (!is_match_or_bridge(g, dim, target, bridge, b0, b1, x, qy, z, &is_real)) continue;
        if (is_real) {
            count++;
            if (count >= max_cells) break;
        }
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (z < z0) z0 = z;
        if (z > z1) z1 = z;

        for (int k = 0; k < 4; k++) {
            int32_t nx = x + DX[k], nz = z + DZ[k];
            if (bounded && (nx < WB_MIN || nx > WB_MAX || nz < WB_MIN || nz > WB_MAX)) continue;
            if (!ps_mark(&ps, nx, nz)) continue;
            if (sp == scap) {
                scap *= 2;
                sx = (int32_t *)realloc(sx, scap * sizeof(int32_t));
                sz = (int32_t *)realloc(sz, scap * sizeof(int32_t));
            }
            sx[sp] = nx;
            sz[sp] = nz;
            sp++;
        }
    }

    free(sx);
    free(sz);
    ps_free(&ps);

    if (out_min_bx) *out_min_bx = x0 * 4;
    if (out_max_bx) *out_max_bx = x1 * 4;
    if (out_min_bz) *out_min_bz = z0 * 4;
    if (out_max_bz) *out_max_bz = z1 * 4;
    return count * 16ULL;
}
