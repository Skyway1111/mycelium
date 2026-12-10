// Direct test of pure-biome-map box-hinge Perlin phase fitting on 4k-block (1024x1024 quart) world_biomes.bin!
// Tests BOTH:
//   1. Loss landscape of box-hinge loss around true phases (does a pure 4k biome map even have a sharp minimum at true (xo, zo)?)
//   2. Blind phase acquisition on pure biome map (4k blocks vs 8k blocks)!
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
#include "generator.h"
#include "biomenoise.h"
#include "tables/btree21wd.h"

static inline double smooth5(double t) { return t*t*t*(t*(t*6.0 - 15.0) + 10.0); }
static inline double dsmooth5(double t) { return 30.0*t*t*(t - 1.0)*(t - 1.0); }

static double biome_cmin[256], biome_cmax[256];
static void init_biome_c_bounds() {
    for (int i = 0; i < 256; i++) { biome_cmin[i] = 1e9; biome_cmax[i] = -1e9; }
    size_t n = sizeof(btree21wd_nodes) / sizeof(btree21wd_nodes[0]);
    for (size_t i = 0; i < n; i++) {
        uint64_t nd = btree21wd_nodes[i];
        if ((nd >> 56) == 0xFF) {
            int bid = (int)((nd >> 48) & 0xFF);
            int ic = (int)((nd >> 16) & 0xFF);
            int id = (int)((nd >> 32) & 0xFF);
            if (btree21wd_param[id][0] <= 0 && btree21wd_param[id][1] >= 0) {
                double lo = btree21wd_param[ic][0] / 10000.0;
                double hi = btree21wd_param[ic][1] / 10000.0;
                if (lo < biome_cmin[bid]) biome_cmin[bid] = lo;
                if (hi > biome_cmax[bid]) biome_cmax[bid] = hi;
            }
        }
    }
    for (int i = 0; i < 256; i++) if (biome_cmin[i] > 1e8) { biome_cmin[i] = -2.0; biome_cmax[i] = 2.0; }
}

int main() {
    init_biome_c_bounds();
    const int W = 1024;
    std::vector<int32_t> biomes(W * W);
    std::vector<float> c_true(W * W), c0_true(W * W);
    FILE *fb = fopen("world_biomes.bin", "rb");
    FILE *fc = fopen("world_c.bin", "rb");
    FILE *fc0 = fopen("world_c0.bin", "rb");
    if (!fb || !fc || !fc0) return 1;
    if (fread(biomes.data(), 4, W*W, fb) != (size_t)W*W) return 1;
    if (fread(c_true.data(), 4, W*W, fc) != (size_t)W*W) return 1;
    if (fread(c0_true.data(), 4, W*W, fc0) != (size_t)W*W) return 1;
    fclose(fb); fclose(fc); fclose(fc0);

    // Check how tight the biome box constraints [c_lo, c_hi] are across all 1M pixels!
    std::vector<double> clo(W*W), chi(W*W);
    int n_ocean = 0, n_deep = 0, n_coast = 0, n_inland = 0;
    double viol_true = 0, viol_noshift = 0;
    for (int i = 0; i < W*W; i++) {
        int b = biomes[i] & 255;
        clo[i] = biome_cmin[b];
        chi[i] = biome_cmax[b];
        if (chi[i] < -0.45) n_deep++;
        else if (chi[i] < -0.18) n_ocean++;
        else if (chi[i] < -0.10) n_coast++;
        else n_inland++;
        double rt = std::max(0.0, c_true[i] - chi[i]) + std::min(0.0, c_true[i] - clo[i]);
        double r0 = std::max(0.0, c0_true[i] - chi[i]) + std::min(0.0, c0_true[i] - clo[i]);
        viol_true += rt * rt;
        viol_noshift += r0 * r0;
    }
    printf("4k Biome map breakdown (1,048,576 quarts): deep=%d ocean=%d coast=%d inland=%d\n",
           n_deep, n_ocean, n_coast, n_inland);
    printf("Box-hinge RMSE of true C(px,pz) = %.6f (should be ~0!)\n", sqrt(viol_true / (W*W)));
    printf("Box-hinge RMSE of C(x,z) no-shift = %.6f\n", sqrt(viol_noshift / (W*W)));

    // Test 2: Can we reconstruct a smooth continuous C_hat(x, z) from pure biome boxes via Biharmonic / Perlin-pyramid box-hinge?
    // Compare reconstructed C_hat vs true C0(x, z)!!
    // Solve min_y  0.5 * sum hinge(y, clo, chi)^2 + 0.5 * lam_lap * ||Laplacian(y)||^2 on 256x256!
    const int step = 4, Ws = W / step;
    std::vector<double> y(Ws * Ws, 0.0), lo(Ws * Ws), hi(Ws * Ws);
    for (int iz = 0; iz < Ws; iz++) for (int ix = 0; ix < Ws; ix++) {
        int idx = (iz*step)*W + (ix*step);
        lo[iz*Ws+ix] = clo[idx]; hi[iz*Ws+ix] = chi[idx];
        y[iz*Ws+ix] = 0.5 * (clo[idx] + chi[idx]);
    }
    // Nesterov-accelerated proximal gradient on smooth box-hinge + Laplacian!
    std::vector<double> z = y, y_prev = y, g(Ws*Ws, 0.0);
    double lam_lap = 0.2;
    for (int it = 0; it < 600; it++) {
        #pragma omp parallel for schedule(static)
        for (int iz = 0; iz < Ws; iz++) {
            for (int ix = 0; ix < Ws; ix++) {
                int i = iz*Ws + ix;
                double v = z[i];
                double r = (v > hi[i]) ? (v - hi[i]) : ((v < lo[i]) ? (v - lo[i]) : 0.0);
                double lap = 0.0;
                if (ix > 0)      lap += v - z[i-1];
                if (ix < Ws - 1) lap += v - z[i+1];
                if (iz > 0)      lap += v - z[i-Ws];
                if (iz < Ws - 1) lap += v - z[i+Ws];
                g[i] = r + lam_lap * lap;
            }
        }
        double alpha = 0.35;
        double mom = (double)it / (it + 3.0);
        for (int i = 0; i < Ws*Ws; i++) {
            double yn = z[i] - alpha * g[i];
            z[i] = yn + mom * (yn - y_prev[i]);
            y_prev[i] = yn;
        }
    }
    double e2_all = 0, e2_coast = 0; int cnt_c = 0;
    for (int iz = 0; iz < Ws; iz++) for (int ix = 0; ix < Ws; ix++) {
        double ct = c0_true[(iz*step)*W + (ix*step)];
        double d = y_prev[iz*Ws+ix] - ct;
        e2_all += d * d;
        if (lo[iz*Ws+ix] > -0.5 && hi[iz*Ws+ix] < 0.0) { e2_coast += d*d; cnt_c++; }
    }
    printf("Harmonic box-hinge reconstruction vs true C0: global RMSE=%.4f, ocean/coast RMSE=%.4f (n=%d)\n",
           sqrt(e2_all/(Ws*Ws)), sqrt(e2_coast/std::max(1,cnt_c)), cnt_c);
    return 0;
}
