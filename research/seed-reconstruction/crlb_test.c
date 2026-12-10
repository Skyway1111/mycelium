#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "generator.h"
#include "biomenoise.h"
#include "tables/btree21wd.h"

// Compute exact [c_min, c_max] for every biome id at depth=0 (surface)
static double biome_cmin[256], biome_cmax[256];
static void init_biome_c_bounds(void) {
    for (int i = 0; i < 256; i++) { biome_cmin[i] = 1e9; biome_cmax[i] = -1e9; }
    size_t n = sizeof(btree21wd_nodes) / sizeof(btree21wd_nodes[0]);
    for (size_t i = 0; i < n; i++) {
        uint64_t node = btree21wd_nodes[i];
        if ((node >> 56) == 0xFF) {
            int bid = (int)((node >> 48) & 0xFF);
            int ic = (int)((node >> 16) & 0xFF);
            int id = (int)((node >> 32) & 0xFF);
            // only surface leaves (depth contains 0)
            if (btree21wd_param[id][0] <= 0 && btree21wd_param[id][1] >= 0) {
                double lo = btree21wd_param[ic][0] / 10000.0;
                double hi = btree21wd_param[ic][1] / 10000.0;
                if (lo < biome_cmin[bid]) biome_cmin[bid] = lo;
                if (hi > biome_cmax[bid]) biome_cmax[bid] = hi;
            }
        }
    }
}

// Evaluate single Perlin octave value AND exact partial derivatives wrt (xo, yo, zo) at (x, 0, z)
// Note: dP/dxo = dP/dx_input, dP/dyo = dP/dy_input, dP/dzo = dP/dz_input!
static inline double grad_dot(uint8_t idx, double a, double b, double c, double *gx, double *gy, double *gz) {
    static const double GX[16] = {1,-1,1,-1, 1,-1,1,-1, 0,0,0,0, 1,0,-1,0};
    static const double GY[16] = {1,1,-1,-1, 0,0,0,0, 1,-1,1,-1, 1,-1,1,-1};
    static const double GZ[16] = {0,0,0,0, 1,1,-1,-1, 1,1,-1,-1, 0,1,0,-1};
    int k = idx & 15;
    *gx = GX[k]; *gy = GY[k]; *gz = GZ[k];
    return GX[k]*a + GY[k]*b + GZ[k]*c;
}

static void sample_perlin_deriv(const PerlinNoise *p, double x, double z,
                                double *val, double *dxo, double *dyo, double *dzo) {
    double d1 = x + p->a, d2 = p->b, d3 = z + p->c;
    double i1 = floor(d1), i2 = floor(d2), i3 = floor(d3);
    d1 -= i1; d2 -= i2; d3 -= i3;
    uint8_t h1 = (uint8_t)(int)i1, h2 = (uint8_t)(int)i2, h3 = (uint8_t)(int)i3;
    double t1 = d1*d1*d1*(d1*(d1*6.0-15.0)+10.0);
    double t2 = d2*d2*d2*(d2*(d2*6.0-15.0)+10.0);
    double t3 = d3*d3*d3*(d3*(d3*6.0-15.0)+10.0);
    double dt1 = 30.0*d1*d1*(d1-1.0)*(d1-1.0);
    double dt2 = 30.0*d2*d2*(d2-1.0)*(d2-1.0);
    double dt3 = 30.0*d3*d3*(d3-1.0)*(d3-1.0);

    const uint8_t *idx = p->d;
    uint8_t a1 = idx[h1]+h2, b1 = idx[(uint8_t)(h1+1)]+h2;
    uint8_t a2 = idx[a1]+h3, b2 = idx[b1]+h3;
    uint8_t a3 = idx[(uint8_t)(a1+1)]+h3, b3 = idx[(uint8_t)(b1+1)]+h3;

    double g[8][3], v[8];
    v[0] = grad_dot(idx[a2],              d1,   d2,   d3,   &g[0][0], &g[0][1], &g[0][2]);
    v[1] = grad_dot(idx[b2],              d1-1, d2,   d3,   &g[1][0], &g[1][1], &g[1][2]);
    v[2] = grad_dot(idx[a3],              d1,   d2-1, d3,   &g[2][0], &g[2][1], &g[2][2]);
    v[3] = grad_dot(idx[b3],              d1-1, d2-1, d3,   &g[3][0], &g[3][1], &g[3][2]);
    v[4] = grad_dot(idx[(uint8_t)(a2+1)], d1,   d2,   d3-1, &g[4][0], &g[4][1], &g[4][2]);
    v[5] = grad_dot(idx[(uint8_t)(b2+1)], d1-1, d2,   d3-1, &g[5][0], &g[5][1], &g[5][2]);
    v[6] = grad_dot(idx[(uint8_t)(a3+1)], d1,   d2-1, d3-1, &g[6][0], &g[6][1], &g[6][2]);
    v[7] = grad_dot(idx[(uint8_t)(b3+1)], d1-1, d2-1, d3-1, &g[7][0], &g[7][1], &g[7][2]);

    double wx[2] = {1.0 - t1, t1}, dwx[2] = {-dt1, dt1};
    double wy[2] = {1.0 - t2, t2}, dwy[2] = {-dt2, dt2};
    double wz[2] = {1.0 - t3, t3}, dwz[2] = {-dt3, dt3};

    double s = 0, sx = 0, sy = 0, sz = 0;
    for (int k = 0; k < 8; k++) {
        int ix = k & 1, iy = (k >> 1) & 1, iz = (k >> 2) & 1;
        double w = wx[ix] * wy[iy] * wz[iz];
        s  += w * v[k];
        sx += dwx[ix] * wy[iy] * wz[iz] * v[k] + w * g[k][0];
        sy += wx[ix] * dwy[iy] * wz[iz] * v[k] + w * g[k][1];
        sz += wx[ix] * wy[iy] * dwz[iz] * v[k] + w * g[k][2];
    }
    *val = s; *dxo = sx; *dyo = sy; *dzo = sz;
}

// Cholesky/Gauss-Jordan invert small NxN symmetric matrix
static int invert_sym(int n, double *A, double *inv) {
    double *M = calloc((size_t)n * 2 * n, sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) M[i*2*n + j] = A[i*n + j];
        M[i*2*n + n + i] = 1.0;
    }
    for (int i = 0; i < n; i++) {
        int piv = i;
        for (int r = i+1; r < n; r++) if (fabs(M[r*2*n+i]) > fabs(M[piv*2*n+i])) piv = r;
        if (fabs(M[piv*2*n+i]) < 1e-18) { free(M); return 0; }
        if (piv != i) for (int c = 0; c < 2*n; c++) { double tmp = M[i*2*n+c]; M[i*2*n+c] = M[piv*2*n+c]; M[piv*2*n+c] = tmp; }
        double d = M[i*2*n+i];
        for (int c = 0; c < 2*n; c++) M[i*2*n+c] /= d;
        for (int r = 0; r < n; r++) if (r != i) {
            double f = M[r*2*n+i];
            for (int c = 0; c < 2*n; c++) M[r*2*n+c] -= f * M[i*2*n+c];
        }
    }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) inv[i*n+j] = M[i*2*n + n + j];
    free(M);
    return 1;
}

int main(void) {
    init_biome_c_bounds();
    uint64_t seed = 5977025423073031812ULL;
    int W = 1024, x0 = -512, z0 = -512;
    Generator g;
    setupGenerator(&g, MC_1_21_WD, 0);
    applySeed(&g, DIM_OVERWORLD, seed);

    int32_t *biomes = malloc((size_t)W * W * sizeof(int32_t));
    FILE *f = fopen("world_biomes.bin", "rb");
    if (fread(biomes, sizeof(int32_t), (size_t)W*W, f) != (size_t)W*W) return 1;
    fclose(f);

    // Find all adjacent biome pairs where biome_cmax[b1] <= biome_cmin[b2] (strict C-threshold crossing!)
    // Record (x_mid, z_mid, thresh, |grad C| approx)
    DoublePerlinNoise *dp = &g.bn.climate[NP_CONTINENTALNESS];
    const double F_B = 337.0 / 331.0;

    // 18 octaves (9 A + 9 B) * 3 offsets = 54 parameters!
    const int P = 54;
    double *FIM_exact = calloc(P * P, sizeof(double));    // exact C threshold crossings WITH true shift (noise = 1-quart quantization)
    double *FIM_noshift = calloc(P * P, sizeof(double));  // exact C threshold crossings WITHOUT knowing shift (noise = shift + quant)
    double *FIM_cont = calloc(P * P, sizeof(double));     // continuous C with sigma = 0.001 (terrain heightmap proxy)

    int n_cross = 0;
    double sum_err2_exact = 0, sum_err2_noshift = 0;
    int cnt_thresh[6] = {0};
    double thresh_vals[6] = {-1.05, -0.455, -0.19, -0.11, 0.03, 0.30};

    for (int iz = 0; iz < W; iz++) {
        for (int ix = 0; ix < W; ix++) {
            int b0 = biomes[iz*W + ix];
            for (int dir = 0; dir < 2; dir++) {
                int nx = ix + (dir == 0 ? 1 : 0);
                int nz = iz + (dir == 1 ? 1 : 0);
                if (nx >= W || nz >= W) continue;
                int b1 = biomes[nz*W + nx];
                if (b0 == b1) continue;
                double thr = 1e9;
                if (fabs(biome_cmax[b0] - biome_cmin[b1]) < 1e-6) thr = biome_cmax[b0];
                else if (fabs(biome_cmax[b1] - biome_cmin[b0]) < 1e-6) thr = biome_cmax[b1];
                if (thr > 1e8) continue;

                for (int t = 0; t < 6; t++) if (fabs(thr - thresh_vals[t]) < 1e-4) cnt_thresh[t]++;
                n_cross++;

                double xm = x0 + ix + (dir == 0 ? 0.5 : 0.0);
                double zm = z0 + iz + (dir == 1 ? 0.5 : 0.0);
                double sx = sampleDoublePerlin(&g.bn.climate[NP_SHIFT], xm, 0, zm) * 4.0;
                double sz = sampleDoublePerlin(&g.bn.climate[NP_SHIFT], zm, xm, 0) * 4.0;
                double px = xm + sx, pz = zm + sz;

                double c_true = sampleDoublePerlin(dp, px, 0, pz);
                double c_nosh = sampleDoublePerlin(dp, xm, 0, zm);
                sum_err2_exact += (c_true - thr) * (c_true - thr);
                sum_err2_noshift += (c_nosh - thr) * (c_nosh - thr);

                double J[54];
                for (int i = 0; i < 9; i++) {
                    double v, dx, dy, dz;
                    const PerlinNoise *pa = &dp->octA.octaves[i];
                    double wA = dp->amplitude * pa->amplitude;
                    sample_perlin_deriv(pa, px * pa->lacunarity, pz * pa->lacunarity, &v, &dx, &dy, &dz);
                    J[3*i + 0] = wA * dx;
                    J[3*i + 1] = wA * dy;
                    J[3*i + 2] = wA * dz;

                    const PerlinNoise *pb = &dp->octB.octaves[i];
                    double wB = dp->amplitude * pb->amplitude;
                    sample_perlin_deriv(pb, px * F_B * pb->lacunarity, pz * F_B * pb->lacunarity, &v, &dx, &dy, &dz);
                    J[27 + 3*i + 0] = wB * dx;
                    J[27 + 3*i + 1] = wB * dy;
                    J[27 + 3*i + 2] = wB * dz;
                }
                for (int r = 0; r < P; r++) {
                    double jr = J[r];
                    for (int c = r; c < P; c++) FIM_exact[r*P + c] += jr * J[c];
                }
            }
        }
    }
    for (int r = 0; r < P; r++) for (int c = 0; c < r; c++) FIM_exact[r*P + c] = FIM_exact[c*P + r];

    double sig_exact = sqrt(sum_err2_exact / n_cross);
    double sig_noshift = sqrt(sum_err2_noshift / n_cross);
    printf("Total exact C-threshold crossings on 4096x4096 block map: %d\n", n_cross);
    for (int t = 0; t < 6; t++) printf("  thresh %+6.3f: %d crossings\n", thresh_vals[t], cnt_thresh[t]);
    printf("Residual RMS |C(px,pz)-thr| = %.6f (quantization only)\n", sig_exact);
    printf("Residual RMS |C(x,z)-thr|   = %.6f (ignoring shift)\n", sig_noshift);

    // Note: adjacent crossings along a contour are correlated! Check independent crossings by subsampling every 4 quarts?
    // First print raw CRLB (assuming independent with sig_exact vs sig_noshift, and also with 4x correlation penalty = 2x std = -1 bit)
    double *inv = calloc(P * P, sizeof(double));
    if (!invert_sym(P, FIM_exact, inv)) { printf("FIM singular!\n"); return 1; }

    printf("\nCRLB Precision (bits = -log2(2*sigma), i.e. 1-sigma interval width) for octA (discrete gradients known!):\n");
    printf("Oct | (with shift known: x, y, z) | (shift ignored: x, y, z)\n");
    for (int i = 0; i < 9; i++) {
        double bx_e = -log2(2.0 * sig_exact * sqrt(inv[(3*i+0)*P + (3*i+0)]));
        double by_e = -log2(2.0 * sig_exact * sqrt(inv[(3*i+1)*P + (3*i+1)]));
        double bz_e = -log2(2.0 * sig_exact * sqrt(inv[(3*i+2)*P + (3*i+2)]));
        double bx_n = -log2(2.0 * sig_noshift * sqrt(inv[(3*i+0)*P + (3*i+0)]));
        double by_n = -log2(2.0 * sig_noshift * sqrt(inv[(3*i+1)*P + (3*i+1)]));
        double bz_n = -log2(2.0 * sig_noshift * sqrt(inv[(3*i+2)*P + (3*i+2)]));
        printf("A %d | %5.2f  %5.2f  %5.2f         | %5.2f  %5.2f  %5.2f\n",
               i, bx_e, by_e, bz_e, bx_n, by_n, bz_n);
    }

    // ALSO compute FIM when subsampling ONLY 1 crossing per 8x8 quart cell (to kill spatial correlation of shift!)
    memset(FIM_noshift, 0, P*P*sizeof(double));
    int n_sub = 0;
    for (int iz = 0; iz < W; iz += 4) {
        for (int ix = 0; ix < W; ix += 4) {
            int found = 0;
            for (int dz = 0; dz < 4 && !found; dz++)
            for (int dx = 0; dx < 4 && !found; dx++) {
                int x = ix + dx, z = iz + dz;
                int b0 = biomes[z*W + x];
                for (int dir = 0; dir < 2 && !found; dir++) {
                    int nx = x + (dir == 0 ? 1 : 0), nz = z + (dir == 1 ? 1 : 0);
                    if (nx >= W || nz >= W) continue;
                    int b1 = biomes[nz*W + nx];
                    double thr = 1e9;
                    if (fabs(biome_cmax[b0] - biome_cmin[b1]) < 1e-6) thr = biome_cmax[b0];
                    else if (fabs(biome_cmax[b1] - biome_cmin[b0]) < 1e-6) thr = biome_cmax[b1];
                    if (thr > 1e8) continue;
                    found = 1; n_sub++;
                    double xm = x0 + x + (dir == 0 ? 0.5 : 0.0);
                    double zm = z0 + z + (dir == 1 ? 0.5 : 0.0);
                    double J[54];
                    for (int i = 0; i < 9; i++) {
                        double v, d1, d2, d3;
                        const PerlinNoise *pa = &dp->octA.octaves[i];
                        double wA = dp->amplitude * pa->amplitude;
                        sample_perlin_deriv(pa, xm * pa->lacunarity, zm * pa->lacunarity, &v, &d1, &d2, &d3);
                        J[3*i+0] = wA*d1; J[3*i+1] = wA*d2; J[3*i+2] = wA*d3;
                        const PerlinNoise *pb = &dp->octB.octaves[i];
                        double wB = dp->amplitude * pb->amplitude;
                        sample_perlin_deriv(pb, xm * F_B * pb->lacunarity, zm * F_B * pb->lacunarity, &v, &d1, &d2, &d3);
                        J[27+3*i+0] = wB*d1; J[27+3*i+1] = wB*d2; J[27+3*i+2] = wB*d3;
                    }
                    for (int r = 0; r < P; r++) for (int c = r; c < P; c++) FIM_noshift[r*P+c] += J[r]*J[c];
                }
            }
        }
    }
    for (int r = 0; r < P; r++) for (int c = 0; c < r; c++) FIM_noshift[r*P+c] = FIM_noshift[c*P+r];
    if (invert_sym(P, FIM_noshift, inv)) {
        printf("\nSubsampled (1 crossing per 4x4 quarts = %d decorrelated samples, shift ignored) CRLB:\n", n_sub);
        for (int i = 0; i < 9; i++) {
            double bx = -log2(2.0 * sig_noshift * sqrt(inv[(3*i+0)*P + (3*i+0)]));
            double by = -log2(2.0 * sig_noshift * sqrt(inv[(3*i+1)*P + (3*i+1)]));
            double bz = -log2(2.0 * sig_noshift * sqrt(inv[(3*i+2)*P + (3*i+2)]));
            printf("A %d | %5.2f  %5.2f  %5.2f\n", i, bx, by, bz);
        }
    }
    free(biomes); free(FIM_exact); free(FIM_noshift); free(FIM_cont); free(inv);
    return 0;
}
