#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "generator.h"
#include "biomenoise.h"

// Dump a 1024x1024 quart (4096x4096 block) biome map + ground truth climate noises & octave offsets
int main(int argc, char **argv) {
    uint64_t seed = 5977025423073031812ULL;
    int W = 1024;
    int x0 = -512, z0 = -512;
    const char *out_prefix = "world";
    if (argc > 1) seed = strtoull(argv[1], NULL, 0);
    if (argc > 2) W = atoi(argv[2]);
    if (argc > 3) out_prefix = argv[3];
    x0 = -W / 2; z0 = -W / 2;

    Generator g;
    setupGenerator(&g, MC_1_21_WD, 0);
    applySeed(&g, DIM_OVERWORLD, seed);

    // Print ground truth continentalness octaves (octA and octB)
    DoublePerlinNoise *dp = &g.bn.climate[NP_CONTINENTALNESS];
    printf("SEED %llu W=%d x0=%d z0=%d\n", (unsigned long long)seed, W, x0, z0);
    printf("CONT amp=%.17g octA=%d octB=%d\n", dp->amplitude, dp->octA.octcnt, dp->octB.octcnt);
    for (int side = 0; side < 2; side++) {
        OctaveNoise *on = side == 0 ? &dp->octA : &dp->octB;
        for (int i = 0; i < on->octcnt; i++) {
            PerlinNoise *p = &on->octaves[i];
            printf("OCT %c %d lac=%.17g amp=%.17g xo=%.17g yo=%.17g zo=%.17g\n",
                side ? 'B' : 'A', i, p->lacunarity, p->amplitude, p->a, p->b, p->c);
        }
    }

    int32_t *biomes = malloc((size_t)W * W * sizeof(int32_t));
    float *c_raw = malloc((size_t)W * W * sizeof(float));
    float *c_noshift = malloc((size_t)W * W * sizeof(float));
    float *sx_arr = malloc((size_t)W * W * sizeof(float));
    float *sz_arr = malloc((size_t)W * W * sizeof(float));

    for (int iz = 0; iz < W; iz++) {
        int z = z0 + iz;
        for (int ix = 0; ix < W; ix++) {
            int x = x0 + ix;
            double sx = sampleDoublePerlin(&g.bn.climate[NP_SHIFT], x, 0, z) * 4.0;
            double sz = sampleDoublePerlin(&g.bn.climate[NP_SHIFT], z, x, 0) * 4.0;
            double px = x + sx;
            double pz = z + sz;
            double c = sampleDoublePerlin(&g.bn.climate[NP_CONTINENTALNESS], px, 0, pz);
            double c0 = sampleDoublePerlin(&g.bn.climate[NP_CONTINENTALNESS], x, 0, z);
            int id = sampleBiomeNoise(&g.bn, NULL, x, 16, z, NULL, 0); // y=16 quarts -> y=64 blocks (sea level)
            size_t idx = (size_t)iz * W + ix;
            biomes[idx] = id;
            c_raw[idx] = (float)c;
            c_noshift[idx] = (float)c0;
            sx_arr[idx] = (float)sx;
            sz_arr[idx] = (float)sz;
        }
    }

    char path[256];
    snprintf(path, sizeof(path), "%s_biomes.bin", out_prefix);
    FILE *f = fopen(path, "wb"); fwrite(biomes, sizeof(int32_t), (size_t)W * W, f); fclose(f);
    snprintf(path, sizeof(path), "%s_c.bin", out_prefix);
    f = fopen(path, "wb"); fwrite(c_raw, sizeof(float), (size_t)W * W, f); fclose(f);
    snprintf(path, sizeof(path), "%s_c0.bin", out_prefix);
    f = fopen(path, "wb"); fwrite(c_noshift, sizeof(float), (size_t)W * W, f); fclose(f);
    snprintf(path, sizeof(path), "%s_sx.bin", out_prefix);
    f = fopen(path, "wb"); fwrite(sx_arr, sizeof(float), (size_t)W * W, f); fclose(f);
    snprintf(path, sizeof(path), "%s_sz.bin", out_prefix);
    f = fopen(path, "wb"); fwrite(sz_arr, sizeof(float), (size_t)W * W, f); fclose(f);

    // Also compute RMS of shift
    double sum_s2 = 0;
    for (size_t i = 0; i < (size_t)W * W; i++) sum_s2 += sx_arr[i]*sx_arr[i] + sz_arr[i]*sz_arr[i];
    printf("SHIFT RMS per axis = %.4f quarts\n", sqrt(sum_s2 / (2.0 * W * W)));

    free(biomes); free(c_raw); free(c_noshift); free(sx_arr); free(sz_arr);
    return 0;
}
