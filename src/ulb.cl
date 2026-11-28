#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable

#define XRSR_MIX1         0xbf58476d1ce4e5b9UL
#define XRSR_MIX2         0x94d049bb133111ebUL
#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL

// Large Biomes Continentalness ("minecraft:continentalness_large", firstOctave = -11)
#define CONT_LB_LO 0x9a3f51a113fce8dcUL
#define CONT_LB_HI 0xee2dbd157e5dcdadUL

// Octaves -11 .. -7 (indices 0..4 of Large Biomes Continentalness)
#define OCT0_LO 0x0fd787bfbc403ec3UL
#define OCT0_HI 0x74a4a31ca21b48b8UL
#define OCT1_LO 0x36d326eed40efeb2UL
#define OCT1_HI 0x5be9ce18223c636aUL
#define OCT2_LO 0x082fe255f8be6631UL
#define OCT2_HI 0x4e96119e22dedc81UL
#define OCT3_LO 0x0ef68ec68504005eUL
#define OCT3_HI 0x48b6bf93a2789640UL
#define OCT4_LO 0xf11268128982754fUL
#define OCT4_HI 0x257a1d670430b0aaUL

// Large Biomes value factors (root = 1.5 * 256/511 = 0.7514677103718199, amps = {1,1,2,2,2})
#define VF0 0.7514677103718199f
#define VF1 0.3757338551859099f
#define VF2 0.3757338551859099f
#define VF3 0.18786692759295497f
#define VF4 0.09393346379647748f

// Large Biomes input factors for stack A (2^-11 .. 2^-7) and stack B (* 337/331)
#define IFA0 (1.0f / 2048.0f)
#define IFA1 (1.0f / 1024.0f)
#define IFA2 (1.0f / 512.0f)
#define IFA3 (1.0f / 256.0f)
#define IFA4 (1.0f / 128.0f)

#define INPUT_FACTOR_B 1.0181268882175227f
#define IFB0 (IFA0 * INPUT_FACTOR_B)
#define IFB1 (IFA1 * INPUT_FACTOR_B)
#define IFB2 (IFA2 * INPUT_FACTOR_B)
#define IFB3 (IFA3 * INPUT_FACTOR_B)
#define IFB4 (IFA4 * INPUT_FACTOR_B)

#define STEP_LB 512.0f
#define NSEED 64u
#define SURV_CAP 2048u
#define SCAN_Q_CAP 1024u

__constant float GRAD_X[16] = {
    1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f,
    0.0f,  0.0f, 0.0f,  0.0f, 1.0f,  0.0f, -1.0f, 0.0f
};
__constant float GRAD_Y[16] = {
    1.0f,  1.0f, -1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    1.0f, -1.0f,  1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f
};
__constant float GRAD_Z[16] = {
    0.0f,  0.0f,  0.0f,  0.0f, 1.0f, 1.0f, -1.0f, -1.0f,
    1.0f,  1.0f, -1.0f, -1.0f, 0.0f, 1.0f,  0.0f, -1.0f
};

inline ulong mix64(ulong a) {
    a = (a ^ (a >> 30)) * XRSR_MIX1;
    a = (a ^ (a >> 27)) * XRSR_MIX2;
    return a ^ (a >> 31);
}

inline ulong rol64(ulong a, int bits) {
    return (a << bits) | (a >> (64 - bits));
}

inline ulong xrsr_next(ulong *lo, ulong *hi) {
    ulong l = *lo;
    ulong h = *hi;
    ulong r = rol64(l + h, 17) + l;
    h ^= l;
    *lo = rol64(l, 49) ^ h ^ (h << 21);
    *hi = rol64(h, 28);
    return r;
}

inline void xrsr_advance(ulong *lo, ulong *hi) {
    ulong l = *lo;
    ulong h = *hi ^ l;
    *lo = rol64(l, 49) ^ h ^ (h << 21);
    *hi = rol64(h, 28);
}

inline uint xrsr_next_int(ulong *lo, ulong *hi, uint bound) {
    ulong l = (uint)xrsr_next(lo, hi);
    ulong m = l * (ulong)bound;
    ulong n = m & 0xFFFFFFFFUL;
    if (n < (ulong)bound) {
        uint j = (~bound + 1u) % bound;
        while (n < (ulong)j) {
            l = (uint)xrsr_next(lo, hi);
            m = l * (ulong)bound;
            n = m & 0xFFFFFFFFUL;
        }
    }
    return (uint)(m >> 32);
}

inline float xrsr_next_float(ulong *lo, ulong *hi) {
    return (float)(xrsr_next(lo, hi) >> 40) * 5.9604645e-8f;
}

inline float yo_mod1_direct(ulong nlo, ulong nhi, ulong hlo, ulong hhi) {
    ulong l = nlo ^ hlo;
    ulong h = nhi ^ hhi;
    ulong r = rol64(l + h, 17) + l;
    return (float)((uint)(r >> 32) & 0xFFFFFFu) * 5.9604645e-8f;
}

inline float smoothstep_f(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

typedef struct __attribute__((aligned(16))) {
    uchar p[256];
    float xo;
    float yo;
    float zo;
    float pad;
} ImprovedNoise;

typedef struct {
    uint seed_idx;
    uint packed_nx_nz;
    float score;
} Hit0;

// stats[0..7] counters:
//   [0]=n_crunchy, [1]=n_hits_0a, [2]=n_hits_a01, [3]=n_elite_a,
//   [4]=n_hits_0b, [5]=n_hits_b01, [6]=n_pairs
// stats[8..15] overflow flags

// -----------------------------------------------------------------------------
// Stage 0-prep: Zero all per-batch counters, overflow flags, and lazy-init flags on GPU.
// -----------------------------------------------------------------------------
__kernel void zero_batch_state(
    __global uint *stats,
    __global uint *a_init_flag,
    __global uint *a_pass_flag,
    __global uint *a_best_by_sidx,
    uint n_crunchy,
    __global uint *b_init_flag,
    __global uint *b_pass_flag,
    uint n_elite_a
) {
    uint gid = get_global_id(0);
    uint gsz = get_global_size(0);
    if (gid < 16u) stats[gid] = 0u;
    for (uint i = gid; i < n_crunchy; i += gsz) {
        a_init_flag[i] = 0u;
        a_pass_flag[i] = 0u;
        a_best_by_sidx[i] = 0u;
    }
    for (uint i = gid; i < n_elite_a; i += gsz) {
        b_init_flag[i] = 0u;
        b_pass_flag[i] = 0u;
    }
}

// -----------------------------------------------------------------------------
// Stage 0: GOLDEN-stride (1 mix64/seed) + raw fork + 2-lane 12-bit SWAR integer
// pre-gate on 0A & 1A + per-lane 32-bit livemask (ZERO smem/atomic in hot loop!)
// + 2 KB __local survivor queue + full-warp exact quadratic float drain.
// -----------------------------------------------------------------------------
inline void eval_exact_ulb_and_emit(
    ulong ss,
    float q_max,
    float w0, float w1, float w2,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
    ulong h2s_lo, ulong h2s_hi,
    __global uint *overflow_flags
) {
    ulong lc = mix64(ss);
    ulong h = mix64(ss + XRSR_GOLDEN_RATIO);
    ulong r1 = rol64(lc + h, 17) + lc;
    ulong hx = h ^ lc;
    ulong l2 = rol64(lc, 49) ^ hx ^ (hx << 21);
    ulong h2 = rol64(hx, 28);
    ulong r2 = rol64(l2 + h2, 17) + l2;

    ulong nr_lo = r1 ^ CONT_LB_LO;
    ulong nr_hi = r2 ^ CONT_LB_HI;
    ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fas_hi = xrsr_next(&nr_lo, &nr_hi);
    xrsr_advance(&fas_lo, &fas_hi);

    float d0a = yo_mod1_direct(fas_lo, fas_hi, h0s_lo, h0s_hi) - 0.5f;
    float qa = w0 * d0a * d0a;
    if (qa >= q_max) return;
    float d1a = yo_mod1_direct(fas_lo, fas_hi, h1s_lo, h1s_hi) - 0.5f;
    qa = fma(w1, d1a * d1a, qa);
    if (qa >= q_max) return;
    float d2a = yo_mod1_direct(fas_lo, fas_hi, h2s_lo, h2s_hi) - 0.5f;
    qa = fma(w2, d2a * d2a, qa);
    if (qa >= q_max) return;

    ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
    xrsr_advance(&fbs_lo, &fbs_hi);

    float d0b = yo_mod1_direct(fbs_lo, fbs_hi, h0s_lo, h0s_hi) - 0.5f;
    float q = fma(w0, d0b * d0b, qa);
    if (q >= q_max) return;
    float d1b = yo_mod1_direct(fbs_lo, fbs_hi, h1s_lo, h1s_hi) - 0.5f;
    q = fma(w1, d1b * d1b, q);
    if (q >= q_max) return;
    float d2b = yo_mod1_direct(fbs_lo, fbs_hi, h2s_lo, h2s_hi) - 0.5f;
    q = fma(w2, d2b * d2b, q);
    if (q < q_max) {
        uint idx = atomic_inc(out_len);
        if (idx < max_out) {
            out_seeds[idx] = ss ^ XRSR_SILVER_RATIO;
        } else {
            atomic_or(&overflow_flags[0], 2u);
        }
    }
}

inline ulong mix64_k(ulong a, ulong m1, ulong m2) {
    a = (a ^ (a >> 30)) * m1;
    a = (a ^ (a >> 27)) * m2;
    return a ^ (a >> 31);
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_seeds_ulb(
    ulong s0,
    float q_max,
    float w0, float w1, float w2,
    __global ulong *out_seeds,
    __global uint *stats,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
    ulong h2s_lo, ulong h2s_hi,
    uint hl27_pack, uint hh27_pack, uint hl44_pack,
    uint add_lo_pack, uint bias_pack,
    ulong k_mix1, ulong k_mix2
) {
    __global uint *out_len = &stats[0];
    __global uint *overflow_flags = &stats[8];
    __local ushort surv[SURV_CAP];
    __local volatile uint nsurv;
    uint tid = get_local_id(0);
    if (tid == 0u) nsurv = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    ulong gid = (ulong)get_global_id(0);
    ulong s = s0 + gid * (ulong)NSEED * XRSR_GOLDEN_RATIO;
    ulong l = mix64_k(s, k_mix1, k_mix2);

    uint lm0 = 0u;
    uint lm1 = 0u;
    #pragma unroll 2
    for (uint k = 0u; k < 32u; k++) {
        s += XRSR_GOLDEN_RATIO;
        ulong h = mix64_k(s, k_mix1, k_mix2);
        ulong lc = l;
        l = h;

        ulong r1 = rol64(lc + h, 17) + lc;
        ulong hx = h ^ lc;
        ulong l2 = rol64(lc, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;

        ulong nr_lo = r1 ^ CONT_LB_LO;
        ulong nr_hi = r2 ^ CONT_LB_HI;
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
        ulong hxa = fa_hi ^ fa_lo;
        ulong fas_lo = rol64(fa_lo, 49) ^ hxa ^ (hxa << 21);

        uint fl27_s = (uint)(fas_lo >> 27) & 0xFFFu;
        uint fh27_s = (uint)rol64(hxa, 1) & 0xFFFu;
        uint fl44_s = (uint)(fas_lo >> 44) & 0xFFFu;
        uint fl27 = fl27_s | (fl27_s << 16);
        uint fh27 = fh27_s | (fh27_s << 16);
        uint fl44 = fl44_s | (fl44_s << 16);
        uint v = ((fl27 ^ hl27_pack) + (fh27 ^ hh27_pack) + (fl44 ^ hl44_pack)) & 0x0FFF0FFFu;
        uint off = (v + add_lo_pack) & 0x0FFF0FFFu;
        lm0 |= (uint)(((off + bias_pack) & 0x80008000u) == 0u) << k;
    }
    #pragma unroll 2
    for (uint k = 0u; k < 32u; k++) {
        s += XRSR_GOLDEN_RATIO;
        ulong h = mix64_k(s, k_mix1, k_mix2);
        ulong lc = l;
        l = h;

        ulong r1 = rol64(lc + h, 17) + lc;
        ulong hx = h ^ lc;
        ulong l2 = rol64(lc, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;

        ulong nr_lo = r1 ^ CONT_LB_LO;
        ulong nr_hi = r2 ^ CONT_LB_HI;
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
        ulong hxa = fa_hi ^ fa_lo;
        ulong fas_lo = rol64(fa_lo, 49) ^ hxa ^ (hxa << 21);

        uint fl27_s = (uint)(fas_lo >> 27) & 0xFFFu;
        uint fh27_s = (uint)rol64(hxa, 1) & 0xFFFu;
        uint fl44_s = (uint)(fas_lo >> 44) & 0xFFFu;
        uint fl27 = fl27_s | (fl27_s << 16);
        uint fh27 = fh27_s | (fh27_s << 16);
        uint fl44 = fl44_s | (fl44_s << 16);
        uint v = ((fl27 ^ hl27_pack) + (fh27 ^ hh27_pack) + (fl44 ^ hl44_pack)) & 0x0FFF0FFFu;
        uint off = (v + add_lo_pack) & 0x0FFF0FFFu;
        lm1 |= (uint)(((off + bias_pack) & 0x80008000u) == 0u) << k;
    }

    if ((lm0 | lm1) != 0u) {
        uint cnt = popcount(lm0) + popcount(lm1);
        uint pos = atomic_add(&nsurv, cnt);
        uint m = lm0;
        while (m != 0u) {
            uint k = ctz(m);
            m &= m - 1u;
            if (pos < SURV_CAP) {
                surv[pos] = (ushort)((tid << 6) | k);
            } else {
                ulong ss = s0 + (gid * (ulong)NSEED + (ulong)k) * XRSR_GOLDEN_RATIO;
                eval_exact_ulb_and_emit(ss, q_max, w0, w1, w2, out_seeds, out_len, max_out,
                                        h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
            }
            pos++;
        }
        m = lm1;
        while (m != 0u) {
            uint k = ctz(m) + 32u;
            m &= m - 1u;
            if (pos < SURV_CAP) {
                surv[pos] = (ushort)((tid << 6) | k);
            } else {
                ulong ss = s0 + (gid * (ulong)NSEED + (ulong)k) * XRSR_GOLDEN_RATIO;
                eval_exact_ulb_and_emit(ss, q_max, w0, w1, w2, out_seeds, out_len, max_out,
                                        h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
            }
            pos++;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint n = min((uint)nsurv, (uint)SURV_CAP);
    ulong gbase = gid - (ulong)tid;
    for (uint i = tid; i < n; i += 256u) {
        uint e = (uint)surv[i];
        ulong ss = s0 + ((gbase + (ulong)(e >> 6)) * (ulong)NSEED + (ulong)(e & 63u)) * XRSR_GOLDEN_RATIO;
        eval_exact_ulb_and_emit(ss, q_max, w0, w1, w2, out_seeds, out_len, max_out,
                                h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
    }
}

// -----------------------------------------------------------------------------
// Bank-conflict-free transposed shared-memory Fisher-Yates (NO barriers inside!).
// -----------------------------------------------------------------------------
inline void init_noise_smem(__local uchar sp[256][128], uint lane, ulong lo, ulong hi, __global ImprovedNoise *dst) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    float xo = xrsr_next_float(&lo, &hi) * 256.0f;
    float yo = xrsr_next_float(&lo, &hi) * 256.0f;
    float zo = xrsr_next_float(&lo, &hi) * 256.0f;

    #pragma unroll 8
    for (uint i = 0u; i < 256u; i++) {
        sp[i][lane] = (uchar)i;
    }
    for (uint i = 0u; i < 255u; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        uchar b = sp[i][lane];
        sp[i][lane] = sp[i + j][lane];
        sp[i + j][lane] = b;
    }
    __global uint *dp = (__global uint *)dst->p;
    for (uint w = 0u; w < 64u; w++) {
        uint b0 = (uint)sp[w * 4u + 0u][lane];
        uint b1 = (uint)sp[w * 4u + 1u][lane];
        uint b2 = (uint)sp[w * 4u + 2u][lane];
        uint b3 = (uint)sp[w * 4u + 3u][lane];
        dp[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    dst->xo = xo;
    dst->yo = yo;
    dst->zo = zo;
    dst->pad = 0.0f;
}

inline void seed_to_ab_forks(ulong seed, ulong *fa_lo, ulong *fa_hi, ulong *fb_lo, ulong *fb_hi) {
    ulong s = seed ^ XRSR_SILVER_RATIO;
    ulong l = mix64(s);
    ulong h = mix64(s + XRSR_GOLDEN_RATIO);
    ulong r1 = rol64(l + h, 17) + l;
    ulong hx = h ^ l;
    ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
    ulong h2 = rol64(hx, 28);
    ulong r2 = rol64(l2 + h2, 17) + l2;
    ulong nr_lo = r1 ^ CONT_LB_LO;
    ulong nr_hi = r2 ^ CONT_LB_HI;
    *fa_lo = xrsr_next(&nr_lo, &nr_hi);
    *fa_hi = xrsr_next(&nr_lo, &nr_hi);
    *fb_lo = xrsr_next(&nr_lo, &nr_hi);
    *fb_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
}

// Stage 1: Initialize 0A + 1A for all Stage-0 survivors.
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void init_01a_ulb(
    __global const ulong *seeds,
    __global const uint *stats,
    uint max_seeds,
    __global ImprovedNoise *out_0a,
    __global ImprovedNoise *out_1a
) {
    __local uchar sp[256][128];
    uint lane = get_local_id(0);
    uint len = min(stats[0], max_seeds);
    uint gsz = get_global_size(0);
    for (uint idx = get_global_id(0); idx < len; idx += gsz) {
        ulong s = seeds[idx] ^ XRSR_SILVER_RATIO;
        ulong l = mix64(s);
        ulong h = mix64(s + XRSR_GOLDEN_RATIO);
        ulong r1 = rol64(l + h, 17) + l;
        ulong hx = h ^ l;
        ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;
        ulong nr_lo = r1 ^ CONT_LB_LO;
        ulong nr_hi = r2 ^ CONT_LB_HI;
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;

        init_noise_smem(sp, lane, fa_lo ^ OCT0_LO, fa_hi ^ OCT0_HI, &out_0a[idx]);
        init_noise_smem(sp, lane, fa_lo ^ OCT1_LO, fa_hi ^ OCT1_HI, &out_1a[idx]);
    }
}

inline void emit_swar8_hit(
    uint f0, uint f1, uint x_hi, uint zl,
    __local volatile uint *nq,
    __local ushort *surv_q
) {
    uint m0 = (~f0) & 0x40404040u;
    uint m1 = (~f1) & 0x40404040u;
    while (m0 != 0u) {
        uint b = ctz(m0) >> 3;
        m0 &= m0 - 1u;
        uint pos = atomic_inc(nq);
        if (pos < SCAN_Q_CAP) surv_q[pos] = (ushort)(x_hi | (zl + (b << 5)));
    }
    while (m1 != 0u) {
        uint b = ctz(m1) >> 3;
        m1 &= m1 - 1u;
        uint pos = atomic_inc(nq);
        if (pos < SCAN_Q_CAP) surv_q[pos] = (ushort)(x_hi | (zl + 128u + (b << 5)));
    }
}

// -----------------------------------------------------------------------------
// Stage 2 (0A) & Stage 5B (0B) — v7 (256-thread 83.3% Occupancy + T=63 Both-Layer 8-bit SWAR
// + 2-col Pipelined LDS.128 + float2 sk2 Loads + Pre-Quantized q0/q1):
// - 256 threads/block (8 warps x 32 x-cols) doubles SM occupancy (41.7% -> 83.3%!) for ZERO extra smem!
// - 1-pass build (t=0..255) with float2 LDS.64 loads from persistent __local sk2[384]
// - 2-col pipelined LDS.128 hides ~25-cycle shared latency while keeping regs low (~48/thread)
// - Both-layer T=63 carry-free 8-bit SWAR -> 0% layer recall loss + 0.25 LDS.128/cell!
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scan_0_ulb(
    __global uint *stats,
    uint in_slot,
    uint out_slot,
    uint ovf_slot,
    uint max_seeds,
    __global const ImprovedNoise *octs_0,
    __constant const float *kernel_4col, // [4][6][16][2] for dnx = 1..4 (3 KB)
    float swar_scale,                    // 63.95f / (-gate_thresh)
    float gate_thresh,
    float s8_thresh,
    __global Hit0 *out_hits,
    uint max_hits
) {
    __global uint *out_len = &stats[out_slot];
    __global uint *overflow_flags = &stats[8];
    __local float2 sk2[384];
    __local ImprovedNoise oct0;
    __local float2 pk0[256];
    __local float2 pk1[256];
    __local uchar q0[2][256];
    __local uchar q1[2][256];
    __local uint4 hk0[287];
    __local uint4 hk1[287];
    __local uchar idx_xy[2][272] __attribute__((aligned(16)));
    __local ushort surv_q[SCAN_Q_CAP];
    __local volatile uint nq;

    uint t = get_local_id(0);
    for (uint i = t; i < 384u; i += 256u) {
        sk2[i] = (float2)(kernel_4col[i * 2u], kernel_4col[i * 2u + 1u]);
    }

    uint zl = t & 31u;
    uint nx0 = (t >> 5) * 32u;
    uint seeds_len = min(stats[in_slot], max_seeds);
    uint ngroups = get_num_groups(0);

    for (uint sidx = get_group_id(0); sidx < seeds_len; sidx += ngroups) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t < 68u) {
            ((__local uint *)&oct0)[t] = ((__global const uint *)&octs_0[sidx])[t];
        }
        if (t == 0u) nq = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        int ny = (int)oct0.yo; // yo >= 0 always

        // Single-pass 256-thread build (no k loop!) using float2 LDS.64 loads!
        {
            uint nz = t;
            float2 a2 = (float2)(0.0f, 0.0f);
            float2 a3 = (float2)(0.0f, 0.0f);
            #pragma unroll
            for (uint dnz = 0u; dnz < 6u; dnz++) {
                uint pz = oct0.p[(nz + dnz) & 255u] & 15u;
                a2 += sk2[(1u * 6u + dnz) * 16u + pz];
                a3 += sk2[(2u * 6u + dnz) * 16u + pz];
            }
            pk0[nz] = (float2)(a2.x, a3.x);
            pk1[nz] = (float2)(a2.y, a3.y);
            q0[0][nz] = (uchar)min((uint)(-swar_scale * a2.x), 63u);
            q0[1][nz] = (uchar)min((uint)(-swar_scale * a3.x), 63u);
            q1[0][nz] = (uchar)min((uint)(-swar_scale * a2.y), 63u);
            q1[1][nz] = (uchar)min((uint)(-swar_scale * a3.y), 63u);

            uint px = (uint)oct0.p[nz];
            uchar v0 = oct0.p[(px + (uint)ny) & 255u];
            uchar v1 = oct0.p[(px + (uint)(ny + 1)) & 255u];
            idx_xy[0][nz] = v0;
            idx_xy[1][nz] = v1;
            if (nz < 16u) {
                idx_xy[0][256u + nz] = v0;
                idx_xy[1][256u + nz] = v1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 1.12-pass 256-thread integer pack of 8 z-rows x 2 cols into uint4 (287 entries)
        for (uint r = t; r < 287u; r += 256u) {
            uint r0 = r & 255u, r1 = (r + 32u) & 255u, r2 = (r + 64u) & 255u, r3 = (r + 96u) & 255u;
            uint r4 = (r + 128u) & 255u, r5 = (r + 160u) & 255u, r6 = (r + 192u) & 255u, r7 = (r + 224u) & 255u;
            hk0[r] = (uint4)(
                (uint)q0[0][r0] | ((uint)q0[0][r1] << 8) | ((uint)q0[0][r2] << 16) | ((uint)q0[0][r3] << 24),
                (uint)q0[0][r4] | ((uint)q0[0][r5] << 8) | ((uint)q0[0][r6] << 16) | ((uint)q0[0][r7] << 24),
                (uint)q0[1][r0] | ((uint)q0[1][r1] << 8) | ((uint)q0[1][r2] << 16) | ((uint)q0[1][r3] << 24),
                (uint)q0[1][r4] | ((uint)q0[1][r5] << 8) | ((uint)q0[1][r6] << 16) | ((uint)q0[1][r7] << 24)
            );
            hk1[r] = (uint4)(
                (uint)q1[0][r0] | ((uint)q1[0][r1] << 8) | ((uint)q1[0][r2] << 16) | ((uint)q1[0][r3] << 24),
                (uint)q1[0][r4] | ((uint)q1[0][r5] << 8) | ((uint)q1[0][r6] << 16) | ((uint)q1[0][r7] << 24),
                (uint)q1[1][r0] | ((uint)q1[1][r1] << 8) | ((uint)q1[1][r2] << 16) | ((uint)q1[1][r3] << 24),
                (uint)q1[1][r4] | ((uint)q1[1][r5] << 8) | ((uint)q1[1][r6] << 16) | ((uint)q1[1][r7] << 24)
            );
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint4 c0 = hk0[(uint)idx_xy[0][nx0 + 2u] + zl];
        uint4 c1 = hk1[(uint)idx_xy[1][nx0 + 2u] + zl];

        // 8 iterations/warp, 2-col pipelined LDS.128 (4 x-cols/iter, low regs, zero latency stalls!)
        for (uint nx = nx0; nx < nx0 + 32u; nx += 4u) {
            uint w0_a = ((__local const uint *)idx_xy[0])[(nx >> 2)];
            uint w0_b = ((__local const uint *)idx_xy[0])[(nx >> 2) + 1u];
            uint w1_a = ((__local const uint *)idx_xy[1])[(nx >> 2)];
            uint w1_b = ((__local const uint *)idx_xy[1])[(nx >> 2) + 1u];

            // Pipeline pair (c=0, c=1): issue both LDS.128 pairs before ALU!
            uint4 n0a = hk0[((w0_a >> 24) & 255u) + zl];
            uint4 n1a = hk1[((w1_a >> 24) & 255u) + zl];
            uint4 n0b = hk0[(w0_b & 255u) + zl];
            uint4 n1b = hk1[(w1_b & 255u) + zl];

            uint s0_0 = c0.x + n0a.z + c1.x + n1a.z;
            uint s1_0 = c0.y + n0a.w + c1.y + n1a.w;
            uint f0_0 = s0_0 | (s0_0 >> 1);
            uint f1_0 = s1_0 | (s1_0 >> 1);

            uint s0_1 = n0a.x + n0b.z + n1a.x + n1b.z;
            uint s1_1 = n0a.y + n0b.w + n1a.y + n1b.w;
            uint f0_1 = s0_1 | (s0_1 >> 1);
            uint f1_1 = s1_1 | (s1_1 >> 1);

            if (((f0_0 & f1_0 & f0_1 & f1_1) & 0x40404040u) != 0x40404040u) {
                if (((f0_0 & f1_0) & 0x40404040u) != 0x40404040u) emit_swar8_hit(f0_0, f1_0, (nx + 0u) << 8, zl, &nq, surv_q);
                if (((f0_1 & f1_1) & 0x40404040u) != 0x40404040u) emit_swar8_hit(f0_1, f1_1, (nx + 1u) << 8, zl, &nq, surv_q);
            }

            // Pipeline pair (c=2, c=3): issue both LDS.128 pairs before ALU!
            uint4 n0c = hk0[((w0_b >> 8) & 255u) + zl];
            uint4 n1c = hk1[((w1_b >> 8) & 255u) + zl];
            uint4 n0d = hk0[((w0_b >> 16) & 255u) + zl];
            uint4 n1d = hk1[((w1_b >> 16) & 255u) + zl];

            uint s0_2 = n0b.x + n0c.z + n1b.x + n1c.z;
            uint s1_2 = n0b.y + n0c.w + n1b.y + n1c.w;
            uint f0_2 = s0_2 | (s0_2 >> 1);
            uint f1_2 = s1_2 | (s1_2 >> 1);

            uint s0_3 = n0c.x + n0d.z + n1c.x + n1d.z;
            uint s1_3 = n0c.y + n0d.w + n1c.y + n1d.w;
            uint f0_3 = s0_3 | (s0_3 >> 1);
            uint f1_3 = s1_3 | (s1_3 >> 1);

            if (((f0_2 & f1_2 & f0_3 & f1_3) & 0x40404040u) != 0x40404040u) {
                if (((f0_2 & f1_2) & 0x40404040u) != 0x40404040u) emit_swar8_hit(f0_2, f1_2, (nx + 2u) << 8, zl, &nq, surv_q);
                if (((f0_3 & f1_3) & 0x40404040u) != 0x40404040u) emit_swar8_hit(f0_3, f1_3, (nx + 3u) << 8, zl, &nq, surv_q);
            }
            c0 = n0d; c1 = n1d;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint raw_nq = (uint)nq;
        if (t == 0u && raw_nq > SCAN_Q_CAP) atomic_or(&overflow_flags[ovf_slot], 1u);
        uint n_check = min(raw_nq, (uint)SCAN_Q_CAP);
        for (uint i = t; i < n_check; i += 256u) {
            uint e = (uint)surv_q[i];
            uint x = e >> 8;
            uint z = e & 255u;
            uint i0_2 = idx_xy[0][x + 2u];
            uint i0_3 = idx_xy[0][x + 3u];
            uint i1_2 = idx_xy[1][x + 2u];
            uint i1_3 = idx_xy[1][x + 3u];
            float gate = pk0[(i0_2 + z) & 255u].x + pk0[(i0_3 + z) & 255u].y
                       + pk1[(i1_2 + z) & 255u].x + pk1[(i1_3 + z) & 255u].y;
            if (gate >= gate_thresh) {
                uint z0_1 = (uint)idx_xy[0][x + 1u] + z;
                uint z0_4 = (uint)idx_xy[0][x + 4u] + z;
                uint z1_1 = (uint)idx_xy[1][x + 1u] + z;
                uint z1_4 = (uint)idx_xy[1][x + 4u] + z;
                float s8 = gate;
                #pragma unroll
                for (uint dnz = 0u; dnz < 6u; dnz++) {
                    uint g01 = oct0.p[(z0_1 + dnz) & 255u] & 15u;
                    uint g04 = oct0.p[(z0_4 + dnz) & 255u] & 15u;
                    uint g11 = oct0.p[(z1_1 + dnz) & 255u] & 15u;
                    uint g14 = oct0.p[(z1_4 + dnz) & 255u] & 15u;
                    s8 += sk2[(0u * 6u + dnz) * 16u + g01].x
                        + sk2[(3u * 6u + dnz) * 16u + g04].x
                        + sk2[(0u * 6u + dnz) * 16u + g11].y
                        + sk2[(3u * 6u + dnz) * 16u + g14].y;
                }
                if (s8 > s8_thresh) {
                    uint hidx = atomic_inc(out_len);
                    if (hidx < max_hits) {
                        Hit0 h;
                        h.seed_idx = sidx;
                        h.packed_nx_nz = e;
                        h.score = s8;
                        out_hits[hidx] = h;
                    } else {
                        atomic_or(&overflow_flags[ovf_slot], 2u);
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 3 (A01) & Stage 5C (B01) — v2:
// - Reads oct0/oct1 directly from L1 cache during build_nodes_warp (removes 4.35 KB smem,
//   344 shared stores, and 1 full workgroup barrier per hit!)
// - Fits 5-6 blocks/SM on RTX 5080 (only 16.2 KB smem/block!)
// - X-face reuse + center-outward early exit at k=4 (center_128 < min_c128)
// - Parallel tree reduction instead of 32-step serial loop!
// -----------------------------------------------------------------------------
typedef struct {
    float o0[3][6][8];
    float o1[3][10][11];
} NodeTab;

inline void build_nodes_global(
    __local NodeTab *nodes,
    __global const ImprovedNoise *oc0,
    __global const ImprovedNoise *oc1,
    uint lane,
    int ix0_base, int iz0_base,
    int ix1_base, int iz1_base
) {
    bool is1 = lane < 20u;
    uint li = is1 ? lane : (lane - 20u);
    uint plane = li >> 1;
    uint z_first = (li & 1u) * (is1 ? 5u : 3u);
    __global const uchar *pp = is1 ? oc1->p : oc0->p;
    float yo = is1 ? oc1->yo : oc0->yo;
    int iy = (int)yo; // yo >= 0 always
    float dy0 = yo - (float)iy;
    float dy1 = dy0 - 1.0f;
    float wy = smoothstep_f(dy0);
    int izb = (is1 ? iz1_base : iz0_base) + (int)z_first;
    uint pl = (uint)pp[((is1 ? ix1_base : ix0_base) + (int)plane) & 255];
    uint pj0 = (uint)pp[(pl + (uint)iy) & 255u];
    uint pj1 = (uint)pp[(pl + (uint)(iy + 1)) & 255u];

    #pragma unroll
    for (uint q = 0u; q < 5u; q++) {
        if (is1 || q < 3u) {
            uint h0 = (uint)pp[(pj0 + (uint)(izb + (int)q)) & 255u] & 15u;
            uint h1 = (uint)pp[(pj1 + (uint)(izb + (int)q)) & 255u] & 15u;
            float gx = fma(wy, GRAD_X[h1] - GRAD_X[h0], GRAD_X[h0]);
            float by = fma(wy, dy1 * GRAD_Y[h1] - dy0 * GRAD_Y[h0], dy0 * GRAD_Y[h0]);
            float gz = fma(wy, GRAD_Z[h1] - GRAD_Z[h0], GRAD_Z[h0]);
            uint zidx = z_first + q;
            if (is1) {
                nodes->o1[0][plane][zidx] = gx;
                nodes->o1[1][plane][zidx] = by;
                nodes->o1[2][plane][zidx] = gz;
            } else {
                nodes->o0[0][plane][zidx] = gx;
                nodes->o0[1][plane][zidx] = by;
                nodes->o0[2][plane][zidx] = gz;
            }
        }
    }
}

inline void node_face_o0(__local const NodeTab *nodes, uint plane, uint zn, float fzr, float fz, float *g, float *b) {
    float gx0 = nodes->o0[0][plane][zn], gx1 = nodes->o0[0][plane][zn + 1u];
    float by0 = nodes->o0[1][plane][zn], by1 = nodes->o0[1][plane][zn + 1u];
    float gz0 = nodes->o0[2][plane][zn], gz1 = nodes->o0[2][plane][zn + 1u];
    *g = fma(fz, gx1 - gx0, gx0);
    float b0 = fma(fzr, gz0, by0);
    float b1 = fma(fzr - 1.0f, gz1, by1);
    *b = fma(fz, b1 - b0, b0);
}

inline void node_face_o1(__local const NodeTab *nodes, uint plane, uint zn, float fzr, float fz, float *g, float *b) {
    float gx0 = nodes->o1[0][plane][zn], gx1 = nodes->o1[0][plane][zn + 1u];
    float by0 = nodes->o1[1][plane][zn], by1 = nodes->o1[1][plane][zn + 1u];
    float gz0 = nodes->o1[2][plane][zn], gz1 = nodes->o1[2][plane][zn + 1u];
    *g = fma(fz, gx1 - gx0, gx0);
    float b0 = fma(fzr, gz0, by0);
    float b1 = fma(fzr - 1.0f, gz1, by1);
    *b = fma(fz, b1 - b0, b0);
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_01_ulb(
    __global uint *stats,
    uint in_slot,
    uint out_slot,
    uint ovf_slot,
    __global const Hit0 *hits,
    uint max_hits,
    __global const ImprovedNoise *octs_0,
    __global const ImprovedNoise *octs_1,
    float if0,
    float if1,
    float cell_0,
    uint min_c128,
    uint min_256,
    __global Hit0 *out_hits,
    uint max_out
) {
    __global uint *out_len = &stats[out_slot];
    __global uint *overflow_flags = &stats[8];
    __local NodeTab s_nodes[8];
    __local uint s_cnt[8][32];

    uint tid = get_local_id(0);
    uint w = tid >> 5;
    uint lane = tid & 31u;
    uint z_idx = lane >> 1;
    uint dir_pos = lane & 1u;

    uint hits_len = min(stats[in_slot], max_hits);
    uint num_blocks = get_num_groups(0);
    uint total_chunks = (hits_len + 7u) >> 3;

    float dx0_step = STEP_LB * if0;
    float dx1_step = STEP_LB * if1;

    for (uint chunk = get_group_id(0); chunk < total_chunks; chunk += num_blocks) {
        uint hi = (chunk << 3) + w;
        bool active = hi < hits_len;
        Hit0 h;
        h.seed_idx = 0u;
        h.packed_nx_nz = 0u;
        h.score = 0.0f;

        int ix0_base = 0, iz0_base = 0, ix1_base = 0, iz1_base = 0;
        float x0_start = 0.0f, x1_start = 0.0f;
        float fzr0 = 0.0f, fz0 = 0.0f, fzr1 = 0.0f, fz1 = 0.0f;
        uint zn0 = 0u, zn1 = 0u;

        if (active) {
            h = hits[hi];
            __global const ImprovedNoise *oct0 = &octs_0[h.seed_idx];
            __global const ImprovedNoise *oct1 = &octs_1[h.seed_idx];
            int nx_i = (int)(h.packed_nx_nz >> 8);
            int nz_i = (int)(h.packed_nx_nz & 255u);

            float xo0 = oct0->xo;
            float zo0 = oct0->zo;
            float cx = ((float)nx_i + 2.5f - xo0) * cell_0;
            float cz = ((float)nz_i + 2.5f - zo0) * cell_0;
            float wx0 = cx - 7.5f * STEP_LB;
            float wz0 = cz - 7.5f * STEP_LB;

            float x0_min = wx0 * if0 + xo0;
            float z0_min = wz0 * if0 + zo0;
            float x1_min = wx0 * if1 + oct1->xo;
            float z1_min = wz0 * if1 + oct1->zo;

            ix0_base = (int)floor(x0_min);
            iz0_base = (int)floor(z0_min);
            ix1_base = (int)floor(x1_min);
            iz1_base = (int)floor(z1_min);

            build_nodes_global(&s_nodes[w], oct0, oct1, lane, ix0_base, iz0_base, ix1_base, iz1_base);

            float z0c = z0_min + (float)z_idx * dx0_step;
            int iz0 = (int)floor(z0c);
            fzr0 = z0c - (float)iz0;
            fz0 = smoothstep_f(fzr0);
            zn0 = (uint)(iz0 - iz0_base);

            float z1c = z1_min + (float)z_idx * dx1_step;
            int iz1 = (int)floor(z1c);
            fzr1 = z1c - (float)iz1;
            fz1 = smoothstep_f(fzr1);
            zn1 = (uint)(iz1 - iz1_base);

            x0_start = x0_min;
            x1_start = x1_min;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint local_cnt = 0u;
        int cur_ix0 = 0x7FFFFFFF, cur_ix1 = 0x7FFFFFFF;
        float a_ga = 0.0f, a_ba = 0.0f, a_gb = 0.0f, a_bb = 0.0f;
        float b_ga = 0.0f, b_ba = 0.0f, b_gb = 0.0f, b_bb = 0.0f;

        if (active) {
            __local const NodeTab *nodes = &s_nodes[w];
            int step_dir = dir_pos ? 1 : -1;
            #pragma unroll
            for (uint k = 0u; k < 4u; k++) {
                uint ix_col = dir_pos ? (8u + k) : (7u - k);
                float x0c = x0_start + (float)ix_col * dx0_step;
                int ix0 = (int)floor(x0c);
                float fxr0 = x0c - (float)ix0;
                if (ix0 != cur_ix0) {
                    if (cur_ix0 != 0x7FFFFFFF && ix0 == cur_ix0 + step_dir) {
                        float gf, bf;
                        node_face_o0(nodes, (uint)(ix0 + (int)dir_pos - ix0_base), zn0, fzr0, fz0, &gf, &bf);
                        if (dir_pos) { a_ga = a_gb; a_ba = a_bb; a_gb = gf; a_bb = bf; }
                        else         { a_gb = a_ga; a_bb = a_ba; a_ga = gf; a_ba = bf; }
                    } else {
                        node_face_o0(nodes, (uint)(ix0 - ix0_base), zn0, fzr0, fz0, &a_ga, &a_ba);
                        node_face_o0(nodes, (uint)(ix0 + 1 - ix0_base), zn0, fzr0, fz0, &a_gb, &a_bb);
                    }
                    cur_ix0 = ix0;
                }
                float l0 = fma(fxr0, a_ga, a_ba);
                float r0 = fma(fxr0 - 1.0f, a_gb, a_bb);
                float n0 = fma(smoothstep_f(fxr0), r0 - l0, l0);

                float x1c = x1_start + (float)ix_col * dx1_step;
                int ix1 = (int)floor(x1c);
                float fxr1 = x1c - (float)ix1;
                if (ix1 != cur_ix1) {
                    if (cur_ix1 != 0x7FFFFFFF && ix1 == cur_ix1 + step_dir) {
                        float gf, bf;
                        node_face_o1(nodes, (uint)(ix1 + (int)dir_pos - ix1_base), zn1, fzr1, fz1, &gf, &bf);
                        if (dir_pos) { b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                        else         { b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
                    } else {
                        node_face_o1(nodes, (uint)(ix1 - ix1_base), zn1, fzr1, fz1, &b_ga, &b_ba);
                        node_face_o1(nodes, (uint)(ix1 + 1 - ix1_base), zn1, fzr1, fz1, &b_gb, &b_bb);
                    }
                    cur_ix1 = ix1;
                }
                float l1 = fma(fxr1, b_ga, b_ba);
                float r1 = fma(fxr1 - 1.0f, b_gb, b_bb);
                float n1 = fma(smoothstep_f(fxr1), r1 - l1, l1);

                local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;
            }
        }
        s_cnt[w][lane] = local_cnt;
        barrier(CLK_LOCAL_MEM_FENCE);

        // Parallel 4-way reduction for center-128 count (fast!)
        if (lane < 8u) {
            s_cnt[w][lane] += s_cnt[w][lane + 8u] + s_cnt[w][lane + 16u] + s_cnt[w][lane + 24u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint c128 = s_cnt[w][0] + s_cnt[w][1] + s_cnt[w][2] + s_cnt[w][3]
                  + s_cnt[w][4] + s_cnt[w][5] + s_cnt[w][6] + s_cnt[w][7];
        bool do_outer = active && (c128 >= min_c128);

        if (do_outer) {
            __local const NodeTab *nodes = &s_nodes[w];
            int step_dir = dir_pos ? 1 : -1;
            #pragma unroll
            for (uint k = 4u; k < 8u; k++) {
                uint ix_col = dir_pos ? (8u + k) : (7u - k);
                float x0c = x0_start + (float)ix_col * dx0_step;
                int ix0 = (int)floor(x0c);
                float fxr0 = x0c - (float)ix0;
                if (ix0 != cur_ix0) {
                    if (ix0 == cur_ix0 + step_dir) {
                        float gf, bf;
                        node_face_o0(nodes, (uint)(ix0 + (int)dir_pos - ix0_base), zn0, fzr0, fz0, &gf, &bf);
                        if (dir_pos) { a_ga = a_gb; a_ba = a_bb; a_gb = gf; a_bb = bf; }
                        else         { a_gb = a_ga; a_bb = a_ba; a_ga = gf; a_ba = bf; }
                    } else {
                        node_face_o0(nodes, (uint)(ix0 - ix0_base), zn0, fzr0, fz0, &a_ga, &a_ba);
                        node_face_o0(nodes, (uint)(ix0 + 1 - ix0_base), zn0, fzr0, fz0, &a_gb, &a_bb);
                    }
                    cur_ix0 = ix0;
                }
                float l0 = fma(fxr0, a_ga, a_ba);
                float r0 = fma(fxr0 - 1.0f, a_gb, a_bb);
                float n0 = fma(smoothstep_f(fxr0), r0 - l0, l0);

                float x1c = x1_start + (float)ix_col * dx1_step;
                int ix1 = (int)floor(x1c);
                float fxr1 = x1c - (float)ix1;
                if (ix1 != cur_ix1) {
                    if (ix1 == cur_ix1 + step_dir) {
                        float gf, bf;
                        node_face_o1(nodes, (uint)(ix1 + (int)dir_pos - ix1_base), zn1, fzr1, fz1, &gf, &bf);
                        if (dir_pos) { b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                        else         { b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
                    } else {
                        node_face_o1(nodes, (uint)(ix1 - ix1_base), zn1, fzr1, fz1, &b_ga, &b_ba);
                        node_face_o1(nodes, (uint)(ix1 + 1 - ix1_base), zn1, fzr1, fz1, &b_gb, &b_bb);
                    }
                    cur_ix1 = ix1;
                }
                float l1 = fma(fxr1, b_ga, b_ba);
                float r1 = fma(fxr1 - 1.0f, b_gb, b_bb);
                float n1 = fma(smoothstep_f(fxr1), r1 - l1, l1);

                local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;
            }
            s_cnt[w][lane] = local_cnt;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (do_outer && lane < 8u) {
            s_cnt[w][lane] += s_cnt[w][lane + 8u] + s_cnt[w][lane + 16u] + s_cnt[w][lane + 24u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (do_outer && lane == 0u) {
            uint total = s_cnt[w][0] + s_cnt[w][1] + s_cnt[w][2] + s_cnt[w][3]
                       + s_cnt[w][4] + s_cnt[w][5] + s_cnt[w][6] + s_cnt[w][7];
            if (total >= min_256) {
                uint oidx = atomic_inc(out_len);
                if (oidx < max_out) {
                    out_hits[oidx] = h;
                } else {
                    atomic_or(&overflow_flags[ovf_slot], 1u);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// -----------------------------------------------------------------------------
// Stage 4A: Lazily initialize octaves 2A, 3A, 4A ONLY for unique seeds passing A01.
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void init_a24_ulb(
    __global const ulong *seeds,
    __global const Hit0 *hits_a01,
    __global const uint *stats,
    uint max_hits,
    __global uint *a_init_flag,
    __global ImprovedNoise *out_2a,
    __global ImprovedNoise *out_3a,
    __global ImprovedNoise *out_4a
) {
    __local uchar sp[256][128];
    uint lane = get_local_id(0);
    uint len = min(stats[2], max_hits);
    uint gsz = get_global_size(0);

    for (uint hi = get_global_id(0); hi < len; hi += gsz) {
        uint sidx = hits_a01[hi].seed_idx;
        if (atomic_cmpxchg(&a_init_flag[sidx], 0u, 1u) != 0u) continue;

        ulong s = seeds[sidx] ^ XRSR_SILVER_RATIO;
        ulong l = mix64(s);
        ulong h = mix64(s + XRSR_GOLDEN_RATIO);
        ulong r1 = rol64(l + h, 17) + l;
        ulong hx = h ^ l;
        ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;
        ulong nr_lo = r1 ^ CONT_LB_LO;
        ulong nr_hi = r2 ^ CONT_LB_HI;
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;

        init_noise_smem(sp, lane, fa_lo ^ OCT2_LO, fa_hi ^ OCT2_HI, &out_2a[sidx]);
        init_noise_smem(sp, lane, fa_lo ^ OCT3_LO, fa_hi ^ OCT3_HI, &out_3a[sidx]);
        init_noise_smem(sp, lane, fa_lo ^ OCT4_LO, fa_hi ^ OCT4_HI, &out_4a[sidx]);
    }
}

inline float sample_y0_local(__local const ImprovedNoise *n, float x, float z, int iy, float fyr, float fy) {
    float xd = x + n->xo;
    float zd = z + n->zo;
    int ix = (int)floor(xd);
    int iz = (int)floor(zd);
    float fxr = xd - (float)ix;
    float fzr = zd - (float)iz;
    float fx = smoothstep_f(fxr);
    float fz = smoothstep_f(fzr);

    uint p0 = (uint)n->p[ix & 255];
    uint p1 = (uint)n->p[(ix + 1) & 255];
    uint p00 = (uint)n->p[(p0 + (uint)iy) & 255u];
    uint p01 = (uint)n->p[(p0 + (uint)(iy + 1)) & 255u];
    uint p10 = (uint)n->p[(p1 + (uint)iy) & 255u];
    uint p11 = (uint)n->p[(p1 + (uint)(iy + 1)) & 255u];

    uint h000 = (uint)n->p[(p00 + (uint)iz) & 255u] & 15u;
    uint h100 = (uint)n->p[(p10 + (uint)iz) & 255u] & 15u;
    uint h010 = (uint)n->p[(p01 + (uint)iz) & 255u] & 15u;
    uint h110 = (uint)n->p[(p11 + (uint)iz) & 255u] & 15u;
    uint h001 = (uint)n->p[(p00 + (uint)(iz + 1)) & 255u] & 15u;
    uint h101 = (uint)n->p[(p10 + (uint)(iz + 1)) & 255u] & 15u;
    uint h011 = (uint)n->p[(p01 + (uint)(iz + 1)) & 255u] & 15u;
    uint h111 = (uint)n->p[(p11 + (uint)(iz + 1)) & 255u] & 15u;

    float fx1 = fxr - 1.0f;
    float fy1 = fyr - 1.0f;
    float fz1 = fzr - 1.0f;

    float n000 = fxr * GRAD_X[h000] + fyr * GRAD_Y[h000] + fzr * GRAD_Z[h000];
    float n100 = fx1 * GRAD_X[h100] + fyr * GRAD_Y[h100] + fzr * GRAD_Z[h100];
    float n010 = fxr * GRAD_X[h010] + fy1 * GRAD_Y[h010] + fzr * GRAD_Z[h010];
    float n110 = fx1 * GRAD_X[h110] + fy1 * GRAD_Y[h110] + fzr * GRAD_Z[h110];
    float n001 = fxr * GRAD_X[h001] + fyr * GRAD_Y[h001] + fz1 * GRAD_Z[h001];
    float n101 = fx1 * GRAD_X[h101] + fyr * GRAD_Y[h101] + fz1 * GRAD_Z[h101];
    float n011 = fxr * GRAD_X[h011] + fy1 * GRAD_Y[h011] + fz1 * GRAD_Z[h011];
    float n111 = fx1 * GRAD_X[h111] + fy1 * GRAD_Y[h111] + fz1 * GRAD_Z[h111];

    float x00 = fma(fx, n100 - n000, n000);
    float x10 = fma(fx, n110 - n010, n010);
    float x01 = fma(fx, n101 - n001, n001);
    float x11 = fma(fx, n111 - n011, n011);
    float y0 = fma(fy, x10 - x00, x00);
    float y1 = fma(fy, x11 - x01, x01);
    return fma(fz, y1 - y0, y0);
}

inline void record_elite_a(
    uint sidx,
    uint cnt_a04,
    __global uint *a_pass_flag,
    __global uint *a_best_by_sidx,
    __global uint *out_elite_sidx,
    __global uint *out_elite_len,
    uint max_elite,
    __global uint *overflow_flags
) {
    atomic_max(&a_best_by_sidx[sidx], cnt_a04);
    if (atomic_cmpxchg(&a_pass_flag[sidx], 0u, 1u) == 0u) {
        uint eslot = atomic_inc(out_elite_len);
        if (eslot < max_elite) {
            out_elite_sidx[eslot] = sidx;
        } else {
            atomic_or(&overflow_flags[4], 1u);
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 4B: Full-A (octaves 0A..4A < -0.525) + 1-step centroid re-centering on GPU!
// Records `a_best_by_sidx[sidx] = max(A04)` lock-free for adaptive `A04 + B04 >= min_ab_sum` in Stage 5E!
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_a04_ulb(
    __global const Hit0 *hits_a01,
    __global uint *stats,
    uint max_hits,
    __global const ImprovedNoise *oct0a,
    __global const ImprovedNoise *oct1a,
    __global const ImprovedNoise *oct2a,
    __global const ImprovedNoise *oct3a,
    __global const ImprovedNoise *oct4a,
    uint min_a04,
    __global uint *a_pass_flag,
    __global uint *a_best_by_sidx,
    __global uint *out_elite_sidx,
    uint max_elite
) {
    __global uint *out_elite_len = &stats[3];
    __global uint *overflow_flags = &stats[8];
    __local ImprovedNoise s_oct[8][5];
    __local uint s_cnt[8][32];
    __local float s_wsum[8][32];
    __local float s_wx[8][32];
    __local float s_wz[8][32];
    __local uint s_recenter[8];
    __local float s_rcx[8];
    __local float s_rcz[8];

    uint tid = get_local_id(0);
    uint w = tid >> 5;
    uint lane = tid & 31u;
    uint z_idx = lane >> 1;
    uint x_start = (lane & 1u) * 8u;

    uint hits_len = min(stats[2], max_hits);
    uint num_blocks = get_num_groups(0);
    uint total_chunks = (hits_len + 7u) >> 3;

    for (uint chunk = get_group_id(0); chunk < total_chunks; chunk += num_blocks) {
        uint hi = (chunk << 3) + w;
        bool active = hi < hits_len;
        Hit0 h;
        h.seed_idx = 0u;
        h.packed_nx_nz = 0u;
        h.score = 0.0f;

        if (active) {
            h = hits_a01[hi];
            uint sidx = h.seed_idx;
            __global const uint *src[5] = {
                (__global const uint *)&oct0a[sidx],
                (__global const uint *)&oct1a[sidx],
                (__global const uint *)&oct2a[sidx],
                (__global const uint *)&oct3a[sidx],
                (__global const uint *)&oct4a[sidx]
            };
            for (uint o = 0u; o < 5u; o++) {
                __local uint *dst = (__local uint *)&s_oct[w][o];
                for (uint i = lane; i < 68u; i += 32u) {
                    dst[i] = src[o][i];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int iy[5];
        float fyr[5], fy[5];
        float cx = 0.0f, cz = 0.0f;
        if (active) {
            #pragma unroll
            for (uint o = 0u; o < 5u; o++) {
                float yo = s_oct[w][o].yo;
                iy[o] = (int)yo;
                fyr[o] = yo - (float)iy[o];
                fy[o] = smoothstep_f(fyr[o]);
            }
            int nx_i = (int)(h.packed_nx_nz >> 8);
            int nz_i = (int)(h.packed_nx_nz & 255u);
            cx = ((float)nx_i + 2.5f - s_oct[w][0].xo) * 2048.0f;
            cz = ((float)nz_i + 2.5f - s_oct[w][0].zo) * 2048.0f;

            float wz = cz + ((float)z_idx - 7.5f) * STEP_LB;
            float wx0 = cx + ((float)x_start - 7.5f) * STEP_LB;
            uint lcnt = 0u;
            float lw = 0.0f, lwx = 0.0f, lwz = 0.0f;
            for (uint k = 0u; k < 8u; k++) {
                float wx = wx0 + (float)k * STEP_LB;
                float v = sample_y0_local(&s_oct[w][0], wx * IFA0, wz * IFA0, iy[0], fyr[0], fy[0]) * VF0
                        + sample_y0_local(&s_oct[w][1], wx * IFA1, wz * IFA1, iy[1], fyr[1], fy[1]) * VF1
                        + sample_y0_local(&s_oct[w][2], wx * IFA2, wz * IFA2, iy[2], fyr[2], fy[2]) * VF2
                        + sample_y0_local(&s_oct[w][3], wx * IFA3, wz * IFA3, iy[3], fyr[3], fy[3]) * VF3
                        + sample_y0_local(&s_oct[w][4], wx * IFA4, wz * IFA4, iy[4], fyr[4], fy[4]) * VF4;
                if (v < -0.525f) {
                    lcnt++;
                    float wt = (-0.525f - v) + 0.05f;
                    lw += wt;
                    lwx += wt * wx;
                    lwz += wt * wz;
                }
            }
            s_cnt[w][lane] = lcnt;
            s_wsum[w][lane] = lw;
            s_wx[w][lane] = lwx;
            s_wz[w][lane] = lwz;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lane == 0u) {
            uint do_rc = 0u;
            if (active) {
                uint tot = 0u;
                float ws = 0.0f, sx = 0.0f, sz = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 32u; j++) {
                    tot += s_cnt[w][j];
                    ws += s_wsum[w][j];
                    sx += s_wx[w][j];
                    sz += s_wz[w][j];
                }
                if (tot >= min_a04) {
                    record_elite_a(h.seed_idx, tot, a_pass_flag, a_best_by_sidx, out_elite_sidx, out_elite_len, max_elite, overflow_flags);
                } else if (tot + 10u >= min_a04 && ws > 0.0f) {
                    float rcx = sx / ws;
                    float rcz = sz / ws;
                    if (fabs(rcx - cx) > STEP_LB * 1.2f || fabs(rcz - cz) > STEP_LB * 1.2f) {
                        do_rc = 1u;
                        s_rcx[w] = rcx;
                        s_rcz[w] = rcz;
                    }
                }
            }
            s_recenter[w] = do_rc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (s_recenter[w] != 0u) {
            float wz = s_rcz[w] + ((float)z_idx - 7.5f) * STEP_LB;
            float wx0 = s_rcx[w] + ((float)x_start - 7.5f) * STEP_LB;
            uint lcnt = 0u;
            for (uint k = 0u; k < 8u; k++) {
                float wx = wx0 + (float)k * STEP_LB;
                float v = sample_y0_local(&s_oct[w][0], wx * IFA0, wz * IFA0, iy[0], fyr[0], fy[0]) * VF0
                        + sample_y0_local(&s_oct[w][1], wx * IFA1, wz * IFA1, iy[1], fyr[1], fy[1]) * VF1
                        + sample_y0_local(&s_oct[w][2], wx * IFA2, wz * IFA2, iy[2], fyr[2], fy[2]) * VF2
                        + sample_y0_local(&s_oct[w][3], wx * IFA3, wz * IFA3, iy[3], fyr[3], fy[3]) * VF3
                        + sample_y0_local(&s_oct[w][4], wx * IFA4, wz * IFA4, iy[4], fyr[4], fy[4]) * VF4;
                if (v < -0.525f) lcnt++;
            }
            s_cnt[w][lane] = lcnt;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (s_recenter[w] != 0u && lane == 0u) {
            uint tot = 0u;
            #pragma unroll
            for (uint j = 0u; j < 32u; j++) tot += s_cnt[w][j];
            if (tot >= min_a04) {
                record_elite_a(h.seed_idx, tot, a_pass_flag, a_best_by_sidx, out_elite_sidx, out_elite_len, max_elite, overflow_flags);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// -----------------------------------------------------------------------------
// Stage 5A: Initialize 0B + 1B ONLY for unique seeds passing A04.
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void init_01b_ulb(
    __global const ulong *seeds,
    __global const uint *elite_a_sidx,
    __global const uint *stats,
    uint max_elite,
    __global ImprovedNoise *out_0b,
    __global ImprovedNoise *out_1b
) {
    __local uchar sp[256][128];
    uint lane = get_local_id(0);
    uint len = min(stats[3], max_elite);
    uint gsz = get_global_size(0);

    for (uint eslot = get_global_id(0); eslot < len; eslot += gsz) {
        uint sidx = elite_a_sidx[eslot];
        ulong fa_lo, fa_hi, fb_lo, fb_hi;
        seed_to_ab_forks(seeds[sidx], &fa_lo, &fa_hi, &fb_lo, &fb_hi);

        init_noise_smem(sp, lane, fb_lo ^ OCT0_LO, fb_hi ^ OCT0_HI, &out_0b[eslot]);
        init_noise_smem(sp, lane, fb_lo ^ OCT1_LO, fb_hi ^ OCT1_HI, &out_1b[eslot]);
    }
}

// -----------------------------------------------------------------------------
// Stage 5D: Lazily initialize 2B, 3B, 4B ONLY for unique eslots passing B01!
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void init_b24_ulb(
    __global const ulong *seeds,
    __global const uint *elite_a_sidx,
    __global const Hit0 *hits_b01,
    __global const uint *stats,
    uint max_hits,
    __global uint *b_init_flag,
    __global ImprovedNoise *out_2b,
    __global ImprovedNoise *out_3b,
    __global ImprovedNoise *out_4b
) {
    __local uchar sp[256][128];
    uint lane = get_local_id(0);
    uint len = min(stats[5], max_hits);
    uint gsz = get_global_size(0);

    for (uint hi = get_global_id(0); hi < len; hi += gsz) {
        uint eslot = hits_b01[hi].seed_idx;
        if (atomic_cmpxchg(&b_init_flag[eslot], 0u, 1u) != 0u) continue;

        uint sidx = elite_a_sidx[eslot];
        ulong fa_lo, fa_hi, fb_lo, fb_hi;
        seed_to_ab_forks(seeds[sidx], &fa_lo, &fa_hi, &fb_lo, &fb_hi);

        init_noise_smem(sp, lane, fb_lo ^ OCT2_LO, fb_hi ^ OCT2_HI, &out_2b[eslot]);
        init_noise_smem(sp, lane, fb_lo ^ OCT3_LO, fb_hi ^ OCT3_HI, &out_3b[eslot]);
        init_noise_smem(sp, lane, fb_lo ^ OCT4_LO, fb_hi ^ OCT4_HI, &out_4b[eslot]);
    }
}

// -----------------------------------------------------------------------------
// Stage 5E: Full-B (octaves 0B..4B < -0.525) + 1-step centroid re-centering +
// adaptive `elite_a_best[eslot] + b04 >= min_ab_sum` RIGHT ON GPU!
// Ships ONLY ~200-500 elite seeds/sec across PCIe to CPU CRT (< 0.5% CPU!).
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_b04_ulb(
    __global const ulong *seeds,
    __global const uint *elite_a_sidx,
    __global const uint *a_best_by_sidx,
    __global const Hit0 *hits_b01,
    __global uint *stats,
    uint max_hits,
    __global const ImprovedNoise *oct0b,
    __global const ImprovedNoise *oct1b,
    __global const ImprovedNoise *oct2b,
    __global const ImprovedNoise *oct3b,
    __global const ImprovedNoise *oct4b,
    uint min_b04,
    uint min_ab_sum,
    __global uint *b_pass_flag,
    __global ulong *out_pair_seeds,
    uint max_pairs
) {
    __global uint *out_pairs_len = &stats[6];
    __global uint *overflow_flags = &stats[8];
    __local ImprovedNoise s_oct[8][5];
    __local uint s_cnt[8][32];
    __local float s_wsum[8][32];
    __local float s_wx[8][32];
    __local float s_wz[8][32];
    __local uint s_recenter[8];
    __local float s_rcx[8];
    __local float s_rcz[8];

    uint tid = get_local_id(0);
    uint w = tid >> 5;
    uint lane = tid & 31u;
    uint z_idx = lane >> 1;
    uint x_start = (lane & 1u) * 8u;

    uint hits_len = min(stats[5], max_hits);
    uint num_blocks = get_num_groups(0);
    uint total_chunks = (hits_len + 7u) >> 3;
    float cell_b = 2048.0f / INPUT_FACTOR_B;

    for (uint chunk = get_group_id(0); chunk < total_chunks; chunk += num_blocks) {
        uint hi = (chunk << 3) + w;
        bool active = hi < hits_len;
        Hit0 h;
        h.seed_idx = 0u;
        h.packed_nx_nz = 0u;
        h.score = 0.0f;

        if (active) {
            h = hits_b01[hi];
            uint eslot = h.seed_idx;
            __global const uint *src[5] = {
                (__global const uint *)&oct0b[eslot],
                (__global const uint *)&oct1b[eslot],
                (__global const uint *)&oct2b[eslot],
                (__global const uint *)&oct3b[eslot],
                (__global const uint *)&oct4b[eslot]
            };
            for (uint o = 0u; o < 5u; o++) {
                __local uint *dst = (__local uint *)&s_oct[w][o];
                for (uint i = lane; i < 68u; i += 32u) {
                    dst[i] = src[o][i];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int iy[5];
        float fyr[5], fy[5];
        float cx = 0.0f, cz = 0.0f;
        uint need_b = min_b04;
        if (active) {
            uint a_best = a_best_by_sidx[elite_a_sidx[h.seed_idx]];
            // Allow 3-point slack for GPU->CPU exact centroid refinement
            uint sum_need = (a_best + 3u < min_ab_sum) ? (min_ab_sum - a_best - 3u) : 0u;
            need_b = max(min_b04, sum_need);

            #pragma unroll
            for (uint o = 0u; o < 5u; o++) {
                float yo = s_oct[w][o].yo;
                iy[o] = (int)yo;
                fyr[o] = yo - (float)iy[o];
                fy[o] = smoothstep_f(fyr[o]);
            }
            int nx_i = (int)(h.packed_nx_nz >> 8);
            int nz_i = (int)(h.packed_nx_nz & 255u);
            cx = ((float)nx_i + 2.5f - s_oct[w][0].xo) * cell_b;
            cz = ((float)nz_i + 2.5f - s_oct[w][0].zo) * cell_b;

            float wz = cz + ((float)z_idx - 7.5f) * STEP_LB;
            float wx0 = cx + ((float)x_start - 7.5f) * STEP_LB;
            uint lcnt = 0u;
            float lw = 0.0f, lwx = 0.0f, lwz = 0.0f;
            for (uint k = 0u; k < 8u; k++) {
                float wx = wx0 + (float)k * STEP_LB;
                float v = sample_y0_local(&s_oct[w][0], wx * IFB0, wz * IFB0, iy[0], fyr[0], fy[0]) * VF0
                        + sample_y0_local(&s_oct[w][1], wx * IFB1, wz * IFB1, iy[1], fyr[1], fy[1]) * VF1
                        + sample_y0_local(&s_oct[w][2], wx * IFB2, wz * IFB2, iy[2], fyr[2], fy[2]) * VF2
                        + sample_y0_local(&s_oct[w][3], wx * IFB3, wz * IFB3, iy[3], fyr[3], fy[3]) * VF3
                        + sample_y0_local(&s_oct[w][4], wx * IFB4, wz * IFB4, iy[4], fyr[4], fy[4]) * VF4;
                if (v < -0.525f) {
                    lcnt++;
                    float wt = (-0.525f - v) + 0.05f;
                    lw += wt;
                    lwx += wt * wx;
                    lwz += wt * wz;
                }
            }
            s_cnt[w][lane] = lcnt;
            s_wsum[w][lane] = lw;
            s_wx[w][lane] = lwx;
            s_wz[w][lane] = lwz;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lane == 0u) {
            uint do_rc = 0u;
            if (active) {
                uint tot = 0u;
                float ws = 0.0f, sx = 0.0f, sz = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 32u; j++) {
                    tot += s_cnt[w][j];
                    ws += s_wsum[w][j];
                    sx += s_wx[w][j];
                    sz += s_wz[w][j];
                }
                if (tot >= need_b) {
                    if (atomic_cmpxchg(&b_pass_flag[h.seed_idx], 0u, 1u) == 0u) {
                        uint oidx = atomic_inc(out_pairs_len);
                        if (oidx < max_pairs) {
                            out_pair_seeds[oidx] = seeds[elite_a_sidx[h.seed_idx]];
                        } else {
                            atomic_or(&overflow_flags[7], 1u);
                        }
                    }
                } else if (tot + 10u >= need_b && ws > 0.0f) {
                    float rcx = sx / ws;
                    float rcz = sz / ws;
                    if (fabs(rcx - cx) > STEP_LB * 1.2f || fabs(rcz - cz) > STEP_LB * 1.2f) {
                        do_rc = 1u;
                        s_rcx[w] = rcx;
                        s_rcz[w] = rcz;
                    }
                }
            }
            s_recenter[w] = do_rc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (s_recenter[w] != 0u) {
            float wz = s_rcz[w] + ((float)z_idx - 7.5f) * STEP_LB;
            float wx0 = s_rcx[w] + ((float)x_start - 7.5f) * STEP_LB;
            uint lcnt = 0u;
            for (uint k = 0u; k < 8u; k++) {
                float wx = wx0 + (float)k * STEP_LB;
                float v = sample_y0_local(&s_oct[w][0], wx * IFB0, wz * IFB0, iy[0], fyr[0], fy[0]) * VF0
                        + sample_y0_local(&s_oct[w][1], wx * IFB1, wz * IFB1, iy[1], fyr[1], fy[1]) * VF1
                        + sample_y0_local(&s_oct[w][2], wx * IFB2, wz * IFB2, iy[2], fyr[2], fy[2]) * VF2
                        + sample_y0_local(&s_oct[w][3], wx * IFB3, wz * IFB3, iy[3], fyr[3], fy[3]) * VF3
                        + sample_y0_local(&s_oct[w][4], wx * IFB4, wz * IFB4, iy[4], fyr[4], fy[4]) * VF4;
                if (v < -0.525f) lcnt++;
            }
            s_cnt[w][lane] = lcnt;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (s_recenter[w] != 0u && lane == 0u) {
            uint tot = 0u;
            #pragma unroll
            for (uint j = 0u; j < 32u; j++) tot += s_cnt[w][j];
            if (tot >= need_b) {
                if (atomic_cmpxchg(&b_pass_flag[h.seed_idx], 0u, 1u) == 0u) {
                    uint oidx = atomic_inc(out_pairs_len);
                    if (oidx < max_pairs) {
                        out_pair_seeds[oidx] = seeds[elite_a_sidx[h.seed_idx]];
                    } else {
                        atomic_or(&overflow_flags[7], 1u);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
