// Dedicated RTX/Blackwell OpenCL GPU Engine for Minecraft 1.18-26.3 Overworld Underground Lava Seas.
// Stage 0: 6-phase Neyman-Pearson inline-PTX + 8 KiB SMEM bit-LUT filter (cc0:cc1 = 2.6:1, cl0 @ -0.10, w_cc2=0).
// Stage 1: Zero-bank-conflict private-bank SMEM init of cave_cheese Oct 0A, 0B, 1A, 1B + cave_layer Oct 0A, 0B.
// Stage 2: Zero-barrier 256x256 Oct-0 vertex-monopole sieve (S2_MIN=5) + 4x4 Oct-1 monopole pre-score
//          + 32x32 tile dedup + top-192 exact 5x5 vertex-monopole peak refinement + 32-bin top-K.
// Stage 3: Mod-331 CRT pairing with hoisted Stack-A + cl0b-first 1-octave early exit + 4-cardinal gate
//          + lazy cc2 init + 16x16 @ 96b (1536x1536) bitboard flood-fill.

#define NSEED 64u
#define SURV_CAP 2048u

// MD5("minecraft:cave_cheese") = {0xb159093bc7baaa50, 0x53abc45424417c20}
#define CC_LO 0xb159093bc7baaa50UL
#define CC_HI 0x53abc45424417c20UL
#define CC_LO_LO 0xc7baaa50
#define CC_LO_HI 0xb159093b
#define CC_HI_LO 0x24417c20
#define CC_HI_HI 0x53abc454

// MD5("minecraft:cave_layer") = {0x4dfe67be2ef51a83, 0x5a4ae8c4423e7206}
#define CL_LO 0x4dfe67be2ef51a83UL
#define CL_HI 0x5a4ae8c4423e7206UL

// MD5("octave_-8"), MD5("octave_-7"), MD5("octave_-6")
#define OCT_M8_LO 0x0ef68ec68504005eUL
#define OCT_M8_HI 0x48b6bf93a2789640UL
#define OCT_M7_LO 0xf11268128982754fUL
#define OCT_M7_HI 0x257a1d670430b0aaUL
#define OCT_M6_LO 0xe51c98ce7d1de664UL
#define OCT_M6_HI 0x5f9478a733040c45UL

// Exact y = -56 phase targets (yo mod 1):
// cave_cheese y_scale = 2/3 -> y_cc = -56 * 2/3 = -37.333333333333336
// Oct 0 (-8, lac 1/256): target ya = 0.5 -> yo = 0.5 + 7/48 (76% of 512b basin-mean variance)
// Oct 1 (-7, lac 1/128): target ya = 0.5 -> yo = 0.5 + 7/24 (24% of 512b basin-mean variance)
// Oct 2 (-6, lac 1/64):  algebraically locked out of [0.4, 0.7) when Oct 0,1 ≈ 0.5 -> W_CC2 = 0!
#define TGT_CC0A 0.6458333333f
#define TGT_CC1A 0.7916666667f
#define TGT_CC2A 0.5833333333f
#define TGT_CC0B 0.6484768379f
#define TGT_CC1B 0.7969536757f
#define TGT_CC2B 0.5939073515f

// cave_layer y_scale = 8.0, lac = 1/256 -> y_clA = -1.75, y_clB = -1.7817220544
// Target ya(-56) = -0.10 -> ya(-48) = +0.15 (quiet at both lava depth y=-56 and open ceiling y=-48)
#define TGT_CL0A 0.6500000000f
#define TGT_CL0B 0.6817220544f

// Exact y coordinates in noise space at y = -56
#define Y_CC0A (-0.14583333333333334f)
#define Y_CC1A (-0.2916666666666667f)
#define Y_CC2A (-0.5833333333333334f)
#define Y_CC0B (-0.1484768378650554f)
#define Y_CC1B (-0.2969536757301108f)
#define Y_CC2B (-0.5939073514602216f)
#define Y_CL0A (-1.75f)
#define Y_CL0B (-1.7817220543806647f)

// Exact amplitudes:
// cave_cheese oct 0, 1, 2 each have weight (40/27) * (128/511) = 0.3710951656
// cave_layer oct 0 has weight 5/6 = 0.8333333333
#define CC_W012 0.3710951656f
#define CL_W0   0.8333333333f
#define F_B     1.0181268882175227f
#define INV_FB  0.9821958456973294f

#ifndef W_CC0
#define W_CC0 2.6f
#endif
#ifndef W_CC1
#define W_CC1 1.0f
#endif
#ifndef W_CC2
#define W_CC2 0.0f
#endif
#ifndef W_CL
#define W_CL 0.5f
#endif
#ifndef CRT_RAD
#define CRT_RAD 1
#endif
#ifndef CORE_Q_FRACTION
#define CORE_Q_FRACTION 0.0f
#endif
#ifndef S2_MIN
#define S2_MIN 5
#endif
#ifndef REF_CAP
#define REF_CAP 192u
#endif

// Asymmetric caps maximize recall for unbalanced mega-pairs (e.g. rank #0 Stack B x rank #80 Stack A)
// while keeping max CRT pairs compact (20 * 112 * 2 = 4480).
#define HI_CAP 20u
#define LO_CAP 112u
#define PRE_CAP 256u
#define EVAL_CAP 8u

#define STR1(x) #x
#define STR(x) STR1(x)

typedef struct __attribute__((aligned(8))) {
    ulong seed;
    int block_x;
    int block_z;
    float gpu_vol;    // Estimated 3D volume (blocks) from 16x16 @ 96b bitboard flood-fill
    float gpu_span;   // Estimated Euclidean diameter (blocks)
    float gpu_sq;     // Estimated >=75%-lava square side (blocks)
    float ab01_score; // Joint A01+B01 core score
    uint pad;
} GpuLavaHit;

inline float circ_err(float yo, float tgt) {
    float d = fabs(yo - tgt);
    return fmin(d, 1.0f - d);
}

// Inline PTX Stage-0 Xoroshiro128++ fork for cave_cheese -> 8 KiB SMEM 64x32x32 bit-LUT index.
inline void lava_lut_idx_ptx(
    uint lc_lo, uint lc_hi,
    uint h_lo, uint h_hi,
    uint *out_byte_off,
    uint *out_bidx
) {
    uint boff, bidx;
    asm(
        "{\n\t"
        "  .reg .u32 t0, t1, r0, r1, r1_lo, r1_hi, hx_lo, hx_hi;\n\t"
        "  .reg .u32 s0, s1, l2_lo, l2_hi, h2_lo, h2_hi, r2_lo, r2_hi;\n\t"
        "  .reg .u32 nl_lo, nl_hi, nh_lo, nh_hi, fal_lo, fal_hi;\n\t"
        "  .reg .u32 fah_lo, fah_hi, l_hi;\n\t"
        "  add.cc.u32     t0, %2, %4;\n\t"
        "  addc.u32       t1, %3, %5;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     r1_lo, r0, %2;\n\t"
        "  addc.u32       r1_hi, r1, %3;\n\t"
        "  xor.b32        hx_lo, %4, %2;\n\t"
        "  xor.b32        hx_hi, %5, %3;\n\t"
        "  shf.l.wrap.b32 t0, %2, %3, 17;\n\t"
        "  shf.l.wrap.b32 t1, %3, %2, 17;\n\t"
        "  shl.b32        s0, hx_lo, 21;\n\t"
        "  shf.l.wrap.b32 s1, hx_lo, hx_hi, 21;\n\t"
        "  lop3.b32       l2_lo, t0, hx_lo, s0, 0x96;\n\t"
        "  lop3.b32       l2_hi, t1, hx_hi, s1, 0x96;\n\t"
        "  shf.l.wrap.b32 h2_lo, hx_hi, hx_lo, 28;\n\t"
        "  shf.l.wrap.b32 h2_hi, hx_lo, hx_hi, 28;\n\t"
        "  add.cc.u32     t0, l2_lo, h2_lo;\n\t"
        "  addc.u32       t1, l2_hi, h2_hi;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     r2_lo, r0, l2_lo;\n\t"
        "  addc.u32       r2_hi, r1, l2_hi;\n\t"
        "  xor.b32        nl_lo, r1_lo, " STR(CC_LO_LO) ";\n\t"
        "  xor.b32        nl_hi, r1_hi, " STR(CC_LO_HI) ";\n\t"
        "  xor.b32        nh_lo, r2_lo, " STR(CC_HI_LO) ";\n\t"
        "  xor.b32        nh_hi, r2_hi, " STR(CC_HI_HI) ";\n\t"
        "  add.cc.u32     t0, nl_lo, nh_lo;\n\t"
        "  addc.u32       t1, nl_hi, nh_hi;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     fal_lo, r0, nl_lo;\n\t"
        "  addc.u32       fal_hi, r1, nl_hi;\n\t"
        "  xor.b32        hx_lo, nh_lo, nl_lo;\n\t"
        "  xor.b32        hx_hi, nh_hi, nl_hi;\n\t"
        "  shf.l.wrap.b32 t0, nl_lo, nl_hi, 17;\n\t"
        "  shf.l.wrap.b32 t1, nl_hi, nl_lo, 17;\n\t"
        "  shl.b32        s0, hx_lo, 21;\n\t"
        "  shf.l.wrap.b32 s1, hx_lo, hx_hi, 21;\n\t"
        "  lop3.b32       l2_lo, t0, hx_lo, s0, 0x96;\n\t"
        "  lop3.b32       l2_hi, t1, hx_hi, s1, 0x96;\n\t"
        "  shf.l.wrap.b32 h2_lo, hx_hi, hx_lo, 28;\n\t"
        "  shf.l.wrap.b32 h2_hi, hx_lo, hx_hi, 28;\n\t"
        "  add.cc.u32     t0, l2_lo, h2_lo;\n\t"
        "  addc.u32       t1, l2_hi, h2_hi;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     fah_lo, r0, l2_lo;\n\t"
        "  addc.u32       fah_hi, r1, l2_hi;\n\t"
        "  xor.b32        hx_lo, fah_lo, fal_lo;\n\t"
        "  xor.b32        hx_hi, fah_hi, fal_hi;\n\t"
        "  shf.l.wrap.b32 t0, fal_hi, fal_lo, 17;\n\t"
        "  shf.l.wrap.b32 t1, hx_lo, hx_hi, 21;\n\t"
        "  lop3.b32       l_hi, t0, hx_hi, t1, 0x96;\n\t"
        "  shr.u32        t0, l_hi, 11;\n\t"
        "  and.b32        t1, l_hi, 0x7c;\n\t"
        "  lop3.b32       %0, t0, 0x1f80, t1, 0xea;\n\t"
        "  shr.u32        %1, hx_lo, 6;\n\t"
        "}\n\t"
        : "=r"(boff), "=r"(bidx)
        : "r"(lc_lo), "r"(lc_hi), "r"(h_lo), "r"(h_hi)
    );
    *out_byte_off = boff;
    *out_bidx = bidx;
}

inline void eval_lava_q_exact(
    ulong ss,
    float q_max,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
    ulong h2s_lo, ulong h2s_hi,
    __global uint *overflow_flags
) {
    ulong seed = ss ^ XRSR_SILVER_RATIO;
    ulong lc = mix64(ss);
    ulong h = mix64(ss + XRSR_GOLDEN_RATIO);
    ulong r1 = rol64(lc + h, 17) + lc;
    ulong hx = h ^ lc;
    ulong l2 = rol64(lc, 49) ^ hx ^ (hx << 21);
    ulong h2 = rol64(hx, 28);
    ulong r2 = rol64(l2 + h2, 17) + l2;

    // 1. cave_cheese Stack A (oct -8, -7)
    ulong nr_lo = r1 ^ CC_LO;
    ulong nr_hi = r2 ^ CC_HI;
    ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fas_hi = xrsr_next(&nr_lo, &nr_hi);
    xrsr_advance(&fas_lo, &fas_hi);

    float d0a = circ_err(yo_mod1_direct(fas_lo, fas_hi, h0s_lo, h0s_hi), TGT_CC0A);
    float d1a = circ_err(yo_mod1_direct(fas_lo, fas_hi, h1s_lo, h1s_hi), TGT_CC1A);
    float q = (float)W_CC0 * d0a * d0a + (float)W_CC1 * d1a * d1a;
    if (q >= q_max) return;

    // 2. cave_cheese Stack B (oct -8, -7)
    ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
    xrsr_advance(&fbs_lo, &fbs_hi);

    float d0b = circ_err(yo_mod1_direct(fbs_lo, fbs_hi, h0s_lo, h0s_hi), TGT_CC0B);
    q = fma((float)W_CC0, d0b * d0b, q);
    if (q >= q_max) return;
    float d1b = circ_err(yo_mod1_direct(fbs_lo, fbs_hi, h1s_lo, h1s_hi), TGT_CC1B);
    q = fma((float)W_CC1, d1b * d1b, q);
    if (q >= q_max) return;

    // Optional core-phase bypass (for recall preset); 0.0 in Neyman-Pearson default.
    if (q >= q_max * (float)CORE_Q_FRACTION) {
        if ((float)W_CC2 > 0.0f) {
            float d2a = circ_err(yo_mod1_direct(fas_lo, fas_hi, h2s_lo, h2s_hi), TGT_CC2A);
            q = fma((float)W_CC2, d2a * d2a, q);
            float d2b = circ_err(yo_mod1_direct(fbs_lo, fbs_hi, h2s_lo, h2s_hi), TGT_CC2B);
            q = fma((float)W_CC2, d2b * d2b, q);
            if (q >= q_max) return;
        }
        if ((float)W_CL > 0.0f) {
            // 3. cave_layer Stack A & B (oct -8), targeting ya(-56) = -0.10 -> ya(-48) = +0.15
            ulong cl_lo = r1 ^ CL_LO;
            ulong cl_hi = r2 ^ CL_HI;
            ulong clas_lo = xrsr_next(&cl_lo, &cl_hi);
            ulong clas_hi = xrsr_next(&cl_lo, &cl_hi);
            xrsr_advance(&clas_lo, &clas_hi);
            float dcla = circ_err(yo_mod1_direct(clas_lo, clas_hi, h0s_lo, h0s_hi), TGT_CL0A);
            q = fma((float)W_CL, dcla * dcla, q);
            if (q >= q_max) return;

            ulong clbs_lo = xrsr_next(&cl_lo, &cl_hi);
            ulong clbs_hi = rol64(cl_lo + cl_hi, 17) + cl_lo;
            xrsr_advance(&clbs_lo, &clbs_hi);
            float dclb = circ_err(yo_mod1_direct(clbs_lo, clbs_hi, h0s_lo, h0s_hi), TGT_CL0B);
            q = fma((float)W_CL, dclb * dclb, q);
        }
    }
    if (q < q_max) {
        uint idx = atomic_inc(out_len);
        if (idx < max_out) {
            out_seeds[idx] = seed;
        } else {
            atomic_or(&overflow_flags[0], 1u);
        }
    }
}

// Kernel 1: Stage-0 Neyman-Pearson 6-phase filter (~200 B raw seeds/s on RTX 5080).
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lava_filter_q(
    ulong s0,
    float q_max,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
    ulong h2s_lo, ulong h2s_hi,
    __global const uint *g_lut,
    ulong k_mix1, ulong k_mix2,
    __global uint *overflow_flags
) {
    __local uint lut[2048];
    __local ushort surv[SURV_CAP];
    __local volatile uint nsurv;
    uint tid = get_local_id(0);
    if (tid == 0u) nsurv = 0u;
    for (uint i = tid; i < 2048u; i += 256u) {
        lut[i] = g_lut[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *lut_b = (const __local uchar *)lut;
    ulong s = s0 + (ulong)get_global_id(0) * (ulong)NSEED * XRSR_GOLDEN_RATIO;
    uint2 m1 = as_uint2(k_mix1);
    uint2 m2 = as_uint2(k_mix2);
    uint2 su = as_uint2(s);
    uint l0_lo, l0_hi, l1_lo, l1_hi;
    mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);

    ulong gbase = (ulong)get_group_id(0) * 256UL;
    #pragma unroll 1
    for (uint hi_blk = 0u; hi_blk < 2u; hi_blk++) {
        uint lm = 0u;
        #pragma unroll 1
        for (uint g = 0u; g < 8u; g++) {
            uint boff, bi0, bi1, bi2, bi3;
            uint w0, w1, w2, w3;

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l1_lo, &l1_hi);
            lava_lut_idx_ptx(l0_lo, l0_hi, l1_lo, l1_hi, &boff, &bi0);
            w0 = *(const __local uint *)(lut_b + boff);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);
            lava_lut_idx_ptx(l1_lo, l1_hi, l0_lo, l0_hi, &boff, &bi1);
            w1 = *(const __local uint *)(lut_b + boff);
            lm = lut_shift_in_ptx(lm, w0, bi0);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l1_lo, &l1_hi);
            lava_lut_idx_ptx(l0_lo, l0_hi, l1_lo, l1_hi, &boff, &bi2);
            w2 = *(const __local uint *)(lut_b + boff);
            lm = lut_shift_in_ptx(lm, w1, bi1);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);
            lava_lut_idx_ptx(l1_lo, l1_hi, l0_lo, l0_hi, &boff, &bi3);
            w3 = *(const __local uint *)(lut_b + boff);
            lm = lut_shift_in_ptx(lm, w2, bi2);
            lm = lut_shift_in_ptx(lm, w3, bi3);
        }
        if (lm != 0u) {
            uint pos = atomic_add(&nsurv, popcount(lm));
            uint base_k = (tid << 6) | (hi_blk << 5);
            while (lm != 0u) {
                uint k = ctz(lm);
                lm &= lm - 1u;
                if (pos < SURV_CAP) {
                    surv[pos] = (ushort)(base_k | k);
                } else {
                    ulong ss = s0 + ((gbase + (ulong)tid) * (ulong)NSEED + (ulong)((hi_blk << 5) | k)) * XRSR_GOLDEN_RATIO;
                    eval_lava_q_exact(ss, q_max, out_seeds, out_len, max_out,
                                      h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
                }
                pos++;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint n = min((uint)nsurv, (uint)SURV_CAP);
    for (uint i = tid; i < n; i += 256u) {
        uint e = (uint)surv[i];
        ulong ss = s0 + ((gbase + (ulong)(e >> 6)) * (ulong)NSEED + (ulong)(e & 63u)) * XRSR_GOLDEN_RATIO;
        eval_lava_q_exact(ss, q_max, out_seeds, out_len, max_out,
                          h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
    }
}

// Kernel 2: Initialize cave_cheese Oct 0A, 0B, 1A, 1B + cave_layer Oct 0A, 0B in zero-bank-conflict SMEM.
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void lava_init_01(
    __global const ulong *seeds,
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global ImprovedNoise *out_0a,
    __global ImprovedNoise *out_0b,
    __global ImprovedNoise *out_1a,
    __global ImprovedNoise *out_1b,
    __global ImprovedNoise *out_cla,
    __global ImprovedNoise *out_clb
) {
    __local uint sp[64][32];
    uint lane = get_local_id(0);
    uint idx = get_global_id(0);
    uint len = min(*seeds_len_ptr, max_seeds);
    if (idx >= len) return;

    ulong s = seeds[idx] ^ XRSR_SILVER_RATIO;
    ulong l = mix64(s);
    ulong h = mix64(s + XRSR_GOLDEN_RATIO);
    ulong r1 = rol64(l + h, 17) + l;
    ulong hx = h ^ l;
    ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
    ulong h2 = rol64(hx, 28);
    ulong r2 = rol64(l2 + h2, 17) + l2;

    ulong nr_lo = r1 ^ CC_LO;
    ulong nr_hi = r2 ^ CC_HI;
    ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fa_hi = xrsr_next(&nr_lo, &nr_hi);
    ulong fb_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fb_hi = xrsr_next(&nr_lo, &nr_hi);

    init_noise_smem(sp, lane, fa_lo ^ OCT_M8_LO, fa_hi ^ OCT_M8_HI, &out_0a[idx]);
    init_noise_smem(sp, lane, fb_lo ^ OCT_M8_LO, fb_hi ^ OCT_M8_HI, &out_0b[idx]);
    init_noise_smem(sp, lane, fa_lo ^ OCT_M7_LO, fa_hi ^ OCT_M7_HI, &out_1a[idx]);
    init_noise_smem(sp, lane, fb_lo ^ OCT_M7_LO, fb_hi ^ OCT_M7_HI, &out_1b[idx]);

    ulong cl_lo = r1 ^ CL_LO;
    ulong cl_hi = r2 ^ CL_HI;
    ulong cla_lo = xrsr_next(&cl_lo, &cl_hi);
    ulong cla_hi = xrsr_next(&cl_lo, &cl_hi);
    ulong clb_lo = xrsr_next(&cl_lo, &cl_hi);
    ulong clb_hi = xrsr_next(&cl_lo, &cl_hi);
    init_noise_smem(sp, lane, cla_lo ^ OCT_M8_LO, cla_hi ^ OCT_M8_HI, &out_cla[idx]);
    init_noise_smem(sp, lane, clb_lo ^ OCT_M8_LO, clb_hi ^ OCT_M8_HI, &out_clb[idx]);
}

__constant signed char GY16_I8[16] = { 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1 };

inline int center_mod_331_i(int m) {
    int r = m % 331;
    if (r < 0) r += 331;
    return (r > 165) ? (r - 331) : r;
}

inline float eval_p_smem_y(__local const ImprovedNoise *n, float x, int iy, float fy_r, float fy, float z) {
    int ix = (int)floor(x);
    int iz = (int)floor(z);
    float fx_r = x - (float)ix;
    float fz_r = z - (float)iz;
    float fx = smoothstep_f(fx_r);
    float fz = smoothstep_f(fz_r);

    uchar p0 = n->p[ix & 255];
    uchar p1 = n->p[(ix + 1) & 255];
    uchar p00 = n->p[(p0 + iy) & 255];
    uchar p01 = n->p[(p0 + iy + 1) & 255];
    uchar p10 = n->p[(p1 + iy) & 255];
    uchar p11 = n->p[(p1 + iy + 1) & 255];

    float n000 = grad_dot_xor(n->p[(p00 + iz) & 255],     fx_r,        fy_r,        fz_r);
    float n100 = grad_dot_xor(n->p[(p10 + iz) & 255],     fx_r - 1.0f, fy_r,        fz_r);
    float n010 = grad_dot_xor(n->p[(p01 + iz) & 255],     fx_r,        fy_r - 1.0f, fz_r);
    float n110 = grad_dot_xor(n->p[(p11 + iz) & 255],     fx_r - 1.0f, fy_r - 1.0f, fz_r);
    float n001 = grad_dot_xor(n->p[(p00 + iz + 1) & 255], fx_r,        fy_r,        fz_r - 1.0f);
    float n101 = grad_dot_xor(n->p[(p10 + iz + 1) & 255], fx_r - 1.0f, fy_r,        fz_r - 1.0f);
    float n011 = grad_dot_xor(n->p[(p01 + iz + 1) & 255], fx_r,        fy_r - 1.0f, fz_r - 1.0f);
    float n111 = grad_dot_xor(n->p[(p11 + iz + 1) & 255], fx_r - 1.0f, fy_r - 1.0f, fz_r - 1.0f);

    float x00 = fma(fx, n100 - n000, n000);
    float x10 = fma(fx, n110 - n010, n010);
    float x01 = fma(fx, n101 - n001, n001);
    float x11 = fma(fx, n111 - n011, n011);
    float y0 = fma(fy, x10 - x00, x00);
    float y1 = fma(fy, x11 - x01, x01);
    return fma(fz, y1 - y0, y0);
}

inline void init_noise_local(__local ImprovedNoise *dst, ulong lo, ulong hi) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    dst->xo = xrsr_next_float(&lo, &hi) * 256.0f;
    dst->yo = xrsr_next_float(&lo, &hi) * 256.0f;
    dst->zo = xrsr_next_float(&lo, &hi) * 256.0f;
    dst->pad = 0.0f;
    for (uint i = 0u; i < 256u; i++) dst->p[i] = (uchar)i;
    for (uint i = 0u; i < 255u; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        if (j == 0u) continue;
        uchar t = dst->p[i];
        dst->p[i] = dst->p[i + j];
        dst->p[i + j] = t;
    }
}

typedef struct {
    ImprovedNoise n0;
    ImprovedNoise n1;
    signed char gy0[512];  // duplicated gy(p0[k]) for branchless wrap-around
    signed char gy1[512];  // duplicated gy(p1[k]) for exact Oct-1 vertex monopoles
    uint tiles[1024];      // 32x32 tiles of 8x8 Oct-0 cells (2048x2048 blocks)
    uint top_cand[256];    // top <= REF_CAP rough tiles to refine exactly
    volatile uint hist[32];
    volatile uint n_cand;
} LavaScanScratch; // ~6.8 KiB SMEM!

typedef struct {
    ImprovedNoise cc0a, cc0b, cc1a, cc1b;
    ImprovedNoise cc2a, cc2b, cl0a, cl0b; // 8 * 272 B = 2.18 KiB
    int pre_x[PRE_CAP];
    int pre_z[PRE_CAP];
    float pre_s[PRE_CAP];
    int ev_x[EVAL_CAP];
    int ev_z[EVAL_CAP];
    float ev_s[EVAL_CAP];
    float cell_depth[256];
    volatile uint lava_rows[16];
    volatile uint n_pre;
    uint n_ev;
} LavaCrtScratch; // ~4.5 KiB total!

typedef union {
    LavaScanScratch scan;
    LavaCrtScratch crt;
} LavaSharedWork;

// Zero-bias 32-bin histogram top-K selection over tiles (packed: (q << 18) | (jx << 9) | jz).
inline void lava_finalize_tiles(
    uint tid,
    __local const uint *tiles,
    uint hi_q,
    uint lo_q,
    __local volatile uint *hist,
    __local uint *out_hi, __local volatile uint *n_hi,
    __local uint *out_lo, __local volatile uint *n_lo,
    __local uchar *lo_in_hi, __local uchar *hi_in_lo
) {
    if (tid < 32u) hist[tid] = 0u;
    if (tid == 0u) { *n_hi = 0u; *n_lo = 0u; }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint tv[4], tq[4], tb[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint v = tiles[tid + k * 256u];
        uint q = v >> 18;
        tv[k] = v;
        tq[k] = q;
        if (q >= lo_q) {
            uint b = min((q - lo_q) >> 7, 31u);
            tb[k] = b;
            atomic_inc(&hist[b]);
        } else {
            tb[k] = 255u;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0u) {
        uint acc = 0u;
        uint b_hi = 0u, b_lo = 0u;
        bool got_hi = false, got_lo = false;
        for (int b = 31; b >= 0; b--) {
            acc += hist[b];
            if (!got_hi && acc >= HI_CAP) { b_hi = (uint)b; got_hi = true; }
            if (!got_lo && acc >= LO_CAP) { b_lo = (uint)b; got_lo = true; }
        }
        hist[0] = b_hi;
        hist[1] = b_lo;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint b_hi = hist[0];
    uint b_lo = hist[1];

    uint mh[2] = { 0u, 0u }, ml[2] = { 0u, 0u };
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint b = tb[k];
        if (b == 255u) continue;
        bool hi = tq[k] >= hi_q;
        if (hi && b > b_hi) mh[0] |= 1u << k;
        if (hi && b == b_hi) mh[1] |= 1u << k;
        if (b > b_lo) ml[0] |= 1u << k;
        if (b == b_lo) ml[1] |= 1u << k;
    }
    uint2 tot;
    uint2 off = wg_scan_excl_256(
        (uint2)(popcount(mh[0]) | (popcount(ml[0]) << 16), popcount(mh[1]) | (popcount(ml[1]) << 16)),
        tid, &hist[8], &tot
    );
    int hi_idx[4] = { -1, -1, -1, -1 }, lo_idx[4] = { -1, -1, -1, -1 };
    uint oh[2] = { off.x & 0xFFFFu, (tot.x & 0xFFFFu) + (off.y & 0xFFFFu) };
    uint ol[2] = { off.x >> 16, (tot.x >> 16) + (off.y >> 16) };
    #pragma unroll
    for (uint pass = 0u; pass < 2u; pass++) {
        #pragma unroll
        for (uint k = 0u; k < 4u; k++) {
            if ((mh[pass] >> k) & 1u) {
                if (oh[pass] < HI_CAP) { out_hi[oh[pass]] = tv[k]; hi_idx[k] = (int)oh[pass]; }
                oh[pass]++;
            }
            if ((ml[pass] >> k) & 1u) {
                if (ol[pass] < LO_CAP) { out_lo[ol[pass]] = tv[k]; lo_idx[k] = (int)ol[pass]; }
                ol[pass]++;
            }
        }
    }
    if (tid == 0u) {
        *n_hi = min((tot.x & 0xFFFFu) + (tot.y & 0xFFFFu), (uint)HI_CAP);
        *n_lo = min((tot.x >> 16) + (tot.y >> 16), (uint)LO_CAP);
    }
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        if (lo_idx[k] >= 0) lo_in_hi[lo_idx[k]] = (uchar)(hi_idx[k] >= 0);
        if (hi_idx[k] >= 0) hi_in_lo[hi_idx[k]] = (uchar)(lo_idx[k] >= 0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Exact 5x5 peak refinement on one surviving tile:
// Oct-1 evaluated at exact integer lattice vertices (zero gx/gz dipole noise, 2 byte lookups!).
// Oct-0 evaluated continuously at matching coordinates. Center-biased 3x3 snap keeps broad basins centered.
inline uint refine_tile_fast(
    __local const ImprovedNoise *n0,
    __local const ImprovedNoise *n1,
    __local const signed char *gy1,
    int iy0, float fy0, float v0,
    int iy1, float w1_neg, float w1_pos,
    uint pk
) {
    int jx0 = (int)((pk >> 9) & 511u);
    int jz0 = (int)(pk & 511u);
    float xo0 = n0->xo, zo0 = n0->zo;
    float xo1 = n1->xo, zo1 = n1->zo;

    float g[5][5];
    #pragma unroll
    for (int dx = -2; dx <= 2; dx++) {
        int ix1 = (jx0 + dx) & 255;
        uint b0 = (n1->p[ix1] + (uint)iy1) & 255u;
        uint c0 = n1->p[b0], c1 = n1->p[(b0 + 1u) & 255u];
        float x0 = 0.5f * ((float)(jx0 + dx) - xo1) + xo0;
        #pragma unroll
        for (int dz = -2; dz <= 2; dz++) {
            uint iz1 = (uint)(jz0 + dz) & 255u;
            float mp1 = w1_pos * (float)gy1[c1 + iz1] - w1_neg * (float)gy1[c0 + iz1];
            float z0 = 0.5f * ((float)(jz0 + dz) - zo1) + zo0;
            g[dx + 2][dz + 2] = mp1 - eval_p_smem_y(n0, x0, iy0, fy0, v0, z0);
        }
    }
    float best_rank = -1e9f, best_s = 0.0f;
    int box = 0, boz = 0;
    #pragma unroll
    for (int ox = 0; ox < 3; ox++) {
        #pragma unroll
        for (int oz = 0; oz < 3; oz++) {
            float s = g[ox][oz]     + g[ox][oz + 1]     + g[ox][oz + 2]
                    + g[ox + 1][oz] + g[ox + 1][oz + 1] + g[ox + 1][oz + 2]
                    + g[ox + 2][oz] + g[ox + 2][oz + 1] + g[ox + 2][oz + 2];
            float rank = s + ((ox == 1 && oz == 1) ? 0.14f : 0.0f);
            if (rank > best_rank) { best_rank = rank; best_s = s; box = ox - 1; boz = oz - 1; }
        }
    }
    float sc = best_s * (1.0f / 9.0f);
    uint jx_out = (uint)(jx0 + box) & 511u;
    uint jz_out = (uint)(jz0 + boz) & 511u;
    uint q = (sc > 0.0f) ? (uint)fmin(sc * 8191.0f, 16383.0f) : 0u;
    return (q << 18) | (jx_out << 9) | jz_out;
}

// Sparse 256x256 Oct-0 monopole sieve + 4x4 Oct-1 monopole pre-score + top-REF_CAP exact peak refinement.
// Zero row barriers during the entire 256x256 torus sweep!
inline void scan_sparse_01_torus(
    __global const ImprovedNoise *oct0,
    __global const ImprovedNoise *oct1,
    float y0_shift,
    float y1_shift,
    uint tid,
    float lo_cut,
    uint hi_q,
    uint lo_q,
    __local LavaScanScratch *sc,
    __local uint *out_hi, __local volatile uint *n_hi,
    __local uint *out_lo, __local volatile uint *n_lo,
    __local uchar *lih, __local uchar *hil
) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 68u) {
        ((__local uint *)&sc->n0)[tid] = ((__global const uint *)oct0)[tid];
        ((__local uint *)&sc->n1)[tid] = ((__global const uint *)oct1)[tid];
    }
    if (tid < 32u) sc->hist[tid] = 0u;
    if (tid == 0u) sc->n_cand = 0u;
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) sc->tiles[tid + k * 256u] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    float xo0 = sc->n0.xo, yo0 = sc->n0.yo, zo0 = sc->n0.zo;
    float xo1 = sc->n1.xo, yo1 = sc->n1.yo, zo1 = sc->n1.zo;

    float y0f = yo0 + y0_shift;
    int iy0 = (int)floor(y0f);
    float fy0 = y0f - (float)iy0;
    float v0 = smoothstep_f(fy0);
    float w0_neg = (1.0f - v0) * fy0;
    float w0_pos = v0 * (1.0f - fy0);

    float y1f = yo1 + y1_shift;
    int iy1 = (int)floor(y1f);
    float fy1 = y1f - (float)iy1;
    float v1 = smoothstep_f(fy1);
    float w1_neg = (1.0f - v1) * fy1;
    float w1_pos = v1 * (1.0f - fy1);
    float w1_avg = 0.5f * (w1_neg + w1_pos);

    signed char g0 = GY16_I8[sc->n0.p[tid] & 15u];
    sc->gy0[tid] = g0;
    sc->gy0[tid + 256u] = g0;
    signed char g1 = GY16_I8[sc->n1.p[tid] & 15u];
    sc->gy1[tid] = g1;
    sc->gy1[tid + 256u] = g1;
    barrier(CLK_LOCAL_MEM_FENCE);

    int dx1_v = (int)floor(xo1 - 2.0f * xo0);
    int dz1_v = (int)floor(zo1 - 2.0f * zo0);

    uint ix = tid;
    uint ix1 = (ix + 1u) & 255u;
    uint a0 = (sc->n0.p[ix] + (uint)iy0) & 255u;
    uint c0a = sc->n0.p[a0], c1a = sc->n0.p[(a0 + 1u) & 255u];
    uint a1 = (sc->n0.p[ix1] + (uint)iy0) & 255u;
    uint c0b = sc->n0.p[a1], c1b = sc->n0.p[(a1 + 1u) & 255u];

    int jx_v0 = (int)(ix << 1) + dx1_v;
    uint r1_c0[4], r1_c1[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        uint rx = (uint)(jx_v0 + r) & 255u;
        uint b0 = (sc->n1.p[rx] + (uint)iy1) & 255u;
        r1_c0[r] = sc->n1.p[b0];
        r1_c1[r] = sc->n1.p[(b0 + 1u) & 255u];
    }

    float lo_cut_rough = fmax(lo_cut - 0.10f, 0.35f);
    int prev_col = ((int)sc->gy0[c1a] - (int)sc->gy0[c0a]) + ((int)sc->gy0[c1b] - (int)sc->gy0[c0b]);
    uint bx = ix >> 3;

    for (uint bz = 0u; bz < 32u; bz++) {
        float best_s = lo_cut_rough;
        uint best_pk = 0u;
        uint iz_base = bz << 3;
        #pragma unroll
        for (uint dz = 0u; dz < 8u; dz++) {
            uint iz0 = iz_base + dz;
            uint iz1 = (iz0 + 1u) & 255u;
            int next_col = ((int)sc->gy0[c1a + iz1] - (int)sc->gy0[c0a + iz1])
                         + ((int)sc->gy0[c1b + iz1] - (int)sc->gy0[c0b + iz1]);
            int s2 = prev_col + next_col;
            prev_col = next_col;

            if (s2 >= S2_MIN) {
                int sg1 = (int)sc->gy0[c1a + iz0] + (int)sc->gy0[c1a + iz1]
                        + (int)sc->gy0[c1b + iz0] + (int)sc->gy0[c1b + iz1];
                int sg0 = (int)sc->gy0[c0a + iz0] + (int)sc->gy0[c0a + iz1]
                        + (int)sc->gy0[c0b + iz0] + (int)sc->gy0[c0b + iz1];
                float p0_mean = 0.25f * (w0_pos * (float)sg1 - w0_neg * (float)sg0);

                int jz_v0 = (int)(iz0 << 1) + dz1_v;
                int m1[4][4];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    uint c0 = r1_c0[r], c1 = r1_c1[r];
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        uint cz = (uint)(jz_v0 + c) & 255u;
                        m1[r][c] = (int)sc->gy1[c1 + cz] - (int)sc->gy1[c0 + cz];
                    }
                }
                int rs0[4], rs1[4];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int mid = m1[r][1] + m1[r][2];
                    rs0[r] = m1[r][0] + mid;
                    rs1[r] = mid + m1[r][3];
                }
                int s00 = rs0[0] + rs0[1] + rs0[2];
                int s01 = rs1[0] + rs1[1] + rs1[2];
                int s10 = rs0[1] + rs0[2] + rs0[3];
                int s11 = rs1[1] + rs1[2] + rs1[3];
                int bm = s00, bdr = 0, bdc = 0;
                if (s01 > bm) { bm = s01; bdr = 0; bdc = 1; }
                if (s10 > bm) { bm = s10; bdr = 1; bdc = 0; }
                if (s11 > bm) { bm = s11; bdr = 1; bdc = 1; }

                float sc_val = p0_mean + (float)bm * (w1_avg * (1.0f / 9.0f));
                if (sc_val > best_s) {
                    best_s = sc_val;
                    uint jx_out = (uint)(jx_v0 + bdr + 1) & 511u;
                    uint jz_out = (uint)(jz_v0 + bdc + 1) & 511u;
                    best_pk = ((uint)fmin(sc_val * 8191.0f, 16383.0f) << 18) | (jx_out << 9) | jz_out;
                }
            }
        }
        uint tmp;
        asm("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_pk)); best_pk = max(best_pk, tmp);
        asm("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_pk)); best_pk = max(best_pk, tmp);
        asm("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_pk)); best_pk = max(best_pk, tmp);
        if ((tid & 7u) == 0u) {
            sc->tiles[(bx << 5) | bz] = best_pk;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pre-select top <= REF_CAP rough tiles via 32-bin histogram before exact 5x5 peak refinement.
    uint rough_q = (uint)clamp(lo_cut_rough * 8191.0f, 1.0f, 16383.0f);
    uint tv[4], tb[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint v = sc->tiles[tid + k * 256u];
        uint q = v >> 18;
        tv[k] = v;
        if (q >= rough_q) {
            uint b = min((q - rough_q) >> 7, 31u);
            tb[k] = b;
            atomic_inc(&sc->hist[b]);
        } else {
            tb[k] = 255u;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0u) {
        uint acc = 0u, b_cut = 0u;
        for (int b = 31; b >= 0; b--) {
            acc += sc->hist[b];
            if (acc >= REF_CAP) { b_cut = (uint)b; break; }
        }
        sc->hist[0] = b_cut;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint b_cut = sc->hist[0];
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        if (tb[k] != 255u && tb[k] > b_cut) {
            uint s = atomic_inc(&sc->n_cand);
            if (s < REF_CAP) sc->top_cand[s] = tv[k];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        if (tb[k] == b_cut) {
            uint s = atomic_inc(&sc->n_cand);
            if (s < REF_CAP) sc->top_cand[s] = tv[k];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint nc = min((uint)sc->n_cand, (uint)REF_CAP);
    sc->tiles[tid] = (tid < nc)
        ? refine_tile_fast(&sc->n0, &sc->n1, sc->gy1, iy0, fy0, v0, iy1, w1_neg, w1_pos, sc->top_cand[tid])
        : 0u;
    sc->tiles[tid + 256u] = 0u;
    sc->tiles[tid + 512u] = 0u;
    sc->tiles[tid + 768u] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    lava_finalize_tiles(tid, sc->tiles, hi_q, lo_q, sc->hist, out_hi, n_hi, out_lo, n_lo, lih, hil);
}

// Kernel 3: Sparse Monopole Scan + Hoisted cl0b-First CRT + 16x16 @ 96b Bitboard Flood-Fill Scorer.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lava_scan_crt(
    __global const ulong *seeds,
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global const ImprovedNoise *g_0a,
    __global const ImprovedNoise *g_0b,
    __global const ImprovedNoise *g_1a,
    __global const ImprovedNoise *g_1b,
    __global const ImprovedNoise *g_cla,
    __global const ImprovedNoise *g_clb,
    float hi_cut,
    float lo_cut,
    float sum_min,
    float ab01_cut,
    float min_gpu_vol,
    float min_gpu_span,
    float min_gpu_sq,
    __global GpuLavaHit *out_hits,
    __global uint *out_len,
    uint max_out,
    __global uint *stats // [0]=crt_pairs, [1]=ab01_pass, [2]=eval_runs, [3]=hits_overflow
) {
    uint sidx = get_group_id(0);
    uint len = min(*seeds_len_ptr, max_seeds);
    if (sidx >= len) return;

    uint tid = get_local_id(0);

    __local LavaSharedWork sh;
    __local uint a_hi[HI_CAP], a_lo[LO_CAP], b_hi[HI_CAP], b_lo[LO_CAP];
    __local uchar a_lih[LO_CAP], a_hil[HI_CAP], b_lih[LO_CAP], b_hil[HI_CAP];
    __local volatile uint n_ahi, n_alo, n_bhi, n_blo;

    uint hi_q = (uint)clamp(hi_cut * 8191.0f, 1.0f, 16383.0f);
    uint lo_q = (uint)clamp(lo_cut * 8191.0f, 1.0f, 16383.0f);

    // Phase A: Sparse monopole scan of Stack A
    scan_sparse_01_torus(
        &g_0a[sidx], &g_1a[sidx], Y_CC0A, Y_CC1A,
        tid, lo_cut, hi_q, lo_q, &sh.scan,
        a_hi, &n_ahi, a_lo, &n_alo, a_lih, a_hil
    );
    if (n_alo == 0u) return;

    // Phase B: Sparse monopole scan of Stack B
    scan_sparse_01_torus(
        &g_0b[sidx], &g_1b[sidx], Y_CC0B, Y_CC1B,
        tid, lo_cut, hi_q, lo_q, &sh.scan,
        b_hi, &n_bhi, b_lo, &n_blo, b_lih, b_hil
    );
    if (n_blo == 0u) return;

    uint na_hi = n_ahi, na_lo = n_alo, nb_hi = n_bhi, nb_lo = n_blo;
    uint n_p1 = na_hi * nb_lo;
    uint n_p2 = na_lo * nb_hi;
    uint n_pairs = n_p1 + n_p2;
    if (n_pairs == 0u) return;

    // Load cc0a, cc0b, cc1a, cc1b, cl0a, cl0b into CrtScratch SMEM
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0u) sh.crt.n_pre = 0u;
    if (tid < 68u) {
        ((__local uint *)&sh.crt.cc0a)[tid] = ((__global const uint *)&g_0a[sidx])[tid];
        ((__local uint *)&sh.crt.cc0b)[tid] = ((__global const uint *)&g_0b[sidx])[tid];
        ((__local uint *)&sh.crt.cc1a)[tid] = ((__global const uint *)&g_1a[sidx])[tid];
        ((__local uint *)&sh.crt.cc1b)[tid] = ((__global const uint *)&g_1b[sidx])[tid];
        ((__local uint *)&sh.crt.cl0a)[tid] = ((__global const uint *)&g_cla[sidx])[tid];
        ((__local uint *)&sh.crt.cl0b)[tid] = ((__global const uint *)&g_clb[sidx])[tid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Precompute y = -56 slice constants
    float y0af = sh.crt.cc0a.yo + Y_CC0A; int iy0a = (int)floor(y0af); float fy0a = y0af - (float)iy0a; float v0a = smoothstep_f(fy0a);
    float y0bf = sh.crt.cc0b.yo + Y_CC0B; int iy0b = (int)floor(y0bf); float fy0b = y0bf - (float)iy0b; float v0b = smoothstep_f(fy0b);
    float y1af = sh.crt.cc1a.yo + Y_CC1A; int iy1a = (int)floor(y1af); float fy1a = y1af - (float)iy1a; float v1a = smoothstep_f(fy1a);
    float y1bf = sh.crt.cc1b.yo + Y_CC1B; int iy1b = (int)floor(y1bf); float fy1b = y1bf - (float)iy1b; float v1b = smoothstep_f(fy1b);
    float ylaf = sh.crt.cl0a.yo + Y_CL0A; int iyla = (int)floor(ylaf); float fyla = ylaf - (float)iyla; float vla = smoothstep_f(fyla);
    float ylbf = sh.crt.cl0b.yo + Y_CL0B; int iylb = (int)floor(ylbf); float fylb = ylbf - (float)iylb; float vlb = smoothstep_f(fylb);

    float xo1a = sh.crt.cc1a.xo, zo1a = sh.crt.cc1a.zo;
    float xo1b = sh.crt.cc1b.xo, zo1b = sh.crt.cc1b.zo;
    float xo0a = sh.crt.cc0a.xo, zo0a = sh.crt.cc0a.zo;
    float xo0b = sh.crt.cc0b.xo, zo0b = sh.crt.cc0b.zo;
    float xola = sh.crt.cl0a.xo, zola = sh.crt.cl0a.zo;
    float xolb = sh.crt.cl0b.xo, zolb = sh.crt.cl0b.zo;

    // Phase C: Mod-331 CRT pairing with hoisted Stack-A + cl0b-first 1-octave early exit + 4-cardinal gate.
    const float INV512 = 1.0f / 512.0f;
    const float INV256 = 1.0f / 256.0f;
    const float INV128 = 1.0f / 128.0f;
    const float FB_256 = F_B * INV256;
    const float FB_128 = F_B * INV128;

    float t_best_sc = ab01_cut;
    int t_best_wx = 0, t_best_wz = 0;

    for (uint pi = tid; pi < n_pairs; pi += 256u) {
        uint pa, pb;
        if (pi < n_p1) {
            uint ia = pi / nb_lo;
            uint ib = pi - ia * nb_lo;
            pa = a_hi[ia];
            pb = b_lo[ib];
        } else {
            uint q = pi - n_p1;
            uint ia = q / nb_hi;
            uint ib = q - ia * nb_hi;
            if (a_lih[ia] && b_hil[ib]) continue;
            pa = a_lo[ia];
            pb = b_hi[ib];
        }
        float sa = (float)(pa >> 18) * (1.0f / 8191.0f);
        float sb = (float)(pb >> 18) * (1.0f / 8191.0f);
        if (sa + sb < sum_min) continue;

        float jxa = (float)((pa >> 9) & 511u) - xo1a;
        float jza = (float)(pa & 511u) - zo1a;
        float jxb = (float)((pb >> 9) & 511u) - xo1b;
        float jzb = (float)(pb & 511u) - zo1b;

        float x_base = 128.0f * jxa;
        float z_base = 128.0f * jza;

        // Hoist Stack-A center evals outside the (drx, drz) loop
        float c_cla = eval_p_smem_y(&sh.crt.cl0a, x_base * INV256 + xola, iyla, fyla, vla, z_base * INV256 + zola);
        float c_cca = 0.0f;
        bool has_cca = false;

        int r0x = (int)rint((331.0f * jxb - 337.0f * jxa) * INV512);
        int r0z = (int)rint((331.0f * jzb - 337.0f * jza) * INV512);

        for (int drx = -CRT_RAD; drx <= CRT_RAD; drx++) {
            int mx = center_mod_331_i(276 * (r0x + drx));
            float wx = x_base + 65536.0f * (float)mx;
            int tx = 1536 * mx; int qx = tx / 331; int rx_i = tx - 331 * qx;
            float mbx = (float)(qx & 255) + (float)rx_i * (1.0f / 331.0f);
            for (int drz = -CRT_RAD; drz <= CRT_RAD; drz++) {
                int mz = center_mod_331_i(276 * (r0z + drz));
                float wz = z_base + 65536.0f * (float)mz;
                int tz = 1536 * mz; int qz = tz / 331; int rz_i = tz - 331 * qz;
                float mbz = (float)(qz & 255) + (float)rz_i * (1.0f / 331.0f);

                // 1-octave cl0b-first early exit (rejects ~80% of CRT pairs before evaluating cc!)
                float c_cl = CL_W0 * (
                    c_cla + eval_p_smem_y(&sh.crt.cl0b, x_base * FB_256 + mbx + xolb, iylb, fylb, vlb, z_base * FB_256 + mbz + zolb)
                );
                float cl2 = 4.0f * c_cl * c_cl;
                if (cl2 > 0.65f) continue;

                if (!has_cca) {
                    c_cca = eval_p_smem_y(&sh.crt.cc0a, x_base * INV256 + xo0a, iy0a, fy0a, v0a, z_base * INV256 + zo0a)
                          + eval_p_smem_y(&sh.crt.cc1a, x_base * INV128 + xo1a, iy1a, fy1a, v1a, z_base * INV128 + zo1a);
                    has_cca = true;
                }
                float c_cc = CC_W012 * (
                    c_cca
                    + eval_p_smem_y(&sh.crt.cc0b, x_base * FB_256 + mbx + xo0b, iy0b, fy0b, v0b, z_base * FB_256 + mbz + zo0b)
                    + eval_p_smem_y(&sh.crt.cc1b, x_base * FB_128 + 2.0f * mbx + xo1b, iy1b, fy1b, v1b, z_base * FB_128 + 2.0f * mbz + zo1b)
                );
                float c_m = -(0.42f + c_cc + cl2);
                if (c_m < 0.08f) continue;

                float c_clamped = fmin(c_m, 0.35f);
                float plat = c_clamped;
                float line_x = c_clamped;
                float line_z = c_clamped;

                // 4 cardinal neighbors first (early-exit before diagonals + spines if 5-point cross is weak)
                const float cx_off[4] = { 160.0f, -160.0f, 0.0f, 0.0f };
                const float cz_off[4] = { 0.0f, 0.0f, 160.0f, -160.0f };
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float px = x_base + cx_off[k];
                    float pz = z_base + cz_off[k];
                    float cl = CL_W0 * (
                          eval_p_smem_y(&sh.crt.cl0a, px * INV256 + xola, iyla, fyla, vla, pz * INV256 + zola)
                        + eval_p_smem_y(&sh.crt.cl0b, px * FB_256 + mbx + xolb, iylb, fylb, vlb, pz * FB_256 + mbz + zolb)
                    );
                    float l2 = 4.0f * cl * cl;
                    if (l2 > 0.65f) continue;
                    float cc = CC_W012 * (
                          eval_p_smem_y(&sh.crt.cc0a, px * INV256 + xo0a, iy0a, fy0a, v0a, pz * INV256 + zo0a)
                        + eval_p_smem_y(&sh.crt.cc0b, px * FB_256 + mbx + xo0b, iy0b, fy0b, v0b, pz * FB_256 + mbz + zo0b)
                        + eval_p_smem_y(&sh.crt.cc1a, px * INV128 + xo1a, iy1a, fy1a, v1a, pz * INV128 + zo1a)
                        + eval_p_smem_y(&sh.crt.cc1b, px * FB_128 + 2.0f * mbx + xo1b, iy1b, fy1b, v1b, pz * FB_128 + 2.0f * mbz + zo1b)
                    );
                    float m = -(0.42f + cc + l2);
                    if (m > 0.0f) {
                        float mc = fmin(m, 0.35f);
                        plat += mc;
                        if (k < 2) line_x += mc;
                        else line_z += mc;
                    }
                }
                if (plat < 0.36f && line_x < 0.32f && line_z < 0.32f) continue;

                // 4 diagonal neighbors
                const float dx_off[4] = { 160.0f, 160.0f, -160.0f, -160.0f };
                const float dz_off[4] = { 160.0f, -160.0f, 160.0f, -160.0f };
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float px = x_base + dx_off[k];
                    float pz = z_base + dz_off[k];
                    float cl = CL_W0 * (
                          eval_p_smem_y(&sh.crt.cl0a, px * INV256 + xola, iyla, fyla, vla, pz * INV256 + zola)
                        + eval_p_smem_y(&sh.crt.cl0b, px * FB_256 + mbx + xolb, iylb, fylb, vlb, pz * FB_256 + mbz + zolb)
                    );
                    float l2 = 4.0f * cl * cl;
                    if (l2 > 0.65f) continue;
                    float cc = CC_W012 * (
                          eval_p_smem_y(&sh.crt.cc0a, px * INV256 + xo0a, iy0a, fy0a, v0a, pz * INV256 + zo0a)
                        + eval_p_smem_y(&sh.crt.cc0b, px * FB_256 + mbx + xo0b, iy0b, fy0b, v0b, pz * FB_256 + mbz + zo0b)
                        + eval_p_smem_y(&sh.crt.cc1a, px * INV128 + xo1a, iy1a, fy1a, v1a, pz * INV128 + zo1a)
                        + eval_p_smem_y(&sh.crt.cc1b, px * FB_128 + 2.0f * mbx + xo1b, iy1b, fy1b, v1b, pz * FB_128 + 2.0f * mbz + zo1b)
                    );
                    float m = -(0.42f + cc + l2);
                    if (m > 0.0f) plat += fmin(m, 0.35f);
                }

                // Spine extension (+-320b along cardinal axes)
                if (plat > 0.55f || line_x > 0.35f || line_z > 0.35f) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        float px = x_base + 2.0f * cx_off[k];
                        float pz = z_base + 2.0f * cz_off[k];
                        float cl = CL_W0 * (
                              eval_p_smem_y(&sh.crt.cl0a, px * INV256 + xola, iyla, fyla, vla, pz * INV256 + zola)
                            + eval_p_smem_y(&sh.crt.cl0b, px * FB_256 + mbx + xolb, iylb, fylb, vlb, pz * FB_256 + mbz + zolb)
                        );
                        float l2 = 4.0f * cl * cl;
                        if (l2 > 0.65f) continue;
                        float cc = CC_W012 * (
                              eval_p_smem_y(&sh.crt.cc0a, px * INV256 + xo0a, iy0a, fy0a, v0a, pz * INV256 + zo0a)
                            + eval_p_smem_y(&sh.crt.cc0b, px * FB_256 + mbx + xo0b, iy0b, fy0b, v0b, pz * FB_256 + mbz + zo0b)
                            + eval_p_smem_y(&sh.crt.cc1a, px * INV128 + xo1a, iy1a, fy1a, v1a, pz * INV128 + zo1a)
                            + eval_p_smem_y(&sh.crt.cc1b, px * FB_128 + 2.0f * mbx + xo1b, iy1b, fy1b, v1b, pz * FB_128 + 2.0f * mbz + zo1b)
                        );
                        float m = -(0.42f + cc + l2);
                        if (m > 0.0f) {
                            float mc = fmin(m, 0.35f);
                            plat += 0.65f * mc;
                            if (k < 2) line_x += mc;
                            else line_z += mc;
                        }
                    }
                }
                float sc_final = fmax(plat, 1.35f * fmax(line_x, line_z));
                if (sc_final > t_best_sc) {
                    t_best_sc = sc_final;
                    t_best_wx = (int)rint(wx);
                    t_best_wz = (int)rint(wz);
                }
            }
        }
    }
    sh.crt.pre_s[tid] = t_best_sc;
    sh.crt.pre_x[tid] = t_best_wx;
    sh.crt.pre_z[tid] = t_best_wz;
    if (t_best_sc > ab01_cut) atomic_inc(&sh.crt.n_pre);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sh.crt.n_pre == 0u) return;

    // Deduplicate top EVAL_CAP collisions (within 640 blocks) on thread 0
    if (tid == 0u) {
        atomic_add(&stats[1], (uint)sh.crt.n_pre);
        uint nev = 0u;
        for (uint e = 0u; e < EVAL_CAP; e++) {
            float bs = ab01_cut;
            int bi = -1;
            for (uint i = 0u; i < 256u; i++) {
                float s = sh.crt.pre_s[i];
                if (s > bs) { bs = s; bi = (int)i; }
            }
            if (bi < 0) break;
            int wx = sh.crt.pre_x[bi];
            int wz = sh.crt.pre_z[bi];
            sh.crt.ev_x[nev] = wx;
            sh.crt.ev_z[nev] = wz;
            sh.crt.ev_s[nev] = bs;
            nev++;
            for (uint i = 0u; i < 256u; i++) {
                if (sh.crt.pre_s[i] > ab01_cut && abs(sh.crt.pre_x[i] - wx) < 640 && abs(sh.crt.pre_z[i] - wz) < 640) {
                    sh.crt.pre_s[i] = -1e9f;
                }
            }
        }
        sh.crt.n_ev = nev;
        if (nev > 0u) atomic_add(&stats[2], nev);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint nev = sh.crt.n_ev;
    if (nev == 0u) return;

    // Phase D: Lazy init of cc2A, cc2B on threads 0..1
    ulong seed = seeds[sidx];
    if (tid < 2u) {
        ulong s = seed ^ XRSR_SILVER_RATIO;
        ulong l = mix64(s);
        ulong h = mix64(s + XRSR_GOLDEN_RATIO);
        ulong r1 = rol64(l + h, 17) + l;
        ulong hx = h ^ l;
        ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;
        ulong nr_lo = r1 ^ CC_LO;
        ulong nr_hi = r2 ^ CC_HI;
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = xrsr_next(&nr_lo, &nr_hi);
        if (tid == 0u) {
            init_noise_local(&sh.crt.cc2a, fa_lo ^ OCT_M6_LO, fa_hi ^ OCT_M6_HI);
        } else {
            ulong fb_lo = xrsr_next(&nr_lo, &nr_hi);
            ulong fb_hi = xrsr_next(&nr_lo, &nr_hi);
            init_noise_local(&sh.crt.cc2b, fb_lo ^ OCT_M6_LO, fb_hi ^ OCT_M6_HI);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float y2af = sh.crt.cc2a.yo + Y_CC2A; int iy2a = (int)floor(y2af); float fy2a = y2af - (float)iy2a; float v2a = smoothstep_f(fy2a);
    float y2bf = sh.crt.cc2b.yo + Y_CC2B; int iy2b = (int)floor(y2bf); float fy2b = y2bf - (float)iy2b; float v2b = smoothstep_f(fy2b);

    float xo2a = sh.crt.cc2a.xo, zo2a = sh.crt.cc2a.zo;
    float xo2b = sh.crt.cc2b.xo, zo2b = sh.crt.cc2b.zo;

    const float INV64 = 1.0f / 64.0f;
    const float FB_64 = F_B * INV64;

    uint gx = tid >> 4;   // 0..15
    uint gz = tid & 15u;  // 0..15
    const float CELL_STEP = 96.0f;
    const float CELL_AREA = 9216.0f;
    float off_gx = ((float)gx - 7.5f) * CELL_STEP;
    float off_gz = ((float)gz - 7.5f) * CELL_STEP;

    for (uint e = 0u; e < nev; e++) {
        if (tid < 16u) sh.crt.lava_rows[tid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        int ewx = sh.crt.ev_x[e];
        int ewz = sh.crt.ev_z[e];
        int mxa = ewx >> 16;
        int mza = ewz >> 16;
        float rx = (float)(ewx - (mxa << 16)) + off_gx;
        float rz = (float)(ewz - (mza << 16)) + off_gz;
        int tx = 1536 * mxa; int qx = tx / 331; int rxi = tx - 331 * qx;
        float mbx = (float)(qx & 255) + (float)rxi * (1.0f / 331.0f);
        int tz = 1536 * mza; int qz = tz / 331; int rzi = tz - 331 * qz;
        float mbz = (float)(qz & 255) + (float)rzi * (1.0f / 331.0f);

        float cc012 = CC_W012 * (
              eval_p_smem_y(&sh.crt.cc0a, rx * INV256 + xo0a,        iy0a, fy0a, v0a, rz * INV256 + zo0a)
            + eval_p_smem_y(&sh.crt.cc0b, rx * FB_256 + mbx + xo0b,  iy0b, fy0b, v0b, rz * FB_256 + mbz + zo0b)
            + eval_p_smem_y(&sh.crt.cc1a, rx * INV128 + xo1a,        iy1a, fy1a, v1a, rz * INV128 + zo1a)
            + eval_p_smem_y(&sh.crt.cc1b, rx * FB_128 + 2.0f * mbx + xo1b, iy1b, fy1b, v1b, rz * FB_128 + 2.0f * mbz + zo1b)
            + eval_p_smem_y(&sh.crt.cc2a, rx * INV64  + xo2a,        iy2a, fy2a, v2a, rz * INV64  + zo2a)
            + eval_p_smem_y(&sh.crt.cc2b, rx * FB_64  + 4.0f * mbx + xo2b, iy2b, fy2b, v2b, rz * FB_64  + 4.0f * mbz + zo2b)
        );
        float cl = CL_W0 * (
              eval_p_smem_y(&sh.crt.cl0a, rx * INV256 + xola,        iyla, fyla, vla, rz * INV256 + zola)
            + eval_p_smem_y(&sh.crt.cl0b, rx * FB_256 + mbx + xolb,  iylb, fylb, vlb, rz * FB_256 + mbz + zolb)
        );

        float b = clamp(0.27f + cc012, -1.0f, 1.0f) + 4.0f * cl * cl;
        float d_est = 0.0f;
        if (b < -0.234375f) {
            float slide56 = 0.078125f + b * (1.0f / 3.0f);
            float zc = 0.9375f / (0.1171875f - slide56);
            d_est = clamp(9.0f - zc, 1.0f, 7.5f);
            atomic_or(&sh.crt.lava_rows[gx], 1u << gz);
        }
        sh.crt.cell_depth[tid] = d_est;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (tid == 0u) {
            uint lava[16];
            uint vis[16];
            for (int r = 0; r < 16; r++) { lava[r] = sh.crt.lava_rows[r]; vis[r] = 0u; }

            float best_vol = 0.0f, best_span = 0.0f, best_sq = 0.0f;
            int best_cx = sh.crt.ev_x[e], best_cz = sh.crt.ev_z[e];

            for (int sr = 3; sr <= 12; sr++) {
                uint rem = (lava[sr] & ~vis[sr]) & 0x1FF8u;
                while (rem != 0u) {
                    int sc_bit = ctz(rem);
                    uint comp[16];
                    for (int r = 0; r < 16; r++) comp[r] = 0u;
                    comp[sr] = 1u << sc_bit;

                    for (int it = 0; it < 32; it++) {
                        uint ch = 0u;
                        uint next_c[16];
                        for (int r = 0; r < 16; r++) {
                            uint m = comp[r];
                            if (r > 0) m |= comp[r - 1];
                            if (r < 15) m |= comp[r + 1];
                            uint nb = (m | ((m << 1) & 0xFFFFu) | (m >> 1)) & lava[r];
                            ch |= (nb ^ comp[r]);
                            next_c[r] = nb;
                        }
                        for (int r = 0; r < 16; r++) comp[r] = next_c[r];
                        if (!ch) break;
                    }
                    for (int r = 0; r < 16; r++) vis[r] |= comp[r];
                    rem = (lava[sr] & ~vis[sr]) & 0x1FF8u;

                    float dsum = 0.0f;
                    int cnt = 0, sum_r = 0, sum_c = 0;
                    int ex_r[32], ex_c[32], nex = 0;
                    uchar ps[17][17];
                    for (int c = 0; c <= 16; c++) ps[0][c] = 0;

                    for (int r = 0; r < 16; r++) {
                        uint m = comp[r];
                        ps[r + 1][0] = 0;
                        int rsum = 0;
                        if (m != 0u) {
                            int lo_c = ctz(m);
                            int hi_c = 31 - clz(m);
                            ex_r[nex] = r; ex_c[nex] = lo_c; nex++;
                            if (hi_c != lo_c) { ex_r[nex] = r; ex_c[nex] = hi_c; nex++; }
                        }
                        for (int c = 0; c < 16; c++) {
                            int bit = (int)((m >> c) & 1u);
                            rsum += bit;
                            ps[r + 1][c + 1] = (uchar)(ps[r][c + 1] + rsum);
                            if (bit) {
                                dsum += sh.crt.cell_depth[(r << 4) | c];
                                cnt++;
                                sum_r += r;
                                sum_c += c;
                            }
                        }
                    }
                    if (cnt < 10) continue;

                    int max_d2 = 0;
                    for (int i = 0; i < nex; i++) {
                        for (int j = i + 1; j < nex; j++) {
                            int dr = ex_r[i] - ex_r[j];
                            int dc = ex_c[i] - ex_c[j];
                            int d2 = dr * dr + dc * dc;
                            if (d2 > max_d2) max_d2 = d2;
                        }
                    }

                    int sq = 2;
                    for (int r = 0; r < 16; r++) {
                        for (int c = 0; c < 16; c++) {
                            while (r + sq + 1 <= 16 && c + sq + 1 <= 16) {
                                int s = sq + 1;
                                int ones = (int)ps[r + s][c + s] - (int)ps[r][c + s] - (int)ps[r + s][c] + (int)ps[r][c];
                                if (ones * 4 >= 3 * s * s) sq = s;
                                else break;
                            }
                        }
                    }

                    float vol = dsum * CELL_AREA;
                    float span = sqrt((float)max_d2) * CELL_STEP;
                    float sq_b = (float)sq * CELL_STEP;

                    bool better = (vol > best_vol) || (span > best_span && span >= min_gpu_span) || (sq_b > best_sq && sq_b >= min_gpu_sq);
                    if (vol > best_vol) best_vol = vol;
                    if (span > best_span) best_span = span;
                    if (sq_b > best_sq) best_sq = sq_b;
                    if (better) {
                        float mr = (float)sum_r / (float)cnt;
                        float mc = (float)sum_c / (float)cnt;
                        float bd2 = 1e9f;
                        int br = sr, bc = sc_bit;
                        for (int r = 0; r < 16; r++) {
                            uint m = comp[r];
                            while (m != 0u) {
                                int c = ctz(m);
                                m &= m - 1u;
                                float d2 = ((float)r - mr) * ((float)r - mr) + ((float)c - mc) * ((float)c - mc);
                                if (d2 < bd2) { bd2 = d2; br = r; bc = c; }
                            }
                        }
                        best_cx = sh.crt.ev_x[e] + (int)(((float)br - 7.5f) * CELL_STEP);
                        best_cz = sh.crt.ev_z[e] + (int)(((float)bc - 7.5f) * CELL_STEP);
                    }
                }
            }

            if (best_vol >= min_gpu_vol || best_span >= min_gpu_span || best_sq >= min_gpu_sq) {
                uint slot = atomic_inc(out_len);
                if (slot < max_out) {
                    GpuLavaHit h;
                    h.seed = seed;
                    h.block_x = best_cx;
                    h.block_z = best_cz;
                    h.gpu_vol = best_vol;
                    h.gpu_span = best_span;
                    h.gpu_sq = best_sq;
                    h.ab01_score = sh.crt.ev_s[e];
                    h.pad = 0u;
                    out_hits[slot] = h;
                } else {
                    atomic_or(&stats[3], 1u);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
