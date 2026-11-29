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

// Pre-stepped octave hashes (`step_fork_state(OCT0..2)`) for Stage-0 direct yo extraction
#define H0S_LO 0x9296f062de440efbUL
#define H0S_HI 0x31e5b767b7b7324aUL
#define H1S_LO 0x8e80430300ef35c5UL
#define H1S_HI 0x6f6329dd86d3ae8fUL
#define H2S_LO 0xf3a0af8348cb4bccUL
#define H2S_HI 0xbda60bab046b9f3cUL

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
#define CELL_B 2011.5370919881306f
#define IFB0 (IFA0 * INPUT_FACTOR_B)
#define IFB1 (IFA1 * INPUT_FACTOR_B)
#define IFB2 (IFA2 * INPUT_FACTOR_B)
#define IFB3 (IFA3 * INPUT_FACTOR_B)
#define IFB4 (IFA4 * INPUT_FACTOR_B)

#define STEP_LB 512.0f
#define NSEED 64u
#define SURV_CAP 2048u

// Register-only 2-bit packed gradient tables (-1->0, 0->1, +1->2): ZERO gmem, ZERO constant-cache replay!
#define GX_PACK 0x46552222u
#define GY_PACK 0x2222550Au
#define GZ_PACK 0x190A0A55u

inline float grad_x(uint h) { return (float)((int)((GX_PACK >> (h << 1)) & 3u) - 1); }
inline float grad_y(uint h) { return (float)((int)((GY_PACK >> (h << 1)) & 3u) - 1); }
inline float grad_z(uint h) { return (float)((int)((GZ_PACK >> (h << 1)) & 3u) - 1); }

// Branchless multiply-free exact Perlin gradient dot product (all 16 MC gradients)
inline float grad_dot_f(uint h, float x, float y, float z) {
    float u = (h < 8u) ? x : y;
    float v = (h < 4u) ? y : ((h == 12u || h == 14u) ? x : z);
    return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}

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
    uint r = (uint)xrsr_next(lo, hi);
    uint q = mul_hi(r, bound);
    uint n = r * bound;
    if (n < bound) {
        uint j = (0u - bound) % bound;
        while (n < j) {
            r = (uint)xrsr_next(lo, hi);
            q = mul_hi(r, bound);
            n = r * bound;
        }
    }
    return q;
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
inline ulong mix64_k(ulong a, ulong m1, ulong m2) {
    a = (a ^ (a >> 30)) * m1;
    a = (a ^ (a >> 27)) * m2;
    return a ^ (a >> 31);
}

inline void eval_exact_ulb_and_emit(
    ulong ss,
    float q_max,
    float w0, float w1, float w2,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong k_mix1, ulong k_mix2,
    __global uint *overflow_flags
) {
    ulong lc = mix64_k(ss, k_mix1, k_mix2);
    ulong h = mix64_k(ss + XRSR_GOLDEN_RATIO, k_mix1, k_mix2);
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

    float d0a = yo_mod1_direct(fas_lo, fas_hi, H0S_LO, H0S_HI) - 0.5f;
    float qa = w0 * d0a * d0a;
    if (qa >= q_max) return;
    float d1a = yo_mod1_direct(fas_lo, fas_hi, H1S_LO, H1S_HI) - 0.5f;
    qa = fma(w1, d1a * d1a, qa);
    if (qa >= q_max) return;
    float d2a = yo_mod1_direct(fas_lo, fas_hi, H2S_LO, H2S_HI) - 0.5f;
    qa = fma(w2, d2a * d2a, qa);
    if (qa >= q_max) return;

    ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
    xrsr_advance(&fbs_lo, &fbs_hi);

    float d0b = yo_mod1_direct(fbs_lo, fbs_hi, H0S_LO, H0S_HI) - 0.5f;
    float q = fma(w0, d0b * d0b, qa);
    if (q >= q_max) return;
    float d1b = yo_mod1_direct(fbs_lo, fbs_hi, H1S_LO, H1S_HI) - 0.5f;
    q = fma(w1, d1b * d1b, q);
    if (q >= q_max) return;
    float d2b = yo_mod1_direct(fbs_lo, fbs_hi, H2S_LO, H2S_HI) - 0.5f;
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

// Inline PTX 64-bit SplitMix64 (3-IMAD 64x64->64 via mul.wide.u32 + 2x mad.lo.u32, shf.r.wrap.b32).
inline void mix64_ptx(
    uint s_lo, uint s_hi,
    uint m1_lo, uint m1_hi,
    uint m2_lo, uint m2_hi,
    uint *out_lo, uint *out_hi
) {
    uint o0, o1;
    asm(
        "{\n\t"
        "  .reg .u32 t0, t1, a0, a1, b0, b1;\n\t"
        "  .reg .u64 p;\n\t"
        "  shf.r.wrap.b32 t0, %2, %3, 30;\n\t"
        "  shr.u32        t1, %3, 30;\n\t"
        "  xor.b32        t0, t0, %2;\n\t"
        "  xor.b32        t1, t1, %3;\n\t"
        "  mul.wide.u32   p, t0, %4;\n\t"
        "  mov.b64        {a0, a1}, p;\n\t"
        "  mad.lo.u32     a1, t1, %4, a1;\n\t"
        "  mad.lo.u32     a1, t0, %5, a1;\n\t"
        "  shf.r.wrap.b32 t0, a0, a1, 27;\n\t"
        "  shr.u32        t1, a1, 27;\n\t"
        "  xor.b32        t0, t0, a0;\n\t"
        "  xor.b32        t1, t1, a1;\n\t"
        "  mul.wide.u32   p, t0, %6;\n\t"
        "  mov.b64        {b0, b1}, p;\n\t"
        "  mad.lo.u32     b1, t1, %6, b1;\n\t"
        "  mad.lo.u32     b1, t0, %7, b1;\n\t"
        "  shf.r.wrap.b32 %0, b0, b1, 31;\n\t"
        "  shr.u32        %1, b1, 31;\n\t"
        "  xor.b32        %0, %0, b0;\n\t"
        "  xor.b32        %1, %1, b1;\n\t"
        "}\n\t"
        : "=r"(o0), "=r"(o1)
        : "r"(s_lo), "r"(s_hi), "r"(m1_lo), "r"(m1_hi), "r"(m2_lo), "r"(m2_hi)
    );
    *out_lo = o0;
    *out_hi = o1;
}

// Inline PTX Stage-0 Xoroshiro128++ fork -> 8 KiB shared-memory 64x32x32 bit-table LUT index!
// Outputs byte_off = (((L>>50)&63)<<7) | (((L>>34)&31)<<2) and bidx = (H>>34)&31 = (hxa>>6)&31.
inline void stage0_lut_idx_ptx(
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
        // r1 = rol64(lc + h, 17) + lc
        "  add.cc.u32     t0, %2, %4;\n\t"
        "  addc.u32       t1, %3, %5;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     r1_lo, r0, %2;\n\t"
        "  addc.u32       r1_hi, r1, %3;\n\t"
        // hx = h ^ lc; l2 = rol64(lc, 49) ^ hx ^ (hx << 21); h2 = rol64(hx, 28)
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
        // r2 = rol64(l2 + h2, 17) + l2
        "  add.cc.u32     t0, l2_lo, h2_lo;\n\t"
        "  addc.u32       t1, l2_hi, h2_hi;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     r2_lo, r0, l2_lo;\n\t"
        "  addc.u32       r2_hi, r1, l2_hi;\n\t"
        // nr = r ^ CONT_LB
        "  xor.b32        nl_lo, r1_lo, 0x13fce8dc;\n\t"
        "  xor.b32        nl_hi, r1_hi, 0x9a3f51a1;\n\t"
        "  xor.b32        nh_lo, r2_lo, 0x7e5dcdad;\n\t"
        "  xor.b32        nh_hi, r2_hi, 0xee2dbd15;\n\t"
        // fa_lo = rol64(nl + nh, 17) + nl
        "  add.cc.u32     t0, nl_lo, nh_lo;\n\t"
        "  addc.u32       t1, nl_hi, nh_hi;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     fal_lo, r0, nl_lo;\n\t"
        "  addc.u32       fal_hi, r1, nl_hi;\n\t"
        // advance nr -> n2, h2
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
        // fa_hi = rol64(n2 + h2, 17) + n2; hxa = fa_hi ^ fa_lo
        "  add.cc.u32     t0, l2_lo, h2_lo;\n\t"
        "  addc.u32       t1, l2_hi, h2_hi;\n\t"
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t"
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t"
        "  add.cc.u32     fah_lo, r0, l2_lo;\n\t"
        "  addc.u32       fah_hi, r1, l2_hi;\n\t"
        "  xor.b32        hx_lo, fah_lo, fal_lo;\n\t"
        "  xor.b32        hx_hi, fah_hi, fal_hi;\n\t"
        // L_hi = stepped L bits 32..63; direct 4-byte-aligned LUT byte offset & 5-bit bit index!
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

inline uint lut_shift_in_ptx(uint lm, uint word, uint bidx) {
    asm(
        "{\n\t"
        "  .reg .u32 r;\n\t"
        "  shf.r.wrap.b32 r, %1, %1, %2;\n\t"
        "  shf.r.wrap.b32 %0, %0, r, 1;\n\t"
        "}\n\t"
        : "+r"(lm)
        : "r"(word), "r"(bidx)
    );
    return lm;
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_seeds_ulb(
    ulong s0,
    float q_max,
    float w0, float w1, float w2,
    __global ulong *out_seeds,
    __global uint *stats,
    uint max_out,
    __global const uint *g_lut,
    ulong k_mix1, ulong k_mix2
) {
    __global uint *out_len = &stats[0];
    __global uint *overflow_flags = &stats[8];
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

    #pragma unroll 1
    for (uint hi_blk = 0u; hi_blk < 2u; hi_blk++) {
        uint lm = 0u;
        #pragma unroll 1
        for (uint g = 0u; g < 8u; g++) {
            uint boff, bi0, bi1, bi2, bi3;
            uint w0, w1, w2, w3;

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l1_lo, &l1_hi);
            stage0_lut_idx_ptx(l0_lo, l0_hi, l1_lo, l1_hi, &boff, &bi0);
            w0 = *(const __local uint *)(lut_b + boff);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);
            stage0_lut_idx_ptx(l1_lo, l1_hi, l0_lo, l0_hi, &boff, &bi1);
            w1 = *(const __local uint *)(lut_b + boff);
            lm = lut_shift_in_ptx(lm, w0, bi0);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l1_lo, &l1_hi);
            stage0_lut_idx_ptx(l0_lo, l0_hi, l1_lo, l1_hi, &boff, &bi2);
            w2 = *(const __local uint *)(lut_b + boff);
            lm = lut_shift_in_ptx(lm, w1, bi1);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);
            stage0_lut_idx_ptx(l1_lo, l1_hi, l0_lo, l0_hi, &boff, &bi3);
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
                    atomic_or(&overflow_flags[0], 2u);
                }
                pos++;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint n = min((uint)nsurv, (uint)SURV_CAP);
    ulong gbase = (ulong)get_group_id(0) * 256UL;
    for (uint i = tid; i < n; i += 256u) {
        uint e = (uint)surv[i];
        ulong ss = s0 + ((gbase + (ulong)(e >> 6)) * (ulong)NSEED + (ulong)(e & 63u)) * XRSR_GOLDEN_RATIO;
        eval_exact_ulb_and_emit(ss, q_max, w0, w1, w2, out_seeds, out_len, max_out,
                                k_mix1, k_mix2, overflow_flags);
    }
}

// -----------------------------------------------------------------------------
// ZERO-bank-conflict private-bank shared-memory Fisher-Yates (NO barriers inside!).
// Layout `uint sp[64][32]` gives every warp lane 0..31 its OWN dedicated shared memory bank
// (0 bank conflicts even on random `i + j` accesses!), 4x fewer init writes, and direct
// 32-bit readout with zero byte-repacking. 8 KB/block -> 12 blocks/SM on 4090/5080/5090!
// -----------------------------------------------------------------------------
inline void init_noise_smem(__local uint sp[64][32], uint lane, ulong lo, ulong hi, __global ImprovedNoise *dst) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    float xo = xrsr_next_float(&lo, &hi) * 256.0f;
    float yo = xrsr_next_float(&lo, &hi) * 256.0f;
    float zo = xrsr_next_float(&lo, &hi) * 256.0f;

    #pragma unroll 8
    for (uint w = 0u; w < 64u; w++) {
        sp[w][lane] = 0x03020100u + (w << 2) * 0x01010101u;
    }
    for (uint i = 0u; i < 255u; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        if (j == 0u) continue;
        uint k = i + j;
        uint wi = i >> 2, si = (i & 3u) << 3;
        uint wk = k >> 2, sk = (k & 3u) << 3;
        uint vi = sp[wi][lane];
        uint bi = (vi >> si) & 0xFFu;
        if (wi == wk) {
            uint bk = (vi >> sk) & 0xFFu;
            uint diff = bi ^ bk;
            sp[wi][lane] = vi ^ (diff << si) ^ (diff << sk);
        } else {
            uint vk = sp[wk][lane];
            uint bk = (vk >> sk) & 0xFFu;
            uint diff = bi ^ bk;
            sp[wi][lane] = vi ^ (diff << si);
            sp[wk][lane] = vk ^ (diff << sk);
        }
    }
    __global uint *dp = (__global uint *)dst->p;
    #pragma unroll 4
    for (uint w = 0u; w < 64u; w++) {
        dp[w] = sp[w][lane];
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
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void init_01a_ulb(
    __global const ulong *seeds,
    __global const uint *stats,
    uint max_seeds,
    __global ImprovedNoise *out_0a,
    __global ImprovedNoise *out_1a
) {
    __local uint sp[64][32];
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

inline uint warp_scan_incl_u32(uint v, uint lane) {
    uint o = v;
    asm(
        "{\n\t"
        "  .reg .u32 t;\n\t"
        "  .reg .pred p;\n\t"
        "  shfl.sync.up.b32 t|p, %0, 1, 0, 0xffffffff;\n\t"
        "  @p add.u32 %0, %0, t;\n\t"
        "  shfl.sync.up.b32 t|p, %0, 2, 0, 0xffffffff;\n\t"
        "  @p add.u32 %0, %0, t;\n\t"
        "  shfl.sync.up.b32 t|p, %0, 4, 0, 0xffffffff;\n\t"
        "  @p add.u32 %0, %0, t;\n\t"
        "  shfl.sync.up.b32 t|p, %0, 8, 0, 0xffffffff;\n\t"
        "  @p add.u32 %0, %0, t;\n\t"
        "  shfl.sync.up.b32 t|p, %0, 16, 0, 0xffffffff;\n\t"
        "  @p add.u32 %0, %0, t;\n\t"
        "}\n\t"
        : "+r"(o) :
    );
    (void)lane;
    return o;
}

inline void eval_s8_stream(
    uint x, uint z, float gate, float s8_thresh,
    __local const ImprovedNoise *oct0,
    __local const uchar *idx0,
    __local const uchar *idx1,
    __global const float *kernel_4col,
    uint sidx,
    __global uint *out_len,
    __global Hit0 *out_hits,
    uint max_hits,
    __global uint *overflow_flags,
    uint ovf_slot
) {
    uint z0_1 = (uint)idx0[(x + 1u) & 255u] + z;
    uint z0_4 = (uint)idx0[(x + 4u) & 255u] + z;
    uint z1_1 = (uint)idx1[(x + 1u) & 255u] + z;
    uint z1_4 = (uint)idx1[(x + 4u) & 255u] + z;
    float s8 = gate;
    #pragma unroll 1
    for (uint dnz = 0u; dnz < 6u; dnz++) {
        uint g01 = oct0->p[(z0_1 + dnz) & 255u] & 15u;
        uint g04 = oct0->p[(z0_4 + dnz) & 255u] & 15u;
        uint g11 = oct0->p[(z1_1 + dnz) & 255u] & 15u;
        uint g14 = oct0->p[(z1_4 + dnz) & 255u] & 15u;
        s8 += kernel_4col[((0u * 6u + dnz) * 16u + g01) * 2u]
            + kernel_4col[((3u * 6u + dnz) * 16u + g04) * 2u]
            + kernel_4col[((0u * 6u + dnz) * 16u + g11) * 2u + 1u]
            + kernel_4col[((3u * 6u + dnz) * 16u + g14) * 2u + 1u];
    }
    if (s8 > s8_thresh) {
        uint hidx = atomic_inc(out_len);
        if (hidx < max_hits) {
            Hit0 h;
            h.seed_idx = sidx;
            h.packed_nx_nz = (x << 8) | z;
            h.score = s8;
            out_hits[hidx] = h;
        } else {
            atomic_or(&overflow_flags[ovf_slot], 2u);
        }
    }
}

inline uint warp_alloc_smem(__local uint *counter, uint active, uint lane) {
    uint mask, rank;
    asm(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  .reg .u32 lm;\n\t"
        "  setp.ne.u32 p, %2, 0;\n\t"
        "  vote.sync.ballot.b32 %0, p, 0xffffffff;\n\t"
        "  mov.u32 lm, %%lanemask_lt;\n\t"
        "  and.b32 lm, %0, lm;\n\t"
        "  popc.b32 %1, lm;\n\t"
        "}\n\t"
        : "=r"(mask), "=r"(rank) : "r"(active)
    );
    uint base = 0u;
    if (mask != 0u) {
        uint cnt = popcount(mask);
        uint leader = ctz(mask);
        if (lane == leader) {
            base = atomic_add(counter, cnt);
        }
        asm("shfl.sync.idx.b32 %0, %0, %1, 31, 0xffffffff;" : "+r"(base) : "r"(leader));
    }
    return base + rank;
}

// -----------------------------------------------------------------------------
// Stage 2 (0A) & Stage 5B (0B) — v14 128-Thread (12 blocks/SM) Warp-Aggregated Peeled MITM:
// - Total smem = 8,172 B (< 8 KiB -> 12 blocks/SM = 48 warps/SM = 100% SM occupancy!).
// - 8-wide chunks (`tasks[256]` fits BOTH 0A and 0B with zero spill to else-branch!) with `pu`
//   packed in tasks[], pre-packed `row_d[2][256]`, `by_head[delta] = (j1<<16)|j0`, peeled j0 pass
//   with warp-aggregated `rem_q[240]` append (9x fewer smem atomics!) + flat 128-thread tail drain.
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void scan_0_ulb(
    __global uint *stats,
    uint in_slot,
    uint out_slot,
    uint ovf_slot,
    uint max_seeds,
    __global const ImprovedNoise *octs_0,
    __global const float *kernel_4col,
    float swar_scale,
    float gate_thresh,
    float s8_thresh,
    __global Hit0 *out_hits,
    uint max_hits
) {
    (void)swar_scale;
    __global uint *out_len = &stats[out_slot];
    __global uint *overflow_flags = &stats[8];
    __local ImprovedNoise oct0;      //  272 B
    __local ushort pk[4][256];       // 2048 B
    __local uchar idx0[256];         //  256 B
    __local uchar idx1[256];         //  256 B
    __local uint by_head[256];       // 1024 B  (after barrier: (j1 << 16) | j0)
    __local ushort by_next[256];     //  512 B
    __local ushort row_d[2][256];    // 1024 B  ((d1 << 8) | d0 for ps=0 fwd / ps=1 bwd)
    __local uchar v_sorted[2][256];  //  512 B
    __local union {
        struct {
            uint bcnt[2][32];
            uint bend[2][32];
        } b;                         //  512 B  (live only before Pass 1, or in rare >336 else-branch)
        uint rem_q[160];             //  640 B  (live only in Pass 1 -> Pass 2 when raw_nt <= 336)
    } u_buf;
    __local uint tasks[336];         // 1344 B  ((ps<<31)|(pu<<19)|((rem-1)<<16)|(c<<11)|u)
    __local uint hit_buf[64];        //  256 B  ((qg << 16) | (x << 8) | z)
    __local uint tcnt[3];            //   12 B: [0]=n_tasks, [1]=n_rem, [2]=n_hits
    // TOTAL = 8,156 BYTES (< 8 KiB -> 12 blocks/SM = 100% occupancy on Ada & Blackwell!)

    uint t = get_local_id(0);
    uint warp_id = t >> 5;
    uint lane = t & 31u;
    uint thresh_hi = (uint)ceil(-gate_thresh * 512.0f);
    uint half_T = thresh_hi >> 1;
    uint seeds_len = min(stats[in_slot], max_seeds);
    uint ngroups = get_num_groups(0);

    for (uint sidx = get_group_id(0); sidx < seeds_len; sidx += ngroups) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t < 68u) {
            ((__local uint *)&oct0)[t] = ((__global const uint *)&octs_0[sidx])[t];
        }
        by_head[t] = 0xFFFFu;
        by_head[t + 128u] = 0xFFFFu;
        if (t < 64u) u_buf.b.bcnt[t >> 5][t & 31u] = 0u;
        if (t < 3u) tcnt[t] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        int ny = (int)oct0.yo;
        uint p0_a, p1_a, p2_a, p3_a;
        uint p0_b, p1_b, p2_b, p3_b;
        #pragma unroll
        for (uint pass = 0u; pass < 2u; pass++) {
            uint nz = t + (pass << 7);
            float2 a2 = (float2)(0.0f, 0.0f);
            float2 a3 = (float2)(0.0f, 0.0f);
            #pragma unroll
            for (uint dnz = 0u; dnz < 6u; dnz++) {
                uint pz = oct0.p[(nz + dnz) & 255u] & 15u;
                uint k2 = ((1u * 6u + dnz) * 16u + pz) * 2u;
                uint k3 = ((2u * 6u + dnz) * 16u + pz) * 2u;
                a2.x += kernel_4col[k2];
                a2.y += kernel_4col[k2 + 1u];
                a3.x += kernel_4col[k3];
                a3.y += kernel_4col[k3 + 1u];
            }
            uint p0 = (uint)(ushort)(-512.0f * a2.x);
            uint p1 = (uint)(ushort)(-512.0f * a3.x);
            uint p2 = (uint)(ushort)(-512.0f * a2.y);
            uint p3 = (uint)(ushort)(-512.0f * a3.y);
            pk[0][nz] = (ushort)p0;
            pk[1][nz] = (ushort)p1;
            pk[2][nz] = (ushort)p2;
            pk[3][nz] = (ushort)p3;
            if (pass == 0u) { p0_a = p0; p1_a = p1; p2_a = p2; p3_a = p3; }
            else            { p0_b = p0; p1_b = p1; p2_b = p2; p3_b = p3; }

            if (p2 <= half_T) atomic_inc(&u_buf.b.bcnt[0][p2 >> 7]);
            if (p3 <= half_T) atomic_inc(&u_buf.b.bcnt[1][p3 >> 7]);

            uint px = (uint)oct0.p[nz];
            uint v0 = (uint)oct0.p[(px + (uint)ny) & 255u];
            uint v1 = (uint)oct0.p[(px + (uint)(ny + 1)) & 255u];
            idx0[nz] = (uchar)v0;
            idx1[nz] = (uchar)v1;
            uint delta = (v1 - v0) & 255u;
            uint prev = atomic_xchg(&by_head[delta], nz);
            by_next[nz] = (ushort)prev;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Precompute packed fwd/bwd row deltas & pack (j1<<16)|j0 into by_head[] (0 extra barriers!)
        #pragma unroll
        for (uint pass = 0u; pass < 2u; pass++) {
            uint j = t + (pass << 7);
            uint i0 = (uint)idx0[j];
            uint jp = (j + 1u) & 255u;
            uint jm = (j + 255u) & 255u;
            row_d[0][j] = (ushort)(((((uint)idx1[jp] - i0) & 255u) << 8) | (((uint)idx0[jp] - i0) & 255u));
            row_d[1][j] = (ushort)(((((uint)idx1[jm] - i0) & 255u) << 8) | (((uint)idx0[jm] - i0) & 255u));
            uint h = by_head[j];
            uint j1 = (h < 256u) ? (uint)by_next[h] : 0xFFFFu;
            by_head[j] = (j1 << 16) | h;
        }
        if (warp_id < 2u) {
            uint c = u_buf.b.bcnt[warp_id][lane];
            uint incl = warp_scan_incl_u32(c, lane);
            u_buf.b.bend[warp_id][lane] = incl;
            u_buf.b.bcnt[warp_id][lane] = incl - c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Scatter v into cost-sorted slices + emit balanced 8-wide tasks across BOTH Pass 0 and Pass 1!
        if (p2_a <= half_T) v_sorted[0][atomic_inc(&u_buf.b.bcnt[0][p2_a >> 7])] = (uchar)t;
        if (p2_b <= half_T) v_sorted[0][atomic_inc(&u_buf.b.bcnt[0][p2_b >> 7])] = (uchar)(t + 128u);
        if (p3_a <= half_T) v_sorted[1][atomic_inc(&u_buf.b.bcnt[1][p3_a >> 7])] = (uchar)t;
        if (p3_b <= half_T) v_sorted[1][atomic_inc(&u_buf.b.bcnt[1][p3_b >> 7])] = (uchar)(t + 128u);

        uint u_vals[4] = { t, t + 128u, t, t + 128u };
        uint p_vals[4] = { p0_a, p0_b, p1_a, p1_b };
        #pragma unroll
        for (uint q = 0u; q < 4u; q++) {
            uint ps = q >> 1;
            uint pu = p_vals[q];
            if (pu <= half_T) {
                uint nv = u_buf.b.bend[ps][(half_T - pu) >> 7];
                if (nv > 0u) {
                    uint nchunks = (nv + 7u) >> 3;
                    uint base = atomic_add(&tcnt[0], nchunks);
                    uint c_lim = (base < 336u) ? min(nchunks, 336u - base) : 0u;
                    for (uint c = 0u; c < c_lim; c++) {
                        uint iv0 = c << 3;
                        uint rem_m1 = min(8u, nv - iv0) - 1u;
                        tasks[base + c] = (ps << 31) | (pu << 19) | (rem_m1 << 16) | (c << 11) | u_vals[q];
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Pass 1: 16 sub-warps of 8 lanes — peel j0 with ZERO loop, warp-aggregated append to rem_q!
        uint raw_nt = tcnt[0];
        if (raw_nt <= 336u) {
            uint sub_id = t >> 3;
            uint sub_lane = t & 7u;
            uint nt_pad = (raw_nt + 15u) & ~15u;
            for (uint ti = sub_id; ti < nt_pad; ti += 16u) {
                uint has_rem = 0u;
                uint push_rq = 0u;
                if (ti < raw_nt) {
                    uint tk = tasks[ti];
                    uint ps = tk >> 31;
                    uint pu = (tk >> 19) & 0xFFFu;
                    uint rem_m1 = (tk >> 16) & 7u;
                    uint iv0 = ((tk >> 11) & 31u) << 3;
                    uint u = tk & 255u;
                    if (sub_lane <= rem_m1) {
                        uint v = (uint)v_sorted[ps][iv0 + sub_lane];
                        uint s_half = pu + (uint)pk[ps + 2u][v];
                        if (s_half <= half_T) {
                            uint h = by_head[(v - u) & 255u];
                            uint j0 = h & 0xFFFFu;
                            if (j0 < 256u) {
                                uint other_pk0 = ps ^ 1u;
                                uint rd = (uint)row_d[ps][j0];
                                uint s_other = (uint)pk[other_pk0][(u + rd) & 255u]
                                             + (uint)pk[other_pk0 + 2u][(u + (rd >> 8)) & 255u];
                                if ((ps == 0u || s_other > half_T) && (s_half + s_other <= thresh_hi)) {
                                    uint x = (j0 - (2u + ps)) & 255u;
                                    uint z = (u - (uint)idx0[j0]) & 255u;
                                    uint pos = atomic_inc(&tcnt[2]);
                                    if (pos < 64u) {
                                        hit_buf[pos] = ((s_half + s_other) << 16) | (x << 8) | z;
                                    } else {
                                        float gate = -(float)(s_half + s_other) * (1.0f / 512.0f);
                                        if (gate >= gate_thresh) {
                                            eval_s8_stream(x, z, gate, s8_thresh, &oct0, idx0, idx1, kernel_4col,
                                                           sidx, out_len, out_hits, max_hits, overflow_flags, ovf_slot);
                                        }
                                    }
                                }
                                uint j1 = h >> 16;
                                if (j1 < 256u) {
                                    has_rem = 1u;
                                    push_rq = (ps << 31) | (s_half << 16) | (j1 << 8) | u;
                                }
                            }
                        }
                    }
                }
                uint rpos = warp_alloc_smem(&tcnt[1], has_rem, lane);
                if (has_rem) {
                    if (rpos < 160u) {
                        u_buf.rem_q[rpos] = push_rq;
                    } else {
                        uint ps = push_rq >> 31;
                        uint s_half = (push_rq >> 16) & 0x7FFFu;
                        uint j = (push_rq >> 8) & 255u;
                        uint u = push_rq & 255u;
                        uint other_pk0 = ps ^ 1u;
                        for (; j < 256u; j = (uint)by_next[j]) {
                            uint rdt = (uint)row_d[ps][j];
                            uint so = (uint)pk[other_pk0][(u + rdt) & 255u]
                                    + (uint)pk[other_pk0 + 2u][(u + (rdt >> 8)) & 255u];
                            if ((ps == 0u || so > half_T) && (s_half + so <= thresh_hi)) {
                                uint x = (j - (2u + ps)) & 255u;
                                uint z = (u - (uint)idx0[j]) & 255u;
                                uint pos = atomic_inc(&tcnt[2]);
                                if (pos < 64u) {
                                    hit_buf[pos] = ((s_half + so) << 16) | (x << 8) | z;
                                } else {
                                    float gate = -(float)(s_half + so) * (1.0f / 512.0f);
                                    if (gate >= gate_thresh) {
                                        eval_s8_stream(x, z, gate, s8_thresh, &oct0, idx0, idx1, kernel_4col,
                                                       sidx, out_len, out_hits, max_hits, overflow_flags, ovf_slot);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Pass 2: flat 128-thread drain of remaining j1.. chains (100% dense warps!)
            uint nrem = min(tcnt[1], 160u);
            for (uint ri = t; ri < nrem; ri += 128u) {
                uint rq = u_buf.rem_q[ri];
                uint ps = rq >> 31;
                uint s_half = (rq >> 16) & 0x7FFFu;
                uint j = (rq >> 8) & 255u;
                uint u = rq & 255u;
                uint other_pk0 = ps ^ 1u;
                for (; j < 256u; j = (uint)by_next[j]) {
                    uint rd = (uint)row_d[ps][j];
                    uint s_other = (uint)pk[other_pk0][(u + rd) & 255u]
                                 + (uint)pk[other_pk0 + 2u][(u + (rd >> 8)) & 255u];
                    if ((ps == 0u || s_other > half_T) && (s_half + s_other <= thresh_hi)) {
                        uint x = (j - (2u + ps)) & 255u;
                        uint z = (u - (uint)idx0[j]) & 255u;
                        uint pos = atomic_inc(&tcnt[2]);
                        if (pos < 64u) {
                            hit_buf[pos] = ((s_half + s_other) << 16) | (x << 8) | z;
                        } else {
                            float gate = -(float)(s_half + s_other) * (1.0f / 512.0f);
                            if (gate >= gate_thresh) {
                                eval_s8_stream(x, z, gate, s8_thresh, &oct0, idx0, idx1, kernel_4col,
                                               sidx, out_len, out_hits, max_hits, overflow_flags, ovf_slot);
                            }
                        }
                    }
                }
            }
        } else {
            // Rare outlier tile (> 256 chunks): stream all (u, v) directly from smem (0 stack, 0 drops, 0 replays!)
            #pragma unroll 1
            for (uint q = 0u; q < 4u; q++) {
                uint ps = q >> 1;
                uint u = t + ((q & 1u) << 7);
                uint pu = (uint)pk[ps][u];
                if (pu <= half_T) {
                    uint nv = u_buf.b.bend[ps][(half_T - pu) >> 7];
                    uint other_pk0 = ps ^ 1u;
                    for (uint iv = 0u; iv < nv; iv++) {
                        uint v = (uint)v_sorted[ps][iv];
                        uint s_half = pu + (uint)pk[ps + 2u][v];
                        if (s_half <= half_T) {
                            for (uint j = by_head[(v - u) & 255u] & 0xFFFFu; j < 256u; j = (uint)by_next[j]) {
                                uint rd = (uint)row_d[ps][j];
                                uint s_other = (uint)pk[other_pk0][(u + rd) & 255u]
                                             + (uint)pk[other_pk0 + 2u][(u + (rd >> 8)) & 255u];
                                if ((ps == 0u || s_other > half_T) && (s_half + s_other <= thresh_hi)) {
                                    float gate = -(float)(s_half + s_other) * (1.0f / 512.0f);
                                    if (gate >= gate_thresh) {
                                        uint x = (j - (2u + ps)) & 255u;
                                        uint z = (u - (uint)idx0[j]) & 255u;
                                        eval_s8_stream(x, z, gate, s8_thresh, &oct0, idx0, idx1, kernel_4col,
                                                       sidx, out_len, out_hits, max_hits, overflow_flags, ovf_slot);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint nh = min(tcnt[2], 64u);
        for (uint i = t; i < nh; i += 128u) {
            uint hb = hit_buf[i];
            float gate = -(float)(hb >> 16) * (1.0f / 512.0f);
            if (gate >= gate_thresh) {
                eval_s8_stream((hb >> 8) & 255u, hb & 255u, gate, s8_thresh, &oct0, idx0, idx1, kernel_4col,
                               sidx, out_len, out_hits, max_hits, overflow_flags, ovf_slot);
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
            float gx0 = grad_x(h0), gx1 = grad_x(h1);
            float gy0 = grad_y(h0), gy1 = grad_y(h1);
            float gz0 = grad_z(h0), gz1 = grad_z(h1);
            float gx = fma(wy, gx1 - gx0, gx0);
            float by = fma(wy, dy1 * gy1 - dy0 * gy0, dy0 * gy0);
            float gz = fma(wy, gz1 - gz0, gz0);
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

inline float eval_1d_face(float fxr, float ss, float ga, float ba, float gb, float bb) {
    float l = fma(fxr, ga, ba);
    float r = fma(fxr - 1.0f, gb, bb);
    return fma(ss, r - l, l);
}

// -----------------------------------------------------------------------------
// Stage 3 (A01) SPECIALIZED FAST PATH for exact Stack-A geometry (dx0=0.25, dx1=0.50):
// - ZERO floor(), ZERO smoothstep_f(), ZERO warp divergence inside the entire 8-col loop!
// - Only 4 Octave-0A face loads across all 8 columns; Octave-1A cell transitions driven by
//   warp-uniform `carry = (f_even >= 0.5f)`!
// -----------------------------------------------------------------------------
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_a01_ulb(
    __global uint *stats,
    __global const Hit0 *hits,
    uint max_hits,
    __global const ImprovedNoise *octs_0,
    __global const ImprovedNoise *octs_1,
    uint min_c128,
    uint min_256,
    __global Hit0 *out_hits,
    uint max_out
) {
    __global uint *out_len = &stats[2];
    __global uint *overflow_flags = &stats[8];
    __local NodeTab s_nodes[8];
    __local uint s_cnt[8][32];

    uint tid = get_local_id(0);
    uint w = tid >> 5;
    uint lane = tid & 31u;
    uint z_idx = lane >> 1;
    uint dir_pos = lane & 1u;

    // Compile-time exact Octave-0A Z geometry (dx0 = 0.25, z0_min = nz_i + 0.625)
    uint qz0 = 5u + (z_idx << 1);
    uint zn0 = qz0 >> 3;
    float fzr0 = (float)(qz0 & 7u) * 0.125f;
    float fz0 = smoothstep_f(fzr0);

    float fx0_a = dir_pos ? 0.625f : 0.375f;
    float ss0_a = dir_pos ? 0.7247924805f : 0.2752075195f;
    float fx0_b = dir_pos ? 0.875f : 0.125f;
    float ss0_b = dir_pos ? 0.9839477539f : 0.0160522461f;
    float fx0_c = 1.0f - fx0_b;
    float ss0_c = 1.0f - ss0_b;
    float fx0_d = 1.0f - fx0_a;
    float ss0_d = 1.0f - ss0_a;

    uint hits_len = min(stats[1], max_hits);
    uint num_blocks = get_num_groups(0);
    uint total_chunks = (hits_len + 7u) >> 3;

    for (uint chunk = get_group_id(0); chunk < total_chunks; chunk += num_blocks) {
        uint hi = (chunk << 3) + w;
        bool active = hi < hits_len;
        Hit0 h;
        h.seed_idx = 0u;
        h.packed_nx_nz = 0u;
        h.score = 0.0f;

        float fzr1 = 0.0f, fz1 = 0.0f;
        uint zn1 = 0u, carry = 0u;
        float f_even = 0.0f, f_odd = 0.0f, ss_even = 0.0f, ss_odd = 0.0f;

        if (active) {
            h = hits[hi];
            __global const ImprovedNoise *oct0 = &octs_0[h.seed_idx];
            __global const ImprovedNoise *oct1 = &octs_1[h.seed_idx];
            int nx_i = (int)(h.packed_nx_nz >> 8);
            int nz_i = (int)(h.packed_nx_nz & 255u);

            float x1_min = fma((float)nx_i + 0.625f - oct0->xo, 2.0f, oct1->xo);
            float z1_min = fma((float)nz_i + 0.625f - oct0->zo, 2.0f, oct1->zo);
            int ix1_base = (int)floor(x1_min);
            int iz1_base = (int)floor(z1_min);

            build_nodes_global(&s_nodes[w], oct0, oct1, lane, nx_i, nz_i, ix1_base, iz1_base);

            float z1c = fma((float)z_idx, 0.5f, z1_min);
            int iz1 = (int)floor(z1c);
            fzr1 = z1c - (float)iz1;
            fz1 = smoothstep_f(fzr1);
            zn1 = (uint)(iz1 - iz1_base);

            f_even = x1_min - (float)ix1_base;
            carry = (f_even >= 0.5f) ? 1u : 0u;
            f_odd = carry ? (f_even - 0.5f) : (f_even + 0.5f);
            ss_even = smoothstep_f(f_even);
            ss_odd = smoothstep_f(f_odd);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint local_cnt = 0u;
        float a_ga = 0.0f, a_ba = 0.0f, a_gb = 0.0f, a_bb = 0.0f;
        float b_ga = 0.0f, b_ba = 0.0f, b_gb = 0.0f, b_bb = 0.0f;
        uint p1_cur = 0u;
        float fx1_0 = dir_pos ? f_even : f_odd;
        float ss1_0 = dir_pos ? ss_even : ss_odd;
        float fx1_1 = dir_pos ? f_odd : f_even;
        float ss1_1 = dir_pos ? ss_odd : ss_even;

        if (active) {
            __local const NodeTab *nodes = &s_nodes[w];
            float gf, bf;

            // Center 4 columns (k=0..3): ZERO floor(), ZERO smoothstep_f()!
            node_face_o0(nodes, 2u, zn0, fzr0, fz0, &a_ga, &a_ba);
            node_face_o0(nodes, 3u, zn0, fzr0, fz0, &a_gb, &a_bb);
            p1_cur = dir_pos ? 4u : (3u + carry);
            node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &b_ga, &b_ba);
            node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &b_gb, &b_bb);

            // k = 0
            float n0 = eval_1d_face(fx0_a, ss0_a, a_ga, a_ba, a_gb, a_bb);
            float n1 = eval_1d_face(fx1_0, ss1_0, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;

            // k = 1 (Oct 0A same cell; Oct 1A shifts iff carry == 1)
            if (carry != 0u) {
                if (dir_pos) { p1_cur++; node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &gf, &bf); b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                else         { p1_cur--; node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &gf, &bf); b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
            }
            n0 = eval_1d_face(fx0_b, ss0_b, a_ga, a_ba, a_gb, a_bb);
            n1 = eval_1d_face(fx1_1, ss1_1, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;

            // k = 2 (Oct 0A shifts 1 face; Oct 1A shifts iff carry == 0)
            node_face_o0(nodes, dir_pos ? 4u : 1u, zn0, fzr0, fz0, &gf, &bf);
            if (dir_pos) { a_ga = a_gb; a_ba = a_bb; a_gb = gf; a_bb = bf; }
            else         { a_gb = a_ga; a_bb = a_ba; a_ga = gf; a_ba = bf; }
            if (carry == 0u) {
                if (dir_pos) { p1_cur++; node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &gf, &bf); b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                else         { p1_cur--; node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &gf, &bf); b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
            }
            n0 = eval_1d_face(fx0_c, ss0_c, a_ga, a_ba, a_gb, a_bb);
            n1 = eval_1d_face(fx1_0, ss1_0, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;

            // k = 3 (Oct 0A same cell; Oct 1A shifts iff carry == 1)
            if (carry != 0u) {
                if (dir_pos) { p1_cur++; node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &gf, &bf); b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                else         { p1_cur--; node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &gf, &bf); b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
            }
            n0 = eval_1d_face(fx0_d, ss0_d, a_ga, a_ba, a_gb, a_bb);
            n1 = eval_1d_face(fx1_1, ss1_1, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;
        }
        s_cnt[w][lane] = local_cnt;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lane < 8u) {
            s_cnt[w][lane] += s_cnt[w][lane + 8u] + s_cnt[w][lane + 16u] + s_cnt[w][lane + 24u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint c128 = s_cnt[w][0] + s_cnt[w][1] + s_cnt[w][2] + s_cnt[w][3]
                  + s_cnt[w][4] + s_cnt[w][5] + s_cnt[w][6] + s_cnt[w][7];
        bool do_outer = active && (c128 >= min_c128);

        if (do_outer) {
            __local const NodeTab *nodes = &s_nodes[w];
            float gf, bf;

            // k = 4 (Oct 0A STILL same cell; Oct 1A shifts iff carry == 0)
            if (carry == 0u) {
                if (dir_pos) { p1_cur++; node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &gf, &bf); b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                else         { p1_cur--; node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &gf, &bf); b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
            }
            float n0 = eval_1d_face(fx0_a, ss0_a, a_ga, a_ba, a_gb, a_bb);
            float n1 = eval_1d_face(fx1_0, ss1_0, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;

            // k = 5 (Oct 0A same cell; Oct 1A shifts iff carry == 1)
            if (carry != 0u) {
                if (dir_pos) { p1_cur++; node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &gf, &bf); b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                else         { p1_cur--; node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &gf, &bf); b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
            }
            n0 = eval_1d_face(fx0_b, ss0_b, a_ga, a_ba, a_gb, a_bb);
            n1 = eval_1d_face(fx1_1, ss1_1, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;

            // k = 6 (Oct 0A shifts final face; Oct 1A shifts iff carry == 0)
            node_face_o0(nodes, dir_pos ? 5u : 0u, zn0, fzr0, fz0, &gf, &bf);
            if (dir_pos) { a_ga = a_gb; a_ba = a_bb; a_gb = gf; a_bb = bf; }
            else         { a_gb = a_ga; a_bb = a_ba; a_ga = gf; a_ba = bf; }
            if (carry == 0u) {
                if (dir_pos) { p1_cur++; node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &gf, &bf); b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                else         { p1_cur--; node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &gf, &bf); b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
            }
            n0 = eval_1d_face(fx0_c, ss0_c, a_ga, a_ba, a_gb, a_bb);
            n1 = eval_1d_face(fx1_0, ss1_0, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;

            // k = 7 (Oct 0A same cell; Oct 1A shifts iff carry == 1)
            if (carry != 0u) {
                if (dir_pos) { p1_cur++; node_face_o1(nodes, p1_cur + 1u, zn1, fzr1, fz1, &gf, &bf); b_ga = b_gb; b_ba = b_bb; b_gb = gf; b_bb = bf; }
                else         { p1_cur--; node_face_o1(nodes, p1_cur, zn1, fzr1, fz1, &gf, &bf); b_gb = b_ga; b_bb = b_ba; b_ga = gf; b_ba = bf; }
            }
            n0 = eval_1d_face(fx0_d, ss0_d, a_ga, a_ba, a_gb, a_bb);
            n1 = eval_1d_face(fx1_1, ss1_1, b_ga, b_ba, b_gb, b_bb);
            local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u;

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
                    atomic_or(&overflow_flags[2], 1u);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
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
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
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
    __local uint sp[64][32];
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

    float n000 = grad_dot_f(h000, fxr, fyr, fzr);
    float n100 = grad_dot_f(h100, fx1, fyr, fzr);
    float n010 = grad_dot_f(h010, fxr, fy1, fzr);
    float n110 = grad_dot_f(h110, fx1, fy1, fzr);
    float n001 = grad_dot_f(h001, fxr, fyr, fz1);
    float n101 = grad_dot_f(h101, fx1, fyr, fz1);
    float n011 = grad_dot_f(h011, fxr, fy1, fz1);
    float n111 = grad_dot_f(h111, fx1, fy1, fz1);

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
                    float inv_ws = 1.0f / ws;
                    float rcx = sx * inv_ws;
                    float rcz = sz * inv_ws;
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
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void init_01b_ulb(
    __global const ulong *seeds,
    __global const uint *elite_a_sidx,
    __global const uint *stats,
    uint max_elite,
    __global ImprovedNoise *out_0b,
    __global ImprovedNoise *out_1b
) {
    __local uint sp[64][32];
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
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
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
    __local uint sp[64][32];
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
    float cell_b = CELL_B;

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
                    float inv_ws = 1.0f / ws;
                    float rcx = sx * inv_ws;
                    float rcz = sz * inv_ws;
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
