#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable

#define XRSR_MIX1         0xbf58476d1ce4e5b9UL
#define XRSR_MIX2         0x94d049bb133111ebUL
#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL

#define NSEED 64u
#define SURV_CAP 2048u
#ifndef ONLY_NEG
#define ONLY_NEG 0
#endif
#define SINGLE_SIGN (ONLY_POS || ONLY_NEG)
#ifndef Q_W0
#define Q_W0 0.75f
#endif
#ifndef Q_W1
#define Q_W1 0.25f
#endif
#ifndef TOP_K
#define TOP_K 6
#endif
#ifndef PV_ONLY
#define PV_ONLY 0
#endif
#ifndef SEC_FILTER
#define SEC_FILTER 0
#endif
#ifndef HAS_SEC2
#define HAS_SEC2 0
#endif
#ifndef OCT0_DOM
#define OCT0_DOM 0
#endif

#define STR1(x) #x
#define STR(x) STR1(x)

inline ulong mix64(ulong a) {
    a = (a ^ (a >> 30)) * XRSR_MIX1;
    a = (a ^ (a >> 27)) * XRSR_MIX2;
    return a ^ (a >> 31);
}

// Inline PTX 3-IMAD SplitMix64 (20 SASS ops vs 32+ generic 64-bit OpenCL multiply!)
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
        "  xor.b32        nl_lo, r1_lo, " STR(GATE_NOISE_LO_LO) ";\n\t"
        "  xor.b32        nl_hi, r1_hi, " STR(GATE_NOISE_LO_HI) ";\n\t"
        "  xor.b32        nh_lo, r2_lo, " STR(GATE_NOISE_HI_LO) ";\n\t"
        "  xor.b32        nh_hi, r2_hi, " STR(GATE_NOISE_HI_HI) ";\n\t"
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
    return (float)((r >> 32) & 0xFFFFFFUL) * 5.9604645e-8f;
}

inline float phase_err_ext(float yo) {
    return yo - 0.5f;
}

inline float phase_err_flat(float yo) {
    return (yo < 0.5f) ? yo : (1.0f - yo);
}

inline float smoothstep_f(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float grad_dot_xor(uchar h, float x, float y, float z) {
    uint hh = h & 15u;
    float u = ((0x50FFu >> hh) & 1u) ? x : y;
    float v = ((0x500Fu >> hh) & 1u) ? y : z;
    uint su = ((0xEAAAu >> hh) & 1u) << 31;
    uint sv = ((0x8CCCu >> hh) & 1u) << 31;
    return as_float(as_uint(u) ^ su) + as_float(as_uint(v) ^ sv);
}

typedef struct __attribute__((aligned(16))) {
    uchar p[256];
    float xo;
    float yo;
    float zo;
    float pad;
} ImprovedNoise;

typedef struct __attribute__((aligned(8))) {
    ulong seed;
    int block_x;
    int block_z;
    float score;
    uint sign_flag; // 0 = NEG (-), 1 = POS (+)
} GpuCrtColl;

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

inline void eval_q_exact(
    ulong ss,
    float q_max,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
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

    ulong nr_lo = r1 ^ GATE_NOISE_LO;
    ulong nr_hi = r2 ^ GATE_NOISE_HI;
    ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fas_hi = xrsr_next(&nr_lo, &nr_hi);
    xrsr_advance(&fas_lo, &fas_hi);

#if FLAT_W
    float d0a = phase_err_flat(yo_mod1_direct(fas_lo, fas_hi, h0s_lo, h0s_hi));
    float d1a = phase_err_flat(yo_mod1_direct(fas_lo, fas_hi, h1s_lo, h1s_hi));
    float qa = d0a * d0a + d1a * d1a;
#else
    float d0a = phase_err_ext(yo_mod1_direct(fas_lo, fas_hi, h0s_lo, h0s_hi));
    float d1a = phase_err_ext(yo_mod1_direct(fas_lo, fas_hi, h1s_lo, h1s_hi));
    float qa = (float)Q_W0 * d0a * d0a + (float)Q_W1 * d1a * d1a;
#endif
    if (qa >= q_max) return;

    ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
    xrsr_advance(&fbs_lo, &fbs_hi);

#if FLAT_W
    float d0b = phase_err_flat(yo_mod1_direct(fbs_lo, fbs_hi, h0s_lo, h0s_hi));
    float d1b = phase_err_flat(yo_mod1_direct(fbs_lo, fbs_hi, h1s_lo, h1s_hi));
    float q = qa + d0b * d0b + d1b * d1b;
#else
    float d0b = phase_err_ext(yo_mod1_direct(fbs_lo, fbs_hi, h0s_lo, h0s_hi));
    float d1b = phase_err_ext(yo_mod1_direct(fbs_lo, fbs_hi, h1s_lo, h1s_hi));
    float q = qa + (float)Q_W0 * d0b * d0b + (float)Q_W1 * d1b * d1b;
#endif
    if (q < q_max) {
        uint idx = atomic_inc(out_len);
        if (idx < max_out) {
            out_seeds[idx] = seed;
        } else {
            atomic_or(&overflow_flags[0], 2u);
        }
    }
}

// Kernel 1: Ultra-fast Stage-0 phase filter (inline PTX + 8 KiB shared-memory bit LUT + 2-op shf.r.wrap!).
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_q1_dual(
    ulong s0,
    float q_max,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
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
                    ulong ss = s0 + ((gbase + (ulong)tid) * (ulong)NSEED + (ulong)((hi_blk << 5) | k)) * XRSR_GOLDEN_RATIO;
                    eval_q_exact(ss, q_max, out_seeds, out_len, max_out,
                                 h0s_lo, h0s_hi, h1s_lo, h1s_hi, overflow_flags);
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
        eval_q_exact(ss, q_max, out_seeds, out_len, max_out,
                     h0s_lo, h0s_hi, h1s_lo, h1s_hi, overflow_flags);
    }
}

// ZERO-bank-conflict private-bank shared-memory Fisher-Yates (8 KB/block -> 12 blocks/SM!).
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

// Kernel 2: Initialize Oct 0A, 0B, 1A, 1B of SCAN_NOISE in zero-bank-conflict private-bank SMEM (32 threads).
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void init_0ab_dual(
    __global const ulong *seeds,
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global ImprovedNoise *out_0a,
    __global ImprovedNoise *out_0b,
    __global ImprovedNoise *out_1a,
    __global ImprovedNoise *out_1b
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
    ulong nr_lo = r1 ^ SCAN_NOISE_LO;
    ulong nr_hi = r2 ^ SCAN_NOISE_HI;
    ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fa_hi = xrsr_next(&nr_lo, &nr_hi);
    ulong fb_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fb_hi = xrsr_next(&nr_lo, &nr_hi);

    init_noise_smem(sp, lane, fa_lo ^ SCAN_OCT0_LO, fa_hi ^ SCAN_OCT0_HI, &out_0a[idx]);
    init_noise_smem(sp, lane, fb_lo ^ SCAN_OCT0_LO, fb_hi ^ SCAN_OCT0_HI, &out_0b[idx]);
    init_noise_smem(sp, lane, fa_lo ^ SCAN_OCT1_LO, fa_hi ^ SCAN_OCT1_HI, &out_1a[idx]);
    init_noise_smem(sp, lane, fb_lo ^ SCAN_OCT1_LO, fb_hi ^ SCAN_OCT1_HI, &out_1b[idx]);
}

__constant float BAS2[3] = { 0.25f, 0.50f, 0.25f };
__constant float DIS2[3] = { 0.07142857142857142f, 0.0f, -0.07142857142857142f };
__constant float GX16[16] = { 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0 };
__constant float GY16[16] = { 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1 };
__constant float GZ16[16] = { 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1 };

inline int center_mod_331_i(int m) {
    int r = m % 331;
    if (r < 0) r += 331;
    return (r > 165) ? (r - 331) : r;
}

#if SINGLE_SIGN
#define HI_CAP 48u
#define LO_CAP 112u
#else
#define HI_CAP 40u
#define LO_CAP 96u
#endif
#define PRE_CAP 1024u
#define CAND_COLL_CAP 512u

typedef struct {
    float row[6][256];
    float ring[8][256];
    uint tiles_p[1024];
#if !SINGLE_SIGN
    uint tiles_n[1024];
#endif
    volatile uint hist[32];
} ScanScratch;

typedef struct {
    ImprovedNoise s0a, s0b, s1a, s1b;
#if SEC_FILTER
    ImprovedNoise sec[8]; // [0..3] = sec1 (0a,0b,1a,1b), [4..7] = sec2 (0a,0b,1a,1b)
#endif
    int pre_x[PRE_CAP];
    int pre_z[PRE_CAP];
    int cand_x[CAND_COLL_CAP];
    int cand_z[CAND_COLL_CAP];
    float cand_sc[CAND_COLL_CAP];
    float top_s[TOP_K];
    int top_x[TOP_K];
    int top_z[TOP_K];
    volatile uint n_pre;
    volatile uint n_cand;
} CrtScratch;

typedef union {
    ScanScratch scan;
    CrtScratch crt;
} SharedWork;

// Exact zero-bias 32-bin histogram top-K selection over ALL 1024 torus tiles (O(4) ops/thread, 0 scanline bias!).
// Guarantees every elite basin across bx=0..31 enters out_hi/out_lo regardless of how low hi_cut/lo_cut is set!
inline void finalize_tiles_topk(
    uint tid,
    __local const uint *tiles,
    uint hi_q,
    uint lo_q,
    __local volatile uint *hist,
    __local uint *out_hi, __local volatile uint *n_hi,
    __local uint *out_lo, __local volatile uint *n_lo
) {
    if (tid < 32u) hist[tid] = 0u;
    if (tid == 0u) { *n_hi = 0u; *n_lo = 0u; }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint tv[4], tq[4], tb[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint v = tiles[tid + k * 256u];
        uint q = v >> 16;
        tv[k] = v;
        tq[k] = q;
        if (q >= lo_q) {
            uint b = min((q - lo_q) >> 9, 31u);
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

    // Pass 1: strictly above cutoff bin (guaranteed top-K, never crowded by cutoff bin!)
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint b = tb[k];
        if (b == 255u) continue;
        if (tq[k] >= hi_q && b > b_hi) {
            uint idx = atomic_inc(n_hi);
            if (idx < HI_CAP) out_hi[idx] = tv[k];
        }
        if (b > b_lo) {
            uint idx = atomic_inc(n_lo);
            if (idx < LO_CAP) out_lo[idx] = tv[k];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: fill remaining slots from the cutoff bin itself
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint b = tb[k];
        if (b == 255u) continue;
        if (tq[k] >= hi_q && b == b_hi) {
            uint idx = atomic_inc(n_hi);
            if (idx < HI_CAP) out_hi[idx] = tv[k];
        }
        if (b == b_lo) {
            uint idx = atomic_inc(n_lo);
            if (idx < LO_CAP) out_lo[idx] = tv[k];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

inline void scan_octave_basins_fast(
    __global const ImprovedNoise *oct,
    uint tid,
    float lo_cut,
    uint elite_q,
    uint hi_q,
    uint lo_q,
    __local uchar *lp,
    __local ScanScratch *sc,
    __local uint *out_hi_p, __local volatile uint *n_hi_p,
    __local uint *out_lo_p, __local volatile uint *n_lo_p
#if !SINGLE_SIGN
    , __local uint *out_hi_n, __local volatile uint *n_hi_n,
    __local uint *out_lo_n, __local volatile uint *n_lo_n
#endif
) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 64u) ((__local uint *)lp)[tid] = ((__global const uint *)oct)[tid];
    (void)elite_q;
    float yo = oct->yo;
    barrier(CLK_LOCAL_MEM_FENCE);

    int ny = (int)floor(yo);
    float t = yo - (float)ny;
    float f = smoothstep_f(t);

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 3; j++) {
        uint g = lp[(tid + j) & 255u] & 15u;
        sx += BAS2[j] * GX16[g];
        sy += BAS2[j] * GY16[g];
        sz += DIS2[j] * GZ16[g];
    }
    #pragma unroll
    for (uint i = 0; i < 3; i++) {
        sc->row[2u * i][tid]      = (1.0f - f) * (DIS2[i] * sx + BAS2[i] * (t * sy + sz));
        sc->row[2u * i + 1u][tid] = f          * (DIS2[i] * sx + BAS2[i] * ((t - 1.0f) * sy + sz));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Prime sliding 3-row lp[] state for xm = 254, 255
    uint a0 = (lp[254u] + (uint)ny) & 255u;
    uint a1 = (lp[255u] + (uint)ny) & 255u;
    uint a2 = (lp[0u]   + (uint)ny) & 255u;
    uint c0 = lp[a0], c1 = lp[(a0 + 1u) & 255u];
    uint c2 = lp[a1], c3 = lp[(a1 + 1u) & 255u];
    uint c4 = lp[a2], c5 = lp[(a2 + 1u) & 255u];

    float v254 =
        sc->row[0][(c0 + tid) & 255u] + sc->row[1][(c1 + tid) & 255u] +
        sc->row[2][(c2 + tid) & 255u] + sc->row[3][(c3 + tid) & 255u] +
        sc->row[4][(c4 + tid) & 255u] + sc->row[5][(c5 + tid) & 255u];
    sc->ring[0][tid] = v254;

    c0 = c2; c1 = c3; c2 = c4; c3 = c5;
    uint an = (lp[1u] + (uint)ny) & 255u;
    c4 = lp[an]; c5 = lp[(an + 1u) & 255u];
    float v255 =
        sc->row[0][(c0 + tid) & 255u] + sc->row[1][(c1 + tid) & 255u] +
        sc->row[2][(c2 + tid) & 255u] + sc->row[3][(c3 + tid) & 255u] +
        sc->row[4][(c4 + tid) & 255u] + sc->row[5][(c5 + tid) & 255u];
    sc->ring[1][tid] = v255;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint z1 = (tid + 1u) & 255u;
    uint z2 = (tid + 2u) & 255u;
    float s_m2 = v254 + sc->ring[0][z2];
    float s_m1 = v255 + sc->ring[1][z2];
    float c_m1 = sc->ring[1][z1];
    barrier(CLK_LOCAL_MEM_FENCE);

    const float lo_thresh = lo_cut - (1.0f / 65535.0f);
    for (uint bx = 0u; bx < 32u; bx++) {
        uint x_base = bx * 8u;
        #pragma unroll
        for (uint r = 0u; r < 8u; r++) {
            c0 = c2; c1 = c3; c2 = c4; c3 = c5;
            uint ax = (lp[(x_base + r + 2u) & 255u] + (uint)ny) & 255u;
            c4 = lp[ax]; c5 = lp[(ax + 1u) & 255u];
            sc->ring[r][tid] =
                sc->row[0][(c0 + tid) & 255u] + sc->row[1][(c1 + tid) & 255u] +
                sc->row[2][(c2 + tid) & 255u] + sc->row[3][(c3 + tid) & 255u] +
                sc->row[4][(c4 + tid) & 255u] + sc->row[5][(c5 + tid) & 255u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float best_sp = lo_thresh;
        uint best_px = 0u;
#if !SINGLE_SIGN
        float best_sn = -lo_thresh;
        uint best_nx = 0u;
#endif
        #pragma unroll
        for (uint r = 0u; r < 8u; r++) {
            uint x4 = (x_base + r + 254u) & 255u;
            float s_cur = sc->ring[r][tid] + sc->ring[r][z2];
            float v4 = 0.25f * (s_m2 + s_cur);
            float c58 = 0.58f * c_m1;
            s_m2 = s_m1; s_m1 = s_cur; c_m1 = sc->ring[r][z1];
#if ONLY_NEG
            float sp = fmax(-v4, -c58);
#else
            float sp = fmax(v4, c58);
#endif
            if (sp > best_sp) { best_sp = sp; best_px = x4; }
#if !SINGLE_SIGN
            float sn = fmin(v4, c58);
            if (sn < best_sn) { best_sn = sn; best_nx = x4; }
#endif
        }

        uint best_p = (best_sp > lo_thresh)
            ? (((uint)fmin(best_sp * 65535.0f, 65535.0f) << 16) | (best_px << 8) | tid)
            : 0u;
        uint tmp;
        asm("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_p)); best_p = max(best_p, tmp);
        asm("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_p)); best_p = max(best_p, tmp);
        asm("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_p)); best_p = max(best_p, tmp);
#if !SINGLE_SIGN
        uint best_n = (best_sn < -lo_thresh)
            ? (((uint)fmin((-best_sn) * 65535.0f, 65535.0f) << 16) | (best_nx << 8) | tid)
            : 0u;
        asm("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_n)); best_n = max(best_n, tmp);
        asm("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_n)); best_n = max(best_n, tmp);
        asm("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=r"(tmp) : "r"(best_n)); best_n = max(best_n, tmp);
#endif

        if ((tid & 7u) == 0u) {
            uint slot = (bx << 5) | (tid >> 3);
            sc->tiles_p[slot] = best_p;
#if !SINGLE_SIGN
            sc->tiles_n[slot] = best_n;
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    finalize_tiles_topk(tid, sc->tiles_p, hi_q, lo_q, sc->hist,
                        out_hi_p, n_hi_p, out_lo_p, n_lo_p);
#if !SINGLE_SIGN
    finalize_tiles_topk(tid, sc->tiles_n, hi_q, lo_q, sc->hist,
                        out_hi_n, n_hi_n, out_lo_n, n_lo_n);
#endif
}

#if SEC_FILTER
inline void init_noise_local(__local ImprovedNoise *dst, ulong lo, ulong hi) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    dst->xo = xrsr_next_float(&lo, &hi) * 256.0f;
    dst->yo = xrsr_next_float(&lo, &hi) * 256.0f;
    dst->zo = xrsr_next_float(&lo, &hi) * 256.0f;
    for (uint i = 0u; i < 256u; i++) dst->p[i] = (uchar)i;
    for (uint i = 0u; i < 255u; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        uchar b = dst->p[i];
        dst->p[i] = dst->p[i + j];
        dst->p[i + j] = b;
    }
}

inline void init_sec_noises_wg(ulong seed, uint tid, __local ImprovedNoise sec[8]) {
    uint needed = HAS_SEC2 ? 8u : 4u;
    if (tid < needed) {
        ulong ss = seed ^ XRSR_SILVER_RATIO;
        ulong l = mix64(ss);
        ulong h = mix64(ss + XRSR_GOLDEN_RATIO);
        ulong r1 = rol64(l + h, 17) + l;
        ulong hx = h ^ l;
        ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;

        bool is2 = (tid >= 4u);
        uint slot = tid & 3u;
        ulong nr_lo = r1 ^ (is2 ? SEC2_NOISE_LO : SEC1_NOISE_LO);
        ulong nr_hi = r2 ^ (is2 ? SEC2_NOISE_HI : SEC1_NOISE_HI);
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = xrsr_next(&nr_lo, &nr_hi);
        ulong fb_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fb_hi = xrsr_next(&nr_lo, &nr_hi);
        ulong f_lo = ((slot & 1u) == 0u) ? fa_lo : fb_lo;
        ulong f_hi = ((slot & 1u) == 0u) ? fa_hi : fb_hi;
        ulong o_lo = (slot < 2u) ? (is2 ? SEC2_OCT0_LO : SEC1_OCT0_LO) : (is2 ? SEC2_OCT1_LO : SEC1_OCT1_LO);
        ulong o_hi = (slot < 2u) ? (is2 ? SEC2_OCT0_HI : SEC1_OCT0_HI) : (is2 ? SEC2_OCT1_HI : SEC1_OCT1_HI);
        init_noise_local(&sec[tid], f_lo ^ o_lo, f_hi ^ o_hi);
    }
}

inline float sec_axis_bonus(float v, float lo, float hi) {
    bool has_lo = lo > -5.0f;
    bool has_hi = hi < 5.0f;
    float d;
    if (has_lo && has_hi) {
        d = fmin(v - (lo + 0.22f), (hi - 0.22f) - v);
    } else if (has_lo) {
        d = v - (lo + 0.22f);
    } else if (has_hi) {
        d = (hi - 0.22f) - v;
    } else {
        return 0.0f;
    }
    if (d >= 0.0f) return 0.28f + fmin(d * 0.35f, 0.24f);
    if (d >= -0.24f) return 0.14f * (1.0f + d * (1.0f / 0.24f));
    return -0.25f;
}

inline float sec_climate_bonus(__local const ImprovedNoise sec[8], int bx, int bz) {
    float qx = (float)bx * 0.25f;
    float qz = (float)bz * 0.25f;
    float v1 = 0.0f;
    {
        int iy; float fr, fy;
        iy = (int)floor(sec[0].yo); fr = sec[0].yo - (float)iy; fy = smoothstep_f(fr);
        v1 += eval_p_smem_y(&sec[0], qx * (float)SEC1_IF0_A + sec[0].xo, iy, fr, fy, qz * (float)SEC1_IF0_A + sec[0].zo) * (float)SEC1_VF0;
        iy = (int)floor(sec[1].yo); fr = sec[1].yo - (float)iy; fy = smoothstep_f(fr);
        v1 += eval_p_smem_y(&sec[1], qx * (float)SEC1_IF0_B + sec[1].xo, iy, fr, fy, qz * (float)SEC1_IF0_B + sec[1].zo) * (float)SEC1_VF0;
        iy = (int)floor(sec[2].yo); fr = sec[2].yo - (float)iy; fy = smoothstep_f(fr);
        v1 += eval_p_smem_y(&sec[2], qx * (float)SEC1_IF1_A + sec[2].xo, iy, fr, fy, qz * (float)SEC1_IF1_A + sec[2].zo) * (float)SEC1_VF1;
        iy = (int)floor(sec[3].yo); fr = sec[3].yo - (float)iy; fy = smoothstep_f(fr);
        v1 += eval_p_smem_y(&sec[3], qx * (float)SEC1_IF1_B + sec[3].xo, iy, fr, fy, qz * (float)SEC1_IF1_B + sec[3].zo) * (float)SEC1_VF1;
    }
    float bonus = sec_axis_bonus(v1, (float)SEC1_MIN, (float)SEC1_MAX);
#if HAS_SEC2
    float v2 = 0.0f;
    {
        int iy; float fr, fy;
        iy = (int)floor(sec[4].yo); fr = sec[4].yo - (float)iy; fy = smoothstep_f(fr);
        v2 += eval_p_smem_y(&sec[4], qx * (float)SEC2_IF0_A + sec[4].xo, iy, fr, fy, qz * (float)SEC2_IF0_A + sec[4].zo) * (float)SEC2_VF0;
        iy = (int)floor(sec[5].yo); fr = sec[5].yo - (float)iy; fy = smoothstep_f(fr);
        v2 += eval_p_smem_y(&sec[5], qx * (float)SEC2_IF0_B + sec[5].xo, iy, fr, fy, qz * (float)SEC2_IF0_B + sec[5].zo) * (float)SEC2_VF0;
        iy = (int)floor(sec[6].yo); fr = sec[6].yo - (float)iy; fy = smoothstep_f(fr);
        v2 += eval_p_smem_y(&sec[6], qx * (float)SEC2_IF1_A + sec[6].xo, iy, fr, fy, qz * (float)SEC2_IF1_A + sec[6].zo) * (float)SEC2_VF1;
        iy = (int)floor(sec[7].yo); fr = sec[7].yo - (float)iy; fy = smoothstep_f(fr);
        v2 += eval_p_smem_y(&sec[7], qx * (float)SEC2_IF1_B + sec[7].xo, iy, fr, fy, qz * (float)SEC2_IF1_B + sec[7].zo) * (float)SEC2_VF1;
    }
    bonus += sec_axis_bonus(v2, (float)SEC2_MIN, (float)SEC2_MAX);
#endif
    return bonus;
}
#endif

// Fast zero-stack bounded CRT collector + 1-pt center pre-filter + 16-lane half-warp AB01 4x4 rescorer!
inline void run_crt_sign_ab01(
    ulong seed,
    uint sign_flag,
    uint tid,
    uint hi_q,
    __local CrtScratch *cs,
    int iy0a, float fy0a_r, float fy0a,
    int iy0b, float fy0b_r, float fy0b,
    int iy1a, float fy1a_r, float fy1a,
    int iy1b, float fy1b_r, float fy1b,
    __local const uint *a_hi, uint na_hi,
    __local const uint *a_lo, uint na_lo,
    __local const uint *b_hi, uint nb_hi,
    __local const uint *b_lo, uint nb_lo,
    float sum_min,
    float ab01_min,
    __global GpuCrtColl *out_colls,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
) {
    const float cell_a = (float)CELL_A;
    const float ratio_ba = 331.0f / 337.0f;
    const float inv_256_337 = 337.0f / 256.0f;
    const float step_dx_cells = 256.0f / 337.0f;
    const int tx_max = (int)(30000000.0f / (1024.0f * cell_a)) + 1;
    const float xo_a = cs->s0a.xo, zo_a = cs->s0a.zo;
    const float xo_b = cs->s0b.xo, zo_b = cs->s0b.zo;

    if (tid == 0u) { cs->n_pre = 0u; cs->n_cand = 0u; }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint total1 = na_hi * nb_lo;
    uint total2 = nb_hi * na_lo;
    uint total = total1 + total2;
    const float sgn = (sign_flag != 0u) ? 1.0f : -1.0f;

    const float if0a = (float)IF0_A, if0b = (float)IF0_B;
    const float if1a = (float)IF1_A, if1b = (float)IF1_B;
    const float vf0 = (float)VF0, vf1 = (float)VF1;
    const float x1a_o = cs->s1a.xo, z1a_o = cs->s1a.zo;
    const float x1b_o = cs->s1b.xo, z1b_o = cs->s1b.zo;
    const float eff_ab_cut = OCT0_DOM ? ((float)AB_CUT * 0.45f) : (float)AB_CUT;
    const float c_cut = eff_ab_cut - 0.05f;
    const float w_s1 = OCT0_DOM ? 0.15f : 1.0f;

    #define PRECHECK_SLOT(SV, XV, ZV) do { \
        if ((SV) >= sum_min) { \
            float cx_q = (float)(XV) * 0.25f; \
            float cz_q = (float)(ZV) * 0.25f; \
            float c_val = \
                eval_p_smem_y(&cs->s0a, cx_q * if0a + xo_a, iy0a, fy0a_r, fy0a, cz_q * if0a + zo_a) * vf0 + \
                eval_p_smem_y(&cs->s0b, cx_q * if0b + xo_b, iy0b, fy0b_r, fy0b, cz_q * if0b + zo_b) * vf0 + \
                w_s1 * (eval_p_smem_y(&cs->s1a, cx_q * if1a + x1a_o, iy1a, fy1a_r, fy1a, cz_q * if1a + z1a_o) * vf1 + \
                        eval_p_smem_y(&cs->s1b, cx_q * if1b + x1b_o, iy1b, fy1b_r, fy1b, cz_q * if1b + z1b_o) * vf1); \
            if (sgn * c_val >= c_cut) { \
                uint pi = atomic_inc(&cs->n_pre); \
                if (pi < PRE_CAP) { cs->pre_x[pi] = (XV); cs->pre_z[pi] = (ZV); } \
            } \
        } \
    } while (0)

    // ZERO-STACK scalar register top-4 bounded CRT collisions per thread (or direct PRECHECK on PEAK_W so +-331 wraps never evict!)
    float s0 = -1.0f, s1 = -1.0f, s2 = -1.0f, s3 = -1.0f, min_s = -1.0f;
    int x0 = 0, x1 = 0, x2 = 0, x3 = 0;
    int z0 = 0, z1 = 0, z2 = 0, z3 = 0;

    for (uint p = tid; p < total; p += 256u) {
        uint pa, pb;
        if (p < total1) {
            uint ia = p / nb_lo;
            uint ib = p - ia * nb_lo;
            pa = a_hi[ia];
            pb = b_lo[ib];
        } else {
            uint q = p - total1;
            uint ib = q / na_lo;
            uint ia = q - ib * na_lo;
            pa = a_lo[ia];
            pb = b_hi[ib];
            if ((pa >> 16) >= hi_q && (pb >> 16) >= hi_q) continue;
        }

        float sa = (float)(pa >> 16) * (1.0f / 65535.0f);
        float sb = (float)(pb >> 16) * (1.0f / 65535.0f);
        float ssum = sa + sb;
        if (ssum < sum_min || ssum <= min_s) continue;

        float xa_c = (float)((pa >> 8) & 255u) + 2.0f - xo_a;
        xa_c -= floor(xa_c * (1.0f / 256.0f)) * 256.0f;
        float za_c = (float)(pa & 255u) + 2.0f - zo_a;
        za_c -= floor(za_c * (1.0f / 256.0f)) * 256.0f;

        float xb_b = (float)((pb >> 8) & 255u) + 2.0f - xo_b;
        xb_b -= floor(xb_b * (1.0f / 256.0f)) * 256.0f;
        float zb_b = (float)(pb & 255u) + 2.0f - zo_b;
        zb_b -= floor(zb_b * (1.0f / 256.0f)) * 256.0f;

        float xb_c = xb_b * ratio_ba;
        float zb_c = zb_b * ratio_ba;

        float phi_x = (xb_c - xa_c) * inv_256_337;
        float phi_z = (zb_c - za_c) * inv_256_337;
        int kx_lo = (int)floor(phi_x) - CRT_RAD;
        int kx_hi = (int)ceil(phi_x) + CRT_RAD;
        int kz_lo = (int)floor(phi_z) - CRT_RAD;
        int kz_hi = (int)ceil(phi_z) + CRT_RAD;

        int tx0 = center_mod_331_i(276 * kx_lo);
        int tz0 = center_mod_331_i(276 * kz_lo);
        int nx_k = kx_hi - kx_lo + 1;
        int nz_k = kz_hi - kz_lo + 1;

        uint valid_x = 0u;
        {
            int tx = tx0;
            for (int k = 0; k < nx_k; k++) {
                int cur_tx = tx;
                tx -= 55;
                if (tx < -165) tx += 331;
                float dx_c = ((float)(kx_lo + k) - phi_x) * step_dx_cells;
                float adx = fabs(dx_c);
                if (ssum - 0.008f * adx <= min_s) continue;
#if BOUNDED_30M
                if (abs(cur_tx) <= tx_max) {
                    float mid_x_b = (xa_c + (float)cur_tx * 256.0f - 0.5f * dx_c) * (4.0f * cell_a);
                    if (fabs(mid_x_b) <= 30000000.0f) valid_x |= (1u << (uint)k);
                }
#else
                valid_x |= (1u << (uint)k);
#endif
            }
        }
        if (valid_x == 0u) continue;

        uint valid_z = 0u;
        {
            int tz = tz0;
            for (int k = 0; k < nz_k; k++) {
                int cur_tz = tz;
                tz -= 55;
                if (tz < -165) tz += 331;
                float dz_c = ((float)(kz_lo + k) - phi_z) * step_dx_cells;
                float adz = fabs(dz_c);
                if (ssum - 0.008f * adz <= min_s) continue;
#if BOUNDED_30M
                if (abs(cur_tz) <= tx_max) {
                    float mid_z_b = (za_c + (float)cur_tz * 256.0f - 0.5f * dz_c) * (4.0f * cell_a);
                    if (fabs(mid_z_b) <= 30000000.0f) valid_z |= (1u << (uint)k);
                }
#else
                valid_z |= (1u << (uint)k);
#endif
            }
        }
        if (valid_z == 0u) continue;

        while (valid_x != 0u) {
            uint ik = ctz(valid_x);
            valid_x &= valid_x - 1u;
            int kx = kx_lo + (int)ik;
            int cur_tx = tx0 - 55 * (int)ik;
            while (cur_tx < -165) cur_tx += 331;
            float dx_c = ((float)kx - phi_x) * step_dx_cells;
            float adx = fabs(dx_c);
            float mid_x_b = (xa_c + (float)cur_tx * 256.0f - 0.5f * dx_c) * (4.0f * cell_a);
            int bx_i = (int)rint(mid_x_b);

            uint mz = valid_z;
            while (mz != 0u) {
                uint jk = ctz(mz);
                mz &= mz - 1u;
                int kz = kz_lo + (int)jk;
                float dz_c = ((float)kz - phi_z) * step_dx_cells;
                float csc = ssum - 0.008f * (adx + fabs(dz_c));
                if (csc <= min_s || csc < sum_min) continue;
                int cur_tz = tz0 - 55 * (int)jk;
                while (cur_tz < -165) cur_tz += 331;
                float mid_z_b = (za_c + (float)cur_tz * 256.0f - 0.5f * dz_c) * (4.0f * cell_a);
                int bz_i = (int)rint(mid_z_b);

                if (s0 > 0.0f && abs(bx_i - x0) <= 24000 && abs(bz_i - z0) <= 24000) {
                    if (csc > s0) { s0 = csc; x0 = bx_i; z0 = bz_i; }
                } else if (s1 > 0.0f && abs(bx_i - x1) <= 24000 && abs(bz_i - z1) <= 24000) {
                    if (csc > s1) { s1 = csc; x1 = bx_i; z1 = bz_i; }
                } else if (s2 > 0.0f && abs(bx_i - x2) <= 24000 && abs(bz_i - z2) <= 24000) {
                    if (csc > s2) { s2 = csc; x2 = bx_i; z2 = bz_i; }
                } else if (s3 > 0.0f && abs(bx_i - x3) <= 24000 && abs(bz_i - z3) <= 24000) {
                    if (csc > s3) { s3 = csc; x3 = bx_i; z3 = bz_i; }
                } else {
                    if (s0 <= min_s) { s0 = csc; x0 = bx_i; z0 = bz_i; }
                    else if (s1 <= min_s) { s1 = csc; x1 = bx_i; z1 = bz_i; }
                    else if (s2 <= min_s) { s2 = csc; x2 = bx_i; z2 = bz_i; }
                    else { s3 = csc; x3 = bx_i; z3 = bz_i; }
                }
                min_s = fmin(fmin(s0, s1), fmin(s2, s3));
            }
        }
    }

    PRECHECK_SLOT(s0, x0, z0);
    PRECHECK_SLOT(s1, x1, z1);
    PRECHECK_SLOT(s2, x2, z2);
    PRECHECK_SLOT(s3, x3, z3);
    #undef PRECHECK_SLOT

    barrier(CLK_LOCAL_MEM_FENCE);

    // Stage 2: Compacted 16-lane half-warp parallel 4x4 AB01 evaluation (ZERO warp divergence!)
    uint np = min((uint)cs->n_pre, (uint)PRE_CAP);
    if (np == 0u) return;

    uint half_warp = tid >> 4;
    uint lane16 = tid & 15u;
    uint hmask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    float step_q = cell_a * 0.75f;
    float dx_q = ((float)(lane16 & 3u) - 1.5f) * step_q;
    float dz_q = ((float)(lane16 >> 2) - 1.5f) * step_q;

    for (uint ci = half_warp; ci < np; ci += 16u) {
        float qx = (float)cs->pre_x[ci] * 0.25f + dx_q;
        float qz = (float)cs->pre_z[ci] * 0.25f + dz_q;
        float val =
            eval_p_smem_y(&cs->s0a, qx * if0a + xo_a, iy0a, fy0a_r, fy0a, qz * if0a + zo_a) * vf0 +
            eval_p_smem_y(&cs->s0b, qx * if0b + xo_b, iy0b, fy0b_r, fy0b, qz * if0b + zo_b) * vf0 +
            w_s1 * (eval_p_smem_y(&cs->s1a, qx * if1a + x1a_o, iy1a, fy1a_r, fy1a, qz * if1a + z1a_o) * vf1 +
                    eval_p_smem_y(&cs->s1b, qx * if1b + x1b_o, iy1b, fy1b_r, fy1b, qz * if1b + z1b_o) * vf1);
        float sv = sgn * val;
#if PV_ONLY
        float pv = 1.0f - fabs(3.0f * fabs(val) - 2.0f);
        float vol = fmax(pv - 0.15f, 0.0f);
        float mx_v = eff_ab_cut + vol;
#elif PEAK_W
        float pv = 1.0f - fabs(3.0f * fabs(val) - 2.0f);
        float pv_v = 0.85f * fmax(pv - 0.33f, 0.0f);
        float vol = fmax(fmax(sv - eff_ab_cut, 0.0f), pv_v);
        float mx_v = fmax(sv, eff_ab_cut + pv_v);
#else
        float vol = fmax(sv - eff_ab_cut, 0.0f);
        float mx_v = sv;
#endif
        float tv, tm;
        asm("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, %2;" : "=f"(tv) : "f"(vol), "r"(hmask)); vol += tv;
        asm("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, %2;" : "=f"(tm) : "f"(mx_v), "r"(hmask)); mx_v = fmax(mx_v, tm);
        asm("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, %2;" : "=f"(tv) : "f"(vol), "r"(hmask)); vol += tv;
        asm("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, %2;" : "=f"(tm) : "f"(mx_v), "r"(hmask)); mx_v = fmax(mx_v, tm);
        asm("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, %2;" : "=f"(tv) : "f"(vol), "r"(hmask)); vol += tv;
        asm("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, %2;" : "=f"(tm) : "f"(mx_v), "r"(hmask)); mx_v = fmax(mx_v, tm);
        asm("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, %2;" : "=f"(tv) : "f"(vol), "r"(hmask)); vol += tv;
        asm("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, %2;" : "=f"(tm) : "f"(mx_v), "r"(hmask)); mx_v = fmax(mx_v, tm);
        if (lane16 == 0u) {
            float ab_sc = vol * 0.0625f + 0.12f * fmax(mx_v - eff_ab_cut, 0.0f);
            if (ab_sc >= ab01_min) {
                int px0 = cs->pre_x[ci], pz0 = cs->pre_z[ci];
                // On W_EXT (331 * 131072 = 43,384,832 blocks), exact +-331 wrap twins have IDENTICAL W(0A,0B,1A,1B)
                // and cover the outer [21.6M, 30M] ring at ZERO inner-loop cost!
                int xs[2] = { px0, 0 }; int nx_e = 1;
                int zs[2] = { pz0, 0 }; int nz_e = 1;
#if BOUNDED_30M && PEAK_W
                const int P331 = 43384832;
                int ax = (px0 > 0) ? (px0 - P331) : (px0 + P331);
                int az = (pz0 > 0) ? (pz0 - P331) : (pz0 + P331);
                if (abs(ax) <= 30000000) xs[nx_e++] = ax;
                if (abs(az) <= 30000000) zs[nz_e++] = az;
#endif
                for (int ix = 0; ix < nx_e; ix++) {
                    for (int iz = 0; iz < nz_e; iz++) {
                        int ex = xs[ix], ez = zs[iz];
#if SEC_FILTER
                        float bonus = sec_climate_bonus(cs->sec, ex, ez);
                        // Continuous climate ranking priority: deep-in-climate hits jump +0.55..+1.04 to TOP of TOP_K!
                        float rsc = fmax(ab_sc + 0.50f + bonus, ab01_min + 0.0001f);
#else
                        float rsc = ab_sc;
#endif
                        uint k = atomic_inc(&cs->n_cand);
                        if (k < CAND_COLL_CAP) {
                            cs->cand_x[k] = ex;
                            cs->cand_z[k] = ez;
                            cs->cand_sc[k] = rsc;
                        }
                    }
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint nc = min((uint)cs->n_cand, (uint)CAND_COLL_CAP);
    if (nc == 0u) return;

    // Emit up to TOP_K spatially distinct collisions passing ab01_min (in __local -> 0 stack!)
    if (tid == 0u) {
        for (int k = 0; k < TOP_K; k++) { cs->top_s[k] = -1.0f; cs->top_x[k] = 0; cs->top_z[k] = 0; }
        for (uint i = 0u; i < nc; i++) {
            float sc = cs->cand_sc[i];
            if (sc <= cs->top_s[TOP_K - 1] || sc < ab01_min) continue;
            int cx = cs->cand_x[i], cz = cs->cand_z[i];
            int dup = -1;
            for (int k = 0; k < TOP_K; k++) {
                if (cs->top_s[k] > 0.0f && abs(cx - cs->top_x[k]) <= 24000 && abs(cz - cs->top_z[k]) <= 24000) {
                    dup = k;
                    break;
                }
            }
            if (dup >= 0) {
                if (sc <= cs->top_s[dup]) continue;
                cs->top_s[dup] = sc; cs->top_x[dup] = cx; cs->top_z[dup] = cz;
                while (dup > 0 && cs->top_s[dup] > cs->top_s[dup - 1]) {
                    float ts = cs->top_s[dup - 1]; int tx_ = cs->top_x[dup - 1], tz_ = cs->top_z[dup - 1];
                    cs->top_s[dup - 1] = cs->top_s[dup]; cs->top_x[dup - 1] = cs->top_x[dup]; cs->top_z[dup - 1] = cs->top_z[dup];
                    cs->top_s[dup] = ts; cs->top_x[dup] = tx_; cs->top_z[dup] = tz_;
                    dup--;
                }
            } else {
                int pos = TOP_K - 1;
                while (pos > 0 && sc > cs->top_s[pos - 1]) {
                    cs->top_s[pos] = cs->top_s[pos - 1]; cs->top_x[pos] = cs->top_x[pos - 1]; cs->top_z[pos] = cs->top_z[pos - 1];
                    pos--;
                }
                cs->top_s[pos] = sc; cs->top_x[pos] = cx; cs->top_z[pos] = cz;
            }
        }
        for (int k = 0; k < TOP_K; k++) {
            if (cs->top_s[k] >= ab01_min) {
                uint idx = atomic_inc(out_len);
                if (idx < max_out) {
                    GpuCrtColl c = { seed, cs->top_x[k], cs->top_z[k], cs->top_s[k], sign_flag };
                    out_colls[idx] = c;
                } else {
                    atomic_or(&overflow_flags[2], 1u);
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Kernel 3: Zero-Stack Low-SMEM Dual-Sign I2+I4 Basin Scanner + Fast Mod-331 CRT + 16-Lane Half-Warp AB01 Rescoring!
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scan_crt_0ab_dual(
    __global const ulong *seeds,
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global const ImprovedNoise *octs_0a,
    __global const ImprovedNoise *octs_0b,
    __global const ImprovedNoise *octs_1a,
    __global const ImprovedNoise *octs_1b,
    float hi_cut,
    float lo_cut,
    float sum_min,
    float ab01_min,
    __global GpuCrtColl *out_colls,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
) {
    __local uchar lp[256] __attribute__((aligned(16)));
    __local SharedWork sw;

    __local uint a_hi_p[HI_CAP], a_lo_p[LO_CAP];
    __local uint b_hi_p[HI_CAP], b_lo_p[LO_CAP];
    __local volatile uint na_hi_p, na_lo_p, nb_hi_p, nb_lo_p;
#if !SINGLE_SIGN
    __local uint a_hi_n[HI_CAP], a_lo_n[LO_CAP];
    __local uint b_hi_n[HI_CAP], b_lo_n[LO_CAP];
    __local volatile uint na_hi_n, na_lo_n, nb_hi_n, nb_lo_n;
#endif

    uint tid = get_local_id(0);
    uint seeds_len = min(*seeds_len_ptr, max_seeds);
    uint ngroups = get_num_groups(0);

    uint hi_q = (uint)clamp(hi_cut * 65535.0f, 0.0f, 65535.0f);
    uint elite_q = (uint)clamp((hi_cut + 0.045f) * 65535.0f, 0.0f, 65535.0f);
    uint lo_q = (uint)clamp(lo_cut * 65535.0f, 0.0f, 65535.0f);

    for (uint sidx = get_group_id(0); sidx < seeds_len; sidx += ngroups) {
        ulong seed = seeds[sidx];

        scan_octave_basins_fast(
            &octs_0a[sidx], tid, lo_cut, elite_q, hi_q, lo_q, lp, &sw.scan,
            a_hi_p, &na_hi_p, a_lo_p, &na_lo_p
#if !SINGLE_SIGN
            , a_hi_n, &na_hi_n, a_lo_n, &na_lo_n
#endif
        );

        uint any_a = min((uint)na_lo_p, (uint)LO_CAP);
#if !SINGLE_SIGN
        any_a += min((uint)na_lo_n, (uint)LO_CAP);
#endif
        if (any_a == 0u) continue;

        scan_octave_basins_fast(
            &octs_0b[sidx], tid, lo_cut, elite_q, hi_q, lo_q, lp, &sw.scan,
            b_hi_p, &nb_hi_p, b_lo_p, &nb_lo_p
#if !SINGLE_SIGN
            , b_hi_n, &nb_hi_n, b_lo_n, &nb_lo_n
#endif
        );

        uint nah_p = min((uint)na_hi_p, (uint)HI_CAP);
        uint nal_p = min((uint)na_lo_p, (uint)LO_CAP);
        uint nbh_p = min((uint)nb_hi_p, (uint)HI_CAP);
        uint nbl_p = min((uint)nb_lo_p, (uint)LO_CAP);
        bool do_p = (nah_p > 0u && nbl_p > 0u) || (nbh_p > 0u && nal_p > 0u);
#if !SINGLE_SIGN
        uint nah_n = min((uint)na_hi_n, (uint)HI_CAP);
        uint nal_n = min((uint)na_lo_n, (uint)LO_CAP);
        uint nbh_n = min((uint)nb_hi_n, (uint)HI_CAP);
        uint nbl_n = min((uint)nb_lo_n, (uint)LO_CAP);
        bool do_n = (nah_n > 0u && nbl_n > 0u) || (nbh_n > 0u && nal_n > 0u);
#else
        bool do_n = false;
#endif
        if (!do_p && !do_n) continue;

        // Cooperative load of all 4 ImprovedNoise tables into unioned SMEM (68 uints each!)
        if (tid < 68u) {
            ((__local uint *)&sw.crt.s0a)[tid] = ((__global const uint *)&octs_0a[sidx])[tid];
        } else if (tid < 136u) {
            uint k = tid - 68u;
            ((__local uint *)&sw.crt.s0b)[k] = ((__global const uint *)&octs_0b[sidx])[k];
        } else if (tid < 204u) {
            uint k = tid - 136u;
            ((__local uint *)&sw.crt.s1a)[k] = ((__global const uint *)&octs_1a[sidx])[k];
        } else {
            uint k = tid - 204u;
            ((__local uint *)&sw.crt.s1b)[k] = ((__global const uint *)&octs_1b[sidx])[k];
        }
        if (tid < 16u) {
            uint k = 52u + tid;
            ((__local uint *)&sw.crt.s1b)[k] = ((__global const uint *)&octs_1b[sidx])[k];
        }
#if SEC_FILTER
        init_sec_noises_wg(seed, tid, sw.crt.sec);
#endif
        barrier(CLK_LOCAL_MEM_FENCE);

        // Precompute constant-Y floor & smoothstep ONCE per seed for all 4 octaves!
        int iy0a = (int)floor(sw.crt.s0a.yo); float fy0a_r = sw.crt.s0a.yo - (float)iy0a; float fy0a = smoothstep_f(fy0a_r);
        int iy0b = (int)floor(sw.crt.s0b.yo); float fy0b_r = sw.crt.s0b.yo - (float)iy0b; float fy0b = smoothstep_f(fy0b_r);
        int iy1a = (int)floor(sw.crt.s1a.yo); float fy1a_r = sw.crt.s1a.yo - (float)iy1a; float fy1a = smoothstep_f(fy1a_r);
        int iy1b = (int)floor(sw.crt.s1b.yo); float fy1b_r = sw.crt.s1b.yo - (float)iy1b; float fy1b = smoothstep_f(fy1b_r);

        if (do_p) {
            run_crt_sign_ab01(seed, ONLY_NEG ? 0u : 1u, tid, hi_q, &sw.crt,
                              iy0a, fy0a_r, fy0a, iy0b, fy0b_r, fy0b,
                              iy1a, fy1a_r, fy1a, iy1b, fy1b_r, fy1b,
                              a_hi_p, nah_p, a_lo_p, nal_p, b_hi_p, nbh_p, b_lo_p, nbl_p,
                              sum_min, ab01_min, out_colls, out_len, max_out, overflow_flags);
        }
#if !SINGLE_SIGN
        if (do_n) {
            run_crt_sign_ab01(seed, 0u, tid, hi_q, &sw.crt,
                              iy0a, fy0a_r, fy0a, iy0b, fy0b_r, fy0b,
                              iy1a, fy1a_r, fy1a, iy1b, fy1b_r, fy1b,
                              a_hi_n, nah_n, a_lo_n, nal_n, b_hi_n, nbh_n, b_lo_n, nbl_n,
                              sum_min, ab01_min, out_colls, out_len, max_out, overflow_flags);
        }
#endif
    }
}
