#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable

#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL
#define F5_NSEED 16u
#define F5_SURV_CAP 2048u
#ifndef F5_FLAT_MASK
#define F5_FLAT_MASK 0u
#endif

inline ulong mix64(ulong a) {
    a = (a ^ (a >> 30)) * 0xbf58476d1ce4e5b9UL;
    a = (a ^ (a >> 27)) * 0x94d049bb133111ebUL;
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

inline float yo_mod1_direct(ulong fas_lo, ulong fas_hi, ulong hs_lo, ulong hs_hi) {
    ulong l = fas_lo ^ hs_lo;
    ulong h = fas_hi ^ hs_hi;
    ulong w = rol64(l + h, 17) + l;
    return (float)((uint)(w >> 40) & 0xFFFFu) * (1.0f / 65536.0f);
}

inline void mix64_ptx(
    uint a_lo, uint a_hi,
    uint m1_lo, uint m1_hi,
    uint m2_lo, uint m2_hi,
    uint *o_lo, uint *o_hi
) {
    uint lo = a_lo, hi = a_hi;
    asm(
        "{\n\t"
        ".reg .u32 s0, s1, p0, p1;\n\t"
        "shf.r.clamp.b32 s0, %0, %1, 30;\n\t"
        "shr.u32 s1, %1, 30;\n\t"
        "xor.b32 %0, %0, s0;\n\t"
        "xor.b32 %1, %1, s1;\n\t"
        "mul.lo.u32 p0, %0, %2;\n\t"
        "mul.hi.u32 p1, %0, %2;\n\t"
        "mad.lo.u32 p1, %0, %3, p1;\n\t"
        "mad.lo.u32 p1, %1, %2, p1;\n\t"
        "shf.r.clamp.b32 s0, p0, p1, 27;\n\t"
        "shr.u32 s1, p1, 27;\n\t"
        "xor.b32 %0, p0, s0;\n\t"
        "xor.b32 %1, p1, s1;\n\t"
        "mul.lo.u32 p0, %0, %4;\n\t"
        "mul.hi.u32 p1, %0, %4;\n\t"
        "mad.lo.u32 p1, %0, %5, p1;\n\t"
        "mad.lo.u32 p1, %1, %4, p1;\n\t"
        "shf.r.clamp.b32 s0, p0, p1, 31;\n\t"
        "shr.u32 s1, p1, 31;\n\t"
        "xor.b32 %0, p0, s0;\n\t"
        "xor.b32 %1, p1, s1;\n\t"
        "}"
        : "+r"(lo), "+r"(hi)
        : "r"(m1_lo), "r"(m1_hi), "r"(m2_lo), "r"(m2_hi)
    );
    *o_lo = lo;
    *o_hi = hi;
}

inline void root_xrsr_ptx(
    uint l0_lo, uint l0_hi, uint l1_lo, uint l1_hi,
    uint *r1_lo, uint *r1_hi, uint *r2_lo, uint *r2_hi
) {
    uint o0, o1, o2, o3;
    asm(
        "{\n\t"
        ".reg .u32 s0, s1, hx0, hx1, l20, l21, h20, h21, t0, t1;\n\t"
        "add.cc.u32 s0, %4, %6;\n\t"
        "addc.u32   s1, %5, %7;\n\t"
        "shf.l.wrap.b32 t0, s1, s0, 17;\n\t"
        "shf.l.wrap.b32 t1, s0, s1, 17;\n\t"
        "add.cc.u32 %0, t0, %4;\n\t"
        "addc.u32   %1, t1, %5;\n\t"
        "xor.b32 hx0, %6, %4;\n\t"
        "xor.b32 hx1, %7, %5;\n\t"
        "shf.l.wrap.b32 t0, %5, %4, 17;\n\t"
        "shf.l.wrap.b32 t1, %4, %5, 17;\n\t"
        "shl.b32 s0, hx0, 21;\n\t"
        "shf.l.clamp.b32 s1, hx0, hx1, 21;\n\t"
        "xor.b32 l20, t1, hx0;\n\t"
        "xor.b32 l21, t0, hx1;\n\t"
        "xor.b32 l20, l20, s0;\n\t"
        "xor.b32 l21, l21, s1;\n\t"
        "shf.l.wrap.b32 h20, hx1, hx0, 28;\n\t"
        "shf.l.wrap.b32 h21, hx0, hx1, 28;\n\t"
        "add.cc.u32 s0, l20, h20;\n\t"
        "addc.u32   s1, l21, h21;\n\t"
        "shf.l.wrap.b32 t0, s1, s0, 17;\n\t"
        "shf.l.wrap.b32 t1, s0, s1, 17;\n\t"
        "add.cc.u32 %2, t0, l20;\n\t"
        "addc.u32   %3, t1, l21;\n\t"
        "}"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
        : "r"(l0_lo), "r"(l0_hi), "r"(l1_lo), "r"(l1_hi)
    );
    *r1_lo = o0; *r1_hi = o1; *r2_lo = o2; *r2_hi = o3;
}

inline void noise_lut_idx_ptx(
    uint r1_lo, uint r1_hi, uint r2_lo, uint r2_hi,
    uint nlo0, uint nlo1, uint nhi0, uint nhi1,
    uint *boff_out, uint *bi_out
) {
    uint boff, bi;
    asm(
        "{\n\t"
        ".reg .u32 n0, n1, nh0, nh1, s0, s1, t0, t1, hx0, hx1, l20, l21, h20, h21;\n\t"
        ".reg .u32 fa0, fa1, fb0, fb1, hxa1, sl1, a, b;\n\t"
        "xor.b32 n0, %2, %6;\n\t"
        "xor.b32 n1, %3, %7;\n\t"
        "xor.b32 nh0, %4, %8;\n\t"
        "xor.b32 nh1, %5, %9;\n\t"
        "add.cc.u32 s0, n0, nh0;\n\t"
        "addc.u32   s1, n1, nh1;\n\t"
        "shf.l.wrap.b32 t0, s1, s0, 17;\n\t"
        "shf.l.wrap.b32 t1, s0, s1, 17;\n\t"
        "add.cc.u32 fa0, t0, n0;\n\t"
        "addc.u32   fa1, t1, n1;\n\t"
        "xor.b32 hx0, nh0, n0;\n\t"
        "xor.b32 hx1, nh1, n1;\n\t"
        "shf.l.wrap.b32 t0, n1, n0, 17;\n\t"
        "shf.l.wrap.b32 t1, n0, n1, 17;\n\t"
        "shl.b32 s0, hx0, 21;\n\t"
        "shf.l.clamp.b32 s1, hx0, hx1, 21;\n\t"
        "xor.b32 l20, t1, hx0;\n\t"
        "xor.b32 l21, t0, hx1;\n\t"
        "xor.b32 l20, l20, s0;\n\t"
        "xor.b32 l21, l21, s1;\n\t"
        "shf.l.wrap.b32 h20, hx1, hx0, 28;\n\t"
        "shf.l.wrap.b32 h21, hx0, hx1, 28;\n\t"
        "add.cc.u32 s0, l20, h20;\n\t"
        "addc.u32   s1, l21, h21;\n\t"
        "shf.l.wrap.b32 t0, s1, s0, 17;\n\t"
        "shf.l.wrap.b32 t1, s0, s1, 17;\n\t"
        "add.cc.u32 fb0, t0, l20;\n\t"
        "addc.u32   fb1, t1, l21;\n\t"
        "xor.b32 hxa1, fb1, fa1;\n\t"
        "shf.l.wrap.b32 t0, fa1, fa0, 17;\n\t"
        "xor.b32 sl1, t0, hxa1;\n\t"
        "xor.b32 t1, fb0, fa0;\n\t"
        "shf.l.clamp.b32 s1, t1, hxa1, 21;\n\t"
        "xor.b32 sl1, sl1, s1;\n\t"
        "bfe.u32 a, sl1, 18, 6;\n\t"
        "bfe.u32 b, sl1, 2, 5;\n\t"
        "bfe.u32 %1, hxa1, 6, 5;\n\t"
        "shl.b32 a, a, 7;\n\t"
        "shl.b32 b, b, 2;\n\t"
        "or.b32 %0, a, b;\n\t"
        "}"
        : "=r"(boff), "=r"(bi)
        : "r"(r1_lo), "r"(r1_hi), "r"(r2_lo), "r"(r2_hi),
          "r"(nlo0), "r"(nlo1), "r"(nhi0), "r"(nhi1)
    );
    *boff_out = boff;
    *bi_out = bi;
}

inline uint lut_shift_in_ptx(uint lm, uint word, uint bi) {
    uint out;
    asm(
        "{\n\t"
        ".reg .u32 bit;\n\t"
        "shr.u32 bit, %1, %2;\n\t"
        "shf.r.wrap.b32 %0, %3, bit, 1;\n\t"
        "}"
        : "=r"(out)
        : "r"(word), "r"(bi), "r"(lm)
    );
    return out;
}

// Fused 5-noise Stage-0 filter (`C_EXT`, `T_EXT`, `E_EXT`, `H_EXT`, `W_EXT` in ONE pass!).
// Shares mix64 + root Xoroshiro across all 5 macro climate noises (~2.8x faster Stage-0!).
// 512 threads x 16 seeds = 8,192 seeds/WG -> ~600 avg survivors << 2048 ushort surv cap (0 overflow).
__kernel __attribute__((reqd_work_group_size(512, 1, 1)))
void filter_q1_fused5(
    ulong s0,
    __global const uint *g_luts,
    __constant const ulong *c_noise_lo,
    __constant const ulong *c_noise_hi,
    __constant const ulong *c_h0_lo,
    __constant const ulong *c_h0_hi,
    __constant const ulong *c_h1_lo,
    __constant const ulong *c_h1_hi,
    __constant const float *c_qmax,
    uint active_mask,
    __global ulong *out_s0, __global uint *out_l0,
    __global ulong *out_s1, __global uint *out_l1,
    __global ulong *out_s2, __global uint *out_l2,
    __global ulong *out_s3, __global uint *out_l3,
    __global ulong *out_s4, __global uint *out_l4,
    uint max_per_ch,
    ulong k_mix1, ulong k_mix2,
    __global uint *overflow_flags
) {
    __local uint lut[5][2048];
    __local ushort surv[F5_SURV_CAP];
    __local volatile uint nsurv;
    uint tid = get_local_id(0);
    if (tid == 0u) nsurv = 0u;
    for (uint i = tid; i < 5u * 2048u; i += 512u) {
        ((__local uint *)lut)[i] = g_luts[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint nlo0_0 = (uint)c_noise_lo[0], nlo1_0 = (uint)(c_noise_lo[0] >> 32), nhi0_0 = (uint)c_noise_hi[0], nhi1_0 = (uint)(c_noise_hi[0] >> 32);
    uint nlo0_1 = (uint)c_noise_lo[1], nlo1_1 = (uint)(c_noise_lo[1] >> 32), nhi0_1 = (uint)c_noise_hi[1], nhi1_1 = (uint)(c_noise_hi[1] >> 32);
    uint nlo0_2 = (uint)c_noise_lo[2], nlo1_2 = (uint)(c_noise_lo[2] >> 32), nhi0_2 = (uint)c_noise_hi[2], nhi1_2 = (uint)(c_noise_hi[2] >> 32);
    uint nlo0_3 = (uint)c_noise_lo[3], nlo1_3 = (uint)(c_noise_lo[3] >> 32), nhi0_3 = (uint)c_noise_hi[3], nhi1_3 = (uint)(c_noise_hi[3] >> 32);
    uint nlo0_4 = (uint)c_noise_lo[4], nlo1_4 = (uint)(c_noise_lo[4] >> 32), nhi0_4 = (uint)c_noise_hi[4], nhi1_4 = (uint)(c_noise_hi[4] >> 32);

    const __local uchar *lb0 = (const __local uchar *)lut[0];
    const __local uchar *lb1 = (const __local uchar *)lut[1];
    const __local uchar *lb2 = (const __local uchar *)lut[2];
    const __local uchar *lb3 = (const __local uchar *)lut[3];
    const __local uchar *lb4 = (const __local uchar *)lut[4];

    ulong s = s0 + (ulong)get_global_id(0) * (ulong)F5_NSEED * XRSR_GOLDEN_RATIO;
    uint2 m1 = as_uint2(k_mix1);
    uint2 m2 = as_uint2(k_mix2);
    uint2 su = as_uint2(s);
    uint l0_lo, l0_hi, l1_lo, l1_hi;
    mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);

    uint lm0 = 0u, lm1 = 0u, lm2 = 0u, lm3 = 0u, lm4 = 0u;
    #pragma unroll 1
    for (uint g = 0u; g < 8u; g++) {
        uint r10, r11, r20, r21;
        uint o0, b0, o1, b1, o2, b2, o3, b3, o4, b4;
        uint w0, w1, w2, w3, w4;

        asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
        mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l1_lo, &l1_hi);
        root_xrsr_ptx(l0_lo, l0_hi, l1_lo, l1_hi, &r10, &r11, &r20, &r21);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_0, nlo1_0, nhi0_0, nhi1_0, &o0, &b0);
        w0 = *(const __local uint *)(lb0 + o0);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_1, nlo1_1, nhi0_1, nhi1_1, &o1, &b1);
        w1 = *(const __local uint *)(lb1 + o1);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_2, nlo1_2, nhi0_2, nhi1_2, &o2, &b2);
        w2 = *(const __local uint *)(lb2 + o2);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_3, nlo1_3, nhi0_3, nhi1_3, &o3, &b3);
        w3 = *(const __local uint *)(lb3 + o3);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_4, nlo1_4, nhi0_4, nhi1_4, &o4, &b4);
        w4 = *(const __local uint *)(lb4 + o4);
        lm0 = lut_shift_in_ptx(lm0, w0, b0);
        lm1 = lut_shift_in_ptx(lm1, w1, b1);
        lm2 = lut_shift_in_ptx(lm2, w2, b2);
        lm3 = lut_shift_in_ptx(lm3, w3, b3);
        lm4 = lut_shift_in_ptx(lm4, w4, b4);

        asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
        mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);
        root_xrsr_ptx(l1_lo, l1_hi, l0_lo, l0_hi, &r10, &r11, &r20, &r21);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_0, nlo1_0, nhi0_0, nhi1_0, &o0, &b0);
        w0 = *(const __local uint *)(lb0 + o0);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_1, nlo1_1, nhi0_1, nhi1_1, &o1, &b1);
        w1 = *(const __local uint *)(lb1 + o1);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_2, nlo1_2, nhi0_2, nhi1_2, &o2, &b2);
        w2 = *(const __local uint *)(lb2 + o2);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_3, nlo1_3, nhi0_3, nhi1_3, &o3, &b3);
        w3 = *(const __local uint *)(lb3 + o3);
        noise_lut_idx_ptx(r10, r11, r20, r21, nlo0_4, nlo1_4, nhi0_4, nhi1_4, &o4, &b4);
        w4 = *(const __local uint *)(lb4 + o4);
        lm0 = lut_shift_in_ptx(lm0, w0, b0);
        lm1 = lut_shift_in_ptx(lm1, w1, b1);
        lm2 = lut_shift_in_ptx(lm2, w2, b2);
        lm3 = lut_shift_in_ptx(lm3, w3, b3);
        lm4 = lut_shift_in_ptx(lm4, w4, b4);
    }

    #define FLUSH_LM(CH, LM) do { \
        uint m = (LM) >> 16; \
        if ((active_mask & (1u << (CH))) && (m != 0u)) { \
            uint pos = atomic_add(&nsurv, popcount(m)); \
            uint tag = ((uint)(CH) << 13) | (tid << 4); \
            while (m != 0u) { \
                uint k = ctz(m); \
                m &= m - 1u; \
                if (pos < F5_SURV_CAP) surv[pos] = (ushort)(tag | k); \
                else atomic_or(&overflow_flags[0], 2u); \
                pos++; \
            } \
        } \
    } while (0)

    FLUSH_LM(0u, lm0);
    FLUSH_LM(1u, lm1);
    FLUSH_LM(2u, lm2);
    FLUSH_LM(3u, lm3);
    FLUSH_LM(4u, lm4);
    #undef FLUSH_LM
    barrier(CLK_LOCAL_MEM_FENCE);

    uint n = min((uint)nsurv, (uint)F5_SURV_CAP);
    ulong gbase = (ulong)get_group_id(0) * 512UL;
    for (uint i = tid; i < n; i += 512u) {
        uint e = (uint)surv[i];
        uint ch = e >> 13;
        uint local_t = (e >> 4) & 511u;
        uint k = e & 15u;
        ulong ss = s0 + ((gbase + (ulong)local_t) * (ulong)F5_NSEED + (ulong)k) * XRSR_GOLDEN_RATIO;
        ulong seed = ss ^ XRSR_SILVER_RATIO;
        ulong lc = mix64(ss);
        ulong h = mix64(ss + XRSR_GOLDEN_RATIO);
        ulong r1 = rol64(lc + h, 17) + lc;
        ulong hx = h ^ lc;
        ulong l2 = rol64(lc, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;
        ulong nr_lo = r1 ^ c_noise_lo[ch];
        ulong nr_hi = r2 ^ c_noise_hi[ch];
        ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fas_hi = xrsr_next(&nr_lo, &nr_hi);
        xrsr_advance(&fas_lo, &fas_hi);
        float y0a = yo_mod1_direct(fas_lo, fas_hi, c_h0_lo[ch], c_h0_hi[ch]);
        float y1a = yo_mod1_direct(fas_lo, fas_hi, c_h1_lo[ch], c_h1_hi[ch]);
        float qa;
        if ((F5_FLAT_MASK & (1u << ch)) != 0u) {
            float d0a = fmin(y0a, 1.0f - y0a);
            float d1a = fmin(y1a, 1.0f - y1a);
            qa = d0a * d0a + d1a * d1a;
        } else {
            float d0a = y0a - 0.5f;
            float d1a = y1a - 0.5f;
            qa = 0.75f * d0a * d0a + 0.25f * d1a * d1a;
        }
        float qm = c_qmax[ch];
        if (qa < qm) {
            ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
            ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
            xrsr_advance(&fbs_lo, &fbs_hi);
            float y0b = yo_mod1_direct(fbs_lo, fbs_hi, c_h0_lo[ch], c_h0_hi[ch]);
            float y1b = yo_mod1_direct(fbs_lo, fbs_hi, c_h1_lo[ch], c_h1_hi[ch]);
            float qb;
            if ((F5_FLAT_MASK & (1u << ch)) != 0u) {
                float d0b = fmin(y0b, 1.0f - y0b);
                float d1b = fmin(y1b, 1.0f - y1b);
                qb = d0b * d0b + d1b * d1b;
            } else {
                float d0b = y0b - 0.5f;
                float d1b = y1b - 0.5f;
                qb = 0.75f * d0b * d0b + 0.25f * d1b * d1b;
            }
            if (qa + qb < qm) {
                __global ulong *dst_s = (ch == 0u) ? out_s0 : (ch == 1u) ? out_s1 : (ch == 2u) ? out_s2 : (ch == 3u) ? out_s3 : out_s4;
                __global uint  *dst_l = (ch == 0u) ? out_l0 : (ch == 1u) ? out_l1 : (ch == 2u) ? out_l2 : (ch == 3u) ? out_l3 : out_l4;
                uint idx = atomic_inc(dst_l);
                if (idx < max_per_ch) {
                    dst_s[idx] = seed;
                } else {
                    atomic_or(&overflow_flags[0], 2u);
                }
            }
        }
    }
}

inline void eval_q_single(
    ulong ss,
    uint ch,
    ulong n_lo, ulong n_hi,
    ulong h0_lo, ulong h0_hi,
    ulong h1_lo, ulong h1_hi,
    float qm,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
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
    ulong nr_lo = r1 ^ n_lo;
    ulong nr_hi = r2 ^ n_hi;
    ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fas_hi = xrsr_next(&nr_lo, &nr_hi);
    xrsr_advance(&fas_lo, &fas_hi);
    float y0a = yo_mod1_direct(fas_lo, fas_hi, h0_lo, h0_hi);
    float y1a = yo_mod1_direct(fas_lo, fas_hi, h1_lo, h1_hi);
    float qa;
    if ((F5_FLAT_MASK & (1u << ch)) != 0u) {
        float d0a = fmin(y0a, 1.0f - y0a);
        float d1a = fmin(y1a, 1.0f - y1a);
        qa = d0a * d0a + d1a * d1a;
    } else {
        float d0a = y0a - 0.5f;
        float d1a = y1a - 0.5f;
        qa = 0.75f * d0a * d0a + 0.25f * d1a * d1a;
    }
    if (qa < qm) {
        ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
        xrsr_advance(&fbs_lo, &fbs_hi);
        float y0b = yo_mod1_direct(fbs_lo, fbs_hi, h0_lo, h0_hi);
        float y1b = yo_mod1_direct(fbs_lo, fbs_hi, h1_lo, h1_hi);
        float qb;
        if ((F5_FLAT_MASK & (1u << ch)) != 0u) {
            float d0b = fmin(y0b, 1.0f - y0b);
            float d1b = fmin(y1b, 1.0f - y1b);
            qb = d0b * d0b + d1b * d1b;
        } else {
            float d0b = y0b - 0.5f;
            float d1b = y1b - 0.5f;
            qb = 0.75f * d0b * d0b + 0.25f * d1b * d1b;
        }
        if (qa + qb < qm) {
            uint idx = atomic_inc(out_len);
            if (idx < max_out) {
                out_seeds[idx] = seed;
            } else {
                atomic_or(&overflow_flags[0], 2u);
            }
        }
    }
}

// Single-noise Stage-0 filter for 1-biome ORIG_TURBO sniping (64 seeds/thread, 8 KiB SMEM LUT -> ~4-5x faster than fused5!).
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_q1_single(
    ulong s0,
    uint ch,
    __global const uint *g_luts,
    __constant const ulong *c_noise_lo,
    __constant const ulong *c_noise_hi,
    __constant const ulong *c_h0_lo,
    __constant const ulong *c_h0_hi,
    __constant const ulong *c_h1_lo,
    __constant const ulong *c_h1_hi,
    __constant const float *c_qmax,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong k_mix1, ulong k_mix2,
    __global uint *overflow_flags
) {
    __local uint lut[2048];
    __local ushort surv[F5_SURV_CAP];
    __local volatile uint nsurv;
    uint tid = get_local_id(0);
    if (tid == 0u) nsurv = 0u;
    uint lut_base = ch * 2048u;
    for (uint i = tid; i < 2048u; i += 256u) {
        lut[i] = g_luts[lut_base + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const ulong n_lo = c_noise_lo[ch], n_hi = c_noise_hi[ch];
    const ulong h0_lo = c_h0_lo[ch], h0_hi = c_h0_hi[ch];
    const ulong h1_lo = c_h1_lo[ch], h1_hi = c_h1_hi[ch];
    const float qm = c_qmax[ch];
    const uint nlo0 = (uint)n_lo, nlo1 = (uint)(n_lo >> 32);
    const uint nhi0 = (uint)n_hi, nhi1 = (uint)(n_hi >> 32);

    const __local uchar *lut_b = (const __local uchar *)lut;
    ulong s = s0 + (ulong)get_global_id(0) * 64UL * XRSR_GOLDEN_RATIO;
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
            uint r10, r11, r20, r21, boff, bi0, bi1, bi2, bi3;
            uint w0, w1, w2, w3;

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l1_lo, &l1_hi);
            root_xrsr_ptx(l0_lo, l0_hi, l1_lo, l1_hi, &r10, &r11, &r20, &r21);
            noise_lut_idx_ptx(r10, r11, r20, r21, nlo0, nlo1, nhi0, nhi1, &boff, &bi0);
            w0 = *(const __local uint *)(lut_b + boff);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);
            root_xrsr_ptx(l1_lo, l1_hi, l0_lo, l0_hi, &r10, &r11, &r20, &r21);
            noise_lut_idx_ptx(r10, r11, r20, r21, nlo0, nlo1, nhi0, nhi1, &boff, &bi1);
            w1 = *(const __local uint *)(lut_b + boff);
            lm = lut_shift_in_ptx(lm, w0, bi0);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l1_lo, &l1_hi);
            root_xrsr_ptx(l0_lo, l0_hi, l1_lo, l1_hi, &r10, &r11, &r20, &r21);
            noise_lut_idx_ptx(r10, r11, r20, r21, nlo0, nlo1, nhi0, nhi1, &boff, &bi2);
            w2 = *(const __local uint *)(lut_b + boff);
            lm = lut_shift_in_ptx(lm, w1, bi1);

            asm("add.cc.u32 %0, %0, 0x7f4a7c15; addc.u32 %1, %1, 0x9e3779b9;" : "+r"(su.x), "+r"(su.y));
            mix64_ptx(su.x, su.y, m1.x, m1.y, m2.x, m2.y, &l0_lo, &l0_hi);
            root_xrsr_ptx(l1_lo, l1_hi, l0_lo, l0_hi, &r10, &r11, &r20, &r21);
            noise_lut_idx_ptx(r10, r11, r20, r21, nlo0, nlo1, nhi0, nhi1, &boff, &bi3);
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
                if (pos < F5_SURV_CAP) {
                    surv[pos] = (ushort)(base_k | k);
                } else {
                    ulong ss = s0 + ((gbase + (ulong)tid) * 64UL + (ulong)((hi_blk << 5) | k)) * XRSR_GOLDEN_RATIO;
                    eval_q_single(ss, ch, n_lo, n_hi, h0_lo, h0_hi, h1_lo, h1_hi, qm,
                                  out_seeds, out_len, max_out, overflow_flags);
                }
                pos++;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint n = min((uint)nsurv, (uint)F5_SURV_CAP);
    for (uint i = tid; i < n; i += 256u) {
        uint e = (uint)surv[i];
        ulong ss = s0 + ((gbase + (ulong)(e >> 6)) * 64UL + (ulong)(e & 63u)) * XRSR_GOLDEN_RATIO;
        eval_q_single(ss, ch, n_lo, n_hi, h0_lo, h0_hi, h1_lo, h1_hi, qm,
                      out_seeds, out_len, max_out, overflow_flags);
    }
}
