// Shared prelude prepended to every mycelium OpenCL program (see `cl::COMMON_CL`).
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable

#define XRSR_MIX1         0xbf58476d1ce4e5b9UL
#define XRSR_MIX2         0x94d049bb133111ebUL
#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL

typedef struct __attribute__((aligned(16))) {
    uchar p[256];
    float xo;
    float yo;
    float zo;
    float pad;
} ImprovedNoise;

inline ulong mix64(ulong a) {
    a = (a ^ (a >> 30)) * XRSR_MIX1;
    a = (a ^ (a >> 27)) * XRSR_MIX2;
    return a ^ (a >> 31);
}

// SplitMix64 on 32-bit halves via 3-IMAD PTX (20 SASS ops vs 32+ for generic 64-bit multiply).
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

// lm = (lm >> 1) | (bit `bidx` of `word`) << 31, for bidx < 32.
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

// Java `nextInt(bound)` (Lemire rejection) on the low 32 bits of the next output.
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

// Octave `yo` (mod 1) straight from a stepped noise fork and a stepped octave hash.
inline float yo_mod1_direct(ulong nlo, ulong nhi, ulong hlo, ulong hhi) {
    ulong l = nlo ^ hlo;
    ulong h = nhi ^ hhi;
    ulong r = rol64(l + h, 17) + l;
    return (float)((r >> 32) & 0xFFFFFFUL) * 5.9604645e-8f;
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

// Zero-bank-conflict private-bank shared-memory Fisher-Yates (8 KB/block -> 12 blocks/SM).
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

// Inclusive prefix sum of `v` across the 32 lanes of a warp (`lane` unused; kept for call sites).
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

// Exclusive prefix sums of `v.x` and `v.y` across a 256-thread work-group; `*total` = the sums
// over all threads. `tmp` holds 16 uints of scratch; the caller must barrier before writing it
// again. Contains a barrier: call from uniform control flow.
inline uint2 wg_scan_excl_256(uint2 v, uint tid, __local volatile uint *tmp, uint2 *total) {
    uint2 incl = (uint2)(warp_scan_incl_u32(v.x, 0u), warp_scan_incl_u32(v.y, 0u));
    if ((tid & 31u) == 31u) {
        tmp[tid >> 5] = incl.x;
        tmp[8u + (tid >> 5)] = incl.y;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint2 base = (uint2)(0u, 0u), tot = (uint2)(0u, 0u);
    for (uint w = 0u; w < 8u; w++) {
        uint2 s = (uint2)(tmp[w], tmp[8u + w]);
        if (w < (tid >> 5)) base += s;
        tot += s;
    }
    *total = tot;
    return base + incl - v;
}

#define MYCELIUM_STR1(x) #x
#define MYCELIUM_STR(x) MYCELIUM_STR1(x)

// Generates an inline-PTX Stage-0 Xoroshiro128++ fork -> 8 KiB shared-memory 64x32x32 bit-LUT
// index function with compile-time immediate noise-hash XOR constants (0 extra registers).
#define DEFINE_STAGE0_LUT_IDX_PTX(FN_NAME, NLO_LO, NLO_HI, NHI_LO, NHI_HI) \
inline void FN_NAME( \
    uint lc_lo, uint lc_hi, \
    uint h_lo, uint h_hi, \
    uint *out_byte_off, \
    uint *out_bidx \
) { \
    uint boff, bidx; \
    asm( \
        "{\n\t" \
        "  .reg .u32 t0, t1, r0, r1, r1_lo, r1_hi, hx_lo, hx_hi;\n\t" \
        "  .reg .u32 s0, s1, l2_lo, l2_hi, h2_lo, h2_hi, r2_lo, r2_hi;\n\t" \
        "  .reg .u32 nl_lo, nl_hi, nh_lo, nh_hi, fal_lo, fal_hi;\n\t" \
        "  .reg .u32 fah_lo, fah_hi, l_hi;\n\t" \
        "  add.cc.u32     t0, %2, %4;\n\t" \
        "  addc.u32       t1, %3, %5;\n\t" \
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t" \
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t" \
        "  add.cc.u32     r1_lo, r0, %2;\n\t" \
        "  addc.u32       r1_hi, r1, %3;\n\t" \
        "  xor.b32        hx_lo, %4, %2;\n\t" \
        "  xor.b32        hx_hi, %5, %3;\n\t" \
        "  shf.l.wrap.b32 t0, %2, %3, 17;\n\t" \
        "  shf.l.wrap.b32 t1, %3, %2, 17;\n\t" \
        "  shl.b32        s0, hx_lo, 21;\n\t" \
        "  shf.l.wrap.b32 s1, hx_lo, hx_hi, 21;\n\t" \
        "  lop3.b32       l2_lo, t0, hx_lo, s0, 0x96;\n\t" \
        "  lop3.b32       l2_hi, t1, hx_hi, s1, 0x96;\n\t" \
        "  shf.l.wrap.b32 h2_lo, hx_hi, hx_lo, 28;\n\t" \
        "  shf.l.wrap.b32 h2_hi, hx_lo, hx_hi, 28;\n\t" \
        "  add.cc.u32     t0, l2_lo, h2_lo;\n\t" \
        "  addc.u32       t1, l2_hi, h2_hi;\n\t" \
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t" \
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t" \
        "  add.cc.u32     r2_lo, r0, l2_lo;\n\t" \
        "  addc.u32       r2_hi, r1, l2_hi;\n\t" \
        "  xor.b32        nl_lo, r1_lo, " MYCELIUM_STR(NLO_LO) ";\n\t" \
        "  xor.b32        nl_hi, r1_hi, " MYCELIUM_STR(NLO_HI) ";\n\t" \
        "  xor.b32        nh_lo, r2_lo, " MYCELIUM_STR(NHI_LO) ";\n\t" \
        "  xor.b32        nh_hi, r2_hi, " MYCELIUM_STR(NHI_HI) ";\n\t" \
        "  add.cc.u32     t0, nl_lo, nh_lo;\n\t" \
        "  addc.u32       t1, nl_hi, nh_hi;\n\t" \
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t" \
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t" \
        "  add.cc.u32     fal_lo, r0, nl_lo;\n\t" \
        "  addc.u32       fal_hi, r1, nl_hi;\n\t" \
        "  xor.b32        hx_lo, nh_lo, nl_lo;\n\t" \
        "  xor.b32        hx_hi, nh_hi, nl_hi;\n\t" \
        "  shf.l.wrap.b32 t0, nl_lo, nl_hi, 17;\n\t" \
        "  shf.l.wrap.b32 t1, nl_hi, nl_lo, 17;\n\t" \
        "  shl.b32        s0, hx_lo, 21;\n\t" \
        "  shf.l.wrap.b32 s1, hx_lo, hx_hi, 21;\n\t" \
        "  lop3.b32       l2_lo, t0, hx_lo, s0, 0x96;\n\t" \
        "  lop3.b32       l2_hi, t1, hx_hi, s1, 0x96;\n\t" \
        "  shf.l.wrap.b32 h2_lo, hx_hi, hx_lo, 28;\n\t" \
        "  shf.l.wrap.b32 h2_hi, hx_lo, hx_hi, 28;\n\t" \
        "  add.cc.u32     t0, l2_lo, h2_lo;\n\t" \
        "  addc.u32       t1, l2_hi, h2_hi;\n\t" \
        "  shf.l.wrap.b32 r0, t1, t0, 17;\n\t" \
        "  shf.l.wrap.b32 r1, t0, t1, 17;\n\t" \
        "  add.cc.u32     fah_lo, r0, l2_lo;\n\t" \
        "  addc.u32       fah_hi, r1, l2_hi;\n\t" \
        "  xor.b32        hx_lo, fah_lo, fal_lo;\n\t" \
        "  xor.b32        hx_hi, fah_hi, fal_hi;\n\t" \
        "  shf.l.wrap.b32 t0, fal_hi, fal_lo, 17;\n\t" \
        "  shf.l.wrap.b32 t1, hx_lo, hx_hi, 21;\n\t" \
        "  lop3.b32       l_hi, t0, hx_hi, t1, 0x96;\n\t" \
        "  shr.u32        t0, l_hi, 11;\n\t" \
        "  and.b32        t1, l_hi, 0x7c;\n\t" \
        "  lop3.b32       %0, t0, 0x1f80, t1, 0xea;\n\t" \
        "  shr.u32        %1, hx_lo, 6;\n\t" \
        "}\n\t" \
        : "=r"(boff), "=r"(bidx) \
        : "r"(lc_lo), "r"(lc_hi), "r"(h_lo), "r"(h_hi) \
    ); \
    *out_byte_off = boff; \
    *out_bidx = bidx; \
}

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
