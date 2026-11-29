//! Generalized RTX 5080 OpenCL + AVX-512 Multi-Biome Engine (All 56 Overworld 26.3 Biomes + 4 Nether Biomes).
//!
//! Supports:
//! 1. Whole-world CRT search (bounded ±30M or unbounded 331×331) for ANY climate noise (`C`, `T`, `H`, `E`, `W`)
//!    and ANY gate mode (`ExtremeLow`, `ExtremeHigh`, `MidBandFlat`), reusing our ~88 B/s packed-integer
//!    Stage-0 + bank-conflict-free `init_01a` + cyclic-Z warp-broadcast `scan_0a` + compile-time `filter_a01`.
//! 2. Origin `(0, 0)` search (`--at-origin`) for a single biome OR all 56 Overworld biomes simultaneously!

use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::biomes::{BiomeSpec, GateMode, NoiseKind};
use crate::gpu_opencl::{
    check_cl, ClApi, ClCommandQueue, ClContext, ClDeviceId, ClKernel, ClMem, ClProgram, GpuHitA01,
    CL_DEVICE_MAX_COMPUTE_UNITS, CL_DEVICE_NAME, CL_DEVICE_TYPE_GPU, CL_MEM_COPY_HOST_PTR,
    CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_PROGRAM_BUILD_LOG, CL_SUCCESS, CL_TRUE,
};
use crate::kernels::KERNEL_0A;
use crate::mc_verify::{
    init_mc_lut, measure_exact_bounded, ExactBiomeHit, DIM_OVERWORLD,
};
use crate::multi_crt::{
    process_multi_gpu_hits, verify_multi_candidate, MultiCrtHit, MultiScratch, MultiSearchConfig,
    NEG_GRAD,
};
use crate::rng::{build_stage0_lut, mix64, step_fork_state, HASH_OCTAVE, XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO};

/// Builds the exact 8 KiB Stage-0 bit LUT for ANY `NoiseKind` + `GateMode`.
fn build_multi_stage0_lut(
    noise: NoiseKind,
    mode: GateMode,
    q_max: f32,
    large: bool,
) -> [u32; 2048] {
    let first = noise.first_octave(large);
    let (offs, ws) = noise.stage0_layout();
    let hs = [
        step_fork_state(HASH_OCTAVE[(first + offs[0] as i32 + 12) as usize]),
        step_fork_state(HASH_OCTAVE[(first + offs[1] as i32 + 12) as usize]),
        step_fork_state(HASH_OCTAVE[(first + offs[2] as i32 + 12) as usize]),
    ];
    build_stage0_lut(hs, ws, q_max, mode == GateMode::MidBandFlat)
}

const MULTI_OPENCL_SRC: &str = r#"
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable

#define XRSR_MIX1         0xbf58476d1ce4e5b9UL
#define XRSR_MIX2         0x94d049bb133111ebUL
#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL

#define NSEED 64u
#define SURV_CAP 2048u

#define STR1(x) #x
#define STR(x) STR1(x)

inline ulong mix64(ulong a) {
    a = (a ^ (a >> 30)) * XRSR_MIX1;
    a = (a ^ (a >> 27)) * XRSR_MIX2;
    return a ^ (a >> 31);
}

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
        "  xor.b32        nl_lo, r1_lo, " STR(NOISE_LO_LO) ";\n\t"
        "  xor.b32        nl_hi, r1_hi, " STR(NOISE_LO_HI) ";\n\t"
        "  xor.b32        nh_lo, r2_lo, " STR(NOISE_HI_LO) ";\n\t"
        "  xor.b32        nh_hi, r2_hi, " STR(NOISE_HI_HI) ";\n\t"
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

inline float phase_err(float yo) {
#if GATE_MODE == 2
    return (yo < 0.5f) ? yo : (1.0f - yo);
#else
    return yo - 0.5f;
#endif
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
} Hit0A;

typedef struct {
    ulong seed;
    uint packed_nx_nz;
    float score_0a;
} HitA01;

inline void eval_exact_l2_multi(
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

    ulong nr_lo = r1 ^ NOISE_LO;
    ulong nr_hi = r2 ^ NOISE_HI;
    ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fas_hi = xrsr_next(&nr_lo, &nr_hi);
    xrsr_advance(&fas_lo, &fas_hi);

    float d0a = phase_err(yo_mod1_direct(fas_lo, fas_hi, h0s_lo, h0s_hi));
    float d1a = phase_err(yo_mod1_direct(fas_lo, fas_hi, h1s_lo, h1s_hi));
    float qa = W0 * d0a * d0a + W1 * d1a * d1a;
#if HAS_W2
    float d2a = phase_err(yo_mod1_direct(fas_lo, fas_hi, h2s_lo, h2s_hi));
    qa += W2 * d2a * d2a;
#endif
    if (qa >= q_max) return;

    ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
    xrsr_advance(&fbs_lo, &fbs_hi);

    float d0b = phase_err(yo_mod1_direct(fbs_lo, fbs_hi, h0s_lo, h0s_hi));
    float d1b = phase_err(yo_mod1_direct(fbs_lo, fbs_hi, h1s_lo, h1s_hi));
    float q = qa + W0 * d0b * d0b + W1 * d1b * d1b;
#if HAS_W2
    float d2b = phase_err(yo_mod1_direct(fbs_lo, fbs_hi, h2s_lo, h2s_hi));
    q += W2 * d2b * d2b;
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

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_seeds_multi(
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
        eval_exact_l2_multi(ss, q_max, out_seeds, out_len, max_out,
                            h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
    }
}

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

__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void init_01a_multi(
    __global const ulong *seeds,
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global ImprovedNoise *out_0a,
    __global ImprovedNoise *out_1a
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
    ulong nr_lo = r1 ^ NOISE_LO;
    ulong nr_hi = r2 ^ NOISE_HI;
    ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fa_hi = xrsr_next(&nr_lo,&nr_hi);

    init_noise_smem(sp, lane, fa_lo ^ OCT0_LO, fa_hi ^ OCT0_HI, &out_0a[idx]);
    init_noise_smem(sp, lane, fa_lo ^ OCT1_LO, fa_hi ^ OCT1_HI, &out_1a[idx]);

}

inline float grad_dot_xor(uchar h, float x, float y, float z) {
    uint hh = h & 15u;
    float u = ((0x50FFu >> hh) & 1u) ? x : y;
    float v = ((0x500Fu >> hh) & 1u) ? y : z;
    uint su = ((0xEAAAu >> hh) & 1u) << 31;
    uint sv = ((0x8CCCu >> hh) & 1u) << 31;
    return as_float(as_uint(u) ^ su) + as_float(as_uint(v) ^ sv);
}

inline float smoothstep_f(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline void fetch_cell(__local const ImprovedNoise *n, int ix, int iy, int iz, uchar c[8]) {
    uchar p0 = n->p[ix & 255];
    uchar p1 = n->p[(ix + 1) & 255];
    uchar p00 = n->p[(p0 + iy) & 255];
    uchar p01 = n->p[(p0 + iy + 1) & 255];
    uchar p10 = n->p[(p1 + iy) & 255];
    uchar p11 = n->p[(p1 + iy + 1) & 255];
    c[0] = n->p[(p00 + iz) & 255];
    c[1] = n->p[(p10 + iz) & 255];
    c[2] = n->p[(p01 + iz) & 255];
    c[3] = n->p[(p11 + iz) & 255];
    c[4] = n->p[(p00 + iz + 1) & 255];
    c[5] = n->p[(p10 + iz + 1) & 255];
    c[6] = n->p[(p01 + iz + 1) & 255];
    c[7] = n->p[(p11 + iz + 1) & 255];
}

inline float eval_cell(const uchar c[8], float fx_r, float fy_r, float fz_r, float fx, float fy, float fz) {
    float n000 = grad_dot_xor(c[0], fx_r,        fy_r,        fz_r);
    float n100 = grad_dot_xor(c[1], fx_r - 1.0f, fy_r,        fz_r);
    float n010 = grad_dot_xor(c[2], fx_r,        fy_r - 1.0f, fz_r);
    float n110 = grad_dot_xor(c[3], fx_r - 1.0f, fy_r - 1.0f, fz_r);
    float n001 = grad_dot_xor(c[4], fx_r,        fy_r,        fz_r - 1.0f);
    float n101 = grad_dot_xor(c[5], fx_r - 1.0f, fy_r,        fz_r - 1.0f);
    float n011 = grad_dot_xor(c[6], fx_r,        fy_r - 1.0f, fz_r - 1.0f);
    float n111 = grad_dot_xor(c[7], fx_r - 1.0f, fy_r - 1.0f, fz_r - 1.0f);

    float x00 = fma(fx, n100 - n000, n000);
    float x10 = fma(fx, n110 - n010, n010);
    float x01 = fma(fx, n101 - n001, n001);
    float x11 = fma(fx, n111 - n011, n011);
    float y0 = fma(fy, x10 - x00, x00);
    float y1 = fma(fy, x11 - x01, x01);
    return fma(fz, y1 - y0, y0);
}

#define CAND_CAP 1536u
#define GATE_CAP 680u
#define QBIAS 34u

// Stage 1A-scan:
// - GATE_MODE 0 (ExtremeLow) / 1 (ExtremeHigh): exact 15.8 KB aliased cyclic-Z warp-broadcast 5-bit SWAR
//   (skern is +KERNEL_0A for Low and -KERNEL_0A for High!).
// - GATE_MODE 2 (MidBandFlat): 64x64 plateau scanner evaluating flatness near TARGET_MID on Octave 0A.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scan_0a_multi(
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global const ImprovedNoise *octs_0a,
    __global const float *kernel_0a,
    float thresh_0a,
    __global Hit0A *out_hits,
    __global uint *out_len,
    uint max_hits,
    __global uint *overflow_flags
) {
#if GATE_MODE == 2
    __local ImprovedNoise s0;
    uint tid = get_local_id(0);
    uint seeds_len = min(*seeds_len_ptr, max_seeds);
    uint ngroups = get_num_groups(0);
    float target_p = (0.5f * (HALF_LO + HALF_HI)) / max(VF0, 0.1f);

    for (uint sidx = get_group_id(0); sidx < seeds_len; sidx += ngroups) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 68) ((__local uint *)&s0)[tid] = ((__global const uint *)&octs_0a[sidx])[tid];
        barrier(CLK_LOCAL_MEM_FENCE);

        int iy0 = (int)floor(s0.yo);
        float fyr0 = s0.yo - (float)iy0;
        float fy0 = smoothstep_f(fyr0);

        // 256 threads scan 64x64 coarse tile centers (16 centers per thread)
        for (uint step_i = tid; step_i < 4096u; step_i += 256u) {
            uint gx = step_i >> 6;
            uint gz = step_i & 63u;
            int nx = (int)(gx * 4u);
            int nz = (int)(gz * 4u);
            float err = 0.0f;
            uchar c[8];
            #pragma unroll
            for (int ox = 1; ox <= 3; ox += 2) {
                #pragma unroll
                for (int oz = 1; oz <= 3; oz += 2) {
                    fetch_cell(&s0, nx + ox, iy0, nz + oz, c);
                    float v = eval_cell(c, 0.5f, fyr0, 0.5f, 0.5f, fy0, 0.5f);
                    err += fabs(v - target_p);
                }
            }
            float sc = 4.0f - err;
            if (sc > thresh_0a) {
                uint hidx = atomic_inc(out_len);
                if (hidx < max_hits) {
                    Hit0A h;
                    h.seed_idx = sidx;
                    h.packed_nx_nz = (((uint)nx & 255u) << 8) | ((uint)nz & 255u);
                    h.score = sc;
                    out_hits[hidx] = h;
                } else {
                    atomic_or(&overflow_flags[1], 4u);
                }
            }
        }
    }
#else
    __local float skern[6][6][16][2];
    __local uchar lp[256];
    __local float F[4][256];
    __local union {
        uchar Bq[4][260];
        ushort cand[CAND_CAP];
    } u_bc;
    __local union {
        uint W[4][256];
        struct {
            float gate_val[GATE_CAP];
            ushort gate_pass[GATE_CAP];
        } g;
    } u_wg;
    __local volatile uint ncand;
    __local volatile uint ngate;

    uint tid = get_local_id(0);
    for (uint i = tid; i < 1152; i += 256) {
        ((__local float*)skern)[i] = kernel_0a[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint seeds_len = min(*seeds_len_ptr, max_seeds);
    uint ngroups = get_num_groups(0);

    for (uint sidx = get_group_id(0); sidx < seeds_len; sidx += ngroups) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 64) ((__local uint*)lp)[tid] = ((__global const uint*)&octs_0a[sidx])[tid];
        if (tid == 0) { ncand = 0u; ngate = 0u; }
        int ny = (int)floor(octs_0a[sidx].yo);
        barrier(CLK_LOCAL_MEM_FENCE);

        uint g[6];
        #pragma unroll
        for (int dnz = 0; dnz < 6; dnz++) g[dnz] = lp[(tid + dnz) & 255] & 15u;

        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint l = j >> 1;
            uint d = 2u + (j & 1u);
            float c = 0.0f;
            #pragma unroll
            for (uint dnz = 0; dnz < 6; dnz++) c += skern[d][dnz][g[dnz]][l];
            F[j][tid] = c;
            float qf = clamp((-c - 1e-3f) * 2.5f, 0.0f, 31.0f);
            uchar bq = (uchar)(31u - (uint)qf);
            u_bc.Bq[j][tid] = bq;
            if (tid < 3) u_bc.Bq[j][256 + tid] = bq;
        }
        uint p2 = lp[(tid + 2) & 255];
        uint p3 = lp[(tid + 3) & 255];
        uint a2 = lp[(p2 + ny) & 255], b2 = lp[(p2 + ny + 1) & 255];
        uint a3 = lp[(p3 + ny) & 255], b3 = lp[(p3 + ny + 1) & 255];
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            u_wg.W[j][tid] = (uint)u_bc.Bq[j][tid]
                | ((uint)u_bc.Bq[j][tid + 1] << 8)
                | ((uint)u_bc.Bq[j][tid + 2] << 16)
                | ((uint)u_bc.Bq[j][tid + 3] << 24);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint d1 = (a3 - a2) & 255u;
        uint d2 = (b2 - a2) & 255u;
        uint d3 = (b3 - a2) & 255u;

        #pragma unroll 8
        for (uint k = 0; k < 256; k += 4) {
            uint word = u_wg.W[0][k] + u_wg.W[1][(k + d1) & 255u]
                      + u_wg.W[2][(k + d2) & 255u] + u_wg.W[3][(k + d3) & 255u];
            uint m = (word + QBIAS * 0x01010101u) & 0x80808080u;
            if (m) {
                uint lm = ((m >> 7) & 1u) | ((m >> 14) & 2u) | ((m >> 21) & 4u) | ((m >> 28) & 8u);
                uint cnt = popcount(lm);
                uint base_i = atomic_add(&ncand, cnt);
                uint nz_base = (k - a2) & 255u;
                #pragma unroll
                for (uint c = 0; c < 4; c++) {
                    if ((lm >> c) & 1u) {
                        if (base_i < CAND_CAP) u_bc.cand[base_i] = (ushort)((tid << 8) | ((nz_base + c) & 255u));
                        base_i++;
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint raw_nc = (uint)ncand;
        if (tid == 0 && raw_nc > CAND_CAP) atomic_or(&overflow_flags[1], 1u);
        uint nc = min(raw_nc, (uint)CAND_CAP);
        for (uint i = tid; i < nc; i += 256) {
            uint e = (uint)u_bc.cand[i];
            uint nx = e >> 8;
            uint nz = e & 255u;
            uint q2 = lp[(nx + 2) & 255], q3 = lp[(nx + 3) & 255];
            float gate = F[0][(lp[(q2 + ny) & 255] + nz) & 255]
                       + F[1][(lp[(q3 + ny) & 255] + nz) & 255]
                       + F[2][(lp[(q2 + ny + 1) & 255] + nz) & 255]
                       + F[3][(lp[(q3 + ny + 1) & 255] + nz) & 255];
            if (gate >= -12.0f) {
                uint gi = atomic_inc(&ngate);
                if (gi < GATE_CAP) {
                    u_wg.g.gate_pass[gi] = (ushort)e;
                    u_wg.g.gate_val[gi] = gate;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint raw_ng = (uint)ngate;
        if (tid == 0 && raw_ng > GATE_CAP) atomic_or(&overflow_flags[1], 2u);
        uint ng = min(raw_ng, (uint)GATE_CAP);
        for (uint i = tid; i < ng; i += 256) {
            uint e = (uint)u_wg.g.gate_pass[i];
            uint nx = e >> 8;
            uint nz = e & 255u;
            float sc = u_wg.g.gate_val[i];
            #pragma unroll
            for (uint dd = 0; dd < 4; dd++) {
                uint d = dd < 2 ? dd : dd + 2;
                uint px = lp[(nx + d) & 255];
                uint o0 = lp[(px + ny) & 255] + nz;
                uint o1 = lp[(px + ny + 1) & 255] + nz;
                #pragma unroll
                for (uint dnz = 0; dnz < 6; dnz++) {
                    sc += skern[d][dnz][lp[(o0 + dnz) & 255] & 15u][0]
                        + skern[d][dnz][lp[(o1 + dnz) & 255] & 15u][1];
                }
            }
            if (sc > thresh_0a) {
                uint hidx = atomic_inc(out_len);
                if (hidx < max_hits) {
                    Hit0A h;
                    h.seed_idx = sidx;
                    h.packed_nx_nz = e;
                    h.score = sc;
                    out_hits[hidx] = h;
                } else {
                    atomic_or(&overflow_flags[1], 4u);
                }
            }
        }
    }
#endif
}

__constant float OCT0_FRAC[4] = { 0.125f, 0.375f, 0.625f, 0.875f };
__constant float OCT0_SS[4]   = { 0.01605224609375f, 0.27520751953125f, 0.72479248046875f, 0.98394775390625f };

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_a01_multi(
    __global const ulong *seeds,
    __global const Hit0A *hits,
    __global const uint *hits_len_ptr,
    uint max_hits,
    __global const ImprovedNoise *octs_0a,
    __global const ImprovedNoise *octs_1a,
    float min_a01_vol,
    __global HitA01 *out_a01,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
) {
    __local ImprovedNoise s_oct0[8];
    __local ImprovedNoise s_oct1[8];
    __local float s_vol[8][32];

    uint tid = get_local_id(0);
    uint warp_in_blk = tid >> 5;
    uint lane = tid & 31u;
    uint z_idx = lane >> 1;
    uint x_half = lane & 1u;
    uint x_start = x_half * 8u;

    uint hits_len = min(*hits_len_ptr, max_hits);
    uint num_blocks = get_num_groups(0);
    uint total_chunks = (hits_len + 7u) >> 3;

    float cell_a = CELL_A;
    float step = cell_a * 0.25f;
    float band_mid = 0.5f * (HALF_LO + HALF_HI);
    float inv_hw = 1.0f / fmax(0.5f * (HALF_HI - HALF_LO), 0.01f);

    for (uint chunk = get_group_id(0); chunk < total_chunks; chunk += num_blocks) {
        uint hi = (chunk << 3) + warp_in_blk;
        bool active = hi < hits_len;
        Hit0A h;
        if (active) {
            h = hits[hi];
            uint sidx = h.seed_idx;
            __global const uint *src0 = (__global const uint *)&octs_0a[sidx];
            __global const uint *src1 = (__global const uint *)&octs_1a[sidx];
            __local uint *dst0 = (__local uint *)&s_oct0[warp_in_blk];
            __local uint *dst1 = (__local uint *)&s_oct1[warp_in_blk];
            for (uint i = lane; i < 68; i += 32) {
                dst0[i] = src0[i];
                dst1[i] = src1[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float local_vol = 0.0f;
        if (active) {
            __local const ImprovedNoise *oct0 = &s_oct0[warp_in_blk];
            __local const ImprovedNoise *oct1 = &s_oct1[warp_in_blk];

            int nx_i = (int)(h.packed_nx_nz >> 8);
            int nz_i = (int)(h.packed_nx_nz & 255u);

            int z0_q = (int)z_idx + 2;
            int iz0 = nz_i + (z0_q >> 2);
            uint z0_rem = (uint)(z0_q & 3);
            float fzr0 = OCT0_FRAC[z0_rem];
            float fz0  = OCT0_SS[z0_rem];

            int iy0 = (int)floor(oct0->yo);
            float fyr0 = oct0->yo - (float)iy0;
            float fy0 = smoothstep_f(fyr0);

            float cx = ((float)nx_i + 2.5f - oct0->xo) * cell_a;
            float cz = ((float)nz_i + 2.5f - oct0->zo) * cell_a;
            float wz = cz + ((float)z_idx - 7.5f) * step;
            float wx_base = cx + ((float)x_start - 7.5f) * step;

            int iy1 = (int)floor(oct1->yo);
            float fyr1 = oct1->yo - (float)iy1;
            float fy1 = smoothstep_f(fyr1);
            float z1c = wz * IF1 + oct1->zo;
            int iz1 = (int)floor(z1c);
            float fzr1 = z1c - (float)iz1;
            float fz1 = smoothstep_f(fzr1);

            int ix0_base = nx_i + (int)(x_half * 2u);
            uchar c0[8], c1[8];
            float x1c = wx_base * IF1 + oct1->xo;
            int cur_ix1 = 0x7FFFFFFF;

            #define STEP_K(K, DO_FETCH0, IX0_OFF, FRAC_IDX) { \
                if (DO_FETCH0) fetch_cell(oct0, ix0_base + (IX0_OFF), iy0, iz0, c0); \
                float n0 = eval_cell(c0, OCT0_FRAC[FRAC_IDX], fyr0, fzr0, OCT0_SS[FRAC_IDX], fy0, fz0); \
                float x1_cur = x1c + (float)(K) * OCT1_STEP; \
                int ix1 = (int)floor(x1_cur); \
                float fxr1 = x1_cur - (float)ix1; \
                if (ix1 != cur_ix1) { fetch_cell(oct1, ix1, iy1, iz1, c1); cur_ix1 = ix1; } \
                float n1 = eval_cell(c1, fxr1, fyr1, fzr1, smoothstep_f(fxr1), fy1, fz1); \
                float val = fma(n0, VF0, n1 * VF1); \
                local_vol += (GATE_MODE == 0) ? fmax(0.0f, HALF_HI - val) : ((GATE_MODE == 1) ? fmax(0.0f, val - HALF_LO) : fmax(0.0f, 1.0f - fabs(val - band_mid) * inv_hw)); \
            }
            STEP_K(0, 1, 0, 2)
            STEP_K(1, 0, 0, 3)
            STEP_K(2, 1, 1, 0)
            STEP_K(3, 0, 1, 1)
            STEP_K(4, 0, 1, 2)
            STEP_K(5, 0, 1, 3)
            STEP_K(6, 1, 2, 0)
            STEP_K(7, 0, 2, 1)
            #undef STEP_K

            s_vol[warp_in_blk][lane] = local_vol;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (active && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 32; j++) total += s_vol[warp_in_blk][j];
            if (total >= min_a01_vol) {
                uint oidx = atomic_inc(out_len);
                if (oidx < max_out) {
                    HitA01 res;
                    res.seed = seeds[h.seed_idx];
                    res.packed_nx_nz = h.packed_nx_nz;
                    res.score_0a = h.score;
                    out_a01[oidx] = res;
                } else {
                    atomic_or(&overflow_flags[2], 1u);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

struct MultiGpuSlot {
    queue: ClCommandQueue,
    k_filter: ClKernel,
    k_init01a: ClKernel,
    k_scan0a: ClKernel,
    k_filter_a01: ClKernel,
    d_seeds: ClMem,
    d_seeds_len: ClMem,
    d_oct0a: ClMem,
    d_oct1a: ClMem,
    d_hits_0a: ClMem,
    d_hits_0a_len: ClMem,
    d_hits_a01: ClMem,
    d_hits_a01_len: ClMem,
    d_overflow: ClMem,
    h_hits_a01: Vec<GpuHitA01>,
    in_flight_s0: u64,
    in_flight_count: u64,
}

fn dispatch_flat_multi(
    hits: &mut [GpuHitA01],
    cpu_threads: usize,
    tx: &std::sync::mpsc::SyncSender<Vec<GpuHitA01>>,
    t0: &Instant,
    max_seconds: Option<f64>,
) {
    if hits.is_empty() {
        return;
    }
    hits.sort_unstable_by_key(|h| h.seed);
    let target_chunk = (hits.len() / cpu_threads.max(1)).max(16);
    let mut start = 0usize;
    while start < hits.len() {
        let mut end = (start + target_chunk).min(hits.len());
        let last_seed = hits[end - 1].seed;
        while end < hits.len() && hits[end].seed == last_seed {
            end += 1;
        }
        let mut payload = hits[start..end].to_vec();
        loop {
            if max_seconds.map_or(false, |m| t0.elapsed().as_secs_f64() >= m) {
                return;
            }
            match tx.try_send(payload) {
                Ok(()) => break,
                Err(std::sync::mpsc::TrySendError::Full(p)) => {
                    payload = p;
                    thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => return,
            }
        }
        start = end;
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct MultiHuntSummary {
    pub raw_seeds: u64,
    pub gpu_secs: f64,
    pub drain_secs: f64,
    pub crunchy: u64,
    pub hits_0a: u64,
    pub hits_a01: u64,
    pub passed_a: u64,
    pub passed_b: u64,
    pub crt_checked: u64,
    pub replays: u64,
    pub best_coarse: Option<MultiCrtHit>,
    pub best_exact: Option<ExactBiomeHit>,
    pub finds: Vec<ExactBiomeHit>,
}

/// Runs the generalized RTX 5080 OpenCL + AVX-512 Mod-331 CRT hunter for ANY Overworld 26.3 biome!
pub fn run_multi_gpu_hunt(
    cfg: MultiSearchConfig,
    start_seed: u64,
    cpu_threads: usize,
    max_seconds: Option<f64>,
    output_path: Option<String>,
) -> Result<Vec<ExactBiomeHit>, String> {
    let summary = run_multi_gpu_hunt_ext(cfg, start_seed, cpu_threads, max_seconds, output_path, false, false)?;
    Ok(summary.finds)
}

/// Extended multi-biome GPU runner returning full funnel telemetry and (in `proof_mode`) verifying the
/// single best coarse candidate found during the timed run with exact `MC-Measure 26.3`.
pub fn run_multi_gpu_hunt_ext(
    cfg: MultiSearchConfig,
    start_seed: u64,
    cpu_threads: usize,
    max_seconds: Option<f64>,
    output_path: Option<String>,
    proof_mode: bool,
    quiet: bool,
) -> Result<MultiHuntSummary, String> {
    init_mc_lut();

    unsafe {
        let api = ClApi::load()?;
        let mut nplat = 0u32;
        check_cl((api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat), "clGetPlatformIDs")?;
        let mut plats = vec![ptr::null_mut(); nplat as usize];
        check_cl((api.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), ptr::null_mut()), "clGetPlatformIDs")?;

        let mut dev: ClDeviceId = ptr::null_mut();
        for plat in plats {
            let mut ndev = 0u32;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut ndev) == CL_SUCCESS && ndev > 0 {
                check_cl((api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 1, &mut dev, ptr::null_mut()), "clGetDeviceIDs")?;
                break;
            }
        }
        if dev.is_null() {
            return Err("No OpenCL GPU found".into());
        }

        let mut name_buf = [0u8; 256];
        (api.clGetDeviceInfo)(dev, CL_DEVICE_NAME, 256, name_buf.as_mut_ptr() as *mut c_void, ptr::null_mut());
        let dev_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char).to_string_lossy().trim().to_string();
        let mut cus = 0u32;
        (api.clGetDeviceInfo)(dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut cus as *mut u32 as *mut c_void, ptr::null_mut());

        let mut err = 0;
        let ctx: ClContext = (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
        check_cl(err, "clCreateContext")?;

        let biome = cfg.biome;
        let noise = biome.primary;
        let nh = noise.fork_hash(cfg.large_biomes);
        let specs = noise.build_specs(cfg.large_biomes, false);
        let (offs, ws) = noise.stage0_layout();
        let first = noise.first_octave(cfg.large_biomes);
        let oct0_h = specs[0].hash;
        let oct1_h = specs[1].hash;
        let gate_mode_i = match biome.mode {
            GateMode::ExtremeLow => 0,
            GateMode::ExtremeHigh => 1,
            GateMode::MidBandFlat => 2,
        };
        let opts_str = format!(
            "-DNOISE_LO={}UL -DNOISE_HI={}UL \
             -DNOISE_LO_LO=0x{:08x} -DNOISE_LO_HI=0x{:08x} \
             -DNOISE_HI_LO=0x{:08x} -DNOISE_HI_HI=0x{:08x} \
             -DOCT0_LO={}UL -DOCT0_HI={}UL -DOCT1_LO={}UL -DOCT1_HI={}UL \
             -DW0={:.8}f -DW1={:.8}f -DW2={:.8}f -DHAS_W2={} \
             -DVF0={:.10}f -DVF1={:.10}f -DIF1={:.12}f -DCELL_A={:.4}f -DOCT1_STEP={:.4}f \
             -DGATE_MODE={} -DHALF_LO={:.6}f -DHALF_HI={:.6}f \
             -cl-mad-enable -cl-fast-relaxed-math",
            nh.lo, nh.hi,
            nh.lo as u32, (nh.lo >> 32) as u32,
            nh.hi as u32, (nh.hi >> 32) as u32,
            oct0_h.lo, oct0_h.hi,
            oct1_h.lo, oct1_h.hi,
            ws[0], ws[1], ws[2], if ws[2] > 0.0 { 1 } else { 0 },
            specs[0].value_factor, specs[1].value_factor,
            specs[1].input_factor, noise.cell_quarts(cfg.large_biomes), noise.gpu_oct1_step(),
            gate_mode_i, biome.half_lo, biome.half_hi,
        );

        let src_c = CString::new(MULTI_OPENCL_SRC).unwrap();
        let src_ptr = src_c.as_ptr();
        let src_len = MULTI_OPENCL_SRC.len();
        let prog: ClProgram = (api.clCreateProgramWithSource)(ctx, 1, &src_ptr, &src_len, &mut err);
        check_cl(err, "clCreateProgramWithSource")?;
        let opts_c = CString::new(opts_str).unwrap();
        let build_err = (api.clBuildProgram)(prog, 1, &dev, opts_c.as_ptr(), ptr::null(), ptr::null_mut());
        if build_err != CL_SUCCESS {
            let mut log_sz = 0usize;
            (api.clGetProgramBuildInfo)(prog, dev, CL_PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut log_sz);
            let mut log = vec![0u8; log_sz.max(1)];
            (api.clGetProgramBuildInfo)(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.as_mut_ptr() as *mut c_void, ptr::null_mut());
            return Err(format!("OpenCL multi build failed ({}):\n{}", build_err, String::from_utf8_lossy(&log)));
        }

        // Permute gradient indices by NEG_GRAD for ExtremeHigh so the exact same 5-bit SWAR scanner &
        // constant offset find tall positive plateaus with identical distribution to Mushroom Fields!
        let flip = biome.mode == GateMode::ExtremeHigh;
        let mut flat_k0a = Vec::with_capacity(1152);
        for dnx in 0..6 {
            for dnz in 0..6 {
                for p in 0..16 {
                    let gp = if flip { NEG_GRAD[p] } else { p };
                    flat_k0a.push(KERNEL_0A[dnx][dnz][gp][0]);
                    flat_k0a.push(KERNEL_0A[dnx][dnz][gp][1]);
                }
            }
        }
        let d_kern_0a = (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, flat_k0a.len() * 4, flat_k0a.as_mut_ptr() as *mut c_void, &mut err);
        check_cl(err, "clCreateBuffer(kern_0a)")?;

        let base_shift: u32 = if biome.mode == GateMode::MidBandFlat { 27 } else { 28 };
        let ref_q = match noise {
            NoiseKind::Temperature => 0.00022f32,
            NoiseKind::Humidity => 0.00060f32,
            NoiseKind::Erosion => 0.0014f32,
            NoiseKind::Weirdness => 0.0145f32,
            _ => 0.0025f32,
        };
        let q_scale = (cfg.q_max / ref_q).powi(if ws[2] <= 0.0 { 2 } else { 3 }).max(1.0);
        let shift_down = (q_scale.log2().ceil().max(0.0) as u32).min(5);
        let batch_raw_seeds: u64 = 1u64 << base_shift.saturating_sub(shift_down).max(20);
        let max_crunchy: u32 = 1 << 17;
        let max_hits_0a: u32 = 1 << 19;
        let max_hits_a01: u32 = 1 << 16;

        let h0s = step_fork_state(HASH_OCTAVE[(first + offs[0] as i32 + 12) as usize]);
        let h1s = step_fork_state(HASH_OCTAVE[(first + offs[1] as i32 + 12) as usize]);
        let h2s = step_fork_state(HASH_OCTAVE[(first + offs[2] as i32 + 12) as usize]);
        let lut = build_multi_stage0_lut(noise, biome.mode, cfg.q_max, cfg.large_biomes);
        let d_lut = (api.clCreateBuffer)(
            ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            lut.len() * 4,
            lut.as_ptr() as *mut c_void,
            &mut err,
        );
        check_cl(err, "clCreateBuffer(d_lut)")?;
        let gpu_min_a01_vol = (cfg.min_a01_vol * 0.96).max(0.5);

        let create_slot = || -> Result<MultiGpuSlot, String> {
            let mut e = 0;
            let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut e);
            check_cl(e, "clCreateCommandQueue")?;
            let mk_k = |nm: &str| -> Result<ClKernel, String> {
                let c = CString::new(nm).unwrap();
                let mut ke = 0;
                let k = (api.clCreateKernel)(prog, c.as_ptr(), &mut ke);
                check_cl(ke, nm)?;
                Ok(k)
            };
            let k_filter = mk_k("filter_seeds_multi")?;
            let k_init01a = mk_k("init_01a_multi")?;
            let k_scan0a = mk_k("scan_0a_multi")?;
            let k_filter_a01 = mk_k("filter_a01_multi")?;
            let mk_b = |bytes: usize| -> Result<ClMem, String> {
                let mut be = 0;
                let m = (api.clCreateBuffer)(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut be);
                check_cl(be, "clCreateBuffer")?;
                Ok(m)
            };
            let d_seeds = mk_b(max_crunchy as usize * 8)?;
            let d_seeds_len = mk_b(4)?;
            let d_oct0a = mk_b(max_crunchy as usize * 272)?;
            let d_oct1a = mk_b(max_crunchy as usize * 272)?;
            let d_hits_0a = mk_b(max_hits_0a as usize * 12)?;
            let d_hits_0a_len = mk_b(4)?;
            let d_hits_a01 = mk_b(max_hits_a01 as usize * std::mem::size_of::<GpuHitA01>())?;
            let d_hits_a01_len = mk_b(4)?;
            let d_overflow = mk_b(16)?;

            macro_rules! sa {
                ($k:expr, $i:expr, $v:expr) => {{
                    let val = $v;
                    check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
                }};
            }
            sa!(k_filter, 1, cfg.q_max);
            sa!(k_filter, 2, d_seeds);
            sa!(k_filter, 3, d_seeds_len);
            sa!(k_filter, 4, max_crunchy);
            sa!(k_filter, 5, h0s.lo);
            sa!(k_filter, 6, h0s.hi);
            sa!(k_filter, 7, h1s.lo);
            sa!(k_filter, 8, h1s.hi);
            sa!(k_filter, 9, h2s.lo);
            sa!(k_filter, 10, h2s.hi);
            sa!(k_filter, 11, d_lut);
            sa!(k_filter, 12, XRSR_MIX1);
            sa!(k_filter, 13, XRSR_MIX2);
            sa!(k_filter, 14, d_overflow);

            sa!(k_init01a, 0, d_seeds);
            sa!(k_init01a, 1, d_seeds_len);
            sa!(k_init01a, 2, max_crunchy);
            sa!(k_init01a, 3, d_oct0a);
            sa!(k_init01a, 4, d_oct1a);

            sa!(k_scan0a, 0, d_seeds_len);
            sa!(k_scan0a, 1, max_crunchy);
            sa!(k_scan0a, 2, d_oct0a);
            sa!(k_scan0a, 3, d_kern_0a);
            sa!(k_scan0a, 4, cfg.thresh_0a);
            sa!(k_scan0a, 5, d_hits_0a);
            sa!(k_scan0a, 6, d_hits_0a_len);
            sa!(k_scan0a, 7, max_hits_0a);
            sa!(k_scan0a, 8, d_overflow);

            sa!(k_filter_a01, 0, d_seeds);
            sa!(k_filter_a01, 1, d_hits_0a);
            sa!(k_filter_a01, 2, d_hits_0a_len);
            sa!(k_filter_a01, 3, max_hits_0a);
            sa!(k_filter_a01, 4, d_oct0a);
            sa!(k_filter_a01, 5, d_oct1a);
            sa!(k_filter_a01, 6, gpu_min_a01_vol);
            sa!(k_filter_a01, 7, d_hits_a01);
            sa!(k_filter_a01, 8, d_hits_a01_len);
            sa!(k_filter_a01, 9, max_hits_a01);
            sa!(k_filter_a01, 10, d_overflow);

            Ok(MultiGpuSlot {
                queue, k_filter, k_init01a, k_scan0a, k_filter_a01,
                d_seeds, d_seeds_len, d_oct0a, d_oct1a, d_hits_0a, d_hits_0a_len,
                d_hits_a01, d_hits_a01_len, d_overflow,
                h_hits_a01: vec![GpuHitA01 { seed: 0, packed_nx_nz: 0, score_0a: 0.0 }; max_hits_a01 as usize],
                in_flight_s0: 0,
                in_flight_count: 0,
            })
        };

        if !quiet {
            println!(
                "[GPU-MULTI] {} ({} SMs) + {} AVX-512 workers | biome={} (id={} y={} noise={} mode={}) | WR={:.2}m | batch=2^{}",
                dev_name,
                cus,
                cpu_threads,
                biome.name,
                biome.id,
                biome.sample_y,
                noise.short_name(),
                biome.mode_short(),
                biome.wr_target(cfg.large_biomes, false) as f64 / 1e6,
                batch_raw_seeds.trailing_zeros(),
            );
        }

        let mut slots = [create_slot()?, create_slot()?];
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<GpuHitA01>>(16);
        let rx = Arc::new(Mutex::new(rx));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let finds = Arc::new(Mutex::new(Vec::<ExactBiomeHit>::new()));
        let best_coarse_shared = Arc::new(Mutex::new(None::<MultiCrtHit>));
        let best_exact_shared = Arc::new(Mutex::new(None::<ExactBiomeHit>));
        let cpu_a = Arc::new(AtomicU64::new(0));
        let cpu_b = Arc::new(AtomicU64::new(0));
        let cpu_crt = Arc::new(AtomicU64::new(0));
        let cpu_coarse_hits = Arc::new(AtomicU64::new(0));
        let cpu_best_coarse = Arc::new(AtomicU64::new(0));
        let cpu_best = Arc::new(AtomicU64::new(0));

        let mut workers = Vec::with_capacity(cpu_threads);
        for _ in 0..cpu_threads {
            let rx = Arc::clone(&rx);
            let stop_w = Arc::clone(&stop_flag);
            let finds = Arc::clone(&finds);
            let best_coarse_shared = Arc::clone(&best_coarse_shared);
            let best_exact_shared = Arc::clone(&best_exact_shared);
            let cpu_a = Arc::clone(&cpu_a);
            let cpu_b = Arc::clone(&cpu_b);
            let cpu_crt = Arc::clone(&cpu_crt);
            let cpu_coarse_hits = Arc::clone(&cpu_coarse_hits);
            let cpu_best_coarse = Arc::clone(&cpu_best_coarse);
            let cpu_best = Arc::clone(&cpu_best);
            let out_p = output_path.clone();
            workers.push(thread::spawn(move || {
                let mut scratch = MultiScratch::new();
                let mut peaks_buf: Vec<(u8, u8, f32)> = Vec::with_capacity(32);
                let mut hits: Vec<MultiCrtHit> = Vec::with_capacity(16);
                let mut local_best_c: Option<MultiCrtHit> = None;
                let verify = |ch: &MultiCrtHit, sample_y: i32| {
                    if let Some(exact) = verify_multi_candidate(sample_y,ch, &cfg) {
                        cpu_best.fetch_max(exact.area_blocks, Ordering::Relaxed);
                        {
                            let mut be = best_exact_shared.lock().unwrap();
                            if be.as_ref().map_or(true, |p| exact.area_blocks > p.area_blocks) {
                                *be = Some(exact.clone());
                            }
                        }
                        if !quiet {
                            let wr = cfg.biome.wr_target(cfg.large_biomes, false);
                            let tag = if exact.area_blocks > wr { "*** NEW WR ***" } else { "HIT" };
                            println!(
                                "\n[{}] {} {} | seed={} pos=({},{}) y={} | area={:.3}m blocks^2 (1:4={}) | dims={}x{} | WR={:.2}m",
                                tag,
                                cfg.biome.name,
                                if cfg.large_biomes { "LB" } else { "SB" },
                                exact.seed as i64,
                                exact.block_x,
                                exact.block_z,
                                exact.sample_y,
                                exact.area_blocks as f64 / 1e6,
                                exact.area_blocks / 16,
                                exact.width_blocks,
                                exact.height_blocks,
                                wr as f64 / 1e6,
                            );
                        }
                        if let Some(ref p) = out_p {
                            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                                use std::io::Write;
                                let line = format!(
                                    "biome={} lb={} y={} seed={} x={} z={} area={} cells={} dims={}x{}\n",
                                    cfg.biome.slug, cfg.large_biomes, exact.sample_y,
                                    exact.seed as i64, exact.block_x, exact.block_z,
                                    exact.area_blocks, exact.area_blocks / 16,
                                    exact.width_blocks, exact.height_blocks
                                );
                                let _ = f.write_all(line.as_bytes());
                            }
                        }
                        finds.lock().unwrap().push(exact);
                    }
                };
                while !stop_w.load(Ordering::Relaxed) {
                    let chunk = match rx.lock().unwrap().recv() {
                        Ok(c) => c,
                        Err(_) => break,
                    };
                    let mut i = 0usize;
                    while i < chunk.len() && !stop_w.load(Ordering::Relaxed) {
                        let seed = chunk[i].seed;
                        peaks_buf.clear();
                        while i < chunk.len() && chunk[i].seed == seed {
                            let h = chunk[i];
                            peaks_buf.push(((h.packed_nx_nz >> 8) as u8, (h.packed_nx_nz & 255) as u8, h.score_0a));
                            i += 1;
                        }
                        hits.clear();
                        let mut la = 0u64;
                        let mut lb = 0u64;
                        let mut lcrt = 0u64;
                        let prev_best_area = local_best_c.map_or(0, |h| h.coarse_area);
                        process_multi_gpu_hits(
                            seed,
                            &peaks_buf,
                            &cfg,
                            &mut scratch,
                            &mut hits,
                            &mut local_best_c,
                            &mut la,
                            &mut lb,
                            &mut lcrt,
                        );
                        if let Some(bc) = local_best_c {
                            if bc.coarse_area > prev_best_area {
                                cpu_best_coarse.fetch_max(bc.coarse_area, Ordering::Relaxed);
                            }
                        }
                        cpu_a.fetch_add(la, Ordering::Relaxed);
                        cpu_b.fetch_add(lb, Ordering::Relaxed);
                        cpu_crt.fetch_add(lcrt, Ordering::Relaxed);
                        if !hits.is_empty() && !stop_w.load(Ordering::Relaxed) {
                            cpu_coarse_hits.fetch_add(hits.len() as u64, Ordering::Relaxed);
                            hits.sort_unstable_by(|a, b| b.coarse_area.cmp(&a.coarse_area));
                            for ch in hits.iter().take(1) {
                                if stop_w.load(Ordering::Relaxed) { break; }
                                verify(ch,cfg.biome.sample_y);
                            }
                        }
                    }
                }
                if let Some(bc) = local_best_c {
                    let mut g = best_coarse_shared.lock().unwrap();
                    if g.map_or(true, |prev| bc.coarse_area > prev.coarse_area) {
                        *g = Some(bc);
                    }
                }
            }));
        }

        let enqueue = |slot: &mut MultiGpuSlot, s0: u64, raw_count: u64| -> Result<(), String> {
            static ZEROS: [u32; 4] = [0u32; 4];
            let lws_256 = 256usize;
            let lws_32 = 32usize;
            let filter_threads = ((raw_count / 64) as usize).max(256);
            let init_gws = max_crunchy as usize;
            let scan_gws = 2048usize * 256;
            let a01_gws = 1024usize * 256;
            check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_seeds_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w seeds_len")?;
            check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_hits_0a_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w 0a_len")?;
            check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_hits_a01_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w a01_len")?;
            check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_overflow, 0, 0, 16, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;
            check_cl((api.clSetKernelArg)(slot.k_filter, 0, 8, &s0 as *const u64 as *const c_void), "set s0")?;
            check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_filter, 1, ptr::null(), &filter_threads, &lws_256, 0, ptr::null(), ptr::null_mut()), "filter")?;
            check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_init01a, 1, ptr::null(), &init_gws, &lws_32, 0, ptr::null(), ptr::null_mut()), "init01a")?;
            check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_scan0a, 1, ptr::null(), &scan_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "scan0a")?;
            check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_filter_a01, 1, ptr::null(), &a01_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "filter_a01")?;
            check_cl((api.clFlush)(slot.queue), "clFlush")?;
            slot.in_flight_s0 = s0;
            slot.in_flight_count = raw_count;
            Ok(())
        };

        let mut cur_s = start_seed ^ XRSR_SILVER_RATIO;
        let s_stride = batch_raw_seeds.wrapping_mul(XRSR_GOLDEN_RATIO);
        let mut replay_queue: Vec<(u64, u64)> = Vec::new();
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let (mut tot_raw, mut tot_cr, mut tot_0a, mut tot_a01, mut tot_replays) = (0u64, 0u64, 0u64, 0u64, 0u64);

        enqueue(&mut slots[0], cur_s, batch_raw_seeds)?;
        cur_s = cur_s.wrapping_add(s_stride);
        let mut cur_slot = 0usize;

        while !stop_flag.load(Ordering::Relaxed) {
            let next_slot = cur_slot ^ 1;
            let time_left = max_seconds.map_or(true, |m| t0.elapsed().as_secs_f64() < m);
            let launching_next = time_left;
            if launching_next {
                let (ns, nc) = if let Some(it) = replay_queue.pop() {
                    it
                } else {
                    let s = cur_s;
                    cur_s = cur_s.wrapping_add(s_stride);
                    (s, batch_raw_seeds)
                };
                enqueue(&mut slots[next_slot], ns, nc)?;
            }

            let slot = &mut slots[cur_slot];
            let (mut n_cr, mut n_0a, mut n_a01) = (0u32, 0u32, 0u32);
            let mut ovf = [0u32; 4];
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_seeds_len, 0, 0, 4, &mut n_cr as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r cr")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_hits_0a_len, 0, 0, 4, &mut n_0a as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r 0a")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_overflow, 0, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r ovf")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_hits_a01_len, CL_TRUE, 0, 4, &mut n_a01 as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r a01")?;

            let global_ovf = (ovf[0] & 2) != 0 || (ovf[1] & 4) != 0 || ovf[2] != 0;
            if global_ovf && slot.in_flight_count >= 65536 && time_left {
                let half = slot.in_flight_count / 2;
                let s_a = slot.in_flight_s0;
                let s_b = s_a.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO));
                replay_queue.push((s_b, half));
                replay_queue.push((s_a, half));
                tot_replays += 1;
            } else {
                let n_read = n_a01.min(max_hits_a01) as usize;
                if n_read > 0 && time_left {
                    check_cl((api.clEnqueueReadBuffer)(
                        slot.queue, slot.d_hits_a01, CL_TRUE, 0,
                        n_read * std::mem::size_of::<GpuHitA01>(),
                        slot.h_hits_a01.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut(),
                    ), "r hits_a01")?;
                    dispatch_flat_multi(&mut slot.h_hits_a01[..n_read], cpu_threads, &tx, &t0, max_seconds);
                }
                tot_raw += slot.in_flight_count;
                tot_cr += n_cr.min(max_crunchy) as u64;
                tot_0a += n_0a.min(max_hits_0a) as u64;
                tot_a01 += n_read as u64;
            }

            let elapsed = t0.elapsed().as_secs_f64();
            let done = !launching_next;
            if !quiet && (last_print.elapsed().as_secs_f64() >= 2.0 || done) {
                println!(
                    "[MULTI {:5.1}s] {:.2}B seeds ({:.2}B/s) | cr:{} -> 0A:{} -> A01:{} -> A:{} -> B:{} -> CRT:{} -> coarse:{} | best_c={:.2}m best={:.2}m{}",
                    elapsed,
                    tot_raw as f64 / 1e9,
                    (tot_raw as f64 / elapsed.max(1e-6)) / 1e9,
                    tot_cr, tot_0a, tot_a01,
                    cpu_a.load(Ordering::Relaxed),
                    cpu_b.load(Ordering::Relaxed),
                    cpu_crt.load(Ordering::Relaxed),
                    cpu_coarse_hits.load(Ordering::Relaxed),
                    cpu_best_coarse.load(Ordering::Relaxed) as f64 / 1e6,
                    cpu_best.load(Ordering::Relaxed) as f64 / 1e6,
                    if tot_replays > 0 { format!(" replays={}", tot_replays) } else { String::new() }
                );
                last_print = Instant::now();
            }
            if done {
                stop_flag.store(true, Ordering::Relaxed);
                break;
            }
            cur_slot = next_slot;
        }
        let gpu_secs = t0.elapsed().as_secs_f64();

        drop(tx);
        for w in workers { let _ = w.join(); }
        let drain_s = t0.elapsed().as_secs_f64();
        if !quiet {
            println!(
                "[DRAINED {:5.2}s] {:.2}B seeds -> {:.2}B/s end-to-end | A:{} -> B:{} -> CRT:{} -> coarse:{} | best_c={:.2}m best={:.2}m",
                drain_s,
                tot_raw as f64 / 1e9,
                (tot_raw as f64 / drain_s.max(1e-6)) / 1e9,
                cpu_a.load(Ordering::Relaxed),
                cpu_b.load(Ordering::Relaxed),
                cpu_crt.load(Ordering::Relaxed),
                cpu_coarse_hits.load(Ordering::Relaxed),
                cpu_best_coarse.load(Ordering::Relaxed) as f64 / 1e6,
                cpu_best.load(Ordering::Relaxed) as f64 / 1e6,
            );
        }

        for s in slots {
            (api.clFinish)(s.queue);
            for m in [s.d_seeds, s.d_seeds_len, s.d_oct0a, s.d_oct1a, s.d_hits_0a, s.d_hits_0a_len, s.d_hits_a01, s.d_hits_a01_len, s.d_overflow] {
                (api.clReleaseMemObject)(m);
            }
            for k in [s.k_filter, s.k_init01a, s.k_scan0a, s.k_filter_a01] {
                (api.clReleaseKernel)(k);
            }
            (api.clReleaseCommandQueue)(s.queue);
        }
        (api.clReleaseMemObject)(d_lut);
        (api.clReleaseMemObject)(d_kern_0a);
        (api.clReleaseProgram)(prog);
        (api.clReleaseContext)(ctx);

        let best_coarse = Arc::try_unwrap(best_coarse_shared).unwrap().into_inner().unwrap();
        let mut best_exact = Arc::try_unwrap(best_exact_shared).unwrap().into_inner().unwrap();
        let finds_vec = Arc::try_unwrap(finds).unwrap().into_inner().unwrap();

        // In proof mode, always run exact MC-Measure 26.3 on the best coarse candidate found so we prove
        // end-to-end verified seed production even when below the 70%-of-WR reporting floor!
        if proof_mode && best_exact.is_none() {
            if let Some(bc) = best_coarse {
                let max_cells = if cfg.large_biomes { 150_000_000 } else { 20_000_000 };
                best_exact = measure_exact_bounded(
                    bc.seed,
                    cfg.large_biomes,
                    cfg.biome.dim,
                    cfg.biome.id,
                    cfg.biome.sample_y,
                    bc.block_x,
                    bc.block_z,
                    max_cells,
                    !cfg.unbounded,
                );
            }
        }

        Ok(MultiHuntSummary {
            raw_seeds: tot_raw,
            gpu_secs,
            drain_secs: drain_s,
            crunchy: tot_cr,
            hits_0a: tot_0a,
            hits_a01: tot_a01,
            passed_a: cpu_a.load(Ordering::Relaxed),
            passed_b: cpu_b.load(Ordering::Relaxed),
            crt_checked: cpu_crt.load(Ordering::Relaxed),
            replays: tot_replays,
            best_coarse,
            best_exact,
            finds: finds_vec,
        })
    }
}

/// Survey strict origins or sample bounded sites for a finite Nether target.
pub fn run_site_hunt(
    origin: bool,
    target: Option<&'static BiomeSpec>,
    large: bool,
    start_seed: u64,
    threads: usize,
    max_seconds: Option<f64>,
    min_size: Option<u64>,
    output_path: Option<String>,
) -> Vec<ExactBiomeHit> {
    init_mc_lut();
    let stop = Arc::new(AtomicBool::new(false));
    let total_sites = Arc::new(AtomicU64::new(0));
    let total_coarse = Arc::new(AtomicU64::new(0));
    let finds = Arc::new(Mutex::new(Vec::<ExactBiomeHit>::new()));
    let next_idx = Arc::new(AtomicU64::new(0));

    let indices: Vec<_> = crate::biomes::ALL_BIOMES
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            target
                .map_or(b.dim == DIM_OVERWORLD, |spec| spec.id == b.id)
                .then_some(i)
        })
        .collect();
    println!(
        "[SITES] {} threads, {} biome(s), origin={}",
        threads,
        indices.len(),
        origin
    );

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let stop = Arc::clone(&stop);
        let total_sites = Arc::clone(&total_sites);
        let total_coarse = Arc::clone(&total_coarse);
        let finds = Arc::clone(&finds);
        let next_idx = Arc::clone(&next_idx);
        let out_p = output_path.clone();

        let scout = crate::connectivity::Scout::new(&indices, large, origin);
        handles.push(thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let base = next_idx.fetch_add(32, Ordering::Relaxed);
                let mut checked=0;
                let mut l_coarse=0;
                for off in 0..32 {
                    if stop.load(Ordering::Relaxed) {break;}
                    let (seed, x, z) = if origin {
                        (start_seed.wrapping_add(base + off), 0, 0)
                    } else {
                        let idx = base + off;
                        let s = mix64(start_seed.wrapping_add((idx / 32).wrapping_mul(XRSR_GOLDEN_RATIO)));
                        let site = idx % 32;
                        if site == 0 {
                            (s, 0, 0)
                        } else {
                            let c = mix64(s ^ site.wrapping_mul(XRSR_GOLDEN_RATIO));
                            let axis = |n: u32| ((n as u64 * 15_000_000 >> 32) as i32 - 7_500_000) * 4;
                            (s, axis(c as u32), axis((c >> 32) as u32))
                        }
                    };
                    checked += 1;
                    scout.site(seed, large, x, z, origin, false, min_size, |_| false, |idx, sample_y, _, sx, sz| {
                        let spec=&crate::biomes::ALL_BIOMES[idx];
                        let wr=spec.wr_target(large,origin);
                        let min_report=min_size.unwrap_or(wr*7/10);
                        let dim=spec.dim;
                        l_coarse+=1;
                    let max_cells = if large { 150_000_000 } else { 15_000_000 };
                    if let Some(exact) = measure_exact_bounded(seed, large, dim, spec.id, sample_y, sx, sz, max_cells, true) {
                        if exact.area_blocks >= min_report {
                            let tag = if exact.area_blocks > wr { "NEW WR" } else { "HIT" };
                            println!(
                                "\n[{}] {} {} | seed={} pos=({},{}) y={} | area={:.3}m blocks^2 (1:4={}) | dims={}x{} | WR={:.2}m",
                                tag,
                                spec.name,
                                if large { "LB" } else { "SB" },
                                exact.seed as i64, sx, sz, sample_y,
                                exact.area_blocks as f64 / 1e6,
                                exact.area_blocks / 16,
                                exact.width_blocks,
                                exact.height_blocks,
                                wr as f64 / 1e6,
                            );
                            if let Some(ref p) = out_p {
                                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                                    use std::io::Write;
                                    let line = format!(
                                        "biome={} lb={} origin={} y={} seed={} x={} z={} area={} cells={} dims={}x{}\n",
                                        spec.slug, large, origin, sample_y, exact.seed as i64, sx, sz,
                                        exact.area_blocks, exact.area_blocks / 16,
                                        exact.width_blocks, exact.height_blocks
                                    );
                                    let _ = f.write_all(line.as_bytes());
                                }
                            }
                            finds.lock().unwrap().push(exact);
                        }
                    }
                    });
                }
                total_sites.fetch_add(checked, Ordering::Relaxed);
                total_coarse.fetch_add(l_coarse, Ordering::Relaxed);
            }
        }));
    }

    let t0 = Instant::now();
    loop {
        thread::sleep(std::time::Duration::from_millis(500));
        let elapsed = t0.elapsed().as_secs_f64();
        let done = max_seconds.map_or(false, |m| elapsed >= m);
        if done || (elapsed as u64) % 2 == 0 {
            let s = total_sites.load(Ordering::Relaxed);
            println!(
                "[SITES {:5.1}s] {:.2}M sites ({:.2}k/s) | coarse:{} | finds={}",
                elapsed,
                s as f64 / 1e6,
                (s as f64 / elapsed.max(1e-6)) / 1e3,
                total_coarse.load(Ordering::Relaxed),
                finds.lock().unwrap().len(),
            );
        }
        if done {
            stop.store(true, Ordering::Relaxed);
            break;
        }
    }

    for h in handles {
        let _ = h.join();
    }
    Arc::try_unwrap(finds).unwrap().into_inner().unwrap()
}
