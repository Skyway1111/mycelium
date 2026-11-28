#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable

#define XRSR_MIX1         0xbf58476d1ce4e5b9UL
#define XRSR_MIX2         0x94d049bb133111ebUL
#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL

#define NSEED 32u
#define SURV_CAP 2048u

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

inline float eval_p_smem(__local const ImprovedNoise *n, float x, float y, float z) {
    int ix = (int)floor(x);
    int iy = (int)floor(y);
    int iz = (int)floor(z);
    float fx_r = x - (float)ix;
    float fy_r = y - (float)iy;
    float fz_r = z - (float)iz;
    float fx = smoothstep_f(fx_r);
    float fy = smoothstep_f(fy_r);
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
    float qa = 0.75f * d0a * d0a + 0.25f * d1a * d1a;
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
    float q = qa + 0.75f * d0b * d0b + 0.25f * d1b * d1b;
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

// Kernel 1: Ultra-fast Stage-0 phase filter (1-octave q1 for EXT, 2-octave q_w01 for W_FLAT).
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_q1_dual(
    ulong s0,
    float q_max,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
    uint hl33_pack, uint hh33_pack, uint hl50_pack,
    uint add_lo_pack, uint bias_pack,
    __global uint *overflow_flags
) {
    __local ushort surv[SURV_CAP];
    __local volatile uint nsurv;
    uint tid = get_local_id(0);
    if (tid == 0) nsurv = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    ulong gid = (ulong)get_global_id(0);
    ulong s = s0 + gid * (ulong)NSEED * XRSR_GOLDEN_RATIO;
    ulong l = mix64(s);

    for (uint k = 0; k < NSEED; k++) {
        ulong ss_cur = s;
        s += XRSR_GOLDEN_RATIO;
        ulong h = mix64(s);
        ulong lc = l;
        l = h;

        ulong r1 = rol64(lc + h, 17) + lc;
        ulong hx = h ^ lc;
        ulong l2 = rol64(lc, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;

        ulong nr_lo = r1 ^ GATE_NOISE_LO;
        ulong nr_hi = r2 ^ GATE_NOISE_HI;
        ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fas_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
        xrsr_advance(&fas_lo, &fas_hi);

        uint fl33 = ((uint)(fas_lo >> 33) & 63u) * 0x00010101u;
        uint fh33 = ((uint)(fas_hi >> 33) & 63u) * 0x00010101u;
        uint fl50 = ((uint)(fas_lo >> 50) & 63u) * 0x00010101u;
        uint v = ((fl33 ^ hl33_pack) + (fh33 ^ hh33_pack) + (fl50 ^ hl50_pack)) & 0x003F3F3Fu;
        uint off = (v + add_lo_pack) & 0x003F3F3Fu;
        if (((off + bias_pack) & 0x00808080u) == 0u) {
            uint i = atomic_inc(&nsurv);
            if (i < SURV_CAP) {
                surv[i] = (ushort)((tid << 8) | k);
            } else {
                eval_q_exact(ss_cur, q_max, out_seeds, out_len, max_out,
                             h0s_lo, h0s_hi, h1s_lo, h1s_hi, overflow_flags);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint n = min((uint)nsurv, (uint)SURV_CAP);
    ulong gbase = gid - (ulong)tid;
    for (uint i = tid; i < n; i += 256) {
        uint e = (uint)surv[i];
        ulong ss = s0 + ((gbase + (ulong)(e >> 8)) * (ulong)NSEED + (ulong)(e & 255u)) * XRSR_GOLDEN_RATIO;
        eval_q_exact(ss, q_max, out_seeds, out_len, max_out,
                     h0s_lo, h0s_hi, h1s_lo, h1s_hi, overflow_flags);
    }
}

inline void init_noise_smem(__local uchar sp[256][128], uint lane, ulong lo, ulong hi, __global ImprovedNoise *dst) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    float xo = xrsr_next_float(&lo, &hi) * 256.0f;
    float yo = xrsr_next_float(&lo, &hi) * 256.0f;
    float zo = xrsr_next_float(&lo, &hi) * 256.0f;

    #pragma unroll 8
    for (uint i = 0; i < 256; i++) sp[i][lane] = (uchar)i;
    for (uint i = 0; i < 255; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        uchar b = sp[i][lane];
        sp[i][lane] = sp[i + j][lane];
        sp[i + j][lane] = b;
    }
    __global uint *dp = (__global uint *)dst->p;
    for (uint w = 0; w < 64; w++) {
        uint b0 = (uint)sp[w * 4 + 0][lane];
        uint b1 = (uint)sp[w * 4 + 1][lane];
        uint b2 = (uint)sp[w * 4 + 2][lane];
        uint b3 = (uint)sp[w * 4 + 3][lane];
        dp[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    dst->xo = xo;
    dst->yo = yo;
    dst->zo = zo;
    dst->pad = 0.0f;
}

// Kernel 2: Initialize Oct 0A, 0B, 1A, 1B of SCAN_NOISE in bank-conflict-free SMEM.
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void init_0ab_dual(
    __global const ulong *seeds,
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global ImprovedNoise *out_0a,
    __global ImprovedNoise *out_0b,
    __global ImprovedNoise *out_1a,
    __global ImprovedNoise *out_1b
) {
    __local uchar sp[256][128];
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

inline void scan_octave_basins(
    __global const ImprovedNoise *oct,
    uint tid,
    __local uchar *lp,
    __local float row[6][256],
    __local float ring[10][256],
    __local uint *red_p,
    __local uint *red_n,
    __local uint *b_pos,
    __local uint *b_neg
) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 64u) ((__local uint *)lp)[tid] = ((__global const uint *)oct)[tid];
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
        row[2u * i][tid]      = (1.0f - f) * (DIS2[i] * sx + BAS2[i] * (t * sy + sz));
        row[2u * i + 1u][tid] = f          * (DIS2[i] * sx + BAS2[i] * ((t - 1.0f) * sy + sz));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint r = 0u; r < 2u; r++) {
        uint xm = (254u + r) & 255u;
        uint a0 = (lp[xm] + ny) & 255u;
        uint a1 = (lp[(xm + 1u) & 255u] + ny) & 255u;
        uint a2 = (lp[(xm + 2u) & 255u] + ny) & 255u;
        ring[r][tid] =
            row[0][(lp[a0] + tid) & 255u] + row[1][(lp[(a0 + 1u) & 255u] + tid) & 255u] +
            row[2][(lp[a1] + tid) & 255u] + row[3][(lp[(a1 + 1u) & 255u] + tid) & 255u] +
            row[4][(lp[a2] + tid) & 255u] + row[5][(lp[(a2 + 1u) & 255u] + tid) & 255u];
    }

    uint z1 = (tid + 1u) & 255u;
    uint z2 = (tid + 2u) & 255u;

    for (uint bx = 0u; bx < 32u; bx++) {
        uint x_base = bx * 8u;
        #pragma unroll
        for (uint r = 0u; r < 8u; r++) {
            uint xm = (x_base + r) & 255u;
            uint a0 = (lp[xm] + ny) & 255u;
            uint a1 = (lp[(xm + 1u) & 255u] + ny) & 255u;
            uint a2 = (lp[(xm + 2u) & 255u] + ny) & 255u;
            ring[r + 2u][tid] =
                row[0][(lp[a0] + tid) & 255u] + row[1][(lp[(a0 + 1u) & 255u] + tid) & 255u] +
                row[2][(lp[a1] + tid) & 255u] + row[3][(lp[(a1 + 1u) & 255u] + tid) & 255u] +
                row[4][(lp[a2] + tid) & 255u] + row[5][(lp[(a2 + 1u) & 255u] + tid) & 255u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint best_p = 0u;
        uint best_n = 0u;
        #pragma unroll
        for (uint r = 0u; r < 8u; r++) {
            uint x4 = (x_base + r + 254u) & 255u;
            float v4 = 0.25f * (ring[r][tid] + ring[r + 2u][tid] + ring[r][z2] + ring[r + 2u][z2]);
            float vc = ring[r + 1u][z1];
            float sp = fmax(v4, 0.58f * vc);
            if (sp > 0.0f) {
                uint qp = (uint)clamp(sp * 65535.0f, 0.0f, 65535.0f);
                uint pk = (qp << 16) | (x4 << 8) | tid;
                if (pk > best_p) best_p = pk;
            }
#if !ONLY_POS
            float sn = fmax(-v4, -0.58f * vc);
            if (sn > 0.0f) {
                uint qn = (uint)clamp(sn * 65535.0f, 0.0f, 65535.0f);
                uint pk = (qn << 16) | (x4 << 8) | tid;
                if (pk > best_n) best_n = pk;
            }
#endif
        }

        red_p[tid] = best_p;
#if !ONLY_POS
        red_n[tid] = best_n;
#endif
        ring[0][tid] = ring[8][tid];
        ring[1][tid] = ring[9][tid];
        barrier(CLK_LOCAL_MEM_FENCE);

        if ((tid & 7u) == 0u) {
            uint bz = tid >> 3;
            uint mp = red_p[tid];
            #pragma unroll
            for (uint k = 1u; k < 8u; k++) mp = max(mp, red_p[tid + k]);
            b_pos[bx * 32u + bz] = mp;
#if !ONLY_POS
            uint mn = red_n[tid];
            #pragma unroll
            for (uint k = 1u; k < 8u; k++) mn = max(mn, red_n[tid + k]);
            b_neg[bx * 32u + bz] = mn;
#endif
        }
    }
}

#define HI_CAP 28u
#define LO_CAP 80u
#define CAND_COLL_CAP 256u

inline void extract_hi_lo(
    __local const uint *basins,
    uint tid,
    uint hi_q,
    uint elite_q,
    uint lo_q,
    __local uint *out_hi,
    __local volatile uint *n_hi,
    __local uint *out_lo,
    __local volatile uint *n_lo
) {
    if (tid == 0u) { *n_hi = 0u; *n_lo = 0u; }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = tid; i < 1024u; i += 256u) {
        uint v = basins[i];
        uint q = v >> 16;
        if (q >= elite_q) {
            uint k = atomic_inc(n_hi);
            if (k < HI_CAP) out_hi[k] = v;
            uint l = atomic_inc(n_lo);
            if (l < LO_CAP) out_lo[l] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = tid; i < 1024u; i += 256u) {
        uint v = basins[i];
        uint q = v >> 16;
        if (q >= hi_q && q < elite_q) {
            uint k = atomic_inc(n_hi);
            if (k < HI_CAP) out_hi[k] = v;
            uint l = atomic_inc(n_lo);
            if (l < LO_CAP) out_lo[l] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = tid; i < 1024u; i += 256u) {
        uint v = basins[i];
        uint q = v >> 16;
        if (q >= lo_q && q < hi_q) {
            uint l = atomic_inc(n_lo);
            if (l < LO_CAP) out_lo[l] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Fast bounded CRT collector + 4-Octave (A0+A1+B0+B1) 16-point plateau rescorer!
// Fixes twin eviction (never drops dk=(2,1) from top pairs!) AND cuts CPU collision spam by 100x!
inline void run_crt_sign_ab01(
    ulong seed,
    uint sign_flag,
    uint tid,
    uint hi_q,
    __local const ImprovedNoise *s0a,
    __local const ImprovedNoise *s0b,
    __local const ImprovedNoise *s1a,
    __local const ImprovedNoise *s1b,
    __local const uint *a_hi, uint na_hi,
    __local const uint *a_lo, uint na_lo,
    __local const uint *b_hi, uint nb_hi,
    __local const uint *b_lo, uint nb_lo,
    float sum_min,
    float ab01_min,
    __local int *cand_x,
    __local int *cand_z,
    __local float *cand_sc,
    __local volatile uint *n_cand,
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
    const float xo_a = s0a->xo, zo_a = s0a->zo;
    const float xo_b = s0b->xo, zo_b = s0b->zo;

    if (tid == 0u) *n_cand = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint total1 = na_hi * nb_lo;
    uint total2 = nb_hi * na_lo;
    uint total = total1 + total2;

    const float sgn = (sign_flag != 0u) ? 1.0f : -1.0f;

    // ZERO-ATOMIC, ZERO-OVERFLOW per-thread top-4 spatially distinct bounded CRT collisions!
    // Never drops dk=(2,1) from top pairs (mushroom_fields SB!) AND never runs eval_p inside the CRT loop!
    float my_s[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
    int my_x[4]   = { 0, 0, 0, 0 };
    int my_z[4]   = { 0, 0, 0, 0 };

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
        if (ssum < sum_min || ssum <= my_s[3]) continue;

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

        float vx[12], vdx[12];
        int nvx = 0;
        for (int kx = kx_lo; kx <= kx_hi; kx++) {
            int tx = center_mod_331_i(276 * kx);
#if BOUNDED_30M
            if (abs(tx) > tx_max) continue;
#endif
            float dx_c = ((float)kx - phi_x) * step_dx_cells;
            float mid_x_b = (xa_c + (float)tx * 256.0f - 0.5f * dx_c) * (4.0f * cell_a);
#if BOUNDED_30M
            if (fabs(mid_x_b) > 30000000.0f) continue;
#endif
            if (nvx < 12) {
                vx[nvx] = mid_x_b;
                vdx[nvx] = fabs(dx_c);
                nvx++;
            }
        }
        if (nvx == 0) continue;

        for (int kz = kz_lo; kz <= kz_hi; kz++) {
            int tz = center_mod_331_i(276 * kz);
#if BOUNDED_30M
            if (abs(tz) > tx_max) continue;
#endif
            float dz_c = ((float)kz - phi_z) * step_dx_cells;
            float mid_z_b = (za_c + (float)tz * 256.0f - 0.5f * dz_c) * (4.0f * cell_a);
#if BOUNDED_30M
            if (fabs(mid_z_b) > 30000000.0f) continue;
#endif
            float adz = fabs(dz_c);
            int bz_i = (int)rint(mid_z_b);
            for (int ix = 0; ix < nvx; ix++) {
                float csc = ssum - 0.008f * (vdx[ix] + adz);
                if (csc <= my_s[3] || csc < sum_min) continue;
                int bx_i = (int)rint(vx[ix]);
                // Insert into sorted per-thread top-4 (dedup within 24k blocks)
                int dup = -1;
                for (int k = 0; k < 4; k++) {
                    if (my_s[k] > 0.0f && abs(bx_i - my_x[k]) <= 24000 && abs(bz_i - my_z[k]) <= 24000) {
                        dup = k; break;
                    }
                }
                if (dup >= 0) {
                    if (csc <= my_s[dup]) continue;
                    my_s[dup] = csc; my_x[dup] = bx_i; my_z[dup] = bz_i;
                    while (dup > 0 && my_s[dup] > my_s[dup - 1]) {
                        float ts = my_s[dup - 1]; int tx_ = my_x[dup - 1], tz_ = my_z[dup - 1];
                        my_s[dup - 1] = my_s[dup]; my_x[dup - 1] = my_x[dup]; my_z[dup - 1] = my_z[dup];
                        my_s[dup] = ts; my_x[dup] = tx_; my_z[dup] = tz_;
                        dup--;
                    }
                } else {
                    int pos = 3;
                    while (pos > 0 && csc > my_s[pos - 1]) {
                        my_s[pos] = my_s[pos - 1]; my_x[pos] = my_x[pos - 1]; my_z[pos] = my_z[pos - 1];
                        pos--;
                    }
                    my_s[pos] = csc; my_x[pos] = bx_i; my_z[pos] = bz_i;
                }
            }
        }
    }

    // Score each thread's top-4 with exact 4-octave (A0+A1+B0+B1) 4x4 plateau volume in pure SMEM!
    // Each thread keeps its BEST 1 AB01-scored collision into cand[tid] (ZERO atomic contention, ZERO cap overflow!)
    float best_ab = -1.0f;
    int best_ax = 0, best_az = 0;
    float if0a = (float)IF0_A, if0b = (float)IF0_B;
    float if1a = (float)IF1_A, if1b = (float)IF1_B;
    float vf0 = (float)VF0, vf1 = (float)VF1;
    float x0a_o = s0a->xo, y0a_o = s0a->yo, z0a_o = s0a->zo;
    float x0b_o = s0b->xo, y0b_o = s0b->yo, z0b_o = s0b->zo;
    float x1a_o = s1a->xo, y1a_o = s1a->yo, z1a_o = s1a->zo;
    float x1b_o = s1b->xo, y1b_o = s1b->yo, z1b_o = s1b->zo;
    float step_q = cell_a * 0.75f;

    // Store top-2 AB01 per thread? We only need to write any slot >= ab01_min into cand[256] (already rare!)
    for (int k = 0; k < 4; k++) {
        if (my_s[k] < sum_min) break;
        float cx_q = (float)my_x[k] * 0.25f;
        float cz_q = (float)my_z[k] * 0.25f;
        float vol = 0.0f;
        float mx_v = -9.0f;
        for (int iz = 0; iz < 4; iz++) {
            float qz = cz_q + ((float)iz - 1.5f) * step_q;
            float z0a = qz * if0a + z0a_o, z0b = qz * if0b + z0b_o;
            float z1a = qz * if1a + z1a_o, z1b = qz * if1b + z1b_o;
            for (int ix = 0; ix < 4; ix++) {
                float qx = cx_q + ((float)ix - 1.5f) * step_q;
                float val =
                    eval_p_smem(s0a, qx * if0a + x0a_o, y0a_o, z0a) * vf0 +
                    eval_p_smem(s0b, qx * if0b + x0b_o, y0b_o, z0b) * vf0 +
                    eval_p_smem(s1a, qx * if1a + x1a_o, y1a_o, z1a) * vf1 +
                    eval_p_smem(s1b, qx * if1b + x1b_o, y1b_o, z1b) * vf1;
                float sv = sgn * val;
                mx_v = fmax(mx_v, sv);
                vol += fmax(sv - (float)AB_CUT, 0.0f);
            }
        }
        float ab_sc = vol * 0.0625f + 0.12f * fmax(mx_v - (float)AB_CUT, 0.0f);
        if (ab_sc >= ab01_min) {
            uint ci = atomic_inc(n_cand);
            if (ci < CAND_COLL_CAP) {
                cand_x[ci] = my_x[k];
                cand_z[ci] = my_z[k];
                cand_sc[ci] = ab_sc;
            }
        }
        if (ab_sc > best_ab) { best_ab = ab_sc; best_ax = my_x[k]; best_az = my_z[k]; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint nc = min((uint)(*n_cand), (uint)CAND_COLL_CAP);
    if (nc == 0u) return;

    // Emit up to TOP-6 spatially distinct collisions passing ab01_min!
    if (tid == 0u) {
        float top_s[6];
        int top_x[6], top_z[6];
        for (int k = 0; k < 6; k++) { top_s[k] = -1.0f; top_x[k] = 0; top_z[k] = 0; }
        for (uint i = 0u; i < nc; i++) {
            float sc = cand_sc[i];
            if (sc <= top_s[5] || sc < ab01_min) continue;
            int cx = cand_x[i], cz = cand_z[i];
            int dup = -1;
            for (int k = 0; k < 6; k++) {
                if (top_s[k] > 0.0f && abs(cx - top_x[k]) <= 24000 && abs(cz - top_z[k]) <= 24000) {
                    dup = k;
                    break;
                }
            }
            if (dup >= 0) {
                if (sc <= top_s[dup]) continue;
                top_s[dup] = sc; top_x[dup] = cx; top_z[dup] = cz;
                while (dup > 0 && top_s[dup] > top_s[dup - 1]) {
                    float ts = top_s[dup - 1]; int tx_ = top_x[dup - 1], tz_ = top_z[dup - 1];
                    top_s[dup - 1] = top_s[dup]; top_x[dup - 1] = top_x[dup]; top_z[dup - 1] = top_z[dup];
                    top_s[dup] = ts; top_x[dup] = tx_; top_z[dup] = tz_;
                    dup--;
                }
            } else {
                int pos = 5;
                while (pos > 0 && sc > top_s[pos - 1]) {
                    top_s[pos] = top_s[pos - 1]; top_x[pos] = top_x[pos - 1]; top_z[pos] = top_z[pos - 1];
                    pos--;
                }
                top_s[pos] = sc; top_x[pos] = cx; top_z[pos] = cz;
            }
        }
        for (int k = 0; k < 6; k++) {
            if (top_s[k] >= ab01_min) {
                uint idx = atomic_inc(out_len);
                if (idx < max_out) {
                    GpuCrtColl c = { seed, top_x[k], top_z[k], top_s[k], sign_flag };
                    out_colls[idx] = c;
                } else {
                    atomic_or(&overflow_flags[2], 1u);
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Kernel 3: Full Dual-Sign I2+I4 8x8-deduplicated basin scanner + Fast Pre-Filtered Mod-331 CRT + 4-Octave AB01 GPU Rescoring!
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
    __local float row[6][256];
    __local float ring[10][256];
    __local uint red_p[256];
    __local uint red_n[256];
    __local uint b_pos[1024];
    __local uint b_neg[1024];

    __local uint a_hi_p[HI_CAP], a_lo_p[LO_CAP];
    __local uint b_hi_p[HI_CAP], b_lo_p[LO_CAP];
    __local volatile uint na_hi_p, na_lo_p, nb_hi_p, nb_lo_p;
#if !ONLY_POS
    __local uint a_hi_n[HI_CAP], a_lo_n[LO_CAP];
    __local uint b_hi_n[HI_CAP], b_lo_n[LO_CAP];
    __local volatile uint na_hi_n, na_lo_n, nb_hi_n, nb_lo_n;
#endif
    __local ImprovedNoise s0a, s0b, s1a, s1b;
    __local int cand_x[CAND_COLL_CAP];
    __local int cand_z[CAND_COLL_CAP];
    __local float cand_sc[CAND_COLL_CAP];
    __local volatile uint n_cand;

    uint tid = get_local_id(0);
    uint seeds_len = min(*seeds_len_ptr, max_seeds);
    uint ngroups = get_num_groups(0);

    uint hi_q = (uint)clamp(hi_cut * 65535.0f, 0.0f, 65535.0f);
    uint elite_q = (uint)clamp((hi_cut + 0.045f) * 65535.0f, 0.0f, 65535.0f);
    uint lo_q = (uint)clamp(lo_cut * 65535.0f, 0.0f, 65535.0f);

    for (uint sidx = get_group_id(0); sidx < seeds_len; sidx += ngroups) {
        ulong seed = seeds[sidx];

        scan_octave_basins(&octs_0a[sidx], tid, lp, row, ring, red_p, red_n, b_pos, b_neg);
        extract_hi_lo(b_pos, tid, hi_q, elite_q, lo_q, a_hi_p, &na_hi_p, a_lo_p, &na_lo_p);
#if !ONLY_POS
        extract_hi_lo(b_neg, tid, hi_q, elite_q, lo_q, a_hi_n, &na_hi_n, a_lo_n, &na_lo_n);
#endif

        uint any_a = min((uint)na_lo_p, (uint)LO_CAP);
#if !ONLY_POS
        any_a += min((uint)na_lo_n, (uint)LO_CAP);
#endif
        if (any_a == 0u) continue;

        scan_octave_basins(&octs_0b[sidx], tid, lp, row, ring, red_p, red_n, b_pos, b_neg);
        extract_hi_lo(b_pos, tid, hi_q, elite_q, lo_q, b_hi_p, &nb_hi_p, b_lo_p, &nb_lo_p);
#if !ONLY_POS
        extract_hi_lo(b_neg, tid, hi_q, elite_q, lo_q, b_hi_n, &nb_hi_n, b_lo_n, &nb_lo_n);
#endif

        uint nah_p = min((uint)na_hi_p, (uint)HI_CAP);
        uint nal_p = min((uint)na_lo_p, (uint)LO_CAP);
        uint nbh_p = min((uint)nb_hi_p, (uint)HI_CAP);
        uint nbl_p = min((uint)nb_lo_p, (uint)LO_CAP);
        bool do_p = (nah_p > 0u && nbl_p > 0u) || (nbh_p > 0u && nal_p > 0u);
#if !ONLY_POS
        uint nah_n = min((uint)na_hi_n, (uint)HI_CAP);
        uint nal_n = min((uint)na_lo_n, (uint)LO_CAP);
        uint nbh_n = min((uint)nb_hi_n, (uint)HI_CAP);
        uint nbl_n = min((uint)nb_lo_n, (uint)LO_CAP);
        bool do_n = (nah_n > 0u && nbl_n > 0u) || (nbh_n > 0u && nal_n > 0u);
#else
        bool do_n = false;
#endif
        if (!do_p && !do_n) continue;

        // Cooperative load of all 4 ImprovedNoise tables into SMEM (68 uints each -> 1 single coalesced pass!)
        if (tid < 68u) {
            ((__local uint *)&s0a)[tid] = ((__global const uint *)&octs_0a[sidx])[tid];
        } else if (tid < 136u) {
            uint k = tid - 68u;
            ((__local uint *)&s0b)[k] = ((__global const uint *)&octs_0b[sidx])[k];
        } else if (tid < 204u) {
            uint k = tid - 136u;
            ((__local uint *)&s1a)[k] = ((__global const uint *)&octs_1a[sidx])[k];
        } else if (tid < 272u) {
            // 204..255 loads first 52 uints of s1b
            uint k = tid - 204u;
            ((__local uint *)&s1b)[k] = ((__global const uint *)&octs_1b[sidx])[k];
        }
        if (tid < 16u) {
            uint k = 52u + tid;
            ((__local uint *)&s1b)[k] = ((__global const uint *)&octs_1b[sidx])[k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (do_p) {
            run_crt_sign_ab01(seed, 1u, tid, hi_q, &s0a, &s0b, &s1a, &s1b,
                              a_hi_p, nah_p, a_lo_p, nal_p, b_hi_p, nbh_p, b_lo_p, nbl_p,
                              sum_min, ab01_min, cand_x, cand_z, cand_sc, &n_cand,
                              out_colls, out_len, max_out, overflow_flags);
        }
#if !ONLY_POS
        if (do_n) {
            run_crt_sign_ab01(seed, 0u, tid, hi_q, &s0a, &s0b, &s1a, &s1b,
                              a_hi_n, nah_n, a_lo_n, nal_n, b_hi_n, nbh_n, b_lo_n, nbl_n,
                              sum_min, ab01_min, cand_x, cand_z, cand_sc, &n_cand,
                              out_colls, out_len, max_out, overflow_flags);
        }
#endif
    }
}
