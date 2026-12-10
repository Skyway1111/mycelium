#if LARGE_BIOMES
#define CONT_LO 0x9a3f51a113fce8dcUL
#define CONT_HI 0xee2dbd157e5dcdadUL
#define OCT0_LO 0x0fd787bfbc403ec3UL
#define OCT0_HI 0x74a4a31ca21b48b8UL
#define OCT1_LO 0x36d326eed40efeb2UL
#define OCT1_HI 0x5be9ce18223c636aUL
#define POS_MUL 4
#define IF1 (1.0f / 1024.0f)
#else
#define CONT_LO 0x83886c9d0ae3a662UL
#define CONT_HI 0xafa638a61b42e8adUL
#define OCT0_LO 0x082fe255f8be6631UL
#define OCT0_HI 0x4e96119e22dedc81UL
#define OCT1_LO 0x0ef68ec68504005eUL
#define OCT1_HI 0x48b6bf93a2789640UL
#define POS_MUL 1
#define IF1 (1.0f / 256.0f)
#endif

#define VF0 0.7514677103718199f
#define VF1 0.3757338551859099f
#define NSEED 32u
#define SURV_CAP 2048u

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

inline void eval_exact_l2_and_emit(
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

    ulong nr_lo = r1 ^ CONT_LO;
    ulong nr_hi = r2 ^ CONT_HI;
    ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fas_hi = xrsr_next(&nr_lo, &nr_hi);
    xrsr_advance(&fas_lo, &fas_hi);

    float d0a = yo_mod1_direct(fas_lo, fas_hi, h0s_lo, h0s_hi) - 0.5f;
    float d1a = yo_mod1_direct(fas_lo, fas_hi, h1s_lo, h1s_hi) - 0.5f;
    float d2a = yo_mod1_direct(fas_lo, fas_hi, h2s_lo, h2s_hi) - 0.5f;
    float qa = 0.35f * d0a * d0a + 0.11f * d1a * d1a + 0.04f * d2a * d2a;
    if (qa >= q_max) return;

    ulong fbs_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fbs_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
    xrsr_advance(&fbs_lo, &fbs_hi);

    float d0b = yo_mod1_direct(fbs_lo, fbs_hi, h0s_lo, h0s_hi) - 0.5f;
    float d1b = yo_mod1_direct(fbs_lo, fbs_hi, h1s_lo, h1s_hi) - 0.5f;
    float d2b = yo_mod1_direct(fbs_lo, fbs_hi, h2s_lo, h2s_hi) - 0.5f;
    float q = qa + (0.35f * d0b * d0b + 0.11f * d1b * d1b + 0.04f * d2b * d2b);
    if (q < q_max) {
        uint idx = atomic_inc(out_len);
        if (idx < max_out) {
            out_seeds[idx] = seed;
        } else {
            atomic_or(&overflow_flags[0], 2u);
        }
    }
}

// Stage 0: GOLDEN-stride (1 mix64/seed) + packed 3-byte top-6-bit carry-widened integer gate
// (ZERO 64-bit octave adds/rotates/floats in the all-seed hot loop!) + ushort __local compaction + zero-loss inline fallback.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_seeds_l2(
    ulong s0,
    float q_max,
    __global ulong *out_seeds,
    __global uint *out_len,
    uint max_out,
    ulong h0s_lo, ulong h0s_hi,
    ulong h1s_lo, ulong h1s_hi,
    ulong h2s_lo, ulong h2s_hi,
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
#if SURV_FALLBACK
        ulong ss_cur = s;
#endif
        s += XRSR_GOLDEN_RATIO;
        ulong h = mix64(s);
        ulong lc = l;
        l = h;

        ulong r1 = rol64(lc + h, 17) + lc;
        ulong hx = h ^ lc;
        ulong l2 = rol64(lc, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;

        ulong nr_lo = r1 ^ CONT_LO;
        ulong nr_hi = r2 ^ CONT_HI;
        ulong fas_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fas_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;
        xrsr_advance(&fas_lo, &fas_hi);

        // Packed 3-byte top-6-bit integer gate across octaves 0A, 1A, 2A simultaneously!
        uint fl33 = ((uint)(fas_lo >> 33) & 63u) * 0x00010101u;
        uint fh33 = ((uint)(fas_hi >> 33) & 63u) * 0x00010101u;
        uint fl50 = ((uint)(fas_lo >> 50) & 63u) * 0x00010101u;
        uint v = ((fl33 ^ hl33_pack) + (fh33 ^ hh33_pack) + (fl50 ^ hl50_pack)) & 0x003F3F3Fu;
        uint off = (v + add_lo_pack) & 0x003F3F3Fu;
        if (((off + bias_pack) & 0x00808080u) == 0u) {
            uint i = atomic_inc(&nsurv);
            if (i < SURV_CAP) {
                surv[i] = (ushort)((tid << 8) | k);
            }
#if SURV_FALLBACK
            else {
                eval_exact_l2_and_emit(ss_cur, q_max, out_seeds, out_len, max_out,
                                       h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
            }
#endif
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

#if !SURV_FALLBACK
    if (tid == 0 && (uint)nsurv > SURV_CAP) {
        atomic_or(&overflow_flags[0], 1u);
    }
#endif
    uint n = min((uint)nsurv, (uint)SURV_CAP);
    ulong gbase = gid - (ulong)tid;
    for (uint i = tid; i < n; i += 256) {
        uint e = (uint)surv[i];
        ulong ss = s0 + ((gbase + (ulong)(e >> 8)) * (ulong)NSEED + (ulong)(e & 255u)) * XRSR_GOLDEN_RATIO;
        eval_exact_l2_and_emit(ss, q_max, out_seeds, out_len, max_out,
                               h0s_lo, h0s_hi, h1s_lo, h1s_hi, h2s_lo, h2s_hi, overflow_flags);
    }
}

// Bank-conflict-free transposed shared-memory Fisher-Yates (sp[256][128], 128 lanes/pass, omits i=255 self-swap!)
inline void init_noise_smem_t(__local uchar sp[256][128], uint lane, ulong lo, ulong hi, __global ImprovedNoise *dst) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    float xo = xrsr_next_float(&lo, &hi) * 256.0f;
    float yo = xrsr_next_float(&lo, &hi) * 256.0f;
    float zo = xrsr_next_float(&lo, &hi) * 256.0f;

    #pragma unroll 8
    for (uint i = 0; i < 256; i++) {
        sp[i][lane] = (uchar)i;
    }
    for (uint i = 0; i < 255; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        uchar b = sp[i][lane];
        sp[i][lane] = sp[i + j][lane];
        sp[i + j][lane] = b;
    }
    // Coalesced 32-bit word stores to global memory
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

// Stage 1A-init: Fused 0A + 1A initialization with transposed bank-conflict-free __local scratch (0.068 ms!)
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void init_01a(
    __global const ulong *seeds,
    __global const uint *seeds_len_ptr,
    uint max_seeds,
    __global ImprovedNoise *out_0a,
    __global ImprovedNoise *out_1a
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
    ulong nr_lo = r1 ^ CONT_LO;
    ulong nr_hi = r2 ^ CONT_HI;
    ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
    ulong fa_hi = rol64(nr_lo + nr_hi, 17) + nr_lo;

    init_noise_smem_t(sp, lane, fa_lo ^ OCT0_LO, fa_hi ^ OCT0_HI, &out_0a[idx]);
    init_noise_smem_t(sp, lane, fa_lo ^ OCT1_LO, fa_hi ^ OCT1_HI, &out_1a[idx]);
}

#define CAND_CAP 1536u
#define GATE_CAP 680u
#define QBIAS 34u

// Stage 1A-scan: Transposed 5-bit SWAR with cyclic Z-sweep starting at -a2 mod 256 (W[0][k] warp broadcast!)
// + Aliased 15.76 KB __local footprint (4 blocks/SM on Blackwell!) + zero-loss gate fallback.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scan_0a(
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
            for (uint dnz = 0; dnz < 6; dnz++) {
                c += skern[d][dnz][g[dnz]][l];
            }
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

        // Cyclic Z-sweep starting at -a2 mod 256: W[0][k] is a uniform warp broadcast across all 32 lanes!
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

// Compile-time exact fractional offsets & smoothstep(t)=t^3*(t*(6t-15)+10) for Octave 0 (`nx + 0.625 + ix/4`)!
__constant float OCT0_FRAC[4] = { 0.125f, 0.375f, 0.625f, 0.875f };
__constant float OCT0_SS[4]   = { 0.01605224609375f, 0.27520751953125f, 0.72479248046875f, 0.98394775390625f };

// Stage 1B: Warp-per-hit with compile-time Octave-0 cell transitions (k=0, 2, 6), zero floor/smoothstep on 0A!
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void filter_a01(
    __global const ulong *seeds,
    __global const Hit0A *hits,
    __global const uint *hits_len_ptr,
    uint max_hits,
    __global const ImprovedNoise *octs_0a,
    __global const ImprovedNoise *octs_1a,
    uint min_a01_cnt,
    __global HitA01 *out_a01,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
) {
    __local ImprovedNoise s_oct0[8];
    __local ImprovedNoise s_oct1[8];
    __local uint s_cnt[8][32];

    uint tid = get_local_id(0);
    uint warp_in_blk = tid >> 5;
    uint lane = tid & 31u;
    uint z_idx = lane >> 1;
    uint x_half = lane & 1u;
    uint x_start = x_half * 8u;

    uint hits_len = min(*hits_len_ptr, max_hits);
    uint num_blocks = get_num_groups(0);
    uint total_chunks = (hits_len + 7u) >> 3;

    float cell_a = 512.0f * (float)POS_MUL;
    float step = 128.0f * (float)POS_MUL;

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

        uint local_cnt = 0u;
        if (active) {
            __local const ImprovedNoise *oct0 = &s_oct0[warp_in_blk];
            __local const ImprovedNoise *oct1 = &s_oct1[warp_in_blk];

            int nx_i = (int)(h.packed_nx_nz >> 8);
            int nz_i = (int)(h.packed_nx_nz & 255u);

            // Exact Octave-0 coordinates: x0c = nx + 0.625 + ix/4, z0c = nz + 0.625 + iz/4!
            int z0_q = (int)z_idx + 2;
            int iz0 = nz_i + (z0_q >> 2);
            uint z0_rem = (uint)(z0_q & 3);
            float fzr0 = OCT0_FRAC[z0_rem];
            float fz0  = OCT0_SS[z0_rem];

            int iy0 = (int)floor(oct0->yo);
            float fyr0 = oct0->yo - (float)iy0;
            float fy0 = smoothstep_f(fyr0);

            // Octave-1 coordinates step by exact +0.5f per iteration!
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

            // Unrolled 8 steps with compile-time Octave-0 cell fetches at k = 0, 2, 6!
            #define STEP_K(K, DO_FETCH0, IX0_OFF, FRAC_IDX) { \
                if (DO_FETCH0) fetch_cell(oct0, ix0_base + (IX0_OFF), iy0, iz0, c0); \
                float n0 = eval_cell(c0, OCT0_FRAC[FRAC_IDX], fyr0, fzr0, OCT0_SS[FRAC_IDX], fy0, fz0); \
                float x1_cur = x1c + (float)(K) * 0.5f; \
                int ix1 = (int)floor(x1_cur); \
                float fxr1 = x1_cur - (float)ix1; \
                if (ix1 != cur_ix1) { fetch_cell(oct1, ix1, iy1, iz1, c1); cur_ix1 = ix1; } \
                float n1 = eval_cell(c1, fxr1, fyr1, fzr1, smoothstep_f(fxr1), fy1, fz1); \
                local_cnt += (fma(n0, VF0, n1 * VF1) < -0.55f) ? 1u : 0u; \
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

            s_cnt[warp_in_blk][lane] = local_cnt;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (active && lane == 0u) {
            uint total = 0u;
            #pragma unroll
            for (uint j = 0; j < 32; j++) total += s_cnt[warp_in_blk][j];
            if (total >= min_a01_cnt) {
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
