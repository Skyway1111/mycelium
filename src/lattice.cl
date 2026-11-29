#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define XRSR_MIX1         0xbf58476d1ce4e5b9UL
#define XRSR_MIX2         0x94d049bb133111ebUL
#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL

#ifndef SNIPER_LAT
#define SNIPER_LAT 0
#endif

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

inline float eval_p_lane(__local const uchar sp[256][128], uint lane, float x, float y, float z) {
    int ix = (int)floor(x);
    int iy = (int)floor(y);
    int iz = (int)floor(z);
    float fx_r = x - (float)ix;
    float fy_r = y - (float)iy;
    float fz_r = z - (float)iz;
    float fx = smoothstep_f(fx_r);
    float fy = smoothstep_f(fy_r);
    float fz = smoothstep_f(fz_r);

    uchar p0 = sp[ix & 255][lane];
    uchar p1 = sp[(ix + 1) & 255][lane];
    uchar p00 = sp[(p0 + iy) & 255][lane];
    uchar p01 = sp[(p0 + iy + 1) & 255][lane];
    uchar p10 = sp[(p1 + iy) & 255][lane];
    uchar p11 = sp[(p1 + iy + 1) & 255][lane];

    float n000 = grad_dot_xor(sp[(p00 + iz) & 255][lane],     fx_r,        fy_r,        fz_r);
    float n100 = grad_dot_xor(sp[(p10 + iz) & 255][lane],     fx_r - 1.0f, fy_r,        fz_r);
    float n010 = grad_dot_xor(sp[(p01 + iz) & 255][lane],     fx_r,        fy_r - 1.0f, fz_r);
    float n110 = grad_dot_xor(sp[(p11 + iz) & 255][lane],     fx_r - 1.0f, fy_r - 1.0f, fz_r);
    float n001 = grad_dot_xor(sp[(p00 + iz + 1) & 255][lane], fx_r,        fy_r,        fz_r - 1.0f);
    float n101 = grad_dot_xor(sp[(p10 + iz + 1) & 255][lane], fx_r - 1.0f, fy_r,        fz_r - 1.0f);
    float n011 = grad_dot_xor(sp[(p01 + iz + 1) & 255][lane], fx_r,        fy_r - 1.0f, fz_r - 1.0f);
    float n111 = grad_dot_xor(sp[(p11 + iz + 1) & 255][lane], fx_r - 1.0f, fy_r - 1.0f, fz_r - 1.0f);

    float x00 = fma(fx, n100 - n000, n000);
    float x10 = fma(fx, n110 - n010, n010);
    float x01 = fma(fx, n101 - n001, n001);
    float x11 = fma(fx, n111 - n011, n011);
    float y0 = fma(fy, x10 - x00, x00);
    float y1 = fma(fy, x11 - x01, x01);
    return fma(fz, y1 - y0, y0);
}

inline void init_lane(__local uchar sp[256][128], uint lane, ulong lo, ulong hi, float *xo, float *yo, float *zo) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    *xo = xrsr_next_float(&lo, &hi) * 256.0f;
    *yo = xrsr_next_float(&lo, &hi) * 256.0f;
    *zo = xrsr_next_float(&lo, &hi) * 256.0f;
    #pragma unroll 8
    for (uint i = 0; i < 256; i++) sp[i][lane] = (uchar)i;
    for (uint i = 0; i < 255; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        uchar b = sp[i][lane];
        sp[i][lane] = sp[i + j][lane];
        sp[i + j][lane] = b;
    }
}

inline float eval_p_flat(__local const uchar *p, float x, float y, float z) {
    int ix = (int)floor(x);
    int iy = (int)floor(y);
    int iz = (int)floor(z);
    float fx_r = x - (float)ix;
    float fy_r = y - (float)iy;
    float fz_r = z - (float)iz;
    float fx = smoothstep_f(fx_r);
    float fy = smoothstep_f(fy_r);
    float fz = smoothstep_f(fz_r);

    uchar p0 = p[ix & 255];
    uchar p1 = p[(ix + 1) & 255];
    uchar p00 = p[(p0 + iy) & 255];
    uchar p01 = p[(p0 + iy + 1) & 255];
    uchar p10 = p[(p1 + iy) & 255];
    uchar p11 = p[(p1 + iy + 1) & 255];

    float n000 = grad_dot_xor(p[(p00 + iz) & 255],     fx_r,        fy_r,        fz_r);
    float n100 = grad_dot_xor(p[(p10 + iz) & 255],     fx_r - 1.0f, fy_r,        fz_r);
    float n010 = grad_dot_xor(p[(p01 + iz) & 255],     fx_r,        fy_r - 1.0f, fz_r);
    float n110 = grad_dot_xor(p[(p11 + iz) & 255],     fx_r - 1.0f, fy_r - 1.0f, fz_r);
    float n001 = grad_dot_xor(p[(p00 + iz + 1) & 255], fx_r,        fy_r,        fz_r - 1.0f);
    float n101 = grad_dot_xor(p[(p10 + iz + 1) & 255], fx_r - 1.0f, fy_r,        fz_r - 1.0f);
    float n011 = grad_dot_xor(p[(p01 + iz + 1) & 255], fx_r,        fy_r - 1.0f, fz_r - 1.0f);
    float n111 = grad_dot_xor(p[(p11 + iz + 1) & 255], fx_r - 1.0f, fy_r - 1.0f, fz_r - 1.0f);

    float x00 = fma(fx, n100 - n000, n000);
    float x10 = fma(fx, n110 - n010, n010);
    float x01 = fma(fx, n101 - n001, n001);
    float x11 = fma(fx, n111 - n011, n011);
    float y0 = fma(fy, x10 - x00, x00);
    float y1 = fma(fy, x11 - x01, x01);
    return fma(fz, y1 - y0, y0);
}

inline void init_flat(__local uchar *p, ulong lo, ulong hi, __local float *xo, __local float *yo, __local float *zo) {
    if ((lo | hi) == 0UL) {
        lo = (ulong)(-7046029254386353131L);
        hi = 7640891576956012809UL;
    }
    *xo = xrsr_next_float(&lo, &hi) * 256.0f;
    *yo = xrsr_next_float(&lo, &hi) * 256.0f;
    *zo = xrsr_next_float(&lo, &hi) * 256.0f;
    for (uint i = 0; i < 256; i++) p[i] = (uchar)i;
    for (uint i = 0; i < 255; i++) {
        uint j = xrsr_next_int(&lo, &hi, 256u - i);
        uchar b = p[i];
        p[i] = p[i + j];
        p[i + j] = b;
    }
}

// Minecraft 26.3 exact discrete climate bins
inline int bin_t(float v) { return (v >= -0.45f) + (v >= -0.15f) + (v >= 0.20f) + (v >= 0.55f); }
inline int bin_h(float v) { return (v >= -0.35f) + (v >= -0.10f) + (v >= 0.10f) + (v >= 0.30f); }
inline int bin_c_macro(float v) { return (v >= -1.05f) + (v >= -0.455f) + (v >= -0.19f) + (v >= -0.05f) + (v >= 0.72f); }
inline int bin_e(float v) { return (v >= -0.375f) + (v >= -0.2225f) + (v >= 0.05f) + (v >= 0.45f) + (v >= 0.55f); }
// PV = 1 - |3|W| - 2|: bin_pv classifies into valley (|W|<0.05), low, mid, high, peak!
inline int bin_pv(float w) {
    float pv = 1.0f - fabs(3.0f * fabs(w) - 2.0f);
    return (pv >= -0.85f) + (pv >= -0.60f) + (pv >= 0.20f) + (pv >= 0.70f);
}

#if SNIPER_LAT
inline float axis_margin(float v, float lo, float hi) {
    bool has_lo = lo > -1.5f;
    bool has_hi = hi < 1.5f;
    if (has_lo && has_hi) return fmin(v - lo, hi - v);
    if (has_lo) return fmin(v - lo, 1.5f);
    if (has_hi) return fmin(hi - v, 1.5f);
    return 0.0f;
}
#endif

typedef struct __attribute__((aligned(8))) {
    ulong seed;
    int block_x;
    int block_z;
    float score;
    uint kind; // 0 = origin (0,0), 1 = 2^19/2^20 lattice
} GpuLatticeHit;

// ============================================================================
// KERNEL 1: Zero-q GPU Origin (0,0) Scanner — 2-Radius R1 (256b/1024b) + Soft R2 (640b/2560b)
// Evaluates exact 2-oct T, H and 2-oct C, E on 9 points (center + 4@R1 + 4@R2).
// R1 catches every biome shape (including 546k Beach & 883k Windswept Hills!), while the
// soft R2 bonus separates true WR giants from small 100k biomes at ~2-4% pass rate!
// ============================================================================
// Returns (score, bucket) for a single seed at (0, 0) using R1 (256b/1024b) + R2 (3.5*R1 = 896b/3584b).
// Buckets: 0 = Mid-Band Land (Forest/Plains/Savanna/Birch/Jungle/Taiga/Beach), 1 = Ocean, 2 = Extreme Tail.
inline float eval_origin_score(
    __local uchar sp[256][128],
    uint lane,
    ulong seed,
    uint *out_bucket
#if SNIPER_LAT
    , float4 sn_tc,
    float4 sn_he,
    float2 sn_w
#endif
) {
    ulong ss = seed ^ XRSR_SILVER_RATIO;
    ulong l = mix64(ss);
    ulong h = mix64(ss + XRSR_GOLDEN_RATIO);
    ulong r1 = rol64(l + h, 17) + l;
    ulong hx = h ^ l;
    ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
    ulong h2 = rol64(hx, 28);
    ulong r2 = rol64(l2 + h2, 17) + l2;

    const ulong n_lo[5]  = { T_NOISE_LO, C_NOISE_LO, H_NOISE_LO, E_NOISE_LO, W_NOISE_LO };
    const ulong n_hi[5]  = { T_NOISE_HI, C_NOISE_HI, H_NOISE_HI, E_NOISE_HI, W_NOISE_HI };
    const ulong o0_lo[5] = { T_OCT0_LO,  C_OCT0_LO,  H_OCT0_LO,  E_OCT0_LO,  W_OCT0_LO  };
    const ulong o0_hi[5] = { T_OCT0_HI,  C_OCT0_HI,  H_OCT0_HI,  E_OCT0_HI,  W_OCT0_HI  };
    const ulong o1_lo[5] = { T_OCT1_LO,  C_OCT1_LO,  H_OCT1_LO,  E_OCT1_LO,  W_OCT1_LO  };
    const ulong o1_hi[5] = { T_OCT1_HI,  C_OCT1_HI,  H_OCT1_HI,  E_OCT1_HI,  W_OCT1_HI  };
    const float vf0[5]   = { T_VF0, C_VF0, H_VF0, E_VF0, W_VF0 };
    const float vf1[5]   = { T_VF1, C_VF1, H_VF1, E_VF1, W_VF1 };
    const float r0a[5]   = { T_RAD0, C_RAD0, H_RAD0, E_RAD0, W_RAD0 };
    const float r1a[5]   = { T_RAD1, C_RAD1, H_RAD1, E_RAD1, W_RAD1 };

    // 9 points: 0=(0,0), 1..4=(+-R1), 5..8=(+-2.5*R1 = 640b SB / 2560b LB; W always 256b/640b)
    float v[5][9];
    float sp1[5], sp2[5], mx1[5];

#if SNIPER_LAT
    // Single-biome sniper mode: skip inactive axes and evaluate tightest active axis first
    // (including Weirdness W for Sulfur Caves, Peaks, Rivers, Cherry Grove, etc.)
    // with exact early exit (popcount(alive & 0x1Fu) < 2 -> mathematically identical to m1 < 2!).
    float lo[5] = { sn_tc.x, sn_tc.z, sn_he.x, sn_he.z, sn_w.x };
    float hi[5] = { sn_tc.y, sn_tc.w, sn_he.y, sn_he.w, sn_w.y };
    bool act[5] = {
        (lo[0] > -1.5f || hi[0] < 1.5f),
        (lo[1] > -1.5f || hi[1] < 1.5f),
        (lo[2] > -1.5f || hi[2] < 1.5f),
        (lo[3] > -1.5f || hi[3] < 1.5f),
        (lo[4] > -1.5f || hi[4] < 1.5f)
    };
    uint order[5] = { 0u, 1u, 2u, 3u, 4u };
    float width[5];
    for (uint a = 0u; a < 5u; a++) {
        width[a] = act[a] ? (fmin(hi[a], 1.3f) - fmax(lo[a], -1.3f)) : 99.0f;
    }
    // Warp-uniform 5-element sort (tightest climate axis first -> 85-99.5% reject on first noise!)
    for (uint i = 0u; i < 4u; i++) {
        for (uint j = i + 1u; j < 5u; j++) {
            if (width[order[j]] < width[order[i]]) {
                uint tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    uint alive = 0x1FFu;
    for (uint step = 0u; step < 5u; step++) {
        uint ni = order[step];
        if (!act[ni]) break;
#else
    for (uint ni = 0u; ni < 4u; ni++) {
#endif
        ulong nr_lo = r1 ^ n_lo[ni];
        ulong nr_hi = r2 ^ n_hi[ni];
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = xrsr_next(&nr_lo, &nr_hi);
        ulong fb_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fb_hi = xrsr_next(&nr_lo, &nr_hi);

        float xo, yo, zo;
        float ra = r0a[ni], ra2 = ra * 2.5f;
        float rb = ra * (337.0f / 331.0f), rb2 = rb * 2.5f;
        init_lane(sp, lane, fa_lo ^ o0_lo[ni], fa_hi ^ o0_hi[ni], &xo, &yo, &zo);
        v[ni][0] = eval_p_lane(sp, lane, xo,       yo, zo)       * vf0[ni];
        v[ni][1] = eval_p_lane(sp, lane, xo + ra,  yo, zo)       * vf0[ni];
        v[ni][2] = eval_p_lane(sp, lane, xo - ra,  yo, zo)       * vf0[ni];
        v[ni][3] = eval_p_lane(sp, lane, xo,       yo, zo + ra)  * vf0[ni];
        v[ni][4] = eval_p_lane(sp, lane, xo,       yo, zo - ra)  * vf0[ni];
        v[ni][5] = eval_p_lane(sp, lane, xo + ra2, yo, zo)       * vf0[ni];
        v[ni][6] = eval_p_lane(sp, lane, xo - ra2, yo, zo)       * vf0[ni];
        v[ni][7] = eval_p_lane(sp, lane, xo,       yo, zo + ra2) * vf0[ni];
        v[ni][8] = eval_p_lane(sp, lane, xo,       yo, zo - ra2) * vf0[ni];

        init_lane(sp, lane, fb_lo ^ o0_lo[ni], fb_hi ^ o0_hi[ni], &xo, &yo, &zo);
        v[ni][0] += eval_p_lane(sp, lane, xo,       yo, zo)       * vf0[ni];
        v[ni][1] += eval_p_lane(sp, lane, xo + rb,  yo, zo)       * vf0[ni];
        v[ni][2] += eval_p_lane(sp, lane, xo - rb,  yo, zo)       * vf0[ni];
        v[ni][3] += eval_p_lane(sp, lane, xo,       yo, zo + rb)  * vf0[ni];
        v[ni][4] += eval_p_lane(sp, lane, xo,       yo, zo - rb)  * vf0[ni];
        v[ni][5] += eval_p_lane(sp, lane, xo + rb2, yo, zo)       * vf0[ni];
        v[ni][6] += eval_p_lane(sp, lane, xo - rb2, yo, zo)       * vf0[ni];
        v[ni][7] += eval_p_lane(sp, lane, xo,       yo, zo + rb2) * vf0[ni];
        v[ni][8] += eval_p_lane(sp, lane, xo,       yo, zo - rb2) * vf0[ni];

        float r1_a = r1a[ni], r1_a2 = r1_a * 2.5f;
        float r1_b = r1_a * (337.0f / 331.0f), r1_b2 = r1_b * 2.5f;
        init_lane(sp, lane, fa_lo ^ o1_lo[ni], fa_hi ^ o1_hi[ni], &xo, &yo, &zo);
        v[ni][0] += eval_p_lane(sp, lane, xo,         yo, zo)         * vf1[ni];
        v[ni][1] += eval_p_lane(sp, lane, xo + r1_a,  yo, zo)         * vf1[ni];
        v[ni][2] += eval_p_lane(sp, lane, xo - r1_a,  yo, zo)         * vf1[ni];
        v[ni][3] += eval_p_lane(sp, lane, xo,         yo, zo + r1_a)  * vf1[ni];
        v[ni][4] += eval_p_lane(sp, lane, xo,         yo, zo - r1_a)  * vf1[ni];
        v[ni][5] += eval_p_lane(sp, lane, xo + r1_a2, yo, zo)         * vf1[ni];
        v[ni][6] += eval_p_lane(sp, lane, xo - r1_a2, yo, zo)         * vf1[ni];
        v[ni][7] += eval_p_lane(sp, lane, xo,         yo, zo + r1_a2) * vf1[ni];
        v[ni][8] += eval_p_lane(sp, lane, xo,         yo, zo - r1_a2) * vf1[ni];

        init_lane(sp, lane, fb_lo ^ o1_lo[ni], fb_hi ^ o1_hi[ni], &xo, &yo, &zo);
        v[ni][0] += eval_p_lane(sp, lane, xo,         yo, zo)         * vf1[ni];
        v[ni][1] += eval_p_lane(sp, lane, xo + r1_b,  yo, zo)         * vf1[ni];
        v[ni][2] += eval_p_lane(sp, lane, xo - r1_b,  yo, zo)         * vf1[ni];
        v[ni][3] += eval_p_lane(sp, lane, xo,         yo, zo + r1_b)  * vf1[ni];
        v[ni][4] += eval_p_lane(sp, lane, xo,         yo, zo - r1_b)  * vf1[ni];
        v[ni][5] += eval_p_lane(sp, lane, xo + r1_b2, yo, zo)         * vf1[ni];
        v[ni][6] += eval_p_lane(sp, lane, xo - r1_b2, yo, zo)         * vf1[ni];
        v[ni][7] += eval_p_lane(sp, lane, xo,         yo, zo + r1_b2) * vf1[ni];
        v[ni][8] += eval_p_lane(sp, lane, xo,         yo, zo - r1_b2) * vf1[ni];

        float mn = v[ni][0], mx = v[ni][0];
        for (uint k = 1u; k < 5u; k++) { mn = fmin(mn, v[ni][k]); mx = fmax(mx, v[ni][k]); }
        mx1[ni] = mx; sp1[ni] = mx - mn;
#if SNIPER_LAT
        uint m_axis = 0u;
        for (uint k = 0u; k < 9u; k++) {
            if (v[ni][k] >= lo[ni] && v[ni][k] <= hi[ni]) m_axis |= (1u << k);
        }
        alive &= m_axis;
        if (popcount(alive & 0x1Fu) < 2u) {
            *out_bucket = 0u;
            return 0.0f;
        }
#else
        float mn2 = mn, mx2 = mx;
        for (uint k = 5u; k < 9u; k++) { mn2 = fmin(mn2, v[ni][k]); mx2 = fmax(mx2, v[ni][k]); }
        sp2[ni] = mx2 - mn2;
#endif
    }

#if SNIPER_LAT
    int m1 = 0, m2 = 0;
    float depth_sum = 0.0f;
    for (uint k = 0u; k < 9u; k++) {
        if ((alive >> k) & 1u) {
            if (k < 5u) m1++; else m2++;
            float w = (k < 5u) ? 0.14f : 0.08f;
            for (uint a = 0u; a < 5u; a++) {
                if (act[a]) depth_sum += w * fmax(axis_margin(v[a][k], lo[a], hi[a]), 0.0f);
            }
        }
    }
    *out_bucket = 0u;
    if (m1 < 2) return 0.0f;
    float act_sp = (act[0] ? sp1[0] : 0.0f) + (act[1] ? sp1[1] : 0.0f)
                 + (act[2] ? sp1[2] : 0.0f) + (act[3] ? sp1[3] : 0.0f)
                 + (act[4] ? sp1[4] : 0.0f);
    return 0.24f * (float)m1 + 0.16f * (float)m2 + 0.55f * depth_sum - 0.26f * act_sp;
#else

    int tb[9], cb[9], hb[9];
    bool land_ok[9];
    for (uint k = 0u; k < 9u; k++) {
        tb[k] = bin_t(v[0][k]);
        cb[k] = bin_c_macro(v[1][k]);
        hb[k] = bin_h(v[2][k]);
        // True MC land+beach envelope: C > -0.18 (includes beach [-0.19,-0.11]) & E in (-0.45, 0.62)
        land_ok[k] = (v[1][k] > -0.18f) && (v[3][k] > -0.45f) && (v[3][k] < 0.62f);
    }
    int same_mid1 = land_ok[0] ? 1 : 0, same_tc1 = 1;
    bool ok_mid1[4], ok_mid2[4], ok_tc1[4], ok_tc2[4];
    for (uint k = 0u; k < 4u; k++) {
        bool st1 = (tb[k + 1] == tb[0]), sc1 = (cb[k + 1] == cb[0]);
        // Multi-H-bin land biomes (Plains spans H 0..2, Savanna spans H 0..1, Forest/Taiga span H 2..3)
        bool sh1 = (hb[k + 1] == hb[0])
            || (tb[0] == 2 && hb[0] <= 2 && hb[k + 1] <= 2)
            || (tb[0] == 3 && hb[0] <= 1 && hb[k + 1] <= 1)
            || ((tb[0] == 1 || tb[0] == 2) && hb[0] >= 2 && hb[0] <= 3 && hb[k + 1] >= 2 && hb[k + 1] <= 3);
        ok_tc1[k] = st1 && sc1;
        ok_mid1[k] = land_ok[0] && land_ok[k + 1] && st1 && sh1;
        same_tc1 += ok_tc1[k] ? 1 : 0;
        same_mid1 += ok_mid1[k] ? 1 : 0;

        bool st2 = (tb[k + 5] == tb[0]), sc2 = (cb[k + 5] == cb[0]);
        bool sh2 = (hb[k + 5] == hb[0])
            || (tb[0] == 2 && hb[0] <= 2 && hb[k + 5] <= 2)
            || (tb[0] == 3 && hb[0] <= 1 && hb[k + 5] <= 1)
            || ((tb[0] == 1 || tb[0] == 2) && hb[0] >= 2 && hb[0] <= 3 && hb[k + 5] >= 2 && hb[k + 5] <= 3);
        ok_tc2[k] = st2 && sc2;
        ok_mid2[k] = land_ok[0] && land_ok[k + 5] && st2 && sh2;
    }
    int same_mid2 = (int)ok_mid2[0] + (int)ok_mid2[1] + (int)ok_mid2[2] + (int)ok_mid2[3];
    int same_tc2  = (int)ok_tc2[0]  + (int)ok_tc2[1]  + (int)ok_tc2[2]  + (int)ok_tc2[3];
    int quad_mid = 0, quad_tc = 0;
    for (int ax = 0; ax < 2; ax++) {
        for (int az = 0; az < 2; az++) {
            if (ok_mid1[ax] && ok_mid1[2 + az] && ok_mid2[ax] && ok_mid2[2 + az]) quad_mid++;
            if (ok_tc1[ax] && ok_tc1[2 + az] && ok_tc2[ax] && ok_tc2[2 + az]) quad_tc++;
        }
    }

    // Bucket 2: Extreme tails (ALL 8 tails: T+, T-, C+, C-, H+, H-, E+, E- — both giant R2 and compact R1!)
    float sc2 = 0.0f;
    const int   e_ni[8]  = { 0,     0,     1,     1,     2,     2,     3,     3     };
    const float e_sgn[8] = { 1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f };
    const float e_thr[8] = { 0.48f, 0.42f, 0.48f, 0.45f, 0.32f, 0.32f, 0.44f, 0.24f };
    for (int ei = 0; ei < 8; ei++) {
        int ni = e_ni[ei];
        float sgn = e_sgn[ei], thr = e_thr[ei];
        float c0 = sgn * v[ni][0];
        if (c0 < thr) continue;
        bool e1[4], e2[4];
        int n1 = 1, n2 = 0;
        for (uint k = 0u; k < 4u; k++) {
            e1[k] = (sgn * v[ni][k + 1] >= thr);
            e2[k] = (sgn * v[ni][k + 5] >= thr);
            n1 += e1[k] ? 1 : 0;
            n2 += e2[k] ? 1 : 0;
        }
        int eq = 0;
        for (int ax = 0; ax < 2; ax++) {
            for (int az = 0; az < 2; az++) {
                if (e1[ax] && e1[2 + az] && e2[ax] && e2[2 + az]) eq++;
            }
        }
        if (eq > 0 || (n1 >= 4 && n2 >= 2)) {
            sc2 = fmax(sc2, 0.90f + 0.09f * (float)eq + 0.04f * (float)(n1 + n2 - 6) + 0.25f * (c0 - thr) - 0.15f * sp2[ni]);
        } else if (n1 == 5 && sp1[ni] < 0.38f) {
            // Compact extreme biome rescue (2M-15M biomes whose radius < R2=2560b, e.g. Bamboo/Flower/Pale/Windswept/Cherry/Meadow)
            sc2 = fmax(sc2, 0.92f + 0.30f * (c0 - thr) - 0.35f * sp1[ni]);
        } else if (n1 >= 4 && n2 >= 1 && sp1[ni] < 0.35f) {
            sc2 = fmax(sc2, 0.87f + 0.28f * (c0 - thr) - 0.30f * sp1[ni]);
        } else if (n1 >= 4 && c0 >= thr + 0.06f && sp1[ni] < 0.45f) {
            sc2 = fmax(sc2, 0.86f + 0.25f * (c0 - thr) - 0.25f * sp1[ni]);
        }
    }

    // Bucket 1: Giant Ocean (C < -0.19, matching (T, C) across R1 & R2=2.5*R1, low T+C spread!)
    float sc1 = 0.0f;
    if (v[1][0] < -0.19f && mx1[1] < -0.16f && (quad_tc > 0 || (same_tc1 >= 4 && same_tc2 >= 2))) {
        sc1 = 0.96f + 0.11f * (float)quad_tc + 0.05f * (float)(same_tc1 + same_tc2 - 6) - 0.32f * (sp2[0] + sp2[1]);
    }

    // Bucket 0: Giant Mid-Band Land (Forest, Plains, Savanna, Birch, OGBF, Jungle, Sparse Jungle, Taiga, Beach)
    // Matches true Minecraft (T_bin, merged H_bin) + land envelope, penalizing T+H spread only!
    float sc0 = 0.0f;
    if (land_ok[0]) {
        float sp_th = sp2[0] + sp2[2];
        if (quad_mid > 0) {
            sc0 = 1.02f + 0.12f * (float)quad_mid + 0.05f * (float)(same_mid1 + same_mid2 - 6) - 0.30f * sp_th;
        } else if (same_mid1 >= 4 && same_mid2 >= 2) {
            sc0 = 0.96f + 0.05f * (float)(same_mid1 + same_mid2 - 6) - 0.30f * sp_th;
        } else if (same_mid1 == 5 && (sp1[0] + sp1[2]) < 0.32f) {
            sc0 = 1.16f - 0.65f * (sp1[0] + sp1[2]);
        } else if (same_mid1 >= 3 && (sp1[0] + sp1[2]) < 0.36f) {
            // Flat mid-band plateau near a T/H bin edge (common in SB (0,0) WRs & LB (0,0) River)
            sc0 = fmax(0.0f, 1.04f - 0.58f * (sp1[0] + sp1[2]) - 0.12f * sp1[1]);
        }
    }

    if (sc0 >= sc1 && sc0 >= sc2) { *out_bucket = 0u; return sc0; }
    if (sc1 >= sc2) { *out_bucket = 1u; return sc1; }
    *out_bucket = 2u;
    return sc2;
#endif
}

// High-throughput GPU Origin scanner: 4 seeds/thread (512 seeds/WG) with in-SMEM 3-bucket top-1 reduction!
// Emits at most 3 ultra-elite hits per 512 seeds, tagged by bucket (kind 0=MidLand, 1=Ocean, 2=Extreme)!
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void scan_origin_gpu(
    ulong s0,
    uint count,
    float origin_thresh,
    __global GpuLatticeHit *out_hits,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
#if SNIPER_LAT
    , float4 sn_tc,
    float4 sn_he,
    float2 sn_w
#endif
) {
    __local uchar sp[256][128];
    __local float bsc[3][128];
    __local ulong bsd[3][128];

    uint lane = get_local_id(0);
    uint gid = get_global_id(0);

    float my_sc[3] = { -1.0f, -1.0f, -1.0f };
    ulong my_sd[3] = { 0UL, 0UL, 0UL };

    for (uint k = 0u; k < 4u; k++) {
        uint idx = gid * 4u + k;
        if (idx >= count) break;
        ulong seed = (s0 + (ulong)idx * XRSR_GOLDEN_RATIO) ^ XRSR_SILVER_RATIO;
        uint bkt = 0u;
#if SNIPER_LAT
        float sc = eval_origin_score(sp, lane, seed, &bkt, sn_tc, sn_he, sn_w);
#else
        float sc = eval_origin_score(sp, lane, seed, &bkt);
#endif
        if (sc > my_sc[bkt]) {
            my_sc[bkt] = sc;
            my_sd[bkt] = seed;
        }
    }

    for (uint b = 0u; b < 3u; b++) {
        bsc[b][lane] = my_sc[b];
        bsd[b][lane] = my_sd[b];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 3u) {
        uint b = lane;
        float best_s = origin_thresh;
        ulong best_seed = 0UL;
        int found = 0;
        for (uint i = 0u; i < 128u; i++) {
            float sc = bsc[b][i];
            if (sc >= best_s) {
                best_s = sc;
                best_seed = bsd[b][i];
                found = 1;
            }
        }
        if (found) {
            uint oidx = atomic_inc(out_len);
            if (oidx < max_out) {
                GpuLatticeHit hit = { best_seed, 0, 0, best_s, b };
                out_hits[oidx] = hit;
            } else {
                atomic_or(&overflow_flags[0], 1u);
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void scan_origin_survivors_gpu(
    __global const ulong *in_seeds,
    __global const uint *in_len,
    uint max_in,
    float origin_thresh,
    __global GpuLatticeHit *out_hits,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
#if SNIPER_LAT
    , float4 sn_tc,
    float4 sn_he,
    float2 sn_w
#endif
) {
    __local uchar sp[256][128];
    __local float bsc[3][128];
    __local ulong bsd[3][128];

    uint lane = get_local_id(0);
    uint n = min(in_len[0], max_in);
    uint stride = get_global_size(0);

    float my_sc[3] = { -1.0f, -1.0f, -1.0f };
    ulong my_sd[3] = { 0UL, 0UL, 0UL };

    for (uint idx = get_global_id(0); idx < n; idx += stride) {
        ulong seed = in_seeds[idx];
        uint bkt = 0u;
#if SNIPER_LAT
        float sc = eval_origin_score(sp, lane, seed, &bkt, sn_tc, sn_he, sn_w);
#else
        float sc = eval_origin_score(sp, lane, seed, &bkt);
#endif
        if (sc > my_sc[bkt]) {
            my_sc[bkt] = sc;
            my_sd[bkt] = seed;
        }
    }

    for (uint b = 0u; b < 3u; b++) {
        bsc[b][lane] = my_sc[b];
        bsd[b][lane] = my_sd[b];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 3u) {
        uint b = lane;
        float best_s = origin_thresh;
        ulong best_seed = 0UL;
        int found = 0;
        for (uint i = 0u; i < 128u; i++) {
            float sc = bsc[b][i];
            if (sc >= best_s) {
                best_s = sc;
                best_seed = bsd[b][i];
                found = 1;
            }
        }
        if (found) {
            uint oidx = atomic_inc(out_len);
            if (oidx < max_out) {
                GpuLatticeHit hit = { best_seed, 0, 0, best_s, b };
                out_hits[oidx] = hit;
            } else {
                atomic_or(&overflow_flags[0], 1u);
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void scan_origin_seeds(
    __global const ulong *seeds,
    uint count,
    float origin_thresh,
    __global GpuLatticeHit *out_hits,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
#if SNIPER_LAT
    , float4 sn_tc,
    float4 sn_he,
    float2 sn_w
#endif
) {
    __local uchar sp[256][128];
    uint lane = get_local_id(0);
    uint gid = get_global_id(0);
    if (gid >= count) return;
    uint bkt = 0u;
#if SNIPER_LAT
    float sc = eval_origin_score(sp, lane, seeds[gid], &bkt, sn_tc, sn_he, sn_w);
#else
    float sc = eval_origin_score(sp, lane, seeds[gid], &bkt);
#endif
    if (sc >= origin_thresh) {
        uint idx = atomic_inc(out_len);
        if (idx < max_out) {
            GpuLatticeHit hit = { seeds[gid], 0, 0, sc, bkt };
            out_hits[idx] = hit;
        } else {
            atomic_or(&overflow_flags[0], 1u);
        }
    }
}

// ============================================================================
// KERNEL 2: 1-Workgroup-Per-Seed Multi-Noise 2^19 (SB) / 2^20 (LB) Lattice Scanner
// 3-Bucket winners per seed (Extreme/Tail, Ocean, Mid-Band Flat) so Ocean & Forest
// NEVER get evicted by Extreme Temperature peaks!
// ============================================================================
inline void eval_lattice_wg(
    ulong seed,
    uint tid,
    float lat_thresh,
    __local uchar lp[16][256],
    __local float xo[16],
    __local float yo[16],
    __local float zo[16],
    __local float a_t[16][5],
    __local float a_c[4][5],
    __local float a_h[1][5],
    __local float a_e[4][5],
    __local float bsc[3][256],
    __local int bkx[3][256],
    __local int bkz[3][256],
    __local volatile int *g_emit,
    __global GpuLatticeHit *out_hits,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
#if SNIPER_LAT
    , float4 sn_tc,
    float4 sn_he
#endif
) {
    const ulong n_lo[4]  = { T_NOISE_LO, C_NOISE_LO, H_NOISE_LO, E_NOISE_LO };
    const ulong n_hi[4]  = { T_NOISE_HI, C_NOISE_HI, H_NOISE_HI, E_NOISE_HI };
    const ulong o0_lo[4] = { T_OCT0_LO,  C_OCT0_LO,  H_OCT0_LO,  E_OCT0_LO  };
    const ulong o0_hi[4] = { T_OCT0_HI,  C_OCT0_HI,  H_OCT0_HI,  E_OCT0_HI  };
    const ulong o1_lo[4] = { T_OCT1_LO,  C_OCT1_LO,  H_OCT1_LO,  E_OCT1_LO  };
    const ulong o1_hi[4] = { T_OCT1_HI,  C_OCT1_HI,  H_OCT1_HI,  E_OCT1_HI  };
    const float vf0[4]   = { T_VF0, C_VF0, H_VF0, E_VF0 };
    const float vf1[4]   = { T_VF1, C_VF1, H_VF1, E_VF1 };
    const float if0[4]   = { T_IF0, C_IF0, H_IF0, E_IF0 };
    const float if1[4]   = { T_IF1, C_IF1, H_IF1, E_IF1 };
    // R_lat = 2.5 * R1 = 640b (SB) / 2560b (LB) — separates true multi-million-block plateaus from small puddles!
    const float r0a[4]   = { T_RAD0 * 2.5f, C_RAD0 * 2.5f, H_RAD0 * 2.5f, E_RAD0 * 2.5f };
    const float r1a[4]   = { T_RAD1 * 2.5f, C_RAD1 * 2.5f, H_RAD1 * 2.5f, E_RAD1 * 2.5f };

    if (tid < 16u) {
        ulong ss = seed ^ XRSR_SILVER_RATIO;
        ulong l = mix64(ss);
        ulong h = mix64(ss + XRSR_GOLDEN_RATIO);
        ulong r1 = rol64(l + h, 17) + l;
        ulong hx = h ^ l;
        ulong l2 = rol64(l, 49) ^ hx ^ (hx << 21);
        ulong h2 = rol64(hx, 28);
        ulong r2 = rol64(l2 + h2, 17) + l2;

        uint ni = tid >> 2;
        uint slot = tid & 3u;
        ulong nr_lo = r1 ^ n_lo[ni];
        ulong nr_hi = r2 ^ n_hi[ni];
        ulong fa_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fa_hi = xrsr_next(&nr_lo, &nr_hi);
        ulong fb_lo = xrsr_next(&nr_lo, &nr_hi);
        ulong fb_hi = xrsr_next(&nr_lo, &nr_hi);

        ulong f_lo = (slot < 2u) ? fa_lo : fb_lo;
        ulong f_hi = (slot < 2u) ? fa_hi : fb_hi;
        ulong o_lo = ((slot & 1u) == 0u) ? o0_lo[ni] : o1_lo[ni];
        ulong o_hi = ((slot & 1u) == 0u) ? o0_hi[ni] : o1_hi[ni];
        init_flat(lp[tid], f_lo ^ o_lo, f_hi ^ o_hi, &xo[tid], &yo[tid], &zo[tid]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int step_blk = LAT_HALF ? 524288 : 1048576;
    const int lim = LAT_HALF ? 56 : 28;
    const uint side = (uint)(2 * lim + 1);
    const uint total_sites = side * side;

    if (tid < 25u) {
        if (tid < 16u) {
            uint px = tid & 3u, pz = tid >> 2;
            float shift = LAT_HALF ? 128.0f : 64.0f;
            float shift1 = LAT_HALF ? 0.0f : 128.0f;
            float x0 = xo[0] + (float)px * shift, y0 = yo[0], z0 = zo[0] + (float)pz * shift, r0 = r0a[0];
            float x1 = xo[1] + (float)(px & 1u) * shift1, y1 = yo[1], z1 = zo[1] + (float)(pz & 1u) * shift1, r1_ = r1a[0];
            a_t[tid][0] = eval_p_flat(lp[0], x0,      y0, z0)      * vf0[0] + eval_p_flat(lp[1], x1,       y1, z1)       * vf1[0];
            a_t[tid][1] = eval_p_flat(lp[0], x0 + r0, y0, z0)      * vf0[0] + eval_p_flat(lp[1], x1 + r1_, y1, z1)       * vf1[0];
            a_t[tid][2] = eval_p_flat(lp[0], x0 - r0, y0, z0)      * vf0[0] + eval_p_flat(lp[1], x1 - r1_, y1, z1)       * vf1[0];
            a_t[tid][3] = eval_p_flat(lp[0], x0,      y0, z0 + r0) * vf0[0] + eval_p_flat(lp[1], x1,       y1, z1 + r1_) * vf1[0];
            a_t[tid][4] = eval_p_flat(lp[0], x0,      y0, z0 - r0) * vf0[0] + eval_p_flat(lp[1], x1,       y1, z1 - r1_) * vf1[0];
        } else if (tid < 20u) {
            uint k = tid - 16u;
            uint px = k & 1u, pz = k >> 1;
            float shift = LAT_HALF ? 0.0f : 128.0f;
            float x0 = xo[4] + (float)px * shift, y0 = yo[4], z0 = zo[4] + (float)pz * shift, r0 = r0a[1];
            float x1 = xo[5], y1 = yo[5], z1 = zo[5], r1_ = r1a[1];
            a_c[k][0] = eval_p_flat(lp[4], x0,      y0, z0)      * vf0[1] + eval_p_flat(lp[5], x1,       y1, z1)       * vf1[1];
            a_c[k][1] = eval_p_flat(lp[4], x0 + r0, y0, z0)      * vf0[1] + eval_p_flat(lp[5], x1 + r1_, y1, z1)       * vf1[1];
            a_c[k][2] = eval_p_flat(lp[4], x0 - r0, y0, z0)      * vf0[1] + eval_p_flat(lp[5], x1 - r1_, y1, z1)       * vf1[1];
            a_c[k][3] = eval_p_flat(lp[4], x0,      y0, z0 + r0) * vf0[1] + eval_p_flat(lp[5], x1,       y1, z1 + r1_) * vf1[1];
            a_c[k][4] = eval_p_flat(lp[4], x0,      y0, z0 - r0) * vf0[1] + eval_p_flat(lp[5], x1,       y1, z1 - r1_) * vf1[1];
        } else if (tid == 20u) {
            float x0 = xo[8], y0 = yo[8], z0 = zo[8], r0 = r0a[2];
            float x1 = xo[9], y1 = yo[9], z1 = zo[9], r1_ = r1a[2];
            a_h[0][0] = eval_p_flat(lp[8], x0,      y0, z0)      * vf0[2] + eval_p_flat(lp[9], x1,       y1, z1)       * vf1[2];
            a_h[0][1] = eval_p_flat(lp[8], x0 + r0, y0, z0)      * vf0[2] + eval_p_flat(lp[9], x1 + r1_, y1, z1)       * vf1[2];
            a_h[0][2] = eval_p_flat(lp[8], x0 - r0, y0, z0)      * vf0[2] + eval_p_flat(lp[9], x1 - r1_, y1, z1)       * vf1[2];
            a_h[0][3] = eval_p_flat(lp[8], x0,      y0, z0 + r0) * vf0[2] + eval_p_flat(lp[9], x1,       y1, z1 + r1_) * vf1[2];
            a_h[0][4] = eval_p_flat(lp[8], x0,      y0, z0 - r0) * vf0[2] + eval_p_flat(lp[9], x1,       y1, z1 - r1_) * vf1[2];
        } else {
            uint k = tid - 21u;
            uint px = k & 1u, pz = k >> 1;
            float shift = LAT_HALF ? 0.0f : 128.0f;
            float x0 = xo[12] + (float)px * shift, y0 = yo[12], z0 = zo[12] + (float)pz * shift, r0 = r0a[3];
            float x1 = xo[13], y1 = yo[13], z1 = zo[13], r1_ = r1a[3];
            a_e[k][0] = eval_p_flat(lp[12], x0,      y0, z0)      * vf0[3] + eval_p_flat(lp[13], x1,       y1, z1)       * vf1[3];
            a_e[k][1] = eval_p_flat(lp[12], x0 + r0, y0, z0)      * vf0[3] + eval_p_flat(lp[13], x1 + r1_, y1, z1)       * vf1[3];
            a_e[k][2] = eval_p_flat(lp[12], x0 - r0, y0, z0)      * vf0[3] + eval_p_flat(lp[13], x1 - r1_, y1, z1)       * vf1[3];
            a_e[k][3] = eval_p_flat(lp[12], x0,      y0, z0 + r0) * vf0[3] + eval_p_flat(lp[13], x1,       y1, z1 + r1_) * vf1[3];
            a_e[k][4] = eval_p_flat(lp[12], x0,      y0, z0 - r0) * vf0[3] + eval_p_flat(lp[13], x1,       y1, z1 - r1_) * vf1[3];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float q_step = (float)(step_blk >> 2);
    const float ratio = 337.0f / 331.0f;
    float d0b[4], d1b[4], r0b[4], r1b[4];
    for (uint ni = 0u; ni < 4u; ni++) {
        float c0 = q_step * if0[ni] * ratio;
        d0b[ni] = c0 - floor(c0 * (1.0f / 256.0f)) * 256.0f;
        float c1 = q_step * if1[ni] * ratio;
        d1b[ni] = c1 - floor(c1 * (1.0f / 256.0f)) * 256.0f;
        r0b[ni] = r0a[ni] * ratio;
        r1b[ni] = r1a[ni] * ratio;
    }

    // 3 orthogonal buckets: 0 = Extreme/Tail, 1 = Ocean, 2 = Mid-Band Flat Land
    float mb[3] = { -9.0f, -9.0f, -9.0f };
    int mkx[3] = { 0, 0, 0 }, mkz[3] = { 0, 0, 0 };

    for (uint idx = tid; idx < total_sites; idx += 256u) {
        int kx = (int)(idx % side) - lim;
        int kz = (int)(idx / side) - lim;
        if (kx == 0 && kz == 0) continue;

        uint t_cls = LAT_HALF ? ((((uint)kz & 1u) << 2) | ((uint)kx & 1u)) : ((((uint)kz & 3u) << 2) | ((uint)kx & 3u));
        uint ce_cls = LAT_HALF ? 0u : ((((uint)kz & 1u) << 1) | ((uint)kx & 1u));

        float bx0 = xo[2] + (float)kx * d0b[0], bz0 = zo[2] + (float)kz * d0b[0], by0 = yo[2];
        float bx1 = xo[3] + (float)kx * d1b[0], bz1 = zo[3] + (float)kz * d1b[0], by1 = yo[3];
        float t[5];
        t[0] = a_t[t_cls][0] + eval_p_flat(lp[2], bx0,          by0, bz0)          * vf0[0] + eval_p_flat(lp[3], bx1,          by1, bz1)          * vf1[0];
        t[1] = a_t[t_cls][1] + eval_p_flat(lp[2], bx0 + r0b[0], by0, bz0)          * vf0[0] + eval_p_flat(lp[3], bx1 + r1b[0], by1, bz1)          * vf1[0];
        t[2] = a_t[t_cls][2] + eval_p_flat(lp[2], bx0 - r0b[0], by0, bz0)          * vf0[0] + eval_p_flat(lp[3], bx1 - r1b[0], by1, bz1)          * vf1[0];
        t[3] = a_t[t_cls][3] + eval_p_flat(lp[2], bx0,          by0, bz0 + r0b[0]) * vf0[0] + eval_p_flat(lp[3], bx1,          by1, bz1 + r1b[0]) * vf1[0];
        t[4] = a_t[t_cls][4] + eval_p_flat(lp[2], bx0,          by0, bz0 - r0b[0]) * vf0[0] + eval_p_flat(lp[3], bx1,          by1, bz1 - r1b[0]) * vf1[0];
        int tb0 = bin_t(t[0]);
        int t_m = 1 + (bin_t(t[1]) == tb0) + (bin_t(t[2]) == tb0) + (bin_t(t[3]) == tb0) + (bin_t(t[4]) == tb0);
        float t_mn = fmin(t[0], fmin(fmin(t[1], t[2]), fmin(t[3], t[4])));
        float t_mx = fmax(t[0], fmax(fmax(t[1], t[2]), fmax(t[3], t[4])));
        float t_sp = t_mx - t_mn;
        float t_ext = (t_mn > 0.45f) ? t_mn : ((t_mx < -0.38f) ? -t_mx : 0.0f);

        float cx0 = xo[6] + (float)kx * d0b[1], cz0 = zo[6] + (float)kz * d0b[1], cy0 = yo[6];
        float cx1 = xo[7] + (float)kx * d1b[1], cz1 = zo[7] + (float)kz * d1b[1], cy1 = yo[7];
        float c[5];
        c[0] = a_c[ce_cls][0] + eval_p_flat(lp[6], cx0,          cy0, cz0)          * vf0[1] + eval_p_flat(lp[7], cx1,          cy1, cz1)          * vf1[1];
        c[1] = a_c[ce_cls][1] + eval_p_flat(lp[6], cx0 + r0b[1], cy0, cz0)          * vf0[1] + eval_p_flat(lp[7], cx1 + r1b[1], cy1, cz1)          * vf1[1];
        c[2] = a_c[ce_cls][2] + eval_p_flat(lp[6], cx0 - r0b[1], cy0, cz0)          * vf0[1] + eval_p_flat(lp[7], cx1 - r1b[1], cy1, cz1)          * vf1[1];
        c[3] = a_c[ce_cls][3] + eval_p_flat(lp[6], cx0,          cy0, cz0 + r0b[1]) * vf0[1] + eval_p_flat(lp[7], cx1,          cy1, cz1 + r1b[1]) * vf1[1];
        c[4] = a_c[ce_cls][4] + eval_p_flat(lp[6], cx0,          cy0, cz0 - r0b[1]) * vf0[1] + eval_p_flat(lp[7], cx1,          cy1, cz1 - r1b[1]) * vf1[1];
        int cb0 = bin_c_macro(c[0]);
        int c_m = 1 + (bin_c_macro(c[1]) == cb0) + (bin_c_macro(c[2]) == cb0) + (bin_c_macro(c[3]) == cb0) + (bin_c_macro(c[4]) == cb0);
        float c_mn = fmin(c[0], fmin(fmin(c[1], c[2]), fmin(c[3], c[4])));
        float c_mx = fmax(c[0], fmax(fmax(c[1], c[2]), fmax(c[3], c[4])));
        float c_sp = c_mx - c_mn;
        float c_ext = (c_mn > 0.60f) ? c_mn : ((c_mx < -0.45f) ? -c_mx : 0.0f);

#if SNIPER_LAT
        // Fast T+C climate envelope gate: skip H & E completely on 95%+ non-target sites!
        const bool act_t = (sn_tc.x > -1.5f || sn_tc.y < 1.5f);
        const bool act_c = (sn_tc.z > -1.5f || sn_tc.w < 1.5f);
        const bool act_h = (sn_he.x > -1.5f || sn_he.y < 1.5f);
        const bool act_e = (sn_he.z > -1.5f || sn_he.w < 1.5f);
        int tc_ok = 0;
        for (int k = 0; k < 5; k++) {
            if (t[k] >= sn_tc.x && t[k] <= sn_tc.y
             && c[k] >= sn_tc.z && c[k] <= sn_tc.w) tc_ok++;
        }
        if (tc_ok < 2) continue;

        float h[5], h_sp = 0.0f;
        if (act_h) {
            float hx0 = xo[10] + (float)kx * d0b[2], hz0 = zo[10] + (float)kz * d0b[2], hy0 = yo[10];
            float hx1 = xo[11] + (float)kx * d1b[2], hz1 = zo[11] + (float)kz * d1b[2], hy1 = yo[11];
            h[0] = a_h[0][0] + eval_p_flat(lp[10], hx0,          hy0, hz0)          * vf0[2] + eval_p_flat(lp[11], hx1,          hy1, hz1)          * vf1[2];
            h[1] = a_h[0][1] + eval_p_flat(lp[10], hx0 + r0b[2], hy0, hz0)          * vf0[2] + eval_p_flat(lp[11], hx1 + r1b[2], hy1, hz1)          * vf1[2];
            h[2] = a_h[0][2] + eval_p_flat(lp[10], hx0 - r0b[2], hy0, hz0)          * vf0[2] + eval_p_flat(lp[11], hx1 - r1b[2], hy1, hz1)          * vf1[2];
            h[3] = a_h[0][3] + eval_p_flat(lp[10], hx0,          hy0, hz0 + r0b[2]) * vf0[2] + eval_p_flat(lp[11], hx1,          hy1, hz1 + r1b[2]) * vf1[2];
            h[4] = a_h[0][4] + eval_p_flat(lp[10], hx0,          hy0, hz0 - r0b[2]) * vf0[2] + eval_p_flat(lp[11], hx1,          hy1, hz1 - r1b[2]) * vf1[2];
            float h_mn = fmin(h[0], fmin(fmin(h[1], h[2]), fmin(h[3], h[4])));
            float h_mx = fmax(h[0], fmax(fmax(h[1], h[2]), fmax(h[3], h[4])));
            h_sp = h_mx - h_mn;
        } else {
            for (int k = 0; k < 5; k++) h[k] = 0.0f;
        }

        float e[5], e_sp = 0.0f;
        if (act_e) {
            float ex0 = xo[14] + (float)kx * d0b[3], ez0 = zo[14] + (float)kz * d0b[3], ey0 = yo[14];
            float ex1 = xo[15] + (float)kx * d1b[3], ez1 = zo[15] + (float)kz * d1b[3], ey1 = yo[15];
            e[0] = a_e[ce_cls][0] + eval_p_flat(lp[14], ex0,          ey0, ez0)          * vf0[3] + eval_p_flat(lp[15], ex1,          ey1, ez1)          * vf1[3];
            e[1] = a_e[ce_cls][1] + eval_p_flat(lp[14], ex0 + r0b[3], ey0, ez0)          * vf0[3] + eval_p_flat(lp[15], ex1 + r1b[3], ey1, ez1)          * vf1[3];
            e[2] = a_e[ce_cls][2] + eval_p_flat(lp[14], ex0 - r0b[3], ey0, ez0)          * vf0[3] + eval_p_flat(lp[15], ex1 - r1b[3], ey1, ez1)          * vf1[3];
            e[3] = a_e[ce_cls][3] + eval_p_flat(lp[14], ex0,          ey0, ez0 + r0b[3]) * vf0[3] + eval_p_flat(lp[15], ex1,          ey1, ez1 + r1b[3]) * vf1[3];
            e[4] = a_e[ce_cls][4] + eval_p_flat(lp[14], ex0,          ey0, ez0 - r0b[3]) * vf0[3] + eval_p_flat(lp[15], ex1,          ey1, ez1 - r1b[3]) * vf1[3];
            float e_mn = fmin(e[0], fmin(fmin(e[1], e[2]), fmin(e[3], e[4])));
            float e_mx = fmax(e[0], fmax(fmax(e[1], e[2]), fmax(e[3], e[4])));
            e_sp = e_mx - e_mn;
        } else {
            for (int k = 0; k < 5; k++) e[k] = 0.0f;
        }

        int all_ok = 0;
        float m_avg = 0.0f;
        float m_min_t = 9.0f, m_min_c = 9.0f, m_min_h = 9.0f, m_min_e = 9.0f;
        // Broad "any land" C gate (c_min in [-0.35, -0.10], c_max >= 1.5): far-inland C > 0.30 prevents rivers/coasts!
        const bool c_is_land_gate = (sn_tc.z > -0.40f && sn_tc.z < 0.0f && sn_tc.w >= 1.5f);
        const float c_cap = c_is_land_gate ? 0.85f : 1.50f;
        for (int k = 0; k < 5; k++) {
            bool ok = (t[k] >= sn_tc.x && t[k] <= sn_tc.y)
                   && (c[k] >= sn_tc.z && c[k] <= sn_tc.w)
                   && (!act_h || (h[k] >= sn_he.x && h[k] <= sn_he.y))
                   && (!act_e || (e[k] >= sn_he.z && e[k] <= sn_he.w));
            if (ok) all_ok++;
            if (act_t) { float m = axis_margin(t[k], sn_tc.x, sn_tc.y); m_avg += fmax(m, 0.0f); m_min_t = fmin(m_min_t, m); }
            if (act_c) { float m = fmin(axis_margin(c[k], sn_tc.z, sn_tc.w), c_cap); m_avg += fmax(m, 0.0f); m_min_c = fmin(m_min_c, m); }
            if (act_h) { float m = axis_margin(h[k], sn_he.x, sn_he.y); m_avg += fmax(m, 0.0f); m_min_h = fmin(m_min_h, m); }
            if (act_e) { float m = axis_margin(e[k], sn_he.z, sn_he.w); m_avg += fmax(m, 0.0f); m_min_e = fmin(m_min_e, m); }
        }
        if (all_ok >= 2) {
            float m_min_sum = (act_t ? fmax(m_min_t, -0.25f) : 0.0f)
                            + (act_c ? fmax(m_min_c, -0.25f) : 0.0f)
                            + (act_h ? fmax(m_min_h, -0.25f) : 0.0f)
                            + (act_e ? fmax(m_min_e, -0.25f) : 0.0f);
            float act_sp = (act_t ? t_sp : 0.0f) + ((act_c && !c_is_land_gate) ? c_sp : 0.0f)
                         + (act_h ? h_sp : 0.0f) + (act_e ? e_sp : 0.0f);
            float sc_sn = 0.32f * (float)all_ok + 0.22f * m_avg + 0.45f * m_min_sum - 0.35f * act_sp;
            // Maintain per-thread top-3 in mb[0..2] so strong clusters don't drop sibling sites!
            if (sc_sn > mb[0]) {
                mb[2] = mb[1]; mkx[2] = mkx[1]; mkz[2] = mkz[1];
                mb[1] = mb[0]; mkx[1] = mkx[0]; mkz[1] = mkz[0];
                mb[0] = sc_sn; mkx[0] = kx; mkz[0] = kz;
            } else if (sc_sn > mb[1]) {
                mb[2] = mb[1]; mkx[2] = mkx[1]; mkz[2] = mkz[1];
                mb[1] = sc_sn; mkx[1] = kx; mkz[1] = kz;
            } else if (sc_sn > mb[2]) {
                mb[2] = sc_sn; mkx[2] = kx; mkz[2] = kz;
            }
        }
#else
        // Bucket 1: Mid-Band Ocean (Ocean/Cold/Lukewarm: C in [-0.455, -0.16], flat T & C! No ext bonus so warm/deep don't evict!)
        if (c_mx < -0.15f && t_m >= 4 && c_m >= 4) {
            float sc1 = 0.20f * (float)(t_m + c_m) - 0.85f * (t_sp + c_sp);
            if (sc1 > mb[1]) { mb[1] = sc1; mkx[1] = kx; mkz[1] = kz; }
        }

        if (t_m < 4 && t_ext == 0.0f && c_ext == 0.0f) continue;

        float hx0 = xo[10] + (float)kx * d0b[2], hz0 = zo[10] + (float)kz * d0b[2], hy0 = yo[10];
        float hx1 = xo[11] + (float)kx * d1b[2], hz1 = zo[11] + (float)kz * d1b[2], hy1 = yo[11];
        float h[5];
        h[0] = a_h[0][0] + eval_p_flat(lp[10], hx0,          hy0, hz0)          * vf0[2] + eval_p_flat(lp[11], hx1,          hy1, hz1)          * vf1[2];
        h[1] = a_h[0][1] + eval_p_flat(lp[10], hx0 + r0b[2], hy0, hz0)          * vf0[2] + eval_p_flat(lp[11], hx1 + r1b[2], hy1, hz1)          * vf1[2];
        h[2] = a_h[0][2] + eval_p_flat(lp[10], hx0 - r0b[2], hy0, hz0)          * vf0[2] + eval_p_flat(lp[11], hx1 - r1b[2], hy1, hz1)          * vf1[2];
        h[3] = a_h[0][3] + eval_p_flat(lp[10], hx0,          hy0, hz0 + r0b[2]) * vf0[2] + eval_p_flat(lp[11], hx1,          hy1, hz1 + r1b[2]) * vf1[2];
        h[4] = a_h[0][4] + eval_p_flat(lp[10], hx0,          hy0, hz0 - r0b[2]) * vf0[2] + eval_p_flat(lp[11], hx1,          hy1, hz1 - r1b[2]) * vf1[2];
        int hb0 = bin_h(h[0]);
        int h_m = 1 + (bin_h(h[1]) == hb0) + (bin_h(h[2]) == hb0) + (bin_h(h[3]) == hb0) + (bin_h(h[4]) == hb0);
        float h_mn = fmin(h[0], fmin(fmin(h[1], h[2]), fmin(h[3], h[4])));
        float h_mx = fmax(h[0], fmax(fmax(h[1], h[2]), fmax(h[3], h[4])));
        float h_sp = h_mx - h_mn;
        float h_ext = (h_mn > 0.45f) ? h_mn : ((h_mx < -0.45f) ? -h_mx : 0.0f);

        float ex0 = xo[14] + (float)kx * d0b[3], ez0 = zo[14] + (float)kz * d0b[3], ey0 = yo[14];
        float ex1 = xo[15] + (float)kx * d1b[3], ez1 = zo[15] + (float)kz * d1b[3], ey1 = yo[15];
        float e[5];
        e[0] = a_e[ce_cls][0] + eval_p_flat(lp[14], ex0,          ey0, ez0)          * vf0[3] + eval_p_flat(lp[15], ex1,          ey1, ez1)          * vf1[3];
        e[1] = a_e[ce_cls][1] + eval_p_flat(lp[14], ex0 + r0b[3], ey0, ez0)          * vf0[3] + eval_p_flat(lp[15], ex1 + r1b[3], ey1, ez1)          * vf1[3];
        e[2] = a_e[ce_cls][2] + eval_p_flat(lp[14], ex0 - r0b[3], ey0, ez0)          * vf0[3] + eval_p_flat(lp[15], ex1 - r1b[3], ey1, ez1)          * vf1[3];
        e[3] = a_e[ce_cls][3] + eval_p_flat(lp[14], ex0,          ey0, ez0 + r0b[3]) * vf0[3] + eval_p_flat(lp[15], ex1,          ey1, ez1 + r1b[3]) * vf1[3];
        e[4] = a_e[ce_cls][4] + eval_p_flat(lp[14], ex0,          ey0, ez0 - r0b[3]) * vf0[3] + eval_p_flat(lp[15], ex1,          ey1, ez1 - r1b[3]) * vf1[3];
        int eb0 = bin_e(e[0]);
        int e_m = 1 + (bin_e(e[1]) == eb0) + (bin_e(e[2]) == eb0) + (bin_e(e[3]) == eb0) + (bin_e(e[4]) == eb0);
        float e_mn = fmin(e[0], fmin(fmin(e[1], e[2]), fmin(e[3], e[4])));
        float e_mx = fmax(e[0], fmax(fmax(e[1], e[2]), fmax(e[3], e[4])));
        float e_sp = e_mx - e_mn;
        float e_ext = (e_mn > 0.42f) ? e_mn : ((e_mx < -0.34f) ? -e_mx : 0.0f);

        // Bucket 0: Extreme tail (Badlands, Wooded/Eroded Badlands, Ice Spikes, Snowy Slopes, Grove, Peaks)
        float ext_m = fmax(fmax(t_ext, c_ext), fmax(h_ext, e_ext));
        if (ext_m > 0.0f) {
            float sc0 = ext_m + 0.04f * (float)(t_m + c_m + h_m + e_m) - 0.25f * (t_sp + c_sp + h_sp + e_sp);
            if (sc0 > mb[0]) { mb[0] = sc0; mkx[0] = kx; mkz[0] = kz; }
        }
        // Bucket 2: Flat Mid-Band Land (Forest, Plains, Savanna, Birch, OGBF, Jungle, Sparse Jungle, Taiga)
        // True MC land envelope: C > -0.14 (land) & E in (-0.375, 0.55) (not peaks/swamp), flat (T, H)!
        if (c_mn > -0.14f && e_mn > -0.375f && e_mx < 0.55f && t_m >= 4 && h_m >= 4) {
            float sc2 = 0.15f * (float)(t_m + h_m) - 0.85f * (t_sp + h_sp);
            if (sc2 > mb[2]) { mb[2] = sc2; mkx[2] = kx; mkz[2] = kz; }
        }
#endif
    }

    for (int b = 0; b < 3; b++) {
        bsc[b][tid] = mb[b];
        bkx[b][tid] = mkx[b];
        bkz[b][tid] = mkz[b];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0u) {
#if SNIPER_LAT
        // 1) Find global best score across all 256 threads
        float best_s = -9.0f;
        for (uint i = 0u; i < 256u; i++) {
            float sc = bsc[0][i];
            if (sc > best_s) best_s = sc;
        }
        // Broadcast best_s in bsc[2][255] -> use dedicated locals below (wait: we can't declare locals inside if!)
        bsc[0][0] = best_s;
#else
        // Per-bucket calibrated thresholds; tag kind = 3+b (3=LatExt, 4=LatOcean, 5=LatMidLand)
        // Note: 8192 seeds/batch * 3 hits max = 24,576 < max_out (65,536), so zero overflow risk;
        // fleet.rs selects per-bucket top-K so every bucket sends its true elites to CPU!
        float b_cut[3] = { lat_thresh - 0.70f, lat_thresh - 0.25f, lat_thresh - 0.75f };
        for (int b = 0; b < 3; b++) {
            float best_s = -9.0f;
            int best_x = 0, best_z = 0;
            for (uint i = 0u; i < 256u; i++) {
                float sc = bsc[b][i];
                if (sc > best_s) {
                    best_s = sc;
                    best_x = bkx[b][i];
                    best_z = bkz[b][i];
                }
            }
            if (best_s >= b_cut[b]) {
                uint idx = atomic_inc(out_len);
                if (idx < max_out) {
                    GpuLatticeHit hit = { seed, best_x * step_blk, best_z * step_blk, best_s, 3u + (uint)b };
                    out_hits[idx] = hit;
                } else {
                    atomic_or(&overflow_flags[0], 2u);
                }
            }
        }
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#if SNIPER_LAT
    // 2-tier parallel emit on elite seeds (best_s >= lat_thresh):
    // Pass 1 emits ALL top sites within 0.35 of best_s FIRST (so top sites are NEVER displaced!),
    // Pass 2 fills remaining slots up to 64 with sites within 0.90 of best_s.
    {
        float best_s = bsc[0][0];
        if (tid == 0u) *g_emit = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (best_s >= lat_thresh) {
            float cut1 = fmax(lat_thresh, best_s - 0.35f);
            float cut2 = fmax(lat_thresh, best_s - 0.90f);
            for (int b = 0; b < 3; b++) {
                float sc = mb[b];
                if (sc >= cut1) {
                    int slot = atomic_inc(g_emit);
                    if (slot < 64) {
                        uint idx = atomic_inc(out_len);
                        if (idx < max_out) {
                            GpuLatticeHit hit = { seed, mkx[b] * step_blk, mkz[b] * step_blk, sc, 3u };
                            out_hits[idx] = hit;
                        } else {
                            atomic_or(&overflow_flags[0], 2u);
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int b = 0; b < 3; b++) {
                float sc = mb[b];
                if (sc >= cut2 && sc < cut1) {
                    int slot = atomic_inc(g_emit);
                    if (slot < 64) {
                        uint idx = atomic_inc(out_len);
                        if (idx < max_out) {
                            GpuLatticeHit hit = { seed, mkx[b] * step_blk, mkz[b] * step_blk, sc, 3u };
                            out_hits[idx] = hit;
                        } else {
                            atomic_or(&overflow_flags[0], 2u);
                        }
                    }
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scan_lattice_wg_gpu(
    ulong s0,
    uint count,
    float lat_thresh,
    __global GpuLatticeHit *out_hits,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
#if SNIPER_LAT
    , float4 sn_tc,
    float4 sn_he
#endif
) {
    __local uchar lp[16][256];
    __local float xo[16], yo[16], zo[16];
    __local float a_t[16][5], a_c[4][5], a_h[1][5], a_e[4][5];
    __local float bsc[3][256];
    __local int bkx[3][256], bkz[3][256];
    __local volatile int g_emit;

    uint tid = get_local_id(0);
    uint ng = get_num_groups(0);
    for (uint sidx = get_group_id(0); sidx < count; sidx += ng) {
        ulong seed = (s0 + (ulong)sidx * XRSR_GOLDEN_RATIO) ^ XRSR_SILVER_RATIO;
#if SNIPER_LAT
        eval_lattice_wg(seed, tid, lat_thresh, lp, xo, yo, zo, a_t, a_c, a_h, a_e, bsc, bkx, bkz, &g_emit, out_hits, out_len, max_out, overflow_flags, sn_tc, sn_he);
#else
        eval_lattice_wg(seed, tid, lat_thresh, lp, xo, yo, zo, a_t, a_c, a_h, a_e, bsc, bkx, bkz, &g_emit, out_hits, out_len, max_out, overflow_flags);
#endif
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scan_lattice_wg_seeds(
    __global const ulong *seeds,
    uint count,
    float lat_thresh,
    __global GpuLatticeHit *out_hits,
    __global uint *out_len,
    uint max_out,
    __global uint *overflow_flags
#if SNIPER_LAT
    , float4 sn_tc,
    float4 sn_he
#endif
) {
    __local uchar lp[16][256];
    __local float xo[16], yo[16], zo[16];
    __local float a_t[16][5], a_c[4][5], a_h[1][5], a_e[4][5];
    __local float bsc[3][256];
    __local int bkx[3][256], bkz[3][256];
    __local volatile int g_emit;

    uint tid = get_local_id(0);
    uint ng = get_num_groups(0);
    for (uint sidx = get_group_id(0); sidx < count; sidx += ng) {
#if SNIPER_LAT
        eval_lattice_wg(seeds[sidx], tid, lat_thresh, lp, xo, yo, zo, a_t, a_c, a_h, a_e, bsc, bkx, bkz, &g_emit, out_hits, out_len, max_out, overflow_flags, sn_tc, sn_he);
#else
        eval_lattice_wg(seeds[sidx], tid, lat_thresh, lp, xo, yo, zo, a_t, a_c, a_h, a_e, bsc, bkx, bkz, &g_emit, out_hits, out_len, max_out, overflow_flags);
#endif
    }
}
