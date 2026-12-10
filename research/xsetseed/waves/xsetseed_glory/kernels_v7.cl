#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define K_SILVER 0x6A09E667F3BCC909UL
#define K_GOLDEN 0x9E3779B97F4A7C15UL
#define K_MIX1   0xBF58476D1CE4E5B9UL
#define K_MIX2   0x94D049BB133111EBUL

inline ulong mix64_no31_scalar(ulong x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    return (x ^ (x >> 27)) * K_MIX2;
}

inline uint popc32(uint x) {
    uint r;
    asm("popc.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

// Q2 with +0x80000000 folded into selp constants (saves 1 op per pair!)
inline void mix64_no31_q2_fast(
    uint s_lo, uint s_hi,
    uint *o0_lo, uint *o0_hi,
    uint *o1_lo, uint *o1_hi
) {
    uint r0l, r0h, r1l, r1h;
    asm(
        "{\n\t"
        "  .reg .u32 t0, t1, a0, a1_0, a1_1, base_y, y0l, y0h, y1l, y1h, d;\n\t"
        "  .reg .u64 p;\n\t"
        "  .reg .pred pr;\n\t"
        "  shf.r.wrap.b32 t0, %4, %5, 30;\n\t"
        "  shr.u32        t1, %5, 30;\n\t"
        "  xor.b32        t0, t0, %4;\n\t"
        "  xor.b32        t1, t1, %5;\n\t"
        "  mul.wide.u32   p, t0, 0x1CE4E5B9;\n\t"
        "  mov.b64        {a0, a1_0}, p;\n\t"
        "  mad.lo.u32     a1_0, t1, 0x1CE4E5B9, a1_0;\n\t"
        "  mad.lo.u32     a1_0, t0, 0xBF58476D, a1_0;\n\t"
        "  and.b32        d, t1, 2;\n\t"
        "  setp.ne.u32    pr, d, 0;\n\t"
        "  selp.u32       d, 0x4636348E, 0xB9C9CB72, pr;\n\t"
        "  add.u32        a1_1, a1_0, d;\n\t"
        "  shr.u32        base_y, a0, 27;\n\t"
        "  xor.b32        base_y, base_y, a0;\n\t"
        "  shl.b32        y0l, a1_0, 5;\n\t"
        "  xor.b32        y0l, y0l, base_y;\n\t"
        "  shr.u32        y0h, a1_0, 27;\n\t"
        "  xor.b32        y0h, y0h, a1_0;\n\t"
        "  mul.wide.u32   p, y0l, 0x133111EB;\n\t"
        "  mov.b64        {%0, %1}, p;\n\t"
        "  mad.lo.u32     %1, y0h, 0x133111EB, %1;\n\t"
        "  mad.lo.u32     %1, y0l, 0x94D049BB, %1;\n\t"
        "  shl.b32        y1l, a1_1, 5;\n\t"
        "  xor.b32        y1l, y1l, base_y;\n\t"
        "  shr.u32        y1h, a1_1, 27;\n\t"
        "  xor.b32        y1h, y1h, a1_1;\n\t"
        "  mul.wide.u32   p, y1l, 0x133111EB;\n\t"
        "  mov.b64        {%2, %3}, p;\n\t"
        "  mad.lo.u32     %3, y1h, 0x133111EB, %3;\n\t"
        "  mad.lo.u32     %3, y1l, 0x94D049BB, %3;\n\t"
        "}\n\t"
        : "=r"(r0l), "=r"(r0h), "=r"(r1l), "=r"(r1h)
        : "r"(s_lo), "r"(s_hi)
    );
    *o0_lo = r0l; *o0_hi = r0h;
    *o1_lo = r1l; *o1_hi = r1h;
}

inline uint shf_r(uint lo, uint hi, uint shift) {
    uint r;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(shift));
    return r;
}

inline uint shfl_idx(uint val, uint lane) {
    uint r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(val), "r"(lane));
    return r;
}

inline uint lop3_xor3(uint a, uint b, uint c) {
    uint r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

inline uint eval_4lds2shfl_u16_ptx(
    uint xL_lo, uint xH_lo, uint xH_hi,
    const __local ushort *L0, const __local ushort *L1,
    const __local ushort *L2, const __local ushort *L3,
    uint S0, uint S1
) {
    uint v0 = (uint)L0[xH_lo & 0x3FFFU];
    uint v1 = (uint)L1[(xH_lo >> 14) & 0x3FFFU];
    uint v2 = (uint)L2[shf_r(xH_lo, xH_hi, 28) & 0x1FFFU];
    uint v3 = (uint)L3[(xH_hi >> 9) & 0x1FFFU];
    uint s0 = shfl_idx(S0, xH_hi >> 22);
    uint s1 = shfl_idx(S1, xH_hi >> 27);
    uint p0 = lop3_xor3(v0, v1, v2);
    uint p1 = lop3_xor3(v3, s0, s1);
    return lop3_xor3(p0, p1, xL_lo) & 0xFFFFU;
}

inline uint eval_4lds1shfl_u8_ptx(
    uint xL_lo, uint xH_lo, uint xH_hi,
    const __local uchar *L0, const __local uchar *L1,
    const __local uchar *L2, const __local uchar *L3,
    uint S0, uint col63
) {
    uint v0 = (uint)L0[xH_lo & 0x7FFFU];
    uint v1 = (uint)L1[(xH_lo >> 15) & 0x7FFFU];
    uint v2 = (uint)L2[shf_r(xH_lo, xH_hi, 30) & 0x3FFFU];
    uint v3 = (uint)L3[(xH_hi >> 12) & 0x3FFFU];
    uint s0 = shfl_idx(S0, xH_hi >> 26);
    uint b63 = (uint)((int)xH_hi >> 31);
    asm("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(s0) : "r"(b63), "r"(col63));
    uint p0 = lop3_xor3(v0, v1, v2);
    uint p1 = lop3_xor3(v3, s0, xL_lo);
    uint err;
    asm("lop3.b32 %0, %1, %2, 0xFF, 0x28;" : "=r"(err) : "r"(p0), "r"(p1));
    return err;
}

inline int verify_fast(int start_row, ulong u, uint xL_lo, ulong xH, __constant const ulong *B_rows, ulong t_rref) {
    uint diff_lo = xL_lo ^ (uint)t_rref;
    for (int i = start_row; i < 32; ++i) {
        uint bit = popcount(B_rows[i] & xH) & 1U;
        if (((diff_lo >> i) & 1U) != bit) return 0;
    }
    ulong xL = mix64_no31_scalar(u);
    uint diff_hi = (uint)(xL >> 32) ^ (uint)(t_rref >> 32);
    for (int i = 32; i < 64; ++i) {
        uint bit = popcount(B_rows[i] & xH) & 1U;
        if (((diff_hi >> (i - 32)) & 1U) != bit) return 0;
    }
    return 1;
}

// V27: Hand-tuned PTX Q2 + 4-load 96KiB u16 + 2 SHFL + LOP3!
__kernel void k_v27_ptx_u16(
    ulong u_start, uint steps_per_thread,
    __global const ushort *g_lut54_u16,
    __constant const uint *g_shfl2,
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local ushort lut[49152];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 49152; i += lsz) lut[i] = g_lut54_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut, *L1 = lut + 16384, *L2 = lut + 32768, *L3 = lut + 40960;
    uint lane = lid & 31U;
    uint S0 = g_shfl2[lane], S1 = g_shfl2[32U + lane];

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_fast((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_fast((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint e0 = eval_4lds2shfl_u16_ptx(xL0_lo, xH0_lo, xH0_hi, L0, L1, L2, L3, S0, S1);
        uint e1 = eval_4lds2shfl_u16_ptx(xL1_lo, xH1_lo, xH1_hi, L0, L1, L2, L3, S0, S1);

        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_fast(16, u, xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_fast(16, u + 0x8000000000000000UL, xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V28: Hand-tuned PTX Q2 + 4-load 96KiB u8 + 1 SHFL + 1 bit + LOP3 + inline B8 fast-reject!
__kernel void k_v28_ptx_u8(
    ulong u_start, uint steps_per_thread,
    __global const uchar *g_lut58_u8,
    __constant const uint *g_shfl1,
    uint col63,
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local uchar lut[98304];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 98304; i += lsz) lut[i] = g_lut58_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut, *L1 = lut + 32768, *L2 = lut + 65536, *L3 = lut + 81920;
    uint S0 = g_shfl1[lid & 31U];
    ulong B8 = B_rows[8];
    uint B8_lo = (uint)B8, B8_hi = (uint)(B8 >> 32);
    uint t8_bit = (uint)((t_rref >> 8) & 1UL);

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_fast((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_fast((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint e0 = eval_4lds1shfl_u8_ptx(xL0_lo, xH0_lo, xH0_hi, L0, L1, L2, L3, S0, col63);
        uint e1 = eval_4lds1shfl_u8_ptx(xL1_lo, xH1_lo, xH1_hi, L0, L1, L2, L3, S0, col63);

        if (min(e0, e1) == 0U) {
            if (e0 == 0U) {
                uint b8 = (popc32(xH0_lo & B8_lo) ^ popc32(xH0_hi & B8_hi) ^ (xL0_lo >> 8) ^ t8_bit) & 1U;
                if (b8 == 0U && verify_fast(9, u, xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
                }
            }
            if (e1 == 0U) {
                uint b8 = (popc32(xH1_lo & B8_lo) ^ popc32(xH1_hi & B8_hi) ^ (xL1_lo >> 8) ^ t8_bit) & 1U;
                if (b8 == 0U && verify_fast(9, u + 0x8000000000000000UL, xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
                }
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V29: Q4 (4 siblings: u, u+2^63, u+2^62, u+3*2^62 sharing Round 1!) + 4-load 96KiB u16 + 2 SHFL!
__kernel void k_v29_q4_ptx_u16(
    ulong u_start, uint steps_per_thread,
    __global const ushort *g_lut54_u16,
    __constant const uint *g_shfl2,
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local ushort lut[49152];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 49152; i += lsz) lut[i] = g_lut54_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut, *L1 = lut + 16384, *L2 = lut + 32768, *L3 = lut + 40960;
    uint lane = lid & 31U;
    uint S0 = g_shfl2[lane], S1 = g_shfl2[32U + lane];

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0, xL1, xL2, xL3, dummy;
    mix64_no31_q2_fast((uint)u, (uint)(u >> 32), &xL0, &dummy, &xL1, &dummy);
    mix64_no31_q2_fast((uint)u, (uint)(u >> 32) + 0x40000000U, &xL2, &dummy, &xL3, &dummy);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint s_lo = (uint)u_next, s_hi = (uint)(u_next >> 32);

        // Compute shared Round 1 for all 4 siblings (u + {0, 2^63, 2^62, 3*2^62})!
        // Note: flipping bit 62 of u flips bit 30 and bit 0 of t1 (bits 62 and 32 of t = u ^ (u>>30)).
        // So t0 is IDENTICAL for all 4 siblings!! a0 is IDENTICAL!! base_y is IDENTICAL!!
        uint t1_0, a1_0, a1_1, a1_2, a1_3, base_y;
        asm(
            "{\n\t"
            "  .reg .u32 t0, a0, d1, t1_2;\n\t"
            "  .reg .u64 p;\n\t"
            "  .reg .pred pr;\n\t"
            "  shf.r.wrap.b32 t0, %6, %7, 30;\n\t"
            "  shr.u32        %0, %7, 30;\n\t"
            "  xor.b32        t0, t0, %6;\n\t"
            "  xor.b32        %0, %0, %7;\n\t"
            "  mul.wide.u32   p, t0, 0x1CE4E5B9;\n\t"
            "  mov.b64        {a0, %1}, p;\n\t"
            "  mad.lo.u32     %1, t0, 0xBF58476D, %1;\n\t" // a1_base = hi(t0*M1)
            // s_hi + 0x40000000 -> t1_2 = (s_hi_2) ^ (s_hi_2 >> 30)
            "  add.u32        t1_2, %7, 0x40000000;\n\t"
            "  shr.u32        d1, t1_2, 30;\n\t"
            "  xor.b32        t1_2, t1_2, d1;\n\t"
            "  mad.lo.u32     %3, t1_2, 0x1CE4E5B9, %1;\n\t" // a1_2
            "  mad.lo.u32     %1, %0,   0x1CE4E5B9, %1;\n\t" // a1_0
            // a1_1 from a1_0 via bit 1 of t1_0
            "  and.b32        d1, %0, 2;\n\t"
            "  setp.ne.u32    pr, d1, 0;\n\t"
            "  selp.u32       d1, 0x4636348E, 0xB9C9CB72, pr;\n\t"
            "  add.u32        %2, %1, d1;\n\t"
            // a1_3 from a1_2 via bit 1 of t1_2
            "  and.b32        d1, t1_2, 2;\n\t"
            "  setp.ne.u32    pr, d1, 0;\n\t"
            "  selp.u32       d1, 0x4636348E, 0xB9C9CB72, pr;\n\t"
            "  add.u32        %4, %3, d1;\n\t"
            "  shr.u32        %5, a0, 27;\n\t"
            "  xor.b32        %5, %5, a0;\n\t"
            "}\n\t"
            : "=r"(t1_0), "=r"(a1_0), "=r"(a1_1), "=r"(a1_2), "=r"(a1_3), "=r"(base_y)
            : "r"(s_lo), "r"(s_hi)
        );

        #define DO_SIB(A1, XL, U_OFF, NEXT_XL) do { \
            uint xhl, xhh; \
            asm( \
                "{\n\t" \
                "  .reg .u32 yl, yh;\n\t" \
                "  .reg .u64 p;\n\t" \
                "  shl.b32      yl, %2, 5;\n\t" \
                "  xor.b32      yl, yl, %3;\n\t" \
                "  shr.u32      yh, %2, 27;\n\t" \
                "  xor.b32      yh, yh, %2;\n\t" \
                "  mul.wide.u32 p, yl, 0x133111EB;\n\t" \
                "  mov.b64      {%0, %1}, p;\n\t" \
                "  mad.lo.u32   %1, yh, 0x133111EB, %1;\n\t" \
                "  mad.lo.u32   %1, yl, 0x94D049BB, %1;\n\t" \
                "}\n\t" \
                : "=r"(xhl), "=r"(xhh) : "r"(A1), "r"(base_y) \
            ); \
            uint e = eval_4lds2shfl_u16_ptx((XL), xhl, xhh, L0, L1, L2, L3, S0, S1); \
            if (e == 0U) { \
                ulong us = u + (U_OFF); \
                if (verify_fast(16, us, (XL), ((ulong)xhh << 32) | xhl, B_rows, t_rref)) { \
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = us ^ K_SILVER; \
                } \
            } \
            (NEXT_XL) = xhl; \
        } while(0)

        DO_SIB(a1_0, xL0, 0x0000000000000000UL, xL0);
        DO_SIB(a1_1, xL1, 0x8000000000000000UL, xL1);
        DO_SIB(a1_2, xL2, 0x4000000000000000UL, xL2);
        DO_SIB(a1_3, xL3, 0xC000000000000000UL, xL3);
        #undef DO_SIB

        u = u_next;
    }
}
