#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define K_MIX1   0xBF58476D1CE4E5B9UL
#define K_MIX2   0x94D049BB133111EBUL
#define K_SILVER 0x6A09E667F3BCC909UL
#define K_GOLDEN 0x9E3779B97F4A7C15UL

#define M1_LO 0x1CE4E5B9U
#define M1_HI 0xBF58476DU
#define TWO_M1_LO 0x39C9CB72U

inline void mix64_no31_ptx(uint s_lo, uint s_hi, uint *out_lo, uint *out_hi) {
    uint o0, o1;
    asm(
        "{\n\t"
        "  .reg .u32 t0, t1, a0, a1;\n\t"
        "  .reg .u64 p;\n\t"
        "  shf.r.wrap.b32 t0, %2, %3, 30;\n\t"
        "  shr.u32        t1, %3, 30;\n\t"
        "  xor.b32        t0, t0, %2;\n\t"
        "  xor.b32        t1, t1, %3;\n\t"
        "  mul.wide.u32   p, t0, 0x1CE4E5B9;\n\t"
        "  mov.b64        {a0, a1}, p;\n\t"
        "  mad.lo.u32     a1, t1, 0x1CE4E5B9, a1;\n\t"
        "  mad.lo.u32     a1, t0, 0xBF58476D, a1;\n\t"
        "  shf.r.wrap.b32 t0, a0, a1, 27;\n\t"
        "  shr.u32        t1, a1, 27;\n\t"
        "  xor.b32        t0, t0, a0;\n\t"
        "  xor.b32        t1, t1, a1;\n\t"
        "  mul.wide.u32   p, t0, 0x133111EB;\n\t"
        "  mov.b64        {%0, %1}, p;\n\t"
        "  mad.lo.u32     %1, t1, 0x133111EB, %1;\n\t"
        "  mad.lo.u32     %1, t0, 0x94D049BB, %1;\n\t"
        "}\n\t"
        : "=r"(o0), "=r"(o1)
        : "r"(s_lo), "r"(s_hi)
    );
    *out_lo = o0;
    *out_hi = o1;
}

// Compute BOTH mix64_no31(u) AND mix64_no31(u + 2^63) with ZERO Round-1 multiplies for sibling 1!
inline void mix64_no31_q2_ptx(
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
        // Sibling 1: t1_1 = t1 ^ 0x80000002 -> a1_1 = (a1_0 +- 2*M1_LO) ^ 0x80000000!
        "  and.b32        d, t1, 2;\n\t"
        "  setp.ne.u32    pr, d, 0;\n\t"
        "  selp.u32       d, 0xC636348E, 0x39C9CB72, pr;\n\t"
        "  add.u32        a1_1, a1_0, d;\n\t"
        "  xor.b32        a1_1, a1_1, 0x80000000;\n\t"
        // Share base_y = a0 ^ (a0 >> 27) across BOTH siblings!
        "  shr.u32        base_y, a0, 27;\n\t"
        "  xor.b32        base_y, base_y, a0;\n\t"
        // Sibling 0 stage 2
        "  shl.b32        y0l, a1_0, 5;\n\t"
        "  xor.b32        y0l, y0l, base_y;\n\t"
        "  shr.u32        y0h, a1_0, 27;\n\t"
        "  xor.b32        y0h, y0h, a1_0;\n\t"
        "  mul.wide.u32   p, y0l, 0x133111EB;\n\t"
        "  mov.b64        {%0, %1}, p;\n\t"
        "  mad.lo.u32     %1, y0h, 0x133111EB, %1;\n\t"
        "  mad.lo.u32     %1, y0l, 0x94D049BB, %1;\n\t"
        // Sibling 1 stage 2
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

inline int verify_full_rref(ulong xL, ulong xH, __constant const ulong *B_rows, ulong t_rref) {
    ulong diff = xL ^ t_rref;
    for (int i = 0; i < 64; ++i) {
        uint bit = popcount(B_rows[i] & xH) & 1U;
        if (((diff >> i) & 1UL) != (ulong)bit) return 0;
    }
    return 1;
}

// =========================================================================
// V5: 5-chunk 13-bit uint8_t SMEM LUT (36 KiB, ONLY 5 SMEM loads!) + GOLDEN
// =========================================================================
__kernel void k_smem13_u8(
    ulong u_start,
    uint steps_per_thread,
    __global const uchar *g_lut13_u8, // 4*8192 + 4096 = 36864 bytes
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local uchar lut[36864];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 36864; i += lsz) lut[i] = g_lut13_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut;
    const __local uchar *L1 = lut + 8192;
    const __local uchar *L2 = lut + 16384;
    const __local uchar *L3 = lut + 24576;
    const __local uchar *L4 = lut + 32768;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t8 = (uint)(t_rref & 0xFFUL);

    uint xL_lo, xL_hi;
    mix64_no31_ptx((uint)u, (uint)(u >> 32), &xL_lo, &xL_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH_lo, xH_hi;
        mix64_no31_ptx((uint)u_next, (uint)(u_next >> 32), &xH_lo, &xH_hi);

        // 5 chunks: [0..12], [13..25], [26..38] (6b lo + 7b hi), [39..51], [52..63] (12b)
        uint c0 = xH_lo & 0x1FFFU;
        uint c1 = (xH_lo >> 13) & 0x1FFFU;
        uint c2 = (xH_lo >> 26) | ((xH_hi & 0x7FU) << 6);
        uint c3 = (xH_hi >> 7) & 0x1FFFU;
        uint c4 = xH_hi >> 20;

        uint p = (uint)L0[c0] ^ (uint)L1[c1] ^ (uint)L2[c2] ^ (uint)L3[c3] ^ (uint)L4[c4];
        if (((xL_lo ^ p) & 0xFFU) == t8) {
            // Fast 2nd-stage check on bit 8..15 before full 64-bit verify
            ulong xL = ((ulong)xL_hi << 32) | xL_lo;
            ulong xH = ((ulong)xH_hi << 32) | xH_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
        }
        u = u_next;
        xL_lo = xH_lo; xL_hi = xH_hi;
    }
}

// =========================================================================
// V6: 5-chunk 13-bit uint16_t SMEM LUT (72 KiB, 5 loads, 16-bit check!) + GOLDEN
// =========================================================================
__kernel void k_smem13_u16(
    ulong u_start,
    uint steps_per_thread,
    __global const ushort *g_lut13_u16, // 36864 ushorts = 73728 bytes
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local ushort lut[36864];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 36864; i += lsz) lut[i] = g_lut13_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut;
    const __local ushort *L1 = lut + 8192;
    const __local ushort *L2 = lut + 16384;
    const __local ushort *L3 = lut + 24576;
    const __local ushort *L4 = lut + 32768;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t16 = (uint)(t_rref & 0xFFFFUL);

    uint xL_lo, xL_hi;
    mix64_no31_ptx((uint)u, (uint)(u >> 32), &xL_lo, &xL_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH_lo, xH_hi;
        mix64_no31_ptx((uint)u_next, (uint)(u_next >> 32), &xH_lo, &xH_hi);

        uint c0 = xH_lo & 0x1FFFU;
        uint c1 = (xH_lo >> 13) & 0x1FFFU;
        uint c2 = (xH_lo >> 26) | ((xH_hi & 0x7FU) << 6);
        uint c3 = (xH_hi >> 7) & 0x1FFFU;
        uint c4 = xH_hi >> 20;

        uint p = (uint)L0[c0] ^ (uint)L1[c1] ^ (uint)L2[c2] ^ (uint)L3[c3] ^ (uint)L4[c4];
        if (((xL_lo ^ p) & 0xFFFFU) == t16) {
            ulong xL = ((ulong)xL_hi << 32) | xL_lo;
            ulong xH = ((ulong)xH_hi << 32) | xH_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
        }
        u = u_next;
        xL_lo = xH_lo; xL_hi = xH_hi;
    }
}

// =========================================================================
// V7: Q2 Zero-Multiply Round-1 + 20 KiB SMEM 6-chunk 11-bit LUT (16-bit check!)
// =========================================================================
__kernel void k_q2_smem11_u16(
    ulong u_start,
    uint steps_per_thread,
    __global const ushort *g_lut11_u16, // 10240 ushorts = 20 KiB
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local ushort lut[10240];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 10240; i += lsz) lut[i] = g_lut11_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut;
    const __local ushort *L1 = lut + 2048;
    const __local ushort *L2 = lut + 4096;
    const __local ushort *L3 = lut + 5120;
    const __local ushort *L4 = lut + 7168;
    const __local ushort *L5 = lut + 9216;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t16 = (uint)(t_rref & 0xFFFFUL);

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x7FFU] ^ (uint)L1[(xH0_lo >> 11) & 0x7FFU] ^ (uint)L2[xH0_lo >> 22] ^
                  (uint)L3[xH0_hi & 0x7FFU] ^ (uint)L4[(xH0_hi >> 11) & 0x7FFU] ^ (uint)L5[xH0_hi >> 22];
        if (((xL0_lo ^ p0) & 0xFFFFU) == t16) {
            ulong xL = ((ulong)xL0_hi << 32) | xL0_lo;
            ulong xH = ((ulong)xH0_hi << 32) | xH0_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
        }

        uint p1 = (uint)L0[xH1_lo & 0x7FFU] ^ (uint)L1[(xH1_lo >> 11) & 0x7FFU] ^ (uint)L2[xH1_lo >> 22] ^
                  (uint)L3[xH1_hi & 0x7FFU] ^ (uint)L4[(xH1_hi >> 11) & 0x7FFU] ^ (uint)L5[xH1_hi >> 22];
        if (((xL1_lo ^ p1) & 0xFFFFU) == t16) {
            ulong xL = ((ulong)xL1_hi << 32) | xL1_lo;
            ulong xH = ((ulong)xH1_hi << 32) | xH1_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }

        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
    }
}

// =========================================================================
// V8: Q2 Zero-Multiply Round-1 + 36 KiB SMEM 5-chunk 13-bit uint8_t LUT!
// =========================================================================
__kernel void k_q2_smem13_u8(
    ulong u_start,
    uint steps_per_thread,
    __global const uchar *g_lut13_u8,
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local uchar lut[36864];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 36864; i += lsz) lut[i] = g_lut13_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut;
    const __local uchar *L1 = lut + 8192;
    const __local uchar *L2 = lut + 16384;
    const __local uchar *L3 = lut + 24576;
    const __local uchar *L4 = lut + 32768;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t8 = (uint)(t_rref & 0xFFUL);

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x1FFFU] ^ (uint)L1[(xH0_lo >> 13) & 0x1FFFU] ^
                  (uint)L2[(xH0_lo >> 26) | ((xH0_hi & 0x7FU) << 6)] ^
                  (uint)L3[(xH0_hi >> 7) & 0x1FFFU] ^ (uint)L4[xH0_hi >> 20];
        if (((xL0_lo ^ p0) & 0xFFU) == t8) {
            ulong xL = ((ulong)xL0_hi << 32) | xL0_lo;
            ulong xH = ((ulong)xH0_hi << 32) | xH0_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
        }

        uint p1 = (uint)L0[xH1_lo & 0x1FFFU] ^ (uint)L1[(xH1_lo >> 13) & 0x1FFFU] ^
                  (uint)L2[(xH1_lo >> 26) | ((xH1_hi & 0x7FU) << 6)] ^
                  (uint)L3[(xH1_hi >> 7) & 0x1FFFU] ^ (uint)L4[xH1_hi >> 20];
        if (((xL1_lo ^ p1) & 0xFFU) == t8) {
            ulong xL = ((ulong)xL1_hi << 32) | xL1_lo;
            ulong xH = ((ulong)xH1_hi << 32) | xH1_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }

        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
    }
}

// =========================================================================
// V9: Q2 Zero-Multiply Round-1 + 10 KiB SMEM 6-chunk 11-bit uint8_t LUT!
// (Only 10 KiB SMEM -> maximum blocks/SM occupancy + 6 loads + Q2!)
// =========================================================================
__kernel void k_q2_smem11_u8(
    ulong u_start,
    uint steps_per_thread,
    __global const uchar *g_lut11_u8,
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local uchar lut[10240];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 10240; i += lsz) lut[i] = g_lut11_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut;
    const __local uchar *L1 = lut + 2048;
    const __local uchar *L2 = lut + 4096;
    const __local uchar *L3 = lut + 5120;
    const __local uchar *L4 = lut + 7168;
    const __local uchar *L5 = lut + 9216;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t8 = (uint)(t_rref & 0xFFUL);

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x7FFU] ^ (uint)L1[(xH0_lo >> 11) & 0x7FFU] ^ (uint)L2[xH0_lo >> 22] ^
                  (uint)L3[xH0_hi & 0x7FFU] ^ (uint)L4[(xH0_hi >> 11) & 0x7FFU] ^ (uint)L5[xH0_hi >> 22];
        if (((xL0_lo ^ p0) & 0xFFU) == t8) {
            ulong xL = ((ulong)xL0_hi << 32) | xL0_lo;
            ulong xH = ((ulong)xH0_hi << 32) | xH0_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
        }

        uint p1 = (uint)L0[xH1_lo & 0x7FFU] ^ (uint)L1[(xH1_lo >> 11) & 0x7FFU] ^ (uint)L2[xH1_lo >> 22] ^
                  (uint)L3[xH1_hi & 0x7FFU] ^ (uint)L4[(xH1_hi >> 11) & 0x7FFU] ^ (uint)L5[xH1_hi >> 22];
        if (((xL1_lo ^ p1) & 0xFFU) == t8) {
            ulong xL = ((ulong)xL1_hi << 32) | xL1_lo;
            ulong xH = ((ulong)xH1_hi << 32) | xH1_lo;
            if (verify_full_rref(xL, xH, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt);
                if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }

        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
    }
}
