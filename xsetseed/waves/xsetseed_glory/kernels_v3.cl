#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define K_SILVER 0x6A09E667F3BCC909UL
#define K_GOLDEN 0x9E3779B97F4A7C15UL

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
        "  and.b32        d, t1, 2;\n\t"
        "  setp.ne.u32    pr, d, 0;\n\t"
        "  selp.u32       d, 0xC636348E, 0x39C9CB72, pr;\n\t"
        "  add.u32        a1_1, a1_0, d;\n\t"
        "  xor.b32        a1_1, a1_1, 0x80000000;\n\t"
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

inline int verify_full_rref(ulong xL, ulong xH, __constant const ulong *B_rows, ulong t_rref) {
    ulong diff = xL ^ t_rref;
    for (int i = 0; i < 64; ++i) {
        uint bit = popcount(B_rows[i] & xH) & 1U;
        if (((diff >> i) & 1UL) != (ulong)bit) return 0;
    }
    return 1;
}

// V10: Q2 + 20 KiB SMEM 11-bit u16 + single MIN branch (tested with lsz=256, 512, 1024!)
__kernel void k_v10_q2_11_u16(
    ulong u_start, uint steps_per_thread,
    __global const ushort *g_lut11_u16,
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local ushort lut[10240];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 10240; i += lsz) lut[i] = g_lut11_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut, *L1 = lut + 2048, *L2 = lut + 4096;
    const __local ushort *L3 = lut + 5120, *L4 = lut + 7168, *L5 = lut + 9216;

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
        uint p1 = (uint)L0[xH1_lo & 0x7FFU] ^ (uint)L1[(xH1_lo >> 11) & 0x7FFU] ^ (uint)L2[xH1_lo >> 22] ^
                  (uint)L3[xH1_hi & 0x7FFU] ^ (uint)L4[(xH1_hi >> 11) & 0x7FFU] ^ (uint)L5[xH1_hi >> 22];

        uint e0 = (xL0_lo ^ p0 ^ t16) & 0xFFFFU;
        uint e1 = (xL1_lo ^ p1 ^ t16) & 0xFFFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_full_rref(((ulong)xL0_hi << 32) | xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_full_rref(((ulong)xL1_hi << 32) | xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
    }
}

// V11: Q2 + 72 KiB SMEM 5-chunk 13-bit u16 (ONLY 5 LOADS + 16-bit check!) with lsz=512/1024!
__kernel void k_v11_q2_13_u16(
    ulong u_start, uint steps_per_thread,
    __global const ushort *g_lut13_u16,
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local ushort lut[36864];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 36864; i += lsz) lut[i] = g_lut13_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut, *L1 = lut + 8192, *L2 = lut + 16384, *L3 = lut + 24576, *L4 = lut + 32768;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t16 = (uint)(t_rref & 0xFFFFUL);

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x1FFFU] ^ (uint)L1[(xH0_lo >> 13) & 0x1FFFU] ^
                  (uint)L2[(xH0_lo >> 26) | ((xH0_hi & 0x7FU) << 6)] ^
                  (uint)L3[(xH0_hi >> 7) & 0x1FFFU] ^ (uint)L4[xH0_hi >> 20];
        uint p1 = (uint)L0[xH1_lo & 0x1FFFU] ^ (uint)L1[(xH1_lo >> 13) & 0x1FFFU] ^
                  (uint)L2[(xH1_lo >> 26) | ((xH1_hi & 0x7FU) << 6)] ^
                  (uint)L3[(xH1_hi >> 7) & 0x1FFFU] ^ (uint)L4[xH1_hi >> 20];

        uint e0 = (xL0_lo ^ p0 ^ t16) & 0xFFFFU;
        uint e1 = (xL1_lo ^ p1 ^ t16) & 0xFFFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_full_rref(((ulong)xL0_hi << 32) | xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_full_rref(((ulong)xL1_hi << 32) | xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
    }
}

// V12: Q2 + 40 KiB SMEM 6-chunk 11-bit u32 (32-bit check -> ZERO false positives + 32b aligned LDS!)
__kernel void k_v12_q2_11_u32(
    ulong u_start, uint steps_per_thread,
    __global const uint *g_lut11_u32,
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local uint lut[10240];
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 10240; i += lsz) lut[i] = g_lut11_u32[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uint *L0 = lut, *L1 = lut + 2048, *L2 = lut + 4096;
    const __local uint *L3 = lut + 5120, *L4 = lut + 7168, *L5 = lut + 9216;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t32 = (uint)t_rref;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = L0[xH0_lo & 0x7FFU] ^ L1[(xH0_lo >> 11) & 0x7FFU] ^ L2[xH0_lo >> 22] ^
                  L3[xH0_hi & 0x7FFU] ^ L4[(xH0_hi >> 11) & 0x7FFU] ^ L5[xH0_hi >> 22];
        uint p1 = L0[xH1_lo & 0x7FFU] ^ L1[(xH1_lo >> 11) & 0x7FFU] ^ L2[xH1_lo >> 22] ^
                  L3[xH1_hi & 0x7FFU] ^ L4[(xH1_hi >> 11) & 0x7FFU] ^ L5[xH1_hi >> 22];

        uint e0 = xL0_lo ^ p0 ^ t32;
        uint e1 = xL1_lo ^ p1 ^ t32;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_full_rref(((ulong)xL0_hi << 32) | xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_full_rref(((ulong)xL1_hi << 32) | xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
    }
}
