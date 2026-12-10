#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define K_SILVER 0x6A09E667F3BCC909UL
#define K_GOLDEN 0x9E3779B97F4A7C15UL
#define K_MIX1   0xBF58476D1CE4E5B9UL
#define K_MIX2   0x94D049BB133111EBUL

inline ulong mix64_no31_scalar(ulong x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    return (x ^ (x >> 27)) * K_MIX2;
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

inline int verify_from(int start_row, ulong u, ulong xH, __constant const ulong *B_rows, ulong t_rref) {
    ulong xL = mix64_no31_scalar(u);
    ulong diff = xL ^ t_rref;
    for (int i = start_row; i < 64; ++i) {
        uint bit = popcount(B_rows[i] & xH) & 1U;
        if (((diff >> i) & 1UL) != (ulong)bit) return 0;
    }
    return 1;
}

// V11_opt: 5-load 72KiB u16 (13+13+13+13+12), t16 folded into L0, no xL_hi live, shf.r, verify_from(16)
__kernel void k_v11_opt(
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

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x1FFFU] ^ (uint)L1[(xH0_lo >> 13) & 0x1FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 26) & 0x1FFFU] ^
                  (uint)L3[(xH0_hi >> 7) & 0x1FFFU] ^ (uint)L4[xH0_hi >> 20];
        uint p1 = (uint)L0[xH1_lo & 0x1FFFU] ^ (uint)L1[(xH1_lo >> 13) & 0x1FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 26) & 0x1FFFU] ^
                  (uint)L3[(xH1_hi >> 7) & 0x1FFFU] ^ (uint)L4[xH1_hi >> 20];

        uint e0 = (xL0_lo ^ p0) & 0xFFFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_from(16, u, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_from(16, u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V13_shfl: 4-load 96KiB u16 (14+14+13+13 = 54b) + 2 SHFL.IDX (5+5 = 10b), 16-bit check!
__kernel void k_v13_shfl(
    ulong u_start, uint steps_per_thread,
    __global const ushort *g_lut54_u16,
    __constant const uint *g_shfl2, // [64]: 32 entries for bits 54..58, 32 entries for bits 59..63
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local ushort lut[49152]; // 96 KiB
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 49152; i += lsz) lut[i] = g_lut54_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut, *L1 = lut + 16384, *L2 = lut + 32768, *L3 = lut + 40960;
    uint lane = lid & 31U;
    uint S0 = g_shfl2[lane];
    uint S1 = g_shfl2[32U + lane];

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x3FFFU] ^ (uint)L1[(xH0_lo >> 14) & 0x3FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 28) & 0x1FFFU] ^ (uint)L3[(xH0_hi >> 9) & 0x1FFFU] ^
                  shfl_idx(S0, (xH0_hi >> 22) & 31U) ^ shfl_idx(S1, xH0_hi >> 27);
        uint p1 = (uint)L0[xH1_lo & 0x3FFFU] ^ (uint)L1[(xH1_lo >> 14) & 0x3FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 28) & 0x1FFFU] ^ (uint)L3[(xH1_hi >> 9) & 0x1FFFU] ^
                  shfl_idx(S0, (xH1_hi >> 22) & 31U) ^ shfl_idx(S1, xH1_hi >> 27);

        uint e0 = (xL0_lo ^ p0) & 0xFFFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_from(16, u, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_from(16, u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V13_alu: 4-load 96KiB u16 (14+14+13+13 = 54b) + 10-bit pure ALU (ZERO SHFL, runs on idle INT32 pipe!)
__kernel void k_v13_alu(
    ulong u_start, uint steps_per_thread,
    __global const ushort *g_lut54_u16,
    __constant const uint *col16, // [10]: 16-bit columns for bits 54..63
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local ushort lut[49152]; // 96 KiB
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 49152; i += lsz) lut[i] = g_lut54_u16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local ushort *L0 = lut, *L1 = lut + 16384, *L2 = lut + 32768, *L3 = lut + 40960;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x3FFFU] ^ (uint)L1[(xH0_lo >> 14) & 0x3FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 28) & 0x1FFFU] ^ (uint)L3[(xH0_hi >> 9) & 0x1FFFU];
        uint p1 = (uint)L0[xH1_lo & 0x3FFFU] ^ (uint)L1[(xH1_lo >> 14) & 0x3FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 28) & 0x1FFFU] ^ (uint)L3[(xH1_hi >> 9) & 0x1FFFU];

        #pragma unroll
        for (int b = 0; b < 10; ++b) {
            uint c = col16[b];
            if (xH0_hi & (1U << (22 + b))) p0 ^= c;
            if (xH1_hi & (1U << (22 + b))) p1 ^= c;
        }

        uint e0 = (xL0_lo ^ p0) & 0xFFFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_from(16, u, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_from(16, u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V14_u8_alu: 4-load 96KiB u8 (15+15+14+14 = 58b) + ONLY 6 ALU bits, 8-bit filter + verify_from(8)!
__kernel void k_v14_u8_alu(
    ulong u_start, uint steps_per_thread,
    __global const uchar *g_lut58_u8,
    __constant const uint *col8_6, // [6]: 8-bit columns for bits 58..63
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local uchar lut[98304]; // 96 KiB
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 98304; i += lsz) lut[i] = g_lut58_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut, *L1 = lut + 32768, *L2 = lut + 65536, *L3 = lut + 81920;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x7FFFU] ^ (uint)L1[(xH0_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 30) & 0x3FFFU] ^ (uint)L3[(xH0_hi >> 12) & 0x3FFFU];
        uint p1 = (uint)L0[xH1_lo & 0x7FFFU] ^ (uint)L1[(xH1_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 30) & 0x3FFFU] ^ (uint)L3[(xH1_hi >> 12) & 0x3FFFU];

        #pragma unroll
        for (int b = 0; b < 6; ++b) {
            uint c = col8_6[b];
            if (xH0_hi & (1U << (26 + b))) p0 ^= c;
            if (xH1_hi & (1U << (26 + b))) p1 ^= c;
        }

        uint e0 = (xL0_lo ^ p0) & 0xFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_from(8, u, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_from(8, u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V15_3load_alu: ONLY 3 SMEM LOADS (96KiB u8: 15+15+15 = 45b) + 19 ALU bits!
__kernel void k_v15_3load_alu(
    ulong u_start, uint steps_per_thread,
    __global const uchar *g_lut45_u8,
    __constant const uint *col8_19, // [19]: 8-bit columns for bits 45..63
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local uchar lut[98304]; // 96 KiB
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 98304; i += lsz) lut[i] = g_lut45_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut, *L1 = lut + 32768, *L2 = lut + 65536;

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x7FFFU] ^ (uint)L1[(xH0_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 30) & 0x7FFFU];
        uint p1 = (uint)L0[xH1_lo & 0x7FFFU] ^ (uint)L1[(xH1_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 30) & 0x7FFFU];

        #pragma unroll
        for (int b = 0; b < 19; ++b) {
            uint c = col8_19[b];
            if (xH0_hi & (1U << (13 + b))) p0 ^= c;
            if (xH1_hi & (1U << (13 + b))) p1 ^= c;
        }

        uint e0 = (xL0_lo ^ p0) & 0xFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_from(8, u, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_from(8, u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V15b_3load_shfl: ONLY 3 SMEM LOADS (45b) + 3 SHFL.IDX (15b) + 4 ALU bits!
__kernel void k_v15_3load_shfl(
    ulong u_start, uint steps_per_thread,
    __global const uchar *g_lut45_u8,
    __constant const uint *g_shfl3, // [96]: 3x32 entries for bits 45..59
    __constant const uint *col8_4,  // [4]: 8-bit columns for bits 60..63
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local uchar lut[98304]; // 96 KiB
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 98304; i += lsz) lut[i] = g_lut45_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut, *L1 = lut + 32768, *L2 = lut + 65536;
    uint lane = lid & 31U;
    uint S0 = g_shfl3[lane], S1 = g_shfl3[32U + lane], S2 = g_shfl3[64U + lane];

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x7FFFU] ^ (uint)L1[(xH0_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 30) & 0x7FFFU] ^
                  shfl_idx(S0, (xH0_hi >> 13) & 31U) ^ shfl_idx(S1, (xH0_hi >> 18) & 31U) ^ shfl_idx(S2, (xH0_hi >> 23) & 31U);
        uint p1 = (uint)L0[xH1_lo & 0x7FFFU] ^ (uint)L1[(xH1_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 30) & 0x7FFFU] ^
                  shfl_idx(S0, (xH1_hi >> 13) & 31U) ^ shfl_idx(S1, (xH1_hi >> 18) & 31U) ^ shfl_idx(S2, (xH1_hi >> 23) & 31U);

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint c = col8_4[b];
            if (xH0_hi & (1U << (28 + b))) p0 ^= c;
            if (xH1_hi & (1U << (28 + b))) p1 ^= c;
        }

        uint e0 = (xL0_lo ^ p0) & 0xFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_from(8, u, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_from(8, u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V16_pure_shfl: ZERO SMEM! 13 SHFL.IDX (32-bit filter, 100% occupancy, ZERO bank conflicts!)
__kernel void k_v16_pure_shfl(
    ulong u_start, uint steps_per_thread,
    __constant const uint *g_shfl13, // [13 * 32]
    __constant const ulong *B_rows, ulong t_rref,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    uint lane = get_local_id(0) & 31U;
    uint T0  = g_shfl13[0*32 + lane],  T1  = g_shfl13[1*32 + lane],  T2  = g_shfl13[2*32 + lane];
    uint T3  = g_shfl13[3*32 + lane],  T4  = g_shfl13[4*32 + lane],  T5  = g_shfl13[5*32 + lane];
    uint T6  = g_shfl13[6*32 + lane],  T7  = g_shfl13[7*32 + lane],  T8  = g_shfl13[8*32 + lane];
    uint T9  = g_shfl13[9*32 + lane],  T10 = g_shfl13[10*32 + lane], T11 = g_shfl13[11*32 + lane];
    uint T12 = g_shfl13[12*32 + lane];

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = shfl_idx(T0, xH0_lo & 31U) ^ shfl_idx(T1, (xH0_lo >> 5) & 31U) ^
                  shfl_idx(T2, (xH0_lo >> 10) & 31U) ^ shfl_idx(T3, (xH0_lo >> 15) & 31U) ^
                  shfl_idx(T4, (xH0_lo >> 20) & 31U) ^ shfl_idx(T5, (xH0_lo >> 25) & 31U) ^
                  shfl_idx(T6, shf_r(xH0_lo, xH0_hi, 30) & 31U) ^
                  shfl_idx(T7, (xH0_hi >> 3) & 31U) ^ shfl_idx(T8, (xH0_hi >> 8) & 31U) ^
                  shfl_idx(T9, (xH0_hi >> 13) & 31U) ^ shfl_idx(T10, (xH0_hi >> 18) & 31U) ^
                  shfl_idx(T11, (xH0_hi >> 23) & 31U) ^ shfl_idx(T12, xH0_hi >> 28);

        uint p1 = shfl_idx(T0, xH1_lo & 31U) ^ shfl_idx(T1, (xH1_lo >> 5) & 31U) ^
                  shfl_idx(T2, (xH1_lo >> 10) & 31U) ^ shfl_idx(T3, (xH1_lo >> 15) & 31U) ^
                  shfl_idx(T4, (xH1_lo >> 20) & 31U) ^ shfl_idx(T5, (xH1_lo >> 25) & 31U) ^
                  shfl_idx(T6, shf_r(xH1_lo, xH1_hi, 30) & 31U) ^
                  shfl_idx(T7, (xH1_hi >> 3) & 31U) ^ shfl_idx(T8, (xH1_hi >> 8) & 31U) ^
                  shfl_idx(T9, (xH1_hi >> 13) & 31U) ^ shfl_idx(T10, (xH1_hi >> 18) & 31U) ^
                  shfl_idx(T11, (xH1_hi >> 23) & 31U) ^ shfl_idx(T12, xH1_hi >> 28);

        uint e0 = xL0_lo ^ p0;
        uint e1 = xL1_lo ^ p1;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_from(32, u, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_from(32, u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}
