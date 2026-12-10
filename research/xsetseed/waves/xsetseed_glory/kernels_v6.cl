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

// Note: shfl.sync.idx.b32 masks lane index mod 32 in hardware!
inline uint shfl_idx(uint val, uint lane) {
    uint r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(val), "r"(lane));
    return r;
}

inline void mix64_no31_q1_ptx(uint s_lo, uint s_hi, uint *ol, uint *oh) {
    uint rl, rh;
    asm(
        "{\n\t"
        "  .reg .u32 t0, t1, a0, a1, y0, y1;\n\t"
        "  .reg .u64 p;\n\t"
        "  shf.r.wrap.b32 t0, %2, %3, 30;\n\t"
        "  shr.u32        t1, %3, 30;\n\t"
        "  xor.b32        t0, t0, %2;\n\t"
        "  xor.b32        t1, t1, %3;\n\t"
        "  mul.wide.u32   p, t0, 0x1CE4E5B9;\n\t"
        "  mov.b64        {a0, a1}, p;\n\t"
        "  mad.lo.u32     a1, t1, 0x1CE4E5B9, a1;\n\t"
        "  mad.lo.u32     a1, t0, 0xBF58476D, a1;\n\t"
        "  shf.r.wrap.b32 y0, a0, a1, 27;\n\t"
        "  shr.u32        y1, a1, 27;\n\t"
        "  xor.b32        y0, y0, a0;\n\t"
        "  xor.b32        y1, y1, a1;\n\t"
        "  mul.wide.u32   p, y0, 0x133111EB;\n\t"
        "  mov.b64        {%0, %1}, p;\n\t"
        "  mad.lo.u32     %1, y1, 0x133111EB, %1;\n\t"
        "  mad.lo.u32     %1, y0, 0x94D049BB, %1;\n\t"
        "}\n\t"
        : "=r"(rl), "=r"(rh) : "r"(s_lo), "r"(s_hi)
    );
    *ol = rl; *oh = rh;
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

// V20_opt: Q2 + 4-load 96KiB u8 + 1 SHFL (no &31!) + 1 sign-bit ALU
__kernel void k_v20_opt(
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

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x7FFFU] ^ (uint)L1[(xH0_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 30) & 0x3FFFU] ^ (uint)L3[(xH0_hi >> 12) & 0x3FFFU] ^
                  shfl_idx(S0, xH0_hi >> 26) ^ (((uint)((int)xH0_hi >> 31)) & col63);
        uint p1 = (uint)L0[xH1_lo & 0x7FFFU] ^ (uint)L1[(xH1_lo >> 15) & 0x7FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 30) & 0x3FFFU] ^ (uint)L3[(xH1_hi >> 12) & 0x3FFFU] ^
                  shfl_idx(S0, xH1_hi >> 26) ^ (((uint)((int)xH1_hi >> 31)) & col63);

        uint e0 = (xL0_lo ^ p0) & 0xFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_fast(8, u, xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_fast(8, u + 0x8000000000000000UL, xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}

// V20_pipe: Software-pipelined Q2 + 4-load 96KiB u8 + 1 SHFL + 1 bit!
// Computes next-step mix64_no31_q2 WHILE current-step 4 LDS + SHFL are in flight!
__kernel void k_v20_pipe(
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

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    ulong u1 = u + K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
    mix64_no31_q2_ptx((uint)u,  (uint)(u  >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);
    mix64_no31_q2_ptx((uint)u1, (uint)(u1 >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        // Issue all 8 LDS + 2 SHFL for current (xH0, xH1) FIRST
        uint a0 = (uint)L0[xH0_lo & 0x7FFFU];
        uint b0 = (uint)L1[(xH0_lo >> 15) & 0x7FFFU];
        uint c0 = (uint)L2[shf_r(xH0_lo, xH0_hi, 30) & 0x3FFFU];
        uint d0 = (uint)L3[(xH0_hi >> 12) & 0x3FFFU];
        uint s0 = shfl_idx(S0, xH0_hi >> 26) ^ (((uint)((int)xH0_hi >> 31)) & col63);

        uint a1 = (uint)L0[xH1_lo & 0x7FFFU];
        uint b1 = (uint)L1[(xH1_lo >> 15) & 0x7FFFU];
        uint c1 = (uint)L2[shf_r(xH1_lo, xH1_hi, 30) & 0x3FFFU];
        uint d1 = (uint)L3[(xH1_hi >> 12) & 0x3FFFU];
        uint s1 = shfl_idx(S0, xH1_hi >> 26) ^ (((uint)((int)xH1_hi >> 31)) & col63);

        // Compute NEXT step's mix64 WHILE those 8 LDS are returning!
        ulong u2 = u1 + K_GOLDEN;
        uint nH0_lo, nH0_hi, nH1_lo, nH1_hi;
        mix64_no31_q2_ptx((uint)u2, (uint)(u2 >> 32), &nH0_lo, &nH0_hi, &nH1_lo, &nH1_hi);

        uint e0 = (xL0_lo ^ a0 ^ b0 ^ c0 ^ d0 ^ s0) & 0xFFU;
        uint e1 = (xL1_lo ^ a1 ^ b1 ^ c1 ^ d1 ^ s1) & 0xFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_fast(8, u, xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_fast(8, u + 0x8000000000000000UL, xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u1; u1 = u2;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
        xH0_lo = nH0_lo; xH0_hi = nH0_hi; xH1_lo = nH1_lo; xH1_hi = nH1_hi;
    }
}

// V18_opt: Q1 + 4-load 96KiB u16 + 2 SHFL (no &31!), 16-bit check!
__kernel void k_v18_opt(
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

    uint xL_lo, xL_hi;
    mix64_no31_q1_ptx((uint)u, (uint)(u >> 32), &xL_lo, &xL_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH_lo, xH_hi;
        mix64_no31_q1_ptx((uint)u_next, (uint)(u_next >> 32), &xH_lo, &xH_hi);

        uint p = (uint)L0[xH_lo & 0x3FFFU] ^ (uint)L1[(xH_lo >> 14) & 0x3FFFU] ^
                 (uint)L2[shf_r(xH_lo, xH_hi, 28) & 0x1FFFU] ^ (uint)L3[(xH_hi >> 9) & 0x1FFFU] ^
                 shfl_idx(S0, xH_hi >> 22) ^ shfl_idx(S1, xH_hi >> 27);

        if (((xL_lo ^ p) & 0xFFFFU) == 0U) {
            if (verify_fast(16, u, xL_lo, ((ulong)xH_hi << 32) | xH_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
        }
        u = u_next;
        xL_lo = xH_lo;
    }
}

// V18_pipe: Software-pipelined Q1 + 4-load 96KiB u16 + 2 SHFL!
__kernel void k_v18_pipe(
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
    ulong u1 = u + K_GOLDEN;

    uint xL_lo, xL_hi, xH_lo, xH_hi;
    mix64_no31_q1_ptx((uint)u,  (uint)(u  >> 32), &xL_lo, &xL_hi);
    mix64_no31_q1_ptx((uint)u1, (uint)(u1 >> 32), &xH_lo, &xH_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        uint a = (uint)L0[xH_lo & 0x3FFFU];
        uint b = (uint)L1[(xH_lo >> 14) & 0x3FFFU];
        uint c = (uint)L2[shf_r(xH_lo, xH_hi, 28) & 0x1FFFU];
        uint d = (uint)L3[(xH_hi >> 9) & 0x1FFFU];
        uint s = shfl_idx(S0, xH_hi >> 22) ^ shfl_idx(S1, xH_hi >> 27);

        ulong u2 = u1 + K_GOLDEN;
        uint nH_lo, nH_hi;
        mix64_no31_q1_ptx((uint)u2, (uint)(u2 >> 32), &nH_lo, &nH_hi);

        if (((xL_lo ^ a ^ b ^ c ^ d ^ s) & 0xFFFFU) == 0U) {
            if (verify_fast(16, u, xL_lo, ((ulong)xH_hi << 32) | xH_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
        }
        u = u1; u1 = u2;
        xL_lo = xH_lo;
        xH_lo = nH_lo; xH_hi = nH_hi;
    }
}

// V24_q2_16b_pipe: Software-pipelined Q2 + 4-load 96KiB u16 + 2 SHFL (ZERO verify overhead!)
__kernel void k_v24_q2_16b_pipe(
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
    ulong u1 = u + K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
    mix64_no31_q2_ptx((uint)u,  (uint)(u  >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);
    mix64_no31_q2_ptx((uint)u1, (uint)(u1 >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        uint a0 = (uint)L0[xH0_lo & 0x3FFFU];
        uint b0 = (uint)L1[(xH0_lo >> 14) & 0x3FFFU];
        uint c0 = (uint)L2[shf_r(xH0_lo, xH0_hi, 28) & 0x1FFFU];
        uint d0 = (uint)L3[(xH0_hi >> 9) & 0x1FFFU];
        uint s0 = shfl_idx(S0, xH0_hi >> 22) ^ shfl_idx(S1, xH0_hi >> 27);

        uint a1 = (uint)L0[xH1_lo & 0x3FFFU];
        uint b1 = (uint)L1[(xH1_lo >> 14) & 0x3FFFU];
        uint c1 = (uint)L2[shf_r(xH1_lo, xH1_hi, 28) & 0x1FFFU];
        uint d1 = (uint)L3[(xH1_hi >> 9) & 0x1FFFU];
        uint s1 = shfl_idx(S0, xH1_hi >> 22) ^ shfl_idx(S1, xH1_hi >> 27);

        ulong u2 = u1 + K_GOLDEN;
        uint nH0_lo, nH0_hi, nH1_lo, nH1_hi;
        mix64_no31_q2_ptx((uint)u2, (uint)(u2 >> 32), &nH0_lo, &nH0_hi, &nH1_lo, &nH1_hi);

        uint e0 = (xL0_lo ^ a0 ^ b0 ^ c0 ^ d0 ^ s0) & 0xFFFFU;
        uint e1 = (xL1_lo ^ a1 ^ b1 ^ c1 ^ d1 ^ s1) & 0xFFFFU;
        if (min(e0, e1) == 0U) {
            if (e0 == 0U && verify_fast(16, u, xL0_lo, ((ulong)xH0_hi << 32) | xH0_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
            }
            if (e1 == 0U && verify_fast(16, u + 0x8000000000000000UL, xL1_lo, ((ulong)xH1_hi << 32) | xH1_lo, B_rows, t_rref)) {
                uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
            }
        }
        u = u1; u1 = u2;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
        xH0_lo = nH0_lo; xH0_hi = nH0_hi; xH1_lo = nH1_lo; xH1_hi = nH1_hi;
    }
}

// V25_q2_16b_opt: Non-pipelined Q2 + 4-load 96KiB u16 + 2 SHFL (no &31!) at lsz=1024
__kernel void k_v25_q2_16b_opt(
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
    mix64_no31_q2_ptx((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_ptx((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint p0 = (uint)L0[xH0_lo & 0x3FFFU] ^ (uint)L1[(xH0_lo >> 14) & 0x3FFFU] ^
                  (uint)L2[shf_r(xH0_lo, xH0_hi, 28) & 0x1FFFU] ^ (uint)L3[(xH0_hi >> 9) & 0x1FFFU] ^
                  shfl_idx(S0, xH0_hi >> 22) ^ shfl_idx(S1, xH0_hi >> 27);
        uint p1 = (uint)L0[xH1_lo & 0x3FFFU] ^ (uint)L1[(xH1_lo >> 14) & 0x3FFFU] ^
                  (uint)L2[shf_r(xH1_lo, xH1_hi, 28) & 0x1FFFU] ^ (uint)L3[(xH1_hi >> 9) & 0x1FFFU] ^
                  shfl_idx(S0, xH1_hi >> 22) ^ shfl_idx(S1, xH1_hi >> 27);

        uint e0 = (xL0_lo ^ p0) & 0xFFFFU;
        uint e1 = (xL1_lo ^ p1) & 0xFFFFU;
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
