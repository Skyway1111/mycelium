#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define K_SILVER 0x6A09E667F3BCC909UL
#define K_GOLDEN 0x9E3779B97F4A7C15UL
#define K_MIX1   0xBF58476D1CE4E5B9UL
#define K_MIX2   0x94D049BB133111EBUL

inline ulong sm64_full(ulong x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    x = (x ^ (x >> 27)) * K_MIX2;
    return x ^ (x >> 31);
}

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

inline uint popc32(uint x) {
    uint r;
    asm("popc.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

// Q2 Zero-Multiply Round-1: evaluates mix64_no31(u) and mix64_no31(u + 2^63)
// with +0x80000000 folded into selp constants (zero multiplies for sibling 1's Round 1!).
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

// 100% rank-general full verification against folded [ML_rows | MH_rows] * {xL, xH} == target
inline int verify_general(
    ulong u, ulong xH,
    __constant const ulong *ML_rows,
    __constant const ulong *MH_rows,
    ulong target
) {
    ulong xL = mix64_no31_scalar(u);
    for (int i = 0; i < 64; ++i) {
        uint parity = (popcount(ML_rows[i] & xL) + popcount(MH_rows[i] & xH)) & 1U;
        if (parity != (uint)((target >> i) & 1UL)) return 0;
    }
    return 1;
}


// V0_naive: textbook reference (2x splitMix64 + 128-bit loop over mat_rows in global memory)
__kernel void k_v0_naive(
    ulong s_start, uint steps_per_thread,
    __global const ulong *mat_rows, ulong target,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    ulong gid = get_global_id(0);
    ulong s = s_start + gid * (ulong)steps_per_thread;
    for (uint k = 0; k < steps_per_thread; ++k, ++s) {
        ulong u = s ^ K_SILVER;
        ulong lo = sm64_full(u);
        ulong hi = sm64_full(u + K_GOLDEN);
        ulong acc = 0UL;
        for (int i = 0; i < 64; ++i) {
            if ((lo >> (63 - i)) & 1UL) acc ^= mat_rows[i];
            if ((hi >> (63 - i)) & 1UL) acc ^= mat_rows[64 + i];
        }
        if (acc == target) {
            uint idx = atomic_inc(out_cnt);
            if (idx < 64) out_seeds[idx] = s;
        }
    }
}

// V0 Baseline: exact problem specification (2x splitMix64 + ctz-iterated 128-row GF(2) matmul)
__kernel void k_v0_baseline(
    ulong s_start, uint steps_per_thread,
    __constant const ulong *mat_rows, ulong target,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    ulong gid = get_global_id(0);
    ulong s = s_start + gid * (ulong)steps_per_thread;
    for (uint k = 0; k < steps_per_thread; ++k, ++s) {
        ulong u = s ^ K_SILVER;
        ulong lo = sm64_full(u);
        ulong hi = sm64_full(u + K_GOLDEN);
        ulong acc = 0UL;
        ulong m = lo;
        while (m) {
            uint b = ctz(m);
            acc ^= mat_rows[63U - b];
            m &= m - 1UL;
        }
        m = hi;
        while (m) {
            uint b = ctz(m);
            acc ^= mat_rows[127U - b];
            m &= m - 1UL;
        }
        if (acc == target) {
            uint idx = atomic_inc(out_cnt);
            if (idx < 64) out_seeds[idx] = s;
        }
    }
}

// Fast path for rank(A_16) == 16 (and general path when d > 0 via mask_piv + extra_bits/cols!)
// For full-rank M'_L (28.9%): d == 0, mask_piv == 0xFFFF -> zero extra ops!
// For singular M'_L (rank 63: 57.8%, rank 62: 12.8%): d = 1 or 2 -> 1 or 2 tiny bit-XORs!
__kernel void k_glory_q2_u16_general(
    ulong u_start, uint steps_per_thread,
    __global const ushort *g_lut54_u16,
    __constant const uint *g_shfl2,
    uint mask_piv,
    uint num_extra,
    __constant const uint *extra_shift,
    __constant const uint *extra_col,
    __constant const ulong *ML_rows,
    __constant const ulong *MH_rows,
    ulong target,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local ushort lut[49152]; // 96 KiB SMEM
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

    if (num_extra == 0U) {
        // Zero-overhead full-rank A_16 hot loop
        for (uint k = 0; k < steps_per_thread; ++k) {
            ulong u_next = u + K_GOLDEN;
            uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
            mix64_no31_q2_fast((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

            uint p0 = lop3_xor3((uint)L0[xH0_lo & 0x3FFFU], (uint)L1[(xH0_lo >> 14) & 0x3FFFU],
                                (uint)L2[shf_r(xH0_lo, xH0_hi, 28) & 0x1FFFU]);
            uint q0 = lop3_xor3((uint)L3[(xH0_hi >> 9) & 0x1FFFU],
                                shfl_idx(S0, xH0_hi >> 22), shfl_idx(S1, xH0_hi >> 27));
            uint e0 = lop3_xor3(p0, q0, xL0_lo) & 0xFFFFU;

            uint p1 = lop3_xor3((uint)L0[xH1_lo & 0x3FFFU], (uint)L1[(xH1_lo >> 14) & 0x3FFFU],
                                (uint)L2[shf_r(xH1_lo, xH1_hi, 28) & 0x1FFFU]);
            uint q1 = lop3_xor3((uint)L3[(xH1_hi >> 9) & 0x1FFFU],
                                shfl_idx(S0, xH1_hi >> 22), shfl_idx(S1, xH1_hi >> 27));
            uint e1 = lop3_xor3(p1, q1, xL1_lo) & 0xFFFFU;

            if (min(e0, e1) == 0U) {
                if (e0 == 0U && verify_general(u, ((ulong)xH0_hi << 32) | xH0_lo, ML_rows, MH_rows, target)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
                }
                if (e1 == 0U && verify_general(u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, ML_rows, MH_rows, target)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
                }
            }
            u = u_next;
            xL0_lo = xH0_lo; xL1_lo = xH1_lo;
        }
    } else {
        // Rank-deficient A_16 path (handles rank(M'_L) = 63, 62, ... down to 0 with exact 16-bit filter!)
        uint sh0 = extra_shift[0], c0 = extra_col[0];
        uint sh1 = (num_extra > 1U) ? extra_shift[1] : 0U, c1 = (num_extra > 1U) ? extra_col[1] : 0U;
        for (uint k = 0; k < steps_per_thread; ++k) {
            ulong u_next = u + K_GOLDEN;
            uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
            mix64_no31_q2_fast((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

            uint p0 = lop3_xor3((uint)L0[xH0_lo & 0x3FFFU], (uint)L1[(xH0_lo >> 14) & 0x3FFFU],
                                (uint)L2[shf_r(xH0_lo, xH0_hi, 28) & 0x1FFFU]);
            uint q0 = lop3_xor3((uint)L3[(xH0_hi >> 9) & 0x1FFFU],
                                shfl_idx(S0, xH0_hi >> 22), shfl_idx(S1, xH0_hi >> 27));
            uint a0 = (xL0_lo & mask_piv) ^ ((-(uint)((xL0_lo >> sh0) & 1U)) & c0) ^ ((-(uint)((xL0_lo >> sh1) & 1U)) & c1);
            for (uint j = 2U; j < num_extra; ++j)
                if ((xL0_lo >> extra_shift[j]) & 1U) a0 ^= extra_col[j];
            uint e0 = lop3_xor3(p0, q0, a0) & 0xFFFFU;

            uint p1 = lop3_xor3((uint)L0[xH1_lo & 0x3FFFU], (uint)L1[(xH1_lo >> 14) & 0x3FFFU],
                                (uint)L2[shf_r(xH1_lo, xH1_hi, 28) & 0x1FFFU]);
            uint q1 = lop3_xor3((uint)L3[(xH1_hi >> 9) & 0x1FFFU],
                                shfl_idx(S0, xH1_hi >> 22), shfl_idx(S1, xH1_hi >> 27));
            uint a1 = (xL1_lo & mask_piv) ^ ((-(uint)((xL1_lo >> sh0) & 1U)) & c0) ^ ((-(uint)((xL1_lo >> sh1) & 1U)) & c1);
            for (uint j = 2U; j < num_extra; ++j)
                if ((xL1_lo >> extra_shift[j]) & 1U) a1 ^= extra_col[j];
            uint e1 = lop3_xor3(p1, q1, a1) & 0xFFFFU;

            if (min(e0, e1) == 0U) {
                if (e0 == 0U && verify_general(u, ((ulong)xH0_hi << 32) | xH0_lo, ML_rows, MH_rows, target)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
                }
                if (e1 == 0U && verify_general(u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, ML_rows, MH_rows, target)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
                }
            }
            u = u_next;
            xL0_lo = xH0_lo; xL1_lo = xH1_lo;
        }
    }
}

// V28_u8: Q2 + 96 KiB 4-load u8 (15+15+14+14 = 58b) + 1 SHFL (5b) + 1 sign-bit LOP3 (0x78) + inline Row-8 check!
__kernel void k_glory_q2_u8(
    ulong u_start, uint steps_per_thread,
    __global const uchar *g_lut58_u8,
    __constant const uint *g_shfl1,
    uint col63,
    ulong B8_row, uint t8_bit,
    __constant const ulong *ML_rows,
    __constant const ulong *MH_rows,
    ulong target,
    __global ulong *out_seeds, __global volatile uint *out_cnt
) {
    __local uchar lut[98304]; // 96 KiB SMEM
    uint lid = get_local_id(0), lsz = get_local_size(0);
    for (uint i = lid; i < 98304; i += lsz) lut[i] = g_lut58_u8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local uchar *L0 = lut, *L1 = lut + 32768, *L2 = lut + 65536, *L3 = lut + 81920;
    uint S0 = g_shfl1[lid & 31U];
    uint B8_lo = (uint)B8_row, B8_hi = (uint)(B8_row >> 32);

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi;
    mix64_no31_q2_fast((uint)u, (uint)(u >> 32), &xL0_lo, &xL0_hi, &xL1_lo, &xL1_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi;
        mix64_no31_q2_fast((uint)u_next, (uint)(u_next >> 32), &xH0_lo, &xH0_hi, &xH1_lo, &xH1_hi);

        uint s0 = shfl_idx(S0, xH0_hi >> 26);
        uint b0 = (uint)((int)xH0_hi >> 31);
        asm("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(s0) : "r"(b0), "r"(col63));
        uint p0 = lop3_xor3((uint)L0[xH0_lo & 0x7FFFU], (uint)L1[(xH0_lo >> 15) & 0x7FFFU],
                            (uint)L2[shf_r(xH0_lo, xH0_hi, 30) & 0x3FFFU]);
        uint q0 = lop3_xor3((uint)L3[(xH0_hi >> 12) & 0x3FFFU], s0, xL0_lo);
        uint e0; asm("lop3.b32 %0, %1, %2, 0xFF, 0x28;" : "=r"(e0) : "r"(p0), "r"(q0));

        uint s1 = shfl_idx(S0, xH1_hi >> 26);
        uint b1 = (uint)((int)xH1_hi >> 31);
        asm("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(s1) : "r"(b1), "r"(col63));
        uint p1 = lop3_xor3((uint)L0[xH1_lo & 0x7FFFU], (uint)L1[(xH1_lo >> 15) & 0x7FFFU],
                            (uint)L2[shf_r(xH1_lo, xH1_hi, 30) & 0x3FFFU]);
        uint q1 = lop3_xor3((uint)L3[(xH1_hi >> 12) & 0x3FFFU], s1, xL1_lo);
        uint e1; asm("lop3.b32 %0, %1, %2, 0xFF, 0x28;" : "=r"(e1) : "r"(p1), "r"(q1));

        if (min(e0, e1) == 0U) {
            if (e0 == 0U) {
                uint r8 = (popc32(xH0_lo & B8_lo) ^ popc32(xH0_hi & B8_hi) ^ (xL0_lo >> 8) ^ t8_bit) & 1U;
                if (r8 == 0U && verify_general(u, ((ulong)xH0_hi << 32) | xH0_lo, ML_rows, MH_rows, target)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = u ^ K_SILVER;
                }
            }
            if (e1 == 0U) {
                uint r8 = (popc32(xH1_lo & B8_lo) ^ popc32(xH1_hi & B8_hi) ^ (xL1_lo >> 8) ^ t8_bit) & 1U;
                if (r8 == 0U && verify_general(u + 0x8000000000000000UL, ((ulong)xH1_hi << 32) | xH1_lo, ML_rows, MH_rows, target)) {
                    uint idx = atomic_inc(out_cnt); if (idx < 64) out_seeds[idx] = (u + 0x8000000000000000UL) ^ K_SILVER;
                }
            }
        }
        u = u_next;
        xL0_lo = xH0_lo; xL1_lo = xH1_lo;
    }
}
