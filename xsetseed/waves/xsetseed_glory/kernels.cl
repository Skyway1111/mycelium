#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define K_MIX1   0xBF58476D1CE4E5B9UL
#define K_MIX2   0x94D049BB133111EBUL
#define K_SILVER 0x6A09E667F3BCC909UL
#define K_GOLDEN 0x9E3779B97F4A7C15UL

#define M1_LO 0x1CE4E5B9U
#define M1_HI 0xBF58476DU
#define M2_LO 0x133111EBU
#define M2_HI 0x94D049BBU
#define G_LO  0x7F4A7C15U
#define G_HI  0x9E3779B9U

inline ulong splitMix64_ref(ulong x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    x = (x ^ (x >> 27)) * K_MIX2;
    return x ^ (x >> 31);
}

// 14-op PTX splitMix64 WITHOUT final x^(x>>31) (folded into matrix M!)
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

// Second half of mix64_no31 given (a0, a1) = ((u^(u>>30)) * K_MIX1)
inline void mix64_stage2_ptx(uint a0, uint a1, uint *out_lo, uint *out_hi) {
    uint o0, o1;
    asm(
        "{\n\t"
        "  .reg .u32 t0, t1;\n\t"
        "  .reg .u64 p;\n\t"
        "  shf.r.wrap.b32 t0, %2, %3, 27;\n\t"
        "  shr.u32        t1, %3, 27;\n\t"
        "  xor.b32        t0, t0, %2;\n\t"
        "  xor.b32        t1, t1, %3;\n\t"
        "  mul.wide.u32   p, t0, 0x133111EB;\n\t"
        "  mov.b64        {%0, %1}, p;\n\t"
        "  mad.lo.u32     %1, t1, 0x133111EB, %1;\n\t"
        "  mad.lo.u32     %1, t0, 0x94D049BB, %1;\n\t"
        "}\n\t"
        : "=r"(o0), "=r"(o1)
        : "r"(a0), "r"(a1)
    );
    *out_lo = o0;
    *out_hi = o1;
}

// Exact full 64-bit RREF verification: xL ^ (B * xH) == t_rref
inline int verify_full_rref(ulong xL, ulong xH, __constant const ulong *B_rows, ulong t_rref) {
    ulong diff = xL ^ t_rref;
    for (int i = 0; i < 64; ++i) {
        uint bit = popcount(B_rows[i] & xH) & 1U;
        if (((diff >> i) & 1UL) != (ulong)bit) return 0;
    }
    return 1;
}

// =========================================================================
// V0: BASELINE (Exact reference xSetSeed + 128-row matrix multiply)
// =========================================================================
__kernel void k_baseline(
    ulong seed_start,
    uint steps_per_thread,
    __constant const ulong *mat_rows, // 128 rows (row 0 = MSB of lo, row 64 = MSB of hi)
    ulong target,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    ulong gid = get_global_id(0);
    ulong s0 = seed_start + gid * (ulong)steps_per_thread;
    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong s = s0 + k;
        ulong u = s ^ K_SILVER;
        ulong lo = splitMix64_ref(u);
        ulong hi = splitMix64_ref(u + K_GOLDEN);
        ulong acc = 0UL;
        // Branchless or bit-iterated 128-row matrix multiply (optimized baseline using ctz!)
        ulong m = lo;
        while (m) {
            uint tz = ctz(m);
            acc ^= mat_rows[63 - tz];
            m &= m - 1UL;
        }
        m = hi;
        while (m) {
            uint tz = ctz(m);
            acc ^= mat_rows[127 - tz];
            m &= m - 1UL;
        }
        if (acc == target) {
            uint idx = atomic_inc(out_cnt);
            if (idx < 64) out_seeds[idx] = s;
        }
    }
}

// =========================================================================
// V1: RREF + GOLDEN-stride + 14-op PTX + Pure-Register 1-POPC/row Cascade
// =========================================================================
inline uint parity64_ptx(uint x_lo, uint x_hi, uint b_lo, uint b_hi) {
    uint r;
    asm(
        "{\n\t"
        "  .reg .u32 t0, t1;\n\t"
        "  and.b32 t0, %1, %3;\n\t"
        "  and.b32 t1, %2, %4;\n\t"
        "  xor.b32 t0, t0, t1;\n\t"
        "  popc.b32 %0, t0;\n\t"
        "}\n\t"
        : "=r"(r)
        : "r"(x_lo), "r"(x_hi), "r"(b_lo), "r"(b_hi)
    );
    return r & 1U;
}

__kernel void k_rref_popc(
    ulong u_start,           // Starting u (on GOLDEN orbit: u_k = u_start + k*GOLDEN)
    uint steps_per_thread,
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    ulong gid = get_global_id(0);
    // Each thread owns a contiguous chunk of `steps_per_thread` GOLDEN-strided u values!
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;

    uint b0_lo = (uint)B_rows[0], b0_hi = (uint)(B_rows[0] >> 32);
    uint b1_lo = (uint)B_rows[1], b1_hi = (uint)(B_rows[1] >> 32);
    uint b2_lo = (uint)B_rows[2], b2_hi = (uint)(B_rows[2] >> 32);
    uint b3_lo = (uint)B_rows[3], b3_hi = (uint)(B_rows[3] >> 32);
    uint b4_lo = (uint)B_rows[4], b4_hi = (uint)(B_rows[4] >> 32);
    uint b5_lo = (uint)B_rows[5], b5_hi = (uint)(B_rows[5] >> 32);
    uint b6_lo = (uint)B_rows[6], b6_hi = (uint)(B_rows[6] >> 32);
    uint b7_lo = (uint)B_rows[7], b7_hi = (uint)(B_rows[7] >> 32);
    uint t8 = (uint)(t_rref & 0xFFUL);

    uint xL_lo, xL_hi;
    mix64_no31_ptx((uint)u, (uint)(u >> 32), &xL_lo, &xL_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH_lo, xH_hi;
        mix64_no31_ptx((uint)u_next, (uint)(u_next >> 32), &xH_lo, &xH_hi);

        uint p =
            (parity64_ptx(xH_lo, xH_hi, b0_lo, b0_hi) << 0) |
            (parity64_ptx(xH_lo, xH_hi, b1_lo, b1_hi) << 1) |
            (parity64_ptx(xH_lo, xH_hi, b2_lo, b2_hi) << 2) |
            (parity64_ptx(xH_lo, xH_hi, b3_lo, b3_hi) << 3) |
            (parity64_ptx(xH_lo, xH_hi, b4_lo, b4_hi) << 4) |
            (parity64_ptx(xH_lo, xH_hi, b5_lo, b5_hi) << 5) |
            (parity64_ptx(xH_lo, xH_hi, b6_lo, b6_hi) << 6) |
            (parity64_ptx(xH_lo, xH_hi, b7_lo, b7_hi) << 7);

        if (((xL_lo ^ p) & 0xFFU) == t8) {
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
// V2: RREF + GOLDEN-stride + 14-op PTX + 20 KiB SMEM 6-Chunk (11b) 16-bit LUT
// (Checks 16 bits in ONLY 6 SMEM loads -> 99.95% warp exit!)
// =========================================================================
__kernel void k_rref_smem16(
    ulong u_start,
    uint steps_per_thread,
    __global const ushort *g_lut16, // 10240 ushorts (4x2048 + 2x1024) = 20 KiB
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local ushort lut[10240];
    uint lid = get_local_id(0);
    uint lsz = get_local_size(0);
    for (uint i = lid; i < 10240; i += lsz) lut[i] = g_lut16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t16 = (uint)(t_rref & 0xFFFFUL);

    uint xL_lo, xL_hi;
    mix64_no31_ptx((uint)u, (uint)(u >> 32), &xL_lo, &xL_hi);

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint xH_lo, xH_hi;
        mix64_no31_ptx((uint)u_next, (uint)(u_next >> 32), &xH_lo, &xH_hi);

        // Split 64-bit xH into 6 chunks: 11, 11, 10 (from xH_lo) and 11, 11, 10 (from xH_hi)!
        // Offsets: 0, 2048, 4096 (1024), 5120, 7168, 9216 (1024) -> total 10240 ushorts!
        uint c0 =  xH_lo        & 0x7FFU;
        uint c1 = (xH_lo >> 11) & 0x7FFU;
        uint c2 = (xH_lo >> 22);
        uint c3 =  xH_hi        & 0x7FFU;
        uint c4 = (xH_hi >> 11) & 0x7FFU;
        uint c5 = (xH_hi >> 22);

        uint p = (uint)lut[c0] ^ (uint)lut[2048U + c1] ^ (uint)lut[4096U + c2] ^
                 (uint)lut[5120U + c3] ^ (uint)lut[7168U + c4] ^ (uint)lut[9216U + c5];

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
// V3: V2 + 2^62 QUARTET SHARING (4 parallel GOLDEN chains sharing low32(v)*K_MIX1!)
// =========================================================================
__kernel void k_rref_smem16_q4(
    ulong u_start,           // Must be in low 62-bit space; each step checks u + j*2^62 for j=0..3!
    uint steps_per_thread,   // Each step evaluates 4 seeds (so total seeds = 4 * steps_per_thread * gsz)
    __global const ushort *g_lut16,
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local ushort lut[10240];
    uint lid = get_local_id(0);
    uint lsz = get_local_size(0);
    for (uint i = lid; i < 10240; i += lsz) lut[i] = g_lut16[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t16 = (uint)(t_rref & 0xFFFFUL);

    // Init xL for all 4 quartet siblings j=0..3
    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi, xL2_lo, xL2_hi, xL3_lo, xL3_hi;
    {
        uint ulo = (uint)u, uhi = (uint)(u >> 32);
        mix64_no31_ptx(ulo, uhi,               &xL0_lo, &xL0_hi);
        mix64_no31_ptx(ulo, uhi + 0x40000000U, &xL1_lo, &xL1_hi);
        mix64_no31_ptx(ulo, uhi + 0x80000000U, &xL2_lo, &xL2_hi);
        mix64_no31_ptx(ulo, uhi + 0xC0000000U, &xL3_lo, &xL3_hi);
    }

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint ulo = (uint)u_next;
        uint uhi0 = (uint)(u_next >> 32);
        uint uhi1 = uhi0 + 0x40000000U;
        uint uhi2 = uhi0 + 0x80000000U;
        uint uhi3 = uhi0 + 0xC0000000U;

        // Shared low32(v) and shared mul.wide(t0, M1_LO) + t0*M1_HI across ALL 4 siblings!
        uint t0, a0, base_a1;
        asm(
            "{\n\t"
            "  .reg .u64 p;\n\t"
            "  shf.r.wrap.b32 %0, %3, %4, 30;\n\t"
            "  xor.b32        %0, %0, %3;\n\t"
            "  mul.wide.u32   p, %0, 0x1CE4E5B9;\n\t"
            "  mov.b64        {%1, %2}, p;\n\t"
            "  mad.lo.u32     %2, %0, 0xBF58476D, %2;\n\t"
            "}\n\t"
            : "=r"(t0), "=r"(a0), "=r"(base_a1)
            : "r"(ulo), "r"(uhi0)
        );
        // Note: uhi1, uhi2, uhi3 differ from uhi0 only in top 2 bits (30, 31) -> shf.r.wrap(ulo, uhi, 30)
        // only reads bits 0..29 of uhi, which are IDENTICAL for all 4 siblings!
        uint t1_0 = uhi0 ^ (uhi0 >> 30);
        uint t1_1 = uhi1 ^ (uhi1 >> 30);
        uint t1_2 = t1_0 ^ 0x80000002U;
        uint t1_3 = t1_1 ^ 0x80000002U;

        uint a1_0 = base_a1 + t1_0 * M1_LO;
        uint a1_1 = base_a1 + t1_1 * M1_LO;
        uint a1_2 = base_a1 + t1_2 * M1_LO;
        uint a1_3 = base_a1 + t1_3 * M1_LO;

        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi, xH2_lo, xH2_hi, xH3_lo, xH3_hi;
        mix64_stage2_ptx(a0, a1_0, &xH0_lo, &xH0_hi);
        mix64_stage2_ptx(a0, a1_1, &xH1_lo, &xH1_hi);
        mix64_stage2_ptx(a0, a1_2, &xH2_lo, &xH2_hi);
        mix64_stage2_ptx(a0, a1_3, &xH3_lo, &xH3_hi);

        #define CHECK_SIB(XL_LO, XL_HI, XH_LO, XH_HI, U_ADD) { \
            uint _p = (uint)lut[ XH_LO        & 0x7FFU] ^ \
                      (uint)lut[2048U + ((XH_LO >> 11) & 0x7FFU)] ^ \
                      (uint)lut[4096U + (XH_LO >> 22)] ^ \
                      (uint)lut[5120U + (XH_HI        & 0x7FFU)] ^ \
                      (uint)lut[7168U + ((XH_HI >> 11) & 0x7FFU)] ^ \
                      (uint)lut[9216U + (XH_HI >> 22)]; \
            if (((XL_LO ^ _p) & 0xFFFFU) == t16) { \
                ulong _xL = ((ulong)XL_HI << 32) | XL_LO; \
                ulong _xH = ((ulong)XH_HI << 32) | XH_LO; \
                if (verify_full_rref(_xL, _xH, B_rows, t_rref)) { \
                    uint _idx = atomic_inc(out_cnt); \
                    if (_idx < 64) out_seeds[_idx] = (u + (U_ADD)) ^ K_SILVER; \
                } \
            } \
        }
        CHECK_SIB(xL0_lo, xL0_hi, xH0_lo, xH0_hi, 0x0000000000000000UL);
        CHECK_SIB(xL1_lo, xL1_hi, xH1_lo, xH1_hi, 0x4000000000000000UL);
        CHECK_SIB(xL2_lo, xL2_hi, xH2_lo, xH2_hi, 0x8000000000000000UL);
        CHECK_SIB(xL3_lo, xL3_hi, xH3_lo, xH3_hi, 0xC000000000000000UL);
        #undef CHECK_SIB

        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
        xL2_lo = xH2_lo; xL2_hi = xH2_hi;
        xL3_lo = xH3_lo; xL3_hi = xH3_hi;
    }
}

// =========================================================================
// V4: V3 with 4 KiB SMEM 8-bit LUT (8x256x2B = 4 KiB -> max occupancy!)
// =========================================================================
__kernel void k_rref_smem8_q4(
    ulong u_start,
    uint steps_per_thread,
    __global const ushort *g_lut8, // 2048 ushorts (8 x 256) = 4 KiB!
    __constant const ulong *B_rows,
    ulong t_rref,
    __global ulong *out_seeds,
    __global volatile uint *out_cnt
) {
    __local ushort lut[2048];
    uint lid = get_local_id(0);
    uint lsz = get_local_size(0);
    for (uint i = lid; i < 2048; i += lsz) lut[i] = g_lut8[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    ulong gid = get_global_id(0);
    ulong u = u_start + (gid * (ulong)steps_per_thread) * K_GOLDEN;
    uint t16 = (uint)(t_rref & 0xFFFFUL);

    uint xL0_lo, xL0_hi, xL1_lo, xL1_hi, xL2_lo, xL2_hi, xL3_lo, xL3_hi;
    {
        uint ulo = (uint)u, uhi = (uint)(u >> 32);
        mix64_no31_ptx(ulo, uhi,               &xL0_lo, &xL0_hi);
        mix64_no31_ptx(ulo, uhi + 0x40000000U, &xL1_lo, &xL1_hi);
        mix64_no31_ptx(ulo, uhi + 0x80000000U, &xL2_lo, &xL2_hi);
        mix64_no31_ptx(ulo, uhi + 0xC0000000U, &xL3_lo, &xL3_hi);
    }

    for (uint k = 0; k < steps_per_thread; ++k) {
        ulong u_next = u + K_GOLDEN;
        uint ulo = (uint)u_next;
        uint uhi0 = (uint)(u_next >> 32);
        uint uhi1 = uhi0 + 0x40000000U;
        uint uhi2 = uhi0 + 0x80000000U;
        uint uhi3 = uhi0 + 0xC0000000U;

        uint t0, a0, base_a1;
        asm(
            "{\n\t"
            "  .reg .u64 p;\n\t"
            "  shf.r.wrap.b32 %0, %3, %4, 30;\n\t"
            "  xor.b32        %0, %0, %3;\n\t"
            "  mul.wide.u32   p, %0, 0x1CE4E5B9;\n\t"
            "  mov.b64        {%1, %2}, p;\n\t"
            "  mad.lo.u32     %2, %0, 0xBF58476D, %2;\n\t"
            "}\n\t"
            : "=r"(t0), "=r"(a0), "=r"(base_a1)
            : "r"(ulo), "r"(uhi0)
        );
        uint t1_0 = uhi0 ^ (uhi0 >> 30);
        uint t1_1 = uhi1 ^ (uhi1 >> 30);
        uint t1_2 = t1_0 ^ 0x80000002U;
        uint t1_3 = t1_1 ^ 0x80000002U;

        uint a1_0 = base_a1 + t1_0 * M1_LO;
        uint a1_1 = base_a1 + t1_1 * M1_LO;
        uint a1_2 = base_a1 + t1_2 * M1_LO;
        uint a1_3 = base_a1 + t1_3 * M1_LO;

        uint xH0_lo, xH0_hi, xH1_lo, xH1_hi, xH2_lo, xH2_hi, xH3_lo, xH3_hi;
        mix64_stage2_ptx(a0, a1_0, &xH0_lo, &xH0_hi);
        mix64_stage2_ptx(a0, a1_1, &xH1_lo, &xH1_hi);
        mix64_stage2_ptx(a0, a1_2, &xH2_lo, &xH2_hi);
        mix64_stage2_ptx(a0, a1_3, &xH3_lo, &xH3_hi);

        #define CHECK_SIB8(XL_LO, XL_HI, XH_LO, XH_HI, U_ADD) { \
            uint _p = (uint)lut[       (XH_LO        & 0xFFU)] ^ \
                      (uint)lut[ 256U + ((XH_LO >> 8)  & 0xFFU)] ^ \
                      (uint)lut[ 512U + ((XH_LO >> 16) & 0xFFU)] ^ \
                      (uint)lut[ 768U + (XH_LO >> 24)] ^ \
                      (uint)lut[1024U + (XH_HI        & 0xFFU)] ^ \
                      (uint)lut[1280U + ((XH_HI >> 8)  & 0xFFU)] ^ \
                      (uint)lut[1536U + ((XH_HI >> 16) & 0xFFU)] ^ \
                      (uint)lut[1792U + (XH_HI >> 24)]; \
            if (((XL_LO ^ _p) & 0xFFFFU) == t16) { \
                ulong _xL = ((ulong)XL_HI << 32) | XL_LO; \
                ulong _xH = ((ulong)XH_HI << 32) | XH_LO; \
                if (verify_full_rref(_xL, _xH, B_rows, t_rref)) { \
                    uint _idx = atomic_inc(out_cnt); \
                    if (_idx < 64) out_seeds[_idx] = (u + (U_ADD)) ^ K_SILVER; \
                } \
            } \
        }
        CHECK_SIB8(xL0_lo, xL0_hi, xH0_lo, xH0_hi, 0x0000000000000000UL);
        CHECK_SIB8(xL1_lo, xL1_hi, xH1_lo, xH1_hi, 0x4000000000000000UL);
        CHECK_SIB8(xL2_lo, xL2_hi, xH2_lo, xH2_hi, 0x8000000000000000UL);
        CHECK_SIB8(xL3_lo, xL3_hi, xH3_lo, xH3_hi, 0xC000000000000000UL);
        #undef CHECK_SIB8

        u = u_next;
        xL0_lo = xH0_lo; xL0_hi = xH0_hi;
        xL1_lo = xH1_lo; xL1_hi = xH1_hi;
        xL2_lo = xH2_lo; xL2_hi = xH2_hi;
        xL3_lo = xH3_lo; xL3_hi = xH3_hi;
    }
}
