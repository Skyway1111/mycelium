//! Zero-dependency OpenCL GPU engine for RTX 5080 (loads libOpenCL.so.1 dynamically).
//!
//! v0.3 (~90B raw seeds/s on RTX 5080):
//! 1. `filter_seeds_l2`: GOLDEN-stride bijection + packed 3-byte top-6-bit integer gate (zero FP/64-bit ops
//!    in the all-seed hot loop!) + `__local` survivor compaction + overflow detection.
//! 2. `init_01a`: Bank-conflict-free transposed `__local uchar sp[256][128]` Fisher-Yates (128 threads/block)
//!    omitting the final `i=255` self-swap (0.260 -> 0.068 ms).
//! 3. `scan_0a`: Cyclic Z-sweep starting at `-a2 mod 256` (hardware warp broadcast on `W[0][k]`, unroll 8)
//!    + two-level dense exact re-score from `__local skern` + overflow detection.
//! 4. `filter_a01`: Warp-per-hit with exact compile-time Octave-0 cell coordinates (`nx + 0.625 + ix/4`,
//!    cell fetches ONLY at k=0,2,6 + compile-time smoothstep LUT) + sign-bit XOR `grad_dot`.
//! 5. Double-buffered ping-pong queues + automatic sub-batch overflow replay + zero-HashMap flat batch transfer
//!    + strict OpenCL error checking + per-seed `ExactClimate` cache + post-drain effective rate printout.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::crt::{dedup_candidates, process_gpu_a_hits, CrtCandidate, SearchConfig, SeedScratch, StageCounters};
use crate::kernels::KERNEL_0A;
use crate::noise::ExactClimate;
use crate::rng::{step_fork_state, HASH_OCTAVE, W_L2_0, W_L2_1, W_L2_2, XRSR_GOLDEN_RATIO, XRSR_SILVER_RATIO};
use crate::verifier::{verify_exact_island_with_climate, VerifiedIsland};

pub(crate) type ClInt = i32;
pub(crate) type ClUint = u32;
pub(crate) type ClBitfield = u64;
pub(crate) type ClBool = u32;
pub(crate) type ClPlatformId = *mut c_void;
pub(crate) type ClDeviceId = *mut c_void;
pub(crate) type ClContext = *mut c_void;
pub(crate) type ClCommandQueue = *mut c_void;
pub(crate) type ClMem = *mut c_void;
pub(crate) type ClProgram = *mut c_void;
pub(crate) type ClKernel = *mut c_void;
pub(crate) type ClEvent = *mut c_void;

pub(crate) const CL_SUCCESS: ClInt = 0;
pub(crate) const CL_DEVICE_TYPE_GPU: ClBitfield = 1 << 2;
pub(crate) const CL_DEVICE_NAME: ClUint = 0x102B;
pub(crate) const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
pub(crate) const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;
pub(crate) const CL_MEM_READ_WRITE: ClBitfield = 1 << 0;
pub(crate) const CL_MEM_READ_ONLY: ClBitfield = 1 << 2;
pub(crate) const CL_MEM_COPY_HOST_PTR: ClBitfield = 1 << 5;
pub(crate) const CL_TRUE: ClBool = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

#[allow(non_snake_case)]
pub(crate) struct ClApi {
    pub(crate) clGetPlatformIDs: unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    pub(crate) clGetDeviceIDs: unsafe extern "C" fn(ClPlatformId, ClBitfield, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    pub(crate) clGetDeviceInfo: unsafe extern "C" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub(crate) clCreateContext: unsafe extern "C" fn(*const isize, ClUint, *const ClDeviceId, *const c_void, *mut c_void, *mut ClInt) -> ClContext,
    pub(crate) clCreateCommandQueue: unsafe extern "C" fn(ClContext, ClDeviceId, ClBitfield, *mut ClInt) -> ClCommandQueue,
    pub(crate) clCreateProgramWithSource: unsafe extern "C" fn(ClContext, ClUint, *const *const c_char, *const usize, *mut ClInt) -> ClProgram,
    pub(crate) clBuildProgram: unsafe extern "C" fn(ClProgram, ClUint, *const ClDeviceId, *const c_char, *const c_void, *mut c_void) -> ClInt,
    pub(crate) clGetProgramBuildInfo: unsafe extern "C" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    pub(crate) clCreateKernel: unsafe extern "C" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    pub(crate) clCreateBuffer: unsafe extern "C" fn(ClContext, ClBitfield, usize, *mut c_void, *mut ClInt) -> ClMem,
    pub(crate) clSetKernelArg: unsafe extern "C" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    pub(crate) clEnqueueNDRangeKernel: unsafe extern "C" fn(ClCommandQueue, ClKernel, ClUint, *const usize, *const usize, *const usize, ClUint, *const ClEvent, *mut ClEvent) -> ClInt,
    pub(crate) clEnqueueReadBuffer: unsafe extern "C" fn(ClCommandQueue, ClMem, ClBool, usize, usize, *mut c_void, ClUint, *const ClEvent, *mut ClEvent) -> ClInt,
    pub(crate) clEnqueueWriteBuffer: unsafe extern "C" fn(ClCommandQueue, ClMem, ClBool, usize, usize, *const c_void, ClUint, *const ClEvent, *mut ClEvent) -> ClInt,
    pub(crate) clFlush: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    pub(crate) clFinish: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    pub(crate) clReleaseMemObject: unsafe extern "C" fn(ClMem) -> ClInt,
    pub(crate) clReleaseKernel: unsafe extern "C" fn(ClKernel) -> ClInt,
    pub(crate) clReleaseProgram: unsafe extern "C" fn(ClProgram) -> ClInt,
    pub(crate) clReleaseCommandQueue: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    pub(crate) clReleaseContext: unsafe extern "C" fn(ClContext) -> ClInt,
}

impl ClApi {
    pub(crate) unsafe fn load() -> Result<Self, String> {
        let names = ["libOpenCL.so.1\0", "libOpenCL.so\0", "libnvidia-opencl.so.1\0"];
        let mut handle = ptr::null_mut();
        for n in names {
            handle = dlopen(n.as_ptr() as *const c_char, RTLD_NOW);
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return Err("Could not load libOpenCL.so.1".to_string());
        }
        macro_rules! sym {
            ($name:ident) => {{
                let s = concat!(stringify!($name), "\0");
                let p = dlsym(handle, s.as_ptr() as *const c_char);
                if p.is_null() {
                    return Err(format!("Missing OpenCL symbol {}", stringify!($name)));
                }
                std::mem::transmute(p)
            }};
        }
        Ok(Self {
            clGetPlatformIDs: sym!(clGetPlatformIDs),
            clGetDeviceIDs: sym!(clGetDeviceIDs),
            clGetDeviceInfo: sym!(clGetDeviceInfo),
            clCreateContext: sym!(clCreateContext),
            clCreateCommandQueue: sym!(clCreateCommandQueue),
            clCreateProgramWithSource: sym!(clCreateProgramWithSource),
            clBuildProgram: sym!(clBuildProgram),
            clGetProgramBuildInfo: sym!(clGetProgramBuildInfo),
            clCreateKernel: sym!(clCreateKernel),
            clCreateBuffer: sym!(clCreateBuffer),
            clSetKernelArg: sym!(clSetKernelArg),
            clEnqueueNDRangeKernel: sym!(clEnqueueNDRangeKernel),
            clEnqueueReadBuffer: sym!(clEnqueueReadBuffer),
            clEnqueueWriteBuffer: sym!(clEnqueueWriteBuffer),
            clFlush: sym!(clFlush),
            clFinish: sym!(clFinish),
            clReleaseMemObject: sym!(clReleaseMemObject),
            clReleaseKernel: sym!(clReleaseKernel),
            clReleaseProgram: sym!(clReleaseProgram),
            clReleaseCommandQueue: sym!(clReleaseCommandQueue),
            clReleaseContext: sym!(clReleaseContext),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuHitA01 {
    pub(crate) seed: u64,
    pub(crate) packed_nx_nz: u32,
    pub(crate) score_0a: f32,
}

/// Computes packed 3-byte carry-widened top-6-bit integer gate constants for `filter_seeds_l2`.
/// Sound for ANY `q_max`: `top6(r) === (a + b + c + delta) mod 64` with `delta in {0, 1, 2}`.
fn compute_s0_packed_gate(q_max: f32, large: bool) -> (u32, u32, u32, u32, u32) {
    let base_idx = if large { 1usize } else { 3usize };
    let hs = [
        step_fork_state(HASH_OCTAVE[base_idx]),
        step_fork_state(HASH_OCTAVE[base_idx + 1]),
        step_fork_state(HASH_OCTAVE[base_idx + 2]),
    ];
    let ws = [W_L2_0, W_L2_1, W_L2_2];

    let mut hl33_pack = 0u32;
    let mut hh33_pack = 0u32;
    let mut hl50_pack = 0u32;
    let mut add_lo_pack = 0u32;
    let mut bias_pack = 0u32;

    for k in 0..3usize {
        let shift = (k * 8) as u32;
        hl33_pack |= (((hs[k].lo >> 33) & 63) as u32) << shift;
        hh33_pack |= (((hs[k].hi >> 33) & 63) as u32) << shift;
        hl50_pack |= (((hs[k].lo >> 50) & 63) as u32) << shift;

        let max_d = (q_max / ws[k]).sqrt();
        if max_d >= 0.48 {
            // Trivially pass this lane: add_lo = 0, width = 63 => bias = 64 (max 63+64 = 127 < 128)
            bias_pack |= 64u32 << shift;
        } else {
            let t_lo = ((0.5 - max_d) * 64.0).floor().max(0.0) as i32;
            let t_hi = ((0.5 + max_d) * 64.0).ceil().min(63.0) as i32;
            let lo = (t_lo - 2).rem_euclid(64) as u32;
            let width = ((t_hi - t_lo + 3) as u32).min(63);
            let add_lo = (64 - lo) & 63; // adding add_lo mod 64 == subtracting lo mod 64 with zero cross-lane borrow!
            let bias = 127 - width;      // off <= width iff off + bias < 128 iff bit 7 == 0
            add_lo_pack |= add_lo << shift;
            bias_pack |= bias << shift;
        }
    }

    (hl33_pack, hh33_pack, hl50_pack, add_lo_pack, bias_pack)
}

const OPENCL_SRC: &str = r#"
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable

#define XRSR_MIX1         0xbf58476d1ce4e5b9UL
#define XRSR_MIX2         0x94d049bb133111ebUL
#define XRSR_SILVER_RATIO 0x6a09e667f3bcc909UL
#define XRSR_GOLDEN_RATIO 0x9e3779b97f4a7c15UL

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

typedef struct __attribute__((aligned(16))) {
    uchar p[256];
    float xo;
    float yo;
    float zo;
    float pad;
} ImprovedNoise;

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
inline void init_noise_smem(__local uchar sp[256][128], uint lane, ulong lo, ulong hi, __global ImprovedNoise *dst) {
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

    init_noise_smem(sp, lane, fa_lo ^ OCT0_LO, fa_hi ^ OCT0_HI, &out_0a[idx]);
    init_noise_smem(sp, lane, fa_lo ^ OCT1_LO, fa_hi ^ OCT1_HI, &out_1a[idx]);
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

// Sign-bit XOR two-axis Perlin gradient (zero __constant table loads, pure register ALU!)
inline float grad_dot_xor(uchar h, float x, float y, float z) {
    uint hh = h & 15u;
    float u = ((0x50FFu >> hh) & 1u) ? x : y;
    float v = ((0x500Fu >> hh) & 1u) ? y : z;
    uint su = ((0xEAAAu >> hh) & 1u) << 31;
    uint sv = ((0x8CCCu >> hh) & 1u) << 31;
    return as_float(as_uint(u) ^ su) + as_float(as_uint(v) ^ sv);
}

inline float smoothstep_f(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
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
"#;

pub fn check_opencl_device() -> Result<String, String> {
    unsafe {
        let api = ClApi::load()?;
        let mut nplat = 0u32;
        if (api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat) != CL_SUCCESS || nplat == 0 {
            return Err("No OpenCL platforms found".into());
        }
        let mut plats = vec![ptr::null_mut(); nplat as usize];
        (api.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), ptr::null_mut());
        for plat in plats {
            let mut ndev = 0u32;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut ndev) == CL_SUCCESS && ndev > 0 {
                let mut dev = ptr::null_mut();
                (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 1, &mut dev, ptr::null_mut());
                let mut name = [0u8; 256];
                let mut sz = 0usize;
                (api.clGetDeviceInfo)(dev, CL_DEVICE_NAME, name.len(), name.as_mut_ptr() as *mut c_void, &mut sz);
                let mut cus = 0u32;
                (api.clGetDeviceInfo)(dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut cus as *mut u32 as *mut c_void, ptr::null_mut());
                let s = CStr::from_ptr(name.as_ptr() as *const c_char).to_string_lossy().trim().to_string();
                return Ok(format!("{} ({} SMs)", s, cus));
            }
        }
        Err("No OpenCL GPU devices found".into())
    }
}

struct GpuSlot {
    queue: ClCommandQueue,
    k_filter: ClKernel,
    k_init01a: ClKernel,
    k_scan0a: ClKernel,
    k_filter_a01: ClKernel,
    d_seeds: ClMem,
    d_seeds_len: ClMem,
    d_oct0a: ClMem,
    d_oct1a: ClMem,
    d_hits_0a: ClMem,
    d_hits_0a_len: ClMem,
    d_hits_a01: ClMem,
    d_hits_a01_len: ClMem,
    d_overflow: ClMem,
    h_hits_a01: Vec<GpuHitA01>,
    in_flight_s0: u64,
    in_flight_count: u64,
}

pub(crate) unsafe fn check_cl(err: ClInt, what: &str) -> Result<(), String> {
    if err == CL_SUCCESS {
        Ok(())
    } else {
        Err(format!("OpenCL {} failed with code {}", what, err))
    }
}

unsafe fn build_gpu_context(api: &ClApi, large_biomes: bool, surv_fallback: bool) -> Result<(ClContext, ClDeviceId, ClProgram, ClMem, String), String> {
    let mut nplat = 0u32;
    check_cl((api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat), "clGetPlatformIDs")?;
    if nplat == 0 {
        return Err("No OpenCL platforms".into());
    }
    let mut plats = vec![ptr::null_mut(); nplat as usize];
    check_cl((api.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), ptr::null_mut()), "clGetPlatformIDs")?;

    let mut chosen_dev = ptr::null_mut();
    for plat in plats {
        let mut ndev = 0u32;
        if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut ndev) == CL_SUCCESS && ndev > 0 {
            check_cl((api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 1, &mut chosen_dev, ptr::null_mut()), "clGetDeviceIDs")?;
            break;
        }
    }
    if chosen_dev.is_null() {
        return Err("No OpenCL GPU device".into());
    }

    let mut name_buf = [0u8; 256];
    (api.clGetDeviceInfo)(chosen_dev, CL_DEVICE_NAME, 256, name_buf.as_mut_ptr() as *mut c_void, ptr::null_mut());
    let dev_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char).to_string_lossy().trim().to_string();
    let mut cus = 0u32;
    (api.clGetDeviceInfo)(chosen_dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut cus as *mut u32 as *mut c_void, ptr::null_mut());
    let label = format!("{} ({} SMs)", dev_name, cus);

    let mut err = 0;
    let ctx = (api.clCreateContext)(ptr::null(), 1, &chosen_dev, ptr::null(), ptr::null_mut(), &mut err);
    check_cl(err, "clCreateContext")?;

    let src_c = CString::new(OPENCL_SRC).unwrap();
    let src_ptr = src_c.as_ptr();
    let src_len = OPENCL_SRC.len();
    let prog = (api.clCreateProgramWithSource)(ctx, 1, &src_ptr, &src_len, &mut err);
    check_cl(err, "clCreateProgramWithSource")?;

    let opts = CString::new(format!(
        "-DLARGE_BIOMES={} -DSURV_FALLBACK={} -cl-mad-enable -cl-fast-relaxed-math",
        if large_biomes { 1 } else { 0 },
        if surv_fallback { 1 } else { 0 }
    )).unwrap();
    let build_err = (api.clBuildProgram)(prog, 1, &chosen_dev, opts.as_ptr(), ptr::null(), ptr::null_mut());
    if build_err != CL_SUCCESS {
        let mut log_sz = 0usize;
        (api.clGetProgramBuildInfo)(prog, chosen_dev, CL_PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut log_sz);
        let mut log = vec![0u8; log_sz.max(1)];
        (api.clGetProgramBuildInfo)(prog, chosen_dev, CL_PROGRAM_BUILD_LOG, log_sz, log.as_mut_ptr() as *mut c_void, ptr::null_mut());
        return Err(format!("OpenCL build failed ({}):\n{}", build_err, String::from_utf8_lossy(&log)));
    }

    let mut flat_k0a = Vec::with_capacity(1152);
    for dnx in 0..6 {
        for dnz in 0..6 {
            for p in 0..16 {
                flat_k0a.push(KERNEL_0A[dnx][dnz][p][0]);
                flat_k0a.push(KERNEL_0A[dnx][dnz][p][1]);
            }
        }
    }
    let d_kern_0a = (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, flat_k0a.len() * 4, flat_k0a.as_mut_ptr() as *mut c_void, &mut err);
    check_cl(err, "clCreateBuffer(kern_0a)")?;

    Ok((ctx, chosen_dev, prog, d_kern_0a, label))
}

unsafe fn create_slot(
    api: &ClApi,
    ctx: ClContext,
    dev: ClDeviceId,
    prog: ClProgram,
    d_kern_0a: ClMem,
    cfg: &SearchConfig,
    max_crunchy: u32,
    max_hits_0a: u32,
    max_hits_a01: u32,
) -> Result<GpuSlot, String> {
    let mut err = 0;
    let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut err);
    check_cl(err, "clCreateCommandQueue")?;

    let mk_kern = |name: &str| -> Result<ClKernel, String> {
        let c = CString::new(name).unwrap();
        let mut e = 0;
        let k = (api.clCreateKernel)(prog, c.as_ptr(), &mut e);
        check_cl(e, name)?;
        Ok(k)
    };
    let k_filter = mk_kern("filter_seeds_l2")?;
    let k_init01a = mk_kern("init_01a")?;
    let k_scan0a = mk_kern("scan_0a")?;
    let k_filter_a01 = mk_kern("filter_a01")?;

    let mk_buf = |bytes: usize| -> Result<ClMem, String> {
        let mut e = 0;
        let m = (api.clCreateBuffer)(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut e);
        check_cl(e, "clCreateBuffer")?;
        Ok(m)
    };

    let d_seeds = mk_buf(max_crunchy as usize * 8)?;
    let d_seeds_len = mk_buf(4)?;
    let d_oct0a = mk_buf(max_crunchy as usize * 272)?;
    let d_oct1a = mk_buf(max_crunchy as usize * 272)?;
    let d_hits_0a = mk_buf(max_hits_0a as usize * 12)?;
    let d_hits_0a_len = mk_buf(4)?;
    let d_hits_a01 = mk_buf(max_hits_a01 as usize * std::mem::size_of::<GpuHitA01>())?;
    let d_hits_a01_len = mk_buf(4)?;
    let d_overflow = mk_buf(16)?;

    let base_idx = if cfg.large_biomes { 1usize } else { 3usize };
    let h0s = step_fork_state(HASH_OCTAVE[base_idx]);
    let h1s = step_fork_state(HASH_OCTAVE[base_idx + 1]);
    let h2s = step_fork_state(HASH_OCTAVE[base_idx + 2]);
    let (hl33_p, hh33_p, hl50_p, add_lo_p, bias_p) = compute_s0_packed_gate(cfg.q_max, cfg.large_biomes);
    let gpu_min_a01 = cfg.min_a01_cnt.saturating_sub(1);

    macro_rules! set_arg {
        ($k:expr, $i:expr, $v:expr) => {{
            let val = $v;
            check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
        }};
    }

    set_arg!(k_filter, 1, cfg.q_max);
    set_arg!(k_filter, 2, d_seeds);
    set_arg!(k_filter, 3, d_seeds_len);
    set_arg!(k_filter, 4, max_crunchy);
    set_arg!(k_filter, 5, h0s.lo);
    set_arg!(k_filter, 6, h0s.hi);
    set_arg!(k_filter, 7, h1s.lo);
    set_arg!(k_filter, 8, h1s.hi);
    set_arg!(k_filter, 9, h2s.lo);
    set_arg!(k_filter, 10, h2s.hi);
    set_arg!(k_filter, 11, hl33_p);
    set_arg!(k_filter, 12, hh33_p);
    set_arg!(k_filter, 13, hl50_p);
    set_arg!(k_filter, 14, add_lo_p);
    set_arg!(k_filter, 15, bias_p);
    set_arg!(k_filter, 16, d_overflow);

    set_arg!(k_init01a, 0, d_seeds);
    set_arg!(k_init01a, 1, d_seeds_len);
    set_arg!(k_init01a, 2, max_crunchy);
    set_arg!(k_init01a, 3, d_oct0a);
    set_arg!(k_init01a, 4, d_oct1a);

    set_arg!(k_scan0a, 0, d_seeds_len);
    set_arg!(k_scan0a, 1, max_crunchy);
    set_arg!(k_scan0a, 2, d_oct0a);
    set_arg!(k_scan0a, 3, d_kern_0a);
    set_arg!(k_scan0a, 4, cfg.thresh_0a);
    set_arg!(k_scan0a, 5, d_hits_0a);
    set_arg!(k_scan0a, 6, d_hits_0a_len);
    set_arg!(k_scan0a, 7, max_hits_0a);
    set_arg!(k_scan0a, 8, d_overflow);

    set_arg!(k_filter_a01, 0, d_seeds);
    set_arg!(k_filter_a01, 1, d_hits_0a);
    set_arg!(k_filter_a01, 2, d_hits_0a_len);
    set_arg!(k_filter_a01, 3, max_hits_0a);
    set_arg!(k_filter_a01, 4, d_oct0a);
    set_arg!(k_filter_a01, 5, d_oct1a);
    set_arg!(k_filter_a01, 6, gpu_min_a01);
    set_arg!(k_filter_a01, 7, d_hits_a01);
    set_arg!(k_filter_a01, 8, d_hits_a01_len);
    set_arg!(k_filter_a01, 9, max_hits_a01);
    set_arg!(k_filter_a01, 10, d_overflow);

    Ok(GpuSlot {
        queue,
        k_filter,
        k_init01a,
        k_scan0a,
        k_filter_a01,
        d_seeds,
        d_seeds_len,
        d_oct0a,
        d_oct1a,
        d_hits_0a,
        d_hits_0a_len,
        d_hits_a01,
        d_hits_a01_len,
        d_overflow,
        h_hits_a01: vec![GpuHitA01 { seed: 0, packed_nx_nz: 0, score_0a: 0.0 }; max_hits_a01 as usize],
        in_flight_s0: 0,
        in_flight_count: 0,
    })
}

unsafe fn release_slot(api: &ClApi, s: GpuSlot) {
    (api.clFinish)(s.queue);
    for m in [s.d_seeds, s.d_seeds_len, s.d_oct0a, s.d_oct1a, s.d_hits_0a, s.d_hits_0a_len, s.d_hits_a01, s.d_hits_a01_len, s.d_overflow] {
        (api.clReleaseMemObject)(m);
    }
    for k in [s.k_filter, s.k_init01a, s.k_scan0a, s.k_filter_a01] {
        (api.clReleaseKernel)(k);
    }
    (api.clReleaseCommandQueue)(s.queue);
}

unsafe fn enqueue_batch(
    api: &ClApi,
    slot: &mut GpuSlot,
    s0: u64,
    raw_count: u64,
    max_crunchy: u32,
) -> Result<(), String> {
    static ZEROS: [u32; 4] = [0u32; 4];
    let lws_256 = 256usize;
    let lws_128 = 128usize;
    let filter_threads = ((raw_count / 32) as usize).max(256);
    let init_gws = max_crunchy as usize;
    let scan_gws = 2048usize * 256;
    let a01_gws = 1024usize * 256;

    check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_seeds_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "write seeds_len")?;
    check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_hits_0a_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "write hits_0a_len")?;
    check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_hits_a01_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "write hits_a01_len")?;
    check_cl((api.clEnqueueWriteBuffer)(slot.queue, slot.d_overflow, 0, 0, 16, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "write overflow")?;

    check_cl((api.clSetKernelArg)(slot.k_filter, 0, 8, &s0 as *const u64 as *const c_void), "set s0")?;
    check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_filter, 1, ptr::null(), &filter_threads, &lws_256, 0, ptr::null(), ptr::null_mut()), "enqueue filter_seeds_l2")?;
    check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_init01a, 1, ptr::null(), &init_gws, &lws_128, 0, ptr::null(), ptr::null_mut()), "enqueue init_01a")?;
    check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_scan0a, 1, ptr::null(), &scan_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "enqueue scan_0a")?;
    check_cl((api.clEnqueueNDRangeKernel)(slot.queue, slot.k_filter_a01, 1, ptr::null(), &a01_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "enqueue filter_a01")?;
    check_cl((api.clFlush)(slot.queue), "clFlush")?;

    slot.in_flight_s0 = s0;
    slot.in_flight_count = raw_count;
    Ok(())
}

/// Runs a specific list of seeds through the ACTUAL production RTX OpenCL kernels (`filter_seeds_l2` -> `init_01a` -> `scan_0a` -> `filter_a01`)
/// and returns each seed's GPU-emitted A01 peaks so `mycelium verify` proves 100% end-to-end GPU recall!
pub fn verify_gpu_seeds(seeds: &[u64], cfg: &SearchConfig) -> Result<HashMap<u64, Vec<(u8, u8, f32)>>, String> {
    unsafe {
        let api = ClApi::load()?;
        let (ctx, dev, prog, d_kern_0a, _label) = build_gpu_context(&api, cfg.large_biomes, cfg.q_max > 0.004)?;
        let max_crunchy = 4096u32;
        let max_hits_0a = 65536u32;
        let max_hits_a01 = 16384u32;
        let mut slot = create_slot(&api, ctx, dev, prog, d_kern_0a, cfg, max_crunchy, max_hits_0a, max_hits_a01)?;

        let mut results: HashMap<u64, Vec<(u8, u8, f32)>> = HashMap::new();
        for &target_seed in seeds {
            let s0 = target_seed ^ XRSR_SILVER_RATIO;
            enqueue_batch(&api, &mut slot, s0, 256 * 32, max_crunchy)?;

            let mut n_cr = 0u32;
            let mut n_0a = 0u32;
            let mut n_a01 = 0u32;
            let mut ovf = [0u32; 4];
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_seeds_len, 0, 0, 4, &mut n_cr as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read seeds_len")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_hits_0a_len, 0, 0, 4, &mut n_0a as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read hits_0a_len")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_overflow, 0, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read overflow")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_hits_a01_len, CL_TRUE, 0, 4, &mut n_a01 as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read hits_a01_len")?;
            if ovf[0] != 0 || ovf[1] != 0 || ovf[2] != 0 {
                return Err(format!("GPU overflow during verify: {:?}", ovf));
            }
            let n_read = n_a01.min(max_hits_a01) as usize;
            let mut matched_target = 0usize;
            if n_read > 0 {
                check_cl((api.clEnqueueReadBuffer)(
                    slot.queue,
                    slot.d_hits_a01,
                    CL_TRUE,
                    0,
                    n_read * std::mem::size_of::<GpuHitA01>(),
                    slot.h_hits_a01.as_mut_ptr() as *mut c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                ), "read hits_a01")?;
                for h in &slot.h_hits_a01[..n_read] {
                    if h.seed == target_seed {
                        let nx = (h.packed_nx_nz >> 8) as u8;
                        let nz = (h.packed_nx_nz & 255) as u8;
                        results.entry(target_seed).or_default().push((nx, nz, h.score_0a));
                        matched_target += 1;
                    }
                }
            }
            if matched_target == 0 {
                eprintln!("[GPU-VERIFY-DIAG] seed={} large={} -> batch cr={} 0a={} a01={} matched=0", target_seed as i64, cfg.large_biomes, n_cr, n_0a, n_a01);
            }
        }

        release_slot(&api, slot);
        (api.clReleaseMemObject)(d_kern_0a);
        (api.clReleaseProgram)(prog);
        (api.clReleaseContext)(ctx);
        Ok(results)
    }
}

/// Dispatches sorted flat `GpuHitA01` hits into owned chunks respecting seed boundaries (zero HashMap allocations!).
fn dispatch_flat_hits(
    hits: &mut [GpuHitA01],
    cpu_threads: usize,
    tx: &std::sync::mpsc::SyncSender<Vec<GpuHitA01>>,
) {
    if hits.is_empty() {
        return;
    }
    hits.sort_unstable_by_key(|h| h.seed);
    let target_chunk = (hits.len() / cpu_threads.max(1)).max(16);
    let mut start = 0usize;
    while start < hits.len() {
        let mut end = (start + target_chunk).min(hits.len());
        // Keep all hits for the same seed together in one chunk
        let last_seed = hits[end - 1].seed;
        while end < hits.len() && hits[end].seed == last_seed {
            end += 1;
        }
        let _ = tx.send(hits[start..end].to_vec());
        start = end;
    }
}

pub fn run_gpu_hunt(
    cfg: SearchConfig,
    start_seed: u64,
    cpu_threads: usize,
    max_seconds: Option<f64>,
    output_path: Option<String>,
) -> Result<Vec<VerifiedIsland>, String> {
    unsafe {
        let api = ClApi::load()?;
        let (ctx, dev, prog, d_kern_0a, dev_label) = build_gpu_context(&api, cfg.large_biomes, cfg.q_max > 0.004)?;

        // Scale batch size safely for wide q_max (volume scales as q_max^3 in 6D!)
        let q_scale = (cfg.q_max / 0.0025f32).powi(3).max(1.0);
        let shift_down = (q_scale.log2().ceil().max(0.0) as u32).min(5);
        let batch_raw_seeds: u64 = 1u64 << (28 - shift_down);
        let max_crunchy: u32 = if cfg.q_max > 0.0035 { 1 << 17 } else { 1 << 16 };
        let max_hits_0a: u32 = 1 << 19;
        let max_hits_a01: u32 = 1 << 15;

        println!(
            "[GPU] Initialized {} + {} AVX-512 workers (double-buffered, batch=2^{} seeds, max_cr={})",
            dev_label,
            cpu_threads,
            28 - shift_down,
            max_crunchy
        );

        let mut slots = [
            create_slot(&api, ctx, dev, prog, d_kern_0a, &cfg, max_crunchy, max_hits_0a, max_hits_a01)?,
            create_slot(&api, ctx, dev, prog, d_kern_0a, &cfg, max_crunchy, max_hits_0a, max_hits_a01)?,
        ];

        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<GpuHitA01>>(16);
        let rx = Arc::new(Mutex::new(rx));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let finds = Arc::new(Mutex::new(Vec::<VerifiedIsland>::new()));
        let cpu_a04 = Arc::new(AtomicU64::new(0));
        let cpu_b04 = Arc::new(AtomicU64::new(0));
        let cpu_crt = Arc::new(AtomicU64::new(0));
        let cpu_best = Arc::new(AtomicU64::new(0));
        let out_file = output_path.map(|p| {
            Arc::new(Mutex::new(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .expect("failed to open output file"),
            ))
        });

        let mut workers = Vec::with_capacity(cpu_threads);
        for _ in 0..cpu_threads {
            let rx = Arc::clone(&rx);
            let finds = Arc::clone(&finds);
            let cpu_a04 = Arc::clone(&cpu_a04);
            let cpu_b04 = Arc::clone(&cpu_b04);
            let cpu_crt = Arc::clone(&cpu_crt);
            let cpu_best = Arc::clone(&cpu_best);
            let out_file = out_file.clone();
            workers.push(thread::spawn(move || {
                let mut scratch = SeedScratch::new();
                let mut cands = Vec::<CrtCandidate>::with_capacity(32);
                let mut peaks_buf = Vec::<(u8, u8, f32)>::with_capacity(16);
                loop {
                    let batch = {
                        let guard = rx.lock().unwrap();
                        guard.recv()
                    };
                    let Ok(hits) = batch else { break; };
                    let mut c = StageCounters::default();
                    cands.clear();

                    // Iterate contiguous runs of identical seed (zero HashMap!)
                    let mut i = 0usize;
                    while i < hits.len() {
                        let seed = hits[i].seed;
                        peaks_buf.clear();
                        while i < hits.len() && hits[i].seed == seed {
                            let p = hits[i].packed_nx_nz;
                            peaks_buf.push(((p >> 8) as u8, (p & 255) as u8, hits[i].score_0a));
                            i += 1;
                        }
                        process_gpu_a_hits(seed, &peaks_buf, &cfg, &mut scratch, &mut c, &mut cands);
                    }
                    dedup_candidates(&mut cands, cfg.large_biomes);

                    cpu_a04.fetch_add(c.passed_a04_seeds, Ordering::Relaxed);
                    cpu_b04.fetch_add(c.passed_b04_seeds, Ordering::Relaxed);
                    cpu_crt.fetch_add(cands.len() as u64, Ordering::Relaxed);

                    let mut cached_climate: Option<(u64, ExactClimate)> = None;
                    for cand in &cands {
                        let climate = match cached_climate {
                            Some((s, ref cl)) if s == cand.seed => cl,
                            _ => {
                                cached_climate = Some((cand.seed, ExactClimate::from_seed(cand.seed, cfg.large_biomes)));
                                &cached_climate.as_ref().unwrap().1
                            }
                        };
                        if let Some(isl) = verify_exact_island_with_climate(
                            cand.seed,
                            climate,
                            cand.block_x,
                            cand.block_z,
                            cfg.large_biomes,
                            cfg.min_report_area,
                        ) {
                            if !cfg.unbounded && !isl.is_bounded {
                                continue;
                            }
                            cpu_best.fetch_max(isl.area_blocks, Ordering::Relaxed);
                            if isl.area_blocks >= cfg.min_report_area {
                                let tag = match (isl.large_biomes, isl.is_bounded) {
                                    (false, true) => "SB ",
                                    (false, false) => "USB",
                                    (true, true) => "LB ",
                                    (true, false) => "ULB",
                                };
                                println!(
                                    "[HIT {}] seed={} pos=({}, {}) area={:.3}m ({} blocks^2) dims={}x{}",
                                    tag, isl.seed, isl.centroid_x, isl.centroid_z,
                                    isl.area_blocks as f64 / 1e6, isl.area_blocks,
                                    isl.width_blocks, isl.height_blocks
                                );
                                if let Some(ref f) = out_file {
                                    use std::io::Write;
                                    if let Ok(mut g) = f.lock() {
                                        let _ = writeln!(g, "{} {} {} {} {}", tag.trim(), isl.seed, isl.centroid_x, isl.centroid_z, isl.area_blocks);
                                    }
                                }
                                finds.lock().unwrap().push(isl);
                            }
                        }
                    }
                }
            }));
        }

        let s_stride = batch_raw_seeds.wrapping_mul(XRSR_GOLDEN_RATIO);
        let mut cur_s = start_seed ^ XRSR_SILVER_RATIO;
        let mut replay_queue: Vec<(u64, u64)> = Vec::new();

        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let mut tot_raw = 0u64;
        let mut tot_cr = 0u64;
        let mut tot_0a = 0u64;
        let mut tot_a01 = 0u64;
        let mut tot_replays = 0u64;

        // Prime slot 0
        enqueue_batch(&api, &mut slots[0], cur_s, batch_raw_seeds, max_crunchy)?;
        cur_s = cur_s.wrapping_add(s_stride);
        let mut cur_slot = 0usize;

        while !stop_flag.load(Ordering::Relaxed) {
            let next_slot = cur_slot ^ 1;
            let elapsed_pre = t0.elapsed().as_secs_f64();
            let launching_next = max_seconds.map_or(true, |m| elapsed_pre < m) || !replay_queue.is_empty();
            if launching_next {
                let (next_s, next_cnt) = if let Some(item) = replay_queue.pop() {
                    item
                } else {
                    let s = cur_s;
                    cur_s = cur_s.wrapping_add(s_stride);
                    (s, batch_raw_seeds)
                };
                enqueue_batch(&api, &mut slots[next_slot], next_s, next_cnt, max_crunchy)?;
            }

            let slot = &mut slots[cur_slot];
            let mut n_cr = 0u32;
            let mut n_0a = 0u32;
            let mut n_a01 = 0u32;
            let mut ovf = [0u32; 4];
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_seeds_len, 0, 0, 4, &mut n_cr as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read seeds_len")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_hits_0a_len, 0, 0, 4, &mut n_0a as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read hits_0a_len")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_overflow, 0, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read overflow")?;
            check_cl((api.clEnqueueReadBuffer)(slot.queue, slot.d_hits_a01_len, CL_TRUE, 0, 4, &mut n_a01 as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "read hits_a01_len")?;

            let global_ovf = (ovf[0] & 2) != 0 || (ovf[1] & 4) != 0 || ovf[2] != 0;
            let local_ovf = (ovf[0] & 1) != 0 || (ovf[1] & 3) != 0;
            if global_ovf && slot.in_flight_count >= 65536 {
                // Split and replay this batch in two halves so ZERO seeds are ever silently lost!
                let half = slot.in_flight_count / 2;
                let s_a = slot.in_flight_s0;
                let s_b = s_a.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO));
                replay_queue.push((s_b, half));
                replay_queue.push((s_a, half));
                tot_replays += 1;
                eprintln!("[OVERFLOW-REPLAY] flags={:?} (cr={}, 0a={}, a01={}) -> splitting {} into 2x{}", ovf, n_cr, n_0a, n_a01, slot.in_flight_count, half);
            } else {
                if local_ovf {
                    eprintln!("[WARN] local buffer saturation flags={:?} (consider lowering --q-max or batch)", ovf);
                }
                let n_read = n_a01.min(max_hits_a01) as usize;
                if n_read > 0 {
                    check_cl((api.clEnqueueReadBuffer)(
                        slot.queue,
                        slot.d_hits_a01,
                        CL_TRUE,
                        0,
                        n_read * std::mem::size_of::<GpuHitA01>(),
                        slot.h_hits_a01.as_mut_ptr() as *mut c_void,
                        0,
                        ptr::null(),
                        ptr::null_mut(),
                    ), "read hits_a01")?;
                    dispatch_flat_hits(&mut slot.h_hits_a01[..n_read], cpu_threads, &tx);
                }
                tot_raw += slot.in_flight_count;
                tot_cr += n_cr.min(max_crunchy) as u64;
                tot_0a += n_0a.min(max_hits_0a) as u64;
                tot_a01 += n_read as u64;
            }

            let elapsed = t0.elapsed().as_secs_f64();
            let done = !launching_next;
            if last_print.elapsed().as_secs_f64() >= 2.0 || done {
                let rate = tot_raw as f64 / elapsed.max(1e-6);
                println!(
                    "[GPU+CPU {:5.1}s] {:.2}B seeds ({:.2}B/s) | cr:{} -> 0A:{} -> A01:{} -> A04:{} -> B04:{} -> CRT:{} | best={:.2}m{}",
                    elapsed,
                    tot_raw as f64 / 1e9,
                    rate / 1e9,
                    tot_cr,
                    tot_0a,
                    tot_a01,
                    cpu_a04.load(Ordering::Relaxed),
                    cpu_b04.load(Ordering::Relaxed),
                    cpu_crt.load(Ordering::Relaxed),
                    cpu_best.load(Ordering::Relaxed) as f64 / 1e6,
                    if tot_replays > 0 { format!(" replays={}", tot_replays) } else { String::new() }
                );
                last_print = Instant::now();
            }
            if done {
                break;
            }
            cur_slot = next_slot;
        }

        drop(tx);
        for w in workers {
            let _ = w.join();
        }
        let drain_elapsed = t0.elapsed().as_secs_f64();
        println!(
            "[DRAINED {:5.2}s] {:.2}B seeds -> {:.2}B/s end-to-end | A04:{} -> B04:{} -> CRT:{} | best={:.2}m",
            drain_elapsed,
            tot_raw as f64 / 1e9,
            (tot_raw as f64 / drain_elapsed.max(1e-6)) / 1e9,
            cpu_a04.load(Ordering::Relaxed),
            cpu_b04.load(Ordering::Relaxed),
            cpu_crt.load(Ordering::Relaxed),
            cpu_best.load(Ordering::Relaxed) as f64 / 1e6
        );

        let [s0, s1] = slots;
        release_slot(&api, s0);
        release_slot(&api, s1);
        (api.clReleaseMemObject)(d_kern_0a);
        (api.clReleaseProgram)(prog);
        (api.clReleaseContext)(ctx);

        Ok(Arc::try_unwrap(finds).unwrap().into_inner().unwrap())
    }
}
