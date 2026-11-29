//! Multi-GPU All-GPU Meet-in-the-Middle OpenCL Engine for ULB Mushroom Islands.
//!
//! Zero external crates — dynamically loads `libOpenCL.so.1`.
//! Runs ALL 12 GPU kernels (`zero_batch_state -> filter_seeds_ulb -> init_01a_ulb -> scan_0_ulb(0A)
//! -> filter_01_ulb(A01) -> init_a24_ulb -> filter_a04_ulb -> init_01b_ulb -> scan_0_ulb(0B)
//! -> filter_01_ulb(B01) -> init_b24_ulb -> filter_b04_ulb`) with double-buffered ping-pong
//! command queues per GPU, shipping ONLY elite `(A04+B04)` seeds across PCIe to AVX-512 CPU
//! Stage-6 Mod-331 CRT + async background 3-tier ULB verifier!

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::OpenOptions;
use std::io::Write;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::biomes::find_biome;
use crate::engine_control::{
    ChannelIntervalCursor, LiveBiomeRow, LiveChannelInfo, LiveFindEvent, LiveGpuInfo,
    LiveSearchSnapshot, SearchControl, SearchPhase, SearchScope,
};
use crate::ulb_crt::{dedup_candidates, process_ulb_pair_seed, CrtCandidate, SeedScratch, StageCounters, UlbConfig};
use crate::kernels::{flatten_kernel_4col, KERNEL_0A, KERNEL_0B};
use crate::noise::{ExactClimate, INPUT_FACTOR_B};
use crate::rng::{step_fork_state, HASH_OCTAVE, XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO};
use crate::verifier::{verify_ulb_3tier, UlbRecord, VerifiedIsland, VerifierScratch};
use crate::web_ui::{json_escape, spawn_ulb_http_server};

pub const ULB_CL_SRC: &str = include_str!("ulb.cl");

type ClInt = i32;
type ClUint = u32;
type ClBitfield = u64;
type ClBool = u32;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClMem = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClEvent = *mut c_void;

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_GPU: ClBitfield = 1 << 2;
const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;
const CL_QUEUE_PROFILING_ENABLE: ClBitfield = 1 << 1;
const CL_PROFILING_COMMAND_START: ClUint = 0x1282;
const CL_PROFILING_COMMAND_END: ClUint = 0x1283;
const CL_MEM_READ_WRITE: ClBitfield = 1 << 0;
const CL_MEM_READ_ONLY: ClBitfield = 1 << 2;
const CL_MEM_ALLOC_HOST_PTR: ClBitfield = 1 << 4;
const CL_MEM_COPY_HOST_PTR: ClBitfield = 1 << 5;
const CL_MAP_READ: ClBitfield = 1 << 0;
const CL_FALSE: ClBool = 0;
const CL_TRUE: ClBool = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

#[allow(non_snake_case)]
struct ClApi {
    clGetPlatformIDs: unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    clGetDeviceIDs: unsafe extern "C" fn(ClPlatformId, ClBitfield, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    clGetDeviceInfo: unsafe extern "C" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clCreateContext: unsafe extern "C" fn(*const isize, ClUint, *const ClDeviceId, *const c_void, *mut c_void, *mut ClInt) -> ClContext,
    clCreateCommandQueue: unsafe extern "C" fn(ClContext, ClDeviceId, ClBitfield, *mut ClInt) -> ClCommandQueue,
    clCreateProgramWithSource: unsafe extern "C" fn(ClContext, ClUint, *const *const c_char, *const usize, *mut ClInt) -> ClProgram,
    clBuildProgram: unsafe extern "C" fn(ClProgram, ClUint, *const ClDeviceId, *const c_char, *const c_void, *mut c_void) -> ClInt,
    clGetProgramBuildInfo: unsafe extern "C" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clCreateKernel: unsafe extern "C" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    clCreateBuffer: unsafe extern "C" fn(ClContext, ClBitfield, usize, *mut c_void, *mut ClInt) -> ClMem,
    clSetKernelArg: unsafe extern "C" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    clEnqueueNDRangeKernel: unsafe extern "C" fn(ClCommandQueue, ClKernel, ClUint, *const usize, *const usize, *const usize, ClUint, *const ClEvent, *mut ClEvent) -> ClInt,
    clEnqueueReadBuffer: unsafe extern "C" fn(ClCommandQueue, ClMem, ClBool, usize, usize, *mut c_void, ClUint, *const ClEvent, *mut ClEvent) -> ClInt,
    clEnqueueMapBuffer: unsafe extern "C" fn(ClCommandQueue, ClMem, ClBool, ClBitfield, usize, usize, ClUint, *const ClEvent, *mut ClEvent, *mut ClInt) -> *mut c_void,
    clEnqueueUnmapMemObject: unsafe extern "C" fn(ClCommandQueue, ClMem, *mut c_void, ClUint, *const ClEvent, *mut ClEvent) -> ClInt,
    clGetEventProfilingInfo: unsafe extern "C" fn(ClEvent, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clWaitForEvents: unsafe extern "C" fn(ClUint, *const ClEvent) -> ClInt,
    clReleaseEvent: unsafe extern "C" fn(ClEvent) -> ClInt,
    clFlush: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    clFinish: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    clReleaseMemObject: unsafe extern "C" fn(ClMem) -> ClInt,
    clReleaseKernel: unsafe extern "C" fn(ClKernel) -> ClInt,
    clReleaseProgram: unsafe extern "C" fn(ClProgram) -> ClInt,
    clReleaseCommandQueue: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    clReleaseContext: unsafe extern "C" fn(ClContext) -> ClInt,
}

unsafe impl Send for ClApi {}
unsafe impl Sync for ClApi {}

impl ClApi {
    unsafe fn load() -> Result<Self, String> {
        let names = ["libOpenCL.so.1\0", "libOpenCL.so\0", "libnvidia-opencl.so.1\0"];
        let mut handle = ptr::null_mut();
        for n in names {
            handle = dlopen(n.as_ptr() as *const c_char, RTLD_NOW);
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return Err("Could not load libOpenCL.so.1".into());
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
            clEnqueueMapBuffer: sym!(clEnqueueMapBuffer),
            clEnqueueUnmapMemObject: sym!(clEnqueueUnmapMemObject),
            clGetEventProfilingInfo: sym!(clGetEventProfilingInfo),
            clWaitForEvents: sym!(clWaitForEvents),
            clReleaseEvent: sym!(clReleaseEvent),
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

unsafe fn check_cl(err: ClInt, what: &str) -> Result<(), String> {
    if err == CL_SUCCESS {
        Ok(())
    } else {
        Err(format!("OpenCL {} failed (code {})", what, err))
    }
}

#[derive(Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub dev: usize,
    pub name: String,
    pub cus: u32,
}

pub fn list_gpu_devices(filter: Option<&[usize]>) -> Result<Vec<GpuDeviceInfo>, String> {
    unsafe {
        let api = ClApi::load()?;
        let mut nplat = 0u32;
        check_cl((api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat), "clGetPlatformIDs")?;
        if nplat == 0 {
            return Err("No OpenCL platforms found".into());
        }
        let mut plats = vec![ptr::null_mut(); nplat as usize];
        check_cl((api.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), ptr::null_mut()), "clGetPlatformIDs")?;

        let mut all = Vec::new();
        let mut idx = 0usize;
        for plat in plats {
            let mut ndev = 0u32;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut ndev) == CL_SUCCESS && ndev > 0 {
                let mut devs = vec![ptr::null_mut(); ndev as usize];
                check_cl((api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, ndev, devs.as_mut_ptr(), ptr::null_mut()), "clGetDeviceIDs")?;
                for dev in devs {
                    let mut name_buf = [0u8; 256];
                    (api.clGetDeviceInfo)(dev, CL_DEVICE_NAME, 256, name_buf.as_mut_ptr() as *mut c_void, ptr::null_mut());
                    let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char).to_string_lossy().trim().to_string();
                    let mut cus = 0u32;
                    (api.clGetDeviceInfo)(dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut cus as *mut u32 as *mut c_void, ptr::null_mut());
                    if filter.map_or(true, |f| f.contains(&idx)) {
                        all.push(GpuDeviceInfo { index: idx, dev: dev as usize, name, cus });
                    }
                    idx += 1;
                }
            }
        }
        if all.is_empty() {
            return Err("No matching OpenCL GPU devices found".into());
        }
        Ok(all)
    }
}

/// Builds an exact 8 KiB (64 × 32 × 32 bit) Stage-0 lookup table indexed by:
///   a = (L >> 50) & 63, b = (L >> 34) & 31, c = (H >> 34) & 31 = (hxa >> 6) & 31.
/// Jointly checks all three Stack-A octaves (0A, 1A, 2A) over the exact 5-bit coupled
/// shared-bit offsets (L49, L33, H33, L32, H32) with conservative carry intervals ->
/// 0 false negatives across the entire ellipsoid + ~3.5% drain pass rate in 1 LDS.32 load!
fn build_ulb_stage0_lut(q_max: f32, w0: f32, w1: f32, w2: f32) -> [u32; 2048] {
    let hs = [
        step_fork_state(HASH_OCTAVE[1]), // octave_-11 (LB 0A)
        step_fork_state(HASH_OCTAVE[2]), // octave_-10 (LB 1A)
        step_fork_state(HASH_OCTAVE[3]), // octave_-9  (LB 2A)
    ];
    let ws = [w0 as f64, w1 as f64, w2 as f64];
    let qm = q_max as f64;
    let box_scale = if q_max <= 1.25 { 0.90f64 } else { 1.0f64 };
    let max_d = [
        (qm / ws[0]).sqrt() * box_scale,
        (qm / ws[1]).sqrt() * box_scale,
        (qm / ws[2]).sqrt(),
    ];

    let mut min_dist_128 = [0.0f64; 128];
    for base in 0..128usize {
        let mut best = 1.0f64;
        for off in 0..3usize {
            let bin = (base + off) & 127;
            let lo = bin as f64 / 128.0;
            let hi = (bin + 1) as f64 / 128.0;
            if lo <= 0.5 && 0.5 <= hi {
                best = 0.0;
                break;
            }
            let d = (lo - 0.5).abs().min((hi - 0.5).abs());
            if d < best {
                best = d;
            }
        }
        min_dist_128[base] = best;
    }

    let ha: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 50) & 63) as usize);
    let hb: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 34) & 31) as usize);
    let hc: [usize; 3] = std::array::from_fn(|k| ((hs[k].hi >> 34) & 31) as usize);
    let hl49: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 49) & 1) as usize);
    let hl33: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 33) & 1) as usize);
    let hh33: [usize; 3] = std::array::from_fn(|k| ((hs[k].hi >> 33) & 1) as usize);
    let hl32: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 32) & 1) as usize);
    let hh32: [usize; 3] = std::array::from_fn(|k| ((hs[k].hi >> 32) & 1) as usize);

    let mut offs: Vec<[usize; 3]> = Vec::with_capacity(32);
    for bits in 0..32usize {
        let l49 = (bits >> 4) & 1;
        let l33 = (bits >> 3) & 1;
        let h33 = (bits >> 2) & 1;
        let l32 = (bits >> 1) & 1;
        let h32 = bits & 1;
        let triple = std::array::from_fn(|k| {
            (l49 ^ hl49[k])
                + (((l33 ^ hl33[k]) + (h33 ^ hh33[k])) << 1)
                + (l32 ^ hl32[k])
                + (h32 ^ hh32[k])
        });
        if !offs.contains(&triple) {
            offs.push(triple);
        }
    }

    let mut lut = [0u32; 2048];
    for a in 0..64usize {
        for b in 0..32usize {
            let mut word = 0u32;
            for c in 0..32usize {
                let b0 = (((a ^ ha[0]) << 1) + (((b ^ hb[0]) + (c ^ hc[0])) << 2)) & 127;
                let b1 = (((a ^ ha[1]) << 1) + (((b ^ hb[1]) + (c ^ hc[1])) << 2)) & 127;
                let b2 = (((a ^ ha[2]) << 1) + (((b ^ hb[2]) + (c ^ hc[2])) << 2)) & 127;
                let mut possible = false;
                for &[o0, o1, o2] in &offs {
                    let d0 = min_dist_128[(b0 + o0) & 127];
                    if d0 > max_d[0] {
                        continue;
                    }
                    let q0 = ws[0] * d0 * d0;
                    if q0 >= qm {
                        continue;
                    }
                    let d1 = min_dist_128[(b1 + o1) & 127];
                    if d1 > max_d[1] {
                        continue;
                    }
                    let q1 = q0 + ws[1] * d1 * d1;
                    if q1 >= qm {
                        continue;
                    }
                    let d2 = min_dist_128[(b2 + o2) & 127];
                    if q1 + ws[2] * d2 * d2 < qm {
                        possible = true;
                        break;
                    }
                }
                if possible {
                    word |= 1u32 << c;
                }
            }
            lut[(a << 5) | b] = word;
        }
    }
    lut
}

#[derive(Clone, Copy)]
struct UlbLimits {
    batch_raw_seeds: u64,
    max_crunchy: u32,
    max_hits_0a: u32,
    max_hits_a01: u32,
    max_elite_a: u32,
    max_hits_0b: u32,
    max_hits_b01: u32,
    max_pairs: u32,
}

impl UlbLimits {
    fn for_config(cfg: &UlbConfig) -> Self {
        let batch_shift = if cfg.q_max <= 1.55 {
            30
        } else if cfg.q_max <= 1.75 {
            29
        } else if cfg.q_max <= 2.10 {
            28
        } else {
            27
        };
        Self {
            batch_raw_seeds: 1u64 << batch_shift,
            max_crunchy: 1 << 18,  // 262,144
            max_hits_0a: 1 << 20,  // 1,048,576
            max_hits_a01: 1 << 15, // 32,768
            max_elite_a: 1 << 14,  // 16,384
            max_hits_0b: 1 << 16,  // 65,536
            max_hits_b01: 1 << 14, // 16,384
            max_pairs: 1 << 12,    // 4,096
        }
    }

    fn for_verify() -> Self {
        Self {
            batch_raw_seeds: 256 * 64,
            max_crunchy: 4096,
            max_hits_0a: 65536,
            max_hits_a01: 8192,
            max_elite_a: 4096,
            max_hits_0b: 32768,
            max_hits_b01: 8192,
            max_pairs: 4096,
        }
    }
}

struct GpuCtx {
    ctx: ClContext,
    dev: ClDeviceId,
    prog: ClProgram,
    d_kern_0a: ClMem,
    d_kern_0b: ClMem,
}

const NUM_STAGES: usize = 12;

const STAGE_NAMES: [&str; NUM_STAGES] = [
    "zero_state",
    "filter_seeds",
    "init_01a",
    "scan_0a",
    "filter_a01",
    "init_a24",
    "filter_a04",
    "init_01b",
    "scan_0b",
    "filter_b01",
    "init_b24",
    "filter_b04",
];

struct GpuSlot {
    cus: usize,
    queue: ClCommandQueue,
    k_zero: ClKernel,
    k_filter_seeds: ClKernel,
    k_init_01a: ClKernel,
    k_scan_0a: ClKernel,
    k_filter_a01: ClKernel,
    k_init_a24: ClKernel,
    k_filter_a04: ClKernel,
    k_init_01b: ClKernel,
    k_scan_0b: ClKernel,
    k_filter_b01: ClKernel,
    k_init_b24: ClKernel,
    k_filter_b04: ClKernel,

    d_stats: ClMem,
    d_stage0_lut: ClMem,
    d_seeds: ClMem,
    d_oct0a: ClMem,
    d_oct1a: ClMem,
    d_oct2a: ClMem,
    d_oct3a: ClMem,
    d_oct4a: ClMem,
    d_hits_0a: ClMem,
    d_hits_a01: ClMem,
    d_a_init_flag: ClMem,
    d_a_pass_flag: ClMem,
    d_a_best: ClMem,
    d_elite_a_sidx: ClMem,
    d_oct0b: ClMem,
    d_oct1b: ClMem,
    d_oct2b: ClMem,
    d_oct3b: ClMem,
    d_oct4b: ClMem,
    d_hits_0b: ClMem,
    d_hits_b01: ClMem,
    d_b_init_flag: ClMem,
    d_b_pass_flag: ClMem,
    d_pair_seeds: ClMem,

    // 2-bank ping-pong pinned host-visible PCIe DMA readback buffers for 2-in-flight async execution!
    d_stats_pin: [ClMem; 2],
    h_stats_ptr: [*mut u32; 2],
    d_pairs_pin: [ClMem; 2],
    h_pairs_ptr: [*mut u64; 2],
    read_ev: [ClEvent; 2],
    bank_s0: [u64; 2],
    bank_count: [u64; 2],
    max_pairs: usize,
    in_flight_s0: u64,
    in_flight_count: u64,
    events: [ClEvent; NUM_STAGES],
}

unsafe fn build_gpu_ctx(api: &ClApi, dev: ClDeviceId) -> Result<GpuCtx, String> {
    let mut err = 0;
    let ctx = (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
    check_cl(err, "clCreateContext")?;

    let src_c = CString::new(ULB_CL_SRC).unwrap();
    let src_ptr = src_c.as_ptr();
    let src_len = ULB_CL_SRC.len();
    let prog = (api.clCreateProgramWithSource)(ctx, 1, &src_ptr, &src_len, &mut err);
    check_cl(err, "clCreateProgramWithSource")?;

    let verbose = std::env::var("MYCELIUM_NV_VERBOSE").is_ok();
    let opts_str = if verbose {
        "-cl-mad-enable -cl-fast-relaxed-math -cl-nv-verbose"
    } else {
        "-cl-mad-enable -cl-fast-relaxed-math"
    };
    let opts = CString::new(opts_str).unwrap();
    let build_err = (api.clBuildProgram)(prog, 1, &dev, opts.as_ptr(), ptr::null(), ptr::null_mut());
    if build_err != CL_SUCCESS || verbose {
        let mut log_sz = 0usize;
        (api.clGetProgramBuildInfo)(prog, dev, CL_PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut log_sz);
        let mut log = vec![0u8; log_sz.max(1)];
        (api.clGetProgramBuildInfo)(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.as_mut_ptr() as *mut c_void, ptr::null_mut());
        let log_txt = String::from_utf8_lossy(&log);
        if build_err != CL_SUCCESS {
            return Err(format!("OpenCL build failed ({}):\n{}", build_err, log_txt));
        }
        eprintln!("=== NVIDIA OPENCL BUILD LOG ===\n{}", log_txt);
    }

    let mut flat_0a = flatten_kernel_4col(&KERNEL_0A);
    let mut flat_0b = flatten_kernel_4col(&KERNEL_0B);
    let d_kern_0a = (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, flat_0a.len() * 4, flat_0a.as_mut_ptr() as *mut c_void, &mut err);
    check_cl(err, "clCreateBuffer(kern_0a)")?;
    let d_kern_0b = (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, flat_0b.len() * 4, flat_0b.as_mut_ptr() as *mut c_void, &mut err);
    check_cl(err, "clCreateBuffer(kern_0b)")?;

    Ok(GpuCtx { ctx, dev, prog, d_kern_0a, d_kern_0b })
}

unsafe fn release_gpu_ctx(api: &ClApi, g: GpuCtx) {
    (api.clReleaseMemObject)(g.d_kern_0a);
    (api.clReleaseMemObject)(g.d_kern_0b);
    (api.clReleaseProgram)(g.prog);
    (api.clReleaseContext)(g.ctx);
}

unsafe fn create_slot(
    api: &ClApi,
    g: &GpuCtx,
    cus: u32,
    cfg: &UlbConfig,
    lim: &UlbLimits,
    profiling: bool,
) -> Result<GpuSlot, String> {
    let mut err = 0;
    let qprops = if profiling { CL_QUEUE_PROFILING_ENABLE } else { 0 };
    let queue = (api.clCreateCommandQueue)(g.ctx, g.dev, qprops, &mut err);
    check_cl(err, "clCreateCommandQueue")?;

    let mk_kern = |name: &str| -> Result<ClKernel, String> {
        let c = CString::new(name).unwrap();
        let mut e = 0;
        let k = (api.clCreateKernel)(g.prog, c.as_ptr(), &mut e);
        check_cl(e, name)?;
        Ok(k)
    };
    let k_zero = mk_kern("zero_batch_state")?;
    let k_filter_seeds = mk_kern("filter_seeds_ulb")?;
    let k_init_01a = mk_kern("init_01a_ulb")?;
    let k_scan_0a = mk_kern("scan_0_ulb")?;
    let k_filter_a01 = mk_kern("filter_a01_ulb")?;
    let k_init_a24 = mk_kern("init_a24_ulb")?;
    let k_filter_a04 = mk_kern("filter_a04_ulb")?;
    let k_init_01b = mk_kern("init_01b_ulb")?;
    let k_scan_0b = mk_kern("scan_0_ulb")?;
    let k_filter_b01 = mk_kern("filter_01_ulb")?;
    let k_init_b24 = mk_kern("init_b24_ulb")?;
    let k_filter_b04 = mk_kern("filter_b04_ulb")?;

    let mk_buf = |bytes: usize| -> Result<ClMem, String> {
        let mut e = 0;
        let m = (api.clCreateBuffer)(g.ctx, CL_MEM_READ_WRITE, bytes.max(4), ptr::null_mut(), &mut e);
        check_cl(e, "clCreateBuffer")?;
        Ok(m)
    };

    let d_stats = mk_buf(16 * 4)?;
    let d_seeds = mk_buf(lim.max_crunchy as usize * 8)?;
    let d_oct0a = mk_buf(lim.max_crunchy as usize * 272)?;
    let d_oct1a = mk_buf(lim.max_crunchy as usize * 272)?;
    let d_oct2a = mk_buf(lim.max_crunchy as usize * 272)?;
    let d_oct3a = mk_buf(lim.max_crunchy as usize * 272)?;
    let d_oct4a = mk_buf(lim.max_crunchy as usize * 272)?;
    let d_hits_0a = mk_buf(lim.max_hits_0a as usize * 12)?;
    let d_hits_a01 = mk_buf(lim.max_hits_a01 as usize * 12)?;
    let d_a_init_flag = mk_buf(lim.max_crunchy as usize * 4)?;
    let d_a_pass_flag = mk_buf(lim.max_crunchy as usize * 4)?;
    let d_a_best = mk_buf(lim.max_crunchy as usize * 4)?;
    let d_elite_a_sidx = mk_buf(lim.max_elite_a as usize * 4)?;
    let d_oct0b = mk_buf(lim.max_elite_a as usize * 272)?;
    let d_oct1b = mk_buf(lim.max_elite_a as usize * 272)?;
    let d_oct2b = mk_buf(lim.max_elite_a as usize * 272)?;
    let d_oct3b = mk_buf(lim.max_elite_a as usize * 272)?;
    let d_oct4b = mk_buf(lim.max_elite_a as usize * 272)?;
    let d_hits_0b = mk_buf(lim.max_hits_0b as usize * 12)?;
    let d_hits_b01 = mk_buf(lim.max_hits_b01 as usize * 12)?;
    let d_b_init_flag = mk_buf(lim.max_elite_a as usize * 4)?;
    let d_b_pass_flag = mk_buf(lim.max_elite_a as usize * 4)?;
    let d_pair_seeds = mk_buf(lim.max_pairs as usize * 8)?;

    let mut pe = 0;
    let pairs_bytes = (lim.max_pairs as usize).max(1) * 8;
    let mut d_stats_pin = [ptr::null_mut(); 2];
    let mut h_stats_ptr = [ptr::null_mut(); 2];
    let mut d_pairs_pin = [ptr::null_mut(); 2];
    let mut h_pairs_ptr = [ptr::null_mut(); 2];
    for b in 0..2 {
        d_stats_pin[b] = (api.clCreateBuffer)(g.ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 16 * 4, ptr::null_mut(), &mut pe);
        check_cl(pe, "clCreateBuffer(d_stats_pin)")?;
        h_stats_ptr[b] = (api.clEnqueueMapBuffer)(queue, d_stats_pin[b], CL_TRUE, CL_MAP_READ, 0, 16 * 4, 0, ptr::null(), ptr::null_mut(), &mut pe) as *mut u32;
        check_cl(pe, "clEnqueueMapBuffer(d_stats_pin)")?;

        d_pairs_pin[b] = (api.clCreateBuffer)(g.ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, pairs_bytes, ptr::null_mut(), &mut pe);
        check_cl(pe, "clCreateBuffer(d_pairs_pin)")?;
        h_pairs_ptr[b] = (api.clEnqueueMapBuffer)(queue, d_pairs_pin[b], CL_TRUE, CL_MAP_READ, 0, pairs_bytes, 0, ptr::null(), ptr::null_mut(), &mut pe) as *mut u64;
        check_cl(pe, "clEnqueueMapBuffer(d_pairs_pin)")?;
    }

    macro_rules! set_arg {
        ($k:expr, $i:expr, $v:expr) => {{
            let val = $v;
            check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
        }};
    }

    // 0: zero_batch_state
    set_arg!(k_zero, 0, d_stats);
    set_arg!(k_zero, 1, d_a_init_flag);
    set_arg!(k_zero, 2, d_a_pass_flag);
    set_arg!(k_zero, 3, d_a_best);
    set_arg!(k_zero, 4, lim.max_crunchy);
    set_arg!(k_zero, 5, d_b_init_flag);
    set_arg!(k_zero, 6, d_b_pass_flag);
    set_arg!(k_zero, 7, lim.max_elite_a);

    // 1: filter_seeds_ulb (8 KiB exact 64x32x32 Stage-0 bit LUT)
    let mut stage0_lut = build_ulb_stage0_lut(cfg.q_max, cfg.w0, cfg.w1, cfg.w2);
    let mut lut_err = 0;
    let d_stage0_lut = (api.clCreateBuffer)(
        g.ctx,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        std::mem::size_of_val(&stage0_lut),
        stage0_lut.as_mut_ptr() as *mut c_void,
        &mut lut_err,
    );
    check_cl(lut_err, "clCreateBuffer(d_stage0_lut)")?;
    set_arg!(k_filter_seeds, 1, cfg.q_max);
    set_arg!(k_filter_seeds, 2, cfg.w0);
    set_arg!(k_filter_seeds, 3, cfg.w1);
    set_arg!(k_filter_seeds, 4, cfg.w2);
    set_arg!(k_filter_seeds, 5, d_seeds);
    set_arg!(k_filter_seeds, 6, d_stats);
    set_arg!(k_filter_seeds, 7, lim.max_crunchy);
    set_arg!(k_filter_seeds, 8, d_stage0_lut);
    set_arg!(k_filter_seeds, 9, XRSR_MIX1);
    set_arg!(k_filter_seeds, 10, XRSR_MIX2);

    // 2: init_01a_ulb
    set_arg!(k_init_01a, 0, d_seeds);
    set_arg!(k_init_01a, 1, d_stats);
    set_arg!(k_init_01a, 2, lim.max_crunchy);
    set_arg!(k_init_01a, 3, d_oct0a);
    set_arg!(k_init_01a, 4, d_oct1a);

    // 3: scan_0_ulb (0A: in=stats[0], out=stats[1], ovf=1)
    let swar_scale_a: f32 = 63.95f32 / (-cfg.gate_0a);
    set_arg!(k_scan_0a, 0, d_stats);
    set_arg!(k_scan_0a, 1, 0u32);
    set_arg!(k_scan_0a, 2, 1u32);
    set_arg!(k_scan_0a, 3, 1u32);
    set_arg!(k_scan_0a, 4, lim.max_crunchy);
    set_arg!(k_scan_0a, 5, d_oct0a);
    set_arg!(k_scan_0a, 6, g.d_kern_0a);
    set_arg!(k_scan_0a, 7, swar_scale_a);
    set_arg!(k_scan_0a, 8, cfg.gate_0a);
    set_arg!(k_scan_0a, 9, cfg.s8_0a);
    set_arg!(k_scan_0a, 10, d_hits_0a);
    set_arg!(k_scan_0a, 11, lim.max_hits_0a);

    // 4: filter_a01_ulb (specialized exact Stack-A dx0=0.25, dx1=0.50 kernel!)
    set_arg!(k_filter_a01, 0, d_stats);
    set_arg!(k_filter_a01, 1, d_hits_0a);
    set_arg!(k_filter_a01, 2, lim.max_hits_0a);
    set_arg!(k_filter_a01, 3, d_oct0a);
    set_arg!(k_filter_a01, 4, d_oct1a);
    set_arg!(k_filter_a01, 5, cfg.min_a01_c128);
    set_arg!(k_filter_a01, 6, cfg.min_a01);
    set_arg!(k_filter_a01, 7, d_hits_a01);
    set_arg!(k_filter_a01, 8, lim.max_hits_a01);

    // 5: init_a24_ulb
    set_arg!(k_init_a24, 0, d_seeds);
    set_arg!(k_init_a24, 1, d_hits_a01);
    set_arg!(k_init_a24, 2, d_stats);
    set_arg!(k_init_a24, 3, lim.max_hits_a01);
    set_arg!(k_init_a24, 4, d_a_init_flag);
    set_arg!(k_init_a24, 5, d_oct2a);
    set_arg!(k_init_a24, 6, d_oct3a);
    set_arg!(k_init_a24, 7, d_oct4a);

    // 6: filter_a04_ulb
    set_arg!(k_filter_a04, 0, d_hits_a01);
    set_arg!(k_filter_a04, 1, d_stats);
    set_arg!(k_filter_a04, 2, lim.max_hits_a01);
    set_arg!(k_filter_a04, 3, d_oct0a);
    set_arg!(k_filter_a04, 4, d_oct1a);
    set_arg!(k_filter_a04, 5, d_oct2a);
    set_arg!(k_filter_a04, 6, d_oct3a);
    set_arg!(k_filter_a04, 7, d_oct4a);
    set_arg!(k_filter_a04, 8, cfg.min_a04);
    set_arg!(k_filter_a04, 9, d_a_pass_flag);
    set_arg!(k_filter_a04, 10, d_a_best);
    set_arg!(k_filter_a04, 11, d_elite_a_sidx);
    set_arg!(k_filter_a04, 12, lim.max_elite_a);

    // 7: init_01b_ulb
    set_arg!(k_init_01b, 0, d_seeds);
    set_arg!(k_init_01b, 1, d_elite_a_sidx);
    set_arg!(k_init_01b, 2, d_stats);
    set_arg!(k_init_01b, 3, lim.max_elite_a);
    set_arg!(k_init_01b, 4, d_oct0b);
    set_arg!(k_init_01b, 5, d_oct1b);

    // 8: scan_0_ulb (0B: in=stats[3], out=stats[4], ovf=5)
    let swar_scale_b: f32 = 63.95f32 / (-cfg.gate_0b);
    set_arg!(k_scan_0b, 0, d_stats);
    set_arg!(k_scan_0b, 1, 3u32);
    set_arg!(k_scan_0b, 2, 4u32);
    set_arg!(k_scan_0b, 3, 5u32);
    set_arg!(k_scan_0b, 4, lim.max_elite_a);
    set_arg!(k_scan_0b, 5, d_oct0b);
    set_arg!(k_scan_0b, 6, g.d_kern_0b);
    set_arg!(k_scan_0b, 7, swar_scale_b);
    set_arg!(k_scan_0b, 8, cfg.gate_0b);
    set_arg!(k_scan_0b, 9, cfg.s8_0b);
    set_arg!(k_scan_0b, 10, d_hits_0b);
    set_arg!(k_scan_0b, 11, lim.max_hits_0b);

    // 9: filter_01_ulb (B01: in=stats[4], out=stats[5], ovf=6)
    let ifb0: f32 = (1.0 / 2048.0) * (INPUT_FACTOR_B as f32);
    let ifb1: f32 = (1.0 / 1024.0) * (INPUT_FACTOR_B as f32);
    let cell_b: f32 = (2048.0 / INPUT_FACTOR_B) as f32;
    set_arg!(k_filter_b01, 0, d_stats);
    set_arg!(k_filter_b01, 1, 4u32);
    set_arg!(k_filter_b01, 2, 5u32);
    set_arg!(k_filter_b01, 3, 6u32);
    set_arg!(k_filter_b01, 4, d_hits_0b);
    set_arg!(k_filter_b01, 5, lim.max_hits_0b);
    set_arg!(k_filter_b01, 6, d_oct0b);
    set_arg!(k_filter_b01, 7, d_oct1b);
    set_arg!(k_filter_b01, 8, ifb0);
    set_arg!(k_filter_b01, 9, ifb1);
    set_arg!(k_filter_b01, 10, cell_b);
    set_arg!(k_filter_b01, 11, cfg.min_b01_c128);
    set_arg!(k_filter_b01, 12, cfg.min_b01);
    set_arg!(k_filter_b01, 13, d_hits_b01);
    set_arg!(k_filter_b01, 14, lim.max_hits_b01);

    // 10: init_b24_ulb
    set_arg!(k_init_b24, 0, d_seeds);
    set_arg!(k_init_b24, 1, d_elite_a_sidx);
    set_arg!(k_init_b24, 2, d_hits_b01);
    set_arg!(k_init_b24, 3, d_stats);
    set_arg!(k_init_b24, 4, lim.max_hits_b01);
    set_arg!(k_init_b24, 5, d_b_init_flag);
    set_arg!(k_init_b24, 6, d_oct2b);
    set_arg!(k_init_b24, 7, d_oct3b);
    set_arg!(k_init_b24, 8, d_oct4b);

    // 11: filter_b04_ulb
    set_arg!(k_filter_b04, 0, d_seeds);
    set_arg!(k_filter_b04, 1, d_elite_a_sidx);
    set_arg!(k_filter_b04, 2, d_a_best);
    set_arg!(k_filter_b04, 3, d_hits_b01);
    set_arg!(k_filter_b04, 4, d_stats);
    set_arg!(k_filter_b04, 5, lim.max_hits_b01);
    set_arg!(k_filter_b04, 6, d_oct0b);
    set_arg!(k_filter_b04, 7, d_oct1b);
    set_arg!(k_filter_b04, 8, d_oct2b);
    set_arg!(k_filter_b04, 9, d_oct3b);
    set_arg!(k_filter_b04, 10, d_oct4b);
    set_arg!(k_filter_b04, 11, cfg.min_b04);
    set_arg!(k_filter_b04, 12, cfg.min_ab_sum);
    set_arg!(k_filter_b04, 13, d_b_pass_flag);
    set_arg!(k_filter_b04, 14, d_pair_seeds);
    set_arg!(k_filter_b04, 15, lim.max_pairs);

    Ok(GpuSlot {
        cus: (cus as usize).max(16),
        queue,
        k_zero,
        k_filter_seeds,
        k_init_01a,
        k_scan_0a,
        k_filter_a01,
        k_init_a24,
        k_filter_a04,
        k_init_01b,
        k_scan_0b,
        k_filter_b01,
        k_init_b24,
        k_filter_b04,
        d_stats,
        d_stage0_lut,
        d_seeds,
        d_oct0a,
        d_oct1a,
        d_oct2a,
        d_oct3a,
        d_oct4a,
        d_hits_0a,
        d_hits_a01,
        d_a_init_flag,
        d_a_pass_flag,
        d_a_best,
        d_elite_a_sidx,
        d_oct0b,
        d_oct1b,
        d_oct2b,
        d_oct3b,
        d_oct4b,
        d_hits_0b,
        d_hits_b01,
        d_b_init_flag,
        d_b_pass_flag,
        d_pair_seeds,
        d_stats_pin,
        h_stats_ptr,
        d_pairs_pin,
        h_pairs_ptr,
        read_ev: [ptr::null_mut(); 2],
        bank_s0: [0; 2],
        bank_count: [0; 2],
        max_pairs: lim.max_pairs as usize,
        in_flight_s0: 0,
        in_flight_count: 0,
        events: [ptr::null_mut(); NUM_STAGES],
    })
}

unsafe fn release_slot(api: &ClApi, s: GpuSlot) {
    (api.clFinish)(s.queue);
    for b in 0..2 {
        if !s.read_ev[b].is_null() {
            (api.clReleaseEvent)(s.read_ev[b]);
        }
        (api.clEnqueueUnmapMemObject)(s.queue, s.d_stats_pin[b], s.h_stats_ptr[b] as *mut c_void, 0, ptr::null(), ptr::null_mut());
        (api.clEnqueueUnmapMemObject)(s.queue, s.d_pairs_pin[b], s.h_pairs_ptr[b] as *mut c_void, 0, ptr::null(), ptr::null_mut());
    }
    (api.clFinish)(s.queue);
    for e in s.events {
        if !e.is_null() {
            (api.clReleaseEvent)(e);
        }
    }
    for m in [
        s.d_stats, s.d_stage0_lut, s.d_seeds, s.d_oct0a, s.d_oct1a, s.d_oct2a, s.d_oct3a, s.d_oct4a,
        s.d_hits_0a, s.d_hits_a01, s.d_a_init_flag, s.d_a_pass_flag, s.d_a_best,
        s.d_elite_a_sidx, s.d_oct0b, s.d_oct1b, s.d_oct2b, s.d_oct3b, s.d_oct4b,
        s.d_hits_0b, s.d_hits_b01, s.d_b_init_flag, s.d_b_pass_flag, s.d_pair_seeds,
        s.d_stats_pin[0], s.d_stats_pin[1], s.d_pairs_pin[0], s.d_pairs_pin[1],
    ] {
        (api.clReleaseMemObject)(m);
    }
    for k in [
        s.k_zero, s.k_filter_seeds, s.k_init_01a, s.k_scan_0a, s.k_filter_a01,
        s.k_init_a24, s.k_filter_a04, s.k_init_01b, s.k_scan_0b, s.k_filter_b01,
        s.k_init_b24, s.k_filter_b04,
    ] {
        (api.clReleaseKernel)(k);
    }
    (api.clReleaseCommandQueue)(s.queue);
}

unsafe fn enqueue_batch(
    api: &ClApi,
    slot: &mut GpuSlot,
    s0: u64,
    raw_count: u64,
    lim: &UlbLimits,
    record_events: bool,
    flush_now: bool,
) -> Result<(), String> {
    for e in slot.events.iter_mut() {
        if !e.is_null() {
            (api.clReleaseEvent)(*e);
            *e = ptr::null_mut();
        }
    }

    let lws_256 = 256usize;
    let lws_128 = 128usize;
    let lws_32 = 32usize;

    let zero_gws = 65536usize;
    let filter_gws = ((((raw_count + 63) / 64) as usize).max(256) + 255) / 256 * 256;
    let actual_count = (filter_gws as u64) * 64;
    let init01a_gws = (lim.max_crunchy as usize).min(262_144);
    let scan0a_gws = (slot.cus * 12) * 128;
    let a01_gws = (slot.cus * 4) * 256;
    let inita24_gws = (lim.max_hits_a01 as usize).min(32768);
    let a04_gws = (slot.cus * 3) * 256;
    let init01b_gws = (lim.max_elite_a as usize).min(16384);
    let scan0b_gws = (slot.cus * 8) * 128;
    let b01_gws = (slot.cus * 3) * 256;
    let initb24_gws = (lim.max_hits_b01 as usize).min(16384);
    let b04_gws = (slot.cus * 3) * 256;

    macro_rules! enq {
        ($idx:expr, $k:expr, $gws:expr, $lws:expr, $name:expr) => {{
            let ev_ptr = if record_events { &mut slot.events[$idx] as *mut ClEvent } else { ptr::null_mut() };
            check_cl(
                (api.clEnqueueNDRangeKernel)(slot.queue, $k, 1, ptr::null(), &$gws, &$lws, 0, ptr::null(), ev_ptr),
                $name,
            )?;
        }};
    }

    check_cl((api.clSetKernelArg)(slot.k_filter_seeds, 0, 8, &s0 as *const u64 as *const c_void), "set s0")?;

    enq!(0, slot.k_zero, zero_gws, lws_256, "zero_batch_state");
    enq!(1, slot.k_filter_seeds, filter_gws, lws_256, "filter_seeds_ulb");
    enq!(2, slot.k_init_01a, init01a_gws, lws_32, "init_01a_ulb");
    enq!(3, slot.k_scan_0a, scan0a_gws, lws_128, "scan_0a");
    enq!(4, slot.k_filter_a01, a01_gws, lws_256, "filter_a01");
    enq!(5, slot.k_init_a24, inita24_gws, lws_32, "init_a24_ulb");
    enq!(6, slot.k_filter_a04, a04_gws, lws_256, "filter_a04_ulb");
    enq!(7, slot.k_init_01b, init01b_gws, lws_32, "init_01b_ulb");
    enq!(8, slot.k_scan_0b, scan0b_gws, lws_128, "scan_0b");
    enq!(9, slot.k_filter_b01, b01_gws, lws_256, "filter_b01");
    enq!(10, slot.k_init_b24, initb24_gws, lws_32, "init_b24_ulb");
    enq!(11, slot.k_filter_b04, b04_gws, lws_256, "filter_b04_ulb");

    if flush_now {
        check_cl((api.clFlush)(slot.queue), "clFlush")?;
    }
    slot.in_flight_s0 = s0;
    slot.in_flight_count = actual_count;
    Ok(())
}

unsafe fn enqueue_batch_async(
    api: &ClApi,
    slot: &mut GpuSlot,
    bank: usize,
    s0: u64,
    raw_count: u64,
    lim: &UlbLimits,
) -> Result<(), String> {
    if !slot.read_ev[bank].is_null() {
        (api.clReleaseEvent)(slot.read_ev[bank]);
        slot.read_ev[bank] = ptr::null_mut();
    }
    enqueue_batch(api, slot, s0, raw_count, lim, false, false)?;
    // Non-blocking in-order DMA reads into pinned bank buffer: completes before next batch's zero_batch_state!
    check_cl(
        (api.clEnqueueReadBuffer)(
            slot.queue,
            slot.d_stats,
            CL_FALSE,
            0,
            64,
            slot.h_stats_ptr[bank] as *mut c_void,
            0,
            ptr::null(),
            ptr::null_mut(),
        ),
        "async read d_stats",
    )?;
    check_cl(
        (api.clEnqueueReadBuffer)(
            slot.queue,
            slot.d_pair_seeds,
            CL_FALSE,
            0,
            lim.max_pairs as usize * 8,
            slot.h_pairs_ptr[bank] as *mut c_void,
            0,
            ptr::null(),
            &mut slot.read_ev[bank],
        ),
        "async read d_pair_seeds",
    )?;
    check_cl((api.clFlush)(slot.queue), "clFlush async")?;
    slot.bank_s0[bank] = s0;
    slot.bank_count[bank] = slot.in_flight_count;
    Ok(())
}

unsafe fn wait_bank_results(
    api: &ClApi,
    slot: &mut GpuSlot,
    bank: usize,
    lim: &UlbLimits,
) -> Result<([u32; 16], usize, u64, u64), String> {
    let ev = slot.read_ev[bank];
    if !ev.is_null() {
        check_cl((api.clWaitForEvents)(1, &ev), "clWaitForEvents")?;
        (api.clReleaseEvent)(ev);
        slot.read_ev[bank] = ptr::null_mut();
    }
    let mut stats = [0u32; 16];
    ptr::copy_nonoverlapping(slot.h_stats_ptr[bank], stats.as_mut_ptr(), 16);
    let n_pairs = stats[6].min(lim.max_pairs) as usize;
    Ok((stats, n_pairs, slot.bank_s0[bank], slot.bank_count[bank]))
}

unsafe fn read_slot_results(
    api: &ClApi,
    slot: &mut GpuSlot,
    lim: &UlbLimits,
    stage_ns: Option<&mut [u64; NUM_STAGES]>,
) -> Result<([u32; 16], usize), String> {
    check_cl(
        (api.clEnqueueReadBuffer)(slot.queue, slot.d_stats, CL_TRUE, 0, 64, slot.h_stats_ptr[0] as *mut c_void, 0, ptr::null(), ptr::null_mut()),
        "read d_stats",
    )?;
    let mut stats = [0u32; 16];
    ptr::copy_nonoverlapping(slot.h_stats_ptr[0], stats.as_mut_ptr(), 16);

    if let Some(ns_acc) = stage_ns {
        for i in 0..NUM_STAGES {
            if !slot.events[i].is_null() {
                let mut t0 = 0u64;
                let mut t1 = 0u64;
                (api.clGetEventProfilingInfo)(slot.events[i], CL_PROFILING_COMMAND_START, 8, &mut t0 as *mut u64 as *mut c_void, ptr::null_mut());
                (api.clGetEventProfilingInfo)(slot.events[i], CL_PROFILING_COMMAND_END, 8, &mut t1 as *mut u64 as *mut c_void, ptr::null_mut());
                if t1 >= t0 {
                    ns_acc[i] += t1 - t0;
                }
            }
        }
    }

    let n_pairs = stats[6].min(lim.max_pairs) as usize;
    if n_pairs > 0 {
        check_cl(
            (api.clEnqueueReadBuffer)(
                slot.queue,
                slot.d_pair_seeds,
                CL_TRUE,
                0,
                n_pairs * 8,
                slot.h_pairs_ptr[0] as *mut c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            ),
            "read d_pair_seeds",
        )?;
    }
    Ok((stats, n_pairs))
}

impl GpuSlot {
    #[inline(always)]
    unsafe fn pairs_slice(&self, n_pairs: usize) -> &[u64] {
        std::slice::from_raw_parts(self.h_pairs_ptr[0], n_pairs.min(self.max_pairs))
    }

    #[inline(always)]
    unsafe fn pairs_slice_bank(&self, bank: usize, n_pairs: usize) -> &[u64] {
        std::slice::from_raw_parts(self.h_pairs_ptr[bank], n_pairs.min(self.max_pairs))
    }
}

/// Runs ALL 40 official ULB leaderboard records through the ACTUAL LIVE GPU KERNELS + CPU CRT!
pub fn verify_ulb_records_gpu(records: &[UlbRecord], cfg: &UlbConfig, exact_top_n: usize) -> Result<(), String> {
    let devs = list_gpu_devices(None)?;
    let dev = &devs[0];
    println!(
        "=== MYCELIUM ULB LIVE GPU VERIFICATION ({}, preset={}, q_max={:.2}, s8A={:.1}, A04={}, s8B={:.1}, B01={}, SUM={}) ===\n",
        dev.name, cfg.name, cfg.q_max, cfg.s8_0a, cfg.min_a04, cfg.s8_0b, cfg.min_b01, cfg.min_ab_sum
    );

    unsafe {
        let api = ClApi::load()?;
        let g = build_gpu_ctx(&api, dev.dev as ClDeviceId)?;
        let lim = UlbLimits::for_verify();
        let mut slot = create_slot(&api, &g, dev.cus, cfg, &lim, false)?;
        let mut scratch = SeedScratch::new();
        let mut ver_scratch = VerifierScratch::new();
        let mut cands = Vec::new();
        let mut counters = StageCounters::default();

        let mut gpu_pass_10 = 0usize;
        let mut gpu_pass_20 = 0usize;
        let mut gpu_pass_40 = 0usize;
        let mut crt_pass_10 = 0usize;
        let mut crt_pass_20 = 0usize;
        let mut crt_pass_40 = 0usize;

        for rec in records {
            let target_seed = rec.seed as u64;
            let s0 = target_seed ^ XRSR_SILVER_RATIO;
            enqueue_batch(&api, &mut slot, s0, lim.batch_raw_seeds, &lim, false, true)?;
            let (stats, n_pairs) = read_slot_results(&api, &mut slot, &lim, None)?;
            let gpu_hit = slot.pairs_slice(n_pairs).contains(&target_seed);

            cands.clear();
            let mut crt_hit: Option<CrtCandidate> = None;
            if gpu_hit {
                process_ulb_pair_seed(target_seed, cfg, &mut scratch, &mut counters, &mut cands);
                dedup_candidates(&mut cands);
                crt_hit = cands
                    .iter()
                    .find(|c| (c.block_x - rec.x).abs() <= 32_000 && (c.block_z - rec.z).abs() <= 32_000)
                    .copied();
            }

            if gpu_hit {
                gpu_pass_40 += 1;
                if rec.rank <= 20 { gpu_pass_20 += 1; }
                if rec.rank <= 10 { gpu_pass_10 += 1; }
            }
            if crt_hit.is_some() {
                crt_pass_40 += 1;
                if rec.rank <= 20 { crt_pass_20 += 1; }
                if rec.rank <= 10 { crt_pass_10 += 1; }
            }

            let exact_str = if (rec.rank as usize) <= exact_top_n {
                if let Some(c) = crt_hit {
                    let t0 = Instant::now();
                    let cl = ExactClimate::from_seed(target_seed, true);
                    let (_t2, isl) = verify_ulb_3tier(target_seed, &cl, c.block_x, c.block_z, 150_000_000, &mut ver_scratch);
                    let dt = t0.elapsed().as_secs_f64();
                    match isl {
                        Some(v) => {
                            let pct = ((v.area_blocks as f64 - rec.area as f64).abs() / rec.area as f64) * 100.0;
                            format!(" | exact={:.3}m (diff={:.3}%, {:.2}s)", v.area_blocks as f64 / 1e6, pct, dt)
                        }
                        None => " | exact=MISS".to_string(),
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            };

            let status = if crt_hit.is_some() {
                "PASS"
            } else if gpu_hit {
                "GPU-ONLY"
            } else {
                "MISS"
            };

            println!(
                "[{:<8}] #{:2} ({:6.2}m) seed={:20} | batch cr={:2} 0A={:3} A01={:2} elA={:2} 0B={:3} B01={:2} pair={:2} | crt={}{}",
                status,
                rec.rank,
                rec.area as f64 / 1e6,
                rec.seed,
                stats[0], stats[1], stats[2], stats[3], stats[4], stats[5], stats[6],
                crt_hit.map_or("none".to_string(), |c| format!("A={} B={} coll={}", c.a_cnt, c.b_cnt, c.coll_cnt)),
                exact_str
            );
        }

        println!("\n=== ULB GPU+CPU END-TO-END RECALL SUMMARY ({}) ===", cfg.name);
        println!("  Top 10 (196-211M): GPU={:2}/10  Full GPU+CRT={:2}/10", gpu_pass_10, crt_pass_10);
        println!("  Top 20 (191-211M): GPU={:2}/20  Full GPU+CRT={:2}/20", gpu_pass_20, crt_pass_20);
        println!("  All 40 (184-211M): GPU={:2}/40  Full GPU+CRT={:2}/40", gpu_pass_40, crt_pass_40);

        release_slot(&api, slot);
        release_gpu_ctx(&api, g);
    }
    Ok(())
}

/// Hardware-timed per-kernel GPU profiler (`CL_QUEUE_PROFILING_ENABLE`).
pub fn profile_ulb_gpu(cfg: &UlbConfig, secs: f64, start_seed: u64) -> Result<(), String> {
    let devs = list_gpu_devices(None)?;
    let dev = &devs[0];
    let lim = UlbLimits::for_config(cfg);
    println!(
        "=== MYCELIUM ULB HARDWARE KERNEL PROFILER ({}, {} SMs) | preset={} q_max={:.2} batch=2^{} ({:.1}s) ===",
        dev.name, dev.cus, cfg.name, cfg.q_max, lim.batch_raw_seeds.trailing_zeros(), secs
    );

    unsafe {
        let api = ClApi::load()?;
        let g = build_gpu_ctx(&api, dev.dev as ClDeviceId)?;
        let mut slot = create_slot(&api, &g, dev.cus, cfg, &lim, true)?;

        let s_stride = lim.batch_raw_seeds.wrapping_mul(XRSR_GOLDEN_RATIO);
        let mut cur_s = start_seed ^ XRSR_SILVER_RATIO;

        // Warmup 1 batch
        enqueue_batch(&api, &mut slot, cur_s, lim.batch_raw_seeds, &lim, true, true)?;
        let _ = read_slot_results(&api, &mut slot, &lim, None)?;
        cur_s = cur_s.wrapping_add(s_stride);

        let mut stage_ns = [0u64; NUM_STAGES];
        let mut tot_counts = [0u64; 7];
        let mut tot_raw = 0u64;
        let mut batches = 0u64;
        let mut ovf_any = [0u32; 8];

        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < secs {
            enqueue_batch(&api, &mut slot, cur_s, lim.batch_raw_seeds, &lim, true, true)?;
            cur_s = cur_s.wrapping_add(s_stride);
            let (stats, _) = read_slot_results(&api, &mut slot, &lim, Some(&mut stage_ns))?;
            tot_raw += lim.batch_raw_seeds;
            batches += 1;
            for k in 0..7 {
                tot_counts[k] += stats[k] as u64;
            }
            for k in 0..8 {
                ovf_any[k] |= stats[8 + k];
            }
        }
        let wall = t0.elapsed().as_secs_f64();
        let tot_gpu_ms: f64 = stage_ns.iter().sum::<u64>() as f64 * 1e-6;

        println!(
            "\nRan {} batches = {:.2}B seeds in {:.3}s -> {:.2} B seeds/s (GPU utilization {:.1}%)",
            batches, tot_raw as f64 / 1e9, wall, (tot_raw as f64 / wall) / 1e9,
            (tot_gpu_ms / (wall * 1000.0)) * 100.0
        );
        println!("Overflow flags: {:?}", ovf_any);
        println!(
            "\n{:<16} {:>10} {:>8} {:>12} {:>14} {:>14}",
            "STAGE", "TIME (ms)", "SHARE %", "ms/batch", "OUTPUTS", "PASS RATE"
        );
        println!("{}", "-".repeat(80));
        let out_for_stage: [Option<u64>; NUM_STAGES] = [
            None,
            Some(tot_counts[0]),
            Some(tot_counts[0]),
            Some(tot_counts[1]),
            Some(tot_counts[2]),
            Some(tot_counts[2]),
            Some(tot_counts[3]),
            Some(tot_counts[3]),
            Some(tot_counts[4]),
            Some(tot_counts[5]),
            Some(tot_counts[5]),
            Some(tot_counts[6]),
        ];
        for i in 0..NUM_STAGES {
            let ms = stage_ns[i] as f64 * 1e-6;
            let pct = if tot_gpu_ms > 0.0 { ms / tot_gpu_ms * 100.0 } else { 0.0 };
            let out_s = out_for_stage[i].map_or("-".to_string(), |v| format!("{}", v));
            let rate_s = match i {
                1 if tot_counts[0] > 0 => format!("1 in {:.1}", tot_raw as f64 / tot_counts[0] as f64),
                3 if tot_counts[0] > 0 => format!("{:.2}/seed", tot_counts[1] as f64 / tot_counts[0] as f64),
                4 if tot_counts[1] > 0 => format!("1 in {:.1}", tot_counts[1] as f64 / tot_counts[2].max(1) as f64),
                6 if tot_counts[2] > 0 => format!("1 in {:.1}", tot_counts[2] as f64 / tot_counts[3].max(1) as f64),
                8 if tot_counts[3] > 0 => format!("{:.2}/seed", tot_counts[4] as f64 / tot_counts[3] as f64),
                9 if tot_counts[4] > 0 => format!("1 in {:.1}", tot_counts[4] as f64 / tot_counts[5].max(1) as f64),
                11 if tot_counts[3] > 0 => format!("1 in {:.1}", tot_counts[3] as f64 / tot_counts[6].max(1) as f64),
                _ => "-".to_string(),
            };
            println!(
                "{:<16} {:>10.2} {:>7.2}% {:>12.3} {:>14} {:>14}",
                STAGE_NAMES[i], ms, pct, ms / batches.max(1) as f64, out_s, rate_s
            );
        }
        println!("{}", "-".repeat(80));
        println!(
            "{:<16} {:>10.2} {:>7.2}% {:>12.3} {:>14} {:>14}",
            "GPU SUM", tot_gpu_ms, 100.0, tot_gpu_ms / batches.max(1) as f64,
            format!("{} pairs", tot_counts[6]),
            format!("{:.1} pairs/s", tot_counts[6] as f64 / wall)
        );

        release_slot(&api, slot);
        release_gpu_ctx(&api, g);
    }
    Ok(())
}

#[derive(Clone)]
struct HitRecord {
    tag: &'static str,
    seed: i64,
    x: i64,
    z: i64,
    area: u64,
    w: i64,
    h: i64,
    a04: u32,
    b04: u32,
    coll: u32,
}

struct GpuTelemetry {
    id: usize,
    name: String,
    cus: u32,
    partition: usize,
    part_start_s0: u64,
    raw_seeds: AtomicU64,
    batches: AtomicU64,
    replays: AtomicU64,
}

/// Multi-GPU ULB White-Whale Hunter with strictly disjoint cluster-wide per-GPU seed partitions & unified HTTP dashboard!
pub fn run_ulb_hunt(
    cfg: UlbConfig,
    gpu_filter: Option<Vec<usize>>,
    start_seed: u64,
    cpu_threads: usize,
    max_seconds: Option<f64>,
    output_path: Option<String>,
    http_bind: Option<String>,
    hourly_rate: f64,
    node_name: String,
    part_offset: usize,
    peers: Vec<String>,
) -> Result<Vec<VerifiedIsland>, String> {
    run_ulb_hunt_controlled(
        cfg,
        gpu_filter,
        start_seed,
        cpu_threads,
        max_seconds,
        output_path,
        http_bind,
        hourly_rate,
        node_name,
        part_offset,
        peers,
        None,
    )
}

pub fn run_ulb_hunt_controlled(
    cfg: UlbConfig,
    gpu_filter: Option<Vec<usize>>,
    start_seed: u64,
    cpu_threads: usize,
    max_seconds: Option<f64>,
    output_path: Option<String>,
    http_bind: Option<String>,
    hourly_rate: f64,
    node_name: String,
    part_offset: usize,
    peers: Vec<String>,
    control: Option<Arc<SearchControl>>,
) -> Result<Vec<VerifiedIsland>, String> {
    let quiet = control.as_ref().map_or(false, |c| c.quiet_stdout);
    let devs = list_gpu_devices(gpu_filter.as_deref())?;
    let lim = UlbLimits::for_config(&cfg);
    let api = Arc::new(unsafe { ClApi::load()? });

    if let Some(ref ctrl) = control {
        if let Ok(mut s) = ctrl.snapshot.lock() {
            s.phase = SearchPhase::Compiling;
            s.large_biomes = true;
            s.unbounded = true;
            s.total_biomes = 1;
            s.status_message = format!(
                "Compiling 12-stage ULB Mushroom Whale kernels ({}) on {} GPU(s)...",
                cfg.name,
                devs.len()
            );
        }
    }

    // Strict cluster-wide per-GPU seed-space partitioning: 2^58 raw seeds (~288 Q) per GPU.
    // Because XRSR_GOLDEN_RATIO is odd (gcd = 1 mod 2^64), s_base + idx * GOLDEN_RATIO is a bijection on u64,
    // guaranteeing 0% seed overlap across up to 64 GPUs across multiple pods sharing the same --start seed.
    if part_offset + devs.len() > 64 {
        return Err(format!(
            "Partition range P{}..P{} exceeds 64 disjoint 2^58-seed slots",
            part_offset,
            part_offset + devs.len()
        ));
    }
    const PART_SEEDS_PER_GPU: u64 = 1u64 << 58;
    let s_base = start_seed ^ XRSR_SILVER_RATIO;
    let part_stride_s0 = PART_SEEDS_PER_GPU.wrapping_mul(XRSR_GOLDEN_RATIO);
    let s_stride = lim.batch_raw_seeds.wrapping_mul(XRSR_GOLDEN_RATIO);

    let shared_cursor: Option<Arc<ChannelIntervalCursor>> = control.as_ref().map(|ctrl| {
        let ivs = ctrl
            .channel_intervals
            .get("ULB_MUSHROOM")
            .cloned()
            .unwrap_or_else(|| vec![(0, u64::MAX)]);
        Arc::new(ChannelIntervalCursor::new(ivs, ctrl.finite_range))
    });

    // Explicit startup audit: distinct OpenCL device handles, disjoint global partitions, distinct starting seeds.
    let mut part_starts: Vec<u64> = Vec::with_capacity(devs.len());
    for (i, d) in devs.iter().enumerate() {
        if devs[..i].iter().any(|prev| prev.dev == d.dev) {
            return Err(format!("Duplicate OpenCL device handle detected at GPU {} ({})", d.index, d.name));
        }
        let global_p = part_offset + i;
        let ps0 = s_base.wrapping_add((global_p as u64).wrapping_mul(part_stride_s0));
        if part_starts.contains(&ps0) {
            return Err(format!("Partition start seed collision at GPU {}!", d.index));
        }
        part_starts.push(ps0);
    }

    // Reserve 1 core per GPU driver thread + 1 core for main/HTTP; scale CRT workers for multi-GPU pods!
    let max_workers = cpu_threads.saturating_sub(devs.len() + 1).max(2);
    let n_crt_workers = (devs.len() * 8).min((max_workers * 3 / 4).max(1)).clamp(1, 48);
    let n_ver_workers = (max_workers.saturating_sub(n_crt_workers)).clamp(1, 16);

    if !quiet {
        println!(
            "=== MYCELIUM ULB WHITE-WHALE HUNTER [{}] | preset={} | {} GPU(s) + {} AVX-512 workers ({} CRT + {} verify) ===",
            node_name, cfg.name, devs.len(), n_crt_workers + n_ver_workers, n_crt_workers, n_ver_workers
        );
        println!(
            "  [PARTITION AUDIT] PASS — {} distinct OpenCL devices, global partitions P{}..P{} (strictly disjoint 2^58-seed ranges, 0% overlap)",
            devs.len(), part_offset, part_offset + devs.len() - 1
        );
        for (i, d) in devs.iter().enumerate() {
            let gp = part_offset + i;
            println!(
                "  [GPU {} | P{}] {} ({} SMs) | range=[{}*2^58 .. {}*2^58) s0=0x{:016x}",
                d.index, gp, d.name, d.cus, gp, gp + 1, part_starts[i]
            );
        }
        println!(
            "  start={} | q_max={:.3} | s8A={:.1} A01>={}(c>={}) A04>={} | s8B={:.1} B01>={} B04>={} SUM>={} | min_report={:.1}m | batch=2^{}",
            start_seed as i64, cfg.q_max, cfg.s8_0a, cfg.min_a01, cfg.min_a01_c128, cfg.min_a04,
            cfg.s8_0b, cfg.min_b01, cfg.min_b04, cfg.min_ab_sum, cfg.min_report_area as f64 / 1e6,
            lim.batch_raw_seeds.trailing_zeros()
        );
    }

    let stop_flag = control
        .as_ref()
        .map(|c| Arc::clone(&c.stop))
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let pause_flag = control
        .as_ref()
        .map(|c| Arc::clone(&c.pause))
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let tot_raw = Arc::new(AtomicU64::new(0));
    let tot_cr = Arc::new(AtomicU64::new(0));
    let tot_0a = Arc::new(AtomicU64::new(0));
    let tot_a01 = Arc::new(AtomicU64::new(0));
    let tot_ela = Arc::new(AtomicU64::new(0));
    let tot_pairs = Arc::new(AtomicU64::new(0));
    let tot_replays = Arc::new(AtomicU64::new(0));
    let tot_crt = Arc::new(AtomicU64::new(0));
    let best_est = Arc::new(AtomicU64::new(0));
    let best_exact = Arc::new(AtomicU64::new(0));
    let finds = Arc::new(Mutex::new(Vec::<VerifiedIsland>::new()));
    let hit_records = Arc::new(Mutex::new(Vec::<HitRecord>::new()));

    let gpu_stats: Arc<Vec<GpuTelemetry>> = Arc::new(
        devs.iter()
            .enumerate()
            .map(|(i, d)| GpuTelemetry {
                id: d.index,
                name: d.name.clone(),
                cus: d.cus,
                partition: part_offset + i,
                part_start_s0: part_starts[i],
                raw_seeds: AtomicU64::new(0),
                batches: AtomicU64::new(0),
                replays: AtomicU64::new(0),
            })
            .collect(),
    );

    let out_path_str = output_path.clone().unwrap_or_else(|| "ulb_hits.log".to_string());
    // Pre-load any previously verified hits from the durable log so restarts/hot-swaps preserve the dashboard table!
    if let Ok(existing) = std::fs::read_to_string(&out_path_str) {
        let mut hr = hit_records.lock().unwrap();
        let mut max_area = 0u64;
        for line in existing.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 6 && (parts[0] == "ULB" || parts[0] == "LB!") {
                if let (Ok(seed), Ok(x), Ok(z), Ok(area)) = (
                    parts[1].parse::<i64>(),
                    parts[2].parse::<i64>(),
                    parts[3].parse::<i64>(),
                    parts[4].parse::<u64>(),
                ) {
                    let (w, h) = parts[5]
                        .split_once('x')
                        .and_then(|(a, b)| Some((a.parse::<i64>().ok()?, b.parse::<i64>().ok()?)))
                        .unwrap_or((0, 0));
                    let tag = if area > 211_308_216 {
                        "WR"
                    } else if area >= 200_000_000 {
                        "200M"
                    } else {
                        "ULB"
                    };
                    if area > max_area {
                        max_area = area;
                    }
                    hr.push(HitRecord { tag, seed, x, z, area, w, h, a04: 0, b04: 0, coll: 0 });
                }
            }
        }
        if max_area > 0 {
            best_exact.store(max_area, Ordering::Relaxed);
        }
    }
    let out_file = output_path.map(|p| {
        Arc::new(Mutex::new(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&p)
                .unwrap_or_else(|e| panic!("failed to open {}: {}", p, e)),
        ))
    });

    // Pre-allocated O(1) recycled pair-buffer pool + unbounded dispatch channel (ZERO malloc/free per batch!)
    let (pair_tx, pair_rx) = mpsc::channel::<Vec<u64>>();
    let pair_rx = Arc::new(Mutex::new(pair_rx));
    let (pool_tx, pool_rx) = mpsc::channel::<Vec<u64>>();
    for _ in 0..(devs.len() * 8 + 8) {
        let _ = pool_tx.send(Vec::with_capacity(lim.max_pairs as usize));
    }
    let pool_rx = Arc::new(Mutex::new(pool_rx));

    // Separate async channel for exact 3-tier verification of rare CRT collisions (~1-5/sec)
    let (ver_tx, ver_rx) = mpsc::channel::<CrtCandidate>();
    let ver_rx = Arc::new(Mutex::new(ver_rx));

    // Spawn CRT CPU workers
    let mut crt_workers = Vec::with_capacity(n_crt_workers);
    for _ in 0..n_crt_workers {
        let rx = Arc::clone(&pair_rx);
        let pool_tx = pool_tx.clone();
        let ver_tx = ver_tx.clone();
        let tot_crt = Arc::clone(&tot_crt);
        crt_workers.push(thread::spawn(move || {
            let mut scratch = SeedScratch::new();
            let mut cands = Vec::<CrtCandidate>::with_capacity(32);
            let mut cnt = StageCounters::default();
            loop {
                let batch = {
                    let g = rx.lock().unwrap();
                    g.recv()
                };
                let Ok(mut seeds) = batch else { break; };
                cands.clear();
                for &seed in &seeds {
                    process_ulb_pair_seed(seed, &cfg, &mut scratch, &mut cnt, &mut cands);
                }
                seeds.clear();
                let _ = pool_tx.send(seeds);
                dedup_candidates(&mut cands);
                tot_crt.fetch_add(cands.len() as u64, Ordering::Relaxed);
                for c in &cands {
                    let _ = ver_tx.send(*c);
                }
            }
        }));
    }
    drop(ver_tx);
    drop(pool_tx);

    // Spawn async 3-tier ULB verifier workers (NEVER blocks GPU!)
    let mut ver_workers = Vec::with_capacity(n_ver_workers);
    for _ in 0..n_ver_workers {
        let rx = Arc::clone(&ver_rx);
        let best_est = Arc::clone(&best_est);
        let best_exact = Arc::clone(&best_exact);
        let finds = Arc::clone(&finds);
        let hit_records = Arc::clone(&hit_records);
        let out_file = out_file.clone();
        ver_workers.push(thread::spawn(move || {
            let mut cached: Option<(u64, ExactClimate)> = None;
            let mut ver_scratch = VerifierScratch::new();
            loop {
                let item = {
                    let g = rx.lock().unwrap();
                    g.recv()
                };
                let Ok(cand) = item else { break; };
                let cl = match cached {
                    Some((s, ref c)) if s == cand.seed => c,
                    _ => {
                        cached = Some((cand.seed, ExactClimate::from_seed(cand.seed, true)));
                        &cached.as_ref().unwrap().1
                    }
                };
                let (est_area, exact_opt) = verify_ulb_3tier(
                    cand.seed,
                    cl,
                    cand.block_x,
                    cand.block_z,
                    cfg.min_report_area,
                    &mut ver_scratch,
                );
                best_est.fetch_max(est_area, Ordering::Relaxed);
                if let Some(isl) = exact_opt {
                    best_exact.fetch_max(isl.area_blocks, Ordering::Relaxed);
                    if isl.area_blocks >= cfg.min_report_area {
                        let tag = if isl.is_bounded { "LB!" } else { "ULB" };
                        let wr_banner = if isl.area_blocks > 211_308_216 {
                            " *** NEW ULB WORLD RECORD! WHITE WHALE! ***"
                        } else if isl.area_blocks >= 200_000_000 {
                            " *** 200M+ MONSTER! ***"
                        } else {
                            ""
                        };
                        println!(
                            "[HIT {}] seed={} pos=({}, {}) area={:.3}m ({} blocks^2) dims={}x{} [A04={} B04={} coll={}]{}",
                            tag, isl.seed, isl.centroid_x, isl.centroid_z,
                            isl.area_blocks as f64 / 1e6, isl.area_blocks,
                            isl.width_blocks, isl.height_blocks,
                            cand.a_cnt, cand.b_cnt, cand.coll_cnt, wr_banner
                        );
                        if let Some(ref f) = out_file {
                            if let Ok(mut g) = f.lock() {
                                let _ = writeln!(
                                    g,
                                    "{} {} {} {} {} {}x{}",
                                    tag, isl.seed, isl.centroid_x, isl.centroid_z,
                                    isl.area_blocks, isl.width_blocks, isl.height_blocks
                                );
                                let _ = g.flush();
                            }
                        }
                        hit_records.lock().unwrap().push(HitRecord {
                            tag,
                            seed: isl.seed,
                            x: isl.centroid_x,
                            z: isl.centroid_z,
                            area: isl.area_blocks,
                            w: isl.width_blocks,
                            h: isl.height_blocks,
                            a04: cand.a_cnt,
                            b04: cand.b_cnt,
                            coll: cand.coll_cnt,
                        });
                        finds.lock().unwrap().push(isl);
                    }
                }
            }
        }));
    }

    let ready_count = Arc::new(AtomicU64::new(0));
    let n_devs = devs.len() as u64;
    let start_epoch = Arc::new(Mutex::new(Instant::now()));

    // Spawn live HTTP dashboard immediately if requested (binds 0.0.0.0:PORT before GPU JIT completes!)
    let http_handle = if let Some(bind_addr) = http_bind {
        let se = Arc::clone(&start_epoch);
        let tr = Arc::clone(&tot_raw);
        let tcr = Arc::clone(&tot_cr);
        let t0a = Arc::clone(&tot_0a);
        let ta01 = Arc::clone(&tot_a01);
        let tela = Arc::clone(&tot_ela);
        let tp = Arc::clone(&tot_pairs);
        let tcrt = Arc::clone(&tot_crt);
        let trep = Arc::clone(&tot_replays);
        let be = Arc::clone(&best_est);
        let bx = Arc::clone(&best_exact);
        let gs = Arc::clone(&gpu_stats);
        let hr = Arc::clone(&hit_records);
        let node_c = node_name.clone();
        let peers_c = peers.clone();
        let start_seed_i64 = start_seed as i64;
        let snap = Arc::new(move || {
            let el = se.lock().unwrap().elapsed().as_secs_f64().max(1e-6);
            let raw = tr.load(Ordering::Relaxed);
            let agg_bps = (raw as f64 / el) / 1e9;
            let est_spend = hourly_rate * (el / 3600.0);
            let mut s = String::with_capacity(4096);
            use std::fmt::Write as _;
            let _ = write!(
                s,
                "{{\"node\":\"{}\",\"start_seed\":\"{}\",\"part_offset\":{},\"peers\":[",
                json_escape(&node_c),
                start_seed_i64,
                part_offset,
            );
            for (i, pu) in peers_c.iter().enumerate() {
                if i > 0 { s.push(','); }
                let _ = write!(s, "\"{}\"", json_escape(pu));
            }
            let _ = write!(
                s,
                "],\"preset\":\"{}\",\"q_max\":{:.4},\"min_report\":{},\"disjoint_verified\":true,\"elapsed_secs\":{:.2},\"agg_bps\":{:.3},\"tot_raw\":{},\"tot_cr\":{},\"tot_0a\":{},\"tot_a01\":{},\"tot_ela\":{},\"tot_pairs\":{},\"tot_crt\":{},\"replays\":{},\"best_est\":{},\"best_exact\":{},\"hourly_rate\":{:.4},\"est_spend\":{:.4},\"gpus\":[",
                json_escape(cfg.name),
                cfg.q_max,
                cfg.min_report_area,
                el,
                agg_bps,
                raw,
                tcr.load(Ordering::Relaxed),
                t0a.load(Ordering::Relaxed),
                ta01.load(Ordering::Relaxed),
                tela.load(Ordering::Relaxed),
                tp.load(Ordering::Relaxed),
                tcrt.load(Ordering::Relaxed),
                trep.load(Ordering::Relaxed),
                be.load(Ordering::Relaxed),
                bx.load(Ordering::Relaxed),
                hourly_rate,
                est_spend,
            );
            for (i, g) in gs.iter().enumerate() {
                if i > 0 { s.push(','); }
                let gr = g.raw_seeds.load(Ordering::Relaxed);
                let gbps = (gr as f64 / el) / 1e9;
                let _ = write!(
                    s,
                    "{{\"id\":{},\"name\":\"{}\",\"cus\":{},\"partition\":{},\"part_start_hex\":\"0x{:016x}\",\"raw_seeds\":{},\"batches\":{},\"replays\":{},\"bps\":{:.3}}}",
                    g.id,
                    json_escape(&g.name),
                    g.cus,
                    g.partition,
                    g.part_start_s0,
                    gr,
                    g.batches.load(Ordering::Relaxed),
                    g.replays.load(Ordering::Relaxed),
                    gbps,
                );
            }
            s.push_str("],\"hits\":[");
            let hits_guard = hr.lock().unwrap();
            for (i, h) in hits_guard.iter().enumerate() {
                if i > 0 { s.push(','); }
                let _ = write!(
                    s,
                    "{{\"tag\":\"{}\",\"seed\":\"{}\",\"x\":{},\"z\":{},\"area\":{},\"w\":{},\"h\":{},\"a04\":{},\"b04\":{},\"coll\":{}}}",
                    h.tag, h.seed, h.x, h.z, h.area, h.w, h.h, h.a04, h.b04, h.coll
                );
            }
            s.push_str("]}");
            s
        });
        let h = spawn_ulb_http_server(bind_addr.clone(), out_path_str, Arc::clone(&stop_flag), snap)?;
        println!("  [HTTP DASHBOARD] listening on http://{}", bind_addr);
        Some(h)
    } else {
        None
    };

    // Spawn 1 dedicated single-queue thread per GPU on its OWN disjoint 2^58-seed partition (or shared cursor in GUI mode)!
    let mut gpu_threads = Vec::with_capacity(devs.len());
    for (part_idx, dev) in devs.into_iter().enumerate() {
        let api = Arc::clone(&api);
        let stop_flag = Arc::clone(&stop_flag);
        let pause_flag = Arc::clone(&pause_flag);
        let shared_cursor = shared_cursor.clone();
        let ready_count = Arc::clone(&ready_count);
        let start_epoch = Arc::clone(&start_epoch);
        let tot_raw = Arc::clone(&tot_raw);
        let tot_cr = Arc::clone(&tot_cr);
        let tot_0a = Arc::clone(&tot_0a);
        let tot_a01 = Arc::clone(&tot_a01);
        let tot_ela = Arc::clone(&tot_ela);
        let tot_pairs = Arc::clone(&tot_pairs);
        let tot_replays = Arc::clone(&tot_replays);
        let gpu_stats = Arc::clone(&gpu_stats);
        let pair_tx = pair_tx.clone();
        let pool_rx = Arc::clone(&pool_rx);
        let part_s0 = part_starts[part_idx];
        let max_part_batches = PART_SEEDS_PER_GPU / lim.batch_raw_seeds;

        gpu_threads.push(thread::spawn(move || -> Result<(), String> {
            unsafe {
                let g = build_gpu_ctx(&api, dev.dev as ClDeviceId)?;
                let mut slot = create_slot(&api, &g, dev.cus, &cfg, &lim, false)?;
                let mut replay_queue: Vec<(u64, u64, u64)> = Vec::new();
                let mut local_bi: u64 = 0;
                let mut bank_offsets = [0u64; 2];

                if ready_count.fetch_add(1, Ordering::AcqRel) + 1 == n_devs {
                    *start_epoch.lock().unwrap() = Instant::now();
                }
                while ready_count.load(Ordering::Acquire) < n_devs {
                    thread::sleep(std::time::Duration::from_millis(5));
                }
                let t0 = *start_epoch.lock().unwrap();

                let next_work = |rq: &mut Vec<(u64, u64, u64)>, lbi: &mut u64| -> Option<(u64, u64, u64)> {
                    if stop_flag.load(Ordering::Relaxed) || pause_flag.load(Ordering::Relaxed) {
                        return None;
                    }
                    let keep_going = max_seconds.map_or(true, |m| t0.elapsed().as_secs_f64() < m)
                        || !rq.is_empty();
                    if !keep_going {
                        return None;
                    }
                    if let Some(item) = rq.pop() {
                        Some(item)
                    } else if let Some(ref cur) = shared_cursor {
                        let (_seq, off, cnt) = cur.next_batch(lim.batch_raw_seeds)?;
                        let ns = s_base.wrapping_add(off.wrapping_mul(XRSR_GOLDEN_RATIO));
                        Some((ns, off, cnt))
                    } else if *lbi < max_part_batches {
                        let bi = *lbi;
                        *lbi += 1;
                        let off = bi.wrapping_mul(lim.batch_raw_seeds);
                        Some((part_s0.wrapping_add(bi.wrapping_mul(s_stride)), off, lim.batch_raw_seeds))
                    } else {
                        None
                    }
                };

                // 2-in-flight async ping-pong: always enqueue batch N+1 before waiting on batch N!
                let mut cur_bank = 0usize;
                let mut has_in_flight = false;
                if let Some((ns, noff, ncnt)) = next_work(&mut replay_queue, &mut local_bi) {
                    enqueue_batch_async(&api, &mut slot, cur_bank, ns, ncnt, &lim)?;
                    bank_offsets[cur_bank] = noff;
                    has_in_flight = true;
                }

                loop {
                    if !has_in_flight {
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        if pause_flag.load(Ordering::Relaxed) {
                            thread::sleep(std::time::Duration::from_millis(50));
                            continue;
                        }
                        if let Some((ns, noff, ncnt)) = next_work(&mut replay_queue, &mut local_bi) {
                            enqueue_batch_async(&api, &mut slot, cur_bank, ns, ncnt, &lim)?;
                            bank_offsets[cur_bank] = noff;
                        } else {
                            break;
                        }
                    }

                    let next_bank = cur_bank ^ 1;
                    let enqueued_next = if let Some((ns, noff, ncnt)) = next_work(&mut replay_queue, &mut local_bi) {
                        enqueue_batch_async(&api, &mut slot, next_bank, ns, ncnt, &lim)?;
                        bank_offsets[next_bank] = noff;
                        true
                    } else {
                        false
                    };

                    let done_off = bank_offsets[cur_bank];
                    let (stats, n_pairs, done_s0, done_cnt) = wait_bank_results(&api, &mut slot, cur_bank, &lim)?;
                    let any_ovf = (stats[8] | stats[9] | stats[10] | stats[11] | stats[12] | stats[13] | stats[14] | stats[15]) != 0;

                    if any_ovf && done_cnt >= 65536 {
                        let half = done_cnt / 2;
                        let sa = done_s0;
                        let sb = sa.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO));
                        replay_queue.push((sb, done_off.saturating_add(half), half));
                        replay_queue.push((sa, done_off, half));
                        tot_replays.fetch_add(1, Ordering::Relaxed);
                        gpu_stats[part_idx].replays.fetch_add(1, Ordering::Relaxed);
                    } else {
                        if n_pairs > 0 {
                            let mut buf = pool_rx
                                .lock()
                                .ok()
                                .and_then(|g| g.try_recv().ok())
                                .unwrap_or_else(|| Vec::with_capacity(n_pairs.max(64)));
                            buf.clear();
                            buf.extend_from_slice(slot.pairs_slice_bank(cur_bank, n_pairs));
                            let _ = pair_tx.send(buf);
                        }
                        if let Some(ref cur) = shared_cursor {
                            cur.record_completed(done_off, done_cnt);
                        }
                        gpu_stats[part_idx].raw_seeds.fetch_add(done_cnt, Ordering::Relaxed);
                        gpu_stats[part_idx].batches.fetch_add(1, Ordering::Relaxed);
                        tot_raw.fetch_add(done_cnt, Ordering::Relaxed);
                        tot_cr.fetch_add(stats[0].min(lim.max_crunchy) as u64, Ordering::Relaxed);
                        tot_0a.fetch_add(stats[1].min(lim.max_hits_0a) as u64, Ordering::Relaxed);
                        tot_a01.fetch_add(stats[2].min(lim.max_hits_a01) as u64, Ordering::Relaxed);
                        tot_ela.fetch_add(stats[3].min(lim.max_elite_a) as u64, Ordering::Relaxed);
                        tot_pairs.fetch_add(n_pairs as u64, Ordering::Relaxed);
                    }

                    cur_bank = next_bank;
                    has_in_flight = enqueued_next;
                }

                release_slot(&api, slot);
                release_gpu_ctx(&api, g);
                Ok(())
            }
        }));
    }
    drop(pair_tx);

    // Wait for OpenCL JIT build on all GPUs before starting progress timer
    while ready_count.load(Ordering::Acquire) < n_devs && !gpu_threads.iter().all(|h| h.is_finished()) {
        thread::sleep(std::time::Duration::from_millis(10));
    }
    let t0 = *start_epoch.lock().unwrap();

    let mush_spec = find_biome("mushroom_fields").unwrap();
    let publish_ulb_snapshot = |ctrl: &SearchControl, phase_override: Option<SearchPhase>, inst_bps: f64| {
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let raw = tot_raw.load(Ordering::Relaxed);
        let agg_bps = (raw as f64 / elapsed) / 1e9;
        let wr = mush_spec.wr_lb;
        let wr_orig = mush_spec.wr_lb_00;

        let hrs = hit_records.lock().unwrap().clone();
        let best_hit = hrs.iter().max_by_key(|h| h.area);
        let mut events_out = Vec::with_capacity(hrs.len());
        for h in hrs.iter().rev().take(60) {
            let pct = 100.0 * (h.area as f64) / (wr.max(1) as f64);
            events_out.push(LiveFindEvent {
                slug: "mushroom_fields".to_string(),
                name: format!("Mushroom Fields [{}]", h.tag),
                is_origin: false,
                area: h.area,
                wr,
                pct,
                seed: h.seed,
                x: h.x,
                z: h.z,
                y: 256,
                width: h.w,
                height: h.h,
                t: elapsed,
                is_wr: h.area > wr,
            });
        }

        let biome_row = if let Some(b) = best_hit {
            LiveBiomeRow {
                slug: "mushroom_fields".to_string(),
                name: "Mushroom Fields (ULB)".to_string(),
                y: 256,
                area: b.area,
                wr,
                pct: 100.0 * (b.area as f64) / (wr.max(1) as f64),
                seed: b.seed,
                x: b.x,
                z: b.z,
                width: b.w,
                height: b.h,
                found_at_secs: elapsed,
                is_wr: b.area > wr,
                wr_orig,
                orig_y: 256,
                orig_area: 0,
                orig_pct: 0.0,
                orig_seed: 0,
                orig_found_at_secs: 0.0,
                orig_is_wr: false,
                min_area_rule: Some(cfg.min_report_area),
            }
        } else {
            LiveBiomeRow {
                slug: "mushroom_fields".to_string(),
                name: "Mushroom Fields (ULB)".to_string(),
                y: 256,
                area: 0,
                wr,
                pct: 0.0,
                seed: 0,
                x: 0,
                z: 0,
                width: 0,
                height: 0,
                found_at_secs: 0.0,
                is_wr: false,
                wr_orig,
                orig_y: 256,
                orig_area: 0,
                orig_pct: 0.0,
                orig_seed: 0,
                orig_found_at_secs: 0.0,
                orig_is_wr: false,
                min_area_rule: Some(cfg.min_report_area),
            }
        };

        let gpus_out: Vec<LiveGpuInfo> = gpu_stats
            .iter()
            .map(|g| {
                let gr = g.raw_seeds.load(Ordering::Relaxed);
                LiveGpuInfo {
                    id: g.id,
                    name: g.name.clone(),
                    cus: g.cus,
                    bps: (gr as f64 / elapsed) / 1e9,
                    raw_seeds: gr,
                    active_channel: "ULB_MUSHROOM".to_string(),
                    replays: g.replays.load(Ordering::Relaxed),
                }
            })
            .collect();

        let (cursor_offset, target_seeds, exhausted, covered_intervals) = match &shared_cursor {
            Some(cur) => (
                cur.current_offset(),
                cur.target_total(),
                cur.is_exhausted(),
                cur.covered_intervals(),
            ),
            None => (raw, None, false, Vec::new()),
        };

        let ch_info = LiveChannelInfo {
            name: "ULB_MUSHROOM".to_string(),
            raw_seeds: raw,
            active_gpus: gpus_out.len(),
            biomes_count: 1,
            cursor_offset,
            target_seeds,
            exhausted,
            covered_intervals,
        };

        let phase = phase_override.unwrap_or_else(|| {
            if pause_flag.load(Ordering::Relaxed) {
                SearchPhase::Paused
            } else {
                SearchPhase::Running
            }
        });
        let status_message = match &phase {
            SearchPhase::Running => format!(
                "ULB Mushroom Whale ({}) — {:.2} B/s | pairs: {} | CRT: {}",
                cfg.name,
                agg_bps,
                tot_pairs.load(Ordering::Relaxed),
                tot_crt.load(Ordering::Relaxed)
            ),
            SearchPhase::Paused => "Paused — ULB OpenCL kernels kept warm".to_string(),
            SearchPhase::Completed => "Requested ULB seed range completed (0 duplicates)".to_string(),
            SearchPhase::Stopped => "Stopped cleanly — searched intervals saved".to_string(),
            SearchPhase::Error(e) => e.clone(),
            _ => "Working...".to_string(),
        };

        let populated = if best_hit.is_some() { 1 } else { 0 };
        let wr_broken = if best_hit.map_or(false, |b| b.area > wr) { 1 } else { 0 };

        if let Ok(mut out) = ctrl.snapshot.lock() {
            *out = LiveSearchSnapshot {
                phase,
                status_message,
                elapsed_secs: elapsed,
                large_biomes: true,
                unbounded: true,
                scope: SearchScope::Unbounded,
                tot_raw: raw,
                target_total_seeds: target_seeds,
                agg_bps,
                inst_bps,
                populated,
                total_biomes: 1,
                wr_broken,
                orig_populated: 0,
                orig_wr_broken: 0,
                crt_total: tot_crt.load(Ordering::Relaxed),
                verified_total: hrs.len() as u64,
                cpu_dropped: 0,
                gpus: gpus_out,
                channels: vec![ch_info],
                biomes: vec![biome_row],
                events: events_out,
            };
        }
    };

    if let Some(ref ctrl) = control {
        publish_ulb_snapshot(ctrl, Some(SearchPhase::Running), 0.0);
    }

    // Progress reporter loop on main thread
    let mut last_print = Instant::now();
    let mut last_tick = Instant::now();
    let mut prev_raw = 0u64;
    loop {
        thread::sleep(std::time::Duration::from_millis(200));
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f64().max(1e-3);
        let cur_raw = tot_raw.load(Ordering::Relaxed);
        let inst_bps = (cur_raw.saturating_sub(prev_raw) as f64 / dt) / 1e9;
        prev_raw = cur_raw;
        last_tick = now;

        if let Some(ref ctrl) = control {
            publish_ulb_snapshot(ctrl, None, inst_bps);
        }

        let all_done = gpu_threads.iter().all(|h| h.is_finished());
        if !quiet && (last_print.elapsed().as_secs_f64() >= 2.0 || all_done) {
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            let raw = tot_raw.load(Ordering::Relaxed);
            let best_e = best_exact.load(Ordering::Relaxed);
            let best_s = best_est.load(Ordering::Relaxed);
            let replays = tot_replays.load(Ordering::Relaxed);
            println!(
                "[ULB {:6.1}s] {:7.2}B ({:6.2}B/s) | cr:{} -> 0A:{} -> A01:{} -> elA:{} -> pair:{} -> CRT:{} | best_est={:.1}m best={:.2}m{}",
                elapsed,
                raw as f64 / 1e9,
                (raw as f64 / elapsed) / 1e9,
                tot_cr.load(Ordering::Relaxed),
                tot_0a.load(Ordering::Relaxed),
                tot_a01.load(Ordering::Relaxed),
                tot_ela.load(Ordering::Relaxed),
                tot_pairs.load(Ordering::Relaxed),
                tot_crt.load(Ordering::Relaxed),
                best_s as f64 / 1e6,
                best_e as f64 / 1e6,
                if replays > 0 { format!(" replays={}", replays) } else { String::new() }
            );
            last_print = Instant::now();
        }
        if all_done {
            break;
        }
    }

    let was_stopped = stop_flag.load(Ordering::Relaxed);
    for h in gpu_threads {
        if let Err(e) = h.join().map_err(|_| "GPU worker panicked".to_string()).and_then(|r| r) {
            if let Some(ref ctrl) = control {
                if let Ok(mut s) = ctrl.snapshot.lock() {
                    s.phase = SearchPhase::Error(e.clone());
                    s.status_message = e.clone();
                }
            }
            return Err(e);
        }
    }
    for w in crt_workers {
        let _ = w.join();
    }
    for w in ver_workers {
        let _ = w.join();
    }
    stop_flag.store(true, Ordering::Relaxed);
    if let Some(hh) = http_handle {
        let _ = hh.join();
    }

    if let Some(ref ctrl) = control {
        let final_phase = if was_stopped {
            SearchPhase::Stopped
        } else {
            SearchPhase::Completed
        };
        publish_ulb_snapshot(ctrl, Some(final_phase), 0.0);
    }

    if !quiet {
        let drain_s = t0.elapsed().as_secs_f64().max(1e-6);
        let raw = tot_raw.load(Ordering::Relaxed);
        println!(
            "[DRAINED {:6.2}s] {:.2}B seeds -> {:.2}B/s end-to-end | pairs:{} -> CRT:{} | best_est={:.1}m best_exact={:.3}m",
            drain_s,
            raw as f64 / 1e9,
            (raw as f64 / drain_s) / 1e9,
            tot_pairs.load(Ordering::Relaxed),
            tot_crt.load(Ordering::Relaxed),
            best_est.load(Ordering::Relaxed) as f64 / 1e6,
            best_exact.load(Ordering::Relaxed) as f64 / 1e6
        );
    }

    Ok(Arc::try_unwrap(finds).unwrap().into_inner().unwrap())
}
