//! Multi-GPU All-Biomes Fleet Engine (`mycelium fleet`).
//!
//! Runs ALL 56 Overworld 26.3 biomes simultaneously across ALL OpenCL GPUs (1 to 16+ GPUs) via
//! our unified 7-channel GPU engine (`C_EXT`, `T_EXT`, `E_EXT`, `H_EXT`, `W_EXT`, `W_FLAT`, `LATTICE`):
//! - 6 Dual-Sign `I2+I4` + 4-Octave `AB01` GPU-CRT channels emitting direct `(seed, x, z)` collisions
//! - 1 Zero-`q` GPU Origin `(0, 0)` + `2^19/2^20` Multi-Noise Lattice channel (`GPU_ORIG` + `GPU_LAT`)
//! - Pre-compiled per-GPU OpenCL kernel cache (all 7 channels compiled once, <0.1ms switch)
//! - Lock-free `AtomicU64` batch cursor per channel (0% duplicate work across GPUs)
//! - Dynamic ratchet exact `MC-Measure 26.3` verification + live terminal & HTTP web dashboard

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::Write;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::biomes::{GateMode, NoiseKind, ALL_BIOMES};
use crate::connectivity::Scout;
use crate::engine_control::{
    BiomeRule, ChannelIntervalCursor, ChannelTuning, LiveBiomeRow, LiveChannelInfo, LiveFindEvent,
    LiveGpuInfo, LiveSearchSnapshot, SearchControl, SearchPhase, SearchScope,
};
use crate::gpu_crt::{
    build_cl_program, build_dual_channels, build_dual_stage0_lut, build_dual_stage0_lut_weighted,
    dual_crt_build_opts, lattice_build_opts_sniper, score_crt_collision, DualChannelKind,
    DualChannelSpec, GpuCrtColl, GpuLatticeHit, CRT_DUAL_CL, FUSED5_CL, LATTICE_CL,
};
use crate::gpu_opencl::{
    check_cl, ClApi, ClCommandQueue, ClContext, ClDeviceId, ClKernel, ClMem, ClProgram,
    CL_DEVICE_MAX_COMPUTE_UNITS, CL_DEVICE_NAME, CL_DEVICE_TYPE_GPU, CL_MEM_COPY_HOST_PTR,
    CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_SUCCESS, CL_TRUE,
};
use crate::mc_verify::{init_mc_lut, measure_exact_abortable, ExactBiomeHit, DIM_OVERWORLD};
use crate::rng::{mix64, step_fork_state, HASH_OCTAVE, XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO};
use crate::web_ui::{json_escape, spawn_http_server};

#[derive(Clone)]
pub struct FleetConfig {
    pub gpu_filter: Option<Vec<usize>>,
    pub focus_biomes: Option<Vec<String>>,
    pub large_biomes: bool,
    pub unbounded: bool,
    pub scope: SearchScope,
    pub biome_rules: HashMap<String, BiomeRule>,
    pub channel_overrides: HashMap<String, ChannelTuning>,
    pub start_seed: u64,
    pub part_offset: usize,
    pub cpu_threads: usize,
    pub slice_secs: f64,
    pub refresh_secs: f64,
    pub max_seconds: Option<f64>,
    pub out_path: String,
    pub plain: bool,
    pub http_bind: Option<String>,
    pub hourly_rate: f64,
    pub control: Option<Arc<SearchControl>>,
}

#[allow(dead_code)]
pub fn list_opencl_gpus() -> Result<Vec<(usize, String, u32)>, String> {
    let gpus = discover_all_gpus(None)?;
    Ok(gpus.into_iter().map(|g| (g.index, g.name, g.cus)).collect())
}

#[allow(dead_code)]
pub fn preview_fleet_channels(
    focus: Option<&[String]>,
    large: bool,
    scope: SearchScope,
) -> Vec<(String, usize)> {
    let mut raw_channels = build_dual_channels(focus, large);
    if scope.is_origin_only() {
        let mut active: Vec<usize> = raw_channels.iter().flat_map(|c| c.all_indices()).collect();
        active.sort_unstable();
        active.dedup();
        if active.is_empty() {
            return Vec::new();
        }
        let ch_name = match scope {
            SearchScope::OriginOnlyTurbo => "ORIG_TURBO",
            _ => "ORIG_EXACT",
        };
        return vec![(ch_name.to_string(), active.len())];
    }
    let ext_kinds = [
        DualChannelKind::CExt,
        DualChannelKind::TExt,
        DualChannelKind::EExt,
        DualChannelKind::HExt,
        DualChannelKind::WExt,
    ];
    let has_all5 = ext_kinds.iter().all(|k| raw_channels.iter().any(|c| c.kind == *k));
    let mut out = Vec::new();
    if has_all5 {
        let mut union_indices: Vec<usize> = Vec::new();
        for k in ext_kinds {
            let pos = raw_channels.iter().position(|c| c.kind == k).unwrap();
            let ch = raw_channels.remove(pos);
            union_indices.extend(ch.all_indices());
        }
        union_indices.sort_unstable();
        union_indices.dedup();
        out.push(("ALL_EXT".to_string(), union_indices.len()));
    }
    for ch in raw_channels {
        out.push((ch.name.to_string(), ch.all_indices().len()));
    }
    out
}

/// Calibrated default GPU channel gate parameters (single source of truth for engine & GUI).
#[allow(dead_code)]
pub fn default_channel_tuning(channel_name: &str, large: bool) -> ChannelTuning {
    match channel_name {
        "ORIG_TURBO" => ChannelTuning {
            q_max: Some(if large { 0.00045 } else { 0.00032 }),
            q_w0: Some(0.75),
            q_w1: Some(0.25),
            hi_cut: Some(0.90),
            lo_cut: None,
            sum_min: None,
            ab01_min: None,
            top_k: None,
        },
        "ORIG_EXACT" => ChannelTuning {
            q_max: None,
            q_w0: None,
            q_w1: None,
            hi_cut: Some(0.86),
            lo_cut: None,
            sum_min: None,
            ab01_min: None,
            top_k: None,
        },
        _ => {
            let all = build_dual_channels(None, large);
            if let Some(ch) = all.into_iter().find(|c| c.name == channel_name) {
                ChannelTuning {
                    q_max: if ch.kind == DualChannelKind::Lattice { None } else { Some(ch.q_max) },
                    q_w0: if ch.kind == DualChannelKind::Lattice { None } else { Some(ch.q_w0) },
                    q_w1: if ch.kind == DualChannelKind::Lattice { None } else { Some(ch.q_w1) },
                    hi_cut: Some(ch.hi_cut),
                    lo_cut: Some(ch.lo_cut),
                    sum_min: if ch.kind == DualChannelKind::Lattice { None } else { Some(ch.sum_min) },
                    ab01_min: if ch.kind == DualChannelKind::Lattice { None } else { Some(ch.ab01_min) },
                    top_k: if ch.kind == DualChannelKind::Lattice { None } else { Some(ch.top_k) },
                }
            } else {
                ChannelTuning::default()
            }
        }
    }
}

/// Primary GPU channel driving a given Overworld biome slug in the given `SearchScope`.
#[allow(dead_code)]
pub fn primary_channel_for_biome(slug: &str, scope: SearchScope) -> &'static str {
    if scope.is_origin_only() {
        return match scope {
            SearchScope::OriginOnlyTurbo => "ORIG_TURBO",
            _ => "ORIG_EXACT",
        };
    }
    let all = build_dual_channels(None, false);
    for ch in &all {
        if ch.kind == DualChannelKind::Lattice {
            continue;
        }
        if ch.pos_biomes.iter().any(|b| b.slug == slug) || ch.neg_biomes.iter().any(|b| b.slug == slug) {
            return ch.name;
        }
    }
    "LATTICE"
}

fn apply_channel_tuning(spec: &mut DualChannelSpec, tuning: &ChannelTuning) {
    if let Some(v) = tuning.q_max {
        if v.is_finite() && v > 0.0 {
            spec.q_max = v;
        }
    }
    if let Some(v) = tuning.q_w0 {
        if v.is_finite() && v >= 0.0 {
            spec.q_w0 = v;
        }
    }
    if let Some(v) = tuning.q_w1 {
        if v.is_finite() && v >= 0.0 {
            spec.q_w1 = v;
        }
    }
    if let Some(v) = tuning.hi_cut {
        if v.is_finite() && v > 0.0 {
            spec.hi_cut = v;
        }
    }
    if let Some(v) = tuning.lo_cut {
        if v.is_finite() && v >= 0.0 {
            spec.lo_cut = v;
        }
    }
    if let Some(v) = tuning.sum_min {
        if v.is_finite() && v >= 0.0 {
            spec.sum_min = v;
        }
    }
    if let Some(v) = tuning.ab01_min {
        if v.is_finite() && v >= 0.0 {
            spec.ab01_min = v;
        }
    }
    if let Some(tk) = tuning.top_k {
        spec.top_k = tk.clamp(6, 96);
    }
}

fn canonical_salt_index(kind: DualChannelKind) -> u64 {
    match kind {
        DualChannelKind::AllExt => 1,
        DualChannelKind::WFlat => 2,
        DualChannelKind::Lattice => 3,
        DualChannelKind::CExt => 4,
        DualChannelKind::TExt => 5,
        DualChannelKind::EExt => 6,
        DualChannelKind::HExt => 7,
        DualChannelKind::WExt => 8,
        DualChannelKind::OriginTurbo => 9,
        DualChannelKind::OriginExact => 10,
    }
}

/// Bitmask of the 5 fused Stage-0 channels for `ORIG_TURBO`:
/// bit 0 = C ext, bit 1 = T ext, bit 2 = E ext, bit 3 = H ext, bit 4 = T flat (mid-band).
fn origin_turbo_bit_for_biome(spec: &crate::biomes::BiomeSpec) -> u32 {
    if spec.river() {
        1u32 << 6 // W_FLAT (Weirdness yo≈0 for River & Frozen River!)
    } else if spec.primary == NoiseKind::Weirdness {
        1u32 << 5 // W_EXT (Weirdness yo≈0.5 for Sulfur Caves, Peaks, Meadow, Cherry, Windswept!)
    } else if spec.mode == GateMode::MidBandFlat {
        1u32 << 4 // T_FLAT (Temperature yo≈0 for mid-band Forest/Plains/Oceans)
    } else {
        match spec.primary {
            NoiseKind::Continentalness => 1u32 << 0,
            NoiseKind::Temperature => 1u32 << 1,
            NoiseKind::Erosion => 1u32 << 2,
            NoiseKind::Humidity => 1u32 << 3,
            NoiseKind::Weirdness => 1u32 << 5,
        }
    }
}

struct DiscoveredGpu {
    index: usize,
    dev_ptr: usize,
    name: String,
    cus: u32,
}

fn discover_all_gpus(filter: Option<&[usize]>) -> Result<Vec<DiscoveredGpu>, String> {
    unsafe {
        let api = ClApi::load()?;
        let mut nplat = 0u32;
        check_cl((api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat), "clGetPlatformIDs")?;
        let mut plats = vec![ptr::null_mut(); nplat as usize];
        check_cl((api.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), ptr::null_mut()), "clGetPlatformIDs")?;

        let mut gpus = Vec::new();
        let mut idx = 0usize;
        for plat in plats {
            let mut ndev = 0u32;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut ndev) == CL_SUCCESS && ndev > 0 {
                let mut devs = vec![ptr::null_mut(); ndev as usize];
                check_cl((api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, ndev, devs.as_mut_ptr(), ptr::null_mut()), "clGetDeviceIDs")?;
                for dev in devs {
                    if filter.map_or(true, |f| f.contains(&idx)) {
                        let mut name_buf = [0u8; 256];
                        (api.clGetDeviceInfo)(dev, CL_DEVICE_NAME, 256, name_buf.as_mut_ptr() as *mut c_void, ptr::null_mut());
                        let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                            .to_string_lossy()
                            .trim()
                            .to_string();
                        let mut cus = 0u32;
                        (api.clGetDeviceInfo)(dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut cus as *mut u32 as *mut c_void, ptr::null_mut());
                        gpus.push(DiscoveredGpu {
                            index: idx,
                            dev_ptr: dev as usize,
                            name,
                            cus,
                        });
                    }
                    idx += 1;
                }
            }
        }
        if gpus.is_empty() {
            return Err("No matching OpenCL GPUs found".into());
        }
        Ok(gpus)
    }
}

struct ChannelRuntime {
    spec: DualChannelSpec,
    sub_specs: Vec<DualChannelSpec>,
    biomes_count: usize,
    base_s0: u64,
    batch_raw_seeds: u64,
    next_batch_idx: AtomicU64,
    cursor: Option<ChannelIntervalCursor>,
    total_raw_seeds: AtomicU64,
    gpu_millis: AtomicU64,
    active_gpus: AtomicUsize,
}

struct GpuTelemetry {
    name: String,
    cus: u32,
    raw_seeds: AtomicU64,
    active_channel: AtomicUsize,
    replays: AtomicU64,
}

#[derive(Clone)]
struct LeaderEntry {
    hit: ExactBiomeHit,
    found_at_secs: f64,
    is_wr: bool,
}

#[derive(Clone)]
struct RecentEvent {
    slug: String,
    name: String,
    is_origin: bool,
    area: u64,
    wr: u64,
    pct: f64,
    seed: i64,
    x: i64,
    z: i64,
    y: i32,
    width: i64,
    height: i64,
    t: f64,
    is_wr: bool,
}

enum CpuWorkBatch {
    Crt { ch_idx: usize, sub_idx: Option<usize>, colls: Vec<GpuCrtColl> },
    Lattice { hits: Vec<GpuLatticeHit> },
}

enum CompiledChannel {
    Crt {
        prog: ClProgram,
        d_lut: ClMem,
        k_filter: [ClKernel; 2],
        k_init: [ClKernel; 2],
        k_scan: [ClKernel; 2],
    },
    FusedExt {
        f_prog: ClProgram,
        k_fused: [ClKernel; 2],
        d_luts: ClMem,
        d_consts: [ClMem; 7],
        sub_progs: Vec<ClProgram>,
        k_init: Vec<[ClKernel; 2]>,
        k_scan: Vec<[ClKernel; 2]>,
    },
    Lattice {
        prog: ClProgram,
        k_orig: [ClKernel; 2],
        k_lat: [ClKernel; 2],
    },
    OriginTurbo {
        f_prog: ClProgram,
        k_fused: [ClKernel; 2],
        k_single: [[ClKernel; 2]; 7],
        d_luts: ClMem,
        d_consts: [ClMem; 7],
        lat_prog: ClProgram,
        k_surv: [[ClKernel; 2]; 5],
    },
    OriginExact {
        prog: ClProgram,
        k_orig: [ClKernel; 2],
    },
}

struct GpuVramSlot {
    queue: ClCommandQueue,
    d_seeds: ClMem,
    d_seeds_len: ClMem,
    d_oct0a: ClMem,
    d_oct0b: ClMem,
    d_oct1a: ClMem,
    d_oct1b: ClMem,
    d_colls: ClMem,
    d_lhits: ClMem,
    d_out_len: ClMem,
    d_overflow: ClMem,
    d_f_seeds: [ClMem; 5],
    d_f_lens: [ClMem; 5],
    d_f_colls: [ClMem; 5],
    d_f_clens: [ClMem; 5],
    h_colls: Vec<GpuCrtColl>,
    h_lhits: Vec<GpuLatticeHit>,
    in_flight_s0: u64,
    in_flight_offset: u64,
    in_flight_count: u64,
    in_flight_ch: usize,
    in_flight_lat_sub: u8, // 0 = CRT, 1 = GPU_ORIG, 2 = GPU_LAT, 3 = FUSED5
    in_flight_active_mask: u32,
}

fn batch_raw_for_channel(spec: &DualChannelSpec) -> u64 {
    match spec.kind {
        DualChannelKind::Lattice | DualChannelKind::OriginExact => 1u64 << 22, // 4M seeds/batch
        DualChannelKind::OriginTurbo | DualChannelKind::AllExt => 1u64 << 28,  // 268M seeds/batch
        _ => {
            // Exact 4D Stage-0 phase-space pass rate so we ALWAYS stay well below max_crunchy (131K)
            // and max_out (65K) -> ZERO overflow replays for ANY sniper q_max / (q_w0, q_w1) / top_k!
            let pi = std::f64::consts::PI;
            let q = (spec.q_max as f64).max(1e-6);
            let p_pass = if spec.flat_w {
                let v4 = 0.5 * pi * pi * q * q;
                let r = q.sqrt().min(0.5);
                v4.min((2.0 * r).powi(4)).min(1.0)
            } else {
                let w0 = (spec.q_w0 as f64).max(1e-4);
                let w1 = (spec.q_w1 as f64).max(1e-4);
                let v4 = 0.5 * pi * pi * q * q / (w0 * w1);
                let a0 = (pi * (q / w0)).min(1.0);
                let a1 = (pi * (q / w1)).min(1.0);
                v4.min(a0 * a1).min(1.0)
            };
            let sign_mult = if spec.only_pos || spec.only_neg { 1.0 } else { 2.0 };
            let max_per_seed = (spec.top_k as f64 * sign_mult).max(6.0);
            // Guarantee crunchy_seeds * max_per_seed stays well below max_out (65,536) even with Xoroshiro correlation!
            let target_crunchy = (28_000.0 / max_per_seed).clamp(256.0, 20_000.0);
            let raw = (target_crunchy / p_pass.max(1e-7)) as u64;
            let clamped = raw.clamp(1u64 << 17, 1u64 << 28);
            (clamped & !0xFFFFu64).max(1u64 << 17)
        }
    }
}

unsafe fn compile_channel_for_gpu(
    api: &ClApi,
    ctx: ClContext,
    dev: ClDeviceId,
    spec: &DualChannelSpec,
    sub_specs: &[DualChannelSpec],
    channel_overrides: &HashMap<String, ChannelTuning>,
    large: bool,
    unbounded: bool,
    slots: &[GpuVramSlot; 2],
    max_crunchy: u32,
    max_out: u32,
) -> Result<CompiledChannel, String> {
    let mk_k = |prog: ClProgram, nm: &str| -> Result<ClKernel, String> {
        let c = CString::new(nm).unwrap();
        let mut ke = 0;
        let k = (api.clCreateKernel)(prog, c.as_ptr(), &mut ke);
        check_cl(ke, nm)?;
        Ok(k)
    };
    macro_rules! sa {
        ($k:expr, $i:expr, $v:expr) => {{
            let val = $v;
            check_cl(
                (api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void),
                stringify!($k),
            )?;
        }};
    }

    if spec.kind == DualChannelKind::AllExt {
        assert_eq!(sub_specs.len(), 5, "AllExt requires 5 extreme channels");
        let f_prog = build_cl_program(api, ctx, dev, FUSED5_CL, "-cl-mad-enable -cl-fast-relaxed-math")?;
        let mut all_luts = Vec::with_capacity(5 * 2048);
        let mut noise_lo = [0u64; 5];
        let mut noise_hi = [0u64; 5];
        let mut h0_lo = [0u64; 5];
        let mut h0_hi = [0u64; 5];
        let mut h1_lo = [0u64; 5];
        let mut h1_hi = [0u64; 5];
        let mut qmax = [0.0f32; 5];
        for (c, sub) in sub_specs.iter().enumerate() {
            let nh = sub.gate_noise.fork_hash(large);
            noise_lo[c] = nh.lo;
            noise_hi[c] = nh.hi;
            let first = sub.gate_noise.first_octave(large);
            let off1 = sub.gate_noise.active_octaves()[1].0 as i32;
            let h0s = step_fork_state(HASH_OCTAVE[(first + 12) as usize]);
            let h1s = step_fork_state(HASH_OCTAVE[(first + off1 + 12) as usize]);
            h0_lo[c] = h0s.lo;
            h0_hi[c] = h0s.hi;
            h1_lo[c] = h1s.lo;
            h1_hi[c] = h1s.hi;
            qmax[c] = sub.q_max;
            let lut = build_dual_stage0_lut(sub.gate_noise, false, sub.q_max, large);
            all_luts.extend_from_slice(&lut);
        }
        let mk_ro = |ptr_v: *const c_void, bytes: usize, tag: &str| -> Result<ClMem, String> {
            let mut be = 0;
            let m = (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, ptr_v as *mut c_void, &mut be);
            check_cl(be, tag)?;
            Ok(m)
        };
        let d_luts = mk_ro(all_luts.as_ptr() as *const c_void, all_luts.len() * 4, "d_f5_luts")?;
        let d_consts = [
            mk_ro(noise_lo.as_ptr() as *const c_void, 40, "d_nlo")?,
            mk_ro(noise_hi.as_ptr() as *const c_void, 40, "d_nhi")?,
            mk_ro(h0_lo.as_ptr() as *const c_void, 40, "d_h0lo")?,
            mk_ro(h0_hi.as_ptr() as *const c_void, 40, "d_h0hi")?,
            mk_ro(h1_lo.as_ptr() as *const c_void, 40, "d_h1lo")?,
            mk_ro(h1_hi.as_ptr() as *const c_void, 40, "d_h1hi")?,
            mk_ro(qmax.as_ptr() as *const c_void, 20, "d_qmax")?,
        ];

        let mut k_fused = [ptr::null_mut(); 2];
        for s in 0..2 {
            let sl = &slots[s];
            k_fused[s] = mk_k(f_prog, "filter_q1_fused5")?;
            sa!(k_fused[s], 1, d_luts);
            sa!(k_fused[s], 2, d_consts[0]);
            sa!(k_fused[s], 3, d_consts[1]);
            sa!(k_fused[s], 4, d_consts[2]);
            sa!(k_fused[s], 5, d_consts[3]);
            sa!(k_fused[s], 6, d_consts[4]);
            sa!(k_fused[s], 7, d_consts[5]);
            sa!(k_fused[s], 8, d_consts[6]);
            sa!(k_fused[s], 10, sl.d_f_seeds[0]);
            sa!(k_fused[s], 11, sl.d_f_lens[0]);
            sa!(k_fused[s], 12, sl.d_f_seeds[1]);
            sa!(k_fused[s], 13, sl.d_f_lens[1]);
            sa!(k_fused[s], 14, sl.d_f_seeds[2]);
            sa!(k_fused[s], 15, sl.d_f_lens[2]);
            sa!(k_fused[s], 16, sl.d_f_seeds[3]);
            sa!(k_fused[s], 17, sl.d_f_lens[3]);
            sa!(k_fused[s], 18, sl.d_f_seeds[4]);
            sa!(k_fused[s], 19, sl.d_f_lens[4]);
            sa!(k_fused[s], 20, max_crunchy);
            sa!(k_fused[s], 21, XRSR_MIX1);
            sa!(k_fused[s], 22, XRSR_MIX2);
            sa!(k_fused[s], 23, sl.d_overflow);
        }

        let mut sub_progs = Vec::with_capacity(5);
        let mut k_init = Vec::with_capacity(5);
        let mut k_scan = Vec::with_capacity(5);
        for (c, sub) in sub_specs.iter().enumerate() {
            let opts = dual_crt_build_opts(sub, large, unbounded);
            let prog = build_cl_program(api, ctx, dev, CRT_DUAL_CL, &opts)?;
            let mut ki = [ptr::null_mut(); 2];
            let mut ks = [ptr::null_mut(); 2];
            for s in 0..2 {
                let sl = &slots[s];
                ki[s] = mk_k(prog, "init_0ab_dual")?;
                ks[s] = mk_k(prog, "scan_crt_0ab_dual")?;

                sa!(ki[s], 0, sl.d_f_seeds[c]);
                sa!(ki[s], 1, sl.d_f_lens[c]);
                sa!(ki[s], 2, max_crunchy);
                sa!(ki[s], 3, sl.d_oct0a);
                sa!(ki[s], 4, sl.d_oct0b);
                sa!(ki[s], 5, sl.d_oct1a);
                sa!(ki[s], 6, sl.d_oct1b);

                sa!(ks[s], 0, sl.d_f_seeds[c]);
                sa!(ks[s], 1, sl.d_f_lens[c]);
                sa!(ks[s], 2, max_crunchy);
                sa!(ks[s], 3, sl.d_oct0a);
                sa!(ks[s], 4, sl.d_oct0b);
                sa!(ks[s], 5, sl.d_oct1a);
                sa!(ks[s], 6, sl.d_oct1b);
                sa!(ks[s], 7, sub.hi_cut);
                sa!(ks[s], 8, sub.lo_cut);
                sa!(ks[s], 9, sub.sum_min);
                sa!(ks[s], 10, sub.ab01_min);
                sa!(ks[s], 11, sl.d_f_colls[c]);
                sa!(ks[s], 12, sl.d_f_clens[c]);
                sa!(ks[s], 13, max_out);
                sa!(ks[s], 14, sl.d_overflow);
            }
            sub_progs.push(prog);
            k_init.push(ki);
            k_scan.push(ks);
        }
        return Ok(CompiledChannel::FusedExt {
            f_prog,
            k_fused,
            d_luts,
            d_consts,
            sub_progs,
            k_init,
            k_scan,
        });
    }

    if spec.kind == DualChannelKind::OriginTurbo {
        // Bit 4 = T_FLAT, Bit 6 = W_FLAT -> (1<<4)|(1<<6) = 80u
        let f_prog = build_cl_program(
            api,
            ctx,
            dev,
            FUSED5_CL,
            "-DF5_FLAT_MASK=80u -cl-mad-enable -cl-fast-relaxed-math",
        )?;
        let ov_q = |key: &str, default_q: f32| -> f32 {
            channel_overrides
                .get(key)
                .and_then(|t| t.q_max)
                .or_else(|| channel_overrides.get("ORIG_TURBO").and_then(|t| t.q_max))
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(default_q)
        };
        // Xoroshiro HASH_OCTAVE correlation-calibrated q_max (~8-15 crunchy/M across BOTH LB and SB!)
        // Slots 0..4 = fused5 (C/T/E/H crunchy + T flat), 5 = W crunchy (Sulfur/Peaks/etc.), 6 = W flat (River/Frozen River)
        let turbo_defs: [(NoiseKind, bool, f32); 7] = if large {
            [
                (NoiseKind::Continentalness, false, ov_q("C_EXT", 0.00045)),
                (NoiseKind::Temperature, false, ov_q("T_EXT", 0.00080)),
                (NoiseKind::Erosion, false, ov_q("E_EXT", 0.00042)),
                (NoiseKind::Humidity, false, ov_q("H_EXT", 0.00030)),
                (NoiseKind::Temperature, true, ov_q("LATTICE", 0.00100)),
                (NoiseKind::Weirdness, false, ov_q("W_EXT", 0.00048)),
                (NoiseKind::Weirdness, true, ov_q("W_FLAT", 0.00680)),
            ]
        } else {
            [
                (NoiseKind::Continentalness, false, ov_q("C_EXT", 0.00032)),
                (NoiseKind::Temperature, false, ov_q("T_EXT", 0.00010)),
                (NoiseKind::Erosion, false, ov_q("E_EXT", 0.00032)),
                (NoiseKind::Humidity, false, ov_q("H_EXT", 0.00048)),
                (NoiseKind::Temperature, true, ov_q("LATTICE", 0.00030)),
                (NoiseKind::Weirdness, false, ov_q("W_EXT", 0.00045)),
                (NoiseKind::Weirdness, true, ov_q("W_FLAT", 0.00400)),
            ]
        };
        let mut all_luts = Vec::with_capacity(7 * 2048);
        let mut noise_lo = [0u64; 7];
        let mut noise_hi = [0u64; 7];
        let mut h0_lo = [0u64; 7];
        let mut h0_hi = [0u64; 7];
        let mut h1_lo = [0u64; 7];
        let mut h1_hi = [0u64; 7];
        let mut qmax = [0.0f32; 7];
        for (c, &(nk, flat, qm)) in turbo_defs.iter().enumerate() {
            let nh = nk.fork_hash(large);
            noise_lo[c] = nh.lo;
            noise_hi[c] = nh.hi;
            let first = nk.first_octave(large);
            let off1 = nk.active_octaves()[1].0 as i32;
            let h0s = step_fork_state(HASH_OCTAVE[(first + 12) as usize]);
            let h1s = step_fork_state(HASH_OCTAVE[(first + off1 + 12) as usize]);
            h0_lo[c] = h0s.lo;
            h0_hi[c] = h0s.hi;
            h1_lo[c] = h1s.lo;
            h1_hi[c] = h1s.hi;
            qmax[c] = qm;
            let lut = build_dual_stage0_lut(nk, flat, qm, large);
            all_luts.extend_from_slice(&lut);
        }
        let mk_ro = |ptr_v: *const c_void, bytes: usize, tag: &str| -> Result<ClMem, String> {
            let mut be = 0;
            let m = (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, ptr_v as *mut c_void, &mut be);
            check_cl(be, tag)?;
            Ok(m)
        };
        let d_luts = mk_ro(all_luts.as_ptr() as *const c_void, all_luts.len() * 4, "ot_luts")?;
        let d_consts = [
            mk_ro(noise_lo.as_ptr() as *const c_void, 56, "ot_nlo")?,
            mk_ro(noise_hi.as_ptr() as *const c_void, 56, "ot_nhi")?,
            mk_ro(h0_lo.as_ptr() as *const c_void, 56, "ot_h0lo")?,
            mk_ro(h0_hi.as_ptr() as *const c_void, 56, "ot_h0hi")?,
            mk_ro(h1_lo.as_ptr() as *const c_void, 56, "ot_h1lo")?,
            mk_ro(h1_hi.as_ptr() as *const c_void, 56, "ot_h1hi")?,
            mk_ro(qmax.as_ptr() as *const c_void, 28, "ot_qmax")?,
        ];
        let mut k_fused = [ptr::null_mut(); 2];
        for s in 0..2 {
            let sl = &slots[s];
            k_fused[s] = mk_k(f_prog, "filter_q1_fused5")?;
            sa!(k_fused[s], 1, d_luts);
            for ci in 0..7 {
                sa!(k_fused[s], (2 + ci) as u32, d_consts[ci]);
            }
            for c in 0..5 {
                sa!(k_fused[s], (10 + 2 * c) as u32, sl.d_f_seeds[c]);
                sa!(k_fused[s], (11 + 2 * c) as u32, sl.d_f_lens[c]);
            }
            sa!(k_fused[s], 20, max_crunchy);
            sa!(k_fused[s], 21, XRSR_MIX1);
            sa!(k_fused[s], 22, XRSR_MIX2);
            sa!(k_fused[s], 23, sl.d_overflow);
        }
        let mut k_single = [[ptr::null_mut(); 2]; 7];
        for c in 0..7 {
            let cu = c as u32;
            let buf_c = if c < 5 { c } else { 0 };
            for s in 0..2 {
                let sl = &slots[s];
                k_single[c][s] = mk_k(f_prog, "filter_q1_single")?;
                sa!(k_single[c][s], 1, cu);
                sa!(k_single[c][s], 2, d_luts);
                for ci in 0..7 {
                    sa!(k_single[c][s], (3 + ci) as u32, d_consts[ci]);
                }
                sa!(k_single[c][s], 10, sl.d_f_seeds[buf_c]);
                sa!(k_single[c][s], 11, sl.d_f_lens[buf_c]);
                sa!(k_single[c][s], 12, max_crunchy);
                sa!(k_single[c][s], 13, XRSR_MIX1);
                sa!(k_single[c][s], 14, XRSR_MIX2);
                sa!(k_single[c][s], 15, sl.d_overflow);
            }
        }
        let lat_opts = lattice_build_opts_sniper(large, spec.sniper_climate.is_some());
        let lat_prog = build_cl_program(api, ctx, dev, LATTICE_CL, &lat_opts)?;
        let mut k_surv = [[ptr::null_mut(); 2]; 5];
        for c in 0..5 {
            for s in 0..2 {
                let sl = &slots[s];
                k_surv[c][s] = mk_k(lat_prog, "scan_origin_survivors_gpu")?;
                sa!(k_surv[c][s], 0, sl.d_f_seeds[c]);
                sa!(k_surv[c][s], 1, sl.d_f_lens[c]);
                sa!(k_surv[c][s], 2, max_crunchy);
                sa!(k_surv[c][s], 3, spec.hi_cut);
                sa!(k_surv[c][s], 4, sl.d_lhits);
                sa!(k_surv[c][s], 5, sl.d_out_len);
                sa!(k_surv[c][s], 6, max_out);
                sa!(k_surv[c][s], 7, sl.d_overflow);
                if let Some(cl) = spec.sniper_climate {
                    sa!(k_surv[c][s], 8, [cl.t_min, cl.t_max, cl.c_min, cl.c_max]);
                    sa!(k_surv[c][s], 9, [cl.h_min, cl.h_max, cl.e_min, cl.e_max]);
                    sa!(k_surv[c][s], 10, [cl.w_min, cl.w_max]);
                }
            }
        }
        return Ok(CompiledChannel::OriginTurbo {
            f_prog,
            k_fused,
            k_single,
            d_luts,
            d_consts,
            lat_prog,
            k_surv,
        });
    }

    if spec.kind == DualChannelKind::OriginExact {
        let opts = lattice_build_opts_sniper(large, spec.sniper_climate.is_some());
        let prog = build_cl_program(api, ctx, dev, LATTICE_CL, &opts)?;
        let mut k_orig = [ptr::null_mut(); 2];
        for s in 0..2 {
            let sl = &slots[s];
            k_orig[s] = mk_k(prog, "scan_origin_gpu")?;
            sa!(k_orig[s], 2, spec.hi_cut);
            sa!(k_orig[s], 3, sl.d_lhits);
            sa!(k_orig[s], 4, sl.d_out_len);
            sa!(k_orig[s], 5, max_out);
            sa!(k_orig[s], 6, sl.d_overflow);
            if let Some(cl) = spec.sniper_climate {
                sa!(k_orig[s], 7, [cl.t_min, cl.t_max, cl.c_min, cl.c_max]);
                sa!(k_orig[s], 8, [cl.h_min, cl.h_max, cl.e_min, cl.e_max]);
                sa!(k_orig[s], 9, [cl.w_min, cl.w_max]);
            }
        }
        return Ok(CompiledChannel::OriginExact { prog, k_orig });
    }

    if spec.kind == DualChannelKind::Lattice {
        let opts = lattice_build_opts_sniper(large, spec.sniper_climate.is_some());
        let prog = build_cl_program(api, ctx, dev, LATTICE_CL, &opts)?;
        let mut k_orig = [ptr::null_mut(); 2];
        let mut k_lat = [ptr::null_mut(); 2];
        for s in 0..2 {
            let sl = &slots[s];
            k_orig[s] = mk_k(prog, "scan_origin_gpu")?;
            k_lat[s] = mk_k(prog, "scan_lattice_wg_gpu")?;
            sa!(k_orig[s], 2, spec.hi_cut);
            sa!(k_orig[s], 3, sl.d_lhits);
            sa!(k_orig[s], 4, sl.d_out_len);
            sa!(k_orig[s], 5, max_out);
            sa!(k_orig[s], 6, sl.d_overflow);

            sa!(k_lat[s], 2, spec.lo_cut);
            sa!(k_lat[s], 3, sl.d_lhits);
            sa!(k_lat[s], 4, sl.d_out_len);
            sa!(k_lat[s], 5, max_out);
            sa!(k_lat[s], 6, sl.d_overflow);
            if let Some(cl) = spec.sniper_climate {
                sa!(k_orig[s], 7, [cl.t_min, cl.t_max, cl.c_min, cl.c_max]);
                sa!(k_orig[s], 8, [cl.h_min, cl.h_max, cl.e_min, cl.e_max]);
                sa!(k_orig[s], 9, [cl.w_min, cl.w_max]);
                sa!(k_lat[s], 7, [cl.t_min, cl.t_max, cl.c_min, cl.c_max]);
                sa!(k_lat[s], 8, [cl.h_min, cl.h_max, cl.e_min, cl.e_max]);
            }
        }
        return Ok(CompiledChannel::Lattice { prog, k_orig, k_lat });
    }

    let opts = dual_crt_build_opts(spec, large, unbounded);
    let prog = build_cl_program(api, ctx, dev, CRT_DUAL_CL, &opts)?;
    let first = spec.gate_noise.first_octave(large);
    let off1 = spec.gate_noise.active_octaves()[1].0 as i32;
    let h0s = step_fork_state(HASH_OCTAVE[(first + 12) as usize]);
    let h1s = step_fork_state(HASH_OCTAVE[(first + off1 + 12) as usize]);
    let lut = build_dual_stage0_lut_weighted(spec.gate_noise, spec.flat_w, spec.q_max, spec.q_w0, spec.q_w1, large);
    let mut lut_err = 0;
    let d_lut = (api.clCreateBuffer)(
        ctx,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        lut.len() * 4,
        lut.as_ptr() as *mut c_void,
        &mut lut_err,
    );
    check_cl(lut_err, "d_lut")?;

    let mut k_filter = [ptr::null_mut(); 2];
    let mut k_init = [ptr::null_mut(); 2];
    let mut k_scan = [ptr::null_mut(); 2];
    for s in 0..2 {
        let sl = &slots[s];
        k_filter[s] = mk_k(prog, "filter_q1_dual")?;
        k_init[s] = mk_k(prog, "init_0ab_dual")?;
        k_scan[s] = mk_k(prog, "scan_crt_0ab_dual")?;

        sa!(k_filter[s], 1, spec.q_max);
        sa!(k_filter[s], 2, sl.d_seeds);
        sa!(k_filter[s], 3, sl.d_seeds_len);
        sa!(k_filter[s], 4, max_crunchy);
        sa!(k_filter[s], 5, h0s.lo);
        sa!(k_filter[s], 6, h0s.hi);
        sa!(k_filter[s], 7, h1s.lo);
        sa!(k_filter[s], 8, h1s.hi);
        sa!(k_filter[s], 9, d_lut);
        sa!(k_filter[s], 10, XRSR_MIX1);
        sa!(k_filter[s], 11, XRSR_MIX2);
        sa!(k_filter[s], 12, sl.d_overflow);

        sa!(k_init[s], 0, sl.d_seeds);
        sa!(k_init[s], 1, sl.d_seeds_len);
        sa!(k_init[s], 2, max_crunchy);
        sa!(k_init[s], 3, sl.d_oct0a);
        sa!(k_init[s], 4, sl.d_oct0b);
        sa!(k_init[s], 5, sl.d_oct1a);
        sa!(k_init[s], 6, sl.d_oct1b);

        sa!(k_scan[s], 0, sl.d_seeds);
        sa!(k_scan[s], 1, sl.d_seeds_len);
        sa!(k_scan[s], 2, max_crunchy);
        sa!(k_scan[s], 3, sl.d_oct0a);
        sa!(k_scan[s], 4, sl.d_oct0b);
        sa!(k_scan[s], 5, sl.d_oct1a);
        sa!(k_scan[s], 6, sl.d_oct1b);
        sa!(k_scan[s], 7, spec.hi_cut);
        sa!(k_scan[s], 8, spec.lo_cut);
        sa!(k_scan[s], 9, spec.sum_min);
        sa!(k_scan[s], 10, spec.ab01_min);
        sa!(k_scan[s], 11, sl.d_colls);
        sa!(k_scan[s], 12, sl.d_out_len);
        sa!(k_scan[s], 13, max_out);
        sa!(k_scan[s], 14, sl.d_overflow);
    }
    Ok(CompiledChannel::Crt { prog, d_lut, k_filter, k_init, k_scan })
}

/// Pure mid-band biomes whose primary channel is `LATTICE` (so `LATTICE`'s scheduling weight
/// tracks its OWN unbeaten biomes instead of double-counting all 56 CRT biomes!).
fn is_lattice_primary(slug: &str) -> bool {
    matches!(
        slug,
        "ocean"
            | "cold_ocean"
            | "lukewarm_ocean"
            | "forest"
            | "plains"
            | "savanna"
            | "taiga"
            | "jungle"
            | "old_growth_birch_forest"
            | "birch_forest"
            | "sparse_jungle"
            | "beach"
    )
}

#[inline]
fn is_wr_done(best_exact_area: &[AtomicU64], rules: &[BiomeRule], bidx: usize, large: bool) -> bool {
    if rules[bidx].keep_hunting_past_wr {
        return false;
    }
    let wr = ALL_BIOMES[bidx].wr_target(large, false);
    let target = rules[bidx].min_area.map_or(wr, |m| m.max(wr));
    best_exact_area[bidx].load(Ordering::Relaxed) > target
}

#[inline]
fn is_orig_wr_done(best_orig_area: &[AtomicU64], rules: &[BiomeRule], bidx: usize, large: bool) -> bool {
    if rules[bidx].keep_hunting_past_wr {
        return false;
    }
    let wr = ALL_BIOMES[bidx].wr_target(large, true);
    let target = rules[bidx].min_area.map_or(wr, |m| m.max(wr));
    best_orig_area[bidx].load(Ordering::Relaxed) > target
}

fn wr_progress_counts(best_exact_area: &[AtomicU64], rules: &[BiomeRule], large: bool) -> (usize, usize) {
    let mut wr_broken = 0usize;
    let mut hot85 = 0usize;
    for (bidx, spec) in ALL_BIOMES.iter().enumerate() {
        if spec.dim != DIM_OVERWORLD {
            continue;
        }
        let best = best_exact_area[bidx].load(Ordering::Relaxed);
        let wr = spec.wr_target(large, false).max(1);
        if is_wr_done(best_exact_area, rules, bidx, large) {
            wr_broken += 1;
        } else if (best as f64) * 100.0 / (wr as f64) >= 85.0 {
            hot85 += 1;
        }
    }
    (wr_broken, hot85)
}

/// Priority weight for a channel based on its remaining unbeaten biomes.
/// When `wr_broken >= 32` and >=6 unbeaten biomes are >=85% (endgame sniper mode), locks GPUs onto
/// >=85% channels exclusively so the final WRs to 40/40 finish fast without wasting compute on cold biomes!
fn channel_priority_weight(
    ch: &ChannelRuntime,
    best_exact_area: &[AtomicU64],
    best_orig_area: &[AtomicU64],
    rules: &[BiomeRule],
    large: bool,
) -> u64 {
    let is_lat = ch.spec.kind == DualChannelKind::Lattice;
    let (wr_broken, hot85) = wr_progress_counts(best_exact_area, rules, large);
    let sniper = wr_broken >= 32 && hot85 >= 6;

    let mut w = 0u64;
    let mut any_unb = false;
    let mut any_orig_unb = false;
    for bidx in ch.spec.all_indices() {
        let spec = &ALL_BIOMES[bidx];
        if is_lat && !is_orig_wr_done(best_orig_area, rules, bidx, large) {
            any_orig_unb = true;
        }
        if is_wr_done(best_exact_area, rules, bidx, large) {
            continue;
        }
        let best = best_exact_area[bidx].load(Ordering::Relaxed);
        let wr = spec.wr_target(large, false).max(1);
        any_unb = true;
        if is_lat && !is_lattice_primary(spec.slug) {
            continue;
        }
        let pct = (best as f64) * 100.0 / (wr as f64);
        let base_w = if sniper {
            if pct >= 90.0 {
                20
            } else if pct >= 85.0 {
                10
            } else {
                0
            }
        } else if pct >= 90.0 {
            18
        } else if pct >= 80.0 {
            10
        } else if pct >= 70.0 {
            5
        } else if pct >= 55.0 {
            2
        } else {
            1
        };
        w += base_w * rules[bidx].eff_priority();
    }
    if is_lat && any_orig_unb {
        // Keep GPU_ORIG actively hunting (0,0) records even if mid-band oceans/land are done!
        return w.max(6);
    }
    if is_lat && w == 0 && any_unb && !sniper {
        return 2;
    }
    w
}

fn pick_next_channel(
    channels: &[ChannelRuntime],
    best_exact_area: &[AtomicU64],
    best_orig_area: &[AtomicU64],
    rules: &[BiomeRule],
    large: bool,
    prev: Option<usize>,
    gpu_idx: usize,
) -> Option<usize> {
    let n = channels.len();
    let is_avail = |i: usize| -> bool {
        channels[i].cursor.as_ref().map_or(true, |c| !c.is_exhausted())
    };
    let avail_count = (0..n).filter(|&i| is_avail(i)).count();
    if avail_count == 0 {
        return None;
    }
    if n == 1 {
        return Some(0);
    }
    let weights: Vec<u64> = channels
        .iter()
        .enumerate()
        .map(|(i, c)| {
            if is_avail(i) {
                channel_priority_weight(c, best_exact_area, best_orig_area, rules, large)
            } else {
                0
            }
        })
        .collect();
    let any_unbeaten = weights.iter().any(|&w| w > 0);
    let mut best_i = None;
    let mut best_key = (usize::MAX, u64::MAX, usize::MAX);
    for i in 0..n {
        if !is_avail(i) {
            continue;
        }
        let w = weights[i];
        if any_unbeaten && w == 0 {
            continue;
        }
        if prev == Some(i) && avail_count > 1 {
            let other_elig = (0..n).any(|j| j != i && is_avail(j) && (!any_unbeaten || weights[j] > 0));
            if other_elig {
                continue;
            }
        }
        let weight = w.max(1);
        let active = channels[i].active_gpus.load(Ordering::Relaxed);
        let eff_millis = (channels[i].gpu_millis.load(Ordering::Relaxed) * 100) / weight;
        let tie = (i + n - (gpu_idx % n)) % n;
        let key = (active, eff_millis, tie);
        if key < best_key {
            best_key = key;
            best_i = Some(i);
        }
    }
    best_i.or_else(|| (0..n).find(|&i| is_avail(i)))
}

fn fmt_area(a: u64) -> String {
    if a == 0 {
        return "-".to_string();
    }
    if a >= 1_000_000_000 {
        format!("{:.3}B", a as f64 / 1e9)
    } else if a >= 1_000_000 {
        format!("{:.3}m", a as f64 / 1e6)
    } else {
        format!("{:.1}k", a as f64 / 1e3)
    }
}

fn render_dashboard(
    t0: &Instant,
    large: bool,
    scope: SearchScope,
    gpus: &[GpuTelemetry],
    channels: &[ChannelRuntime],
    active_biome_indices: &[usize],
    leaders: &[Option<LeaderEntry>],
    crt_total: u64,
    verified_total: u64,
    out_path: &str,
    plain: bool,
    final_frame: bool,
) {
    let elapsed = t0.elapsed().as_secs_f64();
    let tot_raw: u64 = gpus.iter().map(|g| g.raw_seeds.load(Ordering::Relaxed)).sum();
    let agg_bps = (tot_raw as f64 / elapsed.max(1e-6)) / 1e9;
    let tot_replays: u64 = gpus.iter().map(|g| g.replays.load(Ordering::Relaxed)).sum();
    let orig_only = scope.is_origin_only();

    let mut populated = 0usize;
    let mut wr_broken = 0usize;
    let mut rows: Vec<(f64, usize, Option<&LeaderEntry>)> = Vec::with_capacity(active_biome_indices.len());
    for &bidx in active_biome_indices {
        let spec = &ALL_BIOMES[bidx];
        let wr = spec.wr_target(large, orig_only).max(1) as f64;
        if let Some(ref le) = leaders[bidx] {
            populated += 1;
            if le.is_wr {
                wr_broken += 1;
            }
            let pct = 100.0 * (le.hit.area_blocks as f64) / wr;
            rows.push((pct, bidx, Some(le)));
        } else {
            rows.push((-1.0, bidx, None));
        }
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut buf = String::with_capacity(8192);
    if !plain && !final_frame {
        buf.push_str("\x1b[2J\x1b[H");
    } else {
        buf.push('\n');
    }
    let hrs = (elapsed as u64) / 3600;
    let mins = ((elapsed as u64) % 3600) / 60;
    let secs = (elapsed as u64) % 60;
    let scope_tag = match scope {
        SearchScope::Bounded30M => "BOUNDED_30M",
        SearchScope::Unbounded => "ALL_331x331",
        SearchScope::OriginOnlyTurbo => "ORIGIN_TURBO",
        SearchScope::OriginOnlyExact => "ORIGIN_EXACT",
    };
    buf.push_str(&format!(
        "=== MYCELIUM FLEET | {:02}:{:02}:{:02} | {} {} | {} GPUs @ {:.2} B/s ({:.3}T raw) | {}/{} biomes | WRs BROKEN: {} | GPU_HITS:{} ver:{} ===\n",
        hrs, mins, secs,
        if large { "LARGE_BIOMES" } else { "SMALL_BIOMES" },
        scope_tag,
        gpus.len(),
        agg_bps,
        tot_raw as f64 / 1e12,
        populated,
        active_biome_indices.len(),
        wr_broken,
        crt_total,
        verified_total,
    ));
    for (gi, g) in gpus.iter().enumerate() {
        let gr = g.raw_seeds.load(Ordering::Relaxed);
        let gbps = (gr as f64 / elapsed.max(1e-6)) / 1e9;
        let ch_i = g.active_channel.load(Ordering::Relaxed);
        let ch_name = channels.get(ch_i).map_or("-", |c| c.spec.name);
        buf.push_str(&format!(
            "  GPU{}: {} ({} SMs) | {:6.2} B/s ({:.3}T) | active={:<8}{}\n",
            gi,
            g.name,
            g.cus,
            gbps,
            gr as f64 / 1e12,
            ch_name,
            if tot_replays > 0 { format!(" | ovf={}", g.replays.load(Ordering::Relaxed)) } else { String::new() }
        ));
    }
    buf.push_str(&format!("  Durable log: {}\n", out_path));
    buf.push_str(&format!(
        "{:<25} | {:>10} | {:>10} | {:>7} | {:>21} | {:<23} | {}\n",
        "BIOME", "BEST FOUND", "WR TARGET", "%WR", "SEED", "(X, Z)", "STATUS"
    ));
    buf.push_str(&"-".repeat(118));
    buf.push('\n');

    for (pct, bidx, opt) in rows {
        let spec = &ALL_BIOMES[bidx];
        let wr = spec.wr_target(large, orig_only);
        if let Some(le) = opt {
            let tag = if le.is_wr {
                "*** NEW WR ***"
            } else if pct >= 85.0 {
                "CLOSE (85%+)"
            } else if pct >= 50.0 {
                "STRONG"
            } else {
                "FOUND"
            };
            buf.push_str(&format!(
                "{:<25} | {:>10} | {:>10} | {:>6.1}% | {:>21} | {:<23} | {} ({:.0}s)\n",
                spec.slug,
                fmt_area(le.hit.area_blocks),
                fmt_area(wr),
                pct,
                le.hit.seed as i64,
                format!("({},{})", le.hit.block_x, le.hit.block_z),
                tag,
                le.found_at_secs,
            ));
        } else {
            buf.push_str(&format!(
                "{:<25} | {:>10} | {:>10} | {:>7} | {:>21} | {:<23} | searching...\n",
                spec.slug,
                "-",
                fmt_area(wr),
                "-",
                "-",
                "-",
            ));
        }
    }
    let _ = std::io::stdout().write_all(buf.as_bytes());
    let _ = std::io::stdout().flush();
}

pub fn run_fleet(fcfg: FleetConfig) -> Result<(), String> {
    init_mc_lut();

    let discovered = discover_all_gpus(fcfg.gpu_filter.as_deref())?;
    let mut raw_channels = build_dual_channels(fcfg.focus_biomes.as_deref(), fcfg.large_biomes);
    if raw_channels.is_empty() {
        return Err("No matching Overworld biomes selected for fleet.".into());
    }
    for ch in &mut raw_channels {
        if let Some(t) = fcfg.channel_overrides.get(ch.name) {
            apply_channel_tuning(ch, t);
        }
    }

    let mut active_biome_indices: Vec<usize> = raw_channels
        .iter()
        .flat_map(|c| c.all_indices())
        .collect();
    active_biome_indices.sort_unstable();
    active_biome_indices.dedup();

    // Single-biome sniper specialization: when focusing a single biome with an explicit
    // channel override (e.g. a CRT/W_FLAT sniper preset), drop unrelated channels (like LATTICE)
    // so 100% of GPU time stays locked on the highest WR/GPU-hr channel!
    if active_biome_indices.len() == 1 && !fcfg.scope.is_origin_only() {
        let ov_non_lat: Vec<&str> = raw_channels
            .iter()
            .filter(|c| c.kind != DualChannelKind::Lattice && fcfg.channel_overrides.contains_key(c.name))
            .map(|c| c.name)
            .collect();
        if !ov_non_lat.is_empty() {
            raw_channels.retain(|c| ov_non_lat.contains(&c.name));
        } else if fcfg.channel_overrides.contains_key("LATTICE") {
            raw_channels.retain(|c| c.kind == DualChannelKind::Lattice);
        }
    }

    let mut final_channels: Vec<(DualChannelSpec, Vec<DualChannelSpec>)> = Vec::new();
    if fcfg.scope.is_origin_only() {
        let union_biomes: Vec<&'static crate::biomes::BiomeSpec> =
            active_biome_indices.iter().map(|&bi| &ALL_BIOMES[bi]).collect();
        let sniper_climate = if active_biome_indices.len() == 1 {
            Some(crate::sniper::biome_climate(ALL_BIOMES[active_biome_indices[0]].slug))
        } else {
            None
        };
        // SNIPER_LAT scores live in [0.9, 2.5+] vs [0.86, 1.50] for 56-biome mode -> calibrate hi_cut accordingly!
        let (kind, name, hi_cut) = match fcfg.scope {
            SearchScope::OriginOnlyTurbo => (
                DualChannelKind::OriginTurbo,
                "ORIG_TURBO",
                if sniper_climate.is_some() { 1.35f32 } else { 0.90f32 },
            ),
            _ => (
                DualChannelKind::OriginExact,
                "ORIG_EXACT",
                if sniper_climate.is_some() {
                    let slug = ALL_BIOMES[active_biome_indices[0]].slug;
                    crate::sniper::sniper_profile(slug, fcfg.large_biomes)
                        .filter(|p| p.channel == "ORIG_EXACT")
                        .map_or(1.45f32, |p| p.hi_cut)
                } else {
                    0.86f32
                },
            ),
        };
        let mut orig_spec = DualChannelSpec {
            kind,
            name,
            gate_noise: NoiseKind::Temperature,
            scan_noise: NoiseKind::Temperature,
            flat_w: false,
            only_pos: true,
            only_neg: false,
            q_max: 1.0,
            q_w0: 0.75,
            q_w1: 0.25,
            hi_cut,
            lo_cut: 0.0,
            sum_min: 0.0,
            ab01_min: 0.0,
            ab_cut: 0.0,
            top_k: 6,
            sniper_climate,
            pos_biomes: union_biomes,
            pos_indices: active_biome_indices.clone(),
            neg_biomes: Vec::new(),
            neg_indices: Vec::new(),
        };
        if let Some(t) = fcfg.channel_overrides.get(name) {
            apply_channel_tuning(&mut orig_spec, t);
        }
        final_channels.push((orig_spec, Vec::new()));
    } else {
        // When all 5 extreme CRT channels (C/T/E/H/W) are present, fuse their Stage-0 pass into ONE
        // `ALL_EXT` channel sharing mix64 + root Xoroshiro (~2.8x faster Stage-0, +25-60% net throughput!).
        let ext_kinds = [
            DualChannelKind::CExt,
            DualChannelKind::TExt,
            DualChannelKind::EExt,
            DualChannelKind::HExt,
            DualChannelKind::WExt,
        ];
        let has_all5 = ext_kinds.iter().all(|k| raw_channels.iter().any(|c| c.kind == *k));
        if has_all5 {
            let mut sub_specs = Vec::with_capacity(5);
            for k in ext_kinds {
                let pos = raw_channels.iter().position(|c| c.kind == k).unwrap();
                sub_specs.push(raw_channels.remove(pos));
            }
            let mut union_indices: Vec<usize> = sub_specs.iter().flat_map(|s| s.all_indices()).collect();
            union_indices.sort_unstable();
            union_indices.dedup();
            let union_biomes: Vec<&'static crate::biomes::BiomeSpec> =
                union_indices.iter().map(|&bi| &ALL_BIOMES[bi]).collect();
            let all_spec = DualChannelSpec {
                kind: DualChannelKind::AllExt,
                name: "ALL_EXT",
                gate_noise: sub_specs[0].gate_noise,
                scan_noise: sub_specs[0].scan_noise,
                flat_w: false,
                only_pos: false,
                only_neg: false,
                q_max: sub_specs[0].q_max,
                q_w0: 0.75,
                q_w1: 0.25,
                hi_cut: 0.0,
                lo_cut: 0.0,
                sum_min: 0.0,
                ab01_min: 0.0,
                ab_cut: 0.0,
                top_k: 6,
                sniper_climate: None,
                pos_biomes: union_biomes,
                pos_indices: union_indices,
                neg_biomes: Vec::new(),
                neg_indices: Vec::new(),
            };
            final_channels.push((all_spec, sub_specs));
        }
        for ch in raw_channels {
            final_channels.push((ch, Vec::new()));
        }
    }
    let has_fused = final_channels
        .iter()
        .any(|(s, _)| matches!(s.kind, DualChannelKind::AllExt | DualChannelKind::OriginTurbo));

    let biome_rules: Arc<Vec<BiomeRule>> = Arc::new(
        ALL_BIOMES
            .iter()
            .map(|b| fcfg.biome_rules.get(b.slug).cloned().unwrap_or_default())
            .collect(),
    );

    let quiet = fcfg.control.as_ref().map_or(false, |c| c.quiet_stdout);
    let canonical_salts = fcfg.control.as_ref().map_or(false, |c| c.canonical_salts);

    if let Some(ref ctrl) = fcfg.control {
        if let Ok(mut s) = ctrl.snapshot.lock() {
            s.phase = SearchPhase::Compiling;
            s.large_biomes = fcfg.large_biomes;
            s.unbounded = fcfg.unbounded;
            s.scope = fcfg.scope;
            s.total_biomes = active_biome_indices.len();
            s.status_message = format!(
                "Compiling {} OpenCL channel(s) on {} GPU(s)...",
                final_channels.len(),
                discovered.len()
            );
        }
    }

    if !quiet {
        let mode_tag = match fcfg.scope {
            SearchScope::OriginOnlyTurbo => " [ORIG_TURBO]",
            SearchScope::OriginOnlyExact => " [ORIG_EXACT]",
            _ if has_fused => " [FUSED-5 ALL_EXT]",
            _ => "",
        };
        let region_tag = match fcfg.scope {
            SearchScope::OriginOnlyTurbo | SearchScope::OriginOnlyExact => "(0,0) ONLY",
            SearchScope::Unbounded => "UNBOUNDED",
            SearchScope::Bounded30M => "+/-30M & 0,0",
        };
        println!(
            "[FLEET] Initializing {} GPU(s) + {} CPU workers across {} unified GPU channel(s){} covering {} Overworld 26.3 biomes ({})...",
            discovered.len(),
            fcfg.cpu_threads,
            final_channels.len(),
            mode_tag,
            active_biome_indices.len(),
            region_tag,
        );
        for g in &discovered {
            println!("  - GPU{}: {} ({} SMs)", g.index, g.name, g.cus);
        }
    }

    let channels: Arc<Vec<ChannelRuntime>> = Arc::new(
        final_channels
            .into_iter()
            .enumerate()
            .map(|(i, (spec, sub_specs))| {
                let biomes_count = spec.all_indices().len();
                let batch_raw_seeds = batch_raw_for_channel(&spec);
                let salt_idx = if canonical_salts {
                    canonical_salt_index(spec.kind)
                } else {
                    (i as u64) + 1
                };
                let salt = mix64(salt_idx.wrapping_mul(XRSR_GOLDEN_RATIO));
                let part_shift = (fcfg.part_offset as u64)
                    .wrapping_mul(1u64 << 56)
                    .wrapping_mul(XRSR_GOLDEN_RATIO);
                let base_s0 = ((fcfg.start_seed ^ salt) ^ XRSR_SILVER_RATIO).wrapping_add(part_shift);
                let cursor = fcfg.control.as_ref().map(|ctrl| {
                    let ivs = ctrl
                        .channel_intervals
                        .get(spec.name)
                        .cloned()
                        .unwrap_or_else(|| vec![(0, u64::MAX)]);
                    ChannelIntervalCursor::new(ivs, ctrl.finite_range)
                });
                ChannelRuntime {
                    spec,
                    sub_specs,
                    biomes_count,
                    base_s0,
                    batch_raw_seeds,
                    next_batch_idx: AtomicU64::new(0),
                    cursor,
                    total_raw_seeds: AtomicU64::new(0),
                    gpu_millis: AtomicU64::new(0),
                    active_gpus: AtomicUsize::new(0),
                }
            })
            .collect(),
    );

    let gpu_telemetry: Arc<Vec<GpuTelemetry>> = Arc::new(
        discovered
            .iter()
            .map(|g| GpuTelemetry {
                name: g.name.clone(),
                cus: g.cus,
                raw_seeds: AtomicU64::new(0),
                active_channel: AtomicUsize::new(0),
                replays: AtomicU64::new(0),
            })
            .collect(),
    );

    let n_all = ALL_BIOMES.len();
    let best_exact_area: Arc<Vec<AtomicU64>> = Arc::new((0..n_all).map(|_| AtomicU64::new(0)).collect());
    let claimed_coarse: Arc<Vec<AtomicU64>> = Arc::new((0..n_all).map(|_| AtomicU64::new(0)).collect());
    let in_flight_exact: Arc<Vec<AtomicU64>> = Arc::new((0..n_all).map(|_| AtomicU64::new(0)).collect());
    let best_orig_area: Arc<Vec<AtomicU64>> = Arc::new((0..n_all).map(|_| AtomicU64::new(0)).collect());
    let claimed_orig_coarse: Arc<Vec<AtomicU64>> = Arc::new((0..n_all).map(|_| AtomicU64::new(0)).collect());
    let in_flight_orig_exact: Arc<Vec<AtomicU64>> = Arc::new((0..n_all).map(|_| AtomicU64::new(0)).collect());
    let leaders: Arc<Mutex<Vec<Option<LeaderEntry>>>> = Arc::new(Mutex::new(vec![None; n_all]));
    let orig_leaders: Arc<Mutex<Vec<Option<LeaderEntry>>>> = Arc::new(Mutex::new(vec![None; n_all]));

    // Resume existing best finds & ratchet thresholds from durable log so code pushes never lose progress!
    if let Ok(content) = std::fs::read_to_string(&fcfg.out_path) {
        let mut restored = 0usize;
        let mut restored_orig = 0usize;
        let mut lguard = leaders.lock().unwrap();
        let mut oguard = orig_leaders.lock().unwrap();
        for line in content.lines() {
            let is_orig_line = line.starts_with("NEW_ORIG_BEST ") || line.starts_with("NEW_ORIG_WR ");
            let is_world_line = line.starts_with("NEW_BEST ") || line.starts_with("NEW_WR ");
            if !is_world_line && !is_orig_line {
                continue;
            }
            let mut slug = "";
            let mut lb = fcfg.large_biomes;
            let mut y = 256i32;
            let mut seed = 0i64;
            let mut x = 0i64;
            let mut z = 0i64;
            let mut area = 0u64;
            for tok in line.split_whitespace().skip(1) {
                if let Some((k, v)) = tok.split_once('=') {
                    match k {
                        "biome" => slug = v,
                        "lb" => lb = v == "true",
                        "y" => y = v.parse().unwrap_or(256),
                        "seed" => seed = v.parse().unwrap_or(0),
                        "x" => x = v.parse().unwrap_or(0),
                        "z" => z = v.parse().unwrap_or(0),
                        "area" => area = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            if lb != fcfg.large_biomes || area == 0 {
                continue;
            }
            if let Some(bidx) = ALL_BIOMES.iter().position(|b| b.slug == slug) {
                if is_orig_line {
                    let prev = best_orig_area[bidx].fetch_max(area, Ordering::Relaxed);
                    if area > prev {
                        let spec = &ALL_BIOMES[bidx];
                        let wr = spec.wr_target(fcfg.large_biomes, true);
                        if prev == 0 {
                            restored_orig += 1;
                        }
                        oguard[bidx] = Some(LeaderEntry {
                            hit: ExactBiomeHit {
                                seed: seed as u64,
                                biome_id: spec.id,
                                sample_y: y,
                                block_x: 0,
                                block_z: 0,
                                area_blocks: area,
                                width_blocks: 0,
                                height_blocks: 0,
                            },
                            found_at_secs: 0.0,
                            is_wr: area > wr,
                        });
                    }
                } else {
                    let prev = best_exact_area[bidx].fetch_max(area, Ordering::Relaxed);
                    if area > prev {
                        let spec = &ALL_BIOMES[bidx];
                        let wr = spec.wr_target(fcfg.large_biomes, false);
                        if prev == 0 {
                            restored += 1;
                        }
                        lguard[bidx] = Some(LeaderEntry {
                            hit: ExactBiomeHit {
                                seed: seed as u64,
                                biome_id: spec.id,
                                sample_y: y,
                                block_x: x,
                                block_z: z,
                                area_blocks: area,
                                width_blocks: 0,
                                height_blocks: 0,
                            },
                            found_at_secs: 0.0,
                            is_wr: area > wr,
                        });
                    }
                }
            }
        }
        if (restored > 0 || restored_orig > 0) && !quiet {
            println!(
                "[FLEET] Restored {} world + {} (0,0) origin biome leaders & ratchets from {}",
                restored, restored_orig, fcfg.out_path
            );
        }
    }

    let recent_events: Arc<Mutex<Vec<RecentEvent>>> = Arc::new(Mutex::new(Vec::with_capacity(64)));
    let out_file_lock = Arc::new(Mutex::new(()));
    let stop_flag = fcfg
        .control
        .as_ref()
        .map(|c| Arc::clone(&c.stop))
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let pause_flag = fcfg
        .control
        .as_ref()
        .map(|c| Arc::clone(&c.pause))
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let crt_total = Arc::new(AtomicU64::new(0));
    let verified_total = Arc::new(AtomicU64::new(0));
    let cpu_dropped = Arc::new(AtomicU64::new(0));
    let gpus_finished = Arc::new(AtomicUsize::new(0));
    let compile_t0 = Instant::now();
    let start_epoch: Arc<std::sync::OnceLock<Instant>> = Arc::new(std::sync::OnceLock::new());

    let (tx, rx) = std::sync::mpsc::sync_channel::<CpuWorkBatch>((discovered.len() * 64).max(256));
    let rx = Arc::new(Mutex::new(rx));

    // Shared CPU verification pool (consumes direct GPU CRT collisions & GPU Origin/Lattice hits)
    let mut cpu_workers = Vec::with_capacity(fcfg.cpu_threads);
    for _ in 0..fcfg.cpu_threads {
        let scout_orig = Scout::new(&active_biome_indices, fcfg.large_biomes, true);
        let scout_lat = Scout::new(&active_biome_indices, fcfg.large_biomes, false);
        let rx = Arc::clone(&rx);
        let stop_w = Arc::clone(&stop_flag);
        let channels = Arc::clone(&channels);
        let best_exact_area = Arc::clone(&best_exact_area);
        let claimed_coarse = Arc::clone(&claimed_coarse);
        let in_flight_exact = Arc::clone(&in_flight_exact);
        let best_orig_area = Arc::clone(&best_orig_area);
        let claimed_orig_coarse = Arc::clone(&claimed_orig_coarse);
        let in_flight_orig_exact = Arc::clone(&in_flight_orig_exact);
        let leaders = Arc::clone(&leaders);
        let orig_leaders = Arc::clone(&orig_leaders);
        let recent_events = Arc::clone(&recent_events);
        let out_file_lock = Arc::clone(&out_file_lock);
        let crt_total = Arc::clone(&crt_total);
        let verified_total = Arc::clone(&verified_total);
        let rules_w = Arc::clone(&biome_rules);
        let start_w = Arc::clone(&start_epoch);
        let out_path = fcfg.out_path.clone();
        let large = fcfg.large_biomes;
        let bounded = !fcfg.unbounded;

        cpu_workers.push(thread::spawn(move || {
            let verify = |bidx: usize, seed: u64, block_x: i32, block_z: i32, coarse_area: u64, sample_y: i32, is_river: bool, is_orig: bool| {
                if stop_w.load(Ordering::Relaxed) {
                    return;
                }
                let rule = &rules_w[bidx];
                let min_req = rule.min_area.unwrap_or(0);
                let best_tbl = if is_orig { &best_orig_area } else { &best_exact_area };
                let claimed_tbl = if is_orig { &claimed_orig_coarse } else { &claimed_coarse };
                let in_flight_tbl = if is_orig { &in_flight_orig_exact } else { &in_flight_exact };
                let cur_best = best_tbl[bidx].load(Ordering::Relaxed);
                let wr = ALL_BIOMES[bidx].wr_target(large, is_orig);
                let stop_target = wr.max(min_req);
                // Never waste exact flood-fill compute on a biome that already broke its WR/target unless keep_hunting_past_wr!
                if !rule.keep_hunting_past_wr && cur_best > stop_target {
                    return;
                }
                // For mega-biomes (WR >= 300M in LB), exact 1:4 flood-fills take 20-90s each while coarse
                // (512b grid) takes ~2ms at ±8% accuracy. Floor initial exact-verify at ~48% WR so CPU workers
                // never lock up measuring 10-40% hits, and cap concurrent exact verifies to 1 per mega-biome
                // (unless it's a >=90% WR contender) so the other CPU cores keep draining the GPU at full speed!
                let mega_biome = large && wr >= 200_000_000;
                let mega_floor = if large && wr >= 300_000_000 {
                    (wr as f64 * 0.72) as u64
                } else {
                    0
                };
                let floor_ref = cur_best.max(min_req).max(mega_floor);
                let ratio = rule
                    .coarse_ratio
                    .filter(|&r| r.is_finite())
                    .map(|r| r.clamp(0.10, 1.00) as f64)
                    .unwrap_or_else(|| {
                        if is_river {
                            0.45
                        } else if large {
                            0.75
                        } else {
                            0.62
                        }
                    });
                let thresh = (floor_ref as f64 * ratio) as u64;
                if coarse_area < thresh {
                    return;
                }
                let prev_claimed = claimed_tbl[bidx].load(Ordering::Relaxed);
                if cur_best == 0 && prev_claimed > 0 && coarse_area <= (prev_claimed as f64 * 0.90) as u64 {
                    return;
                }
                // Prevent redundant concurrent multi-second exact flood-fills on smaller candidates for the same biome!
                let wr_contender = wr > 0 && coarse_area >= (wr as f64 * 0.90) as u64;
                if mega_biome && !wr_contender {
                    if in_flight_tbl[bidx]
                        .compare_exchange(0, coarse_area, Ordering::AcqRel, Ordering::Relaxed)
                        .is_err()
                    {
                        return;
                    }
                } else {
                    let infl = in_flight_tbl[bidx].load(Ordering::Relaxed);
                    if infl > 0 && coarse_area <= (infl as f64 * 0.92) as u64 {
                        return;
                    }
                    in_flight_tbl[bidx].fetch_max(coarse_area, Ordering::Relaxed);
                }
                claimed_tbl[bidx].fetch_max(coarse_area, Ordering::Relaxed);

                let spec = &ALL_BIOMES[bidx];
                let eff_y = rule.sample_y.unwrap_or(sample_y);
                let max_cells = if large { 200_000_000 } else { 20_000_000 };
                let (vx, vz) = if is_orig { (0, 0) } else { (block_x, block_z) };
                let exact_opt = measure_exact_abortable(
                    seed,
                    large,
                    DIM_OVERWORLD,
                    spec.id,
                    eff_y,
                    vx,
                    vz,
                    max_cells,
                    if is_orig { true } else { bounded },
                    Some(&stop_w),
                );
                let _ = in_flight_tbl[bidx].compare_exchange(
                    coarse_area,
                    0,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                if let Some(exact) = exact_opt {
                    verified_total.fetch_add(1, Ordering::Relaxed);
                    // Honor per-biome minimum exact area filter before reporting/recording!
                    if exact.area_blocks < min_req {
                        return;
                    }
                    let prev = best_tbl[bidx].fetch_max(exact.area_blocks, Ordering::SeqCst);
                    if exact.area_blocks > prev {
                        let is_wr = exact.area_blocks > wr;
                        let now_s = start_w.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
                        let target_leaders = if is_orig { &orig_leaders } else { &leaders };
                        {
                            let mut guard = target_leaders.lock().unwrap();
                            let replace = guard[bidx]
                                .as_ref()
                                .map_or(true, |old| exact.area_blocks > old.hit.area_blocks);
                            if replace {
                                guard[bidx] = Some(LeaderEntry {
                                    hit: exact.clone(),
                                    found_at_secs: now_s,
                                    is_wr,
                                });
                            }
                        }
                        {
                            let mut evs = recent_events.lock().unwrap();
                            evs.insert(0, RecentEvent {
                                slug: spec.slug.to_string(),
                                name: if is_orig {
                                    format!("[0,0] {}", spec.name)
                                } else {
                                    spec.name.to_string()
                                },
                                is_origin: is_orig,
                                area: exact.area_blocks,
                                wr,
                                pct: 100.0 * (exact.area_blocks as f64) / (wr.max(1) as f64),
                                seed: exact.seed as i64,
                                x: exact.block_x,
                                z: exact.block_z,
                                y: exact.sample_y,
                                width: exact.width_blocks,
                                height: exact.height_blocks,
                                t: now_s,
                                is_wr,
                            });
                            if evs.len() > 80 {
                                evs.truncate(80);
                            }
                        }
                        let _fg = out_file_lock.lock().unwrap();
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&out_path) {
                            let tag = match (is_orig, is_wr) {
                                (true, true) => "NEW_ORIG_WR",
                                (true, false) => "NEW_ORIG_BEST",
                                (false, true) => "NEW_WR",
                                (false, false) => "NEW_BEST",
                            };
                            let _ = writeln!(
                                f,
                                "{} biome={} lb={} origin={} y={} seed={} x={} z={} area={} cells={} dims={}x{} wr={} pct={:.2}% t={:.1}s",
                                tag,
                                spec.slug,
                                large,
                                is_orig,
                                sample_y,
                                exact.seed as i64,
                                exact.block_x,
                                exact.block_z,
                                exact.area_blocks,
                                exact.area_blocks / 16,
                                exact.width_blocks,
                                exact.height_blocks,
                                wr,
                                100.0 * (exact.area_blocks as f64) / (wr.max(1) as f64),
                                now_s,
                            );
                        }
                    }
                    // A giant (0,0) biome is also a valid +/-30M Overall candidate — promote it if it beats Overall best!
                    if is_orig {
                        let ov_wr = spec.wr_target(large, false);
                        let ov_prev = best_exact_area[bidx].fetch_max(exact.area_blocks, Ordering::SeqCst);
                        if exact.area_blocks > ov_prev {
                            let ov_is_wr = exact.area_blocks > ov_wr;
                            let now_s = start_w.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
                            {
                                let mut guard = leaders.lock().unwrap();
                                if guard[bidx].as_ref().map_or(true, |old| exact.area_blocks > old.hit.area_blocks) {
                                    guard[bidx] = Some(LeaderEntry {
                                        hit: exact.clone(),
                                        found_at_secs: now_s,
                                        is_wr: ov_is_wr,
                                    });
                                }
                            }
                            let _fg = out_file_lock.lock().unwrap();
                            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&out_path) {
                                let _ = writeln!(
                                    f,
                                    "{} biome={} lb={} origin=false y={} seed={} x={} z={} area={} cells={} dims={}x{} wr={} pct={:.2}% t={:.1}s",
                                    if ov_is_wr { "NEW_WR" } else { "NEW_BEST" },
                                    spec.slug,
                                    large,
                                    sample_y,
                                    exact.seed as i64,
                                    exact.block_x,
                                    exact.block_z,
                                    exact.area_blocks,
                                    exact.area_blocks / 16,
                                    exact.width_blocks,
                                    exact.height_blocks,
                                    ov_wr,
                                    100.0 * (exact.area_blocks as f64) / (ov_wr.max(1) as f64),
                                    now_s,
                                );
                            }
                        }
                    }
                }
            };

            while !stop_w.load(Ordering::Relaxed) {
                let batch = match rx.lock().unwrap().recv() {
                    Ok(b) => b,
                    Err(_) => break,
                };
                match batch {
                    CpuWorkBatch::Crt { ch_idx, sub_idx, colls } => {
                        let ch_spec = match sub_idx {
                            Some(si) => &channels[ch_idx].sub_specs[si],
                            None => &channels[ch_idx].spec,
                        };
                        crt_total.fetch_add(colls.len() as u64, Ordering::Relaxed);
                        for coll in colls {
                            if stop_w.load(Ordering::Relaxed) {
                                break;
                            }
                            score_crt_collision(
                                coll,
                                ch_spec,
                                large,
                                |bi| is_wr_done(&best_exact_area, &rules_w, bi, large),
                                |bidx, y, area, bx, bz| {
                                    verify(bidx, coll.seed, bx, bz, area, y, ALL_BIOMES[bidx].river(), false);
                                },
                            );
                        }
                    }
                    CpuWorkBatch::Lattice { hits } => {
                        crt_total.fetch_add(hits.len() as u64, Ordering::Relaxed);
                        for h in hits {
                            if stop_w.load(Ordering::Relaxed) {
                                break;
                            }
                            let is_orig = h.kind < 3;
                            let scout = if is_orig { &scout_orig } else { &scout_lat };
                            // Strict (0,0) check for origin records (nearby=false, orig WR ratchet);
                            // nearby snap for whole-world +/-30M lattice records!
                            scout.site(
                                h.seed,
                                large,
                                h.block_x,
                                h.block_z,
                                is_orig,
                                !is_orig,
                                Some(100_000),
                                |bi| {
                                    if is_orig {
                                        is_orig_wr_done(&best_orig_area, &rules_w, bi, large)
                                    } else {
                                        is_wr_done(&best_exact_area, &rules_w, bi, large)
                                    }
                                },
                                |bidx, y, area, bx, bz| {
                                    verify(bidx, h.seed, bx, bz, area, y, ALL_BIOMES[bidx].river(), is_orig);
                                },
                            );
                        }
                    }
                }
            }
        }));
    }

    // Spawn 1 dedicated OpenCL driver thread per GPU (all compile in parallel, zero duplicate work!)
    let mut gpu_handles = Vec::with_capacity(discovered.len());
    let ready_barrier = Arc::new(std::sync::Barrier::new(discovered.len() + 1));
    let gpu_errors = Arc::new(Mutex::new(Vec::<String>::new()));

    let channel_overrides = Arc::new(fcfg.channel_overrides.clone());
    for (gi, gpu) in discovered.iter().enumerate() {
        let dev_ptr = gpu.dev_ptr;
        let channels = Arc::clone(&channels);
        let best_exact_area = Arc::clone(&best_exact_area);
        let best_orig_area = Arc::clone(&best_orig_area);
        let rules_g = Arc::clone(&biome_rules);
        let ch_ov_g = Arc::clone(&channel_overrides);
        let gpu_tel = Arc::clone(&gpu_telemetry);
        let stop_g = Arc::clone(&stop_flag);
        let pause_g = Arc::clone(&pause_flag);
        let gpus_done_g = Arc::clone(&gpus_finished);
        let cpu_dropped_g = Arc::clone(&cpu_dropped);
        let tx_g = tx.clone();
        let barrier = Arc::clone(&ready_barrier);
        let start_g = Arc::clone(&start_epoch);
        let gpu_errors = Arc::clone(&gpu_errors);
        let slice_secs = fcfg.slice_secs;
        let max_seconds = fcfg.max_seconds;
        let large = fcfg.large_biomes;
        let unbounded = fcfg.unbounded;

        gpu_handles.push(thread::spawn(move || {
            let mut passed_barrier = false;
            let res: Result<(), String> = (|| unsafe {
                let api = ClApi::load()?;
                let dev = dev_ptr as ClDeviceId;
                let mut err = 0;
                let ctx = (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
                check_cl(err, "clCreateContext")?;

                let max_crunchy: u32 = 1 << 17;
                let max_out: u32 = 1 << 16;

                let mk_slot = || -> Result<GpuVramSlot, String> {
                    let mut e = 0;
                    let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut e);
                    check_cl(e, "clCreateCommandQueue")?;
                    let mk_b = |bytes: usize| -> Result<ClMem, String> {
                        let mut be = 0;
                        let m = (api.clCreateBuffer)(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut be);
                        check_cl(be, "clCreateBuffer")?;
                        Ok(m)
                    };
                    let mut d_f_seeds = [ptr::null_mut(); 5];
                    let mut d_f_lens = [ptr::null_mut(); 5];
                    let mut d_f_colls = [ptr::null_mut(); 5];
                    let mut d_f_clens = [ptr::null_mut(); 5];
                    if has_fused {
                        for c in 0..5 {
                            d_f_seeds[c] = mk_b(max_crunchy as usize * 8)?;
                            d_f_lens[c] = mk_b(4)?;
                            d_f_colls[c] = mk_b(max_out as usize * std::mem::size_of::<GpuCrtColl>())?;
                            d_f_clens[c] = mk_b(4)?;
                        }
                    }
                    Ok(GpuVramSlot {
                        queue,
                        d_seeds: mk_b(max_crunchy as usize * 8)?,
                        d_seeds_len: mk_b(4)?,
                        d_oct0a: mk_b(max_crunchy as usize * 272)?,
                        d_oct0b: mk_b(max_crunchy as usize * 272)?,
                        d_oct1a: mk_b(max_crunchy as usize * 272)?,
                        d_oct1b: mk_b(max_crunchy as usize * 272)?,
                        d_colls: mk_b(max_out as usize * std::mem::size_of::<GpuCrtColl>())?,
                        d_lhits: mk_b(max_out as usize * std::mem::size_of::<GpuLatticeHit>())?,
                        d_out_len: mk_b(4)?,
                        d_overflow: mk_b(16)?,
                        d_f_seeds,
                        d_f_lens,
                        d_f_colls,
                        d_f_clens,
                        h_colls: vec![GpuCrtColl::default(); max_out as usize],
                        h_lhits: vec![GpuLatticeHit::default(); max_out as usize],
                        in_flight_s0: 0,
                        in_flight_offset: 0,
                        in_flight_count: 0,
                        in_flight_ch: 0,
                        in_flight_lat_sub: 0,
                        in_flight_active_mask: 0x1Fu32,
                    })
                };
                let mut slots = [mk_slot()?, mk_slot()?];

                let mut compiled = Vec::with_capacity(channels.len());
                for ch in channels.iter() {
                    compiled.push(compile_channel_for_gpu(
                        &api, ctx, dev, &ch.spec, &ch.sub_specs, &ch_ov_g, large, unbounded, &slots, max_crunchy, max_out,
                    )?);
                }

                barrier.wait();
                passed_barrier = true;
                let _ = start_g.set(Instant::now());
                let t0_g = *start_g.get().unwrap();

                let fused_active_mask = |ch_i: usize| -> u32 {
                    let subs = &channels[ch_i].sub_specs;
                    let mut mask = 0u32;
                    for (c, sub) in subs.iter().enumerate() {
                        if sub.all_indices().into_iter().any(|bi| !is_wr_done(&best_exact_area, &rules_g, bi, large)) {
                            mask |= 1u32 << c;
                        }
                    }
                    if mask == 0 { 0x1Fu32 } else { mask }
                };

                let orig_turbo_active_mask = |ch_i: usize| -> u32 {
                    let mut mask = 0u32;
                    for &bi in &channels[ch_i].spec.pos_indices {
                        if !is_orig_wr_done(&best_orig_area, &rules_g, bi, large) {
                            mask |= origin_turbo_bit_for_biome(&ALL_BIOMES[bi]);
                        }
                    }
                    if mask == 0 {
                        for &bi in &channels[ch_i].spec.pos_indices {
                            mask |= origin_turbo_bit_for_biome(&ALL_BIOMES[bi]);
                        }
                    }
                    if mask == 0 { 0x1Fu32 } else { mask }
                };

                let enqueue = |slots: &mut [GpuVramSlot; 2], sidx: usize, ch_i: usize, s0: u64, offset: u64, raw_count: u64, lat_sub: u8| -> Result<(), String> {
                    static ZEROS: [u32; 4] = [0u32; 4];
                    let sl = &mut slots[sidx];
                    check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_overflow, 0, 0, 16, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;

                    let mut amask = 0u32;
                    let actual_count;
                    match &compiled[ch_i] {
                        CompiledChannel::Crt { k_filter, k_init, k_scan, .. } => {
                            let lws_256 = 256usize;
                            let lws_32 = 32usize;
                            let filter_gws = ((((raw_count + 63) / 64) as usize).max(256) + 255) / 256 * 256;
                            actual_count = (filter_gws as u64) * 64;
                            let init_gws = max_crunchy as usize;
                            let scan_gws = 1024usize * 256;
                            check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_out_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w out_len")?;
                            check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_seeds_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w seeds_len")?;
                            check_cl((api.clSetKernelArg)(k_filter[sidx], 0, 8, &s0 as *const u64 as *const c_void), "set s0")?;
                            check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_filter[sidx], 1, ptr::null(), &filter_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "filter")?;
                            check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_init[sidx], 1, ptr::null(), &init_gws, &lws_32, 0, ptr::null(), ptr::null_mut()), "init")?;
                            check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_scan[sidx], 1, ptr::null(), &scan_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "scan")?;
                        }
                        CompiledChannel::FusedExt { k_fused, k_init, k_scan, .. } => {
                            amask = fused_active_mask(ch_i);
                            for c in 0..5 {
                                check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_f_lens[c], 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w f_len")?;
                                check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_f_clens[c], 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w f_clen")?;
                            }
                            let lws_512 = 512usize;
                            let filter_gws = ((((raw_count + 15) / 16) as usize).max(512) + 511) / 512 * 512;
                            actual_count = (filter_gws as u64) * 16;
                            check_cl((api.clSetKernelArg)(k_fused[sidx], 0, 8, &s0 as *const u64 as *const c_void), "f5 s0")?;
                            check_cl((api.clSetKernelArg)(k_fused[sidx], 9, 4, &amask as *const u32 as *const c_void), "f5 mask")?;
                            check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_fused[sidx], 1, ptr::null(), &filter_gws, &lws_512, 0, ptr::null(), ptr::null_mut()), "fused5")?;
                            let lws_32 = 32usize;
                            let lws_256 = 256usize;
                            let init_gws = max_crunchy as usize;
                            let scan_gws = 1024usize * 256;
                            for c in 0..5 {
                                if (amask & (1u32 << c)) == 0 {
                                    continue;
                                }
                                check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_init[c][sidx], 1, ptr::null(), &init_gws, &lws_32, 0, ptr::null(), ptr::null_mut()), "f5 init")?;
                                check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_scan[c][sidx], 1, ptr::null(), &scan_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "f5 scan")?;
                            }
                        }
                        CompiledChannel::Lattice { k_orig, k_lat, .. } => {
                            check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_out_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w out_len")?;
                            let cnt_u32 = raw_count.max(1) as u32;
                            actual_count = cnt_u32 as u64;
                            if lat_sub == 1 {
                                let lws = 128usize;
                                let threads = ((cnt_u32 as usize + 3) / 4 + 127) / 128 * 128;
                                check_cl((api.clSetKernelArg)(k_orig[sidx], 0, 8, &s0 as *const u64 as *const c_void), "orig s0")?;
                                check_cl((api.clSetKernelArg)(k_orig[sidx], 1, 4, &cnt_u32 as *const u32 as *const c_void), "orig cnt")?;
                                check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_orig[sidx], 1, ptr::null(), &threads, &lws, 0, ptr::null(), ptr::null_mut()), "orig")?;
                            } else {
                                let lws = 256usize;
                                let gws = 1024usize * 256;
                                check_cl((api.clSetKernelArg)(k_lat[sidx], 0, 8, &s0 as *const u64 as *const c_void), "lat s0")?;
                                check_cl((api.clSetKernelArg)(k_lat[sidx], 1, 4, &cnt_u32 as *const u32 as *const c_void), "lat cnt")?;
                                check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_lat[sidx], 1, ptr::null(), &gws, &lws, 0, ptr::null(), ptr::null_mut()), "lat")?;
                            }
                        }
                        CompiledChannel::OriginTurbo { k_fused, k_single, k_surv, .. } => {
                            amask = orig_turbo_active_mask(ch_i);
                            check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_out_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ot_out")?;
                            let lws_128 = 128usize;
                            let surv_gws = 192usize * 128;
                            let lws_256 = 256usize;
                            let single_gws = ((((raw_count + 63) / 64) as usize).max(256) + 255) / 256 * 256;
                            if amask.count_ones() == 1 {
                                let c = amask.trailing_zeros() as usize;
                                let sc = if c < 5 { c } else { 0 };
                                check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_f_lens[sc], 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ot_len1")?;
                                actual_count = (single_gws as u64) * 64;
                                check_cl((api.clSetKernelArg)(k_single[c][sidx], 0, 8, &s0 as *const u64 as *const c_void), "ot1 s0")?;
                                check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_single[c][sidx], 1, ptr::null(), &single_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "ot single")?;
                                check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_surv[sc][sidx], 1, ptr::null(), &surv_gws, &lws_128, 0, ptr::null(), ptr::null_mut()), "ot surv1")?;
                            } else {
                                let fused_mask = amask & 0x1Fu32;
                                let lws_512 = 512usize;
                                let filter_gws = ((((raw_count + 15) / 16) as usize).max(512) + 511) / 512 * 512;
                                actual_count = if fused_mask != 0 {
                                    (filter_gws as u64) * 16
                                } else {
                                    (single_gws as u64) * 64
                                };
                                if fused_mask != 0 {
                                    for c in 0..5 {
                                        if (fused_mask & (1u32 << c)) != 0 {
                                            check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_f_lens[c], 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ot_len")?;
                                        }
                                    }
                                    check_cl((api.clSetKernelArg)(k_fused[sidx], 0, 8, &s0 as *const u64 as *const c_void), "ot s0")?;
                                    check_cl((api.clSetKernelArg)(k_fused[sidx], 9, 4, &fused_mask as *const u32 as *const c_void), "ot mask")?;
                                    check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_fused[sidx], 1, ptr::null(), &filter_gws, &lws_512, 0, ptr::null(), ptr::null_mut()), "ot fused5")?;
                                    for c in 0..5 {
                                        if (fused_mask & (1u32 << c)) == 0 {
                                            continue;
                                        }
                                        check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_surv[c][sidx], 1, ptr::null(), &surv_gws, &lws_128, 0, ptr::null(), ptr::null_mut()), "ot surv")?;
                                    }
                                }
                                // Sequentially run W_EXT (bit 5) and W_FLAT (bit 6) reusing d_f_seeds[0] on the in-order queue!
                                for c in 5..7 {
                                    if (amask & (1u32 << c)) == 0 {
                                        continue;
                                    }
                                    check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_f_lens[0], 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ot_lenw")?;
                                    check_cl((api.clSetKernelArg)(k_single[c][sidx], 0, 8, &s0 as *const u64 as *const c_void), "otw s0")?;
                                    check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_single[c][sidx], 1, ptr::null(), &single_gws, &lws_256, 0, ptr::null(), ptr::null_mut()), "ot single_w")?;
                                    check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_surv[0][sidx], 1, ptr::null(), &surv_gws, &lws_128, 0, ptr::null(), ptr::null_mut()), "ot surv_w")?;
                                }
                            }
                        }
                        CompiledChannel::OriginExact { k_orig, .. } => {
                            check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_out_len, 0, 0, 4, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w oe_out")?;
                            let cnt_u32 = raw_count.max(1) as u32;
                            actual_count = cnt_u32 as u64;
                            let lws = 128usize;
                            let threads = ((cnt_u32 as usize + 3) / 4 + 127) / 128 * 128;
                            check_cl((api.clSetKernelArg)(k_orig[sidx], 0, 8, &s0 as *const u64 as *const c_void), "oe s0")?;
                            check_cl((api.clSetKernelArg)(k_orig[sidx], 1, 4, &cnt_u32 as *const u32 as *const c_void), "oe cnt")?;
                            check_cl((api.clEnqueueNDRangeKernel)(sl.queue, k_orig[sidx], 1, ptr::null(), &threads, &lws, 0, ptr::null(), ptr::null_mut()), "oe orig")?;
                        }
                    }
                    check_cl((api.clFlush)(sl.queue), "clFlush")?;
                    sl.in_flight_s0 = s0;
                    sl.in_flight_offset = offset;
                    sl.in_flight_count = actual_count;
                    sl.in_flight_ch = ch_i;
                    sl.in_flight_lat_sub = lat_sub;
                    sl.in_flight_active_mask = amask;
                    Ok(())
                };

                let mut lat_toggle = 0u64;
                let mut next_range = |ch_i: usize| -> Option<(u64, u64, u64, u8)> {
                    let ch = &channels[ch_i];
                    if let Some(ref cur) = ch.cursor {
                        let (want, sub) = match ch.spec.kind {
                            DualChannelKind::Lattice => {
                                let t = lat_toggle;
                                lat_toggle = lat_toggle.wrapping_add(1);
                                if (t & 1) == 0 { (ch.batch_raw_seeds, 1) } else { (8192, 2) }
                            }
                            DualChannelKind::AllExt => (ch.batch_raw_seeds, 3),
                            DualChannelKind::OriginTurbo => (ch.batch_raw_seeds, 4),
                            DualChannelKind::OriginExact => (ch.batch_raw_seeds, 5),
                            _ => (ch.batch_raw_seeds, 0),
                        };
                        let (_seq, offset, cnt) = cur.next_batch(want)?;
                        let s0 = ch.base_s0.wrapping_add(offset.wrapping_mul(XRSR_GOLDEN_RATIO));
                        return Some((s0, offset, cnt, sub));
                    }
                    let b = ch.next_batch_idx.fetch_add(1, Ordering::Relaxed);
                    let offset = b.wrapping_mul(ch.batch_raw_seeds);
                    let s0 = ch.base_s0.wrapping_add(offset.wrapping_mul(XRSR_GOLDEN_RATIO));
                    match ch.spec.kind {
                        DualChannelKind::Lattice => {
                            if (b & 1) == 0 {
                                Some((s0, offset, ch.batch_raw_seeds, 1))
                            } else {
                                Some((s0, offset, 8192, 2))
                            }
                        }
                        DualChannelKind::AllExt => Some((s0, offset, ch.batch_raw_seeds, 3)),
                        DualChannelKind::OriginTurbo => Some((s0, offset, ch.batch_raw_seeds, 4)),
                        DualChannelKind::OriginExact => Some((s0, offset, ch.batch_raw_seeds, 5)),
                        _ => Some((s0, offset, ch.batch_raw_seeds, 0)),
                    }
                };

                let mut replay_queue: Vec<(usize, u64, u64, u64, u8)> = Vec::new();
                let mut cur_ch_opt = pick_next_channel(&channels, &best_exact_area, &best_orig_area, &rules_g, large, None, gi);
                if let Some(ch_i) = cur_ch_opt {
                    channels[ch_i].active_gpus.fetch_add(1, Ordering::Relaxed);
                    gpu_tel[gi].active_channel.store(ch_i, Ordering::Relaxed);
                }
                let mut slice_start = Instant::now();
                let mut cur_slot = 0usize;
                let mut has_in_flight = false;

                // Prime first batch
                if let Some(ch_i) = cur_ch_opt {
                    if let Some((s0_init, off_init, cnt_init, sub_init)) = next_range(ch_i) {
                        enqueue(&mut slots, 0, ch_i, s0_init, off_init, cnt_init, sub_init)?;
                        has_in_flight = true;
                    }
                }

                while !stop_g.load(Ordering::Relaxed) {
                    if !has_in_flight {
                        if pause_g.load(Ordering::Relaxed) {
                            thread::sleep(Duration::from_millis(50));
                            continue;
                        }
                        let next_job = if let Some(it) = replay_queue.pop() {
                            Some(it)
                        } else if let Some(ch_i) = cur_ch_opt {
                            if let Some((s, off, c, sub)) = next_range(ch_i) {
                                Some((ch_i, s, off, c, sub))
                            } else {
                                channels[ch_i].active_gpus.fetch_sub(1, Ordering::Relaxed);
                                cur_ch_opt = pick_next_channel(&channels, &best_exact_area, &best_orig_area, &rules_g, large, Some(ch_i), gi);
                                if let Some(nch) = cur_ch_opt {
                                    channels[nch].active_gpus.fetch_add(1, Ordering::Relaxed);
                                    gpu_tel[gi].active_channel.store(nch, Ordering::Relaxed);
                                    slice_start = Instant::now();
                                    next_range(nch).map(|(s, off, c, sub)| (nch, s, off, c, sub))
                                } else {
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        if let Some((nch, ns, noff, nc, nsub)) = next_job {
                            enqueue(&mut slots, cur_slot, nch, ns, noff, nc, nsub)?;
                        } else {
                            break;
                        }
                    }

                    let next_slot = cur_slot ^ 1;
                    let paused = pause_g.load(Ordering::Relaxed);
                    let time_left = max_seconds.map_or(true, |m| t0_g.elapsed().as_secs_f64() < m)
                        && !stop_g.load(Ordering::Relaxed)
                        && !paused;

                    if time_left && slice_start.elapsed().as_secs_f64() >= slice_secs && channels.len() > 1 {
                        if let Some(ch_i) = cur_ch_opt {
                            channels[ch_i].gpu_millis.fetch_add(slice_start.elapsed().as_millis() as u64, Ordering::Relaxed);
                            if let Some(new_ch) = pick_next_channel(&channels, &best_exact_area, &best_orig_area, &rules_g, large, Some(ch_i), gi) {
                                if new_ch != ch_i {
                                    channels[ch_i].active_gpus.fetch_sub(1, Ordering::Relaxed);
                                    cur_ch_opt = Some(new_ch);
                                    channels[new_ch].active_gpus.fetch_add(1, Ordering::Relaxed);
                                    gpu_tel[gi].active_channel.store(new_ch, Ordering::Relaxed);
                                }
                            }
                            slice_start = Instant::now();
                        }
                    }

                    let mut next_enqueued = false;
                    if time_left {
                        let next_job = if let Some(it) = replay_queue.pop() {
                            Some(it)
                        } else if let Some(ch_i) = cur_ch_opt {
                            if let Some((s, off, c, sub)) = next_range(ch_i) {
                                Some((ch_i, s, off, c, sub))
                            } else {
                                channels[ch_i].active_gpus.fetch_sub(1, Ordering::Relaxed);
                                cur_ch_opt = pick_next_channel(&channels, &best_exact_area, &best_orig_area, &rules_g, large, Some(ch_i), gi);
                                if let Some(nch) = cur_ch_opt {
                                    channels[nch].active_gpus.fetch_add(1, Ordering::Relaxed);
                                    gpu_tel[gi].active_channel.store(nch, Ordering::Relaxed);
                                    slice_start = Instant::now();
                                    next_range(nch).map(|(s, off, c, sub)| (nch, s, off, c, sub))
                                } else {
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        if let Some((nch, ns, noff, nc, nsub)) = next_job {
                            enqueue(&mut slots, next_slot, nch, ns, noff, nc, nsub)?;
                            next_enqueued = true;
                        }
                    }

                    let sl = &mut slots[cur_slot];
                    let mut n_out = 0u32;
                    let mut f_clens = [0u32; 5];
                    let mut ovf = [0u32; 4];
                    if sl.in_flight_lat_sub == 3 {
                        for c in 0..5 {
                            if (sl.in_flight_active_mask & (1u32 << c)) != 0 {
                                check_cl((api.clEnqueueReadBuffer)(sl.queue, sl.d_f_clens[c], 0, 0, 4, &mut f_clens[c] as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r f_clen")?;
                            }
                        }
                        check_cl((api.clEnqueueReadBuffer)(sl.queue, sl.d_overflow, CL_TRUE, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r ovf")?;
                    } else {
                        check_cl((api.clEnqueueReadBuffer)(sl.queue, sl.d_overflow, 0, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r ovf")?;
                        check_cl((api.clEnqueueReadBuffer)(sl.queue, sl.d_out_len, CL_TRUE, 0, 4, &mut n_out as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r out_len")?;
                    }

                    let global_ovf = (ovf[0] | ovf[1] | ovf[2]) != 0;
                    let not_stopped = !stop_g.load(Ordering::Relaxed);
                    if global_ovf && sl.in_flight_count >= 4096 && not_stopped {
                        let half = sl.in_flight_count / 2;
                        let s_a = sl.in_flight_s0;
                        let s_b = s_a.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO));
                        let off_a = sl.in_flight_offset;
                        let off_b = off_a.saturating_add(half);
                        replay_queue.push((sl.in_flight_ch, s_b, off_b, half, sl.in_flight_lat_sub));
                        replay_queue.push((sl.in_flight_ch, s_a, off_a, half, sl.in_flight_lat_sub));
                        gpu_tel[gi].replays.fetch_add(1, Ordering::Relaxed);
                    } else {
                        let dispatch_crt = |colls_buf: &mut [GpuCrtColl], n_read: usize, ch_sp: &DualChannelSpec, ch_idx: usize, sub_idx: Option<usize>| {
                            let max_unb_pct = |idxs: &[usize]| -> f64 {
                                let mut mx = -1.0f64;
                                for &bi in idxs {
                                    let best = best_exact_area[bi].load(Ordering::Relaxed);
                                    let wr = ALL_BIOMES[bi].wr_target(large, false).max(1);
                                    if best <= wr {
                                        mx = mx.max((best as f64) * 100.0 / (wr as f64));
                                    }
                                }
                                mx
                            };
                            let pos_mx = max_unb_pct(&ch_sp.pos_indices);
                            let neg_mx = max_unb_pct(&ch_sp.neg_indices);
                            let (wr_broken, hot85) = wr_progress_counts(&best_exact_area, &rules_g, large);
                            let sniper = wr_broken >= 32 && hot85 >= 6;
                            let keep_pos = pos_mx >= 0.0 && !(sniper && neg_mx >= 85.0 && pos_mx < 80.0);
                            let keep_neg = neg_mx >= 0.0 && !(sniper && pos_mx >= 85.0 && neg_mx < 80.0);
                            let mut kept = 0usize;
                            for i in 0..n_read {
                                let c = colls_buf[i];
                                if (c.sign_flag != 0 && keep_pos) || (c.sign_flag == 0 && keep_neg) {
                                    colls_buf[kept] = c;
                                    kept += 1;
                                }
                            }
                            colls_buf[..kept].sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                            let send_n = kept.min(16);
                            let target_chunk = ((send_n + 1) / 2).max(4);
                            for chunk in colls_buf[..send_n].chunks(target_chunk) {
                                let payload = CpuWorkBatch::Crt {
                                    ch_idx,
                                    sub_idx,
                                    colls: chunk.to_vec(),
                                };
                                // Non-blocking dispatch: NEVER stall a GPU thread sleeping on a saturated CPU queue!
                                if tx_g.try_send(payload).is_err() {
                                    cpu_dropped_g.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                                    break;
                                }
                            }
                        };

                        if sl.in_flight_lat_sub == 3 && not_stopped {
                            for c in 0..5 {
                                if (sl.in_flight_active_mask & (1u32 << c)) == 0 {
                                    continue;
                                }
                                let nr = f_clens[c].min(max_out) as usize;
                                if nr == 0 {
                                    continue;
                                }
                                check_cl((api.clEnqueueReadBuffer)(
                                    sl.queue,
                                    sl.d_f_colls[c],
                                    CL_TRUE,
                                    0,
                                    nr * std::mem::size_of::<GpuCrtColl>(),
                                    sl.h_colls.as_mut_ptr() as *mut c_void,
                                    0,
                                    ptr::null(),
                                    ptr::null_mut(),
                                ), "r f_colls")?;
                                let ch_sp = &channels[sl.in_flight_ch].sub_specs[c];
                                dispatch_crt(&mut sl.h_colls, nr, ch_sp, sl.in_flight_ch, Some(c));
                            }
                            let eff_raw = sl.in_flight_count * (sl.in_flight_active_mask.count_ones().max(1) as u64);
                            channels[sl.in_flight_ch].total_raw_seeds.fetch_add(eff_raw, Ordering::Relaxed);
                            if let Some(ref cur) = channels[sl.in_flight_ch].cursor {
                                cur.record_completed(sl.in_flight_offset, sl.in_flight_count);
                            }
                            gpu_tel[gi].raw_seeds.fetch_add(eff_raw, Ordering::Relaxed);
                        } else {
                            let n_read = n_out.min(max_out) as usize;
                            if n_read > 0 && not_stopped {
                                if sl.in_flight_lat_sub == 0 {
                                    check_cl((api.clEnqueueReadBuffer)(
                                        sl.queue,
                                        sl.d_colls,
                                        CL_TRUE,
                                        0,
                                        n_read * std::mem::size_of::<GpuCrtColl>(),
                                        sl.h_colls.as_mut_ptr() as *mut c_void,
                                        0,
                                        ptr::null(),
                                        ptr::null_mut(),
                                    ), "r colls")?;
                                    let ch_sp = &channels[sl.in_flight_ch].spec;
                                    dispatch_crt(&mut sl.h_colls, n_read, ch_sp, sl.in_flight_ch, None);
                                } else {
                                    check_cl((api.clEnqueueReadBuffer)(
                                        sl.queue,
                                        sl.d_lhits,
                                        CL_TRUE,
                                        0,
                                        n_read * std::mem::size_of::<GpuLatticeHit>(),
                                        sl.h_lhits.as_mut_ptr() as *mut c_void,
                                        0,
                                        ptr::null(),
                                        ptr::null_mut(),
                                    ), "r lhits")?;
                                    let mid_ocean_unb = ["ocean", "cold_ocean", "lukewarm_ocean"]
                                        .iter()
                                        .any(|&slug| {
                                            ALL_BIOMES
                                                .iter()
                                                .position(|b| b.slug == slug)
                                                .map_or(false, |bi| {
                                                    if sl.in_flight_lat_sub == 1 || sl.in_flight_lat_sub == 4 || sl.in_flight_lat_sub == 5 {
                                                        !is_orig_wr_done(&best_orig_area, &rules_g, bi, large)
                                                    } else {
                                                        !is_wr_done(&best_exact_area, &rules_g, bi, large)
                                                    }
                                                })
                                        });
                                    let mut b_mid: Vec<GpuLatticeHit> = Vec::new();
                                    let mut b_ocn: Vec<GpuLatticeHit> = Vec::new();
                                    let mut b_ext: Vec<GpuLatticeHit> = Vec::new();
                                    for &h in &sl.h_lhits[..n_read] {
                                        match h.kind {
                                            0 | 5 => b_mid.push(h),
                                            1 | 4 => if mid_ocean_unb { b_ocn.push(h); },
                                            _ => b_ext.push(h),
                                        }
                                    }
                                    b_mid.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                                    b_ocn.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                                    b_ext.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                                    let mut selected: Vec<GpuLatticeHit> = Vec::with_capacity(32);
                                    let (n_mid, n_ocn, n_ext) = if sl.in_flight_lat_sub == 1 || sl.in_flight_lat_sub == 4 || sl.in_flight_lat_sub == 5 {
                                        if mid_ocean_unb { (8, 4, 8) } else { (16, 0, 8) }
                                    } else {
                                        // GPU_LAT runs 5x more batches/sec than GPU_ORIG -> keep only top elites so CPUs stay ahead!
                                        if mid_ocean_unb { (4, 2, 2) } else { (6, 0, 2) }
                                    };
                                    selected.extend_from_slice(&b_mid[..b_mid.len().min(n_mid)]);
                                    selected.extend_from_slice(&b_ocn[..b_ocn.len().min(n_ocn)]);
                                    selected.extend_from_slice(&b_ext[..b_ext.len().min(n_ext)]);
                                    let target_chunk = ((selected.len() + 1) / 2).max(4);
                                    for chunk in selected.chunks(target_chunk) {
                                        let payload = CpuWorkBatch::Lattice { hits: chunk.to_vec() };
                                        if tx_g.try_send(payload).is_err() {
                                            cpu_dropped_g.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                }
                            }
                            let eff_raw = if sl.in_flight_lat_sub == 4 {
                                sl.in_flight_count * (sl.in_flight_active_mask.count_ones().max(1) as u64)
                            } else {
                                sl.in_flight_count
                            };
                            channels[sl.in_flight_ch].total_raw_seeds.fetch_add(eff_raw, Ordering::Relaxed);
                            if let Some(ref cur) = channels[sl.in_flight_ch].cursor {
                                cur.record_completed(sl.in_flight_offset, sl.in_flight_count);
                            }
                            gpu_tel[gi].raw_seeds.fetch_add(eff_raw, Ordering::Relaxed);
                        }
                    }

                    if next_enqueued {
                        cur_slot = next_slot;
                        has_in_flight = true;
                    } else {
                        has_in_flight = false;
                        if stop_g.load(Ordering::Relaxed)
                            || max_seconds.map_or(false, |m| t0_g.elapsed().as_secs_f64() >= m)
                        {
                            break;
                        }
                        if !paused && replay_queue.is_empty() && cur_ch_opt.is_none() {
                            break;
                        }
                    }
                }

                if let Some(ch_i) = cur_ch_opt {
                    channels[ch_i].active_gpus.fetch_sub(1, Ordering::Relaxed);
                }
                gpus_done_g.fetch_add(1, Ordering::SeqCst);
                for s in slots {
                    (api.clFinish)(s.queue);
                    for m in [
                        s.d_seeds, s.d_seeds_len, s.d_oct0a, s.d_oct0b, s.d_oct1a, s.d_oct1b,
                        s.d_colls, s.d_lhits, s.d_out_len, s.d_overflow,
                    ] {
                        (api.clReleaseMemObject)(m);
                    }
                    if has_fused {
                        for c in 0..5 {
                            (api.clReleaseMemObject)(s.d_f_seeds[c]);
                            (api.clReleaseMemObject)(s.d_f_lens[c]);
                            (api.clReleaseMemObject)(s.d_f_colls[c]);
                            (api.clReleaseMemObject)(s.d_f_clens[c]);
                        }
                    }
                    (api.clReleaseCommandQueue)(s.queue);
                }
                for ck in compiled {
                    match ck {
                        CompiledChannel::Crt { prog, d_lut, k_filter, k_init, k_scan } => {
                            for s in 0..2 {
                                (api.clReleaseKernel)(k_filter[s]);
                                (api.clReleaseKernel)(k_init[s]);
                                (api.clReleaseKernel)(k_scan[s]);
                            }
                            (api.clReleaseMemObject)(d_lut);
                            (api.clReleaseProgram)(prog);
                        }
                        CompiledChannel::FusedExt { f_prog, k_fused, d_luts, d_consts, sub_progs, k_init, k_scan } => {
                            for s in 0..2 {
                                (api.clReleaseKernel)(k_fused[s]);
                            }
                            (api.clReleaseMemObject)(d_luts);
                            for m in d_consts {
                                (api.clReleaseMemObject)(m);
                            }
                            (api.clReleaseProgram)(f_prog);
                            for c in 0..sub_progs.len() {
                                for s in 0..2 {
                                    (api.clReleaseKernel)(k_init[c][s]);
                                    (api.clReleaseKernel)(k_scan[c][s]);
                                }
                                (api.clReleaseProgram)(sub_progs[c]);
                            }
                        }
                        CompiledChannel::Lattice { prog, k_orig, k_lat } => {
                            for s in 0..2 {
                                (api.clReleaseKernel)(k_orig[s]);
                                (api.clReleaseKernel)(k_lat[s]);
                            }
                            (api.clReleaseProgram)(prog);
                        }
                        CompiledChannel::OriginTurbo { f_prog, k_fused, k_single, d_luts, d_consts, lat_prog, k_surv } => {
                            for s in 0..2 {
                                (api.clReleaseKernel)(k_fused[s]);
                            }
                            for c in 0..7 {
                                for s in 0..2 {
                                    (api.clReleaseKernel)(k_single[c][s]);
                                }
                            }
                            (api.clReleaseMemObject)(d_luts);
                            for m in d_consts {
                                (api.clReleaseMemObject)(m);
                            }
                            (api.clReleaseProgram)(f_prog);
                            for c in 0..5 {
                                for s in 0..2 {
                                    (api.clReleaseKernel)(k_surv[c][s]);
                                }
                            }
                            (api.clReleaseProgram)(lat_prog);
                        }
                        CompiledChannel::OriginExact { prog, k_orig } => {
                            for s in 0..2 {
                                (api.clReleaseKernel)(k_orig[s]);
                            }
                            (api.clReleaseProgram)(prog);
                        }
                    }
                }
                (api.clReleaseContext)(ctx);
                Ok(())
            })();
            if let Err(e) = res {
                gpu_errors.lock().unwrap().push(format!("GPU{}: {}", gi, e));
                gpus_done_g.fetch_add(1, Ordering::SeqCst);
                if !passed_barrier {
                    barrier.wait();
                }
            }
        }));
    }

    drop(tx);
    ready_barrier.wait();
    {
        let errs = gpu_errors.lock().unwrap();
        if !errs.is_empty() {
            let msg = errs.join("\n");
            stop_flag.store(true, Ordering::Relaxed);
            for h in gpu_handles { let _ = h.join(); }
            for w in cpu_workers { let _ = w.join(); }
            if let Some(ref ctrl) = fcfg.control {
                if let Ok(mut s) = ctrl.snapshot.lock() {
                    s.phase = SearchPhase::Error(msg.clone());
                    s.status_message = msg.clone();
                }
            }
            return Err(msg);
        }
    }
    let _ = start_epoch.set(Instant::now());
    let t0 = *start_epoch.get().unwrap();
    if !quiet {
        println!(
            "[FLEET] All {} GPU(s) compiled {} channels in {:.2}s. Hunting LIVE!",
            discovered.len(),
            channels.len(),
            compile_t0.elapsed().as_secs_f64()
        );
    }

    // Optional live HTTP browser dashboard (`--http 0.0.0.0:8080`)
    let http_handle = if let Some(ref bind_addr) = fcfg.http_bind {
        let gpus_h = Arc::clone(&gpu_telemetry);
        let chs_h = Arc::clone(&channels);
        let leaders_h = Arc::clone(&leaders);
        let orig_leaders_h = Arc::clone(&orig_leaders);
        let events_h = Arc::clone(&recent_events);
        let crt_h = Arc::clone(&crt_total);
        let ver_h = Arc::clone(&verified_total);
        let drop_h = Arc::clone(&cpu_dropped);
        let active_idx_h = active_biome_indices.clone();
        let large_h = fcfg.large_biomes;
        let unbounded_h = fcfg.unbounded;
        let rate_h = fcfg.hourly_rate;

        let snap_fn = Arc::new(move || -> String {
            let elapsed = t0.elapsed().as_secs_f64();
            let tot_raw: u64 = gpus_h.iter().map(|g| g.raw_seeds.load(Ordering::Relaxed)).sum();
            let agg_bps = (tot_raw as f64 / elapsed.max(1e-6)) / 1e9;
            let est_spend = rate_h * (elapsed / 3600.0);

            let snap = leaders_h.lock().unwrap().clone();
            let osnap = orig_leaders_h.lock().unwrap().clone();
            let evs = events_h.lock().unwrap().clone();

            let mut populated = 0usize;
            let mut wr_broken = 0usize;
            let mut orig_populated = 0usize;
            let mut orig_wr_broken = 0usize;
            let mut rows: Vec<(f64, usize, Option<&LeaderEntry>, Option<&LeaderEntry>)> =
                Vec::with_capacity(active_idx_h.len());
            for &bidx in &active_idx_h {
                let spec = &ALL_BIOMES[bidx];
                let wr = spec.wr_target(large_h, false).max(1) as f64;
                if let Some(ref ole) = osnap[bidx] {
                    orig_populated += 1;
                    if ole.is_wr { orig_wr_broken += 1; }
                }
                if let Some(ref le) = snap[bidx] {
                    populated += 1;
                    if le.is_wr { wr_broken += 1; }
                    rows.push((100.0 * (le.hit.area_blocks as f64) / wr, bidx, Some(le), osnap[bidx].as_ref()));
                } else {
                    rows.push((-1.0, bidx, None, osnap[bidx].as_ref()));
                }
            }
            rows.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let mut j = String::with_capacity(24576);
            j.push_str(&format!(
                "{{\"elapsed_secs\":{:.2},\"large_biomes\":{},\"unbounded\":{},\"hourly_rate\":{:.4},\"est_spend\":{:.4},\"tot_raw\":{},\"agg_bps\":{:.3},\"populated\":{},\"total_biomes\":{},\"wr_broken\":{},\"orig_populated\":{},\"orig_wr_broken\":{},\"crt_total\":{},\"verified_total\":{},\"cpu_dropped\":{},\"gpus\":[",
                elapsed, large_h, unbounded_h, rate_h, est_spend, tot_raw, agg_bps,
                populated, active_idx_h.len(), wr_broken, orig_populated, orig_wr_broken,
                crt_h.load(Ordering::Relaxed), ver_h.load(Ordering::Relaxed), drop_h.load(Ordering::Relaxed)
            ));
            for (gi, g) in gpus_h.iter().enumerate() {
                if gi > 0 { j.push(','); }
                let gr = g.raw_seeds.load(Ordering::Relaxed);
                let gbps = (gr as f64 / elapsed.max(1e-6)) / 1e9;
                let ch_i = g.active_channel.load(Ordering::Relaxed);
                let ch_nm = chs_h.get(ch_i).map_or("-", |c| c.spec.name);
                j.push_str(&format!(
                    "{{\"id\":{},\"name\":\"{}\",\"cus\":{},\"bps\":{:.2},\"raw_seeds\":{},\"active_channel\":\"{}\",\"replays\":{}}}",
                    gi, json_escape(&g.name), g.cus, gbps, gr, ch_nm, g.replays.load(Ordering::Relaxed)
                ));
            }
            j.push_str("],\"channels\":[");
            for (ci, c) in chs_h.iter().enumerate() {
                if ci > 0 { j.push(','); }
                j.push_str(&format!(
                    "{{\"name\":\"{}\",\"raw_seeds\":{},\"active_gpus\":{},\"biomes_count\":{}}}",
                    c.spec.name,
                    c.total_raw_seeds.load(Ordering::Relaxed),
                    c.active_gpus.load(Ordering::Relaxed),
                    c.biomes_count
                ));
            }
            j.push_str("],\"biomes\":[");
            for (ri, (pct, bidx, opt, orig_opt)) in rows.iter().enumerate() {
                if ri > 0 { j.push(','); }
                let spec = &ALL_BIOMES[*bidx];
                let wr = spec.wr_target(large_h, false);
                let wr_orig = spec.wr_target(large_h, true);
                let (orig_y, orig_area, orig_pct, orig_seed, orig_t, orig_is_wr) = if let Some(ole) = orig_opt {
                    (
                        ole.hit.sample_y,
                        ole.hit.area_blocks,
                        100.0 * (ole.hit.area_blocks as f64) / (wr_orig.max(1) as f64),
                        ole.hit.seed as i64,
                        ole.found_at_secs,
                        ole.is_wr,
                    )
                } else {
                    (spec.record_y(large_h, true), 0, 0.0, 0, 0.0, false)
                };
                if let Some(le) = opt {
                    j.push_str(&format!(
                        "{{\"slug\":\"{}\",\"name\":\"{}\",\"y\":{},\"area\":{},\"wr\":{},\"pct\":{:.2},\"seed\":\"{}\",\"x\":{},\"z\":{},\"t\":{:.1},\"is_wr\":{},\"wr_orig\":{},\"orig_y\":{},\"orig_area\":{},\"orig_pct\":{:.2},\"orig_seed\":\"{}\",\"orig_t\":{:.1},\"orig_is_wr\":{}}}",
                        spec.slug, json_escape(spec.name), le.hit.sample_y,
                        le.hit.area_blocks, wr, pct, le.hit.seed as i64,
                        le.hit.block_x, le.hit.block_z, le.found_at_secs, le.is_wr,
                        wr_orig, orig_y, orig_area, orig_pct, orig_seed, orig_t, orig_is_wr
                    ));
                } else {
                    j.push_str(&format!(
                        "{{\"slug\":\"{}\",\"name\":\"{}\",\"y\":{},\"area\":0,\"wr\":{},\"pct\":0.0,\"seed\":\"0\",\"x\":0,\"z\":0,\"t\":0.0,\"is_wr\":false,\"wr_orig\":{},\"orig_y\":{},\"orig_area\":{},\"orig_pct\":{:.2},\"orig_seed\":\"{}\",\"orig_t\":{:.1},\"orig_is_wr\":{}}}",
                        spec.slug, json_escape(spec.name), spec.sample_y, wr,
                        wr_orig, orig_y, orig_area, orig_pct, orig_seed, orig_t, orig_is_wr
                    ));
                }
            }
            j.push_str("],\"events\":[");
            for (ei, e) in evs.iter().enumerate() {
                if ei > 0 { j.push(','); }
                j.push_str(&format!(
                    "{{\"name\":\"{}\",\"area\":{},\"pct\":{:.2},\"seed\":\"{}\",\"x\":{},\"z\":{},\"t\":{:.1},\"is_wr\":{}}}",
                    json_escape(&e.name), e.area, e.pct, e.seed, e.x, e.z, e.t, e.is_wr
                ));
            }
            j.push_str("]}");
            j
        });

        let h = spawn_http_server(bind_addr.clone(), fcfg.out_path.clone(), Arc::clone(&stop_flag), snap_fn)?;
        println!("[FLEET] Live browser dashboard listening on http://{}", bind_addr);
        Some(h)
    } else {
        None
    };

    // Live dashboard & GUI telemetry loop
    let publish_gui_snapshot = |ctrl: &SearchControl, phase_override: Option<SearchPhase>, inst_bps: f64| {
        let elapsed = t0.elapsed().as_secs_f64();
        let tot_raw: u64 = gpu_telemetry.iter().map(|g| g.raw_seeds.load(Ordering::Relaxed)).sum();
        let agg_bps = (tot_raw as f64 / elapsed.max(1e-6)) / 1e9;

        let snap = leaders.lock().unwrap().clone();
        let osnap = orig_leaders.lock().unwrap().clone();
        let evs = recent_events.lock().unwrap().clone();

        let mut populated = 0usize;
        let mut wr_broken = 0usize;
        let mut orig_populated = 0usize;
        let mut orig_wr_broken = 0usize;
        let mut biome_rows: Vec<LiveBiomeRow> = Vec::with_capacity(active_biome_indices.len());
        for &bidx in &active_biome_indices {
            let spec = &ALL_BIOMES[bidx];
            let wr = spec.wr_target(fcfg.large_biomes, false);
            let wr_orig = spec.wr_target(fcfg.large_biomes, true);
            let (orig_y, orig_area, orig_pct, orig_seed, orig_t, orig_is_wr) = if let Some(ref ole) = osnap[bidx] {
                orig_populated += 1;
                if ole.is_wr {
                    orig_wr_broken += 1;
                }
                (
                    ole.hit.sample_y,
                    ole.hit.area_blocks,
                    100.0 * (ole.hit.area_blocks as f64) / (wr_orig.max(1) as f64),
                    ole.hit.seed as i64,
                    ole.found_at_secs,
                    ole.is_wr,
                )
            } else {
                (spec.record_y(fcfg.large_biomes, true), 0, 0.0, 0, 0.0, false)
            };
            let row = if let Some(ref le) = snap[bidx] {
                populated += 1;
                if le.is_wr {
                    wr_broken += 1;
                }
                LiveBiomeRow {
                    slug: spec.slug.to_string(),
                    name: spec.name.to_string(),
                    y: le.hit.sample_y,
                    area: le.hit.area_blocks,
                    wr,
                    pct: 100.0 * (le.hit.area_blocks as f64) / (wr.max(1) as f64),
                    seed: le.hit.seed as i64,
                    x: le.hit.block_x,
                    z: le.hit.block_z,
                    width: le.hit.width_blocks,
                    height: le.hit.height_blocks,
                    found_at_secs: le.found_at_secs,
                    is_wr: le.is_wr,
                    wr_orig,
                    orig_y,
                    orig_area,
                    orig_pct,
                    orig_seed,
                    orig_found_at_secs: orig_t,
                    orig_is_wr,
                    min_area_rule: biome_rules[bidx].min_area,
                }
            } else {
                LiveBiomeRow {
                    slug: spec.slug.to_string(),
                    name: spec.name.to_string(),
                    y: biome_rules[bidx].sample_y.unwrap_or(spec.sample_y),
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
                    orig_y,
                    orig_area,
                    orig_pct,
                    orig_seed,
                    orig_found_at_secs: orig_t,
                    orig_is_wr,
                    min_area_rule: biome_rules[bidx].min_area,
                }
            };
            biome_rows.push(row);
        }

        let gpus_out: Vec<LiveGpuInfo> = gpu_telemetry
            .iter()
            .enumerate()
            .map(|(gi, g)| {
                let gr = g.raw_seeds.load(Ordering::Relaxed);
                let gbps = (gr as f64 / elapsed.max(1e-6)) / 1e9;
                let ch_i = g.active_channel.load(Ordering::Relaxed);
                let ch_nm = channels.get(ch_i).map_or("-", |c| c.spec.name).to_string();
                LiveGpuInfo {
                    id: gi,
                    name: g.name.clone(),
                    cus: g.cus,
                    bps: gbps,
                    raw_seeds: gr,
                    active_channel: ch_nm,
                    replays: g.replays.load(Ordering::Relaxed),
                }
            })
            .collect();

        let channels_out: Vec<LiveChannelInfo> = channels
            .iter()
            .map(|c| {
                let (cursor_offset, target_seeds, exhausted, covered_intervals) = match &c.cursor {
                    Some(cur) => (
                        cur.current_offset(),
                        cur.target_total(),
                        cur.is_exhausted(),
                        cur.covered_intervals(),
                    ),
                    None => (
                        c.next_batch_idx.load(Ordering::Relaxed).saturating_mul(c.batch_raw_seeds),
                        None,
                        false,
                        Vec::new(),
                    ),
                };
                LiveChannelInfo {
                    name: c.spec.name.to_string(),
                    raw_seeds: c.total_raw_seeds.load(Ordering::Relaxed),
                    active_gpus: c.active_gpus.load(Ordering::Relaxed),
                    biomes_count: c.biomes_count,
                    cursor_offset,
                    target_seeds,
                    exhausted,
                    covered_intervals,
                }
            })
            .collect();

        let events_out: Vec<LiveFindEvent> = evs
            .into_iter()
            .map(|e| LiveFindEvent {
                slug: e.slug,
                name: e.name,
                is_origin: e.is_origin,
                area: e.area,
                wr: e.wr,
                pct: e.pct,
                seed: e.seed,
                x: e.x,
                z: e.z,
                y: e.y,
                width: e.width,
                height: e.height,
                t: e.t,
                is_wr: e.is_wr,
            })
            .collect();

        let target_total_seeds = if ctrl.finite_range {
            let sum: u64 = channels_out
                .iter()
                .filter_map(|c| c.target_seeds)
                .fold(0u64, |a, b| a.saturating_add(b));
            Some(sum)
        } else {
            None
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
                "Hunting {} biome(s) across {} channel(s) on {} GPU(s)",
                active_biome_indices.len(),
                channels.len(),
                discovered.len()
            ),
            SearchPhase::Paused => "Paused — OpenCL kernels kept warm for instant resume".to_string(),
            SearchPhase::Completed => "Requested seed range completed (0 duplicates)".to_string(),
            SearchPhase::Stopped => "Stopped cleanly — searched intervals saved".to_string(),
            SearchPhase::Error(e) => e.clone(),
            _ => "Working...".to_string(),
        };

        if let Ok(mut out) = ctrl.snapshot.lock() {
            *out = LiveSearchSnapshot {
                phase,
                status_message,
                elapsed_secs: elapsed,
                large_biomes: fcfg.large_biomes,
                unbounded: fcfg.unbounded,
                scope: fcfg.scope,
                tot_raw,
                target_total_seeds,
                agg_bps,
                inst_bps,
                populated,
                total_biomes: active_biome_indices.len(),
                wr_broken,
                orig_populated,
                orig_wr_broken,
                crt_total: crt_total.load(Ordering::Relaxed),
                verified_total: verified_total.load(Ordering::Relaxed),
                cpu_dropped: cpu_dropped.load(Ordering::Relaxed),
                gpus: gpus_out,
                channels: channels_out,
                biomes: biome_rows,
                events: events_out,
            };
        }
    };

    if let Some(ref ctrl) = fcfg.control {
        publish_gui_snapshot(ctrl, Some(SearchPhase::Running), 0.0);
    }

    let mut last_draw = Instant::now();
    let mut last_tick = Instant::now();
    let mut prev_tot_raw = 0u64;
    let mut completed_naturally = false;
    loop {
        thread::sleep(Duration::from_millis(200));
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f64().max(1e-3);
        let cur_tot: u64 = gpu_telemetry.iter().map(|g| g.raw_seeds.load(Ordering::Relaxed)).sum();
        let inst_bps = (cur_tot.saturating_sub(prev_tot_raw) as f64 / dt) / 1e9;
        prev_tot_raw = cur_tot;
        last_tick = now;

        if let Some(ref ctrl) = fcfg.control {
            publish_gui_snapshot(ctrl, None, inst_bps);
        }

        if gpus_finished.load(Ordering::SeqCst) >= discovered.len() {
            completed_naturally = !stop_flag.load(Ordering::Relaxed);
            stop_flag.store(true, Ordering::Relaxed);
            break;
        }
        if stop_flag.load(Ordering::Relaxed) {
            break;
        }
        let done = fcfg.max_seconds.map_or(false, |m| t0.elapsed().as_secs_f64() >= m);
        if done {
            completed_naturally = true;
            stop_flag.store(true, Ordering::Relaxed);
            break;
        }
        if !quiet && last_draw.elapsed().as_secs_f64() >= fcfg.refresh_secs {
            let snap = if fcfg.scope.is_origin_only() {
                orig_leaders.lock().unwrap().clone()
            } else {
                leaders.lock().unwrap().clone()
            };
            render_dashboard(
                &t0,
                fcfg.large_biomes,
                fcfg.scope,
                &gpu_telemetry,
                &channels,
                &active_biome_indices,
                &snap,
                crt_total.load(Ordering::Relaxed),
                verified_total.load(Ordering::Relaxed),
                &fcfg.out_path,
                fcfg.plain,
                false,
            );
            last_draw = Instant::now();
        }
    }

    for h in gpu_handles {
        let _ = h.join();
    }
    if let Some(ref ctrl) = fcfg.control {
        publish_gui_snapshot(ctrl, Some(SearchPhase::Stopping), 0.0);
    }
    for w in cpu_workers {
        let _ = w.join();
    }
    if let Some(hh) = http_handle {
        let _ = hh.join();
    }

    if let Some(ref ctrl) = fcfg.control {
        let final_phase = if completed_naturally {
            SearchPhase::Completed
        } else {
            SearchPhase::Stopped
        };
        publish_gui_snapshot(ctrl, Some(final_phase), 0.0);
    }

    if !quiet {
        let snap = if fcfg.scope.is_origin_only() {
            orig_leaders.lock().unwrap().clone()
        } else {
            leaders.lock().unwrap().clone()
        };
        render_dashboard(
            &t0,
            fcfg.large_biomes,
            fcfg.scope,
            &gpu_telemetry,
            &channels,
            &active_biome_indices,
            &snap,
            crt_total.load(Ordering::Relaxed),
            verified_total.load(Ordering::Relaxed),
            &fcfg.out_path,
            true,
            true,
        );
    }
    Ok(())
}
