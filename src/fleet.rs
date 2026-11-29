//! Multi-GPU All-Biomes Fleet Engine (`mycelium fleet`).
//!
//! Runs ALL 56 Overworld 26.3 biomes simultaneously across ALL OpenCL GPUs (1 to 16+ GPUs) via
//! our unified 7-channel GPU engine (`C_EXT`, `T_EXT`, `E_EXT`, `H_EXT`, `W_EXT`, `W_FLAT`, `LATTICE`):
//! - 6 Dual-Sign `I2+I4` + 4-Octave `AB01` GPU-CRT channels emitting direct `(seed, x, z)` collisions
//! - 1 Zero-`q` GPU Origin `(0, 0)` + `2^19/2^20` Multi-Noise Lattice channel (`GPU_ORIG` + `GPU_LAT`)
//! - Pre-compiled per-GPU OpenCL kernel cache (all 7 channels compiled once, <0.1ms switch)
//! - Lock-free `AtomicU64` batch cursor per channel (0% duplicate work across GPUs)
//! - Dynamic ratchet exact `MC-Measure 26.3` verification + live terminal & HTTP web dashboard

use std::ffi::{c_char, c_void, CStr, CString};
use std::io::Write;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::biomes::ALL_BIOMES;
use crate::connectivity::Scout;
use crate::gpu_crt::{
    build_cl_program, build_dual_channels, build_dual_stage0_lut, dual_crt_build_opts,
    lattice_build_opts, score_crt_collision, DualChannelKind, DualChannelSpec, GpuCrtColl,
    GpuLatticeHit, CRT_DUAL_CL, FUSED5_CL, LATTICE_CL,
};
use crate::gpu_opencl::{
    check_cl, ClApi, ClCommandQueue, ClContext, ClDeviceId, ClKernel, ClMem, ClProgram,
    CL_DEVICE_MAX_COMPUTE_UNITS, CL_DEVICE_NAME, CL_DEVICE_TYPE_GPU, CL_MEM_COPY_HOST_PTR,
    CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_SUCCESS, CL_TRUE,
};
use crate::mc_verify::{init_mc_lut, measure_exact_bounded, ExactBiomeHit, DIM_OVERWORLD};
use crate::rng::{mix64, step_fork_state, HASH_OCTAVE, XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO};
use crate::web_ui::{json_escape, spawn_http_server};

#[derive(Clone, Debug)]
pub struct FleetConfig {
    pub gpu_filter: Option<Vec<usize>>,
    pub focus_biomes: Option<Vec<String>>,
    pub large_biomes: bool,
    pub unbounded: bool,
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
    name: String,
    area: u64,
    pct: f64,
    seed: i64,
    x: i64,
    z: i64,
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
    in_flight_count: u64,
    in_flight_ch: usize,
    in_flight_lat_sub: u8, // 0 = CRT, 1 = GPU_ORIG, 2 = GPU_LAT, 3 = FUSED5
    in_flight_active_mask: u32,
}

fn batch_raw_for_channel(spec: &DualChannelSpec) -> u64 {
    match spec.kind {
        DualChannelKind::Lattice => 1u64 << 22, // GPU_ORIG 4M seeds/batch (~40ms, 98% GPU util, per-bucket top-K!)
        _ => 1u64 << 28,                        // 268M seeds/batch (~2-3ms at 120+ B/s, 99%+ GPU util!)
    }
}

unsafe fn compile_channel_for_gpu(
    api: &ClApi,
    ctx: ClContext,
    dev: ClDeviceId,
    spec: &DualChannelSpec,
    sub_specs: &[DualChannelSpec],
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

    if spec.kind == DualChannelKind::Lattice {
        let opts = lattice_build_opts(large);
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
        }
        return Ok(CompiledChannel::Lattice { prog, k_orig, k_lat });
    }

    let opts = dual_crt_build_opts(spec, large, unbounded);
    let prog = build_cl_program(api, ctx, dev, CRT_DUAL_CL, &opts)?;
    let first = spec.gate_noise.first_octave(large);
    let off1 = spec.gate_noise.active_octaves()[1].0 as i32;
    let h0s = step_fork_state(HASH_OCTAVE[(first + 12) as usize]);
    let h1s = step_fork_state(HASH_OCTAVE[(first + off1 + 12) as usize]);
    let lut = build_dual_stage0_lut(spec.gate_noise, spec.flat_w, spec.q_max, large);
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
fn is_wr_done(best_exact_area: &[AtomicU64], bidx: usize, large: bool) -> bool {
    let wr = ALL_BIOMES[bidx].wr_target(large, false);
    best_exact_area[bidx].load(Ordering::Relaxed) > wr
}

#[inline]
fn is_orig_wr_done(best_orig_area: &[AtomicU64], bidx: usize, large: bool) -> bool {
    let wr = ALL_BIOMES[bidx].wr_target(large, true);
    best_orig_area[bidx].load(Ordering::Relaxed) > wr
}

fn wr_progress_counts(best_exact_area: &[AtomicU64], large: bool) -> (usize, usize) {
    let mut wr_broken = 0usize;
    let mut hot85 = 0usize;
    for (bidx, spec) in ALL_BIOMES.iter().enumerate() {
        if spec.dim != DIM_OVERWORLD {
            continue;
        }
        let best = best_exact_area[bidx].load(Ordering::Relaxed);
        let wr = spec.wr_target(large, false).max(1);
        if best > wr {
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
    large: bool,
) -> u64 {
    let is_lat = ch.spec.kind == DualChannelKind::Lattice;
    let (wr_broken, hot85) = wr_progress_counts(best_exact_area, large);
    let sniper = wr_broken >= 32 && hot85 >= 6;

    let mut w = 0u64;
    let mut any_unb = false;
    let mut any_orig_unb = false;
    for bidx in ch.spec.all_indices() {
        let spec = &ALL_BIOMES[bidx];
        if is_lat && !is_orig_wr_done(best_orig_area, bidx, large) {
            any_orig_unb = true;
        }
        let best = best_exact_area[bidx].load(Ordering::Relaxed);
        let wr = spec.wr_target(large, false).max(1);
        if best > wr {
            continue;
        }
        any_unb = true;
        if is_lat && !is_lattice_primary(spec.slug) {
            continue;
        }
        let pct = (best as f64) * 100.0 / (wr as f64);
        w += if sniper {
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
    large: bool,
    prev: Option<usize>,
    gpu_idx: usize,
) -> usize {
    let n = channels.len();
    if n == 1 {
        return 0;
    }
    let weights: Vec<u64> = channels
        .iter()
        .map(|c| channel_priority_weight(c, best_exact_area, best_orig_area, large))
        .collect();
    let any_unbeaten = weights.iter().any(|&w| w > 0);
    let mut best_i = 0usize;
    let mut best_key = (usize::MAX, u64::MAX, usize::MAX);
    for i in 0..n {
        let w = weights[i];
        if any_unbeaten && w == 0 {
            continue;
        }
        if prev == Some(i) && n > 1 {
            let other_elig = (0..n).any(|j| j != i && (!any_unbeaten || weights[j] > 0));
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
            best_i = i;
        }
    }
    best_i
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
    unbounded: bool,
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

    let mut populated = 0usize;
    let mut wr_broken = 0usize;
    let mut rows: Vec<(f64, usize, Option<&LeaderEntry>)> = Vec::with_capacity(active_biome_indices.len());
    for &bidx in active_biome_indices {
        let spec = &ALL_BIOMES[bidx];
        let wr = spec.wr_target(large, false).max(1) as f64;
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
    buf.push_str(&format!(
        "=== MYCELIUM FLEET | {:02}:{:02}:{:02} | {} {} | {} GPUs @ {:.2} B/s ({:.3}T raw) | {}/{} biomes | WRs BROKEN: {} | GPU_HITS:{} ver:{} ===\n",
        hrs, mins, secs,
        if large { "LARGE_BIOMES" } else { "SMALL_BIOMES" },
        if unbounded { "ALL_331x331" } else { "BOUNDED_30M" },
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
        let wr = spec.wr_target(large, false);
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

    let mut active_biome_indices: Vec<usize> = raw_channels
        .iter()
        .flat_map(|c| c.all_indices())
        .collect();
    active_biome_indices.sort_unstable();
    active_biome_indices.dedup();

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
    let mut final_channels: Vec<(DualChannelSpec, Vec<DualChannelSpec>)> = Vec::new();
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
            q_max: sub_specs[0].q_max,
            hi_cut: 0.0,
            lo_cut: 0.0,
            sum_min: 0.0,
            ab01_min: 0.0,
            ab_cut: 0.0,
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
    let has_fused = final_channels.iter().any(|(s, _)| s.kind == DualChannelKind::AllExt);

    println!(
        "[FLEET] Initializing {} GPU(s) + {} CPU workers across {} unified GPU channel(s){} covering {} Overworld 26.3 biomes (+/-30M & 0,0)...",
        discovered.len(),
        fcfg.cpu_threads,
        final_channels.len(),
        if has_fused { " [FUSED-5 ALL_EXT]" } else { "" },
        active_biome_indices.len()
    );
    for g in &discovered {
        println!("  - GPU{}: {} ({} SMs)", g.index, g.name, g.cus);
    }

    let channels: Arc<Vec<ChannelRuntime>> = Arc::new(
        final_channels
            .into_iter()
            .enumerate()
            .map(|(i, (spec, sub_specs))| {
                let biomes_count = spec.all_indices().len();
                let batch_raw_seeds = batch_raw_for_channel(&spec);
                let salt = mix64(((i as u64) + 1).wrapping_mul(XRSR_GOLDEN_RATIO));
                let part_shift = (fcfg.part_offset as u64)
                    .wrapping_mul(1u64 << 56)
                    .wrapping_mul(XRSR_GOLDEN_RATIO);
                let base_s0 = ((fcfg.start_seed ^ salt) ^ XRSR_SILVER_RATIO).wrapping_add(part_shift);
                ChannelRuntime {
                    spec,
                    sub_specs,
                    biomes_count,
                    base_s0,
                    batch_raw_seeds,
                    next_batch_idx: AtomicU64::new(0),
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
        if restored > 0 || restored_orig > 0 {
            println!(
                "[FLEET] Restored {} world + {} (0,0) origin biome leaders & ratchets from {}",
                restored, restored_orig, fcfg.out_path
            );
        }
    }

    let recent_events: Arc<Mutex<Vec<RecentEvent>>> = Arc::new(Mutex::new(Vec::with_capacity(64)));
    let out_file_lock = Arc::new(Mutex::new(()));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let crt_total = Arc::new(AtomicU64::new(0));
    let verified_total = Arc::new(AtomicU64::new(0));
    let cpu_dropped = Arc::new(AtomicU64::new(0));
    let t0 = Instant::now();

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
        let out_path = fcfg.out_path.clone();
        let large = fcfg.large_biomes;
        let bounded = !fcfg.unbounded;

        cpu_workers.push(thread::spawn(move || {
            let verify = |bidx: usize, seed: u64, block_x: i32, block_z: i32, coarse_area: u64, sample_y: i32, is_river: bool, is_orig: bool| {
                if stop_w.load(Ordering::Relaxed) {
                    return;
                }
                let best_tbl = if is_orig { &best_orig_area } else { &best_exact_area };
                let claimed_tbl = if is_orig { &claimed_orig_coarse } else { &claimed_coarse };
                let in_flight_tbl = if is_orig { &in_flight_orig_exact } else { &in_flight_exact };
                let cur_best = best_tbl[bidx].load(Ordering::Relaxed);
                let wr = ALL_BIOMES[bidx].wr_target(large, is_orig);
                // Never waste exact flood-fill compute on a biome that already broke its WR!
                if cur_best > wr {
                    return;
                }
                let thresh = if is_river {
                    (cur_best as f64 * 0.45) as u64
                } else if large {
                    (cur_best as f64 * 0.75) as u64
                } else {
                    (cur_best as f64 * 0.62) as u64
                };
                if coarse_area < thresh {
                    return;
                }
                let prev_claimed = claimed_tbl[bidx].load(Ordering::Relaxed);
                if cur_best == 0 && prev_claimed > 0 && coarse_area <= (prev_claimed as f64 * 0.90) as u64 {
                    return;
                }
                // Prevent redundant concurrent multi-second exact flood-fills on smaller candidates for the same biome!
                let infl = in_flight_tbl[bidx].load(Ordering::Relaxed);
                if infl > 0 && coarse_area <= (infl as f64 * 0.92) as u64 {
                    return;
                }
                claimed_tbl[bidx].fetch_max(coarse_area, Ordering::Relaxed);
                in_flight_tbl[bidx].fetch_max(coarse_area, Ordering::Relaxed);

                let spec = &ALL_BIOMES[bidx];
                let max_cells = if large { 200_000_000 } else { 20_000_000 };
                let (vx, vz) = if is_orig { (0, 0) } else { (block_x, block_z) };
                let exact_opt = measure_exact_bounded(
                    seed,
                    large,
                    DIM_OVERWORLD,
                    spec.id,
                    sample_y,
                    vx,
                    vz,
                    max_cells,
                    if is_orig { true } else { bounded },
                );
                let _ = in_flight_tbl[bidx].compare_exchange(
                    coarse_area,
                    0,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                if let Some(exact) = exact_opt {
                    verified_total.fetch_add(1, Ordering::Relaxed);
                    let prev = best_tbl[bidx].fetch_max(exact.area_blocks, Ordering::SeqCst);
                    if exact.area_blocks > prev {
                        let is_wr = exact.area_blocks > wr;
                        let now_s = t0.elapsed().as_secs_f64();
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
                                name: if is_orig {
                                    format!("[0,0] {}", spec.name)
                                } else {
                                    spec.name.to_string()
                                },
                                area: exact.area_blocks,
                                pct: 100.0 * (exact.area_blocks as f64) / (wr.max(1) as f64),
                                seed: exact.seed as i64,
                                x: exact.block_x,
                                z: exact.block_z,
                                t: now_s,
                                is_wr,
                            });
                            if evs.len() > 40 {
                                evs.truncate(40);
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
                            let now_s = t0.elapsed().as_secs_f64();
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
                                |bi| is_wr_done(&best_exact_area, bi, large),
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
                                        is_orig_wr_done(&best_orig_area, bi, large)
                                    } else {
                                        is_wr_done(&best_exact_area, bi, large)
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

    for (gi, gpu) in discovered.iter().enumerate() {
        let dev_ptr = gpu.dev_ptr;
        let channels = Arc::clone(&channels);
        let best_exact_area = Arc::clone(&best_exact_area);
        let best_orig_area = Arc::clone(&best_orig_area);
        let gpu_tel = Arc::clone(&gpu_telemetry);
        let stop_g = Arc::clone(&stop_flag);
        let cpu_dropped_g = Arc::clone(&cpu_dropped);
        let tx_g = tx.clone();
        let barrier = Arc::clone(&ready_barrier);
        let gpu_errors = Arc::clone(&gpu_errors);
        let slice_secs = fcfg.slice_secs;
        let max_seconds = fcfg.max_seconds;
        let large = fcfg.large_biomes;
        let unbounded = fcfg.unbounded;

        gpu_handles.push(thread::spawn(move || {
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
                        &api, ctx, dev, &ch.spec, &ch.sub_specs, large, unbounded, &slots, max_crunchy, max_out,
                    )?);
                }

                barrier.wait();

                let fused_active_mask = |ch_i: usize| -> u32 {
                    let subs = &channels[ch_i].sub_specs;
                    let mut mask = 0u32;
                    for (c, sub) in subs.iter().enumerate() {
                        if sub.all_indices().into_iter().any(|bi| !is_wr_done(&best_exact_area, bi, large)) {
                            mask |= 1u32 << c;
                        }
                    }
                    if mask == 0 { 0x1Fu32 } else { mask }
                };

                let enqueue = |slots: &mut [GpuVramSlot; 2], sidx: usize, ch_i: usize, s0: u64, raw_count: u64, lat_sub: u8| -> Result<(), String> {
                    static ZEROS: [u32; 4] = [0u32; 4];
                    let sl = &mut slots[sidx];
                    check_cl((api.clEnqueueWriteBuffer)(sl.queue, sl.d_overflow, 0, 0, 16, ZEROS.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;

                    let mut amask = 0u32;
                    match &compiled[ch_i] {
                        CompiledChannel::Crt { k_filter, k_init, k_scan, .. } => {
                            let lws_256 = 256usize;
                            let lws_32 = 32usize;
                            let filter_gws = ((raw_count / 64) as usize).max(256);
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
                            let filter_gws = (((raw_count / 16) as usize) + 511) / 512 * 512;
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
                            let cnt_u32 = raw_count as u32;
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
                    }
                    check_cl((api.clFlush)(sl.queue), "clFlush")?;
                    sl.in_flight_s0 = s0;
                    sl.in_flight_count = raw_count;
                    sl.in_flight_ch = ch_i;
                    sl.in_flight_lat_sub = lat_sub;
                    sl.in_flight_active_mask = amask;
                    Ok(())
                };

                let next_range = |ch_i: usize| -> (u64, u64, u8) {
                    let ch = &channels[ch_i];
                    let b = ch.next_batch_idx.fetch_add(1, Ordering::Relaxed);
                    let s0 = ch.base_s0.wrapping_add(
                        b.wrapping_mul(ch.batch_raw_seeds).wrapping_mul(XRSR_GOLDEN_RATIO),
                    );
                    if ch.spec.kind == DualChannelKind::Lattice {
                        // 1:1 ratio GPU_ORIG (4M seeds/batch) : GPU_LAT (8192 seeds/batch = 26M-104M lattice sites)
                        if (b & 1) == 0 {
                            (s0, ch.batch_raw_seeds, 1)
                        } else {
                            (s0, 8192, 2)
                        }
                    } else if ch.spec.kind == DualChannelKind::AllExt {
                        (s0, ch.batch_raw_seeds, 3)
                    } else {
                        (s0, ch.batch_raw_seeds, 0)
                    }
                };

                let mut cur_ch = pick_next_channel(&channels, &best_exact_area, &best_orig_area, large, None, gi);
                channels[cur_ch].active_gpus.fetch_add(1, Ordering::Relaxed);
                gpu_tel[gi].active_channel.store(cur_ch, Ordering::Relaxed);
                let mut slice_start = Instant::now();
                let mut replay_queue: Vec<(usize, u64, u64, u8)> = Vec::new();

                let (s0_init, cnt_init, sub_init) = next_range(cur_ch);
                enqueue(&mut slots, 0, cur_ch, s0_init, cnt_init, sub_init)?;
                let mut cur_slot = 0usize;

                while !stop_g.load(Ordering::Relaxed) {
                    let next_slot = cur_slot ^ 1;
                    let time_left = max_seconds.map_or(true, |m| t0.elapsed().as_secs_f64() < m)
                        && !stop_g.load(Ordering::Relaxed);

                    if time_left && slice_start.elapsed().as_secs_f64() >= slice_secs && channels.len() > 1 {
                        channels[cur_ch].gpu_millis.fetch_add(slice_start.elapsed().as_millis() as u64, Ordering::Relaxed);
                        let new_ch = pick_next_channel(&channels, &best_exact_area, &best_orig_area, large, Some(cur_ch), gi);
                        channels[cur_ch].active_gpus.fetch_sub(1, Ordering::Relaxed);
                        cur_ch = new_ch;
                        channels[cur_ch].active_gpus.fetch_add(1, Ordering::Relaxed);
                        gpu_tel[gi].active_channel.store(cur_ch, Ordering::Relaxed);
                        slice_start = Instant::now();
                    }

                    if time_left {
                        let (nch, ns, nc, nsub) = if let Some(it) = replay_queue.pop() {
                            it
                        } else {
                            let (s, c, sub) = next_range(cur_ch);
                            (cur_ch, s, c, sub)
                        };
                        enqueue(&mut slots, next_slot, nch, ns, nc, nsub)?;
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
                    if global_ovf && sl.in_flight_count >= 4096 && time_left {
                        let half = sl.in_flight_count / 2;
                        let s_a = sl.in_flight_s0;
                        let s_b = s_a.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO));
                        replay_queue.push((sl.in_flight_ch, s_b, half, sl.in_flight_lat_sub));
                        replay_queue.push((sl.in_flight_ch, s_a, half, sl.in_flight_lat_sub));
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
                            let (wr_broken, hot85) = wr_progress_counts(&best_exact_area, large);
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

                        if sl.in_flight_lat_sub == 3 && time_left {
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
                            gpu_tel[gi].raw_seeds.fetch_add(eff_raw, Ordering::Relaxed);
                        } else {
                            let n_read = n_out.min(max_out) as usize;
                            if n_read > 0 && time_left {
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
                                                    if sl.in_flight_lat_sub == 1 {
                                                        !is_orig_wr_done(&best_orig_area, bi, large)
                                                    } else {
                                                        !is_wr_done(&best_exact_area, bi, large)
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
                                    let (n_mid, n_ocn, n_ext) = if sl.in_flight_lat_sub == 1 {
                                        if mid_ocean_unb { (8, 4, 4) } else { (16, 0, 4) }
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
                            channels[sl.in_flight_ch].total_raw_seeds.fetch_add(sl.in_flight_count, Ordering::Relaxed);
                            gpu_tel[gi].raw_seeds.fetch_add(sl.in_flight_count, Ordering::Relaxed);
                        }
                    }

                    if !time_left {
                        break;
                    }
                    cur_slot = next_slot;
                }

                channels[cur_ch].active_gpus.fetch_sub(1, Ordering::Relaxed);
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
                    }
                }
                (api.clReleaseContext)(ctx);
                Ok(())
            })();
            if let Err(e) = res {
                gpu_errors.lock().unwrap().push(format!("GPU{}: {}", gi, e));
                barrier.wait();
            }
        }));
    }

    drop(tx);
    ready_barrier.wait();
    {
        let errs = gpu_errors.lock().unwrap();
        if !errs.is_empty() {
            stop_flag.store(true, Ordering::Relaxed);
            for h in gpu_handles { let _ = h.join(); }
            for w in cpu_workers { let _ = w.join(); }
            return Err(errs.join("\n"));
        }
    }
    println!(
        "[FLEET] All {} GPU(s) compiled {} channels in {:.2}s. Hunting LIVE!",
        discovered.len(),
        channels.len(),
        t0.elapsed().as_secs_f64()
    );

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

    // Live dashboard loop
    let mut last_draw = Instant::now();
    loop {
        thread::sleep(Duration::from_millis(250));
        let done = fcfg.max_seconds.map_or(false, |m| t0.elapsed().as_secs_f64() >= m);
        if done {
            stop_flag.store(true, Ordering::Relaxed);
            break;
        }
        if last_draw.elapsed().as_secs_f64() >= fcfg.refresh_secs {
            let snap = leaders.lock().unwrap().clone();
            render_dashboard(
                &t0,
                fcfg.large_biomes,
                fcfg.unbounded,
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
    for w in cpu_workers {
        let _ = w.join();
    }
    if let Some(hh) = http_handle {
        let _ = hh.join();
    }

    let snap = leaders.lock().unwrap().clone();
    render_dashboard(
        &t0,
        fcfg.large_biomes,
        fcfg.unbounded,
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
    Ok(())
}
