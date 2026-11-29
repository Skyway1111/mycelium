//! Unified Dual-Sign I2+I4 GPU-CRT Engine + Zero-q GPU Origin/Lattice Engine (`mycelium` v1.0).
//!
//! 7 GPU channels cover ALL 56 Overworld 26.3 biomes with zero duplicated GPU work:
//! - 5 Dual-Sign Extreme/Ridge CRT channels (`C_EXT`, `T_EXT`, `E_EXT`, `H_EXT`, `W_EXT`):
//!   each scans BOTH `+` and `-` signs in a single GPU pass using exact `yo`-aware 3-knot `I2` +
//!   free ring-buffer `I4`, 8x8-deduplicated basins, symmetric `(A_hi x B_lo) U (B_hi x A_lo)`
//!   GPU Mod-331 CRT boundedness (`rad = 2`), emitting direct `(seed, x, z)` coordinates to CPU!
//! - 1 Flat-Weirdness River channel (`W_FLAT`):
//!   Stage-0 gates `Oct 0 + Oct 1` of Weirdness near `0 mod 1` (`q_w01 < 0.0065`), then GPU-CRT
//!   finds the largest inland `C+` continent under the flat-zero Weirdness sheet!
//! - 1 Zero-`q` GPU Origin `(0, 0)` + `2^19/2^20` Lattice channel (`GPU_LATTICE`):
//!   evaluates ALL 4 macro noises (`C, T, H, E`) on every raw seed with ZERO phase gate!

use std::ffi::{c_void, CString};
use std::ptr;
use std::time::Instant;

use crate::biomes::{find_biome, BiomeSpec, NoiseKind, ALL_BIOMES};
use crate::connectivity;
use crate::gpu_opencl::{
    check_cl, ClApi, ClContext, ClDeviceId, ClKernel, ClMem, ClProgram,
    CL_DEVICE_TYPE_GPU, CL_MEM_COPY_HOST_PTR, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE,
    CL_PROGRAM_BUILD_LOG, CL_SUCCESS, CL_TRUE,
};
use crate::mc_verify::{coarse_multi, init_mc_lut, measure_exact_capped, DIM_OVERWORLD};
use crate::rng::{build_stage0_lut, step_fork_state, HASH_OCTAVE, XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO};

pub const CRT_DUAL_CL: &str = include_str!("crt_dual.cl");
pub const LATTICE_CL: &str = include_str!("lattice.cl");
pub const FUSED5_CL: &str = include_str!("fused5.cl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuCrtColl {
    pub seed: u64,
    pub block_x: i32,
    pub block_z: i32,
    pub score: f32,
    pub sign_flag: u32, // 0 = NEG (-), 1 = POS (+)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuLatticeHit {
    pub seed: u64,
    pub block_x: i32,
    pub block_z: i32,
    pub score: f32,
    pub kind: u32, // 0 = origin (0,0), 1 = 2^19/2^20 lattice
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualChannelKind {
    CExt,
    TExt,
    EExt,
    HExt,
    WExt,
    WFlat,
    Lattice,
    AllExt,
}

#[derive(Clone, Debug)]
pub struct DualChannelSpec {
    pub kind: DualChannelKind,
    pub name: &'static str,
    pub gate_noise: NoiseKind,
    pub scan_noise: NoiseKind,
    pub flat_w: bool,
    pub only_pos: bool,
    pub q_max: f32,
    pub hi_cut: f32,
    pub lo_cut: f32,
    pub sum_min: f32,
    pub ab01_min: f32,
    pub ab_cut: f32,
    pub pos_biomes: Vec<&'static BiomeSpec>,
    pub pos_indices: Vec<usize>,
    pub neg_biomes: Vec<&'static BiomeSpec>,
    pub neg_indices: Vec<usize>,
}

impl DualChannelSpec {
    pub fn all_indices(&self) -> Vec<usize> {
        let mut v = Vec::with_capacity(self.pos_indices.len() + self.neg_indices.len());
        v.extend_from_slice(&self.pos_indices);
        v.extend_from_slice(&self.neg_indices);
        v.sort_unstable();
        v.dedup();
        v
    }
}

fn resolve_slugs(slugs: &[&str], focus: Option<&[String]>) -> (Vec<&'static BiomeSpec>, Vec<usize>) {
    let mut specs = Vec::new();
    let mut idxs = Vec::new();
    for &sl in slugs {
        if let Some(f) = focus {
            let wanted = f.iter().any(|q| find_biome(q).map_or(false, |b| b.slug == sl));
            if !wanted {
                continue;
            }
        }
        let idx = ALL_BIOMES.iter().position(|b| b.slug == sl).expect("valid biome slug");
        specs.push(&ALL_BIOMES[idx]);
        idxs.push(idx);
    }
    (specs, idxs)
}

pub fn build_dual_channels(focus: Option<&[String]>, large: bool) -> Vec<DualChannelSpec> {
    struct Def {
        kind: DualChannelKind,
        name: &'static str,
        gate: NoiseKind,
        scan: NoiseKind,
        flat_w: bool,
        only_pos: bool,
        q_max: f32,
        hi: f32,
        lo: f32,
        sum: f32,
        ab01: f32,
        ab_cut: f32,
        pos: &'static [&'static str],
        neg: &'static [&'static str],
    }

    const DEFS: &[Def] = &[
        Def {
            kind: DualChannelKind::CExt,
            name: "C_EXT",
            gate: NoiseKind::Continentalness,
            scan: NoiseKind::Continentalness,
            flat_w: false,
            only_pos: false,
            q_max: 0.0012,
            hi: 0.250,
            lo: 0.195,
            sum: 0.490,
            ab01: 0.56,
            ab_cut: 0.32,
            pos: &["dripstone_caves"],
            neg: &["mushroom_fields", "deep_ocean", "deep_lukewarm_ocean", "deep_cold_ocean", "deep_frozen_ocean"],
        },
        Def {
            kind: DualChannelKind::TExt,
            name: "T_EXT",
            gate: NoiseKind::Temperature,
            scan: NoiseKind::Temperature,
            flat_w: false,
            only_pos: false,
            q_max: 0.0010,
            hi: 0.250,
            lo: 0.195,
            sum: 0.495,
            ab01: 0.66,
            ab_cut: 0.35,
            pos: &["desert", "warm_ocean", "badlands", "wooded_badlands", "eroded_badlands"],
            neg: &["frozen_ocean", "snowy_taiga", "snowy_plains", "ice_spikes", "snowy_beach", "snowy_slopes"],
        },
        Def {
            kind: DualChannelKind::EExt,
            name: "E_EXT",
            gate: NoiseKind::Erosion,
            scan: NoiseKind::Erosion,
            flat_w: false,
            only_pos: false,
            q_max: 0.0012,
            hi: 0.245,
            lo: 0.190,
            sum: 0.480,
            ab01: 0.54,
            ab_cut: 0.30,
            pos: &["swamp", "mangrove_swamp", "sulfur_caves"],
            neg: &["deep_dark", "grove", "snowy_slopes", "cherry_grove", "frozen_peaks", "jagged_peaks", "stony_peaks", "stony_shore"],
        },
        Def {
            kind: DualChannelKind::HExt,
            name: "H_EXT",
            gate: NoiseKind::Humidity,
            scan: NoiseKind::Humidity,
            flat_w: false,
            only_pos: false,
            q_max: 0.0012,
            hi: 0.245,
            lo: 0.190,
            sum: 0.480,
            ab01: 0.45,
            ab_cut: 0.22,
            pos: &["lush_caves", "dark_forest", "bamboo_jungle", "old_growth_pine_taiga", "old_growth_spruce_taiga", "pale_garden"],
            neg: &["dappled_forest", "flower_forest", "sunflower_plains"],
        },
        Def {
            kind: DualChannelKind::WExt,
            name: "W_EXT",
            gate: NoiseKind::Weirdness,
            scan: NoiseKind::Weirdness,
            flat_w: false,
            only_pos: false,
            q_max: 0.0016,
            hi: 0.240,
            lo: 0.185,
            sum: 0.465,
            ab01: 0.62,
            ab_cut: 0.30,
            pos: &["cherry_grove", "meadow", "jagged_peaks", "stony_peaks", "frozen_peaks", "windswept_savanna", "windswept_hills", "windswept_forest", "windswept_gravelly_hills", "savanna_plateau", "pale_garden"],
            neg: &["cherry_grove", "meadow", "jagged_peaks", "stony_peaks", "frozen_peaks", "windswept_savanna", "windswept_hills", "windswept_forest", "windswept_gravelly_hills", "savanna_plateau", "pale_garden"],
        },
        Def {
            kind: DualChannelKind::WFlat,
            name: "W_FLAT",
            gate: NoiseKind::Weirdness,
            scan: NoiseKind::Continentalness,
            flat_w: true,
            only_pos: true,
            q_max: 0.0068,
            hi: 0.185,
            lo: 0.120,
            sum: 0.365,
            ab01: 0.68,
            ab_cut: 0.15,
            pos: &["river", "frozen_river"],
            neg: &[],
        },
    ];

    let mut out = Vec::with_capacity(DEFS.len() + 1);
    for d in DEFS {
        let (pos_biomes, pos_indices) = resolve_slugs(d.pos, focus);
        let (neg_biomes, neg_indices) = resolve_slugs(d.neg, focus);
        if pos_biomes.is_empty() && neg_biomes.is_empty() {
            continue;
        }
        // Xoroshiro HASH_OCTAVE correlation-calibrated q_max (~8-15 crunchy/M across ALL channels)
        // + recall-verified ab01_min (checked via scripts/verify_spreadsheet.py & `verify-records --large`):
        let (q_max, ab01_min) = if large {
            match d.kind {
                DualChannelKind::CExt => (0.00048, 0.520),
                DualChannelKind::TExt => (0.00100, 0.615),
                DualChannelKind::EExt => (0.00045, 0.505),
                DualChannelKind::HExt => (0.00030, 0.418),
                DualChannelKind::WExt => (0.00048, 0.620),
                DualChannelKind::WFlat => (d.q_max, 0.680),
                DualChannelKind::Lattice | DualChannelKind::AllExt => (d.q_max, d.ab01),
            }
        } else {
            match d.kind {
                DualChannelKind::CExt => (0.00032, 0.573),
                DualChannelKind::TExt => (0.00010, 0.668),
                DualChannelKind::EExt => (0.00032, 0.553),
                DualChannelKind::HExt => (0.00050, 0.460),
                DualChannelKind::WExt => (0.00045, 0.645),
                DualChannelKind::WFlat => (0.00400, 0.700),
                DualChannelKind::Lattice | DualChannelKind::AllExt => (d.q_max, d.ab01),
            }
        };
        out.push(DualChannelSpec {
            kind: d.kind,
            name: d.name,
            gate_noise: d.gate,
            scan_noise: d.scan,
            flat_w: d.flat_w,
            only_pos: d.only_pos || neg_biomes.is_empty(),
            q_max,
            hi_cut: d.hi,
            lo_cut: d.lo,
            sum_min: d.sum,
            ab01_min,
            ab_cut: d.ab_cut,
            pos_biomes,
            pos_indices,
            neg_biomes,
            neg_indices,
        });
    }

    let all_ow_slugs: Vec<&str> = ALL_BIOMES
        .iter()
        .filter(|b| b.dim == DIM_OVERWORLD)
        .map(|b| b.slug)
        .collect();
    let (lat_biomes, lat_indices) = resolve_slugs(&all_ow_slugs, focus);
    if !lat_biomes.is_empty() {
        out.push(DualChannelSpec {
            kind: DualChannelKind::Lattice,
            name: "LATTICE",
            gate_noise: NoiseKind::Temperature,
            scan_noise: NoiseKind::Temperature,
            flat_w: false,
            only_pos: true,
            q_max: 1.0,
            hi_cut: 0.85,   // origin_thresh (in-SMEM 3-bucket WG reduction over 512 seeds -> max 24k/4M, zero OVF!)
            lo_cut: 1.85,   // lat_thresh (per-bucket top-1 per seed -> kind 3/4/5)
            sum_min: 0.0,
            ab01_min: 0.0,
            ab_cut: 0.0,
            pos_biomes: lat_biomes,
            pos_indices: lat_indices,
            neg_biomes: Vec::new(),
            neg_indices: Vec::new(),
        });
    }
    out
}

pub fn build_dual_stage0_lut(
    noise: NoiseKind,
    flat_w: bool,
    q_max: f32,
    large: bool,
) -> [u32; 2048] {
    let first = noise.first_octave(large);
    let off1 = noise.active_octaves()[1].0 as i32;
    let h0 = step_fork_state(HASH_OCTAVE[(first + 12) as usize]);
    let h1 = step_fork_state(HASH_OCTAVE[(first + off1 + 12) as usize]);
    let ws = if flat_w { [1.0f32, 1.0, 0.0] } else { [0.75f32, 0.25, 0.0] };
    build_stage0_lut([h0, h1, h0], ws, q_max, flat_w)
}

pub fn dual_crt_build_opts(ch: &DualChannelSpec, large: bool, unbounded: bool) -> String {
    let g_nh = ch.gate_noise.fork_hash(large);
    let s_nh = ch.scan_noise.fork_hash(large);
    let s_specs_a = ch.scan_noise.build_specs(large, false);
    let s_specs_b = ch.scan_noise.build_specs(large, true);
    let s_oct0 = s_specs_a[0].hash;
    let s_oct1 = s_specs_a[1].hash;
    let cell_a = ch.scan_noise.cell_quarts(large);
    format!(
        "-DGATE_NOISE_LO={}UL -DGATE_NOISE_HI={}UL \
         -DGATE_NOISE_LO_LO=0x{:08x} -DGATE_NOISE_LO_HI=0x{:08x} \
         -DGATE_NOISE_HI_LO=0x{:08x} -DGATE_NOISE_HI_HI=0x{:08x} \
         -DSCAN_NOISE_LO={}UL -DSCAN_NOISE_HI={}UL \
         -DSCAN_OCT0_LO={}UL -DSCAN_OCT0_HI={}UL \
         -DSCAN_OCT1_LO={}UL -DSCAN_OCT1_HI={}UL \
         -DIF0_A={:.12}f -DIF0_B={:.12}f -DIF1_A={:.12}f -DIF1_B={:.12}f \
         -DVF0={:.10}f -DVF1={:.10}f -DAB_CUT={:.6}f \
         -DCELL_A={:.4}f -DFLAT_W={} -DONLY_POS={} -DBOUNDED_30M={} -DCRT_RAD=4 \
         -cl-mad-enable -cl-fast-relaxed-math",
        g_nh.lo, g_nh.hi,
        g_nh.lo as u32, (g_nh.lo >> 32) as u32,
        g_nh.hi as u32, (g_nh.hi >> 32) as u32,
        s_nh.lo, s_nh.hi,
        s_oct0.lo, s_oct0.hi,
        s_oct1.lo, s_oct1.hi,
        s_specs_a[0].input_factor, s_specs_b[0].input_factor,
        s_specs_a[1].input_factor, s_specs_b[1].input_factor,
        s_specs_a[0].value_factor, s_specs_a[1].value_factor, ch.ab_cut,
        cell_a,
        if ch.flat_w { 1 } else { 0 },
        if ch.only_pos { 1 } else { 0 },
        if unbounded { 0 } else { 1 },
    )
}

pub fn lattice_build_opts(large: bool) -> String {
    let kinds = [
        NoiseKind::Temperature,
        NoiseKind::Continentalness,
        NoiseKind::Humidity,
        NoiseKind::Erosion,
        NoiseKind::Weirdness,
    ];
    let nhs: Vec<_> = kinds.iter().map(|k| k.fork_hash(large)).collect();
    let sp0: Vec<_> = kinds.iter().map(|k| k.build_specs(large, false)[0]).collect();
    let sp1: Vec<_> = kinds.iter().map(|k| k.build_specs(large, false)[1]).collect();
    // 3x3 grid step: 64 quarts (256 blocks) SB, 256 quarts (1024 blocks) LB
    let cross_q = if large { 256.0f64 } else { 64.0f64 };
    format!(
        "-DT_NOISE_LO={}UL -DT_NOISE_HI={}UL -DC_NOISE_LO={}UL -DC_NOISE_HI={}UL \
         -DH_NOISE_LO={}UL -DH_NOISE_HI={}UL -DE_NOISE_LO={}UL -DE_NOISE_HI={}UL -DW_NOISE_LO={}UL -DW_NOISE_HI={}UL \
         -DT_OCT0_LO={}UL -DT_OCT0_HI={}UL -DC_OCT0_LO={}UL -DC_OCT0_HI={}UL \
         -DH_OCT0_LO={}UL -DH_OCT0_HI={}UL -DE_OCT0_LO={}UL -DE_OCT0_HI={}UL -DW_OCT0_LO={}UL -DW_OCT0_HI={}UL \
         -DT_OCT1_LO={}UL -DT_OCT1_HI={}UL -DC_OCT1_LO={}UL -DC_OCT1_HI={}UL \
         -DH_OCT1_LO={}UL -DH_OCT1_HI={}UL -DE_OCT1_LO={}UL -DE_OCT1_HI={}UL -DW_OCT1_LO={}UL -DW_OCT1_HI={}UL \
         -DT_VF0={:.10}f -DC_VF0={:.10}f -DH_VF0={:.10}f -DE_VF0={:.10}f -DW_VF0={:.10}f \
         -DT_VF1={:.10}f -DC_VF1={:.10}f -DH_VF1={:.10}f -DE_VF1={:.10}f -DW_VF1={:.10}f \
         -DT_IF0={:.12}f -DC_IF0={:.12}f -DH_IF0={:.12}f -DE_IF0={:.12}f \
         -DT_IF1={:.12}f -DC_IF1={:.12}f -DH_IF1={:.12}f -DE_IF1={:.12}f \
         -DT_RAD0={:.8}f -DC_RAD0={:.8}f -DH_RAD0={:.8}f -DE_RAD0={:.8}f -DW_RAD0={:.8}f \
         -DT_RAD1={:.8}f -DC_RAD1={:.8}f -DH_RAD1={:.8}f -DE_RAD1={:.8}f -DW_RAD1={:.8}f \
         -DLAT_HALF={} -cl-mad-enable -cl-fast-relaxed-math",
        nhs[0].lo, nhs[0].hi, nhs[1].lo, nhs[1].hi, nhs[2].lo, nhs[2].hi, nhs[3].lo, nhs[3].hi, nhs[4].lo, nhs[4].hi,
        sp0[0].hash.lo, sp0[0].hash.hi, sp0[1].hash.lo, sp0[1].hash.hi,
        sp0[2].hash.lo, sp0[2].hash.hi, sp0[3].hash.lo, sp0[3].hash.hi, sp0[4].hash.lo, sp0[4].hash.hi,
        sp1[0].hash.lo, sp1[0].hash.hi, sp1[1].hash.lo, sp1[1].hash.hi,
        sp1[2].hash.lo, sp1[2].hash.hi, sp1[3].hash.lo, sp1[3].hash.hi, sp1[4].hash.lo, sp1[4].hash.hi,
        sp0[0].value_factor, sp0[1].value_factor, sp0[2].value_factor, sp0[3].value_factor, sp0[4].value_factor,
        sp1[0].value_factor, sp1[1].value_factor, sp1[2].value_factor, sp1[3].value_factor, sp1[4].value_factor,
        sp0[0].input_factor, sp0[1].input_factor, sp0[2].input_factor, sp0[3].input_factor,
        sp1[0].input_factor, sp1[1].input_factor, sp1[2].input_factor, sp1[3].input_factor,
        cross_q * sp0[0].input_factor, cross_q * sp0[1].input_factor,
        cross_q * sp0[2].input_factor, cross_q * sp0[3].input_factor, cross_q * sp0[4].input_factor,
        cross_q * sp1[0].input_factor, cross_q * sp1[1].input_factor,
        cross_q * sp1[2].input_factor, cross_q * sp1[3].input_factor, cross_q * sp1[4].input_factor,
        if large { 0 } else { 1 },
    )
}

pub unsafe fn build_cl_program(
    api: &ClApi,
    ctx: ClContext,
    dev: ClDeviceId,
    src: &str,
    opts: &str,
) -> Result<ClProgram, String> {
    let mut err = 0;
    let src_c = CString::new(src).unwrap();
    let src_ptr = src_c.as_ptr();
    let src_len = src.len();
    let prog = (api.clCreateProgramWithSource)(ctx, 1, &src_ptr, &src_len, &mut err);
    check_cl(err, "clCreateProgramWithSource")?;
    let opts_c = CString::new(opts).unwrap();
    let berr = (api.clBuildProgram)(prog, 1, &dev, opts_c.as_ptr(), ptr::null(), ptr::null_mut());
    if berr != CL_SUCCESS {
        let mut log_sz = 0usize;
        (api.clGetProgramBuildInfo)(prog, dev, CL_PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut log_sz);
        let mut log = vec![0u8; log_sz.max(1)];
        (api.clGetProgramBuildInfo)(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.as_mut_ptr() as *mut c_void, ptr::null_mut());
        return Err(format!("OpenCL build failed ({}):\n{}", berr, String::from_utf8_lossy(&log)));
    }
    Ok(prog)
}

/// Evaluates a single GPU CRT collision across all biomes belonging to `(channel, sign_flag)`.
/// Uses `coarse_multi` for broad biomes (1 `applySeed`) and `connectivity::local` for narrow/river biomes.
pub fn score_crt_collision(
    coll: GpuCrtColl,
    ch: &DualChannelSpec,
    large: bool,
    skip_biome: impl Fn(usize) -> bool,
    mut emit: impl FnMut(usize, i32, u64, i32, i32),
) {
    let (biomes, indices) = if coll.sign_flag != 0 {
        (&ch.pos_biomes, &ch.pos_indices)
    } else {
        (&ch.neg_biomes, &ch.neg_indices)
    };
    if biomes.is_empty() {
        return;
    }

    let mut target_ids = [0i32; 12];
    let mut target_ys = [256i32; 12];
    let mut n_broad = 0usize;
    let mut broad_map = [0usize; 12];
    for (t, &spec) in biomes.iter().enumerate() {
        if skip_biome(indices[t]) {
            continue;
        }
        if spec.river() {
            let wr = spec.wr_target(large, false);
            let (area, bx, bz) = connectivity::local(coll.seed, large, spec, coll.block_x, coll.block_z, wr, true);
            if area > 0 {
                emit(indices[t], spec.sample_y, area, bx, bz);
            }
        } else if n_broad < 12 {
            target_ids[n_broad] = spec.id;
            target_ys[n_broad] = spec.record_y(large, false);
            broad_map[n_broad] = t;
            n_broad += 1;
        }
    }

    if n_broad > 0 {
        let cell_a = ch.scan_noise.cell_quarts(large);
        let coarse_step_q = if matches!(ch.kind, DualChannelKind::WExt | DualChannelKind::EExt) {
            if large { 32 } else { 12 }
        } else if large {
            64
        } else {
            24
        };
        let probe_stride = ((cell_a / (2.5 * coarse_step_q as f64)).round() as i32).clamp(2, 10);
        let mut areas = [0u64; 12];
        let mut bx = [0i32; 12];
        let mut bz = [0i32; 12];
        // coarse_multi handles up to 8 targets per call; split if 9..12
        let mut off = 0usize;
        while off < n_broad {
            let chunk = (n_broad - off).min(8);
            let mut ca = [0u64; 8];
            let mut cbx = [0i32; 8];
            let mut cbz = [0i32; 8];
            coarse_multi(
                coll.seed,
                large,
                DIM_OVERWORLD,
                &target_ids[off..off + chunk],
                &target_ys[off..off + chunk],
                coll.block_x,
                coll.block_z,
                coarse_step_q,
                3,
                probe_stride,
                16_000,
                &mut ca,
                &mut cbx,
                &mut cbz,
            );
            for j in 0..chunk {
                areas[off + j] = ca[j];
                bx[off + j] = cbx[j];
                bz[off + j] = cbz[j];
            }
            off += chunk;
        }
        for i in 0..n_broad {
            let t = broad_map[i];
            if areas[i] > 0 {
                emit(indices[t], target_ys[i], areas[i], bx[i], bz[i]);
            }
        }
    }
}

/// Live GPU Discoverability Verification (`mycelium verify-records [--large]`):
/// Reads `biome seed x z` rows from stdin and injects EVERY WR seed DIRECTLY through our
/// ACTUAL OpenCL GPU kernels (`filter_q1_dual` -> `init_0ab_dual` -> `scan_crt_0ab_dual` AND
/// `scan_lattice_seeds`), reporting exact end-to-end GPU discoverability!
pub fn verify_records_gpu(rows: &[(String, u64, i32, i32)], large: bool, origin_only: bool) -> Result<(), String> {
    init_mc_lut();
    let channels = build_dual_channels(None, large);

    unsafe {
        let api = ClApi::load()?;
        let mut nplat = 0u32;
        check_cl((api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat), "clGetPlatformIDs")?;
        let mut plats = vec![ptr::null_mut(); nplat as usize];
        check_cl((api.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), ptr::null_mut()), "clGetPlatformIDs")?;
        let mut dev: ClDeviceId = ptr::null_mut();
        for plat in plats {
            let mut ndev = 0u32;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut ndev) == CL_SUCCESS && ndev > 0 {
                check_cl((api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 1, &mut dev, ptr::null_mut()), "clGetDeviceIDs")?;
                break;
            }
        }
        if dev.is_null() {
            return Err("No OpenCL GPU found".into());
        }
        let mut err = 0;
        let ctx = (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
        check_cl(err, "clCreateContext")?;
        let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut err);
        check_cl(err, "clCreateCommandQueue")?;

        let n_rows = rows.len();
        let all_seeds: Vec<u64> = rows.iter().map(|r| r.1).collect();
        let max_out: u32 = (n_rows as u32 * 8).max(4096);

        let mk_b = |bytes: usize| -> Result<ClMem, String> {
            let mut be = 0;
            let m = (api.clCreateBuffer)(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut be);
            check_cl(be, "clCreateBuffer")?;
            Ok(m)
        };

        // Track per-row discovery across ALL GPU channels + rich miss diagnostics
        let mut discovered_by: Vec<Option<(String, i32, i32, i64, u64)>> = vec![None; n_rows];
        let mut diag_notes: Vec<Vec<String>> = vec![Vec::new(); n_rows];

        // 1. Run each CRT channel on GPU (filter check + init_0ab + scan_crt_0ab_dual)
        let d_seeds = mk_b(n_rows.max(1) * 8)?;
        let d_seeds_len = mk_b(4)?;
        let d_oct0a = mk_b(n_rows.max(1) * 272)?;
        let d_oct0b = mk_b(n_rows.max(1) * 272)?;
        let d_oct1a = mk_b(n_rows.max(1) * 272)?;
        let d_oct1b = mk_b(n_rows.max(1) * 272)?;
        let d_colls = mk_b(max_out as usize * std::mem::size_of::<GpuCrtColl>())?;
        let d_colls_len = mk_b(4)?;
        let d_ovf = mk_b(16)?;

        for ch in &channels {
            if origin_only || ch.kind == DualChannelKind::Lattice {
                continue;
            }
            // Exact Stage-0 q check matching filter_q1_dual bit-for-bit!
            let first = ch.gate_noise.first_octave(large);
            let off1 = ch.gate_noise.active_octaves()[1].0 as i32;
            let h0 = step_fork_state(HASH_OCTAVE[(first + 12) as usize]);
            let h1 = step_fork_state(HASH_OCTAVE[(first + off1 + 12) as usize]);
            let mut passing_seeds = Vec::new();
            let mut passing_rows = Vec::new();
            for (ri, r) in rows.iter().enumerate() {
                let (fa, fb) = crate::multi_crt::seed_to_noise_forks(r.1, ch.gate_noise, large);
                let fas = step_fork_state(fa);
                let fbs = step_fork_state(fb);
                let y0a = crate::rng::octave_yo_mod1_direct(fas, h0);
                let y0b = crate::rng::octave_yo_mod1_direct(fbs, h0);
                let y1a = crate::rng::octave_yo_mod1_direct(fas, h1);
                let y1b = crate::rng::octave_yo_mod1_direct(fbs, h1);
                let q = if ch.flat_w {
                    let p = |y: f32| y.min(1.0 - y);
                    p(y0a).powi(2) + p(y0b).powi(2) + p(y1a).powi(2) + p(y1b).powi(2)
                } else {
                    0.75 * ((y0a - 0.5).powi(2) + (y0b - 0.5).powi(2))
                        + 0.25 * ((y1a - 0.5).powi(2) + (y1b - 0.5).powi(2))
                };
                let belongs = find_biome(&r.0).map_or(false, |sp| {
                    ch.pos_biomes.iter().any(|b| b.id == sp.id) || ch.neg_biomes.iter().any(|b| b.id == sp.id)
                });
                if q < ch.q_max {
                    passing_seeds.push(r.1);
                    passing_rows.push(ri);
                    if belongs {
                        diag_notes[ri].push(format!("{}:q={:.5}<{:.5}(PASS_Q)", ch.name, q, ch.q_max));
                    }
                } else if belongs {
                    diag_notes[ri].push(format!("{}:q={:.5}>{:.5}", ch.name, q, ch.q_max));
                    if q < 0.01 {
                        // Also probe downstream CRT on near-miss seeds so we know if q_max alone blocked it!
                        passing_seeds.push(r.1);
                        passing_rows.push(ri);
                    }
                }
            }
            if passing_seeds.is_empty() {
                continue;
            }

            let opts = dual_crt_build_opts(ch, large, false);
            let prog = build_cl_program(&api, ctx, dev, CRT_DUAL_CL, &opts)?;
            let mk_k = |nm: &str| -> Result<ClKernel, String> {
                let c = CString::new(nm).unwrap();
                let mut ke = 0;
                let k = (api.clCreateKernel)(prog, c.as_ptr(), &mut ke);
                check_cl(ke, nm)?;
                Ok(k)
            };
            let k_init = mk_k("init_0ab_dual")?;
            let k_scan = mk_k("scan_crt_0ab_dual")?;

            let n_pass = passing_seeds.len() as u32;
            let zeros = [0u32; 4];
            check_cl((api.clEnqueueWriteBuffer)(queue, d_seeds, CL_TRUE, 0, passing_seeds.len() * 8, passing_seeds.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w seeds")?;
            check_cl((api.clEnqueueWriteBuffer)(queue, d_seeds_len, CL_TRUE, 0, 4, &n_pass as *const u32 as *const c_void, 0, ptr::null(), ptr::null_mut()), "w len")?;
            check_cl((api.clEnqueueWriteBuffer)(queue, d_colls_len, CL_TRUE, 0, 4, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w clen")?;
            check_cl((api.clEnqueueWriteBuffer)(queue, d_ovf, CL_TRUE, 0, 16, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;

            macro_rules! sa {
                ($k:expr, $i:expr, $v:expr) => {{
                    let val = $v;
                    check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
                }};
            }
            sa!(k_init, 0, d_seeds);
            sa!(k_init, 1, d_seeds_len);
            sa!(k_init, 2, n_pass);
            sa!(k_init, 3, d_oct0a);
            sa!(k_init, 4, d_oct0b);
            sa!(k_init, 5, d_oct1a);
            sa!(k_init, 6, d_oct1b);

            sa!(k_scan, 0, d_seeds);
            sa!(k_scan, 1, d_seeds_len);
            sa!(k_scan, 2, n_pass);
            sa!(k_scan, 3, d_oct0a);
            sa!(k_scan, 4, d_oct0b);
            sa!(k_scan, 5, d_oct1a);
            sa!(k_scan, 6, d_oct1b);
            sa!(k_scan, 7, ch.hi_cut);
            sa!(k_scan, 8, ch.lo_cut);
            sa!(k_scan, 9, ch.sum_min);
            sa!(k_scan, 10, ch.ab01_min);
            sa!(k_scan, 11, d_colls);
            sa!(k_scan, 12, d_colls_len);
            sa!(k_scan, 13, max_out);
            sa!(k_scan, 14, d_ovf);

            let lws32 = 32usize;
            let gws_init = ((n_pass as usize + 31) / 32) * 32;
            let lws256 = 256usize;
            let gws_scan = (n_pass as usize) * 256;
            check_cl((api.clEnqueueNDRangeKernel)(queue, k_init, 1, ptr::null(), &gws_init, &lws32, 0, ptr::null(), ptr::null_mut()), "init")?;
            check_cl((api.clFinish)(queue), "finish init")?;
            check_cl((api.clEnqueueNDRangeKernel)(queue, k_scan, 1, ptr::null(), &gws_scan, &lws256, 0, ptr::null(), ptr::null_mut()), "scan")?;
            check_cl((api.clFinish)(queue), "finish scan")?;
            let mut n_colls = 0u32;
            check_cl((api.clEnqueueReadBuffer)(queue, d_colls_len, CL_TRUE, 0, 4, &mut n_colls as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r clen")?;
            let n_read = n_colls.min(max_out) as usize;
            let mut h_colls = vec![GpuCrtColl::default(); n_read];
            if n_read > 0 {
                check_cl((api.clEnqueueReadBuffer)(queue, d_colls, CL_TRUE, 0, n_read * std::mem::size_of::<GpuCrtColl>(), h_colls.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r colls")?;
            }
            if n_rows <= 3 {
                eprintln!("[DBG {}] n_pass={} n_colls={} colls={:?}", ch.name, n_pass, n_colls, &h_colls[..n_read.min(12)]);
            }

            let tol = if large { 64_000i64 } else { 24_000i64 };
            let mut got_crt_hit = vec![false; n_rows];
            for coll in &h_colls {
                for &ri in &passing_rows {
                    let (ref slug, seed, tx, tz) = rows[ri];
                    if coll.seed != seed {
                        continue;
                    }
                    let dist = (coll.block_x as i64 - tx as i64).abs().max((coll.block_z as i64 - tz as i64).abs());
                    if dist <= tol {
                        let Some(spec) = find_biome(slug) else { continue };
                        let in_ch = if coll.sign_flag != 0 {
                            ch.pos_biomes.iter().any(|b| b.id == spec.id)
                        } else {
                            ch.neg_biomes.iter().any(|b| b.id == spec.id)
                        };
                        if !in_ch {
                            continue;
                        }
                        got_crt_hit[ri] = true;
                        let mut best_c = 0u64;
                        score_crt_collision(*coll, ch, large, |_| false, |bidx, _y, area, _bx, _bz| {
                            if ALL_BIOMES[bidx].id == spec.id && area > best_c {
                                best_c = area;
                            }
                        });
                        let passed_q = diag_notes[ri].iter().any(|s| s.starts_with(ch.name) && s.contains("PASS_Q"));
                        if !passed_q {
                            diag_notes[ri].push(format!("CRT_HIT({}{},sc={:.3},d={},c={:.1}m)", ch.name, if coll.sign_flag != 0 { "+" } else { "-" }, coll.score, dist, best_c as f64 / 1e6));
                            continue;
                        }
                        if discovered_by[ri].as_ref().map_or(true, |prev| best_c > prev.4) {
                            discovered_by[ri] = Some((
                                format!("{}{}", ch.name, if coll.sign_flag != 0 { "+" } else { "-" }),
                                coll.block_x,
                                coll.block_z,
                                dist,
                                best_c,
                            ));
                        }
                    }
                }
            }

            // Loose-ab01 probe (keep hi/lo/sum normal so HI_CAP/LO_CAP/TOP-6 don't overflow!)
            if passing_rows.iter().any(|&ri| !got_crt_hit[ri]) {
                check_cl((api.clEnqueueWriteBuffer)(queue, d_colls_len, CL_TRUE, 0, 4, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w clen2")?;
                check_cl((api.clEnqueueWriteBuffer)(queue, d_ovf, CL_TRUE, 0, 16, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf2")?;
                sa!(k_scan, 7, ch.hi_cut * 0.90);
                sa!(k_scan, 8, ch.lo_cut * 0.90);
                sa!(k_scan, 9, ch.sum_min * 0.90);
                sa!(k_scan, 10, 0.05f32);
                check_cl((api.clEnqueueNDRangeKernel)(queue, k_scan, 1, ptr::null(), &gws_scan, &lws256, 0, ptr::null(), ptr::null_mut()), "scan2")?;
                check_cl((api.clFinish)(queue), "finish scan2")?;
                let mut nc2 = 0u32;
                check_cl((api.clEnqueueReadBuffer)(queue, d_colls_len, CL_TRUE, 0, 4, &mut nc2 as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r clen2")?;
                let nr2 = nc2.min(max_out) as usize;
                let mut hc2 = vec![GpuCrtColl::default(); nr2];
                if nr2 > 0 {
                    check_cl((api.clEnqueueReadBuffer)(queue, d_colls, CL_TRUE, 0, nr2 * std::mem::size_of::<GpuCrtColl>(), hc2.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r colls2")?;
                }
                if n_rows <= 3 {
                    eprintln!("[DBG2 {}] nr2={} colls={:?}", ch.name, nr2, &hc2[..nr2.min(12)]);
                }
                for &ri in &passing_rows {
                    if got_crt_hit[ri] { continue; }
                    let (ref slug, seed, tx, tz) = rows[ri];
                    let Some(spec) = find_biome(slug) else { continue };
                    let mut best_sc = -1.0f32;
                    let mut best_d = i64::MAX;
                    for coll in &hc2 {
                        if coll.seed != seed { continue; }
                        let in_ch = if coll.sign_flag != 0 {
                            ch.pos_biomes.iter().any(|b| b.id == spec.id)
                        } else {
                            ch.neg_biomes.iter().any(|b| b.id == spec.id)
                        };
                        if !in_ch { continue; }
                        let d = (coll.block_x as i64 - tx as i64).abs().max((coll.block_z as i64 - tz as i64).abs());
                        if d <= tol && coll.score > best_sc {
                            best_sc = coll.score;
                            best_d = d;
                        }
                    }
                    if best_sc > 0.0 {
                        diag_notes[ri].push(format!("LOOSE_CRT({}:ab01={:.3}<{:.3},d={})", ch.name, best_sc, ch.ab01_min, best_d));
                    }
                }
            }
            (api.clReleaseKernel)(k_init);
            (api.clReleaseKernel)(k_scan);
            (api.clReleaseProgram)(prog);
        }

        // 2. Run GPU_ORIG (Origin 0,0) + GPU_LAT (1-WG/seed multi-noise 2^19/2^20 lattice) on ALL rows!
        if let Some(lch) = channels.iter().find(|c| c.kind == DualChannelKind::Lattice) {
            let lopts = lattice_build_opts(large);
            let lprog = build_cl_program(&api, ctx, dev, LATTICE_CL, &lopts)?;
            let mk_k = |nm: &str| -> Result<ClKernel, String> {
                let c = CString::new(nm).unwrap();
                let mut ke = 0;
                let k = (api.clCreateKernel)(lprog, c.as_ptr(), &mut ke);
                check_cl(ke, nm)?;
                Ok(k)
            };
            let k_orig = mk_k("scan_origin_seeds")?;
            let k_lat = mk_k("scan_lattice_wg_seeds")?;

            let d_in = (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, all_seeds.len().max(1) * 8, all_seeds.as_ptr() as *mut c_void, &mut err);
            check_cl(err, "d_in")?;
            let d_lhits = mk_b(max_out as usize * std::mem::size_of::<GpuLatticeHit>())?;
            let d_llen = mk_b(4)?;
            let zeros = [0u32; 4];
            check_cl((api.clEnqueueWriteBuffer)(queue, d_llen, CL_TRUE, 0, 4, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w llen")?;
            check_cl((api.clEnqueueWriteBuffer)(queue, d_ovf, CL_TRUE, 0, 16, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;

            let n_u32 = n_rows as u32;
            macro_rules! sa {
                ($k:expr, $i:expr, $v:expr) => {{
                    let val = $v;
                    check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
                }};
            }
            sa!(k_orig, 0, d_in);
            sa!(k_orig, 1, n_u32);
            sa!(k_orig, 2, -1.0f32); // emit all origin scores so misses report exact eval_origin_score!
            sa!(k_orig, 3, d_lhits);
            sa!(k_orig, 4, d_llen);
            sa!(k_orig, 5, max_out);
            sa!(k_orig, 6, d_ovf);

            sa!(k_lat, 0, d_in);
            sa!(k_lat, 1, n_u32);
            sa!(k_lat, 2, -2.0f32); // emit all lattice bucket winners so misses report exact lattice score!
            sa!(k_lat, 3, d_lhits);
            sa!(k_lat, 4, d_llen);
            sa!(k_lat, 5, max_out);
            sa!(k_lat, 6, d_ovf);

            let lws128 = 128usize;
            let gws_orig = ((n_rows + 127) / 128) * 128;
            let lws256 = 256usize;
            let gws_lat = n_rows * 256;
            check_cl((api.clEnqueueNDRangeKernel)(queue, k_orig, 1, ptr::null(), &gws_orig, &lws128, 0, ptr::null(), ptr::null_mut()), "orig")?;
            check_cl((api.clEnqueueNDRangeKernel)(queue, k_lat, 1, ptr::null(), &gws_lat, &lws256, 0, ptr::null(), ptr::null_mut()), "lat")?;
            let mut n_lh = 0u32;
            check_cl((api.clEnqueueReadBuffer)(queue, d_llen, CL_TRUE, 0, 4, &mut n_lh as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r llen")?;
            let n_read = n_lh.min(max_out) as usize;
            let mut h_lh = vec![GpuLatticeHit::default(); n_read];
            if n_read > 0 {
                check_cl((api.clEnqueueReadBuffer)(queue, d_lhits, CL_TRUE, 0, n_read * std::mem::size_of::<GpuLatticeHit>(), h_lh.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r lhits")?;
            }
            let tol = if large { 32_000i64 } else { 12_000i64 };
            for lh in &h_lh {
                for (ri, (slug, seed, tx, tz)) in rows.iter().enumerate() {
                    if lh.seed != *seed { continue; }
                    let is_orig = lh.kind < 3;
                    let dist = (lh.block_x as i64 - *tx as i64).abs().max((lh.block_z as i64 - *tz as i64).abs());
                    if is_orig && dist <= tol && lh.score < lch.hi_cut {
                        // Compute exact 2-oct (T, C, H, E) at (0,0) for diagnostic clarity
                        let eval2 = |nk: NoiseKind| -> f64 {
                            let (fa, fb) = crate::multi_crt::seed_to_noise_forks(*seed, nk, large);
                            let spa = nk.build_specs(large, false);
                            let spb = nk.build_specs(large, true);
                            let mut s = 0.0f64;
                            for i in 0..2 {
                                let na = crate::noise::ImprovedNoise::init(crate::rng::Xrsr::from_fork(fa, spa[i].hash));
                                let nb = crate::noise::ImprovedNoise::init(crate::rng::Xrsr::from_fork(fb, spb[i].hash));
                                s += na.sample_y0_f64(0.0, 0.0) * spa[i].value_factor + nb.sample_y0_f64(0.0, 0.0) * spb[i].value_factor;
                            }
                            s
                        };
                        diag_notes[ri].push(format!(
                            "ORIG:sc={:.3}<{:.2}(bkt={}) T={:+.2} C={:+.2} H={:+.2} E={:+.2}",
                            lh.score, lch.hi_cut, lh.kind,
                            eval2(NoiseKind::Temperature), eval2(NoiseKind::Continentalness),
                            eval2(NoiseKind::Humidity), eval2(NoiseKind::Erosion)
                        ));
                        continue;
                    }
                    if !is_orig {
                        let b = (lh.kind.saturating_sub(3)).min(2) as usize;
                        let b_cut = [lch.lo_cut - 0.70, lch.lo_cut - 0.25, lch.lo_cut - 0.75][b];
                        if dist <= tol && lh.score < b_cut {
                            diag_notes[ri].push(format!("LAT:sc={:.3}<{:.2}(bkt={})", lh.score, b_cut, b));
                            continue;
                        }
                        if lh.score < b_cut {
                            continue;
                        }
                    }
                    if dist <= tol {
                        let Some(spec) = find_biome(slug) else { continue };
                        let y = spec.record_y(large, is_orig);
                        let sp = BiomeSpec { sample_y: y, ..*spec };
                        let nearby = !(is_orig && *tx == 0 && *tz == 0);
                        let (area, _, _) = connectivity::local(*seed, large, &sp, lh.block_x, lh.block_z, spec.wr_target(large, is_orig), nearby);
                        if discovered_by[ri].is_none() || area > discovered_by[ri].as_ref().unwrap().4 {
                            discovered_by[ri] = Some((
                                if is_orig { "GPU_ORIG".to_string() } else { "GPU_LAT".to_string() },
                                lh.block_x,
                                lh.block_z,
                                dist,
                                area,
                            ));
                        }
                    }
                }
            }
            (api.clReleaseMemObject)(d_in);
            (api.clReleaseMemObject)(d_lhits);
            (api.clReleaseMemObject)(d_llen);
            (api.clReleaseKernel)(k_orig);
            (api.clReleaseKernel)(k_lat);
            (api.clReleaseProgram)(lprog);
        }

        let mut ok_cnt = 0usize;
        let mut crtq_cnt = 0usize;
        println!(
            "{:<26} {:<20} {:>11} {:>11} | {:<10} {:>8} {:>10}",
            "BIOME", "SEED", "TARGET_X", "TARGET_Z", "CHANNEL", "DIST", "COARSE"
        );
        println!("{}", "-".repeat(106));
        for (ri, (slug, seed, tx, tz)) in rows.iter().enumerate() {
            match &discovered_by[ri] {
                Some((ch_nm, gx, gz, dist, coarse)) if *coarse > 0 => {
                    ok_cnt += 1;
                    println!(
                        "{:<26} {:<20} {:>11} {:>11} | {:<10} {:>8} {:>9.2}m  [PASS ({},{})]",
                        slug, *seed as i64, tx, tz, ch_nm, dist, *coarse as f64 / 1e6, gx, gz
                    );
                }
                Some((ch_nm, gx, gz, dist, _)) => {
                    println!(
                        "{:<26} {:<20} {:>11} {:>11} | {:<10} {:>8} {:>10}  [HIT-0 ({},{})]",
                        slug, *seed as i64, tx, tz, ch_nm, dist, "0", gx, gz
                    );
                }
                None => {
                    let has_crt_hit = diag_notes[ri].iter().any(|s| s.starts_with("CRT_HIT("));
                    if has_crt_hit {
                        crtq_cnt += 1;
                        println!(
                            "{:<26} {:<20} {:>11} {:>11} | {:<10} {:>8} {:>10}  [CRT-Q] {}",
                            slug, *seed as i64, tx, tz, "-", "-", "-", diag_notes[ri].join(" | ")
                        );
                    } else {
                        println!(
                            "{:<26} {:<20} {:>11} {:>11} | {:<10} {:>8} {:>10}  [MISS] {}",
                            slug, *seed as i64, tx, tz, "-", "-", "-", diag_notes[ri].join(" | ")
                        );
                    }
                }
            }
        }
        println!("{}", "-".repeat(106));
        if crtq_cnt > 0 {
            println!(
                "GPU END-TO-END DISCOVERABILITY: {}/{} ({:.1}%) strict | {}/{} ({:.1}%) incl. CRT-Q (passes scan_crt at looser q)",
                ok_cnt, n_rows, 100.0 * ok_cnt as f64 / n_rows.max(1) as f64,
                ok_cnt + crtq_cnt, n_rows, 100.0 * (ok_cnt + crtq_cnt) as f64 / n_rows.max(1) as f64
            );
        } else {
            println!("GPU END-TO-END DISCOVERABILITY: {}/{} ({:.1}%)", ok_cnt, n_rows, 100.0 * ok_cnt as f64 / n_rows.max(1) as f64);
        }

        for m in [d_seeds, d_seeds_len, d_oct0a, d_oct0b, d_oct1a, d_oct1b, d_colls, d_colls_len, d_ovf] {
            (api.clReleaseMemObject)(m);
        }
        (api.clReleaseCommandQueue)(queue);
        (api.clReleaseContext)(ctx);
    }
    Ok(())
}

/// Benchmarks ALL 7 unified GPU channels live on GPU 0 (raw B/s, crunchy, GPU CRT collisions, best verified exact area)!
pub fn bench_dual_channels(large: bool, secs_per_ch: f64) -> Result<(), String> {
    init_mc_lut();
    let channels = build_dual_channels(None, large);
    unsafe {
        let api = ClApi::load()?;
        let mut nplat = 0u32;
        check_cl((api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat), "clGetPlatformIDs")?;
        let mut plats = vec![ptr::null_mut(); nplat as usize];
        check_cl((api.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), ptr::null_mut()), "clGetPlatformIDs")?;
        let mut dev: ClDeviceId = ptr::null_mut();
        for plat in plats {
            let mut ndev = 0u32;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut ndev) == CL_SUCCESS && ndev > 0 {
                check_cl((api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 1, &mut dev, ptr::null_mut()), "clGetDeviceIDs")?;
                break;
            }
        }
        if dev.is_null() {
            return Err("No OpenCL GPU found".into());
        }
        let mut err = 0;
        let ctx = (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
        check_cl(err, "clCreateContext")?;
        let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut err);
        check_cl(err, "clCreateCommandQueue")?;

        let max_crunchy: u32 = 1 << 17;
        let max_colls: u32 = 1 << 16;
        let mk_b = |bytes: usize| -> Result<ClMem, String> {
            let mut be = 0;
            let m = (api.clCreateBuffer)(ctx, CL_MEM_READ_WRITE, bytes, ptr::null_mut(), &mut be);
            check_cl(be, "clCreateBuffer")?;
            Ok(m)
        };
        let d_seeds = mk_b(max_crunchy as usize * 8)?;
        let d_seeds_len = mk_b(4)?;
        let d_oct0a = mk_b(max_crunchy as usize * 272)?;
        let d_oct0b = mk_b(max_crunchy as usize * 272)?;
        let d_oct1a = mk_b(max_crunchy as usize * 272)?;
        let d_oct1b = mk_b(max_crunchy as usize * 272)?;
        let d_colls = mk_b(max_colls as usize * std::mem::size_of::<GpuCrtColl>())?;
        let d_colls_len = mk_b(4)?;
        let d_ovf = mk_b(16)?;
        let mut h_colls = vec![GpuCrtColl::default(); max_colls as usize];

        println!(
            "{:<10} | {:>10} | {:>10} | {:>10} | {:>24} | {}",
            "CHANNEL", "RAW_RATE", "CRUNCHY/S", "COLLS/S", "BEST_EXACT", "STATUS"
        );
        println!("{}", "-".repeat(96));

        for ch in &channels {
            if ch.kind == DualChannelKind::Lattice {
                let lopts = lattice_build_opts(large);
                let lprog = build_cl_program(&api, ctx, dev, LATTICE_CL, &lopts)?;
                let mk_k = |nm: &str| -> Result<ClKernel, String> {
                    let c = CString::new(nm).unwrap();
                    let mut ke = 0;
                    let k = (api.clCreateKernel)(lprog, c.as_ptr(), &mut ke);
                    check_cl(ke, nm)?;
                    Ok(k)
                };
                let k_orig = mk_k("scan_origin_gpu")?;
                let k_lat = mk_k("scan_lattice_wg_gpu")?;
                let d_lhits = mk_b(max_colls as usize * std::mem::size_of::<GpuLatticeHit>())?;
                let mut h_lhits = vec![GpuLatticeHit::default(); max_colls as usize];
                let scout_orig = connectivity::Scout::new(&ch.pos_indices, large, true);
                let scout_lat = connectivity::Scout::new(&ch.pos_indices, large, false);
                let zeros = [0u32; 4];

                // 1. Bench GPU_ORIG (4 seeds/thread + in-SMEM 3-bucket WG reduction!)
                let batch_o = 1u32 << 22;
                let (mut tot_raw, mut tot_hits) = (0u64, 0u64);
                let mut sample_orig: Vec<GpuLatticeHit> = Vec::new();
                let mut ovf_o = 0u32;
                let t0 = Instant::now();
                let mut cur_s = 12345u64 ^ XRSR_SILVER_RATIO;
                while t0.elapsed().as_secs_f64() < secs_per_ch {
                    check_cl((api.clEnqueueWriteBuffer)(queue, d_colls_len, 0, 0, 4, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w llen")?;
                    check_cl((api.clEnqueueWriteBuffer)(queue, d_ovf, 0, 0, 16, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;
                    macro_rules! sa {
                        ($k:expr, $i:expr, $v:expr) => {{
                            let val = $v;
                            check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
                        }};
                    }
                    sa!(k_orig, 0, cur_s);
                    sa!(k_orig, 1, batch_o);
                    sa!(k_orig, 2, ch.hi_cut);
                    sa!(k_orig, 3, d_lhits);
                    sa!(k_orig, 4, d_colls_len);
                    sa!(k_orig, 5, max_colls);
                    sa!(k_orig, 6, d_ovf);
                    let lws = 128usize;
                    let gws = (batch_o as usize) / 4;
                    check_cl((api.clEnqueueNDRangeKernel)(queue, k_orig, 1, ptr::null(), &gws, &lws, 0, ptr::null(), ptr::null_mut()), "orig")?;
                    let mut nh = 0u32;
                    let mut ovf = [0u32; 4];
                    check_cl((api.clEnqueueReadBuffer)(queue, d_ovf, 0, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r ovf")?;
                    check_cl((api.clEnqueueReadBuffer)(queue, d_colls_len, CL_TRUE, 0, 4, &mut nh as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r nh")?;
                    ovf_o |= ovf[0];
                    let nr = nh.min(max_colls) as usize;
                    if nr > 0 && sample_orig.is_empty() {
                        check_cl((api.clEnqueueReadBuffer)(queue, d_lhits, CL_TRUE, 0, nr * std::mem::size_of::<GpuLatticeHit>(), h_lhits.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r lhits")?;
                        h_lhits[..nr].sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                        sample_orig.extend_from_slice(&h_lhits[..nr.min(32)]);
                    }
                    tot_raw += batch_o as u64;
                    tot_hits += nr as u64;
                    cur_s = cur_s.wrapping_add((batch_o as u64).wrapping_mul(XRSR_GOLDEN_RATIO));
                }
                let dt = t0.elapsed().as_secs_f64();
                let mut best_o_str = "-".to_string();
                let mut best_o_cand: Option<(usize, i32, u64, u64, i32, i32)> = None;
                for h in &sample_orig {
                    scout_orig.site(h.seed, large, h.block_x, h.block_z, true, true, Some(100_000), |_| false, |bidx, y, area, bx, bz| {
                        if best_o_cand.map_or(true, |p| area > p.2) {
                            best_o_cand = Some((bidx, y, area, h.seed, bx, bz));
                        }
                    });
                }
                if let Some((bidx, y, _, seed, bx, bz)) = best_o_cand {
                    let sp = &ALL_BIOMES[bidx];
                    if let Some((ex, capped)) = measure_exact_capped(seed, large, DIM_OVERWORLD, sp.id, y, bx, bz, 10_000_000, true) {
                        best_o_str = format!("{:.2}m{} ({})", ex.area_blocks as f64 / 1e6, if capped { "+" } else { "" }, sp.slug);
                    }
                }
                println!(
                    "{:<10} | {:>7.2}M/s | {:>10} | {:>8.0}/s | {:<24} | {} (0-q, {:.2}% pass)",
                    "GPU_ORIG", (tot_raw as f64 / dt) / 1e6, "-", tot_hits as f64 / dt, best_o_str,
                    if ovf_o != 0 { format!("OVF={:#x}", ovf_o) } else { "PASS".to_string() },
                    100.0 * tot_hits as f64 / tot_raw.max(1) as f64
                );

                // 2. Bench GPU_LAT
                let batch_l = 1u32 << 13; // 8192 seeds/launch (1 WG/seed)
                let (mut tot_raw, mut tot_hits) = (0u64, 0u64);
                let mut sample_lat: Vec<GpuLatticeHit> = Vec::new();
                let mut ovf_l = 0u32;
                let t0 = Instant::now();
                let mut cur_s = 99999u64 ^ XRSR_SILVER_RATIO;
                while t0.elapsed().as_secs_f64() < secs_per_ch {
                    check_cl((api.clEnqueueWriteBuffer)(queue, d_colls_len, 0, 0, 4, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w llen")?;
                    check_cl((api.clEnqueueWriteBuffer)(queue, d_ovf, 0, 0, 16, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;
                    macro_rules! sa {
                        ($k:expr, $i:expr, $v:expr) => {{
                            let val = $v;
                            check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
                        }};
                    }
                    sa!(k_lat, 0, cur_s);
                    sa!(k_lat, 1, batch_l);
                    sa!(k_lat, 2, ch.lo_cut);
                    sa!(k_lat, 3, d_lhits);
                    sa!(k_lat, 4, d_colls_len);
                    sa!(k_lat, 5, max_colls);
                    sa!(k_lat, 6, d_ovf);
                    let lws = 256usize;
                    let gws = 1024usize * 256;
                    check_cl((api.clEnqueueNDRangeKernel)(queue, k_lat, 1, ptr::null(), &gws, &lws, 0, ptr::null(), ptr::null_mut()), "lat")?;
                    let mut nh = 0u32;
                    let mut ovf = [0u32; 4];
                    check_cl((api.clEnqueueReadBuffer)(queue, d_ovf, 0, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r ovf")?;
                    check_cl((api.clEnqueueReadBuffer)(queue, d_colls_len, CL_TRUE, 0, 4, &mut nh as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r nh")?;
                    ovf_l |= ovf[0];
                    let nr = nh.min(max_colls) as usize;
                    if nr > 0 && sample_lat.is_empty() {
                        check_cl((api.clEnqueueReadBuffer)(queue, d_lhits, CL_TRUE, 0, nr * std::mem::size_of::<GpuLatticeHit>(), h_lhits.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r lhits")?;
                        h_lhits[..nr].sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                        sample_lat.extend_from_slice(&h_lhits[..nr.min(32)]);
                    }
                    tot_raw += batch_l as u64;
                    tot_hits += nr as u64;
                    cur_s = cur_s.wrapping_add((batch_l as u64).wrapping_mul(XRSR_GOLDEN_RATIO));
                }
                let dt = t0.elapsed().as_secs_f64();
                let mut best_l_str = "-".to_string();
                let mut best_l_cand: Option<(usize, i32, u64, u64, i32, i32)> = None;
                for h in &sample_lat {
                    scout_lat.site(h.seed, large, h.block_x, h.block_z, false, true, Some(100_000), |_| false, |bidx, y, area, bx, bz| {
                        if best_l_cand.map_or(true, |p| area > p.2) {
                            best_l_cand = Some((bidx, y, area, h.seed, bx, bz));
                        }
                    });
                }
                if let Some((bidx, y, _, seed, bx, bz)) = best_l_cand {
                    let sp = &ALL_BIOMES[bidx];
                    if let Some((ex, capped)) = measure_exact_capped(seed, large, DIM_OVERWORLD, sp.id, y, bx, bz, 10_000_000, true) {
                        best_l_str = format!("{:.2}m{} ({})", ex.area_blocks as f64 / 1e6, if capped { "+" } else { "" }, sp.slug);
                    }
                }
                let sites_per_seed = if large { 3249.0 } else { 12769.0 };
                println!(
                    "{:<10} | {:>7.2}M/s | {:>10} | {:>8.0}/s | {:<24} | {} (0-q, {:.1}B sites/s)",
                    "GPU_LAT", (tot_raw as f64 / dt) / 1e6, "-", tot_hits as f64 / dt, best_l_str,
                    if ovf_l != 0 { format!("OVF={:#x}", ovf_l) } else { "PASS".to_string() },
                    (tot_raw as f64 * sites_per_seed / dt) / 1e9
                );

                (api.clReleaseMemObject)(d_lhits);
                (api.clReleaseKernel)(k_orig);
                (api.clReleaseKernel)(k_lat);
                (api.clReleaseProgram)(lprog);
                continue;
            }

            let opts = dual_crt_build_opts(ch, large, false);
            let prog = build_cl_program(&api, ctx, dev, CRT_DUAL_CL, &opts)?;
            let mk_k = |nm: &str| -> Result<ClKernel, String> {
                let c = CString::new(nm).unwrap();
                let mut ke = 0;
                let k = (api.clCreateKernel)(prog, c.as_ptr(), &mut ke);
                check_cl(ke, nm)?;
                Ok(k)
            };
            let k_filter = mk_k("filter_q1_dual")?;
            let k_init = mk_k("init_0ab_dual")?;
            let k_scan = mk_k("scan_crt_0ab_dual")?;

            let first = ch.gate_noise.first_octave(large);
            let off1 = ch.gate_noise.active_octaves()[1].0 as i32;
            let h0s = step_fork_state(HASH_OCTAVE[(first + 12) as usize]);
            let h1s = step_fork_state(HASH_OCTAVE[(first + off1 + 12) as usize]);
            let lut = build_dual_stage0_lut(ch.gate_noise, ch.flat_w, ch.q_max, large);
            let mut lut_err = 0;
            let d_lut = (api.clCreateBuffer)(
                ctx,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                lut.len() * 4,
                lut.as_ptr() as *mut c_void,
                &mut lut_err,
            );
            check_cl(lut_err, "d_lut")?;

            let batch_raw: u64 = 1u64 << 28;

            macro_rules! sa {
                ($k:expr, $i:expr, $v:expr) => {{
                    let val = $v;
                    check_cl((api.clSetKernelArg)($k, $i, std::mem::size_of_val(&val), &val as *const _ as *const c_void), stringify!($k))?;
                }};
            }
            sa!(k_filter, 1, ch.q_max);
            sa!(k_filter, 2, d_seeds);
            sa!(k_filter, 3, d_seeds_len);
            sa!(k_filter, 4, max_crunchy);
            sa!(k_filter, 5, h0s.lo);
            sa!(k_filter, 6, h0s.hi);
            sa!(k_filter, 7, h1s.lo);
            sa!(k_filter, 8, h1s.hi);
            sa!(k_filter, 9, d_lut);
            sa!(k_filter, 10, XRSR_MIX1);
            sa!(k_filter, 11, XRSR_MIX2);
            sa!(k_filter, 12, d_ovf);

            sa!(k_init, 0, d_seeds);
            sa!(k_init, 1, d_seeds_len);
            sa!(k_init, 2, max_crunchy);
            sa!(k_init, 3, d_oct0a);
            sa!(k_init, 4, d_oct0b);
            sa!(k_init, 5, d_oct1a);
            sa!(k_init, 6, d_oct1b);

            sa!(k_scan, 0, d_seeds);
            sa!(k_scan, 1, d_seeds_len);
            sa!(k_scan, 2, max_crunchy);
            sa!(k_scan, 3, d_oct0a);
            sa!(k_scan, 4, d_oct0b);
            sa!(k_scan, 5, d_oct1a);
            sa!(k_scan, 6, d_oct1b);
            sa!(k_scan, 7, ch.hi_cut);
            sa!(k_scan, 8, ch.lo_cut);
            sa!(k_scan, 9, ch.sum_min);
            sa!(k_scan, 10, ch.ab01_min);
            sa!(k_scan, 11, d_colls);
            sa!(k_scan, 12, d_colls_len);
            sa!(k_scan, 13, max_colls);
            sa!(k_scan, 14, d_ovf);

            let (mut tot_raw, mut tot_cr, mut tot_colls) = (0u64, 0u64, 0u64);
            let mut best_coll: Option<GpuCrtColl> = None;
            let mut ovf_any = 0u32;
            let mut cur_s = 77777u64 ^ XRSR_SILVER_RATIO;
            let zeros = [0u32; 4];
            let lws256 = 256usize;
            let lws32 = 32usize;
            let filter_gws = ((batch_raw / 64) as usize).max(256);
            let init_gws = max_crunchy as usize;
            let scan_gws = 1024usize * 256;
            let t0 = Instant::now();

            while t0.elapsed().as_secs_f64() < secs_per_ch {
                check_cl((api.clEnqueueWriteBuffer)(queue, d_seeds_len, 0, 0, 4, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w sl")?;
                check_cl((api.clEnqueueWriteBuffer)(queue, d_colls_len, 0, 0, 4, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w cl")?;
                check_cl((api.clEnqueueWriteBuffer)(queue, d_ovf, 0, 0, 16, zeros.as_ptr() as *const c_void, 0, ptr::null(), ptr::null_mut()), "w ovf")?;
                sa!(k_filter, 0, cur_s);
                check_cl((api.clEnqueueNDRangeKernel)(queue, k_filter, 1, ptr::null(), &filter_gws, &lws256, 0, ptr::null(), ptr::null_mut()), "filter")?;
                check_cl((api.clEnqueueNDRangeKernel)(queue, k_init, 1, ptr::null(), &init_gws, &lws32, 0, ptr::null(), ptr::null_mut()), "init")?;
                check_cl((api.clEnqueueNDRangeKernel)(queue, k_scan, 1, ptr::null(), &scan_gws, &lws256, 0, ptr::null(), ptr::null_mut()), "scan")?;
                let (mut n_cr, mut n_c) = (0u32, 0u32);
                let mut ovf = [0u32; 4];
                check_cl((api.clEnqueueReadBuffer)(queue, d_seeds_len, 0, 0, 4, &mut n_cr as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r cr")?;
                check_cl((api.clEnqueueReadBuffer)(queue, d_ovf, 0, 0, 16, ovf.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r ovf")?;
                check_cl((api.clEnqueueReadBuffer)(queue, d_colls_len, CL_TRUE, 0, 4, &mut n_c as *mut u32 as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r cl")?;
                ovf_any |= ovf[0] | ovf[1] | ovf[2];
                let nr = n_c.min(max_colls) as usize;
                if nr > 0 && best_coll.is_none() {
                    check_cl((api.clEnqueueReadBuffer)(queue, d_colls, CL_TRUE, 0, nr * std::mem::size_of::<GpuCrtColl>(), h_colls.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut()), "r colls")?;
                    best_coll = h_colls[..nr].iter().copied().max_by(|a, b| a.score.total_cmp(&b.score));
                }
                tot_raw += batch_raw;
                tot_cr += n_cr.min(max_crunchy) as u64;
                tot_colls += nr as u64;
                cur_s = cur_s.wrapping_add(batch_raw.wrapping_mul(XRSR_GOLDEN_RATIO));
            }
            let dt = t0.elapsed().as_secs_f64();

            let mut best_exact_str = "-".to_string();
            if let Some(bc) = best_coll {
                let mut top_cand: Option<(usize, i32, u64, i32, i32)> = None;
                score_crt_collision(bc, ch, large, |_| false, |bidx, y, area, bx, bz| {
                    if top_cand.map_or(true, |p| area > p.2) {
                        top_cand = Some((bidx, y, area, bx, bz));
                    }
                });
                if let Some((bidx, y, _ca, bx, bz)) = top_cand {
                    let sp = &ALL_BIOMES[bidx];
                    if let Some((ex, capped)) = measure_exact_capped(bc.seed, large, DIM_OVERWORLD, sp.id, y, bx, bz, 10_000_000, true) {
                        best_exact_str = format!("{:.2}m{} ({})", ex.area_blocks as f64 / 1e6, if capped { "+" } else { "" }, sp.slug);
                    }
                }
            }
            println!(
                "{:<10} | {:>7.2}B/s | {:>7.2}M/s | {:>8.0}/s | {:<24} | {}",
                ch.name,
                (tot_raw as f64 / dt) / 1e9,
                (tot_cr as f64 / dt) / 1e6,
                tot_colls as f64 / dt,
                best_exact_str,
                if ovf_any != 0 { format!("OVF={:#x}", ovf_any) } else { "PASS".to_string() }
            );
            (api.clReleaseMemObject)(d_lut);
            (api.clReleaseKernel)(k_filter);
            (api.clReleaseKernel)(k_init);
            (api.clReleaseKernel)(k_scan);
            (api.clReleaseProgram)(prog);
        }

        for m in [d_seeds, d_seeds_len, d_oct0a, d_oct0b, d_oct1a, d_oct1b, d_colls, d_colls_len, d_ovf] {
            (api.clReleaseMemObject)(m);
        }
        (api.clReleaseCommandQueue)(queue);
        (api.clReleaseContext)(ctx);
    }
    Ok(())
}
