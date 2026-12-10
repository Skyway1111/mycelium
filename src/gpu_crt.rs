//! Unified GPU channels: dual-sign I2+I4 CRT (`C/T/E/H/W_EXT`, `W_FLAT`), fused Stage-0
//! (`ALL_EXT`, `ORIG_TURBO`) and zero-q Origin/Lattice (`LATTICE`, `ORIG_EXACT`).
//!
//! This module owns the channel catalog, OpenCL build options, per-slot kernel binding and
//! launch geometry ([`Slot`]), CPU scoring of GPU collisions, and the seed-list tools
//! (`proof`, `verify-records [--probe|--sniper]`) that drive the exact production kernels.

use std::collections::HashMap;
use std::time::Instant;

use crate::biomes::{find_biome, BiomeSpec, GateMode, NoiseKind, ALL_BIOMES};
use crate::cl::{self, Buffer, Context, Kernel, Program, Queue};
use crate::connectivity;
use crate::engine_control::ChannelTuning;
use crate::mc_verify::{coarse_area, coarse_multi, init_mc_lut, measure_exact_capped, DIM_OVERWORLD};
use crate::noise::ImprovedNoise;
use crate::rng::{
    build_stage0_lut_n, estimate_stage0_pass_rate, octave_yo_mod1_direct, step_fork_state, Xrsr,
    HASH_OCTAVE, XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO,
};
use crate::sniper::SniperClimate;

pub const CRT_DUAL_CL: &str = include_str!("crt_dual.cl");
pub const LATTICE_CL: &str = include_str!("lattice.cl");
pub const FUSED5_CL: &str = include_str!("fused5.cl");

/// Per-slot capacity of Stage-0 survivors and of GPU outputs (collisions / lattice hits).
pub const MAX_CRUNCHY: u32 = 1 << 17;
pub const MAX_OUT: u32 = 1 << 16;
const SCAN_GWS: usize = 1024 * 256;

/// Device image of one `ImprovedNoise` octave (`uchar p[256]` + 4 floats).
type Oct = [u8; 272];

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
    pub kind: u32, // < 3: origin (0,0) bucket, >= 3: lattice site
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
    OriginTurbo,
    OriginExact,
}

#[derive(Clone, Debug)]
pub struct DualChannelSpec {
    pub kind: DualChannelKind,
    pub name: &'static str,
    pub gate_noise: NoiseKind,
    pub scan_noise: NoiseKind,
    pub flat_w: bool,
    pub only_pos: bool,
    pub only_neg: bool,
    pub q_max: f32,
    pub q_w0: f32,
    pub q_w1: f32,
    pub hi_cut: f32,
    pub lo_cut: f32,
    pub sum_min: f32,
    pub ab01_min: f32,
    pub ab_cut: f32,
    pub top_k: u32,
    pub sniper_climate: Option<SniperClimate>,
    pub pos_biomes: Vec<&'static BiomeSpec>,
    pub pos_indices: Vec<usize>,
    pub neg_biomes: Vec<&'static BiomeSpec>,
    pub neg_indices: Vec<usize>,
}

/// `scan_crt_0ab_dual` basin cuts (kernel args 7..=10).
#[derive(Clone, Copy)]
pub struct Cuts {
    pub hi: f32,
    pub lo: f32,
    pub sum: f32,
    pub ab01: f32,
}

impl DualChannelSpec {
    /// A channel that is not a CRT scan (fused Stage-0 or origin) covering `indices`.
    pub fn synthetic(kind: DualChannelKind, name: &'static str, indices: Vec<usize>, hi_cut: f32, sniper_climate: Option<SniperClimate>) -> Self {
        Self {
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
            pos_biomes: indices.iter().map(|&i| &ALL_BIOMES[i]).collect(),
            pos_indices: indices,
            neg_biomes: Vec::new(),
            neg_indices: Vec::new(),
        }
    }

    pub fn all_indices(&self) -> Vec<usize> {
        let mut v = [self.pos_indices.as_slice(), &self.neg_indices].concat();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Whether biome `id` is hunted on the side `sign_flag` (1 = `+`, 0 = `-`).
    pub fn sign_has(&self, sign_flag: u32, id: i32) -> bool {
        let side = if sign_flag != 0 { &self.pos_biomes } else { &self.neg_biomes };
        side.iter().any(|b| b.id == id)
    }

    pub fn has_biome(&self, id: i32) -> bool {
        self.sign_has(1, id) || self.sign_has(0, id)
    }

    pub fn cuts(&self) -> Cuts {
        Cuts { hi: self.hi_cut, lo: self.lo_cut, sum: self.sum_min, ab01: self.ab01_min }
    }

    pub fn sign_tag(&self) -> &'static str {
        if self.only_pos { "+" } else if self.only_neg { "-" } else { "±" }
    }
}

fn resolve_slugs(slugs: &[&str], focus: Option<&[String]>) -> (Vec<&'static BiomeSpec>, Vec<usize>) {
    slugs
        .iter()
        .filter(|&&sl| focus.map_or(true, |f| f.iter().any(|q| find_biome(q).map_or(false, |b| b.slug == sl))))
        .filter_map(|&sl| ALL_BIOMES.iter().position(|b| b.slug == sl))
        .map(|i| (&ALL_BIOMES[i], i))
        .unzip()
}

/// The CRT channels (plus `LATTICE`) covering `focus` (all Overworld biomes when `None`).
pub fn build_dual_channels(focus: Option<&[String]>, large: bool) -> Vec<DualChannelSpec> {
    struct Def {
        kind: DualChannelKind,
        name: &'static str,
        gate: NoiseKind,
        scan: NoiseKind,
        flat_w: bool,
        hi: f32,
        lo: f32,
        sum: f32,
        ab_cut: f32,
        /// Correlation-calibrated `(q_max, ab01_min)` for (Small, Large) Biomes, recall-checked
        /// with `verify-records` and `scripts/verify_spreadsheet.py`.
        sb: (f32, f32),
        lb: (f32, f32),
        pos: &'static [&'static str],
        neg: &'static [&'static str],
    }
    use DualChannelKind::*;
    use NoiseKind::*;
    const DEFS: &[Def] = &[
        Def { kind: CExt, name: "C_EXT", gate: Continentalness, scan: Continentalness, flat_w: false, hi: 0.250, lo: 0.195, sum: 0.490, ab_cut: 0.32,
              sb: (0.00032, 0.573), lb: (0.00048, 0.540),
              pos: &["dripstone_caves"],
              neg: &["mushroom_fields", "deep_ocean", "deep_lukewarm_ocean", "deep_cold_ocean", "deep_frozen_ocean"] },
        Def { kind: TExt, name: "T_EXT", gate: Temperature, scan: Temperature, flat_w: false, hi: 0.250, lo: 0.195, sum: 0.495, ab_cut: 0.35,
              sb: (0.00010, 0.668), lb: (0.00100, 0.615),
              pos: &["desert", "warm_ocean", "badlands", "wooded_badlands", "eroded_badlands"],
              neg: &["frozen_ocean", "snowy_taiga", "snowy_plains", "ice_spikes", "snowy_beach", "snowy_slopes"] },
        Def { kind: EExt, name: "E_EXT", gate: Erosion, scan: Erosion, flat_w: false, hi: 0.245, lo: 0.190, sum: 0.480, ab_cut: 0.30,
              sb: (0.00032, 0.553), lb: (0.00045, 0.520),
              pos: &["swamp", "mangrove_swamp", "windswept_savanna", "windswept_hills", "windswept_forest", "windswept_gravelly_hills"],
              neg: &["deep_dark", "grove", "snowy_slopes", "cherry_grove", "meadow", "savanna_plateau", "frozen_peaks", "jagged_peaks", "stony_peaks", "stony_shore"] },
        Def { kind: HExt, name: "H_EXT", gate: Humidity, scan: Humidity, flat_w: false, hi: 0.245, lo: 0.190, sum: 0.480, ab_cut: 0.22,
              sb: (0.00050, 0.460), lb: (0.00030, 0.445),
              pos: &["lush_caves", "dark_forest", "bamboo_jungle", "old_growth_pine_taiga", "old_growth_spruce_taiga", "pale_garden"],
              neg: &["dappled_forest", "flower_forest", "sunflower_plains"] },
        Def { kind: WExt, name: "W_EXT", gate: Weirdness, scan: Weirdness, flat_w: false, hi: 0.240, lo: 0.185, sum: 0.465, ab_cut: 0.30,
              sb: (0.00045, 0.645), lb: (0.00048, 0.620),
              pos: &["cherry_grove", "frozen_peaks", "windswept_savanna", "meadow", "stony_peaks", "windswept_hills", "windswept_forest", "windswept_gravelly_hills", "savanna_plateau", "pale_garden"],
              neg: &["sulfur_caves", "jagged_peaks", "meadow", "stony_peaks", "windswept_hills", "windswept_forest", "windswept_gravelly_hills", "savanna_plateau", "pale_garden"] },
        // Flat-zero Weirdness sheet (rivers) located by a C+ continent scan.
        Def { kind: WFlat, name: "W_FLAT", gate: Weirdness, scan: Continentalness, flat_w: true, hi: 0.185, lo: 0.120, sum: 0.365, ab_cut: 0.15,
              sb: (0.00400, 0.700), lb: (0.0068, 0.680),
              pos: &["river", "frozen_river"], neg: &[] },
    ];

    let mut out = Vec::with_capacity(DEFS.len() + 1);
    for d in DEFS {
        let (pos_biomes, pos_indices) = resolve_slugs(d.pos, focus);
        let (neg_biomes, neg_indices) = resolve_slugs(d.neg, focus);
        if pos_biomes.is_empty() && neg_biomes.is_empty() {
            continue;
        }
        let (q_max, ab01_min) = if large { d.lb } else { d.sb };
        let only_pos = d.flat_w || neg_biomes.is_empty();
        let only_neg = !only_pos && pos_biomes.is_empty();
        let (q_w0, q_w1) = if d.flat_w { (1.0, 1.0) } else { (0.75, 0.25) };
        let mut slugs: Vec<&str> = pos_biomes.iter().chain(&neg_biomes).map(|b| b.slug).collect();
        slugs.dedup();
        let sniper_climate = (slugs.len() == 1).then(|| crate::sniper::biome_climate(slugs[0]));
        out.push(DualChannelSpec {
            kind: d.kind,
            name: d.name,
            gate_noise: d.gate,
            scan_noise: d.scan,
            flat_w: d.flat_w,
            only_pos,
            only_neg,
            q_max,
            q_w0,
            q_w1,
            hi_cut: d.hi,
            lo_cut: d.lo,
            sum_min: d.sum,
            ab01_min,
            ab_cut: d.ab_cut,
            top_k: 6,
            sniper_climate,
            pos_biomes,
            pos_indices,
            neg_biomes,
            neg_indices,
        });
    }

    let all_ow: Vec<&str> = ALL_BIOMES.iter().filter(|b| b.dim == DIM_OVERWORLD).map(|b| b.slug).collect();
    let (lat_biomes, lat_indices) = resolve_slugs(&all_ow, focus);
    if !lat_biomes.is_empty() {
        let sniper = (lat_biomes.len() == 1).then(|| crate::sniper::biome_climate(lat_biomes[0].slug));
        // hi_cut = origin threshold (in-SMEM 3-bucket WG reduction), lo_cut = lattice threshold.
        let mut lat = DualChannelSpec::synthetic(DualChannelKind::Lattice, "LATTICE", lat_indices, 0.85, sniper);
        lat.lo_cut = 1.85;
        out.push(lat);
    }
    out
}

/// Stage-0 LUT of a gate on `noise` (weights `w`, or flat-zero `yo` when `flat_w`),
/// folding zero-cost higher-octave `yo` coupling (`oct 2..4`) into the same 8 KiB LUT.
pub fn build_dual_stage0_lut(noise: NoiseKind, flat_w: bool, q_max: f32, w: (f32, f32), large: bool) -> [u32; 2048] {
    let (h0, h1) = noise.stage0_hashes(large);
    let t = if flat_w { 0.0 } else { 0.5 };
    let (w0, w1) = if flat_w { (1.0f32, 1.0) } else { w };
    let first = (noise.first_octave(large) + 12) as usize;
    let oct = |k: usize| step_fork_state(HASH_OCTAVE[first + k]);
    match (noise, flat_w, large) {
        // LB Continentalness: oct 3 & 4 quiet near 0.0 cuts LUT 2.00x at 100% WR recall.
        (NoiseKind::Continentalness, false, true) if q_max <= 0.001 => build_stage0_lut_n(
            &[(h0, w0, 0.5), (h1, w1, 0.5), (oct(3), 0.002, 0.0), (oct(4), 0.002, 0.0)],
            q_max,
        ),
        // Flat Weirdness (rivers): oct 2 is algebraically pulled to 0.5 while oct 3/4 stay quiet.
        (NoiseKind::Weirdness, true, false) if q_max <= 0.005 => build_stage0_lut_n(
            &[(h0, w0, 0.0), (h1, w1, 0.0), (oct(2), 0.02, 0.5), (oct(3), 0.02, 0.0), (oct(4), 0.015, 0.0)],
            q_max,
        ),
        (NoiseKind::Weirdness, true, true) if q_max <= 0.008 => build_stage0_lut_n(
            &[(h0, w0, 0.0), (h1, w1, 0.0), (oct(2), 0.05, 0.5), (oct(4), 0.03, 0.0)],
            q_max,
        ),
        _ => build_stage0_lut_n(&[(h0, w0, t), (h1, w1, t)], q_max),
    }
}

/// True Stage-0 pass rate `P(q < q_max)` for one 2-octave gate (accounts for Xoroshiro correlation).
pub fn stage0_pass_rate(noise: NoiseKind, flat_w: bool, q_max: f32, w: (f32, f32), large: bool) -> f64 {
    let (h0, h1) = noise.stage0_hashes(large);
    estimate_stage0_pass_rate([h0, h1], [w.0, w.1], q_max, flat_w)
}

/// Exact host Stage-0 phase score `(q, q0, q1)` for `seed` on a 2-octave gate (as `filter_q1_dual`).
pub fn stage0_q(seed: u64, noise: NoiseKind, flat: bool, w: (f32, f32), large: bool) -> (f32, f32, f32) {
    let (h0, h1) = noise.stage0_hashes(large);
    let (fa, fb) = noise.forks(seed, large);
    let (fas, fbs) = (step_fork_state(fa), step_fork_state(fb));
    let d = |f, h| {
        let y = octave_yo_mod1_direct(f, h);
        (if flat { y.min(1.0 - y) } else { y - 0.5 }).powi(2)
    };
    let (a0, b0, a1, b1) = (d(fas, h0), d(fbs, h0), d(fas, h1), d(fbs, h1));
    let (q0, q1) = (a0 + b0, a1 + b1);
    let q = if flat { q0 + a1 + b1 } else { w.0 * q0 + w.1 * q1 };
    (q, q0, q1)
}

/// Two-octave DoublePerlin value of `nk` at quart `(qx, qz)` (y = 0).
fn climate2(seed: u64, nk: NoiseKind, large: bool, qx: f64, qz: f64) -> f64 {
    let (fa, fb) = nk.forks(seed, large);
    let (sa, sb) = (nk.build_specs(large, false), nk.build_specs(large, true));
    (0..2)
        .map(|i| {
            let na = ImprovedNoise::init(Xrsr::from_fork(fa, sa[i].hash));
            let nb = ImprovedNoise::init(Xrsr::from_fork(fb, sb[i].hash));
            na.sample_3d_f64(qx * sa[i].input_factor, 0.0, qz * sa[i].input_factor) * sa[i].value_factor
                + nb.sample_3d_f64(qx * sb[i].input_factor, 0.0, qz * sb[i].input_factor) * sb[i].value_factor
        })
        .sum()
}

pub fn dual_crt_build_opts(ch: &DualChannelSpec, large: bool, unbounded: bool) -> String {
    let g_nh = ch.gate_noise.fork_hash(large);
    let s_nh = ch.scan_noise.fork_hash(large);
    let s_specs_a = ch.scan_noise.build_specs(large, false);
    let s_specs_b = ch.scan_noise.build_specs(large, true);
    let s_oct0 = s_specs_a[0].hash;
    let s_oct1 = s_specs_a[1].hash;
    let cell_a = ch.scan_noise.cell_quarts(large);
    let pv_only = ch.kind == DualChannelKind::WExt
        && !ch.pos_biomes.is_empty()
        && ch.pos_biomes.iter().chain(ch.neg_biomes.iter()).all(|b| {
            matches!(
                b.slug,
                "frozen_peaks" | "jagged_peaks" | "stony_peaks" | "cherry_grove" | "meadow" | "pale_garden"
            )
        });
    let oct0_dom = !ch.flat_w && ch.q_w1 <= 0.01;

    // Single-biome secondary 2-octave GPU climate filter (drops 80-97% of wrong-climate collisions before TOP_K).
    let mut sec_defs = String::new();
    if let Some(cl) = ch.sniper_climate {
        // Active climate axes other than scan_noise, tightest interval first.
        let mut axes: Vec<(NoiseKind, f32, f32, f32)> = Vec::new();
        let all_axes = [
            (NoiseKind::Temperature, cl.t_min, cl.t_max),
            (NoiseKind::Continentalness, cl.c_min, cl.c_max),
            (NoiseKind::Erosion, cl.e_min, cl.e_max),
            (NoiseKind::Humidity, cl.h_min, cl.h_max),
        ];
        for (nk, lo, hi) in all_axes {
            if nk == ch.scan_noise || (lo <= -1.5 && hi >= 1.5) {
                continue;
            }
            let width = hi.min(1.3) - lo.max(-1.3);
            // +-0.22 spatial/2-octave margin so off-center collisions never clip.
            let pad_lo = if lo <= -1.5 { -9.0 } else { lo - 0.22 };
            let pad_hi = if hi >= 1.5 { 9.0 } else { hi + 0.22 };
            axes.push((nk, pad_lo, pad_hi, width));
        }
        axes.sort_by(|a, b| a.3.total_cmp(&b.3));
        let sec = |tag: &str, nk: NoiseKind, lo: f32, hi: f32| {
            let nh = nk.fork_hash(large);
            let (sa, sb) = (nk.build_specs(large, false), nk.build_specs(large, true));
            format!(
                " -D{t}_NOISE_LO={}UL -D{t}_NOISE_HI={}UL \
                 -D{t}_OCT0_LO={}UL -D{t}_OCT0_HI={}UL -D{t}_OCT1_LO={}UL -D{t}_OCT1_HI={}UL \
                 -D{t}_IF0_A={:.12}f -D{t}_IF0_B={:.12}f -D{t}_IF1_A={:.12}f -D{t}_IF1_B={:.12}f \
                 -D{t}_VF0={:.10}f -D{t}_VF1={:.10}f -D{t}_MIN={:.3}f -D{t}_MAX={:.3}f",
                nh.lo, nh.hi,
                sa[0].hash.lo, sa[0].hash.hi, sa[1].hash.lo, sa[1].hash.hi,
                sa[0].input_factor, sb[0].input_factor, sa[1].input_factor, sb[1].input_factor,
                sa[0].value_factor, sa[1].value_factor, lo, hi,
                t = tag,
            )
        };
        if let Some(&(nk1, lo1, hi1, _)) = axes.first() {
            sec_defs.push_str(" -DSEC_FILTER=1");
            sec_defs.push_str(&sec("SEC1", nk1, lo1, hi1));
            if let Some(&(nk2, lo2, hi2, _)) = axes.get(1) {
                sec_defs.push_str(" -DHAS_SEC2=1");
                sec_defs.push_str(&sec("SEC2", nk2, lo2, hi2));
            } else {
                sec_defs.push_str(" -DSEC2_NOISE_LO=0UL -DSEC2_NOISE_HI=0UL -DSEC2_OCT0_LO=0UL -DSEC2_OCT0_HI=0UL -DSEC2_OCT1_LO=0UL -DSEC2_OCT1_HI=0UL");
            }
        }
    }
    format!(
        "-DGATE_NOISE_LO={}UL -DGATE_NOISE_HI={}UL \
         -DGATE_NOISE_LO_LO=0x{:08x} -DGATE_NOISE_LO_HI=0x{:08x} \
         -DGATE_NOISE_HI_LO=0x{:08x} -DGATE_NOISE_HI_HI=0x{:08x} \
         -DSCAN_NOISE_LO={}UL -DSCAN_NOISE_HI={}UL \
         -DSCAN_OCT0_LO={}UL -DSCAN_OCT0_HI={}UL \
         -DSCAN_OCT1_LO={}UL -DSCAN_OCT1_HI={}UL \
         -DIF0_A={:.12}f -DIF0_B={:.12}f -DIF1_A={:.12}f -DIF1_B={:.12}f \
         -DVF0={:.10}f -DVF1={:.10}f -DAB_CUT={:.6}f \
         -DCELL_A={:.4}f -DFLAT_W={} -DPEAK_W={} -DPV_ONLY={} -DOCT0_DOM={} -DONLY_POS={} -DONLY_NEG={} \
         -DQ_W0={:.4}f -DQ_W1={:.4}f -DTOP_K={} -DBOUNDED_30M={} -DCRT_RAD=4{} \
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
        ch.flat_w as u8,
        (ch.kind == DualChannelKind::WExt) as u8,
        pv_only as u8,
        oct0_dom as u8,
        ch.only_pos as u8,
        ch.only_neg as u8,
        ch.q_w0,
        ch.q_w1,
        ch.top_k.clamp(6, 96),
        (!unbounded) as u8,
        sec_defs,
    )
}

pub fn lattice_build_opts(large: bool, sniper_mode: bool) -> String {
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
    // 3x3 grid step: 64 quarts (256 blocks) SB, 256 quarts (1024 blocks) LB. Weirdness keeps
    // first_octave = -7 in both SB and LB, so W always uses 64 quarts.
    let cross_q = if large { 256.0f64 } else { 64.0f64 };
    let w_cross_q = 64.0f64;
    let sniper_defs = if sniper_mode { " -DSNIPER_LAT=1" } else { "" };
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
         -DLAT_HALF={}{} -cl-mad-enable -cl-fast-relaxed-math",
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
        cross_q * sp0[2].input_factor, cross_q * sp0[3].input_factor, w_cross_q * sp0[4].input_factor,
        cross_q * sp1[0].input_factor, cross_q * sp1[1].input_factor,
        cross_q * sp1[2].input_factor, cross_q * sp1[3].input_factor, w_cross_q * sp1[4].input_factor,
        (!large) as u8,
        sniper_defs,
    )
}

/// Coarse flood-fill grid sizing one CRT collision's biome components.
#[derive(Clone, Copy, Debug)]
pub struct CoarseGrid {
    pub step_q: i32,
    pub stride: i32,
    pub max_cells: u32,
}

impl CoarseGrid {
    fn for_channel(ch: &DualChannelSpec, large: bool, max_wr: u64) -> Self {
        // 256-block step for >=150M LB biomes (512-block steps bridge gaps on Deep Dark).
        let step_q = if large && max_wr >= 150_000_000 {
            64
        } else if matches!(ch.kind, DualChannelKind::WExt | DualChannelKind::EExt) {
            if large { 32 } else { 12 }
        } else if large {
            64
        } else {
            24
        };
        // The cell ceiling must exceed any WR-sized island, or the coarse/exact ratchet can never
        // admit it: >= 1.3x the largest target WR, at least 16,000 cells (48,000 for >=400M LB).
        let cell_area = (step_q as f64 * 4.0).powi(2);
        let base = if large && max_wr >= 400_000_000 { 48_000 } else { 16_000 };
        let max_cells = base.max((1.3 * max_wr as f64 / cell_area).ceil() as u32).min(1 << 20);
        let stride = ((ch.scan_noise.cell_quarts(large) / (2.5 * step_q as f64)).round() as i32).clamp(2, 10);
        Self { step_q, stride, max_cells }
    }

    /// The component at `(x, z)` re-measured at half the step, which splits far fewer narrow necks.
    pub fn refine(self, seed: u64, large: bool, id: i32, y: i32, x: i32, z: i32) -> (u64, i32, i32) {
        let step_q = (self.step_q / 2).max(1);
        coarse_area(seed, large, DIM_OVERWORLD, id, y, x, z, step_q, 3, self.stride * 2, self.max_cells.saturating_mul(4))
    }
}

/// Evaluates a GPU CRT collision for every biome on its `(channel, sign)` side and emits
/// `(biome_idx, sample_y, coarse_area, x, z, grid)`: `coarse_multi` for broad biomes (one
/// `applySeed`, `grid` = the coarse grid used), `connectivity::local` for rivers (`grid` = None).
pub fn score_crt_collision(
    coll: GpuCrtColl,
    ch: &DualChannelSpec,
    large: bool,
    skip_biome: impl Fn(usize) -> bool,
    mut emit: impl FnMut(usize, i32, u64, i32, i32, Option<CoarseGrid>),
) {
    let (biomes, indices) = if coll.sign_flag != 0 {
        (&ch.pos_biomes, &ch.pos_indices)
    } else {
        (&ch.neg_biomes, &ch.neg_indices)
    };
    let mut broad: Vec<usize> = Vec::with_capacity(biomes.len());
    for (t, &spec) in biomes.iter().enumerate() {
        if skip_biome(indices[t]) {
            continue;
        }
        if spec.river() {
            let wr = spec.wr_target(large, false);
            let (area, bx, bz) = connectivity::local(coll.seed, large, spec, coll.block_x, coll.block_z, wr, true);
            if area > 0 {
                emit(indices[t], spec.sample_y, area, bx, bz, None);
            }
        } else {
            broad.push(t);
        }
    }
    if broad.is_empty() {
        return;
    }
    let max_wr = broad.iter().map(|&t| biomes[t].wr_target(large, false)).max().unwrap_or(0);
    let grid = CoarseGrid::for_channel(ch, large, max_wr);
    // `coarse_multi` measures up to 8 targets per `applySeed`.
    for chunk in broad.chunks(8) {
        let (mut ids, mut ys) = ([0i32; 8], [256i32; 8]);
        for (j, &t) in chunk.iter().enumerate() {
            ids[j] = biomes[t].id;
            ys[j] = biomes[t].record_y(large, false);
        }
        let n = chunk.len();
        let (mut ca, mut cbx, mut cbz) = ([0u64; 8], [0i32; 8], [0i32; 8]);
        coarse_multi(
            coll.seed, large, DIM_OVERWORLD, &ids[..n], &ys[..n], coll.block_x, coll.block_z,
            grid.step_q, 3, grid.stride, grid.max_cells, &mut ca, &mut cbx, &mut cbz,
        );
        for (j, &t) in chunk.iter().enumerate() {
            if ca[j] > 0 {
                emit(indices[t], ys[j], ca[j], cbx[j], cbz[j], Some(grid));
            }
        }
    }
}

/// Best coarse area a collision yields for biome `id`.
fn coarse_for(coll: GpuCrtColl, ch: &DualChannelSpec, large: bool, id: i32) -> u64 {
    let mut best = 0u64;
    score_crt_collision(coll, ch, large, |_| false, |bidx, _, area, _, _, _| {
        if ALL_BIOMES[bidx].id == id {
            best = best.max(area);
        }
    });
    best
}

fn cheb(x: i32, z: i32, tx: i32, tz: i32) -> i64 {
    (x as i64 - tx as i64).abs().max((z as i64 - tz as i64).abs())
}

fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

// ---------------------------------------------------------------------------------------------
// Device slots, channel kernels and launch geometry
// ---------------------------------------------------------------------------------------------

/// Which kernel sequence a batch runs (Lattice alternates `Orig` and `Lat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Crt,
    Orig,
    Lat,
    Fused,
    OrigTurbo,
    OrigExact,
}

impl Pass {
    /// Passes whose hits are `(0,0)` origin candidates.
    pub fn origin(self) -> bool {
        matches!(self, Pass::Orig | Pass::OrigTurbo | Pass::OrigExact)
    }
}

/// A batch of `count` raw seeds `s0 + i * GOLDEN` at cursor `offset` on channel `ch`.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub ch: usize,
    pub s0: u64,
    pub offset: u64,
    pub count: u64,
    pub pass: Pass,
}

/// The batch a slot is executing (kernels round CRT/fused batches up to 16384/8192 seeds; the
/// extra tail seeds are searched but never recorded).
#[derive(Clone, Copy, Debug)]
pub struct Flight {
    pub job: Job,
    pub amask: u32,
}

/// Output counters of a finished batch.
#[derive(Default)]
pub struct Counts {
    pub out: u32,
    pub crunchy: u32,
    pub fused: [u32; 5],
    pub ovf: [u32; 4],
}

/// Per-sub-channel survivor/collision buffers of the fused Stage-0 kernels.
struct Lane {
    seeds: Buffer<u64>,
    len: Buffer<u32>,
    colls: Buffer<GpuCrtColl>,
    clen: Buffer<u32>,
}

/// One channel's kernels bound to one slot's buffers.
enum Kernels {
    Crt { filter: Kernel, init: Kernel, scan: Kernel },
    FusedExt { fused: Kernel, init: Vec<Kernel>, scan: Vec<Kernel> },
    Lattice { orig: Kernel, lat: Kernel },
    OriginTurbo { fused: Kernel, single: Vec<Kernel>, surv: Vec<Kernel> },
    OriginExact { orig: Kernel },
}

/// Read-only tables shared by both slots' kernels of one channel; held only to outlive them.
pub enum ChannelConsts {
    None,
    Lut { _lut: Buffer<u32> },
    Fused { _tables: FusedConsts },
}

/// Fused Stage-0 tables: LUTs, six u64 hash words (noise lo/hi, oct0 lo/hi, oct1 lo/hi), `q_max`s.
pub struct FusedConsts {
    luts: Buffer<u32>,
    words: [Buffer<u64>; 6],
    qmax: Buffer<f32>,
}

/// A command queue plus every device buffer the channel kernels of one in-flight batch use.
pub struct Slot {
    pub q: Queue,
    seeds: Buffer<u64>,
    seeds_len: Buffer<u32>,
    oct: [Buffer<Oct>; 4],
    colls: Buffer<GpuCrtColl>,
    lhits: Buffer<GpuLatticeHit>,
    out_len: Buffer<u32>,
    ovf: Buffer<u32>,
    lanes: Vec<Lane>,
    kernels: Vec<Kernels>,
    h_colls: Vec<GpuCrtColl>,
    h_lhits: Vec<GpuLatticeHit>,
    pub flight: Option<Flight>,
}

impl Slot {
    pub fn new(ctx: &Context, fused: bool) -> cl::Result<Self> {
        let (n, m) = (MAX_CRUNCHY as usize, MAX_OUT as usize);
        let lanes = (0..if fused { 5 } else { 0 })
            .map(|_| Ok(Lane { seeds: ctx.buffer(n)?, len: ctx.buffer(1)?, colls: ctx.buffer(m)?, clen: ctx.buffer(1)? }))
            .collect::<cl::Result<_>>()?;
        Ok(Self {
            q: ctx.queue()?,
            seeds: ctx.buffer(n)?,
            seeds_len: ctx.buffer(1)?,
            oct: [ctx.buffer(n)?, ctx.buffer(n)?, ctx.buffer(n)?, ctx.buffer(n)?],
            colls: ctx.buffer(m)?,
            lhits: ctx.buffer(m)?,
            out_len: ctx.buffer(1)?,
            ovf: ctx.buffer(4)?,
            lanes,
            kernels: Vec::new(),
            h_colls: vec![GpuCrtColl::default(); m],
            h_lhits: vec![GpuLatticeHit::default(); m],
            flight: None,
        })
    }

    /// Uploads an explicit survivor list (seed-list tools).
    fn load(&self, seeds: &[u64]) -> cl::Result<()> {
        self.q.write(&self.seeds, seeds)?;
        self.q.write(&self.seeds_len, &[seeds.len() as u32])
    }

    /// `init_0ab_dual` + `scan_crt_0ab_dual` over a survivor list, writing collisions to `colls`.
    fn crt_pair(&self, prog: &Program, cuts: Cuts, seeds: &Buffer<u64>, len: &Buffer<u32>, colls: &Buffer<GpuCrtColl>, clen: &Buffer<u32>) -> cl::Result<(Kernel, Kernel)> {
        let (init, scan) = (prog.kernel("init_0ab_dual")?, prog.kernel("scan_crt_0ab_dual")?);
        for k in [&init, &scan] {
            k.args(0, &[seeds, len, &MAX_CRUNCHY, &self.oct[0], &self.oct[1], &self.oct[2], &self.oct[3]])?;
        }
        scan.args(7, &[&cuts.hi, &cuts.lo, &cuts.sum, &cuts.ab01, colls, clen, &MAX_OUT, &self.ovf])?;
        Ok((init, scan))
    }

    /// An origin/lattice kernel with `thresh, hits, out_len, max_out, ovf` at args `at..` and the
    /// optional sniper climate (`(T,C)`, `(H,E)`[, `W`]) right after.
    fn lat_kernel(&self, prog: &Program, name: &str, at: u32, thresh: f32, sniper: Option<&SniperClimate>, with_w: bool) -> cl::Result<Kernel> {
        let k = prog.kernel(name)?;
        k.args(at, &[&thresh, &self.lhits, &self.out_len, &MAX_OUT, &self.ovf])?;
        if let Some(c) = sniper {
            k.args(at + 5, &[&c.tc(), &c.he()])?;
            if with_w {
                k.arg(at + 7, &c.w())?;
            }
        }
        Ok(k)
    }

    fn fused_kernel(&self, prog: &Program, fc: &FusedConsts) -> cl::Result<Kernel> {
        let FusedConsts { luts, words, qmax } = fc;
        let k = prog.kernel("filter_q1_fused5")?;
        k.arg(1, luts)?;
        k.args(2, &[&words[0], &words[1], &words[2], &words[3], &words[4], &words[5], qmax])?;
        for (c, lane) in self.lanes.iter().enumerate() {
            k.args(10 + 2 * c as u32, &[&lane.seeds, &lane.len])?;
        }
        k.args(20, &[&MAX_CRUNCHY, &XRSR_MIX1, &XRSR_MIX2, &self.ovf])?;
        Ok(k)
    }

    /// Launches `job` on channel `job.ch` (`amask` selects fused sub-channels) and flushes.
    pub fn enqueue(&mut self, job: Job, amask: u32) -> cl::Result<()> {
        let q = &self.q;
        let raw = job.count;
        let single_gws = round_up(raw.div_ceil(64).max(256) as usize, 256);
        let fused_gws = round_up(raw.div_ceil(16).max(512) as usize, 512);
        let cnt = raw.max(1) as u32;
        let orig_gws = round_up(cnt.div_ceil(4) as usize, 128);
        q.zero(&self.ovf)?;
        match &self.kernels[job.ch] {
            Kernels::Crt { filter, init, scan } => {
                q.zero(&self.out_len)?;
                q.zero(&self.seeds_len)?;
                filter.arg(0, &job.s0)?;
                q.run(filter, single_gws, 256)?;
                q.run(init, MAX_CRUNCHY as usize, 32)?;
                q.run(scan, SCAN_GWS, 256)?;
            }
            Kernels::FusedExt { fused, init, scan } => {
                for lane in &self.lanes {
                    q.zero(&lane.len)?;
                    q.zero(&lane.clen)?;
                }
                fused.args(0, &[&job.s0])?;
                fused.arg(9, &amask)?;
                q.run(fused, fused_gws, 512)?;
                for c in (0..5).filter(|c| amask & (1 << c) != 0) {
                    q.run(&init[c], MAX_CRUNCHY as usize, 32)?;
                    q.run(&scan[c], SCAN_GWS, 256)?;
                }
            }
            Kernels::Lattice { orig, lat } => {
                q.zero(&self.out_len)?;
                if job.pass == Pass::Orig {
                    orig.args(0, &[&job.s0, &cnt])?;
                    q.run(orig, orig_gws, 128)?;
                } else {
                    lat.args(0, &[&job.s0, &cnt])?;
                    q.run(lat, SCAN_GWS, 256)?;
                }
            }
            Kernels::OriginTurbo { fused, single, surv } => {
                const SURV_GWS: usize = 192 * 128;
                q.zero(&self.out_len)?;
                if amask.count_ones() == 1 {
                    let c = amask.trailing_zeros() as usize;
                    let lane = if c < 5 { c } else { 0 };
                    q.zero(&self.lanes[lane].len)?;
                    single[c].arg(0, &job.s0)?;
                    q.run(&single[c], single_gws, 256)?;
                    q.run(&surv[lane], SURV_GWS, 128)?;
                } else {
                    let fused_mask = amask & 0x1F;
                    if fused_mask != 0 {
                        for c in (0..5).filter(|c| fused_mask & (1 << c) != 0) {
                            q.zero(&self.lanes[c].len)?;
                        }
                        fused.arg(0, &job.s0)?;
                        fused.arg(9, &fused_mask)?;
                        q.run(fused, fused_gws, 512)?;
                        for c in (0..5).filter(|c| fused_mask & (1 << c) != 0) {
                            q.run(&surv[c], SURV_GWS, 128)?;
                        }
                    }
                    // W_EXT (bit 5) and W_FLAT (bit 6) reuse lane 0 sequentially on the in-order queue.
                    for c in (5..7).filter(|c| amask & (1 << c) != 0) {
                        q.zero(&self.lanes[0].len)?;
                        single[c].arg(0, &job.s0)?;
                        q.run(&single[c], single_gws, 256)?;
                        q.run(&surv[0], SURV_GWS, 128)?;
                    }
                }
            }
            Kernels::OriginExact { orig } => {
                q.zero(&self.out_len)?;
                orig.args(0, &[&job.s0, &cnt])?;
                q.run(orig, orig_gws, 128)?;
            }
        }
        q.flush()?;
        self.flight = Some(Flight { job, amask });
        Ok(())
    }

    /// Blocks until the in-flight batch finishes and returns its counters.
    pub fn read_counts(&mut self) -> cl::Result<Counts> {
        let mut c = Counts::default();
        let Some(f) = self.flight else { return Ok(c) };
        let Counts { out, crunchy, fused, ovf } = &mut c;
        let mut reads: Vec<(&Buffer<u32>, &mut [u32])> = Vec::with_capacity(7);
        if f.job.pass == Pass::Fused {
            for (i, v) in fused.iter_mut().enumerate().filter(|(i, _)| f.amask & (1 << i) != 0) {
                reads.push((&self.lanes[i].clen, std::slice::from_mut(v)));
            }
            reads.push((&self.ovf, &mut ovf[..]));
        } else {
            if f.job.pass == Pass::Crt {
                reads.push((&self.seeds_len, std::slice::from_mut(crunchy)));
            }
            reads.push((&self.ovf, &mut ovf[..]));
            reads.push((&self.out_len, std::slice::from_mut(out)));
        }
        self.q.read_all(&mut reads)?;
        Ok(c)
    }

    /// The first `n` collisions of the finished batch (`lane` = fused sub-channel).
    pub fn colls(&mut self, lane: Option<usize>, n: u32) -> cl::Result<&mut [GpuCrtColl]> {
        let n = n.min(MAX_OUT) as usize;
        let src = lane.map_or(&self.colls, |c| &self.lanes[c].colls);
        self.q.read(src, &mut self.h_colls[..n])?;
        Ok(&mut self.h_colls[..n])
    }

    pub fn lhits(&mut self, n: u32) -> cl::Result<&mut [GpuLatticeHit]> {
        let n = n.min(MAX_OUT) as usize;
        self.q.read(&self.lhits, &mut self.h_lhits[..n])?;
        Ok(&mut self.h_lhits[..n])
    }
}

/// Fused Stage-0 tables for `(gate noise, flat, q_max)` sub-channels.
fn fused_consts(ctx: &Context, defs: &[(NoiseKind, bool, f32)], large: bool) -> cl::Result<FusedConsts> {
    let mut luts = Vec::with_capacity(defs.len() * 2048);
    let mut words: [Vec<u64>; 6] = Default::default();
    for &(nk, flat, qm) in defs {
        let nh = nk.fork_hash(large);
        let (h0, h1) = nk.stage0_hashes(large);
        for (w, v) in words.iter_mut().zip([nh.lo, nh.hi, h0.lo, h0.hi, h1.lo, h1.hi]) {
            w.push(v);
        }
        luts.extend_from_slice(&build_dual_stage0_lut(nk, flat, qm, (0.75, 0.25), large));
    }
    let qmax: Vec<f32> = defs.iter().map(|d| d.2).collect();
    Ok(FusedConsts {
        luts: ctx.buffer_from(&luts)?,
        words: [
            ctx.buffer_from(&words[0])?, ctx.buffer_from(&words[1])?, ctx.buffer_from(&words[2])?,
            ctx.buffer_from(&words[3])?, ctx.buffer_from(&words[4])?, ctx.buffer_from(&words[5])?,
        ],
        qmax: ctx.buffer_from(&qmax)?,
    })
}

/// `ORIG_TURBO` sub-channels `(gate noise, flat, override key, default q_max)`: slots 0..4 are
/// fused C/T/E/H extremes + T flat, 5 = W extreme, 6 = W flat.
fn origin_turbo_defaults(large: bool) -> [(NoiseKind, bool, &'static str, f32); 7] {
    use NoiseKind::*;
    let q = |sb: f32, lb: f32| if large { lb } else { sb };
    [
        (Continentalness, false, "C_EXT", q(0.00032, 0.00045)),
        (Temperature, false, "T_EXT", q(0.00010, 0.00080)),
        (Erosion, false, "E_EXT", q(0.00032, 0.00042)),
        (Humidity, false, "H_EXT", q(0.00048, 0.00030)),
        (Temperature, true, "LATTICE", q(0.00030, 0.00100)),
        (Weirdness, false, "W_EXT", q(0.00045, 0.00048)),
        (Weirdness, true, "W_FLAT", q(0.00400, 0.00680)),
    ]
}

/// Effective `ORIG_TURBO` sub-channel gates `(noise, flat, q_max)` after applying overrides.
pub fn origin_turbo_gates(large: bool, overrides: &HashMap<String, ChannelTuning>) -> [(NoiseKind, bool, f32); 7] {
    origin_turbo_defaults(large).map(|(nk, flat, key, default_q)| {
        let q = overrides
            .get(key)
            .and_then(|t| t.q_max)
            .or_else(|| overrides.get("ORIG_TURBO").and_then(|t| t.q_max))
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(default_q);
        (nk, flat, q)
    })
}

/// Changes whenever the fleet kernels or default gates change, so GUI coverage searched by an
/// older engine build is not skipped.
pub fn engine_fingerprint(large: bool) -> u64 {
    let mut h = crate::engine_control::Fnv::new();
    for src in [cl::COMMON_CL, CRT_DUAL_CL, LATTICE_CL, FUSED5_CL] {
        h.str(src);
    }
    for c in build_dual_channels(None, large) {
        for v in [c.q_max, c.q_w0, c.q_w1, c.hi_cut, c.lo_cut, c.sum_min, c.ab01_min, c.ab_cut] {
            h.u64(v.to_bits() as u64);
        }
        h.u64(c.top_k as u64);
    }
    for (_, flat, _, q) in origin_turbo_defaults(large) {
        h.u64(flat as u64);
        h.u64(q.to_bits() as u64);
    }
    h.0
}

/// Builds `spec`'s programs once and binds a kernel set into every slot (pushed at the
/// slots' next channel index). Returns the shared tables the kernels reference.
pub fn compile_channel(
    ctx: &Context,
    spec: &DualChannelSpec,
    subs: &[DualChannelSpec],
    overrides: &HashMap<String, ChannelTuning>,
    large: bool,
    unbounded: bool,
    slots: &mut [Slot],
) -> cl::Result<ChannelConsts> {
    let fast = "-cl-mad-enable -cl-fast-relaxed-math";
    let sniper = spec.sniper_climate.as_ref();
    match spec.kind {
        DualChannelKind::AllExt => {
            assert_eq!(subs.len(), 5, "ALL_EXT fuses the 5 extreme channels");
            let f_prog = ctx.program(FUSED5_CL, fast)?;
            let defs: Vec<_> = subs.iter().map(|s| (s.gate_noise, false, s.q_max)).collect();
            let fc = fused_consts(ctx, &defs, large)?;
            let progs = subs
                .iter()
                .map(|s| ctx.program(CRT_DUAL_CL, &dual_crt_build_opts(s, large, unbounded)))
                .collect::<cl::Result<Vec<_>>>()?;
            for sl in slots.iter_mut() {
                let fused = sl.fused_kernel(&f_prog, &fc)?;
                let (mut init, mut scan) = (Vec::new(), Vec::new());
                for (c, (sub, prog)) in subs.iter().zip(&progs).enumerate() {
                    let l = &sl.lanes[c];
                    let (i, s) = sl.crt_pair(prog, sub.cuts(), &l.seeds, &l.len, &l.colls, &l.clen)?;
                    init.push(i);
                    scan.push(s);
                }
                sl.kernels.push(Kernels::FusedExt { fused, init, scan });
            }
            Ok(ChannelConsts::Fused { _tables: fc })
        }
        DualChannelKind::OriginTurbo => {
            // Bit 4 = T_FLAT, bit 6 = W_FLAT -> F5_FLAT_MASK = 80.
            let f_prog = ctx.program(FUSED5_CL, &format!("-DF5_FLAT_MASK=80u {fast}"))?;
            let defs = origin_turbo_gates(large, overrides);
            let fc = fused_consts(ctx, &defs, large)?;
            let FusedConsts { luts, words, qmax } = &fc;
            let lat_prog = ctx.program(LATTICE_CL, &lattice_build_opts(large, sniper.is_some()))?;
            for sl in slots.iter_mut() {
                let fused = sl.fused_kernel(&f_prog, &fc)?;
                let single = (0..7u32)
                    .map(|c| {
                        let k = f_prog.kernel("filter_q1_single")?;
                        let lane = &sl.lanes[if c < 5 { c as usize } else { 0 }];
                        k.args(1, &[&c, luts, &words[0], &words[1], &words[2], &words[3], &words[4], &words[5], qmax])?;
                        k.args(10, &[&lane.seeds, &lane.len, &MAX_CRUNCHY, &XRSR_MIX1, &XRSR_MIX2, &sl.ovf])?;
                        Ok(k)
                    })
                    .collect::<cl::Result<Vec<_>>>()?;
                let surv = sl
                    .lanes
                    .iter()
                    .map(|lane| {
                        let k = sl.lat_kernel(&lat_prog, "scan_origin_survivors_gpu", 3, spec.hi_cut, sniper, true)?;
                        k.args(0, &[&lane.seeds, &lane.len, &MAX_CRUNCHY])?;
                        Ok(k)
                    })
                    .collect::<cl::Result<Vec<_>>>()?;
                sl.kernels.push(Kernels::OriginTurbo { fused, single, surv });
            }
            Ok(ChannelConsts::Fused { _tables: fc })
        }
        DualChannelKind::OriginExact | DualChannelKind::Lattice => {
            let prog = ctx.program(LATTICE_CL, &lattice_build_opts(large, sniper.is_some()))?;
            for sl in slots.iter_mut() {
                let orig = sl.lat_kernel(&prog, "scan_origin_gpu", 2, spec.hi_cut, sniper, true)?;
                sl.kernels.push(if spec.kind == DualChannelKind::Lattice {
                    let lat = sl.lat_kernel(&prog, "scan_lattice_wg_gpu", 2, spec.lo_cut, sniper, false)?;
                    Kernels::Lattice { orig, lat }
                } else {
                    Kernels::OriginExact { orig }
                });
            }
            Ok(ChannelConsts::None)
        }
        _ => {
            let prog = ctx.program(CRT_DUAL_CL, &dual_crt_build_opts(spec, large, unbounded))?;
            let (h0, h1) = spec.gate_noise.stage0_hashes(large);
            let lut = ctx.buffer_from(&build_dual_stage0_lut(spec.gate_noise, spec.flat_w, spec.q_max, (spec.q_w0, spec.q_w1), large))?;
            for sl in slots.iter_mut() {
                let filter = prog.kernel("filter_q1_dual")?;
                filter.args(1, &[&spec.q_max, &sl.seeds, &sl.seeds_len, &MAX_CRUNCHY, &h0.lo, &h0.hi, &h1.lo, &h1.hi, &lut, &XRSR_MIX1, &XRSR_MIX2, &sl.ovf])?;
                let (init, scan) = sl.crt_pair(&prog, spec.cuts(), &sl.seeds, &sl.seeds_len, &sl.colls, &sl.out_len)?;
                sl.kernels.push(Kernels::Crt { filter, init, scan });
            }
            Ok(ChannelConsts::Lut { _lut: lut })
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Seed-list tools on the production kernels
// ---------------------------------------------------------------------------------------------

/// Single-GPU harness that feeds explicit seed lists through the production kernels.
struct Lab {
    ctx: Context,
    slot: Slot,
    progs: HashMap<String, Program>,
    large: bool,
}

impl Lab {
    fn new(large: bool) -> cl::Result<Self> {
        let ctx = Context::new(&cl::first_gpu()?)?;
        let slot = Slot::new(&ctx, false)?;
        Ok(Self { ctx, slot, progs: HashMap::new(), large })
    }

    fn program<'a>(progs: &'a mut HashMap<String, Program>, ctx: &Context, src: &str, opts: String) -> cl::Result<&'a Program> {
        Ok(match progs.entry(opts) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let p = ctx.program(src, e.key())?;
                e.insert(p)
            }
        })
    }

    /// CRT collisions of `seeds` on `ch` for each cut tier (one `init`, one `scan` per tier).
    fn crt(&mut self, ch: &DualChannelSpec, unbounded: bool, seeds: &[u64], tiers: &[Cuts]) -> cl::Result<Vec<Vec<GpuCrtColl>>> {
        let prog = Self::program(&mut self.progs, &self.ctx, CRT_DUAL_CL, dual_crt_build_opts(ch, self.large, unbounded))?;
        let mut out = vec![Vec::new(); tiers.len()];
        let s = &mut self.slot;
        for chunk in seeds.chunks(MAX_CRUNCHY as usize) {
            s.load(chunk)?;
            let (init, scan) = s.crt_pair(prog, tiers[0], &s.seeds, &s.seeds_len, &s.colls, &s.out_len)?;
            s.q.run(&init, MAX_CRUNCHY as usize, 32)?;
            for (t, cuts) in tiers.iter().enumerate() {
                scan.args(7, &[&cuts.hi, &cuts.lo, &cuts.sum, &cuts.ab01])?;
                s.q.zero(&s.out_len)?;
                s.q.zero(&s.ovf)?;
                s.q.run(&scan, SCAN_GWS, 256)?;
                let mut n = [0u32];
                s.q.read(&s.out_len, &mut n)?;
                out[t].extend_from_slice(s.colls(None, n[0])?);
            }
        }
        Ok(out)
    }

    /// Origin (`scan_origin_seeds`) and/or lattice (`scan_lattice_wg_seeds`) hits of `seeds`.
    fn lattice(&mut self, sniper: Option<&SniperClimate>, seeds: &[u64], orig: Option<f32>, lat: Option<f32>) -> cl::Result<Vec<GpuLatticeHit>> {
        let prog = Self::program(&mut self.progs, &self.ctx, LATTICE_CL, lattice_build_opts(self.large, sniper.is_some()))?;
        let mut hits = Vec::new();
        let s = &mut self.slot;
        for chunk in seeds.chunks(MAX_CRUNCHY as usize) {
            s.load(chunk)?;
            let n = chunk.len() as u32;
            s.q.zero(&s.out_len)?;
            s.q.zero(&s.ovf)?;
            if let Some(t) = orig {
                let k = s.lat_kernel(prog, "scan_origin_seeds", 2, t, sniper, true)?;
                k.args(0, &[&s.seeds, &n])?;
                s.q.run(&k, round_up(n as usize, 128), 128)?;
            }
            if let Some(t) = lat {
                let k = s.lat_kernel(prog, "scan_lattice_wg_seeds", 2, t, sniper, false)?;
                k.args(0, &[&s.seeds, &n])?;
                s.q.run(&k, n as usize * 256, 256)?;
            }
            let mut cnt = [0u32];
            s.q.read(&s.out_len, &mut cnt)?;
            hits.extend_from_slice(s.lhits(cnt[0])?);
        }
        Ok(hits)
    }
}

type Row = (String, u64, i32, i32);

/// `verify-records`: reports which GPU channel (CRT, `GPU_ORIG`, `GPU_LAT`) rediscovers each
/// `biome seed x z` row, with miss diagnostics.
pub fn verify_records_gpu(rows: &[Row], large: bool, origin_only: bool) -> Result<(), String> {
    init_mc_lut();
    let channels = build_dual_channels(None, large);
    let mut lab = Lab::new(large)?;
    let n_rows = rows.len();
    let specs: Vec<Option<&BiomeSpec>> = rows.iter().map(|r| find_biome(&r.0)).collect();
    let mut discovered_by: Vec<Option<(String, i32, i32, i64, u64)>> = vec![None; n_rows];
    let mut diag_notes: Vec<Vec<String>> = vec![Vec::new(); n_rows];

    for ch in channels.iter().filter(|c| !origin_only && c.kind != DualChannelKind::Lattice) {
        let mut pass_rows = Vec::new();
        for (ri, r) in rows.iter().enumerate() {
            let (q, q0, q1) = stage0_q(r.1, ch.gate_noise, ch.flat_w, (0.75, 0.25), large);
            let belongs = specs[ri].map_or(false, |sp| ch.has_biome(sp.id));
            if q < ch.q_max {
                pass_rows.push(ri);
                if belongs {
                    diag_notes[ri].push(format!("{}:q={:.5}<{:.5}(PASS_Q)", ch.name, q, ch.q_max));
                }
            } else if belongs {
                diag_notes[ri].push(format!("{}:q={:.5}>{:.5}(q0={:.5},q1={:.4})", ch.name, q, ch.q_max, q0, q1));
                // Also probe downstream CRT on near misses to see whether q_max alone blocked them.
                if q < 0.08 {
                    pass_rows.push(ri);
                }
            }
        }
        if pass_rows.is_empty() {
            continue;
        }
        let seeds: Vec<u64> = pass_rows.iter().map(|&ri| rows[ri].1).collect();
        let c = ch.cuts();
        // Loose-ab01 probe keeps hi/lo/sum near normal so the HI/LO caps and TOP-K don't overflow.
        let loose = Cuts { hi: c.hi * 0.90, lo: c.lo * 0.90, sum: c.sum * 0.90, ab01: 0.05 };
        let mut tiers = lab.crt(ch, false, &seeds, &[c, loose])?.into_iter();
        let (strict, loose) = (tiers.next().unwrap_or_default(), tiers.next().unwrap_or_default());
        let tol = if large { 64_000i64 } else { 24_000i64 };
        let mut got_hit = vec![false; n_rows];
        for coll in &strict {
            for &ri in &pass_rows {
                let (_, seed, tx, tz) = rows[ri];
                let d = cheb(coll.block_x, coll.block_z, tx, tz);
                let Some(spec) = specs[ri] else { continue };
                if coll.seed != seed || d > tol || !ch.sign_has(coll.sign_flag, spec.id) {
                    continue;
                }
                got_hit[ri] = true;
                let best_c = coarse_for(*coll, ch, large, spec.id);
                let sign = if coll.sign_flag != 0 { "+" } else { "-" };
                if !diag_notes[ri].iter().any(|s| s.starts_with(ch.name) && s.contains("PASS_Q")) {
                    diag_notes[ri].push(format!("CRT_HIT({}{},sc={:.3},d={},c={:.1}m)", ch.name, sign, coll.score, d, best_c as f64 / 1e6));
                    continue;
                }
                if discovered_by[ri].as_ref().map_or(true, |prev| best_c > prev.4) {
                    discovered_by[ri] = Some((format!("{}{}", ch.name, sign), coll.block_x, coll.block_z, d, best_c));
                }
            }
        }
        for &ri in pass_rows.iter().filter(|&&ri| !got_hit[ri]) {
            let (_, seed, tx, tz) = rows[ri];
            let Some(spec) = specs[ri] else { continue };
            let best = loose
                .iter()
                .filter(|c| c.seed == seed && ch.sign_has(c.sign_flag, spec.id))
                .map(|c| (c.score, cheb(c.block_x, c.block_z, tx, tz)))
                .filter(|&(_, d)| d <= tol)
                .fold((-1.0f32, i64::MAX), |b, x| if x.0 > b.0 { x } else { b });
            if best.0 > 0.0 {
                let rel = if best.0 < ch.ab01_min { "<" } else { ">=" };
                diag_notes[ri].push(format!("LOOSE_CRT({}:ab01={:.3}{}{:.3},d={})", ch.name, best.0, rel, ch.ab01_min, best.1));
            }
        }
    }

    // GPU_ORIG (all origin scores, so misses report the exact eval_origin_score) + GPU_LAT on every row.
    if let Some(lch) = channels.iter().find(|c| c.kind == DualChannelKind::Lattice) {
        let seeds: Vec<u64> = rows.iter().map(|r| r.1).collect();
        let hits = lab.lattice(None, &seeds, Some(-1.0), Some(lch.lo_cut))?;
        let tol = if large { 32_000i64 } else { 12_000i64 };
        for lh in &hits {
            for (ri, (slug, seed, tx, tz)) in rows.iter().enumerate() {
                if lh.seed != *seed {
                    continue;
                }
                let is_orig = lh.kind < 3;
                let dist = cheb(lh.block_x, lh.block_z, *tx, *tz);
                if dist > tol {
                    continue;
                }
                if is_orig && lh.score < lch.hi_cut {
                    let e = |nk| climate2(*seed, nk, large, 0.0, 0.0);
                    diag_notes[ri].push(format!(
                        "ORIG:sc={:.3}<{:.2}(bkt={}) T={:+.2} C={:+.2} H={:+.2} E={:+.2}",
                        lh.score, lch.hi_cut, lh.kind,
                        e(NoiseKind::Temperature), e(NoiseKind::Continentalness),
                        e(NoiseKind::Humidity), e(NoiseKind::Erosion)
                    ));
                    continue;
                }
                let Some(spec) = find_biome(slug) else { continue };
                let sp = BiomeSpec { sample_y: spec.record_y(large, is_orig), ..*spec };
                let nearby = !(is_orig && *tx == 0 && *tz == 0);
                let (area, _, _) = connectivity::local(*seed, large, &sp, lh.block_x, lh.block_z, spec.wr_target(large, is_orig), nearby);
                if discovered_by[ri].as_ref().map_or(true, |p| area > p.4) {
                    let name = if is_orig { "GPU_ORIG" } else { "GPU_LAT" };
                    discovered_by[ri] = Some((name.to_string(), lh.block_x, lh.block_z, dist, area));
                }
            }
        }
    }

    let (mut ok_cnt, mut crtq_cnt) = (0usize, 0usize);
    println!(
        "{:<26} {:<20} {:>11} {:>11} | {:<10} {:>8} {:>10}",
        "BIOME", "SEED", "TARGET_X", "TARGET_Z", "CHANNEL", "DIST", "COARSE"
    );
    println!("{}", "-".repeat(106));
    for (ri, (slug, seed, tx, tz)) in rows.iter().enumerate() {
        let head = format!("{:<26} {:<20} {:>11} {:>11}", slug, *seed as i64, tx, tz);
        match &discovered_by[ri] {
            Some((ch_nm, gx, gz, dist, coarse)) if *coarse > 0 => {
                ok_cnt += 1;
                println!("{} | {:<10} {:>8} {:>9.2}m  [PASS ({},{})]", head, ch_nm, dist, *coarse as f64 / 1e6, gx, gz);
            }
            Some((ch_nm, gx, gz, dist, _)) => {
                println!("{} | {:<10} {:>8} {:>10}  [HIT-0 ({},{})]", head, ch_nm, dist, "0", gx, gz);
            }
            None => {
                let crt_q = diag_notes[ri].iter().any(|s| s.starts_with("CRT_HIT("));
                crtq_cnt += crt_q as usize;
                let tag = if crt_q { "CRT-Q" } else { "MISS" };
                println!("{} | {:<10} {:>8} {:>10}  [{}] {}", head, "-", "-", "-", tag, diag_notes[ri].join(" | "));
            }
        }
    }
    println!("{}", "-".repeat(106));
    let pct = |n: usize| 100.0 * n as f64 / n_rows.max(1) as f64;
    if crtq_cnt > 0 {
        println!(
            "GPU END-TO-END DISCOVERABILITY: {}/{} ({:.1}%) strict | {}/{} ({:.1}%) incl. CRT-Q (passes scan_crt at looser q)",
            ok_cnt, n_rows, pct(ok_cnt), ok_cnt + crtq_cnt, n_rows, pct(ok_cnt + crtq_cnt)
        );
    } else {
        println!("GPU END-TO-END DISCOVERABILITY: {}/{} ({:.1}%)", ok_cnt, n_rows, pct(ok_cnt));
    }
    Ok(())
}

/// `verify-records --probe`: exact Stage-0 `(q, q0, q1)`, CRT `(ab01, tier, dist, coarse)`,
/// `GPU_LAT` and `GPU_ORIG` scores of every row, for calibrating sniper presets.
pub fn probe_records_gpu(rows: &[Row], large: bool) -> Result<(), String> {
    init_mc_lut();
    let channels = build_dual_channels(None, large);
    let mut lab = Lab::new(large)?;

    #[derive(Default, Clone)]
    struct RowProbe {
        crt_hits: Vec<String>,
        lat_best: Option<(f32, i64, u32)>,
        orig_best: Option<(f32, u32)>,
        orig_turbo_q: f32,
    }
    let mut probes = vec![RowProbe::default(); rows.len()];
    let tol = if large { 64_000i64 } else { 24_000i64 };

    // 1. Every CRT channel on every row it covers (regardless of q) at 3 cut tiers with ab01 relaxed.
    for ch in channels.iter().filter(|c| c.kind != DualChannelKind::Lattice) {
        let sub: Vec<(usize, &BiomeSpec)> = rows
            .iter()
            .enumerate()
            .filter_map(|(ri, r)| find_biome(&r.0).filter(|sp| ch.has_biome(sp.id)).map(|sp| (ri, sp)))
            .collect();
        if sub.is_empty() {
            continue;
        }
        let seeds: Vec<u64> = sub.iter().map(|&(ri, _)| rows[ri].1).collect();
        let tiers = [(1.00f32, "T100"), (0.90, "T090"), (0.78, "T078")];
        let cuts: Vec<Cuts> = tiers
            .iter()
            .map(|&(s, _)| Cuts { hi: ch.hi_cut * s, lo: ch.lo_cut * s, sum: ch.sum_min * s, ab01: (ch.ab01_min * 0.62).max(0.22) })
            .collect();
        let results = lab.crt(ch, false, &seeds, &cuts)?;
        for &(ri, spec) in &sub {
            let (_, seed, tx, tz) = rows[ri];
            let (q, q0, q1) = stage0_q(seed, ch.gate_noise, ch.flat_w, (0.75, 0.25), large);
            let found = tiers.iter().zip(&results).find_map(|(&(_, tname), hc)| {
                hc.iter()
                    .filter(|c| c.seed == seed && ch.sign_has(c.sign_flag, spec.id))
                    .map(|&c| (c, cheb(c.block_x, c.block_z, tx, tz)))
                    .filter(|&(_, d)| d <= tol)
                    .fold(None::<(GpuCrtColl, i64)>, |b, x| if b.map_or(true, |(p, _)| x.0.score > p.score) { Some(x) } else { b })
                    .map(|(c, d)| (tname, c, d))
            });
            probes[ri].crt_hits.push(match found {
                Some((tn, c, d)) => format!(
                    "{}{}({}:q={:.5}[{:.5},{:.4}] ab={:.3} d={} c={:.1}m)",
                    ch.name, if c.sign_flag != 0 { '+' } else { '-' }, tn, q, q0, q1, c.score, d,
                    coarse_for(c, ch, large, spec.id) as f64 / 1e6
                ),
                None => format!("{}(NO_CRT:q={:.5}[{:.5},{:.4}])", ch.name, q, q0, q1),
            });
        }
    }

    // 2. GPU_ORIG and GPU_LAT with -5.0 thresholds (every score).
    let seeds: Vec<u64> = rows.iter().map(|r| r.1).collect();
    for lh in lab.lattice(None, &seeds, Some(-5.0), Some(-5.0))? {
        for (ri, (_, seed, tx, tz)) in rows.iter().enumerate() {
            let dist = cheb(lh.block_x, lh.block_z, *tx, *tz);
            if lh.seed != *seed || dist > tol {
                continue;
            }
            let p = &mut probes[ri];
            if lh.kind < 3 {
                p.orig_best = Some((lh.score, lh.kind));
            } else if p.lat_best.map_or(true, |b| lh.score > b.0) {
                p.lat_best = Some((lh.score, dist, lh.kind));
            }
        }
    }

    for (ri, (slug, seed, tx, tz)) in rows.iter().enumerate() {
        // ORIG_TURBO Stage-0 q: T_FLAT for mid-band biomes, else the primary noise's extreme gate.
        if let Some(sp) = find_biome(slug) {
            let flat = sp.mode == GateMode::MidBandFlat;
            let nk = if flat { NoiseKind::Temperature } else { sp.primary };
            probes[ri].orig_turbo_q = stage0_q(*seed, nk, flat, (0.75, 0.25), large).0;
        }
        let p = &probes[ri];
        let orig_s = p.orig_best.map_or("-".to_string(), |(sc, k)| format!("{:.3}(b{},otq={:.4})", sc, k, p.orig_turbo_q));
        let lat_s = p.lat_best.map_or("-".to_string(), |(sc, d, k)| format!("{:.3}(k{},d={})", sc, k, d));
        println!(
            "{:<25} {:>20} ({:>9},{:>9}) | ORIG:{:<22} | LAT:{:<18} | {}",
            slug, *seed as i64, tx, tz, orig_s, lat_s, p.crt_hits.join(" ; ")
        );
    }
    Ok(())
}

/// Best verified exact area among the top lattice/origin hits (via a `Scout` site check).
fn best_exact_from_sites(hits: &[GpuLatticeHit], indices: &[usize], large: bool, origin: bool) -> String {
    let scout = connectivity::Scout::new(indices, large, origin);
    let mut best: Option<(usize, i32, u64, u64, i32, i32)> = None;
    for h in hits {
        scout.site(h.seed, large, h.block_x, h.block_z, origin, true, Some(100_000), |_| false, |bidx, y, area, bx, bz| {
            if best.map_or(true, |p| area > p.2) {
                best = Some((bidx, y, area, h.seed, bx, bz));
            }
        });
    }
    best.and_then(|(bidx, y, _, seed, bx, bz)| exact_str(seed, bidx, y, bx, bz, large)).unwrap_or_else(|| "-".into())
}

fn exact_str(seed: u64, bidx: usize, y: i32, bx: i32, bz: i32, large: bool) -> Option<String> {
    let sp = &ALL_BIOMES[bidx];
    measure_exact_capped(seed, large, DIM_OVERWORLD, sp.id, y, bx, bz, 10_000_000, true)
        .map(|(ex, capped)| format!("{:.2}m{} ({})", ex.area_blocks as f64 / 1e6, if capped { "+" } else { "" }, sp.slug))
}

/// `proof`: runs every channel live on GPU 0 for `secs_per_ch` (raw B/s, crunchy, GPU hits, best exact).
pub fn bench_dual_channels(large: bool, secs_per_ch: f64) -> Result<(), String> {
    init_mc_lut();
    let channels = build_dual_channels(None, large);
    let ctx = Context::new(&cl::first_gpu()?)?;
    let mut slot = Slot::new(&ctx, false)?;
    let none = HashMap::new();
    let ovf_tag = |o: u32| if o != 0 { format!("OVF={:#x}", o) } else { "PASS".to_string() };
    println!(
        "{:<10} | {:>10} | {:>10} | {:>10} | {:>24} | {}",
        "CHANNEL", "RAW_RATE", "CRUNCHY/S", "COLLS/S", "BEST_EXACT", "STATUS"
    );
    println!("{}", "-".repeat(96));

    for ch in &channels {
        slot.kernels.clear();
        let _consts = compile_channel(&ctx, ch, &[], &none, large, false, std::slice::from_mut(&mut slot))?;
        let passes: &[(Pass, u64, u64)] = if ch.kind == DualChannelKind::Lattice {
            &[(Pass::Orig, 1 << 22, 12345), (Pass::Lat, 1 << 13, 99999)]
        } else {
            &[(Pass::Crt, 1 << 28, 77777)]
        };
        for &(pass, batch, start) in passes {
            let (mut tot_raw, mut tot_cr, mut tot_hits, mut ovf_any) = (0u64, 0u64, 0u64, 0u32);
            let mut best_coll: Option<GpuCrtColl> = None;
            let mut sample: Vec<GpuLatticeHit> = Vec::new();
            let mut s0 = start ^ XRSR_SILVER_RATIO;
            let t0 = Instant::now();
            while t0.elapsed().as_secs_f64() < secs_per_ch {
                slot.enqueue(Job { ch: 0, s0, offset: 0, count: batch, pass }, 0)?;
                let c = slot.read_counts()?;
                let nr = c.out.min(MAX_OUT);
                if pass == Pass::Crt {
                    ovf_any |= c.ovf[0] | c.ovf[1] | c.ovf[2];
                    if nr > 0 && best_coll.is_none() {
                        best_coll = slot.colls(None, nr)?.iter().copied().max_by(|a, b| a.score.total_cmp(&b.score));
                    }
                    tot_cr += c.crunchy.min(MAX_CRUNCHY) as u64;
                } else {
                    ovf_any |= c.ovf[0];
                    if nr > 0 && sample.is_empty() {
                        let hs = slot.lhits(nr)?;
                        hs.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                        sample.extend_from_slice(&hs[..hs.len().min(32)]);
                    }
                }
                tot_raw += batch;
                tot_hits += nr as u64;
                s0 = s0.wrapping_add(batch.wrapping_mul(XRSR_GOLDEN_RATIO));
            }
            let dt = t0.elapsed().as_secs_f64();
            match pass {
                Pass::Crt => {
                    let best = best_coll.and_then(|bc| {
                        let mut top: Option<(usize, i32, u64, i32, i32)> = None;
                        score_crt_collision(bc, ch, large, |_| false, |bidx, y, area, bx, bz, _| {
                            if top.map_or(true, |p| area > p.2) {
                                top = Some((bidx, y, area, bx, bz));
                            }
                        });
                        top.and_then(|(bidx, y, _, bx, bz)| exact_str(bc.seed, bidx, y, bx, bz, large))
                    });
                    println!(
                        "{:<10} | {:>7.2}B/s | {:>7.2}M/s | {:>8.0}/s | {:<24} | {}",
                        ch.name, (tot_raw as f64 / dt) / 1e9, (tot_cr as f64 / dt) / 1e6, tot_hits as f64 / dt,
                        best.unwrap_or_else(|| "-".into()), ovf_tag(ovf_any)
                    );
                }
                Pass::Orig => println!(
                    "{:<10} | {:>7.2}M/s | {:>10} | {:>8.0}/s | {:<24} | {} (0-q, {:.2}% pass)",
                    "GPU_ORIG", (tot_raw as f64 / dt) / 1e6, "-", tot_hits as f64 / dt,
                    best_exact_from_sites(&sample, &ch.pos_indices, large, true), ovf_tag(ovf_any),
                    100.0 * tot_hits as f64 / tot_raw.max(1) as f64
                ),
                _ => {
                    let sites_per_seed = if large { 3249.0 } else { 12769.0 };
                    println!(
                        "{:<10} | {:>7.2}M/s | {:>10} | {:>8.0}/s | {:<24} | {} (0-q, {:.1}B sites/s)",
                        "GPU_LAT", (tot_raw as f64 / dt) / 1e6, "-", tot_hits as f64 / dt,
                        best_exact_from_sites(&sample, &ch.pos_indices, large, false), ovf_tag(ovf_any),
                        (tot_raw as f64 * sites_per_seed / dt) / 1e9
                    );
                }
            }
        }
    }
    Ok(())
}

/// `verify-records --sniper`: runs each biome's exact `SniperProfile` configuration on its
/// official WR seed through the production kernels.
pub fn verify_sniper_profiles_gpu(large: bool) -> Result<(), String> {
    init_mc_lut();
    let profiles = crate::sniper::all_sniper_profiles(large);
    let mut lab = Lab::new(large)?;
    let mut pass_cnt = 0usize;
    let tol = if large { 64_000i64 } else { 24_000i64 };
    println!("=== SNIPER PRESET VERIFICATION ({} | 56 BIOMES) ===", if large { "LARGE BIOMES" } else { "SMALL BIOMES" });
    println!("{:<25} {:<10} {:>20} | {:>8} | {:<10} | {}", "BIOME", "CHANNEL", "WR SEED", "DIST", "COARSE", "RESULT");
    println!("{}", "-".repeat(106));

    for prof in profiles {
        let Some(spec) = find_biome(prof.slug) else { continue };
        let seed = prof.wr_seed as u64;
        let (wx, wz) = (prof.wr_x, prof.wr_z);
        let (qx, qz) = (wx as f64 * 0.25, wz as f64 * 0.25);

        if matches!(prof.channel, "LATTICE" | "ORIG_EXACT" | "ORIG_TURBO") {
            let cl = crate::sniper::biome_climate(prof.slug);
            let is_orig = prof.channel != "LATTICE";
            let thresh = if is_orig { prof.hi_cut } else { prof.lo_cut };
            let hits = lab.lattice(Some(&cl), &[seed], is_orig.then_some(thresh), (!is_orig).then_some(thresh))?;
            let sp = BiomeSpec { sample_y: spec.record_y(large, is_orig), ..*spec };
            let best = hits
                .iter()
                .map(|h| (cheb(h.block_x, h.block_z, wx, wz), h))
                .filter(|&(d, _)| d <= tol)
                .map(|(d, h)| {
                    let (area, _, _) = connectivity::local(seed, large, &sp, h.block_x, h.block_z, spec.wr_target(large, is_orig), true);
                    (d, h.score, area, h.block_x, h.block_z)
                })
                .fold(None::<(i64, f32, u64, i32, i32)>, |b, x| if b.map_or(true, |p| x.2 > p.2) { Some(x) } else { b });
            if let Some((d, sc, ca, gx, gz)) = best.filter(|h| h.2 > 0) {
                pass_cnt += 1;
                println!(
                    "{:<25} {:<10} {:>20} | {:>8} | {:>9.2}m | PASS sc={:.3} ({},{})",
                    prof.slug, prof.channel, prof.wr_seed, d, ca as f64 / 1e6, sc, gx, gz
                );
            } else {
                let e = |nk| climate2(seed, nk, large, qx, qz) as f32;
                let near = hits.iter().map(|h| (cheb(h.block_x, h.block_z, wx, wz), h.score, h.block_x, h.block_z)).min_by_key(|x| x.0);
                println!(
                    "{:<25} {:<10} {:>20} | {:>8} | {:>10} | MISS thr={:.2} 2o=({:.2},{:.2},{:.2},{:.2}) n={} near={:?}",
                    prof.slug, prof.channel, prof.wr_seed, "-", "-", thresh,
                    e(NoiseKind::Temperature), e(NoiseKind::Continentalness), e(NoiseKind::Humidity), e(NoiseKind::Erosion),
                    hits.len(), near
                );
            }
            continue;
        }

        let focus = [prof.slug.to_string()];
        let Some(mut ch) = build_dual_channels(Some(&focus), large).into_iter().find(|c| c.name == prof.channel) else {
            println!("{:<25} {:<10} | MISS (channel not matched)", prof.slug, prof.channel);
            continue;
        };
        ch.q_max = prof.q_max;
        ch.q_w0 = prof.q_w0;
        ch.q_w1 = prof.q_w1;
        ch.hi_cut = prof.hi_cut;
        ch.lo_cut = prof.lo_cut;
        ch.sum_min = prof.sum_min;
        ch.ab01_min = prof.ab01_min;
        ch.top_k = prof.top_k;
        let (q, _, _) = stage0_q(seed, ch.gate_noise, ch.flat_w, (ch.q_w0, ch.q_w1), large);
        let hc = lab.crt(&ch, prof.scope.is_unbounded(), &[seed], &[ch.cuts()])?.pop().unwrap_or_default();
        let best = hc
            .iter()
            .map(|&c| (cheb(c.block_x, c.block_z, wx, wz), c))
            .filter(|&(d, _)| d <= tol)
            .map(|(d, c)| (d, c.score, coarse_for(c, &ch, large, spec.id), c.block_x, c.block_z))
            .fold(None::<(i64, f32, u64, i32, i32)>, |b, x| if b.map_or(true, |p| x.2 > p.2) { Some(x) } else { b });
        if let Some((d, sc, ca, gx, gz)) = best.filter(|h| q < ch.q_max && h.2 > 0) {
            pass_cnt += 1;
            println!(
                "{:<25} {:<10} {:>20} | {:>8} | {:>9.2}m | PASS q={:.5}<{:.5} ab={:.3} ({},{})",
                prof.slug, format!("{}{}", prof.channel, ch.sign_tag()), prof.wr_seed, d, ca as f64 / 1e6, q, ch.q_max, sc, gx, gz
            );
            continue;
        }
        // Miss diagnosis: exact scan-noise octave-0 values, local peaks and the 4x4 AB01 score at the WR.
        let (sfa, sfb) = ch.scan_noise.forks(seed, large);
        let (sa, sb) = (ch.scan_noise.build_specs(large, false), ch.scan_noise.build_specs(large, true));
        let oct = |f, h| ImprovedNoise::init(Xrsr::from_fork(f, h));
        let (o0a, o0b, o1a, o1b) = (oct(sfa, sa[0].hash), oct(sfb, sb[0].hash), oct(sfa, sa[1].hash), oct(sfb, sb[1].hash));
        let at = |gx: f64, gz: f64| {
            let a0 = o0a.sample_3d_f64(gx * sa[0].input_factor, 0.0, gz * sa[0].input_factor) as f32;
            let b0 = o0b.sample_3d_f64(gx * sb[0].input_factor, 0.0, gz * sb[0].input_factor) as f32;
            let v = (a0 as f64 * sa[0].value_factor
                + b0 as f64 * sb[0].value_factor
                + o1a.sample_3d_f64(gx * sa[1].input_factor, 0.0, gz * sa[1].input_factor) * sa[1].value_factor
                + o1b.sample_3d_f64(gx * sb[1].input_factor, 0.0, gz * sb[1].input_factor) * sb[1].value_factor) as f32;
            (a0, b0, v)
        };
        let (v0a, v0b, v01) = at(qx, qz);
        let step_q = ch.scan_noise.cell_quarts(large) * 0.75;
        let sgn = if v01 >= 0.0 { 1.0f32 } else { -1.0f32 };
        let (mut vol, mut mx_v, mut max_a, mut max_b) = (0.0f32, -9.0f32, 0.0f32, 0.0f32);
        for iz in 0..4 {
            for ix in 0..4 {
                let (a0, b0, v) = at(qx + (ix as f64 - 1.5) * step_q, qz + (iz as f64 - 1.5) * step_q);
                max_a = max_a.max(sgn * a0);
                max_b = max_b.max(sgn * b0);
                vol += (sgn * v - ch.ab_cut).max(0.0);
                mx_v = mx_v.max(sgn * v);
            }
        }
        let ab_wr = vol * 0.0625 + 0.12 * (mx_v - ch.ab_cut).max(0.0);
        let min_ab = hc.iter().map(|c| c.score).fold(f32::INFINITY, f32::min);
        let nearest = hc.iter().map(|c| (cheb(c.block_x, c.block_z, wx, wz), c.score, c.block_x, c.block_z)).min_by_key(|x| x.0);
        println!(
            "{:<25} {:<10} {:>20} | {:>8} | {:>10} | MISS q={:.5}({:.5}) v0=({:.2},{:.2}) pk=({:.2},{:.2}) ab_wr={:.3} min_c={:.3} nc={} near={:?}",
            prof.slug, prof.channel, prof.wr_seed, "-", "-", q, ch.q_max, v0a, v0b, max_a, max_b, ab_wr, min_ab, hc.len(), nearest
        );
    }

    println!("{}", "-".repeat(106));
    println!(
        "SNIPER WR VERIFICATION: {}/{} ({:.1}%)",
        pass_cnt,
        profiles.len(),
        100.0 * pass_cnt as f64 / profiles.len().max(1) as f64
    );
    Ok(())
}
