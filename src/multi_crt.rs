//! Generalized Multi-Biome Stage 2 + Exact Phase-Lattice Mod-331 CRT Engine.
//! Works for ANY of the 56 Overworld 26.3 biomes (Continentalness, Temperature, Humidity, Erosion, Weirdness)
//! across ExtremeLow, ExtremeHigh, and MidBandFlat gate modes, using `MC-Measure` 26.3 exact verification.

use crate::biomes::{BiomeSpec, GateMode, NoiseKind};
use crate::crt::center_mod_331;
use crate::kernels::{TilePeak, KERNEL_0A, KERNEL_0B};
use crate::mc_verify::{coarse_area, measure_exact_bounded, ExactBiomeHit};
use crate::noise::{ImprovedNoise, OctaveSpec, INPUT_FACTOR_B};
use crate::rng::{octave_yo_mod1_direct, step_fork_state, ForkHash, Xrsr, HASH_OCTAVE};

#[derive(Clone, Copy, Debug)]
pub struct MultiSearchConfig {
    pub biome: &'static BiomeSpec,
    pub large_biomes: bool,
    pub unbounded: bool,
    pub q_max: f32,
    pub thresh_0a: f32,
    pub thresh_0b: f32,
    /// Broad-Plateau Volume gates (`Σ max(0, excess)` across the 16x16 half-field grid):
    /// - ExtremeLow/High: `excess = max(0, ±v - phys_half)` (rewards wide high-margin plateaus over narrow spikes!)
    /// - MidBandFlat: `excess = max(0, 1 - |v - mid| / half_w)` in `[0, 256]` (rewards broad centered flat plateaus!)
    pub min_a01_vol: f32,
    pub min_a_vol: f32,
    pub min_b_vol: f32,
    pub min_ab_vol: f32,
    pub min_coarse_area: u64,
    pub min_report_area: u64,
}

impl MultiSearchConfig {
    pub fn default_for(biome: &'static BiomeSpec, large: bool, unbounded: bool) -> Self {
        let wr = biome.wr_target(large, false);
        let min_report = (wr as f64 * 0.70) as u64;
        let min_coarse = (wr as f64 * 0.45) as u64;

        let (q_max, thresh_0a, thresh_0b, min_a01, min_af, min_bf, min_ab) = match biome.mode {
            GateMode::ExtremeLow | GateMode::ExtremeHigh => {
                // Physical half-threshold magnitude |h| shifts Plateau Volume by ~135*(h_ref - |h|).
                let abs_h = match biome.mode {
                    GateMode::ExtremeLow => (-biome.half_hi).max(0.05),
                    GateMode::ExtremeHigh => biome.half_lo.max(0.05),
                    GateMode::MidBandFlat => 0.0,
                };
                match biome.primary {
                    NoiseKind::Continentalness if biome.slug == "mushroom_fields" => {
                        (0.0025, -16.8, -17.5, 4.2, 5.2, 4.6, 10.5)
                    }
                    NoiseKind::Continentalness => {
                        let v = (31.2 + 130.0 * (0.26 - abs_h)).clamp(16.0, 40.0);
                        (0.0025, -16.8, -17.5, v, v * 0.92, v * 0.82, v * 1.78)
                    }
                    NoiseKind::Erosion => {
                        let v = (32.8 + 155.0 * (0.22 - abs_h)).clamp(18.0, 42.0);
                        (if large { 0.0025 } else { 0.0011 }, -16.8, -17.5, v, v * 0.92, v * 0.82, v * 1.76)
                    }
                    NoiseKind::Weirdness => {
                        let v = (22.0 + 120.0 * (0.22 - abs_h)).clamp(12.0, 34.0);
                        (0.0025, -17.0, -17.8, v, v * 0.90, v * 0.78, v * 1.72)
                    }
                    NoiseKind::Temperature => {
                        let v = (36.0 + 150.0 * (0.30 - abs_h)).clamp(24.0, 48.0);
                        (if large { 0.00055 } else { 0.00022 }, -16.8, -17.5, v, v * 0.94, v * 0.82, v * 1.82)
                    }
                    NoiseKind::Humidity => {
                        let v = (20.8 + 135.0 * (0.20 - abs_h)).clamp(14.0, 32.0);
                        (0.00060, -16.8, -17.5, v, v * 0.92, v * 0.82, v * 1.78)
                    }
                }
            }
            GateMode::MidBandFlat => {
                let mid = 0.5 * (biome.half_lo + biome.half_hi);
                let abs_m = mid.abs();
                let hw = (0.5 * (biome.half_hi - biome.half_lo)).max(0.02);
                let t0a = (3.88 - 0.85 * abs_m).clamp(3.55, 3.88);
                let t0b = t0a - 0.25;
                match biome.primary {
                    NoiseKind::Temperature => {
                        let v = (115.0 * (hw / 0.17).clamp(0.45, 1.15) - 70.0 * abs_m).clamp(40.0, 120.0);
                        let q = if large { 0.00055 } else if abs_m > 0.15 { 0.00045 } else { 0.00022 };
                        (q, t0a, t0b, v, v * 0.87, v * 0.78, v * 1.72)
                    }
                    NoiseKind::Humidity => {
                        let v = (105.0 * (hw / 0.15).clamp(0.45, 1.15) - 60.0 * abs_m).clamp(36.0, 115.0);
                        (0.00060, t0a, t0b, v, v * 0.87, v * 0.78, v * 1.72)
                    }
                    NoiseKind::Continentalness => {
                        let v = (104.0 * (hw / 0.15).clamp(0.31, 1.15) - 10.0 * abs_m).clamp(31.0, 92.0);
                        (if large { 0.0025 } else { 0.0011 }, t0a, t0b, v, v * 0.86, v * 0.78, v * 1.66)
                    }
                    NoiseKind::Erosion => {
                        let v = (86.0 * (hw / 0.15).clamp(0.31, 1.15) - 4.0 * abs_m).clamp(26.2, 86.0);
                        (if large { 0.0025 } else { 0.0011 }, t0a, t0b, v, v * 0.86, v * 0.78, v * 1.68)
                    }
                    NoiseKind::Weirdness => {
                        // Xoroshiro anti-correlation on (oct -7, oct -6) makes q < 0.01 nearly empty on Weirdness FLAT;
                        // q_max = 0.0145 hits the Goldilocks band (~20k cr/batch, zero overflows) near the 6.64M WR (q=0.01887).
                        let v = (124.0 * (hw / 0.15).clamp(0.33, 1.15)).clamp(41.0, 90.0);
                        (0.0145, t0a, t0b, v, v * 0.80, v * 0.74, v * 1.56)
                    }
                }
            }
        };

        Self {
            biome,
            large_biomes: large,
            unbounded,
            q_max,
            thresh_0a,
            thresh_0b,
            min_a01_vol: min_a01,
            min_a_vol: min_af,
            min_b_vol: min_bf,
            min_ab_vol: min_ab,
            min_coarse_area: min_coarse.max(100_000),
            min_report_area: min_report.max(200_000),
        }
    }
}

#[derive(Clone)]
pub struct MultiBasin {
    pub cx: f64,
    pub cz: f64,
    pub rx: f64,
    pub rz: f64,
    pub vol_full: f32,
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct MultiCrtHit {
    pub seed: u64,
    pub block_x: i32,
    pub block_z: i32,
    pub coarse_area: u64,
    pub a_vol: f32,
    pub b_vol: f32,
}

pub struct MultiScratch {
    pub peaks_a: Vec<TilePeak>,
    pub peaks_b: Vec<TilePeak>,
    pub basins_a: Vec<MultiBasin>,
    pub basins_b: Vec<MultiBasin>,
}

impl MultiScratch {
    pub fn new() -> Self {
        Self {
            peaks_a: Vec::with_capacity(64),
            peaks_b: Vec::with_capacity(64),
            basins_a: Vec::with_capacity(16),
            basins_b: Vec::with_capacity(16),
        }
    }
}

#[inline]
pub fn seed_to_noise_forks(seed: u64, noise: NoiseKind, large: bool) -> (ForkHash, ForkHash) {
    let mut r = Xrsr::from_seed(seed);
    let root_lo = r.next_u64();
    let root_hi = r.next_u64();
    let h = noise.fork_hash(large);
    let mut nr = Xrsr::from_parts(root_lo ^ h.lo, root_hi ^ h.hi);
    let fa = ForkHash {
        lo: nr.next_u64(),
        hi: nr.next_u64(),
    };
    let fb = ForkHash {
        lo: nr.next_u64(),
        hi: nr.next_u64(),
    };
    (fa, fb)
}

#[inline(always)]
fn sample_excess(v: f32, mode: GateMode, lo: f32, hi: f32) -> f32 {
    match mode {
        GateMode::ExtremeLow => (hi - v).max(0.0),
        GateMode::ExtremeHigh => (v - lo).max(0.0),
        GateMode::MidBandFlat => {
            let mid = 0.5 * (lo + hi);
            let hw = (0.5 * (hi - lo)).max(0.01);
            (1.0 - (v - mid).abs() / hw).max(0.0)
        }
    }
}

/// Evaluates all active octaves of a noise on a 16x16 grid (1-step centroid re-centered)
/// and returns a `MultiBasin` scored by Broad-Plateau Volume `vol = Σ sample_excess(v)`.
fn eval_multi_basin(
    octs: &[ImprovedNoise],
    specs: &[OctaveSpec],
    cx_init: f64,
    cz_init: f64,
    step_q: f64,
    mode: GateMode,
    half_lo: f32,
    half_hi: f32,
    min_vol: f32,
) -> Option<MultiBasin> {
    let mut grid = [0.0f32; 256];
    let mut cx = cx_init;
    let mut cz = cz_init;

    for pass in 0..2 {
        let x0 = cx - 7.5 * step_q;
        let mut cnt = 0u32;
        let mut vol = 0.0f32;
        let mut sum_x = 0.0f64;
        let mut sum_z = 0.0f64;
        let mut min_ix = 16i32;
        let mut max_ix = -1i32;
        let mut min_iz = 16i32;
        let mut max_iz = -1i32;

        for iz in 0..16usize {
            let z = cz + (iz as f64 - 7.5) * step_q;
            let row: &mut [f32; 16] = (&mut grid[iz * 16..(iz + 1) * 16]).try_into().unwrap();
            row.fill(0.0);
            for (oct, sp) in octs.iter().zip(specs.iter()) {
                let ifa = sp.input_factor;
                oct.accum_row_16_f32(x0 * ifa, step_q * ifa, z * ifa, sp.value_factor as f32, row);
            }
            for ix in 0..16usize {
                let ex = sample_excess(row[ix], mode, half_lo, half_hi);
                if ex > 0.0 {
                    cnt += 1;
                    vol += ex;
                    sum_x += (ix as f64 - 7.5) * ex as f64;
                    sum_z += (iz as f64 - 7.5) * ex as f64;
                    let ix_i = ix as i32;
                    let iz_i = iz as i32;
                    if ix_i < min_ix { min_ix = ix_i; }
                    if ix_i > max_ix { max_ix = ix_i; }
                    if iz_i < min_iz { min_iz = iz_i; }
                    if iz_i > max_iz { max_iz = iz_i; }
                }
            }
        }

        if pass == 0 {
            if vol < (min_vol * 0.5).max(1.0) || cnt < 4 {
                return None;
            }
            let off_x = sum_x / vol as f64;
            let off_z = sum_z / vol as f64;
            if off_x.abs() >= 1.2 || off_z.abs() >= 1.2 {
                cx += off_x * step_q;
                cz += off_z * step_q;
                continue;
            }
        }

        if vol < min_vol || cnt < 4 {
            return None;
        }
        let c_x = cx + (sum_x / vol as f64) * step_q;
        let c_z = cz + (sum_z / vol as f64) * step_q;
        let rx = (((max_ix - min_ix + 1) as f64 * 0.5) * step_q).max(step_q * 2.0);
        let rz = (((max_iz - min_iz + 1) as f64 * 0.5) * step_q).max(step_q * 2.0);
        return Some(MultiBasin {
            cx: c_x,
            cz: c_z,
            rx,
            rz,
            vol_full: vol,
        });
    }
    None
}

fn push_or_upgrade_multi(basins: &mut Vec<MultiBasin>, b: MultiBasin, dedup_dist: f64) {
    if let Some(prev) = basins
        .iter_mut()
        .find(|p| (p.cx - b.cx).abs() < dedup_dist && (p.cz - b.cz).abs() < dedup_dist)
    {
        if b.vol_full > prev.vol_full {
            *prev = b;
        }
    } else {
        basins.push(b);
    }
}

/// Exact Perlin gradient negation map: `GRAD[NEG_GRAD[p]] == -GRAD[p]` for all 16 entries.
/// Permuting `KERNEL_0A`/`KERNEL_0B` by `NEG_GRAD` flips the Perlin sign while preserving the exact constant bias!
pub const NEG_GRAD: [usize; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 3, 10, 2, 8];

/// Scans a single 256x256 Octave-0B tile on CPU for ExtremeLow, ExtremeHigh, or MidBandFlat.
fn scan_0b_tile_multi(
    oct_0b: &ImprovedNoise,
    mode: GateMode,
    thresh_0b: f32,
    half_mid: f32,
    vf0: f32,
    out: &mut Vec<TilePeak>,
) {
    out.clear();
    let ny = oct_0b.int_y0;
    let p = &oct_0b.p;

    match mode {
        GateMode::ExtremeLow | GateMode::ExtremeHigh => {
            let flip = mode == GateMode::ExtremeHigh;
            let map_g = |g: usize| if flip { NEG_GRAD[g] } else { g };
            let mut f = [[0.0f32; 256]; 4];
            for o in 0..256usize {
                let mut g = [0usize; 6];
                for dnz in 0..6 {
                    g[dnz] = map_g((p[(o + dnz) & 255] & 15) as usize);
                }
                for j in 0..4usize {
                    let l = j >> 1;
                    let d = 2 + (j & 1);
                    let mut c = 0.0f32;
                    for dnz in 0..6 {
                        c += KERNEL_0B[d][dnz][g[dnz]][l];
                    }
                    f[j][o] = c;
                }
            }
            for nx in 0..256usize {
                let p2 = p[(nx + 2) & 255] as usize;
                let p3 = p[(nx + 3) & 255] as usize;
                let a2 = p[(p2 + ny as usize) & 255] as usize;
                let b2 = p[(p2 + ny as usize + 1) & 255] as usize;
                let a3 = p[(p3 + ny as usize) & 255] as usize;
                let b3 = p[(p3 + ny as usize + 1) & 255] as usize;
                for nz in 0..256usize {
                    let gate = f[0][(a2 + nz) & 255]
                        + f[1][(a3 + nz) & 255]
                        + f[2][(b2 + nz) & 255]
                        + f[3][(b3 + nz) & 255];
                    if gate < -13.5 {
                        continue;
                    }
                    let mut sc = gate;
                    for &d in &[0usize, 1, 4, 5] {
                        let px = p[(nx + d) & 255] as usize;
                        let o0 = p[(px + ny as usize) & 255] as usize + nz;
                        let o1 = p[(px + ny as usize + 1) & 255] as usize + nz;
                        for dnz in 0..6 {
                            sc += KERNEL_0B[d][dnz][map_g((p[(o0 + dnz) & 255] & 15) as usize)][0]
                                + KERNEL_0B[d][dnz][map_g((p[(o1 + dnz) & 255] & 15) as usize)][1];
                        }
                    }
                    if sc > thresh_0b {
                        out.push(TilePeak {
                            nx: nx as u8,
                            nz: nz as u8,
                            score: sc,
                        });
                    }
                }
            }
            out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        }
        GateMode::MidBandFlat => {
            // Coarse 64x64 grid (every 4 cells) sampling Octave 0B directly for broad flat plateaus near `half_mid`
            let target_p = half_mid / vf0.max(0.1);
            for gx in 0..64usize {
                let nx = gx * 4;
                for gz in 0..64usize {
                    let nz = gz * 4;
                    let mut err = 0.0f32;
                    for &ox in &[1.5f64, 3.5] {
                        for &oz in &[1.5f64, 3.5] {
                            let v = oct_0b.sample_3d_f64(nx as f64 + ox - oct_0b.xo, 0.0, nz as f64 + oz - oct_0b.zo) as f32;
                            err += (v - target_p).abs();
                        }
                    }
                    let sc = 4.0 - err;
                    if sc > 2.2 {
                        out.push(TilePeak {
                            nx: nx as u8,
                            nz: nz as u8,
                            score: sc,
                        });
                    }
                }
            }
            out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        }
    }
}

/// Processes a single seed's GPU-found primary-A peaks through Full-A, Single-Tile B,
/// Exact Phase-Lattice Mod-331 CRT, and `MC-Measure` 26.3 coarse screening!
pub fn process_multi_gpu_hits(
    seed: u64,
    a_peaks: &[(u8, u8, f32)],
    cfg: &MultiSearchConfig,
    scratch: &mut MultiScratch,
    out_hits: &mut Vec<MultiCrtHit>,
    best_coarse_hit: &mut Option<MultiCrtHit>,
    a_passed_cnt: &mut u64,
    b_passed_cnt: &mut u64,
    crt_checked_cnt: &mut u64,
) {
    let biome = cfg.biome;
    let noise = biome.primary;
    let cell_a = noise.cell_quarts(cfg.large_biomes);
    let cell_b = cell_a / INPUT_FACTOR_B;
    let t_a = 256.0 * cell_a;
    let t_b = 256.0 * cell_b;
    let step_q = cell_a * 0.25;
    let dedup_dist = cell_a * 0.5;

    let specs_a = noise.build_specs(cfg.large_biomes, false);
    let specs_b = noise.build_specs(cfg.large_biomes, true);
    let (fa, fb) = seed_to_noise_forks(seed, noise, cfg.large_biomes);

    let octs_a: Vec<ImprovedNoise> = specs_a
        .iter()
        .map(|s| ImprovedNoise::init(Xrsr::from_fork(fa, s.hash)))
        .collect();

    scratch.peaks_a.clear();
    for &(nx, nz, score) in a_peaks {
        scratch.peaks_a.push(TilePeak { nx, nz, score });
    }
    scratch.peaks_a.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.nx.cmp(&b.nx))
            .then_with(|| a.nz.cmp(&b.nz))
    });

    scratch.basins_a.clear();
    for i in 0..scratch.peaks_a.len().min(24) {
        let p = scratch.peaks_a[i];
        let cx = (p.nx as f64 + 2.5 - octs_a[0].xo) * cell_a;
        let cz = (p.nz as f64 + 2.5 - octs_a[0].zo) * cell_a;
        if let Some(b) = eval_multi_basin(
            &octs_a,
            &specs_a,
            cx,
            cz,
            step_q,
            biome.mode,
            biome.half_lo,
            biome.half_hi,
            cfg.min_a_vol,
        ) {
            push_or_upgrade_multi(&mut scratch.basins_a, b, dedup_dist);
        }
    }
    if scratch.basins_a.is_empty() {
        return;
    }
    *a_passed_cnt += 1;

    // Stage 2B: Single-tile B scan + full B basins
    let oct_0b = ImprovedNoise::init(Xrsr::from_fork(fb, specs_b[0].hash));
    let half_mid = match biome.mode {
        GateMode::MidBandFlat => 0.5 * (biome.half_lo + biome.half_hi),
        GateMode::ExtremeLow => biome.half_hi,
        GateMode::ExtremeHigh => biome.half_lo,
    };
    scan_0b_tile_multi(
        &oct_0b,
        biome.mode,
        cfg.thresh_0b,
        half_mid,
        specs_b[0].value_factor as f32,
        &mut scratch.peaks_b,
    );
    if scratch.peaks_b.is_empty() {
        return;
    }

    let mut octs_b = Vec::with_capacity(specs_b.len());
    octs_b.push(oct_0b);
    for s in &specs_b[1..] {
        octs_b.push(ImprovedNoise::init(Xrsr::from_fork(fb, s.hash)));
    }

    scratch.basins_b.clear();
    let n_pb = scratch.peaks_b.len().min(32);
    for i in 0..n_pb {
        let p = scratch.peaks_b[i];
        let cx = (p.nx as f64 + 2.5 - octs_b[0].xo) * cell_b;
        let cz = (p.nz as f64 + 2.5 - octs_b[0].zo) * cell_b;
        if let Some(b) = eval_multi_basin(
            &octs_b,
            &specs_b,
            cx,
            cz,
            step_q,
            biome.mode,
            biome.half_lo,
            biome.half_hi,
            cfg.min_b_vol,
        ) {
            push_or_upgrade_multi(&mut scratch.basins_b, b, dedup_dist);
        }
    }
    if scratch.basins_b.is_empty() {
        return;
    }
    *b_passed_cnt += 1;

    scratch.basins_a.sort_unstable_by(|a, b| b.vol_full.total_cmp(&a.vol_full));
    scratch.basins_b.sort_unstable_by(|a, b| b.vol_full.total_cmp(&a.vol_full));

    // Stage 3: Exact Phase-Lattice Mod-331 CRT Jump across all 331x331 tiles!
    let border_blocks = 30_000_000.0f64;
    let shift_halo_q = 10.0f64;
    for ba in scratch.basins_a.iter().take(2) {
        let xa = ba.cx.rem_euclid(t_a);
        let za = ba.cz.rem_euclid(t_a);

        for bb in scratch.basins_b.iter().take(2) {
            if ba.vol_full + bb.vol_full < cfg.min_ab_vol {
                break;
            }
            let xb = bb.cx.rem_euclid(t_b);
            let zb = bb.cz.rem_euclid(t_b);

            let phi_x = 337.0 * (xb - xa) / t_a;
            let phi_z = 337.0 * (zb - za) / t_a;
            let rad_kx = (337.0 * (ba.rx + bb.rx + shift_halo_q) / t_a).ceil().min(1.0) as i64;
            let rad_kz = (337.0 * (ba.rz + bb.rz + shift_halo_q) / t_a).ceil().min(1.0) as i64;
            let kx_lo = (phi_x.floor() as i64) - rad_kx;
            let kx_hi = (phi_x.ceil() as i64) + rad_kx;
            let kz_lo = (phi_z.floor() as i64) - rad_kz;
            let kz_hi = (phi_z.ceil() as i64) + rad_kz;

            for kx in kx_lo..=kx_hi {
                let tx = center_mod_331(276 * kx);
                let wx_q = xa + (tx as f64) * t_a;
                let dx_ab = (wx_q - bb.cx).rem_euclid(t_b);
                let dx_s = if dx_ab > 0.5 * t_b { dx_ab - t_b } else { dx_ab };
                let mid_x_b = (wx_q - 0.5 * dx_s) * 4.0;
                if !cfg.unbounded && mid_x_b.abs() > border_blocks {
                    continue;
                }

                for kz in kz_lo..=kz_hi {
                    let tz = center_mod_331(276 * kz);
                    let wz_q = za + (tz as f64) * t_a;
                    let dz_ab = (wz_q - bb.cz).rem_euclid(t_b);
                    let dz_s = if dz_ab > 0.5 * t_b { dz_ab - t_b } else { dz_ab };
                    let mid_z_b = (wz_q - 0.5 * dz_s) * 4.0;
                    if !cfg.unbounded && mid_z_b.abs() > border_blocks {
                        continue;
                    }

                    *crt_checked_cnt += 1;
                    let (c_area, sx, sz) = proposal_at_site(
                        seed, mid_x_b.round() as i32, mid_z_b.round() as i32, cfg,
                    );
                    if c_area > 0 {
                        let cand = MultiCrtHit {
                            seed,
                            block_x: sx,
                            block_z: sz,
                            coarse_area: c_area,
                            a_vol: ba.vol_full,
                            b_vol: bb.vol_full,
                        };
                        if best_coarse_hit.map_or(true, |prev| c_area > prev.coarse_area) {
                            *best_coarse_hit = Some(cand);
                        }
                        if c_area >= cfg.min_coarse_area {
                            let dup = out_hits.iter().any(|h| {
                                (h.block_x - sx).abs() < 32_000 && (h.block_z - sz).abs() < 32_000
                            });
                            if !dup {
                                out_hits.push(cand);
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn proposal_at_site(seed: u64, x: i32, z: i32, cfg: &MultiSearchConfig) -> (u64, i32, i32) {
    let b = cfg.biome;
    let large = cfg.large_biomes;
    let wr = b.wr_target(large, false);
    if b.river() {
        return crate::connectivity::local(seed, large, b, x, z, wr, true);
    }
    let step = if large { 64 } else { 24 };
    let stride = ((b.primary.cell_quarts(large) / (2.5 * step as f64)).round() as i32).clamp(2, 10);
    coarse_area(
        seed, large, b.dim, b.id, b.sample_y, x, z, step, 3, stride, 16_000,
    )
}

/// Runs exact 1:4 `MC-Measure`-identical flood-fill on a candidate and returns `ExactBiomeHit` if `>= min_area`.
pub fn verify_multi_candidate(
    sample_y: i32,
    hit: &MultiCrtHit,
    cfg: &MultiSearchConfig,
) -> Option<ExactBiomeHit> {
    let max_cells = if cfg.large_biomes { 200_000_000 } else { 20_000_000 };
    let res = measure_exact_bounded(
        hit.seed,
        cfg.large_biomes,
        cfg.biome.dim,
        cfg.biome.id,
        sample_y,
        hit.block_x,
        hit.block_z,
        max_cells,
        !cfg.unbounded,
    )?;
    if res.area_blocks >= cfg.min_report_area {
        Some(res)
    } else {
        None
    }
}

#[derive(Debug)]
pub struct MultiAudit {
    pub q: f32,
    pub pass_s0: bool,
    pub best_0a: f32,
    pub n_0a: usize,
    pub best_a_vol: f32,
    pub best_b_vol: f32,
    pub pass_a: bool,
    pub pass_b: bool,
    pub crt_recovered: bool,
    pub min_crt_dist: i64,
    pub target_oct0a: f32,
    pub target_oct0b: f32,
}

/// Computes exact Stage-0 L2 score for any `NoiseKind` + `GateMode` (bit-identical to GPU `eval_exact_l2_multi`).
pub fn multi_l2_score(seed: u64, noise: NoiseKind, mode: GateMode, large: bool) -> f32 {
    let first = noise.first_octave(large);
    let (offs, ws) = noise.stage0_layout();
    let h0 = step_fork_state(HASH_OCTAVE[(first + offs[0] as i32 + 12) as usize]);
    let h1 = step_fork_state(HASH_OCTAVE[(first + offs[1] as i32 + 12) as usize]);
    let h2 = step_fork_state(HASH_OCTAVE[(first + offs[2] as i32 + 12) as usize]);
    let (fa, fb) = seed_to_noise_forks(seed, noise, large);
    let fas = step_fork_state(fa);
    let fbs = step_fork_state(fb);
    let perr = |yo: f32| match mode {
        GateMode::MidBandFlat => yo.min(1.0 - yo),
        _ => yo - 0.5,
    };
    let d0a = perr(octave_yo_mod1_direct(fas, h0));
    let d1a = perr(octave_yo_mod1_direct(fas, h1));
    let d0b = perr(octave_yo_mod1_direct(fbs, h0));
    let d1b = perr(octave_yo_mod1_direct(fbs, h1));
    let mut q = ws[0] * (d0a * d0a + d0b * d0b) + ws[1] * (d1a * d1a + d1b * d1b);
    if ws[2] > 0.0 {
        let d2a = perr(octave_yo_mod1_direct(fas, h2));
        let d2b = perr(octave_yo_mod1_direct(fbs, h2));
        q += ws[2] * (d2a * d2a + d2b * d2b);
    }
    q
}

/// Audits a single known WR seed through every stage of the generalized pipeline (`S0 -> 0A -> A -> B -> CRT`),
/// reporting exact pass/fail per stage AND the true primary A/B values at `(target_x, target_z)`.
pub fn audit_multi_seed(seed: u64, target_x: i32, target_z: i32, cfg: &MultiSearchConfig) -> MultiAudit {
    let biome = cfg.biome;
    let noise = biome.primary;
    let q = multi_l2_score(seed, noise, biome.mode, cfg.large_biomes);
    let pass_s0 = q < cfg.q_max;

    let cell_a = noise.cell_quarts(cfg.large_biomes);
    let cell_b = cell_a / INPUT_FACTOR_B;
    let t_a = 256.0 * cell_a;
    let t_b = 256.0 * cell_b;
    let step_q = cell_a * 0.25;
    let dedup_dist = cell_a * 0.5;

    let specs_a = noise.build_specs(cfg.large_biomes, false);
    let specs_b = noise.build_specs(cfg.large_biomes, true);
    let (fa, fb) = seed_to_noise_forks(seed, noise, cfg.large_biomes);
    let octs_a: Vec<ImprovedNoise> = specs_a.iter().map(|s| ImprovedNoise::init(Xrsr::from_fork(fa, s.hash))).collect();
    let octs_b: Vec<ImprovedNoise> = specs_b.iter().map(|s| ImprovedNoise::init(Xrsr::from_fork(fb, s.hash))).collect();

    // Sample primary full A and full B right at target (x, z)
    let qx = target_x as f64 / 4.0;
    let qz = target_z as f64 / 4.0;
    let target_oct0a: f32 = octs_a.iter().zip(specs_a.iter())
        .map(|(o, s)| (o.sample_3d_f64(qx * s.input_factor, 0.0, qz * s.input_factor) * s.value_factor) as f32)
        .sum();
    let target_oct0b: f32 = octs_b.iter().zip(specs_b.iter())
        .map(|(o, s)| (o.sample_3d_f64(qx * s.input_factor, 0.0, qz * s.input_factor) * s.value_factor) as f32)
        .sum();

    // Scan 0A on CPU using exact same KERNEL_0A + NEG_GRAD / MidBandFlat logic as GPU
    let mut peaks_a = Vec::new();
    let mut best_0a = -100.0f32;
    let ny = octs_a[0].int_y0;
    let p = &octs_a[0].p;
    let half_mid = match biome.mode {
        GateMode::MidBandFlat => 0.5 * (biome.half_lo + biome.half_hi),
        GateMode::ExtremeLow => biome.half_hi,
        GateMode::ExtremeHigh => biome.half_lo,
    };

    match biome.mode {
        GateMode::ExtremeLow | GateMode::ExtremeHigh => {
            let flip = biome.mode == GateMode::ExtremeHigh;
            let map_g = |g: usize| if flip { NEG_GRAD[g] } else { g };
            let mut f = [[0.0f32; 256]; 4];
            for o in 0..256usize {
                let mut g = [0usize; 6];
                for dnz in 0..6 { g[dnz] = map_g((p[(o + dnz) & 255] & 15) as usize); }
                for j in 0..4usize {
                    let l = j >> 1;
                    let d = 2 + (j & 1);
                    let mut c = 0.0f32;
                    for dnz in 0..6 { c += KERNEL_0A[d][dnz][g[dnz]][l]; }
                    f[j][o] = c;
                }
            }
            for nx in 0..256usize {
                let p2 = p[(nx + 2) & 255] as usize;
                let p3 = p[(nx + 3) & 255] as usize;
                let a2 = p[(p2 + ny as usize) & 255] as usize;
                let b2 = p[(p2 + ny as usize + 1) & 255] as usize;
                let a3 = p[(p3 + ny as usize) & 255] as usize;
                let b3 = p[(p3 + ny as usize + 1) & 255] as usize;
                for nz in 0..256usize {
                    let gate = f[0][(a2 + nz) & 255] + f[1][(a3 + nz) & 255] + f[2][(b2 + nz) & 255] + f[3][(b3 + nz) & 255];
                    if gate < -12.0 { continue; }
                    let mut sc = gate;
                    for &d in &[0usize, 1, 4, 5] {
                        let px = p[(nx + d) & 255] as usize;
                        let o0 = p[(px + ny as usize) & 255] as usize + nz;
                        let o1 = p[(px + ny as usize + 1) & 255] as usize + nz;
                        for dnz in 0..6 {
                            sc += KERNEL_0A[d][dnz][map_g((p[(o0 + dnz) & 255] & 15) as usize)][0]
                                + KERNEL_0A[d][dnz][map_g((p[(o1 + dnz) & 255] & 15) as usize)][1];
                        }
                    }
                    if sc > best_0a { best_0a = sc; }
                    if sc > cfg.thresh_0a {
                        peaks_a.push(TilePeak { nx: nx as u8, nz: nz as u8, score: sc });
                    }
                }
            }
            peaks_a.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        }
        GateMode::MidBandFlat => {
            let target_p = half_mid / (specs_a[0].value_factor as f32).max(0.1);
            for gx in 0..64usize {
                let nx = gx * 4;
                for gz in 0..64usize {
                    let nz = gz * 4;
                    let mut err = 0.0f32;
                    for &ox in &[1.5f64, 3.5] {
                        for &oz in &[1.5f64, 3.5] {
                            let v = octs_a[0].sample_3d_f64(nx as f64 + ox - octs_a[0].xo, 0.0, nz as f64 + oz - octs_a[0].zo) as f32;
                            err += (v - target_p).abs();
                        }
                    }
                    let sc = 4.0 - err;
                    if sc > best_0a { best_0a = sc; }
                    if sc > cfg.thresh_0a {
                        peaks_a.push(TilePeak { nx: nx as u8, nz: nz as u8, score: sc });
                    }
                }
            }
            peaks_a.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        }
    }

    let mut basins_a = Vec::new();
    let mut best_a_vol = 0.0f32;
    for pk in peaks_a.iter().take(24) {
        let cx = (pk.nx as f64 + 2.5 - octs_a[0].xo) * cell_a;
        let cz = (pk.nz as f64 + 2.5 - octs_a[0].zo) * cell_a;
        if let Some(b) = eval_multi_basin(&octs_a, &specs_a, cx, cz, step_q, biome.mode, biome.half_lo, biome.half_hi, 0.01) {
            if b.vol_full > best_a_vol { best_a_vol = b.vol_full; }
            if b.vol_full >= cfg.min_a_vol {
                push_or_upgrade_multi(&mut basins_a, b, dedup_dist);
            }
        }
    }

    let mut peaks_b = Vec::new();
    scan_0b_tile_multi(&octs_b[0], biome.mode, cfg.thresh_0b, half_mid, specs_b[0].value_factor as f32, &mut peaks_b);
    let mut basins_b = Vec::new();
    let mut best_b_vol = 0.0f32;
    for pk in peaks_b.iter().take(32) {
        let cx = (pk.nx as f64 + 2.5 - octs_b[0].xo) * cell_b;
        let cz = (pk.nz as f64 + 2.5 - octs_b[0].zo) * cell_b;
        if let Some(b) = eval_multi_basin(&octs_b, &specs_b, cx, cz, step_q, biome.mode, biome.half_lo, biome.half_hi, 0.01) {
            if b.vol_full > best_b_vol { best_b_vol = b.vol_full; }
            if b.vol_full >= cfg.min_b_vol {
                push_or_upgrade_multi(&mut basins_b, b, dedup_dist);
            }
        }
    }

    basins_a.sort_unstable_by(|a, b| b.vol_full.total_cmp(&a.vol_full));
    basins_b.sort_unstable_by(|a, b| b.vol_full.total_cmp(&a.vol_full));

    let mut min_crt_dist = i64::MAX;
    let tol = if cfg.large_biomes { 64_000i64 } else { 24_000i64 };
    for ba in basins_a.iter().take(2) {
        let xa = ba.cx.rem_euclid(t_a);
        let za = ba.cz.rem_euclid(t_a);
        for bb in basins_b.iter().take(2) {
            if ba.vol_full + bb.vol_full < cfg.min_ab_vol { break; }
            let xb = bb.cx.rem_euclid(t_b);
            let zb = bb.cz.rem_euclid(t_b);
            let phi_x = 337.0 * (xb - xa) / t_a;
            let phi_z = 337.0 * (zb - za) / t_a;
            let rad_kx = (337.0 * (ba.rx + bb.rx + 10.0) / t_a).ceil().min(1.0) as i64;
            let rad_kz = (337.0 * (ba.rz + bb.rz + 10.0) / t_a).ceil().min(1.0) as i64;
            let kx_lo = (phi_x.floor() as i64) - rad_kx;
            let kx_hi = (phi_x.ceil() as i64) + rad_kx;
            let kz_lo = (phi_z.floor() as i64) - rad_kz;
            let kz_hi = (phi_z.ceil() as i64) + rad_kz;
            for kx in kx_lo..=kx_hi {
                let tx = center_mod_331(276 * kx);
                let wx_q = xa + (tx as f64) * t_a;
                let dx_ab = (wx_q - bb.cx).rem_euclid(t_b);
                let dx_s = if dx_ab > 0.5 * t_b { dx_ab - t_b } else { dx_ab };
                let mid_x_b = ((wx_q - 0.5 * dx_s) * 4.0).round() as i64;
                for kz in kz_lo..=kz_hi {
                    let tz = center_mod_331(276 * kz);
                    let wz_q = za + (tz as f64) * t_a;
                    let dz_ab = (wz_q - bb.cz).rem_euclid(t_b);
                    let dz_s = if dz_ab > 0.5 * t_b { dz_ab - t_b } else { dz_ab };
                    let mid_z_b = ((wz_q - 0.5 * dz_s) * 4.0).round() as i64;
                    let dist = (mid_x_b - target_x as i64).abs().max((mid_z_b - target_z as i64).abs());
                    if dist < min_crt_dist { min_crt_dist = dist; }
                }
            }
        }
    }

    MultiAudit {
        q,
        pass_s0,
        best_0a,
        n_0a: peaks_a.len(),
        best_a_vol,
        best_b_vol,
        pass_a: !basins_a.is_empty(),
        pass_b: !basins_b.is_empty(),
        crt_recovered: min_crt_dist <= tol,
        min_crt_dist,
        target_oct0a,
        target_oct0b,
    }
}

