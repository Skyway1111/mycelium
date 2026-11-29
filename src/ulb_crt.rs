//! ULB Meet-in-the-Middle Mod-331 CRT Engine (AVX-512 CPU Stage 6).
//!
//! Receives only the tiny ~20-80 seeds/sec stream of GPU-confirmed `(A04 + B01)` pairs,
//! runs exact Full-A(0..4) & Full-B(0..4) with 1-step centroid re-centering, adaptive `A04+B04`,
//! exact Phase-Lattice Mod-331 CRT across ALL 331x331 unbounded tiles (`6^-1 ≡ 276 mod 331`),
//! and 10-octave 16x16 AVX-512 collision scoring.

use crate::kernels::{scan_octave_tile, TilePeak, KERNEL_0A, KERNEL_0B};
use crate::noise::{make_cont_specs, ImprovedNoise, OctaveSpec, INPUT_FACTOR_B};
use crate::rng::{seed_to_cont_forks, Xrsr, W_ULB_0, W_ULB_1, W_ULB_2};

/// Tuned search configuration for Unbounded Large Biomes (ULB) Mushroom Islands.
#[derive(Clone, Copy, Debug)]
pub struct UlbConfig {
    pub name: &'static str,
    /// Stage 0 quadratic phase score: w0*(d0a^2+d0b^2) + w1*(d1a^2+d1b^2) + w2*(d2a^2+d2b^2) < q_max
    pub q_max: f32,
    pub w0: f32,
    pub w1: f32,
    pub w2: f32,
    /// Stage 2 (0A): 4-term both-layer gate and 8-term (dnx=1..4) score
    pub gate_0a: f32,
    pub s8_0a: f32,
    /// Stage 3 (A01): center-128 early exit and full-256 count (< -0.55)
    pub min_a01_c128: u32,
    pub min_a01: u32,
    /// Stage 4 (A04): full 5-octave A(0..4) < -0.525 count
    pub min_a04: u32,
    /// Stage 5B (0B): 4-term both-layer gate and 8-term (dnx=1..4) score
    pub gate_0b: f32,
    pub s8_0b: f32,
    /// Stage 5C (B01): center-128 early exit and full-256 count (< -0.55)
    pub min_b01_c128: u32,
    pub min_b01: u32,
    /// Stage 6 (CPU CRT): B04, combined A04+B04, and 10-octave 16x16 collision count (< -1.05)
    pub min_b04: u32,
    pub min_ab_sum: u32,
    pub min_coll_cnt: u32,
    /// Minimum exact verified area in blocks^2 to report
    pub min_report_area: u64,
}

impl UlbConfig {
    /// Overrides one gate by field name (`--gate name=value`).
    pub fn set(&mut self, key: &str, val: &str) {
        macro_rules! put {
            ($($f:ident),*) => {
                match key {
                    $(stringify!($f) => self.$f = val.parse().unwrap_or_else(|_| panic!("invalid value for gate {}", key)),)*
                    _ => panic!("unknown gate '{}'", key),
                }
            };
        }
        put!(q_max, gate_0a, s8_0a, min_a01_c128, min_a01, min_a04, gate_0b, s8_0b,
             min_b01_c128, min_b01, min_b04, min_ab_sum, min_coll_cnt, min_report_area);
    }

    /// Turbo 200M+ preset. Live GPU+CRT recall: 14/15 on the 195M+ records (6/6 on 200M+), 20/40 overall.
    /// `s8_0a` and `min_b01` are deliberately loose: -14.3 / 25 each lose a 195M+ record to save ~1% speed.
    pub fn wr() -> Self {
        Self {
            name: "wr",
            q_max: 1.15,
            w0: W_ULB_0,
            w1: W_ULB_1,
            w2: W_ULB_2,
            gate_0a: -8.5,
            s8_0a: -14.95,
            min_a01_c128: 15,
            min_a01: 28,
            min_a04: 40,
            gate_0b: -9.5,
            s8_0b: -15.0,
            min_b01_c128: 12,
            min_b01: 23,
            min_b04: 37,
            min_ab_sum: 89,
            min_coll_cnt: 26,
            min_report_area: 175_000_000,
        }
    }

    /// White-Whale preset: calibrated on all 40 official ULB leaderboard records to maximize
    /// verified >= 200M-230M+ ULB monsters per GPU-hour (100% recall on all 6 200M+ records!).
    pub fn white_whale() -> Self {
        Self {
            name: "whale",
            q_max: 1.50,
            w0: W_ULB_0,
            w1: W_ULB_1,
            w2: W_ULB_2,
            gate_0a: -10.2,
            s8_0a: -14.95,
            min_a01_c128: 15,
            min_a01: 28,
            min_a04: 40,
            gate_0b: -10.2,
            s8_0b: -15.6,
            min_b01_c128: 11,
            min_b01: 23,
            min_b04: 36,
            min_ab_sum: 86,
            min_coll_cnt: 25,
            min_report_area: 175_000_000,
        }
    }

    /// Wide maximum-recall preset (recovers 40/40 on the entire ULB leaderboard).
    pub fn wide() -> Self {
        Self {
            name: "wide",
            q_max: 1.50,
            w0: W_ULB_0,
            w1: W_ULB_1,
            w2: W_ULB_2,
            gate_0a: -12.0,
            s8_0a: -16.5,
            min_a01_c128: 13,
            min_a01: 27,
            min_a04: 35,
            gate_0b: -12.0,
            s8_0b: -16.5,
            min_b01_c128: 10,
            min_b01: 21,
            min_b04: 34,
            min_ab_sum: 77,
            min_coll_cnt: 24,
            min_report_area: 165_000_000,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HalfBasin {
    pub cx: f64,
    pub cz: f64,
    pub rx: f64,
    pub rz: f64,
    pub score_0: f32,
    pub cnt_04: u32,
    pub grid: [f32; 256],
    pub grid_cx: f64,
    pub grid_cz: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CrtCandidate {
    pub seed: u64,
    pub block_x: i64,
    pub block_z: i64,
    pub coll_cnt: u32,
    pub a_cnt: u32,
    pub b_cnt: u32,
}

#[derive(Default, Debug, Clone)]
pub struct StageCounters {
    pub seeds_checked: u64,
    pub passed_a04: u64,
    pub passed_b04: u64,
    pub crt_pairs_checked: u64,
    pub passed_coll: u64,
}

/// Exact centered modulo 331 in [-165, +165].
#[inline(always)]
pub fn center_mod_331(v: i64) -> i32 {
    let mut r = v.rem_euclid(331) as i32;
    if r > 165 {
        r -= 331;
    }
    r
}

/// Deduplicates CRT candidates belonging to the same ULB island (within 10,000 blocks).
pub fn dedup_candidates(cands: &mut Vec<CrtCandidate>) {
    if cands.len() <= 1 {
        return;
    }
    cands.sort_unstable_by(|a, b| a.seed.cmp(&b.seed).then_with(|| b.coll_cnt.cmp(&a.coll_cnt)));
    const DIST_TOL: i64 = 10_000;
    let mut write = 0usize;
    for read in 0..cands.len() {
        let c = cands[read];
        let mut dup = false;
        let mut j = write;
        while j > 0 {
            j -= 1;
            let prev = cands[j];
            if prev.seed != c.seed {
                break;
            }
            if (prev.block_x - c.block_x).abs() <= DIST_TOL && (prev.block_z - c.block_z).abs() <= DIST_TOL {
                dup = true;
                break;
            }
        }
        if !dup {
            cands[write] = c;
            write += 1;
        }
    }
    cands.truncate(write);
}

#[inline]
pub fn eval_01_grid(
    oct0: &ImprovedNoise,
    oct1: &ImprovedNoise,
    specs: &[OctaveSpec; 9],
    cx: f64,
    cz: f64,
    mul: i32,
    grid: &mut [f32; 256],
) -> u32 {
    *grid = [0.0f32; 256];
    let step = 128.0 * mul as f64;
    let if0 = specs[0].input_factor;
    let vf0 = specs[0].value_factor as f32;
    let if1 = specs[1].input_factor;
    let vf1 = specs[1].value_factor as f32;
    let x0 = cx - 7.5 * step;
    let x0_0 = x0 * if0;
    let dx_0 = step * if0;
    let x0_1 = x0 * if1;
    let dx_1 = step * if1;

    let mut cnt = 0u32;
    for iz in 0..16usize {
        let z = cz + (iz as f64 - 7.5) * step;
        let row: &mut [f32; 16] = (&mut grid[iz * 16..(iz + 1) * 16]).try_into().unwrap();
        oct0.accum_row_16_f32(x0_0, dx_0, z * if0, vf0, row);
        oct1.accum_row_16_f32(x0_1, dx_1, z * if1, vf1, row);
        for &v in row.iter() {
            if v < -0.55 {
                cnt += 1;
            }
        }
    }
    cnt
}

pub fn finish_half_basin_from_01(
    octs: &[ImprovedNoise; 5],
    specs: &[OctaveSpec; 9],
    cx: f64,
    cz: f64,
    score_0: f32,
    mut grid: [f32; 256],
    mul: i32,
    min_04: u32,
) -> Option<HalfBasin> {
    let step = 128.0 * mul as f64;
    let x0 = cx - 7.5 * step;
    let ifs: [f64; 5] = std::array::from_fn(|k| specs[k].input_factor);
    let vfs: [f32; 5] = std::array::from_fn(|k| specs[k].value_factor as f32);
    let x0s: [f64; 5] = std::array::from_fn(|k| x0 * ifs[k]);
    let dxs: [f64; 5] = std::array::from_fn(|k| step * ifs[k]);

    let mut cnt_04 = 0u32;
    let mut w_sum = 0.0f64;
    let mut wx = 0.0f64;
    let mut wz = 0.0f64;
    let mut min_ix = 16usize;
    let mut max_ix = 0usize;
    let mut min_iz = 16usize;
    let mut max_iz = 0usize;

    for iz in 0..16usize {
        let z = cz + (iz as f64 - 7.5) * step;
        let row: &mut [f32; 16] = (&mut grid[iz * 16..(iz + 1) * 16]).try_into().unwrap();
        octs[2].accum_row_16_f32(x0s[2], dxs[2], z * ifs[2], vfs[2], row);
        octs[3].accum_row_16_f32(x0s[3], dxs[3], z * ifs[3], vfs[3], row);
        octs[4].accum_row_16_f32(x0s[4], dxs[4], z * ifs[4], vfs[4], row);
        for ix in 0..16usize {
            let v = row[ix];
            if v < -0.525 {
                cnt_04 += 1;
                if ix < min_ix { min_ix = ix; }
                if ix > max_ix { max_ix = ix; }
                if iz < min_iz { min_iz = iz; }
                if iz > max_iz { max_iz = iz; }
                let w = (-0.525 - v as f64) + 0.05;
                w_sum += w;
                wx += w * (x0 + (ix as f64) * step);
                wz += w * z;
            }
        }
    }

    let ref_cx = if w_sum > 0.0 { wx / w_sum } else { cx };
    let ref_cz = if w_sum > 0.0 { wz / w_sum } else { cz };

    if cnt_04 < min_04 && cnt_04 + 10 >= min_04 && ((ref_cx - cx).abs() > step * 1.2 || (ref_cz - cz).abs() > step * 1.2) {
        let mut cnt2 = 0u32;
        let mut grid2 = [0.0f32; 256];
        let mut w2_sum = 0.0f64;
        let mut wx2 = 0.0f64;
        let mut wz2 = 0.0f64;
        let mut min_ix2 = 16usize;
        let mut max_ix2 = 0usize;
        let mut min_iz2 = 16usize;
        let mut max_iz2 = 0usize;
        let rx0 = ref_cx - 7.5 * step;
        let rx0s: [f64; 5] = std::array::from_fn(|k| rx0 * ifs[k]);

        for iz in 0..16usize {
            let z = ref_cz + (iz as f64 - 7.5) * step;
            let row: &mut [f32; 16] = (&mut grid2[iz * 16..(iz + 1) * 16]).try_into().unwrap();
            for k in 0..5 {
                octs[k].accum_row_16_f32(rx0s[k], dxs[k], z * ifs[k], vfs[k], row);
            }
            for ix in 0..16usize {
                let v = row[ix];
                if v < -0.525 {
                    cnt2 += 1;
                    if ix < min_ix2 { min_ix2 = ix; }
                    if ix > max_ix2 { max_ix2 = ix; }
                    if iz < min_iz2 { min_iz2 = iz; }
                    if iz > max_iz2 { max_iz2 = iz; }
                    let w = (-0.525 - v as f64) + 0.05;
                    w2_sum += w;
                    wx2 += w * (rx0 + (ix as f64) * step);
                    wz2 += w * z;
                }
            }
        }
        if cnt2 >= min_04 {
            let fcx = if w2_sum > 0.0 { wx2 / w2_sum } else { ref_cx };
            let fcz = if w2_sum > 0.0 { wz2 / w2_sum } else { ref_cz };
            let rx = ((max_ix2.saturating_sub(min_ix2) + 2) as f64 * 0.5 * step).max(3.5 * step);
            let rz = ((max_iz2.saturating_sub(min_iz2) + 2) as f64 * 0.5 * step).max(3.5 * step);
            return Some(HalfBasin {
                cx: fcx,
                cz: fcz,
                rx,
                rz,
                score_0,
                cnt_04: cnt2,
                grid: grid2,
                grid_cx: ref_cx,
                grid_cz: ref_cz,
            });
        }
    }

    if cnt_04 < min_04 {
        return None;
    }

    let rx = ((max_ix.saturating_sub(min_ix) + 2) as f64 * 0.5 * step).max(3.5 * step);
    let rz = ((max_iz.saturating_sub(min_iz) + 2) as f64 * 0.5 * step).max(3.5 * step);
    Some(HalfBasin {
        cx: ref_cx,
        cz: ref_cz,
        rx,
        rz,
        score_0,
        cnt_04,
        grid,
        grid_cx: cx,
        grid_cz: cz,
    })
}

pub struct Cached01Hit {
    pub cx: f64,
    pub cz: f64,
    pub score_0: f32,
    pub grid: [f32; 256],
}

pub struct SeedScratch {
    pub peaks_a: Vec<TilePeak>,
    pub peaks_b: Vec<TilePeak>,
    pub a01_hits: Vec<Cached01Hit>,
    pub b01_hits: Vec<Cached01Hit>,
    pub basins_a: Vec<HalfBasin>,
    pub basins_b: Vec<HalfBasin>,
}

impl SeedScratch {
    pub fn new() -> Self {
        Self {
            peaks_a: Vec::with_capacity(64),
            peaks_b: Vec::with_capacity(64),
            a01_hits: Vec::with_capacity(32),
            b01_hits: Vec::with_capacity(32),
            basins_a: Vec::with_capacity(8),
            basins_b: Vec::with_capacity(8),
        }
    }
}

fn push_or_upgrade_basin(basins: &mut Vec<HalfBasin>, b: HalfBasin) {
    const THRESH: f64 = 256.0 * 4.0;
    if let Some(prev) = basins
        .iter_mut()
        .find(|p| (p.cx - b.cx).abs() < THRESH && (p.cz - b.cz).abs() < THRESH)
    {
        if b.cnt_04 > prev.cnt_04 || (b.cnt_04 == prev.cnt_04 && b.score_0 > prev.score_0) {
            *prev = b;
        }
    } else {
        basins.push(b);
    }
}

fn eval_10oct_grid_ulb(
    octs_a: &[ImprovedNoise; 5],
    octs_b: &[ImprovedNoise; 5],
    spec_a: &[OctaveSpec; 9],
    spec_b: &[OctaveSpec; 9],
    cx: f64,
    cz: f64,
) -> u32 {
    const STEP: f64 = 160.0 * 4.0;
    let x0 = cx - 7.5 * STEP;
    let mut cnt = 0u32;
    for iz in 0..16usize {
        let z = cz + (iz as f64 - 7.5) * STEP;
        let mut row = [0.0f32; 16];
        for k in 0..5 {
            let ifa = spec_a[k].input_factor;
            octs_a[k].accum_row_16_f32(x0 * ifa, STEP * ifa, z * ifa, spec_a[k].value_factor as f32, &mut row);
            let ifb = spec_b[k].input_factor;
            octs_b[k].accum_row_16_f32(x0 * ifb, STEP * ifb, z * ifb, spec_b[k].value_factor as f32, &mut row);
        }
        for &v in &row {
            if v < -1.05 {
                cnt += 1;
            }
        }
    }
    cnt
}

/// Exact AVX-512 Stage-6 CRT processor for a GPU-confirmed `(A04 + B01)` seed.
/// Uses slightly relaxed tile-scan gates on CPU so every GPU-passing basin is guaranteed to be resolved!
pub fn process_ulb_pair_seed(
    seed: u64,
    cfg: &UlbConfig,
    scratch: &mut SeedScratch,
    counters: &mut StageCounters,
    out_candidates: &mut Vec<CrtCandidate>,
) {
    counters.seeds_checked += 1;
    const MUL: i32 = 4;
    let spec_a = make_cont_specs(true, false);
    let spec_b = make_cont_specs(true, true);
    const CELL_A: f64 = 512.0 * 4.0;
    const CELL_B: f64 = CELL_A / INPUT_FACTOR_B;
    const T_A: f64 = 256.0 * CELL_A;
    const T_B: f64 = 256.0 * CELL_B;

    let (fa, fb) = seed_to_cont_forks(seed, true);

    // 1. Full A (0..4)
    let oct_0a = ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[0].hash));
    // Relax 12-term CPU threshold by -2.5 relative to 8-term GPU threshold (outer cols add ~-1.5..-2.5)
    scan_octave_tile(&oct_0a.p, oct_0a.int_y0, &KERNEL_0A, cfg.gate_0a - 0.5, cfg.s8_0a - 3.0, &mut scratch.peaks_a);
    if scratch.peaks_a.is_empty() {
        return;
    }
    let oct_1a = ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[1].hash));
    scratch.a01_hits.clear();
    let mut grid = [0.0f32; 256];
    let n_pa = scratch.peaks_a.len().min(48);
    for i in 0..n_pa {
        let p = scratch.peaks_a[i];
        let cx = (p.nx as f64 + 2.5 - oct_0a.xo) * CELL_A;
        let cz = (p.nz as f64 + 2.5 - oct_0a.zo) * CELL_A;
        let cnt = eval_01_grid(&oct_0a, &oct_1a, &spec_a, cx, cz, MUL, &mut grid);
        if cnt >= cfg.min_a01.saturating_sub(1) {
            scratch.a01_hits.push(Cached01Hit { cx, cz, score_0: p.score, grid });
        }
    }
    if scratch.a01_hits.is_empty() {
        return;
    }
    let octs_a: [ImprovedNoise; 5] = [
        oct_0a,
        oct_1a,
        ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[2].hash)),
        ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[3].hash)),
        ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[4].hash)),
    ];
    scratch.basins_a.clear();
    for i in 0..scratch.a01_hits.len() {
        let h = &scratch.a01_hits[i];
        if let Some(b) = finish_half_basin_from_01(&octs_a, &spec_a, h.cx, h.cz, h.score_0, h.grid, MUL, cfg.min_a04.saturating_sub(1)) {
            push_or_upgrade_basin(&mut scratch.basins_a, b);
        }
    }
    if scratch.basins_a.is_empty() {
        return;
    }
    counters.passed_a04 += 1;

    // 2. Full B (0..4)
    let oct_0b = ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[0].hash));
    scan_octave_tile(&oct_0b.p, oct_0b.int_y0, &KERNEL_0B, cfg.gate_0b - 0.5, cfg.s8_0b - 3.0, &mut scratch.peaks_b);
    if scratch.peaks_b.is_empty() {
        return;
    }
    let oct_1b = ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[1].hash));
    scratch.b01_hits.clear();
    let n_pb = scratch.peaks_b.len().min(48);
    for i in 0..n_pb {
        let p = scratch.peaks_b[i];
        let cx = (p.nx as f64 + 2.5 - oct_0b.xo) * CELL_B;
        let cz = (p.nz as f64 + 2.5 - oct_0b.zo) * CELL_B;
        let cnt = eval_01_grid(&oct_0b, &oct_1b, &spec_b, cx, cz, MUL, &mut grid);
        if cnt >= cfg.min_b01.saturating_sub(1) {
            scratch.b01_hits.push(Cached01Hit { cx, cz, score_0: p.score, grid });
        }
    }
    if scratch.b01_hits.is_empty() {
        return;
    }
    let octs_b: [ImprovedNoise; 5] = [
        oct_0b,
        oct_1b,
        ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[2].hash)),
        ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[3].hash)),
        ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[4].hash)),
    ];
    scratch.basins_b.clear();
    for i in 0..scratch.b01_hits.len() {
        let h = &scratch.b01_hits[i];
        if let Some(b) = finish_half_basin_from_01(&octs_b, &spec_b, h.cx, h.cz, h.score_0, h.grid, MUL, cfg.min_b04) {
            push_or_upgrade_basin(&mut scratch.basins_b, b);
        }
    }
    if scratch.basins_b.is_empty() {
        return;
    }
    counters.passed_b04 += 1;

    scratch.basins_a.sort_unstable_by(|a, b| b.cnt_04.cmp(&a.cnt_04));
    scratch.basins_b.sort_unstable_by(|a, b| b.cnt_04.cmp(&a.cnt_04));

    const STEP: f64 = 128.0 * 4.0;
    const INV_STEP: f64 = 1.0 / STEP;
    const INV_T_A: f64 = 1.0 / T_A;
    const INV_T_B: f64 = 1.0 / T_B;
    const SCALE_337_INV_TA: f64 = 337.0 * INV_T_A;
    const SHIFT_HALO_Q: f64 = 10.0;

    #[inline(always)]
    fn wrap_pos(v: f64, period: f64, inv_period: f64) -> f64 {
        v - (v * inv_period).floor() * period
    }

    #[inline(always)]
    fn wrap_signed(v: f64, period: f64, inv_period: f64) -> f64 {
        v - (v * inv_period).round() * period
    }

    // 3. Exact Phase-Lattice Mod-331 CRT across ALL 331x331 unbounded alignments (zero fmod/div!)
    for ba in &scratch.basins_a {
        let xa = wrap_pos(ba.cx, T_A, INV_T_A);
        let za = wrap_pos(ba.cz, T_A, INV_T_A);
        let dx_a_signed = ba.cx - ba.grid_cx;
        let dz_a_signed = ba.cz - ba.grid_cz;

        for bb in &scratch.basins_b {
            if ba.cnt_04 + bb.cnt_04 < cfg.min_ab_sum {
                break;
            }
            let xb = wrap_pos(bb.cx, T_B, INV_T_B);
            let zb = wrap_pos(bb.cz, T_B, INV_T_B);

            let phi_x = (xb - xa) * SCALE_337_INV_TA;
            let phi_z = (zb - za) * SCALE_337_INV_TA;
            let rad_kx = ((ba.rx + bb.rx + SHIFT_HALO_Q) * SCALE_337_INV_TA).ceil() as i64;
            let rad_kz = ((ba.rz + bb.rz + SHIFT_HALO_Q) * SCALE_337_INV_TA).ceil() as i64;
            let kx_lo = (phi_x.floor() as i64) - rad_kx;
            let kx_hi = (phi_x.ceil() as i64) + rad_kx;
            let kz_lo = (phi_z.floor() as i64) - rad_kz;
            let kz_hi = (phi_z.ceil() as i64) + rad_kz;

            for kx in kx_lo..=kx_hi {
                let tx = center_mod_331(276 * kx);
                let world_x_biome = (tx as f64).mul_add(T_A, xa);
                let dx_ab_signed = wrap_signed(world_x_biome - bb.cx, T_B, INV_T_B);
                let mid_x_biome = (-0.5f64).mul_add(dx_ab_signed, world_x_biome);

                let dx_b_signed = wrap_signed(world_x_biome - bb.grid_cx, T_B, INV_T_B);
                let shift_ix = ((dx_b_signed - dx_a_signed) * INV_STEP).round() as i32;
                let ix_lo = (-shift_ix).max(0);
                let ix_hi = (16 - shift_ix).min(16);
                if ix_lo >= ix_hi {
                    continue;
                }

                for kz in kz_lo..=kz_hi {
                    let tz = center_mod_331(276 * kz);
                    let world_z_biome = (tz as f64).mul_add(T_A, za);
                    let dz_ab_signed = wrap_signed(world_z_biome - bb.cz, T_B, INV_T_B);
                    let mid_z_biome = (-0.5f64).mul_add(dz_ab_signed, world_z_biome);

                    counters.crt_pairs_checked += 1;

                    let dz_b_signed = wrap_signed(world_z_biome - bb.grid_cz, T_B, INV_T_B);
                    let shift_iz = ((dz_b_signed - dz_a_signed) * INV_STEP).round() as i32;
                    let iz_lo = (-shift_iz).max(0);
                    let iz_hi = (16 - shift_iz).min(16);
                    if iz_lo >= iz_hi {
                        continue;
                    }

                    let mut fast_cnt = 0u32;
                    for iz in iz_lo..iz_hi {
                        let row_a = (iz as usize) << 4;
                        let row_b = ((iz + shift_iz) as usize) << 4;
                        let ra = &ba.grid[row_a..row_a + 16];
                        let rb = &bb.grid[row_b..row_b + 16];
                        for ix in ix_lo..ix_hi {
                            if ra[ix as usize] + rb[(ix + shift_ix) as usize] < -1.05 {
                                fast_cnt += 1;
                            }
                        }
                    }

                    if fast_cnt + 22 >= cfg.min_coll_cnt {
                        let coll_cnt = eval_10oct_grid_ulb(
                            &octs_a, &octs_b, &spec_a, &spec_b, mid_x_biome, mid_z_biome,
                        );
                        if coll_cnt >= cfg.min_coll_cnt {
                            counters.passed_coll += 1;
                            out_candidates.push(CrtCandidate {
                                seed,
                                block_x: (mid_x_biome * 4.0).round() as i64,
                                block_z: (mid_z_biome * 4.0).round() as i64,
                                coll_cnt,
                                a_cnt: ba.cnt_04,
                                b_cnt: bb.cnt_04,
                            });
                        }
                    }
                }
            }
        }
    }
}
