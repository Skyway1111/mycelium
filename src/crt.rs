//! Meet-in-the-Middle Full-A x Full-B Chinese Remainder Theorem (mod 331) Collision Engine.
//!
//! - Uses fixed-(Y,Z) affine 16-wide AVX-512 row evaluation (`accum_row_16_f32`)
//! - Retains A01/B01 grids into A04/B04 refinement (5 octave-grid evals instead of 7 per surviving peak)
//! - Uses exact phase-lattice enumeration `|k - 337*(x_B - x_A)/T_A| <= ceil(337*(r_A + r_B)/T_A)`
//!   so compact pairs test fewer alignments and elongated/eccentric pairs (like SB #69) are never clipped!

use crate::kernels::{scan_octave_tile, TilePeak, KERNEL_0A, KERNEL_0B};
use crate::noise::{make_cont_specs, ImprovedNoise, OctaveSpec, INPUT_FACTOR_B};
use crate::rng::{seed_to_cont_forks, Xrsr};

/// Configurable search profile for the Meet-in-the-Middle CRT pipeline.
#[derive(Clone, Copy, Debug)]
pub struct SearchConfig {
    pub large_biomes: bool,
    pub unbounded: bool,
    /// L2 crunchiness threshold: 0.35*(d0A^2+d0B^2) + 0.11*(d1A^2+d1B^2) + 0.04*(d2A^2+d2B^2) < q_max
    pub q_max: f32,
    /// Stage 1A: 0A 6x6x2 kernel score threshold (WRs are -12.0 to -16.5)
    pub thresh_0a: f32,
    /// Stage 1B: A(0..1) < -0.55 count out of 256 (WRs are 32..50)
    pub min_a01_cnt: u32,
    /// Stage 1B: Full A(0..4) < -0.525 count out of 256 (WRs are 45..61)
    pub min_a04_cnt: u32,
    /// Stage 2B: 0B 6x6x2 kernel score threshold (WRs are -12.3 to -17.0)
    pub thresh_0b: f32,
    /// Stage 2B: B(0..1) < -0.55 count out of 256 (WRs are 29..44)
    pub min_b01_cnt: u32,
    /// Stage 2B: Full B(0..4) < -0.525 count out of 256 (WRs are 43..62)
    pub min_b04_cnt: u32,
    /// Combined A(0..4) + B(0..4) count gate (WRs are 99..116)
    pub min_ab_sum: u32,
    /// CRT collision 10-octave (0..4 A+B) 16x16 count < -1.05 gate (step 160*mul => 1pt = 0.4096m SB)
    pub min_coll_cnt: u32,
    /// Minimum exact verified area in blocks^2 to report
    pub min_report_area: u64,
}

impl SearchConfig {
    /// WR-hunter defaults calibrated for 100% recall on all 5 active category WRs.
    pub fn wr_default(large_biomes: bool, unbounded: bool) -> Self {
        let mul = if large_biomes { 16 } else { 1 };
        Self {
            large_biomes,
            unbounded,
            q_max: 0.0025,
            thresh_0a: -16.8,
            min_a01_cnt: 28,
            min_a04_cnt: 42,
            thresh_0b: -17.5,
            min_b01_cnt: 26,
            min_b04_cnt: 40,
            min_ab_sum: 92,
            min_coll_cnt: 26,
            min_report_area: if unbounded { 11_500_000 * mul } else { 10_500_000 * mul },
        }
    }

    /// Relaxed profile for fast demos/calibration (finds 7.5m+ SB / 120m+ LB islands in seconds).
    pub fn fast_demo(large_biomes: bool, unbounded: bool) -> Self {
        let mul = if large_biomes { 16 } else { 1 };
        Self {
            large_biomes,
            unbounded,
            q_max: 0.0040,
            thresh_0a: -17.5,
            min_a01_cnt: 22,
            min_a04_cnt: 34,
            thresh_0b: -18.2,
            min_b01_cnt: 20,
            min_b04_cnt: 32,
            min_ab_sum: 72,
            min_coll_cnt: 20,
            min_report_area: 7_500_000 * mul,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HalfBasin {
    pub cx: f64,
    pub cz: f64,
    /// Conservative basin half-extents in 1:4 biome units (for exact phase-lattice enumeration)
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
    pub seeds_crunchy: u64,
    pub passed_0a_seeds: u64,
    pub passed_a01_seeds: u64,
    pub passed_a04_seeds: u64,
    pub passed_b04_seeds: u64,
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

/// Deduplicates CRT candidates belonging to the same island (same seed, within ~1.2 cells) keeping strongest `coll_cnt`.
pub fn dedup_candidates(cands: &mut Vec<CrtCandidate>, large: bool) {
    if cands.len() <= 1 {
        return;
    }
    cands.sort_unstable_by(|a, b| a.seed.cmp(&b.seed).then_with(|| b.coll_cnt.cmp(&a.coll_cnt)));
    let dist_tol: i64 = if large { 10_000 } else { 2_500 };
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
            if (prev.block_x - c.block_x).abs() <= dist_tol && (prev.block_z - c.block_z).abs() <= dist_tol {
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

/// Evaluates octaves 0..1 into `grid` (16-wide AVX-512) and returns count `< -0.55`.
/// Retaining `grid` lets `finish_half_basin_from_01` add only octaves 2..4 (5 octave-grid evals instead of 7!).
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
    for (iz, row) in grid.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let z = cz + (iz as f64 - 7.5) * step;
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

/// Finishes a half-basin from an ALREADY-EVALUATED `0..1` grid by adding only octaves `2..4` (with 1-step re-centering).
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

    for (iz, row) in grid.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let z = cz + (iz as f64 - 7.5) * step;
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

    // 1-step centroid re-centering for eccentric basins (catches USB #77 & ULB #81)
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

        for (iz, row) in grid2.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let z = ref_cz + (iz as f64 - 7.5) * step;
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
            let rx = half_extent(fcx, rx0, min_ix2, max_ix2, step);
            let rz = half_extent(fcz, ref_cz - 7.5 * step, min_iz2, max_iz2, step);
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

    let rx = half_extent(ref_cx, x0, min_ix, max_ix, step);
    let rz = half_extent(ref_cz, cz - 7.5 * step, min_iz, max_iz, step);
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

/// Half-extent around centroid `c` that covers grid cells `lo..=hi` (grid origin `origin`):
/// the bounding-box half-width + 1 step, widened when the centroid is off-center; >= 3.5 steps.
fn half_extent(c: f64, origin: f64, lo: usize, hi: usize, step: f64) -> f64 {
    let (left, right) = (origin + lo as f64 * step, origin + hi as f64 * step);
    let bbox = (hi.saturating_sub(lo) + 2) as f64 * 0.5 * step;
    bbox.max((c - left).max(right - c) + 0.5 * step).max(3.5 * step)
}

/// Evaluates 0..1 then 2..4 in one shot (used for GPU-promoted A hits).
pub fn evaluate_half_basin(
    octs: &[ImprovedNoise; 5],
    specs: &[OctaveSpec; 9],
    cx: f64,
    cz: f64,
    score_0: f32,
    mul: i32,
    min_01: u32,
    min_04: u32,
) -> Option<HalfBasin> {
    let mut grid = [0.0f32; 256];
    let cnt_01 = eval_01_grid(&octs[0], &octs[1], specs, cx, cz, mul, &mut grid);
    if cnt_01 < min_01 {
        return None;
    }
    finish_half_basin_from_01(octs, specs, cx, cz, score_0, grid, mul, min_04)
}

/// Suppresses adjacent 256-wrapped lattice peaks within Chebyshev distance <= 1 into reusable `out`.
pub fn deduplicate_peaks_into(peaks: &[TilePeak], max_keep: usize, out: &mut Vec<TilePeak>) {
    out.clear();
    for &p in peaks {
        let mut near = false;
        for k in out.iter() {
            let ux = p.nx.wrapping_sub(k.nx);
            let uz = p.nz.wrapping_sub(k.nz);
            let dx = ux.min(ux.wrapping_neg());
            let dz = uz.min(uz.wrapping_neg());
            if dx <= 1 && dz <= 1 {
                near = true;
                break;
            }
        }
        if !near {
            out.push(p);
            if out.len() >= max_keep {
                break;
            }
        }
    }
}

/// Stored 0..1 hit carrying its precomputed 16x16 grid into 2..4 refinement (saves 2 octave-grid evals/hit!).
pub struct Cached01Hit {
    pub cx: f64,
    pub cz: f64,
    pub score_0: f32,
    pub grid: [f32; 256],
}

/// Reusable scratch buffers for zero-allocation per-seed processing on CPU threads.
pub struct SeedScratch {
    pub peaks_a: Vec<TilePeak>,
    pub peaks_a_dedup: Vec<TilePeak>,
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
            peaks_a_dedup: Vec::with_capacity(16),
            peaks_b: Vec::with_capacity(64),
            a01_hits: Vec::with_capacity(16),
            b01_hits: Vec::with_capacity(32),
            basins_a: Vec::with_capacity(8),
            basins_b: Vec::with_capacity(8),
        }
    }
}

pub fn push_or_upgrade_basin(basins: &mut Vec<HalfBasin>, b: HalfBasin, mul: i32) {
    let thresh = 256.0 * mul as f64;
    if let Some(prev) = basins
        .iter_mut()
        .find(|p| (p.cx - b.cx).abs() < thresh && (p.cz - b.cz).abs() < thresh)
    {
        if b.cnt_04 > prev.cnt_04 || (b.cnt_04 == prev.cnt_04 && b.score_0 > prev.score_0) {
            *prev = b;
        }
    } else {
        basins.push(b);
    }
}

/// Runs Stages 1A -> 1B -> 2B -> 3 (CRT collision) on a single crunchy seed.
pub fn process_crunchy_seed(
    seed: u64,
    cfg: &SearchConfig,
    scratch: &mut SeedScratch,
    counters: &mut StageCounters,
    out_candidates: &mut Vec<CrtCandidate>,
) {
    counters.seeds_crunchy += 1;
    let mul = if cfg.large_biomes { 4 } else { 1 };
    let spec_a = make_cont_specs(cfg.large_biomes, false);
    let spec_b = make_cont_specs(cfg.large_biomes, true);
    let cell_a = 512.0 * mul as f64;
    let cell_b = cell_a / INPUT_FACTOR_B;
    let t_a = 256.0 * cell_a;
    let t_b = 256.0 * cell_b;

    let (fa, fb) = seed_to_cont_forks(seed, cfg.large_biomes);

    let oct_0a = ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[0].hash));
    scan_octave_tile(&oct_0a.p, oct_0a.int_y0, &KERNEL_0A, -12.0, cfg.thresh_0a, &mut scratch.peaks_a);
    if scratch.peaks_a.is_empty() {
        return;
    }
    counters.passed_0a_seeds += 1;
    deduplicate_peaks_into(&scratch.peaks_a, 12, &mut scratch.peaks_a_dedup);

    let oct_1a = ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[1].hash));
    scratch.a01_hits.clear();
    let mut grid = [0.0f32; 256];
    for p in &scratch.peaks_a_dedup {
        let cx = (p.nx as f64 + 2.5 - oct_0a.xo) * cell_a;
        let cz = (p.nz as f64 + 2.5 - oct_0a.zo) * cell_a;
        let cnt = eval_01_grid(&oct_0a, &oct_1a, &spec_a, cx, cz, mul, &mut grid);
        if cnt >= cfg.min_a01_cnt {
            scratch.a01_hits.push(Cached01Hit { cx, cz, score_0: p.score, grid });
        }
    }
    if scratch.a01_hits.is_empty() {
        return;
    }
    counters.passed_a01_seeds += 1;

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
        if let Some(b) = finish_half_basin_from_01(&octs_a, &spec_a, h.cx, h.cz, h.score_0, h.grid, mul, cfg.min_a04_cnt) {
            push_or_upgrade_basin(&mut scratch.basins_a, b, mul);
        }
    }
    if scratch.basins_a.is_empty() {
        return;
    }
    counters.passed_a04_seeds += 1;

    finish_seed_from_a_basins(seed, fb, &octs_a, &spec_a, &spec_b, t_a, t_b, cell_b, mul, cfg, scratch, counters, out_candidates);
}

/// Runs Stage 2B (Single-Tile B scan + retained-grid Full B 0..4) and Stage 3 (Exact Phase-Lattice Mod-331 CRT)
/// for a seed whose elite Full-A basins are already in `scratch.basins_a`.
pub fn finish_seed_from_a_basins(
    seed: u64,
    fb: crate::rng::ForkHash,
    octs_a: &[ImprovedNoise; 5],
    spec_a: &[OctaveSpec; 9],
    spec_b: &[OctaveSpec; 9],
    t_a: f64,
    t_b: f64,
    cell_b: f64,
    mul: i32,
    cfg: &SearchConfig,
    scratch: &mut SeedScratch,
    counters: &mut StageCounters,
    out_candidates: &mut Vec<CrtCandidate>,
) {
    let oct_0b = ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[0].hash));
    scan_octave_tile(&oct_0b.p, oct_0b.int_y0, &KERNEL_0B, -13.5, cfg.thresh_0b - 1.0, &mut scratch.peaks_b);
    if scratch.peaks_b.is_empty() {
        return;
    }
    let n_pb = scratch.peaks_b.len().min(48);

    let oct_1b = ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[1].hash));
    scratch.b01_hits.clear();
    let mut grid = [0.0f32; 256];
    for i in 0..n_pb {
        let p = scratch.peaks_b[i];
        let cx = (p.nx as f64 + 2.5 - oct_0b.xo) * cell_b;
        let cz = (p.nz as f64 + 2.5 - oct_0b.zo) * cell_b;
        let cnt = eval_01_grid(&oct_0b, &oct_1b, spec_b, cx, cz, mul, &mut grid);
        if cnt >= cfg.min_b01_cnt {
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
        if let Some(b) = finish_half_basin_from_01(&octs_b, spec_b, h.cx, h.cz, h.score_0, h.grid, mul, cfg.min_b04_cnt) {
            push_or_upgrade_basin(&mut scratch.basins_b, b, mul);
        }
    }
    if scratch.basins_b.is_empty() {
        return;
    }
    counters.passed_b04_seeds += 1;

    pair_basins_crt(
        seed, octs_a, &octs_b, spec_a, spec_b, t_a, t_b, mul,
        cfg.unbounded, cfg.min_ab_sum, cfg.min_coll_cnt,
        scratch, counters, out_candidates,
    );
}

/// Exact Phase-Lattice Mod-331 CRT (`6^-1 ≡ 276 mod 331`) + 16×16 shifted-grid fast-gate + 10-octave
/// collision scoring. Shared by both standard Mushroom CRT (`crt.rs`) and ULB Stage-6 (`ulb_crt.rs`).
#[allow(clippy::too_many_arguments)]
pub fn pair_basins_crt(
    seed: u64,
    octs_a: &[ImprovedNoise; 5],
    octs_b: &[ImprovedNoise; 5],
    spec_a: &[OctaveSpec; 9],
    spec_b: &[OctaveSpec; 9],
    t_a: f64,
    t_b: f64,
    mul: i32,
    unbounded: bool,
    min_ab_sum: u32,
    min_coll_cnt: u32,
    scratch: &mut SeedScratch,
    counters: &mut StageCounters,
    out_candidates: &mut Vec<CrtCandidate>,
) {
    scratch.basins_a.sort_unstable_by(|a, b| b.cnt_04.cmp(&a.cnt_04));
    scratch.basins_b.sort_unstable_by(|a, b| b.cnt_04.cmp(&a.cnt_04));

    let step = 128.0 * mul as f64;
    let inv_step = 1.0 / step;
    let inv_t_a = 1.0 / t_a;
    let inv_t_b = 1.0 / t_b;
    let scale_337_inv_ta = 337.0 * inv_t_a;
    let border_blocks = 30_000_000.0f64;
    let shift_halo_q = 10.0f64; // proven Bernstein shift bound < 9.673 quarts
    let use_fast_gate = min_coll_cnt > 22;

    #[inline(always)]
    fn wrap_pos(v: f64, period: f64, inv_period: f64) -> f64 {
        v - (v * inv_period).floor() * period
    }

    #[inline(always)]
    fn wrap_signed(v: f64, period: f64, inv_period: f64) -> f64 {
        v - (v * inv_period).round() * period
    }

    for ba in &scratch.basins_a {
        let xa = wrap_pos(ba.cx, t_a, inv_t_a);
        let za = wrap_pos(ba.cz, t_a, inv_t_a);
        let dx_a_signed = ba.cx - ba.grid_cx;
        let dz_a_signed = ba.cz - ba.grid_cz;

        for bb in &scratch.basins_b {
            if ba.cnt_04 + bb.cnt_04 < min_ab_sum {
                break;
            }
            let xb = wrap_pos(bb.cx, t_b, inv_t_b);
            let zb = wrap_pos(bb.cz, t_b, inv_t_b);

            // Exact phase-lattice enumeration: |k - 337*(x_B - x_A)/T_A| <= ceil(337*(r_A + r_B + halo)/T_A)
            let phi_x = (xb - xa) * scale_337_inv_ta;
            let phi_z = (zb - za) * scale_337_inv_ta;
            let rad_kx = ((ba.rx + bb.rx + shift_halo_q) * scale_337_inv_ta).ceil() as i64;
            let rad_kz = ((ba.rz + bb.rz + shift_halo_q) * scale_337_inv_ta).ceil() as i64;
            let kx_lo = (phi_x.floor() as i64) - rad_kx;
            let kx_hi = (phi_x.ceil() as i64) + rad_kx;
            let kz_lo = (phi_z.floor() as i64) - rad_kz;
            let kz_hi = (phi_z.ceil() as i64) + rad_kz;

            for kx in kx_lo..=kx_hi {
                let tx = center_mod_331(276 * kx);
                let world_x_biome = (tx as f64).mul_add(t_a, xa);
                let dx_ab_signed = wrap_signed(world_x_biome - bb.cx, t_b, inv_t_b);
                let mid_x_biome = (-0.5f64).mul_add(dx_ab_signed, world_x_biome);
                let bx_bounded = (mid_x_biome * 4.0).abs() <= border_blocks + (ba.rx + bb.rx) * 4.0;
                if !unbounded && !bx_bounded {
                    continue;
                }

                let dx_b_signed = wrap_signed(world_x_biome - bb.grid_cx, t_b, inv_t_b);
                let shift_ix = ((dx_b_signed - dx_a_signed) * inv_step).round() as i32;
                let ix_lo = (-shift_ix).max(0);
                let ix_hi = (16 - shift_ix).min(16);
                if use_fast_gate && ix_lo >= ix_hi {
                    continue;
                }

                for kz in kz_lo..=kz_hi {
                    let tz = center_mod_331(276 * kz);
                    let world_z_biome = (tz as f64).mul_add(t_a, za);
                    let dz_ab_signed = wrap_signed(world_z_biome - bb.cz, t_b, inv_t_b);
                    let mid_z_biome = (-0.5f64).mul_add(dz_ab_signed, world_z_biome);
                    let is_bounded = bx_bounded && (mid_z_biome * 4.0).abs() <= border_blocks + (ba.rz + bb.rz) * 4.0;
                    if !unbounded && !is_bounded {
                        continue;
                    }

                    counters.crt_pairs_checked += 1;

                    let pass_fast = if use_fast_gate {
                        let dz_b_signed = wrap_signed(world_z_biome - bb.grid_cz, t_b, inv_t_b);
                        let shift_iz = ((dz_b_signed - dz_a_signed) * inv_step).round() as i32;
                        let iz_lo = (-shift_iz).max(0);
                        let iz_hi = (16 - shift_iz).min(16);
                        if iz_lo >= iz_hi {
                            false
                        } else {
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
                            fast_cnt + 22 >= min_coll_cnt
                        }
                    } else {
                        true
                    };

                    if pass_fast {
                        let coll_cnt = eval_10oct_grid(
                            octs_a, octs_b, spec_a, spec_b,
                            mid_x_biome, mid_z_biome, mul,
                        );
                        if coll_cnt >= min_coll_cnt {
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

/// AVX-512 16-wide evaluation of all 10 major octaves (0A..4A + 0B..4B) on a 16x16 grid around a CRT collision.
pub fn eval_10oct_grid(
    octs_a: &[ImprovedNoise; 5],
    octs_b: &[ImprovedNoise; 5],
    spec_a: &[OctaveSpec; 9],
    spec_b: &[OctaveSpec; 9],
    cx: f64,
    cz: f64,
    mul: i32,
) -> u32 {
    let step = 160.0 * mul as f64;
    let x0 = cx - 7.5 * step;
    let mut cnt = 0u32;
    for iz in 0..16usize {
        let z = cz + (iz as f64 - 7.5) * step;
        let mut row = [0.0f32; 16];
        for k in 0..5 {
            let ifa = spec_a[k].input_factor;
            octs_a[k].accum_row_16_f32(x0 * ifa, step * ifa, z * ifa, spec_a[k].value_factor as f32, &mut row);
            let ifb = spec_b[k].input_factor;
            octs_b[k].accum_row_16_f32(x0 * ifb, step * ifb, z * ifb, spec_b[k].value_factor as f32, &mut row);
        }
        for &v in &row {
            if v < -1.05 {
                cnt += 1;
            }
        }
    }
    cnt
}

/// GPU-assisted entry point: given a seed + its GPU-found elite `A01` peaks `(nx, nz, score_0A)`,
/// completes Full-A(0..4) (deduplicating basins!), Stage 2B, and Exact Phase-Lattice CRT on CPU.
pub fn process_gpu_a_hits(
    seed: u64,
    a_peaks: &[(u8, u8, f32)],
    cfg: &SearchConfig,
    scratch: &mut SeedScratch,
    counters: &mut StageCounters,
    out_candidates: &mut Vec<CrtCandidate>,
) {
    let mul = if cfg.large_biomes { 4 } else { 1 };
    let spec_a = make_cont_specs(cfg.large_biomes, false);
    let spec_b = make_cont_specs(cfg.large_biomes, true);
    let cell_a = 512.0 * mul as f64;
    let cell_b = cell_a / INPUT_FACTOR_B;
    let t_a = 256.0 * cell_a;
    let t_b = 256.0 * cell_b;

    let (fa, fb) = seed_to_cont_forks(seed, cfg.large_biomes);
    let octs_a: [ImprovedNoise; 5] = std::array::from_fn(|k| {
        ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[k].hash))
    });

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
    for i in 0..scratch.peaks_a.len() {
        let p = scratch.peaks_a[i];
        let cx = (p.nx as f64 + 2.5 - octs_a[0].xo) * cell_a;
        let cz = (p.nz as f64 + 2.5 - octs_a[0].zo) * cell_a;
        if let Some(b) = evaluate_half_basin(&octs_a, &spec_a, cx, cz, p.score, mul, cfg.min_a01_cnt, cfg.min_a04_cnt) {
            push_or_upgrade_basin(&mut scratch.basins_a, b, mul);
        }
    }
    if scratch.basins_a.is_empty() {
        return;
    }
    counters.passed_a04_seeds += 1;

    finish_seed_from_a_basins(seed, fb, &octs_a, &spec_a, &spec_b, t_a, t_b, cell_b, mul, cfg, scratch, counters, out_candidates);
}
