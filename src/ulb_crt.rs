//! ULB Meet-in-the-Middle Mod-331 CRT Engine (AVX-512 CPU Stage 6).
//!
//! Receives only the tiny ~20-80 seeds/sec stream of GPU-confirmed `(A04 + B01)` pairs,
//! runs exact Full-A(0..4) & Full-B(0..4) with 1-step centroid re-centering, adaptive `A04+B04`,
//! exact Phase-Lattice Mod-331 CRT across ALL 331x331 unbounded tiles (`6^-1 ≡ 276 mod 331`),
//! and 10-octave 16x16 AVX-512 collision scoring.

use crate::crt::{
    center_mod_331, eval_01_grid, eval_10oct_grid, finish_half_basin_from_01, push_or_upgrade_basin, Cached01Hit,
    CrtCandidate, SeedScratch, StageCounters,
};
use crate::kernels::{scan_octave_tile, KERNEL_0A, KERNEL_0B};
use crate::noise::{make_cont_specs, ImprovedNoise, INPUT_FACTOR_B};
use crate::rng::{seed_to_cont_forks, Xrsr, W_ULB_0, W_ULB_1, W_ULB_2};

/// How far the CPU's 12-term 0A/0B score threshold sits below the GPU's 8-term one.
const CPU_RESCAN_SLACK: f32 = 4.5;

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
    pub fn set(&mut self, key: &str, val: &str) -> Result<(), String> {
        macro_rules! put {
            ($($f:ident),*) => {
                match key {
                    $(stringify!($f) => self.$f = val.parse().map_err(|_| format!("invalid value '{}' for gate {}", val, key))?,)*
                    _ => return Err(format!("unknown gate '{}'", key)),
                }
            };
        }
        put!(q_max, gate_0a, s8_0a, min_a01_c128, min_a01, min_a04, gate_0b, s8_0b,
             min_b01_c128, min_b01, min_b04, min_ab_sum, min_coll_cnt, min_report_area);
        Ok(())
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

pub fn process_ulb_pair_seed(
    seed: u64,
    cfg: &UlbConfig,
    scratch: &mut SeedScratch,
    counters: &mut StageCounters,
    out_candidates: &mut Vec<CrtCandidate>,
) {
    counters.seeds_crunchy += 1;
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
    // The CPU scores 12 kernel terms where the GPU gates on 8: the outer columns add down to
    // -4.36 (0A) / -4.49 (0B), so relax by 4.5 to keep every GPU-passing peak.
    scan_octave_tile(&oct_0a.p, oct_0a.int_y0, &KERNEL_0A, cfg.gate_0a - 0.5, cfg.s8_0a - CPU_RESCAN_SLACK, &mut scratch.peaks_a);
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
            push_or_upgrade_basin(&mut scratch.basins_a, b, MUL);
        }
    }
    if scratch.basins_a.is_empty() {
        return;
    }
    counters.passed_a04_seeds += 1;

    // 2. Full B (0..4)
    let oct_0b = ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[0].hash));
    scan_octave_tile(&oct_0b.p, oct_0b.int_y0, &KERNEL_0B, cfg.gate_0b - 0.5, cfg.s8_0b - CPU_RESCAN_SLACK, &mut scratch.peaks_b);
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
            push_or_upgrade_basin(&mut scratch.basins_b, b, MUL);
        }
    }
    if scratch.basins_b.is_empty() {
        return;
    }
    counters.passed_b04_seeds += 1;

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
                        let coll_cnt = eval_10oct_grid(&octs_a, &octs_b, &spec_a, &spec_b, mid_x_biome, mid_z_biome, MUL);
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
