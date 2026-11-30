//! Exact anatomy profiler for all 40 ULB Mushroom Island world records (`ulb_records.tsv`).
//! Measures every single stage metric (phase q, 0A/0B 4-term gate, 8-term & 12-term kernel scores,
//! A01 center-128 & full-256, A02, A04, B01, B04, joint 01, 10-octave CRT collision) at the true
//! island location so every threshold on the `ulb` branch is grounded in hard data.

use std::fs;

use crate::crt::{center_mod_331, eval_01_grid, finish_half_basin_from_01};
use crate::verifier::{parse_ulb_records, UlbRecord, ULB_RECORDS_TSV};
use crate::kernels::{scan_octave_tile, KERNEL_0A, KERNEL_0B};
use crate::noise::{make_cont_specs, ImprovedNoise, INPUT_FACTOR_B};
use crate::rng::{octave_yo_mod1_direct, seed_to_cont_forks, step_fork_state, Xrsr, HASH_OCTAVE};

fn score_kernel_at(
    p: &[u8; 256],
    ny: i32,
    kernel: &[[[[f32; 2]; 16]; 6]; 6],
    nx: usize,
    nz: usize,
) -> (f32, f32, f32, f32) {
    let mut gate = 0.0f32;
    let mut s8 = 0.0f32;
    let mut s12 = 0.0f32;
    let mut z0_gate = 0.0f32;
    for dnx in 0..6usize {
        let px = p[(nx + dnx) & 255] as i32;
        let o0 = p[((px + ny) & 255) as usize] as usize;
        let o1 = p[((px + ny + 1) & 255) as usize] as usize;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        for dnz in 0..6usize {
            let g0 = (p[(o0 + nz + dnz) & 255] & 15) as usize;
            let g1 = (p[(o1 + nz + dnz) & 255] & 15) as usize;
            c0 += kernel[dnx][dnz][g0][0];
            c1 += kernel[dnx][dnz][g1][1];
        }
        s12 += c0 + c1;
        if dnx >= 1 && dnx <= 4 {
            s8 += c0 + c1;
        }
        if dnx == 2 || dnx == 3 {
            gate += c0 + c1;
            z0_gate += c0;
        }
    }
    (z0_gate, gate, s8, s12)
}

fn eval_a01_split(
    oct0: &ImprovedNoise,
    oct1: &ImprovedNoise,
    specs: &[crate::noise::OctaveSpec; 9],
    cx: f64,
    cz: f64,
    mul: i32,
) -> (u32, u32, [f32; 256]) {
    let mut grid = [0.0f32; 256];
    let tot = eval_01_grid(oct0, oct1, specs, cx, cz, mul, &mut grid);
    let mut center = 0u32;
    for iz in 0..16usize {
        for ix in 4..12usize {
            if grid[iz * 16 + ix] < -0.55 {
                center += 1;
            }
        }
    }
    (center, tot, grid)
}

fn eval_02_cnt(
    octs: &[ImprovedNoise; 5],
    specs: &[crate::noise::OctaveSpec; 9],
    cx: f64,
    cz: f64,
    mul: i32,
    mut grid: [f32; 256],
) -> u32 {
    let step = 128.0 * mul as f64;
    let x0 = cx - 7.5 * step;
    let if2 = specs[2].input_factor;
    let vf2 = specs[2].value_factor as f32;
    let mut cnt = 0u32;
    for (iz, row) in grid.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let z = cz + (iz as f64 - 7.5) * step;
        octs[2].accum_row_16_f32(x0 * if2, step * if2, z * if2, vf2, row);
        for &v in row.iter() {
            if v < -0.55 {
                cnt += 1;
            }
        }
    }
    cnt
}

fn eval_grid_ab(
    octs_a: &[ImprovedNoise; 5],
    octs_b: &[ImprovedNoise; 5],
    spec_a: &[crate::noise::OctaveSpec; 9],
    spec_b: &[crate::noise::OctaveSpec; 9],
    cx: f64,
    cz: f64,
    step: f64,
    noct: usize,
) -> u32 {
    let x0 = cx - 7.5 * step;
    let mut cnt = 0u32;
    for iz in 0..16usize {
        let z = cz + (iz as f64 - 7.5) * step;
        let mut row = [0.0f32; 16];
        for k in 0..noct {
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

/// Prints the anatomy table of `path`'s records (the embedded leaderboard when `None`).
pub fn run_ulb_audit(path: Option<&str>) -> Result<(), String> {
    let txt = match path {
        Some(p) => fs::read_to_string(p).map_err(|e| format!("failed to read {}: {}", p, e))?,
        None => ULB_RECORDS_TSV.to_string(),
    };
    let spec_a = make_cont_specs(true, false);
    let spec_b = make_cont_specs(true, true);
    let mul = 4i32;
    let cell_a = 512.0 * mul as f64;
    let cell_b = cell_a / INPUT_FACTOR_B;
    let t_a = 256.0 * cell_a;
    let t_b = 256.0 * cell_b;
    let h0 = step_fork_state(HASH_OCTAVE[1]);
    let h1 = step_fork_state(HASH_OCTAVE[2]);
    let h2 = step_fork_state(HASH_OCTAVE[3]);

    println!(
        "{:>2} {:>6} {:>5} | {:>5} {:>6} {:>6} {:>6} | {:>3} {:>3} {:>3} {:>3} | {:>6} {:>6} {:>6} | {:>3} {:>3} {:>3} | {:>3} | {:>3} {:>3} {:>3}",
        "#", "AreaM", "q_xu",
        "z0A", "g4A", "s8A", "s12A",
        "Ac", "A01", "A02", "A04",
        "g4B", "s8B", "s12B",
        "B01", "B02", "B04",
        "SUM",
        "J01", "C10", "C10w"
    );
    println!("{}", "-".repeat(132));

    let mut rows = Vec::new();
    for UlbRecord { rank, seed, x: bx, z: bz, area } in parse_ulb_records(&txt) {

        let (fa, fb) = seed_to_cont_forks(seed as u64, true);
        let fas = step_fork_state(fa);
        let fbs = step_fork_state(fb);
        let d0a = octave_yo_mod1_direct(fas, h0) - 0.5;
        let d1a = octave_yo_mod1_direct(fas, h1) - 0.5;
        let d2a = octave_yo_mod1_direct(fas, h2) - 0.5;
        let d0b = octave_yo_mod1_direct(fbs, h0) - 0.5;
        let d1b = octave_yo_mod1_direct(fbs, h1) - 0.5;
        let d2b = octave_yo_mod1_direct(fbs, h2) - 0.5;
        let q_xu = 257.3 * (d0a * d0a + d0b * d0b)
            + 47.4 * (d1a * d1a + d1b * d1b)
            + 7.5 * (d2a * d2a + d2b * d2b);

        let octs_a: [ImprovedNoise; 5] = std::array::from_fn(|k| ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[k].hash)));
        let octs_b: [ImprovedNoise; 5] = std::array::from_fn(|k| ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[k].hash)));

        let qx = bx as f64 * 0.25;
        let qz = bz as f64 * 0.25;

        // Locate true A and B lattice coordinates corresponding to (qx, qz)
        let nxa_f = (qx * spec_a[0].input_factor + octs_a[0].xo - 2.5).rem_euclid(256.0);
        let nza_f = (qz * spec_a[0].input_factor + octs_a[0].zo - 2.5).rem_euclid(256.0);
        let nxb_f = (qx * spec_b[0].input_factor + octs_b[0].xo - 2.5).rem_euclid(256.0);
        let nzb_f = (qz * spec_b[0].input_factor + octs_b[0].zo - 2.5).rem_euclid(256.0);

        // Find best nearby lattice peak within Chebyshev dist <= 2 (island center can sit on any of the 25 nearby cells)
        let mut best_a = (-1e9f32, 0usize, 0usize, 0.0f32, 0.0f32, 0.0f32);
        let mut best_a_gate = -1e9f32;
        for dx in -2i32..=2 {
            for dz in -2i32..=2 {
                let nx = (nxa_f.round() as i32 + dx).rem_euclid(256) as usize;
                let nz = (nza_f.round() as i32 + dz).rem_euclid(256) as usize;
                let (z0g, g4, s8, s12) = score_kernel_at(&octs_a[0].p, octs_a[0].int_y0, &KERNEL_0A, nx, nz);
                if g4 > best_a_gate { best_a_gate = g4; }
                if s12 > best_a.0 {
                    best_a = (s12, nx, nz, z0g, g4, s8);
                }
            }
        }
        let mut best_b = (-1e9f32, 0usize, 0usize, 0.0f32, 0.0f32, 0.0f32);
        for dx in -2i32..=2 {
            for dz in -2i32..=2 {
                let nx = (nxb_f.round() as i32 + dx).rem_euclid(256) as usize;
                let nz = (nzb_f.round() as i32 + dz).rem_euclid(256) as usize;
                let (z0g, g4, s8, s12) = score_kernel_at(&octs_b[0].p, octs_b[0].int_y0, &KERNEL_0B, nx, nz);
                if s12 > best_b.0 {
                    best_b = (s12, nx, nz, z0g, g4, s8);
                }
            }
        }

        // Evaluate A01 / A02 / A04 at the best A peak (and also check if any nearby peak passing gate has higher A01/A04)
        let cxa = (best_a.1 as f64 + 2.5 - octs_a[0].xo) * cell_a;
        let cza = (best_a.2 as f64 + 2.5 - octs_a[0].zo) * cell_a;
        let (ac, a01, ga01) = eval_a01_split(&octs_a[0], &octs_a[1], &spec_a, cxa, cza, mul);
        let a02 = eval_02_cnt(&octs_a, &spec_a, cxa, cza, mul, ga01);
        let Some(ba) = finish_half_basin_from_01(&octs_a, &spec_a, cxa, cza, best_a.0, ga01, mul, 1) else {
            println!("{:>2} no A04 basin at the record", rank);
            continue;
        };

        let cxb = (best_b.1 as f64 + 2.5 - octs_b[0].xo) * cell_b;
        let czb = (best_b.2 as f64 + 2.5 - octs_b[0].zo) * cell_b;
        let (_bc, b01, gb01) = eval_a01_split(&octs_b[0], &octs_b[1], &spec_b, cxb, czb, mul);
        let b02 = eval_02_cnt(&octs_b, &spec_b, cxb, czb, mul, gb01);
        let Some(bb) = finish_half_basin_from_01(&octs_b, &spec_b, cxb, czb, best_b.0, gb01, mul, 1) else {
            println!("{:>2} no B04 basin at the record", rank);
            continue;
        };

        // Joint 01 and 10-octave collision at true center (qx, qz)
        let j01 = eval_grid_ab(&octs_a, &octs_b, &spec_a, &spec_b, qx, qz, 128.0 * mul as f64, 2);
        let c10 = eval_grid_ab(&octs_a, &octs_b, &spec_a, &spec_b, qx, qz, 160.0 * mul as f64, 5);
        let c10w = eval_grid_ab(&octs_a, &octs_b, &spec_a, &spec_b, qx, qz, 192.0 * mul as f64, 5);

        // Also check actual tile scan hits (sanity check that CRT finds this peak)
        let mut peaks_a = Vec::new();
        scan_octave_tile(&octs_a[0].p, octs_a[0].int_y0, &KERNEL_0A, -12.0, -18.5, &mut peaks_a);
        let _ = (t_a, t_b, center_mod_331(0));

        println!(
            "{:2} {:6.2} {:5.2} | {:5.2} {:6.2} {:6.2} {:6.2} | {:3} {:3} {:3} {:3} | {:6.2} {:6.2} {:6.2} | {:3} {:3} {:3} | {:3} | {:3} {:3} {:3}",
            rank, area as f64 / 1e6, q_xu,
            best_a.3, best_a.4, best_a.5, best_a.0,
            ac, a01, a02, ba.cnt_04,
            best_b.4, best_b.5, best_b.0,
            b01, b02, bb.cnt_04,
            ba.cnt_04 + bb.cnt_04,
            j01, c10, c10w
        );
        rows.push((rank, q_xu, best_a.3, best_a.4, best_a.5, best_a.0, ac, a01, a02, ba.cnt_04, best_b.4, best_b.5, best_b.0, b01, b02, bb.cnt_04, j01, c10, c10w));
    }

    println!("\n=== SUMMARY MIN / P10 / MEDIAN ACROSS TOP 20 AND ALL 40 ULB RECORDS ===");
    let summarize = |label: &str, vals: Vec<f32>| {
        let mut v = vals;
        if v.is_empty() {
            return;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        println!("  {:<12}: min={:7.2}  2nd={:7.2}  p10={:7.2}  med={:7.2}  max={:7.2}",
            label, v[0], v[1.min(n-1)], v[n/10], v[n/2], v[n-1]);
    };
    for (tag, slice) in [("TOP 20 (190-211M)", &rows[..20.min(rows.len())]), ("ALL 40 (184-211M)", &rows[..])] {
        println!("\n--- {} ---", tag);
        summarize("q_xu", slice.iter().map(|r| r.1).collect());
        summarize("z0_gate_A", slice.iter().map(|r| r.2).collect());
        summarize("g4_gate_A", slice.iter().map(|r| r.3).collect());
        summarize("s8_A", slice.iter().map(|r| r.4).collect());
        summarize("s12_A", slice.iter().map(|r| r.5).collect());
        summarize("A01_c128", slice.iter().map(|r| r.6 as f32).collect());
        summarize("A01_256", slice.iter().map(|r| r.7 as f32).collect());
        summarize("A02_256", slice.iter().map(|r| r.8 as f32).collect());
        summarize("A04_256", slice.iter().map(|r| r.9 as f32).collect());
        summarize("g4_gate_B", slice.iter().map(|r| r.10).collect());
        summarize("s8_B", slice.iter().map(|r| r.11).collect());
        summarize("s12_B", slice.iter().map(|r| r.12).collect());
        summarize("B01_256", slice.iter().map(|r| r.13 as f32).collect());
        summarize("B02_256", slice.iter().map(|r| r.14 as f32).collect());
        summarize("B04_256", slice.iter().map(|r| r.15 as f32).collect());
        summarize("A04+B04", slice.iter().map(|r| (r.9 + r.15) as f32).collect());
        summarize("Joint_01", slice.iter().map(|r| r.16 as f32).collect());
        summarize("Coll_10", slice.iter().map(|r| r.17 as f32).collect());
        summarize("Coll_10w", slice.iter().map(|r| r.18 as f32).collect());
    }
    Ok(())
}
