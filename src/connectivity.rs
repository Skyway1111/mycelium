//! Local, climate-aware component ranking for biome sites, and the CPU site hunter.
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use crate::biomes::{BiomeSpec, ALL_BIOMES};
use crate::engine_control::lock;
use crate::mc_verify::{init_mc_lut, measure_exact_bounded};
use crate::rng::{mix64, XRSR_GOLDEN_RATIO};

extern "C" {
    fn mc_site_biome(seed: u64, large: i32, dim: i32, x: i32, y: i32, z: i32) -> i32;
    fn mc_component_score(
        seed: u64,
        large: i32,
        dim: i32,
        target: i32,
        y: i32,
        x: i32,
        z: i32,
        step: i32,
        radius: i32,
        spacing: i32,
        bx: *mut i32,
        bz: *mut i32,
    ) -> u64;
}

pub fn local(
    seed: u64,
    large: bool,
    spec: &BiomeSpec,
    x: i32,
    z: i32,
    wr: u64,
    nearby: bool,
) -> (u64, i32, i32) {
    let step = ((wr as f64).sqrt() / 96.0).round().clamp(3., 192.) as i32;
    let (mut bx, mut bz) = (x, z);
    let eval = |step, bx: &mut i32, bz: &mut i32| unsafe {
        mc_component_score(
            seed,
            large as i32,
            spec.dim,
            spec.id,
            spec.sample_y,
            x,
            z,
            step,
            if nearby { 3 } else { 0 },
            4,
            bx,
            bz,
        )
    };
    let mut score = eval(step, &mut bx, &mut bz);
    if !nearby && score >= wr / 32 && !qualifies(score, wr) {
        score = score.max(eval((3 * step + 1) / 2, &mut bx, &mut bz));
    }
    (score, bx, bz)
}

pub fn qualifies(score: u64, reference: u64) -> bool {
    score >= reference.div_ceil(7)
}

pub struct Scout {
    targets: Vec<(i32, i32, [Option<usize>; 256])>,
}
impl Scout {
    pub fn new(indices: &[usize], large: bool, origin: bool) -> Self {
        let mut targets = Vec::<(i32, i32, [Option<usize>; 256])>::new();
        for &idx in indices {
            let b = &ALL_BIOMES[idx];
            let ys = [b.sample_y, b.record_y(large, origin)];
            for &y in &ys {
                let plane = match targets.iter().position(|p| (p.0, p.1) == (b.dim, y)) {
                    Some(i) => i,
                    None => {
                        targets.push((b.dim, y, [None; 256]));
                        targets.len() - 1
                    }
                };
                targets[plane].2[b.id as usize] = Some(idx);
            }
        }
        Self { targets }
    }

    pub fn site(
        &self,
        seed: u64,
        large: bool,
        x: i32,
        z: i32,
        origin: bool,
        nearby: bool,
        min_size: Option<u64>,
        skip_biome: impl Fn(usize) -> bool,
        mut accept: impl FnMut(usize, i32, u64, i32, i32),
    ) {
        for (dim, y, ids) in &self.targets {
            let id = unsafe { mc_site_biome(seed, large as i32, *dim, x, *y, z) };
            let Some(idx) = usize::try_from(id)
                .ok()
                .and_then(|k| ids.get(k))
                .copied()
                .flatten()
            else {
                continue;
            };
            if skip_biome(idx) {
                continue;
            }
            let spec = BiomeSpec {
                sample_y: *y,
                ..ALL_BIOMES[idx]
            };
            let wr = spec.wr_target(large, origin);
            let (score, bx, bz) = local(seed, large, &spec, x, z, wr, nearby);
            if qualifies(score, min_size.unwrap_or(wr).min(wr)) {
                accept(idx, *y, score, bx, bz);
            }
        }
    }
}

/// CPU site hunt (`hunt` for Nether biomes): `(0,0)` plus 31 random sites per seed, each
/// scouted and exact-verified. Returns the number of reported finds.
pub fn run_site_hunt(target: &'static BiomeSpec, large: bool, start_seed: u64, threads: usize, max_seconds: Option<f64>, min_size: Option<u64>, out_path: Option<&str>) -> u64 {
    init_mc_lut();
    let indices: Vec<usize> = (0..ALL_BIOMES.len()).filter(|&i| ALL_BIOMES[i].id == target.id).collect();
    println!("[SITES] {} threads, {} biome(s)", threads, indices.len());
    let (stop, next) = (AtomicBool::new(false), AtomicU64::new(0));
    let (sites, coarse, finds) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let out_lock = Mutex::new(());
    let verify = |seed: u64, idx: usize, y: i32, x: i32, z: i32| {
        let spec = &ALL_BIOMES[idx];
        let wr = spec.wr_target(large, false);
        coarse.fetch_add(1, Ordering::Relaxed);
        let max_cells = if large { 150_000_000 } else { 15_000_000 };
        let Some(ex) = measure_exact_bounded(seed, large, spec.dim, spec.id, y, x, z, max_cells, true) else { return };
        if ex.area_blocks < min_size.unwrap_or(wr * 7 / 10) {
            return;
        }
        finds.fetch_add(1, Ordering::Relaxed);
        println!(
            "\n[{}] {} {} | seed={} pos=({},{}) y={} | area={:.3}m blocks^2 (1:4={}) | dims={}x{} | WR={:.2}m",
            if ex.area_blocks > wr { "NEW WR" } else { "HIT" }, spec.name, if large { "LB" } else { "SB" },
            ex.seed as i64, x, z, y, ex.area_blocks as f64 / 1e6, ex.area_blocks / 16, ex.width_blocks, ex.height_blocks, wr as f64 / 1e6,
        );
        if let Some(p) = out_path {
            let _g = lock(&out_lock);
            let line = format!(
                "biome={} lb={} origin=false y={} seed={} x={} z={} area={} cells={} dims={}x{}\n",
                spec.slug, large, y, ex.seed as i64, x, z, ex.area_blocks, ex.area_blocks / 16, ex.width_blocks, ex.height_blocks
            );
            if let Err(e) = std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(line.as_bytes())) {
                eprintln!("[SITES] could not append to {}: {}", p, e);
            }
        }
    };
    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let scout = Scout::new(&indices, large, false);
                while !stop.load(Ordering::Relaxed) {
                    let seed = mix64(start_seed.wrapping_add((next.fetch_add(32, Ordering::Relaxed) / 32).wrapping_mul(XRSR_GOLDEN_RATIO)));
                    for site in (0..32u64).take_while(|_| !stop.load(Ordering::Relaxed)) {
                        let (x, z) = if site == 0 {
                            (0, 0)
                        } else {
                            let c = mix64(seed ^ site.wrapping_mul(XRSR_GOLDEN_RATIO));
                            let axis = |n: u32| ((n as u64 * 15_000_000 >> 32) as i32 - 7_500_000) * 4;
                            (axis(c as u32), axis((c >> 32) as u32))
                        };
                        sites.fetch_add(1, Ordering::Relaxed);
                        scout.site(seed, large, x, z, false, false, min_size, |_| false, |idx, y, _, sx, sz| verify(seed, idx, y, sx, sz));
                    }
                }
            });
        }
        let t0 = Instant::now();
        loop {
            thread::sleep(std::time::Duration::from_secs(2));
            let el = t0.elapsed().as_secs_f64();
            let n = sites.load(Ordering::Relaxed);
            println!(
                "[SITES {:5.1}s] {:.2}M sites ({:.2}k/s) | coarse:{} | finds={}",
                el, n as f64 / 1e6, n as f64 / el / 1e3, coarse.load(Ordering::Relaxed), finds.load(Ordering::Relaxed)
            );
            if max_seconds.map_or(false, |m| el >= m) {
                stop.store(true, Ordering::Relaxed);
                break;
            }
        }
    });
    finds.load(Ordering::Relaxed)
}
