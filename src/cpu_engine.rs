//! Pure Rust + GOLDEN-stride AVX-512 multi-threaded Meet-in-the-Middle CRT hunter.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::crt::{dedup_candidates, process_crunchy_seed, CrtCandidate, SearchConfig, SeedScratch, StageCounters};
use crate::noise::ExactClimate;
use crate::rng::{check_seed_l2_scalar, filter_seeds_l2_avx512_golden, XRSR_GOLDEN_RATIO, XRSR_SILVER_RATIO};
use crate::verifier::{verify_exact_island_with_climate, VerifiedIsland};

pub struct CpuRunStats {
    pub raw_seeds: AtomicU64,
    pub crunchy_seeds: AtomicU64,
    pub passed_0a: AtomicU64,
    pub passed_a01: AtomicU64,
    pub passed_a04: AtomicU64,
    pub passed_b04: AtomicU64,
    pub crt_pairs: AtomicU64,
    pub passed_coll: AtomicU64,
    pub verified_hits: AtomicU64,
    pub best_area: AtomicU64,
}

impl CpuRunStats {
    pub fn new() -> Self {
        Self {
            raw_seeds: AtomicU64::new(0),
            crunchy_seeds: AtomicU64::new(0),
            passed_0a: AtomicU64::new(0),
            passed_a01: AtomicU64::new(0),
            passed_a04: AtomicU64::new(0),
            passed_b04: AtomicU64::new(0),
            crt_pairs: AtomicU64::new(0),
            passed_coll: AtomicU64::new(0),
            verified_hits: AtomicU64::new(0),
            best_area: AtomicU64::new(0),
        }
    }
}

pub fn run_cpu_hunt(
    cfg: SearchConfig,
    start_seed: u64,
    num_threads: usize,
    max_seconds: Option<f64>,
    output_path: Option<String>,
) -> Vec<VerifiedIsland> {
    let next_idx = Arc::new(AtomicU64::new(0));
    let s0_base = start_seed ^ XRSR_SILVER_RATIO;
    let stop = Arc::new(AtomicBool::new(false));
    let stats = Arc::new(CpuRunStats::new());
    let finds: Arc<Mutex<Vec<VerifiedIsland>>> = Arc::new(Mutex::new(Vec::new()));
    let out_file = output_path.map(|p| {
        Arc::new(Mutex::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .expect("failed to open output file"),
        ))
    });

    let t0 = Instant::now();
    let chunk_size: u64 = 1 << 19; // 524,288 raw seeds per atomic grab

    let mut handles = Vec::with_capacity(num_threads);
    for _ in 0..num_threads {
        let next_idx = Arc::clone(&next_idx);
        let stop = Arc::clone(&stop);
        let stats = Arc::clone(&stats);
        let finds = Arc::clone(&finds);
        let out_file = out_file.clone();

        handles.push(thread::spawn(move || {
            let mut crunchy_buf: Vec<u64> = Vec::with_capacity(1024);
            let mut scratch = SeedScratch::new();
            let mut candidates: Vec<CrtCandidate> = Vec::with_capacity(32);
            let has_avx512 = {
                #[cfg(target_arch = "x86_64")]
                {
                    is_x86_feature_detected!("avx512f")
                        && is_x86_feature_detected!("avx512dq")
                        && is_x86_feature_detected!("avx512vl")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            };

            while !stop.load(Ordering::Relaxed) {
                let idx_base = next_idx.fetch_add(chunk_size, Ordering::Relaxed);
                let s_start = s0_base.wrapping_add(idx_base.wrapping_mul(XRSR_GOLDEN_RATIO));
                crunchy_buf.clear();

                #[cfg(target_arch = "x86_64")]
                if has_avx512 {
                    unsafe {
                        filter_seeds_l2_avx512_golden(s_start, chunk_size, cfg.large_biomes, cfg.q_max, &mut crunchy_buf);
                    }
                } else {
                    for i in 0..chunk_size {
                        let s = s_start.wrapping_add(i.wrapping_mul(XRSR_GOLDEN_RATIO)) ^ XRSR_SILVER_RATIO;
                        if check_seed_l2_scalar(s, cfg.large_biomes, cfg.q_max) {
                            crunchy_buf.push(s);
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = has_avx512;
                    for i in 0..chunk_size {
                        let s = s_start.wrapping_add(i.wrapping_mul(XRSR_GOLDEN_RATIO)) ^ XRSR_SILVER_RATIO;
                        if check_seed_l2_scalar(s, cfg.large_biomes, cfg.q_max) {
                            crunchy_buf.push(s);
                        }
                    }
                }

                candidates.clear();
                let mut local_c = StageCounters::default();
                for &seed in &crunchy_buf {
                    process_crunchy_seed(seed, &cfg, &mut scratch, &mut local_c, &mut candidates);
                }
                dedup_candidates(&mut candidates, cfg.large_biomes);

                stats.raw_seeds.fetch_add(chunk_size, Ordering::Relaxed);
                stats.crunchy_seeds.fetch_add(local_c.seeds_crunchy, Ordering::Relaxed);
                stats.passed_0a.fetch_add(local_c.passed_0a_seeds, Ordering::Relaxed);
                stats.passed_a01.fetch_add(local_c.passed_a01_seeds, Ordering::Relaxed);
                stats.passed_a04.fetch_add(local_c.passed_a04_seeds, Ordering::Relaxed);
                stats.passed_b04.fetch_add(local_c.passed_b04_seeds, Ordering::Relaxed);
                stats.crt_pairs.fetch_add(local_c.crt_pairs_checked, Ordering::Relaxed);
                stats.passed_coll.fetch_add(local_c.passed_coll, Ordering::Relaxed);

                // Share ExactClimate across nearby candidates of the same seed
                let mut cached_climate: Option<(u64, ExactClimate)> = None;
                for cand in &candidates {
                    let climate = match cached_climate {
                        Some((s, ref c)) if s == cand.seed => c,
                        _ => {
                            cached_climate = Some((cand.seed, ExactClimate::from_seed(cand.seed, cfg.large_biomes)));
                            &cached_climate.as_ref().unwrap().1
                        }
                    };
                    if let Some(isl) = verify_exact_island_with_climate(
                        cand.seed,
                        climate,
                        cand.block_x,
                        cand.block_z,
                        cfg.large_biomes,
                        cfg.min_report_area,
                    ) {
                        if !cfg.unbounded && !isl.is_bounded {
                            continue;
                        }
                        stats.verified_hits.fetch_add(1, Ordering::Relaxed);
                        stats.best_area.fetch_max(isl.area_blocks, Ordering::Relaxed);
                        if isl.area_blocks >= cfg.min_report_area {
                            let tag = match (isl.large_biomes, isl.is_bounded) {
                                (false, true) => "SB ",
                                (false, false) => "USB",
                                (true, true) => "LB ",
                                (true, false) => "ULB",
                            };
                            println!(
                                "[HIT {}] seed={} pos=({}, {}) area={:.3}m ({} blocks^2) dims={}x{}",
                                tag,
                                isl.seed,
                                isl.centroid_x,
                                isl.centroid_z,
                                isl.area_blocks as f64 / 1e6,
                                isl.area_blocks,
                                isl.width_blocks,
                                isl.height_blocks
                            );
                            if let Some(ref f) = out_file {
                                use std::io::Write;
                                if let Ok(mut guard) = f.lock() {
                                    let _ = writeln!(
                                        guard,
                                        "{} {} {} {} {}",
                                        tag.trim(),
                                        isl.seed,
                                        isl.centroid_x,
                                        isl.centroid_z,
                                        isl.area_blocks
                                    );
                                }
                            }
                            finds.lock().unwrap().push(isl);
                        }
                    }
                }
            }
        }));
    }

    let mut last_print = Instant::now();
    loop {
        thread::sleep(Duration::from_millis(200));
        let elapsed = t0.elapsed().as_secs_f64();
        if last_print.elapsed().as_secs_f64() >= 2.0 || max_seconds.map_or(false, |m| elapsed >= m) {
            let raw = stats.raw_seeds.load(Ordering::Relaxed);
            let cr = stats.crunchy_seeds.load(Ordering::Relaxed);
            let p0a = stats.passed_0a.load(Ordering::Relaxed);
            let pa1 = stats.passed_a01.load(Ordering::Relaxed);
            let pa4 = stats.passed_a04.load(Ordering::Relaxed);
            let pb4 = stats.passed_b04.load(Ordering::Relaxed);
            let coll = stats.passed_coll.load(Ordering::Relaxed);
            let best = stats.best_area.load(Ordering::Relaxed);
            let rate = raw as f64 / elapsed.max(1e-6);
            println!(
                "[CPU {:5.1}s] {:.2}B seeds ({:.2}M/s) | cr:{} -> 0A:{} -> A01:{} -> A04:{} -> B04:{} -> CRT:{} | best={:.2}m",
                elapsed,
                raw as f64 / 1e9,
                rate / 1e6,
                cr,
                p0a,
                pa1,
                pa4,
                pb4,
                coll,
                best as f64 / 1e6
            );
            last_print = Instant::now();
        }
        if let Some(limit) = max_seconds {
            if elapsed >= limit {
                stop.store(true, Ordering::Relaxed);
                break;
            }
        }
    }

    for h in handles {
        let _ = h.join();
    }

    Arc::try_unwrap(finds).unwrap().into_inner().unwrap()
}
