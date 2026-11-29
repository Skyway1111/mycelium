mod connectivity;
mod biomes;
mod cpu_engine;
mod crt;
mod fleet;
mod gpu_crt;
mod gpu_multi;
mod gpu_opencl;
mod kernels;
mod mc_verify;
mod multi_crt;
mod noise;
mod rng;
mod verifier;
mod web_ui;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::biomes::{find_biome, print_biome_catalog};
use crate::crt::{dedup_candidates, process_crunchy_seed, process_gpu_a_hits, SearchConfig, SeedScratch, StageCounters};
use crate::mc_verify::{biome_at_quart, init_mc_lut, measure_exact, measure_exact_bounded, DIM_NETHER, DIM_OVERWORLD};
use crate::multi_crt::{audit_multi_seed, MultiSearchConfig};
use crate::rng::{check_seed_l2_scalar, seed_l2_score};
use crate::verifier::{verify_exact_island, EXTENDED_WRS, KNOWN_WRS};

fn print_usage() {
    println!(
        "mycelium — Analytical Minecraft 1.18–26.3+ All-Biome WR Hunter (Mod-331 CRT + AVX-512 + RTX OpenCL)

USAGE:
  mycelium list-biomes                   List all 56 Overworld + 4 Nether 26.3 biomes & current spreadsheet WRs
  mycelium verify                        Verify Mushroom CPU+GPU CRT parity + 26.3 multi-biome MC-Measure parity
  mycelium proof [--secs N] [--large]
                                         Live GPU proof-of-work across all 7 unified GPU channels (6 CRT + Origin/Lattice)
  mycelium verify-records [--large] [--origin]
                                         Test spreadsheet WR seeds on stdin (`slug seed x z`) through the live GPU kernels
  mycelium audit [--large]               Inspect single-field CRT proposal at supplied locations
  mycelium audit-sites [--large] [--anchor | --at-origin | --proposal] [--exact]
                                         Replay local connectivity on stdin rows: slug seed x z [y]
  mycelium measure <seed> <x> <z> [--large] [--y Y] [--nether] [--bounded]
                                         Exact MC-Measure 26.3 1:4 flood-fill (with official river bridging)
  mycelium bench [--large] [--secs N] [--q-max Q]
                                         Benchmark AVX-512 CPU vs RTX OpenCL GPU+CPU hybrid engines
  mycelium hunt [OPTIONS]                Hunt a single biome (or `--biome all --at-origin`)
  mycelium fleet [OPTIONS]               Multi-GPU all-56-biomes unified 7-channel hunter with live leaderboard & web UI
  mycelium dashboard [OPTIONS]           Live multi-pod / local-log tabbed Biome Records web dashboard (Overall & 0,0)

DASHBOARD OPTIONS:
  --http <addr:port>      Bind address (default: 127.0.0.1:8088)
  --pod [label=]<url>     Repeatable live fleet pod base URL (e.g. pod0=https://...-8080.proxy.runpod.net)
  --log [label=]<path>    Repeatable local fleet log file to inspect offline or alongside live pods
  --small                 Default to Small Biomes WR targets when inspecting offline logs (default: Large Biomes)

FLEET OPTIONS:
  --gpus <all|0,1,..>     OpenCL GPU indices to use (default: all detected GPUs)
  --preset <b1,b2,...>    Lock onto one or more biome presets (alias for --focus; see `list-biomes`)
  --focus <b1,b2,...>     Optional comma-separated biome slugs to focus on (default: all 56 Overworld biomes)
  --part-offset <N>       Disjoint 2^56-seed partition offset for multi-pod Runpod clusters (default: 0)
  --unbounded             Search past the +/-30M Minecraft world border (default: bounded +/-30M for official WRs)
  --slice <secs>          Seconds per channel slice before GPU rotates to least-searched channel (default: 15)
  --refresh <secs>        Live leaderboard refresh interval in seconds (default: 5)
  --http <addr:port>      Serve live browser dashboard on addr:port (e.g. 0.0.0.0:8080)
  --rate <usd_per_hr>     Optional hourly rate shown in web dashboard spend tracker
  --plain                 Print snapshots without ANSI clear-screen (for log files / non-TTY)
  --large / --start / --threads / --secs / --out (default: mycelium_fleet_best.log)

HUNT OPTIONS:
  --preset <slug|all>     Target biome preset (alias for --biome; default: mushroom_fields; see `list-biomes`)
  --biome <slug|all>      Target biome slug (default: mushroom_fields; see `list-biomes`, or `all` with --at-origin)
  --at-origin             Hunt `(0, 0)` spreadsheet categories (Sheets 2, 4, 8; supports `--biome all`)
  --backend <gpu|cpu>     Compute backend (default: gpu if OpenCL GPU available, else cpu)
  --large                 Search Large Biomes instead of Small Biomes
  --bounded / --unbounded World border +/-30M filter (default: bounded for all biomes except mushroom_fields)
  --demo                  Relaxed thresholds (Mushroom Islands demo)
  --q-max <float>         Override Stage 0 L2 crunchiness/flatness bound (overflow-safe at wide q)
  --start <seed>          Starting 64-bit seed (default: random)
  --part-offset <N>       Disjoint 2^56-seed partition offset for multi-pod clusters (default: 0)
  --threads <N>           CPU threads (default: all logical cores)
  --secs <N>              Stop after N seconds (default: run forever)
  --min-size <blocks>     Minimum exact area in blocks^2 to report
  --out <file>            Append verified hits to file
"
    );
}

fn random_seed() -> u64 {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
    rng::mix64(t ^ 0x9e3779b97f4a7c15)
}

fn cmd_verify() {
    println!("=== MYCELIUM 1.18–26.3 PRODUCTION VERIFICATION (CPU + RTX GPU KERNELS, q_max=0.0025) ===\n");

    let sb_seeds: Vec<u64> = KNOWN_WRS.iter().filter(|w| !w.large).map(|w| w.seed as u64).collect();
    let lb_seeds: Vec<u64> = KNOWN_WRS.iter().filter(|w| w.large).map(|w| w.seed as u64).collect();
    let gpu_sb = gpu_opencl::verify_gpu_seeds(&sb_seeds, &SearchConfig::wr_default(false, true));
    let gpu_lb = gpu_opencl::verify_gpu_seeds(&lb_seeds, &SearchConfig::wr_default(true, true));
    let gpu_present = gpu_opencl::check_opencl_device().is_ok();
    let gpu_ok = gpu_sb.is_ok() && gpu_lb.is_ok();
    if gpu_present && !gpu_ok {
        eprintln!("[FAIL] GPU present but verify_gpu_seeds failed: {:?} / {:?}", gpu_sb.as_ref().err(), gpu_lb.as_ref().err());
        std::process::exit(1);
    }

    let mut all_pass = true;
    for wr in KNOWN_WRS {
        let t0 = Instant::now();
        let cfg = SearchConfig::wr_default(wr.large, true);
        let q = seed_l2_score(wr.seed as u64, wr.large);
        let l2_pass = check_seed_l2_scalar(wr.seed as u64, wr.large, cfg.q_max);

        let mut scratch = SeedScratch::new();
        let mut counters = StageCounters::default();
        let mut cands = Vec::new();
        if l2_pass {
            process_crunchy_seed(wr.seed as u64, &cfg, &mut scratch, &mut counters, &mut cands);
            dedup_candidates(&mut cands, wr.large);
        }

        let tol = if wr.large { 32000 } else { 8000 };
        let cpu_rec = cands
            .iter()
            .find(|c| (c.block_x - wr.x).abs() <= tol && (c.block_z - wr.z).abs() <= tol)
            .copied();

        let gpu_rec = if gpu_ok {
            let map = if wr.large { gpu_lb.as_ref().unwrap() } else { gpu_sb.as_ref().unwrap() };
            map.get(&(wr.seed as u64)).and_then(|peaks| {
                let mut gcands = Vec::new();
                let mut gcnt = StageCounters::default();
                process_gpu_a_hits(wr.seed as u64, peaks, &cfg, &mut scratch, &mut gcnt, &mut gcands);
                dedup_candidates(&mut gcands, wr.large);
                gcands
                    .iter()
                    .find(|c| (c.block_x - wr.x).abs() <= tol && (c.block_z - wr.z).abs() <= tol)
                    .copied()
            })
        } else {
            None
        };

        let exact = verify_exact_island(
            wr.seed as u64,
            gpu_rec.or(cpu_rec).map_or(wr.x, |c| c.block_x),
            gpu_rec.or(cpu_rec).map_or(wr.z, |c| c.block_z),
            wr.large,
            1_000_000,
        );

        let area_ok = exact.as_ref().map_or(false, |isl| {
            let m = isl.area_blocks as f64 / 1e6;
            (m - wr.reported_m).abs() / wr.reported_m <= 0.005
        });

        let dt = t0.elapsed().as_secs_f64();
        let gpu_status_ok = if gpu_present { gpu_rec.is_some() } else { true };
        let ok = l2_pass && cpu_rec.is_some() && gpu_status_ok && area_ok;
        if !ok {
            all_pass = false;
        }
        match (cpu_rec, exact.as_ref()) {
            (Some(c), Some(isl)) if ok => {
                println!(
                    "[PASS] {} | q={:.5} | {} CRT=({},{}) [A04={} B04={} coll={}] | exact={:.3}m vs WR={:.2}m | dims={}x{} | {:.2}s",
                    wr.label, q,
                    if gpu_present { "CPU+GPU" } else { "CPU" },
                    c.block_x, c.block_z, c.a_cnt, c.b_cnt, c.coll_cnt,
                    isl.area_blocks as f64 / 1e6, wr.reported_m,
                    isl.width_blocks, isl.height_blocks, dt
                );
            }
            _ => {
                println!(
                    "[FAIL] {} | q={:.5} l2={} cpu={} gpu={} area_ok={} exact={:.3}m vs {:.2}m | {:.2}s",
                    wr.label, q, l2_pass, cpu_rec.is_some(), gpu_rec.is_some(), area_ok,
                    exact.as_ref().map_or(0.0, |i| i.area_blocks as f64 / 1e6), wr.reported_m, dt
                );
            }
        }
    }

    println!("\n=== EXTENDED HISTORICAL CRT CHECK (downstream recall past Stage 0) ===");
    for wr in EXTENDED_WRS {
        let cfg = SearchConfig::wr_default(wr.large, true);
        let q = seed_l2_score(wr.seed as u64, wr.large);
        let mut scratch = SeedScratch::new();
        let mut counters = StageCounters::default();
        let mut cands = Vec::new();
        process_crunchy_seed(wr.seed as u64, &cfg, &mut scratch, &mut counters, &mut cands);
        dedup_candidates(&mut cands, wr.large);
        let tol = if wr.large { 32000 } else { 8000 };
        let rec = cands.iter().find(|c| (c.block_x - wr.x).abs() <= tol && (c.block_z - wr.z).abs() <= tol);
        println!(
            "[{}] {} | q={:.5} | CRT={} (A04={} B04={} cands={}) | WR={:.2}m",
            if rec.is_some() { "RECOVERED" } else { "MISS     " },
            wr.label, q,
            rec.map_or("none".to_string(), |c| format!("({},{}) coll={}", c.block_x, c.block_z, c.coll_cnt)),
            counters.passed_a04_seeds, counters.passed_b04_seeds, cands.len(), wr.reported_m
        );
    }

    // Verify 26.3 multi-biome MC-Measure exact parity across diverse spreadsheet records!
    println!("\n=== MINECRAFT 26.3 MULTI-BIOME MC-MEASURE PARITY CHECK ===");
    init_mc_lut();
    let multi_checks: &[(&str, i64, i32, i32, u64)] = &[
        ("sulfur_caves",   3357098820419192750,          0,          0,  2_718_160),
        ("dappled_forest", 8608349599038340262,  -21234451,   -2097208,  3_044_000),
        ("pale_garden",    1106000801639871049,   13599937,  -27483771,  1_590_112),
        ("badlands",       8939618315013941613,   12581663,   12582241, 15_300_464),
        ("lush_caves",     2898624086167288528,          0,          0, 22_879_648),
    ];
    for &(slug, seed, x, z, expected) in multi_checks {
        let spec = find_biome(slug).unwrap();
        let t0 = Instant::now();
        let got = measure_exact(seed as u64, false, spec.dim, spec.id, spec.sample_y, x, z, 20_000_000);
        let dt = t0.elapsed().as_secs_f64();
        let area = got.as_ref().map_or(0, |h| h.area_blocks);
        let pct_err = ((area as f64 - expected as f64).abs() / expected as f64) * 100.0;
        let ok = pct_err <= 0.1;
        if !ok { all_pass = false; }
        println!(
            "[{}] {:15} | seed={} pos=({},{}) y={} | got={} vs sheet={} (diff={:.4}%) | {:.2}s",
            if ok { "PASS" } else { "FAIL" },
            spec.name, seed, x, z, spec.sample_y, area, expected, pct_err, dt
        );
    }

    if !all_pass {
        std::process::exit(1);
    }
}

fn cmd_measure(args: &[String]) {
    if args.len() < 3 {
        eprintln!("usage: mycelium measure <seed> <x> <z> [--large] [--y Y] [--nether]");
        std::process::exit(1);
    }
    let seed = args[0].parse::<i64>().expect("invalid seed") as u64;
    let x = args[1].parse::<i32>().expect("invalid x");
    let z = args[2].parse::<i32>().expect("invalid z");
    let mut large = false;
    let mut bounded = false;
    let mut y = 256i32;
    let mut dim = DIM_OVERWORLD;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--large" => large = true,
            "--bounded" => bounded = true,
            "--nether" => { dim = DIM_NETHER; if y == 256 { y = 64; } }
            "--y" => { i += 1; y = args[i].parse().expect("invalid --y"); }
            other => panic!("unknown arg: {}", other),
        }
        i += 1;
    }
    init_mc_lut();
    let t0 = Instant::now();
    let bid = biome_at_quart(seed, large, dim, x >> 2, y >> 2, z >> 2);
    let bname = crate::biomes::find_biome_by_id(bid).map_or("unknown", |b| b.name);
    let max_cells = if large { 250_000_000 } else { 30_000_000 };
    match measure_exact_bounded(seed, large, dim, bid, y, x, z, max_cells, bounded) {
        Some(hit) => println!(
            "Biome: {} (id={}) {} | Y={} | Seed={} | Pos=({},{}) | 1:4 Size: {} | Blocks^2: {} ({:.3}m) | Dims={}x{} | {:.2}s",
            bname, bid, if large { "LB" } else { "SB" }, y, seed as i64,
            hit.block_x, hit.block_z, hit.area_blocks / 16, hit.area_blocks,
            hit.area_blocks as f64 / 1e6, hit.width_blocks, hit.height_blocks,
            t0.elapsed().as_secs_f64()
        ),
        None => println!("No biome found at ({},{},{})", x, y, z),
    }
}

fn audit_sites(args: &[String]) {
    use std::io::BufRead;
    let large = args.iter().any(|a| a == "--large");
    let origin = args.iter().any(|a| a == "--at-origin");
    let anchor = args.iter().any(|a| a == "--anchor");
    let proposal = args.iter().any(|a| a == "--proposal");
    assert!(
        !(proposal && (origin || anchor)),
        "a CRT proposal selects its own location"
    );
    let exact = args.iter().any(|a| a == "--exact");
    println!("biome seed x z y score minimum accepted selected_x selected_z exact");
    for (i, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line.expect("read site");
        let v: Vec<_> = line.split_whitespace().collect();
        if v.is_empty() {
            continue;
        }
        let (Some(b), Some(seed), Some(x), Some(z)) = (
            v.first().and_then(|s| find_biome(s)),
            v.get(1).and_then(|s| s.parse::<i64>().ok()),
            v.get(2).and_then(|s| s.parse().ok()),
            v.get(3).and_then(|s| s.parse().ok()),
        ) else {
            panic!("invalid site on line {}", i + 1);
        };
        if origin && (x != 0 || z != 0) {
            panic!("origin audit requires 0 0 on line {}", i + 1);
        }
        let y = v
            .get(4)
            .map_or(b.record_y(large, origin), |s| s.parse().expect("integer y"));
        let spec = crate::biomes::BiomeSpec { sample_y: y, ..*b };
        let wr = spec.wr_target(large, origin);
        let (hit, minimum) = if proposal {
            assert!(b.dim == DIM_OVERWORLD && b.slug != "mushroom_fields",
                "--proposal requires a biome using the multi-biome CRT hunter");
            let cfg = MultiSearchConfig::default_for(b, large, false);
            assert_eq!(y, b.sample_y, "CRT proposal uses the channel height");
            (
                multi_crt::proposal_at_site(seed as u64, x, z, &cfg),
                cfg.min_coarse_area,
            )
        } else {
            (
                connectivity::local(seed as u64, large, &spec, x, z, wr, !(origin || anchor)),
                wr.div_ceil(7),
            )
        };
        let (area, bx, bz) = hit;
        let ok = area >= minimum;
        let measured = if exact && ok {
            measure_exact(
                seed as u64,
                large,
                spec.dim,
                spec.id,
                y,
                bx,
                bz,
                200_000_000,
            )
            .map(|h| h.area_blocks.to_string())
            .unwrap_or_else(|| "0".into())
        } else {
            "-".into()
        };
        println!(
            "{} {} {} {} {} {} {} {} {} {} {}",
            b.slug, seed, x, z, y, area, minimum, ok, bx, bz, measured
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "list-biomes" => print_biome_catalog(),
        "verify" => cmd_verify(),
        "measure" => cmd_measure(&args[1..]),
        "audit-sites" => audit_sites(&args[1..]),
        "verify-records" => {
            use std::io::BufRead;
            let large = args.iter().any(|a| a == "--large");
            let origin_only = args.iter().any(|a| a == "--origin");
            let mut rows = Vec::new();
            for line in std::io::stdin().lock().lines().flatten() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() < 4 { continue; }
                let Ok(seed) = parts[1].parse::<i64>() else { continue };
                let Ok(x) = parts[2].parse::<i32>() else { continue };
                let Ok(z) = parts[3].parse::<i32>() else { continue };
                rows.push((parts[0].to_string(), seed as u64, x, z));
            }
            if let Err(e) = gpu_crt::verify_records_gpu(&rows, large, origin_only) {
                eprintln!("verify-records failed: {}", e);
                std::process::exit(1);
            }
        }
        "proof" | "bench-crt" => {
            let large = args.iter().any(|a| a == "--large");
            let mut secs = 1.5f64;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--secs" { i += 1; secs = args[i].parse().unwrap_or(1.5); }
                i += 1;
            }
            if let Err(e) = gpu_crt::bench_dual_channels(large, secs) {
                eprintln!("proof failed: {}", e);
                std::process::exit(1);
            }
        }
        "audit" => {
            use std::io::BufRead;
            let large = args.iter().any(|a| a == "--large");
            println!("Single-field CRT diagnostic. The dedicated desert square and independent site survey have separate criteria.");
            let stdin = std::io::stdin();
            let mut n_tot = 0usize;
            let mut n_s0 = 0usize;
            let mut n_crt = 0usize;
            let mut n_both = 0usize;
            println!(
                "{:<24} {:>3} {:>4} | {:>9} {:>3} | {:>6} {:>4} | {:>6} {:>6} | {:>9} | {:>6} {:>6} | {}",
                "BIOME", "N", "MODE", "q", "S0", "max0A", "n0A", "Avol", "Bvol", "CRT_DIST", "A(x,z)", "B(x,z)", "STATUS"
            );
            println!("{}", "-".repeat(122));
            for line in stdin.lock().lines().flatten() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() < 4 { continue; }
                let Some(spec) = find_biome(parts[0]) else { continue };
                let seed: i64 = match parts[1].parse() { Ok(v) => v, Err(_) => continue };
                let x: i32 = match parts[2].parse() { Ok(v) => v, Err(_) => continue };
                let z: i32 = match parts[3].parse() { Ok(v) => v, Err(_) => continue };
                let cfg = MultiSearchConfig::default_for(spec, large, true);
                let a = audit_multi_seed(seed as u64, x, z, &cfg);
                n_tot += 1;
                if a.pass_s0 { n_s0 += 1; }
                if a.crt_recovered { n_crt += 1; }
                if a.pass_s0 && a.crt_recovered { n_both += 1; }
                let status = match (a.pass_s0, a.crt_recovered, a.pass_a, a.pass_b) {
                    (true, true, _, _) => "NEARBY CRT",
                    (false, true, _, _) => "CRT-ONLY (S0 miss)",
                    (_, false, false, _) => "MISS A",
                    (_, false, true, false) => "MISS B",
                    (_, false, true, true) => "MISS CRT",
                };
                let dstr = if a.min_crt_dist == i64::MAX { "none".to_string() } else { format!("{}", a.min_crt_dist) };
                println!(
                    "{:<24} {:>3} {:>4} | {:>9.5} {:>3} | {:>6.2} {:>4} | {:>6.1} {:>6.1} | {:>9} | {:>+6.2} {:>+6.2} | {}",
                    spec.slug,
                    spec.primary.short_name(),
                    spec.mode_short(),
                    a.q,
                    if a.pass_s0 { "OK" } else { "NO" },
                    a.best_0a,
                    a.n_0a,
                    a.best_a_vol,
                    a.best_b_vol,
                    dstr,
                    a.target_oct0a,
                    a.target_oct0b,
                    status
                );
            }
            println!("{}", "-".repeat(122));
            println!("SUMMARY: total={} | pass_S0={}/{} | pass_CRT_downstream={}/{} | PHASE_AND_NEARBY_CRT={}/{}",
                n_tot, n_s0, n_tot, n_crt, n_tot, n_both, n_tot);
        }
        "bench" => {
            let mut large = false;
            let mut secs = 5.0f64;
            let mut q_max_override: Option<f32> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--large" => large = true,
                    "--secs" => { i += 1; secs = args[i].parse().expect("invalid --secs"); }
                    "--q-max" => { i += 1; q_max_override = Some(args[i].parse().expect("invalid --q-max")); }
                    other => panic!("unknown arg: {}", other),
                }
                i += 1;
            }
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
            let mut cfg = SearchConfig::wr_default(large, true);
            if let Some(q) = q_max_override { cfg.q_max = q; }
            println!("=== BENCH 1: Pure Rust + GOLDEN AVX-512 CPU ({} threads, {:.1}s, q_max={}) ===", threads, secs, cfg.q_max);
            cpu_engine::run_cpu_hunt(cfg, 123456789, threads, Some(secs), None);

            match gpu_opencl::check_opencl_device() {
                Ok(dev) => {
                    println!("\n=== BENCH 2: RTX OpenCL GPU + AVX-512 Hybrid ({}, {:.1}s, q_max={}) ===", dev, secs, cfg.q_max);
                    if let Err(e) = gpu_opencl::run_gpu_hunt(cfg, 987654321, threads, Some(secs), None) {
                        eprintln!("GPU bench error: {}", e);
                    }
                }
                Err(e) => println!("\n[INFO] Skipping GPU bench: {}", e),
            }
        }
        "fleet" => {
            let mut gpu_filter: Option<Vec<usize>> = None;
            let mut focus_biomes: Option<Vec<String>> = None;
            let mut large = false;
            let mut unbounded_override: Option<bool> = None; // Default BOUNDED_30M except mushroom_fields-only!
            let mut start_seed = random_seed();
            let mut part_offset = 0usize;
            let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
            let mut slice_secs = 15.0f64;
            let mut refresh_secs = 5.0f64;
            let mut secs: Option<f64> = None;
            let mut out_path = String::from("mycelium_fleet_best.log");
            let mut plain = false;
            let mut http_bind: Option<String> = None;
            let mut hourly_rate = 0.0f64;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--gpus" => {
                        i += 1;
                        if !args[i].eq_ignore_ascii_case("all") {
                            gpu_filter = Some(
                                args[i]
                                    .split(',')
                                    .map(|s| s.trim().parse::<usize>().expect("invalid gpu index"))
                                    .collect(),
                            );
                        }
                    }
                    "--focus" | "--preset" => {
                        i += 1;
                        focus_biomes = Some(
                            args[i]
                                .split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .collect(),
                        );
                    }
                    "--part-offset" => { i += 1; part_offset = args[i].parse().expect("invalid --part-offset"); }
                    "--large" => large = true,
                    "--bounded" => unbounded_override = Some(false),
                    "--unbounded" => unbounded_override = Some(true),
                    "--start" => { i += 1; start_seed = args[i].parse::<i64>().expect("invalid --start") as u64; }
                    "--threads" => { i += 1; threads = args[i].parse().expect("invalid --threads"); }
                    "--slice" => { i += 1; slice_secs = args[i].parse().expect("invalid --slice"); }
                    "--refresh" => { i += 1; refresh_secs = args[i].parse().expect("invalid --refresh"); }
                    "--secs" => { i += 1; secs = Some(args[i].parse().expect("invalid --secs")); }
                    "--out" => { i += 1; out_path = args[i].clone(); }
                    "--http" => { i += 1; http_bind = Some(args[i].clone()); }
                    "--rate" => { i += 1; hourly_rate = args[i].parse().expect("invalid --rate"); }
                    "--plain" => plain = true,
                    other => panic!("unknown arg: {}", other),
                }
                i += 1;
            }

            let only_mushroom = focus_biomes.as_ref().map_or(false, |fb| {
                !fb.is_empty() && fb.iter().all(|q| find_biome(q).map_or(false, |b| b.slug == "mushroom_fields"))
            });
            let unbounded = unbounded_override.unwrap_or(only_mushroom);

            let fcfg = fleet::FleetConfig {
                gpu_filter,
                focus_biomes,
                large_biomes: large,
                unbounded,
                start_seed,
                part_offset,
                cpu_threads: threads,
                slice_secs,
                refresh_secs,
                max_seconds: secs,
                out_path,
                plain,
                http_bind,
                hourly_rate,
            };
            if let Err(e) = fleet::run_fleet(fcfg) {
                eprintln!("Fleet error: {}", e);
                std::process::exit(1);
            }
        }
        "hunt" => {
            let mut biome_arg = String::from("mushroom_fields");
            let mut at_origin = false;
            let mut backend = String::from("auto");
            let mut large = false;
            let mut unbounded_override: Option<bool> = None;
            let mut demo = false;
            let mut q_max_override: Option<f32> = None;
            let mut start_seed = random_seed();
            let mut part_offset = 0usize;
            let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
            let mut secs: Option<f64> = None;
            let mut min_size: Option<u64> = None;
            let mut out_path: Option<String> = None;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--biome" | "--preset" => { i += 1; biome_arg = args[i].clone(); }
                    "--at-origin" => at_origin = true,
                    "--backend" => { i += 1; backend = args[i].clone(); }
                    "--large" => large = true,
                    "--bounded" => unbounded_override = Some(false),
                    "--unbounded" => unbounded_override = Some(true),
                    "--demo" => demo = true,
                    "--q-max" => { i += 1; q_max_override = Some(args[i].parse().expect("invalid --q-max")); }
                    "--start" => { i += 1; start_seed = args[i].parse::<i64>().expect("invalid --start") as u64; }
                    "--part-offset" => { i += 1; part_offset = args[i].parse().expect("invalid --part-offset"); }
                    "--threads" => { i += 1; threads = args[i].parse().expect("invalid --threads"); }
                    "--secs" => { i += 1; secs = Some(args[i].parse().expect("invalid --secs")); }
                    "--min-size" => { i += 1; min_size = Some(args[i].parse().expect("invalid --min-size")); }
                    "--out" => { i += 1; out_path = Some(args[i].clone()); }
                    other => panic!("unknown arg: {}", other),
                }
                i += 1;
            }
            if part_offset > 0 {
                let s0 = (start_seed ^ rng::XRSR_SILVER_RATIO)
                    .wrapping_add((part_offset as u64).wrapping_mul(1u64 << 56).wrapping_mul(rng::XRSR_GOLDEN_RATIO));
                start_seed = s0 ^ rng::XRSR_SILVER_RATIO;
            }

            // Origin (0,0) mode (single biome OR all 56 Overworld biomes simultaneously)
            if at_origin || biome_arg.eq_ignore_ascii_case("all") {
                let target = if biome_arg.eq_ignore_ascii_case("all") {
                    None
                } else {
                    Some(find_biome(&biome_arg).unwrap_or_else(|| {
                        eprintln!("Unknown biome '{}'. Run `mycelium list-biomes`.", biome_arg);
                        std::process::exit(1);
                    }))
                };
                let finds = gpu_multi::run_site_hunt(true, target, large, start_seed, threads, secs, min_size, out_path);
                println!("Origin hunt finished. Verified finds: {}", finds.len());
                return;
            }

            let spec = find_biome(&biome_arg).unwrap_or_else(|| {
                eprintln!("Unknown biome '{}'. Run `mycelium list-biomes`.", biome_arg);
                std::process::exit(1);
            });
            // World border (+/-30M) is default for every biome EXCEPT mushroom_fields!
            let unbounded = unbounded_override.unwrap_or(spec.slug == "mushroom_fields");

            // Dedicated 88.6 B/s fast path for Mushroom Fields
            if spec.slug == "mushroom_fields" {
                let mut cfg = if demo {
                    SearchConfig::fast_demo(large, unbounded)
                } else {
                    SearchConfig::wr_default(large, unbounded)
                };
                if let Some(q) = q_max_override { cfg.q_max = q; }
                if let Some(ms) = min_size { cfg.min_report_area = ms; }

                let use_gpu = match backend.as_str() {
                    "gpu" => true,
                    "cpu" => false,
                    _ => gpu_opencl::check_opencl_device().is_ok(),
                };

                println!(
                    "Starting MYCELIUM | biome=Mushroom Fields | mode={} {} | backend={} | start={} | q_max={} | min_report={:.2}m",
                    if large { "LARGE_BIOMES" } else { "SMALL_BIOMES" },
                    if unbounded { "ALL_331x331(Bounded+Unbounded)" } else { "BOUNDED_30M" },
                    if use_gpu { "RTX_OPENCL+AVX512" } else { "PURE_RUST_AVX512" },
                    start_seed as i64, cfg.q_max, cfg.min_report_area as f64 / 1e6
                );

                if use_gpu {
                    if let Err(e) = gpu_opencl::run_gpu_hunt(cfg, start_seed, threads, secs, out_path) {
                        eprintln!("GPU error: {}", e);
                        std::process::exit(1);
                    }
                } else {
                    let finds = cpu_engine::run_cpu_hunt(cfg, start_seed, threads, secs, out_path);
                    println!("CPU hunt finished. Verified finds: {}", finds.len());
                }
                return;
            }

            // Nether biomes: origin/direct 16-thread hunt
            if spec.dim == DIM_NETHER {
                let finds = gpu_multi::run_site_hunt(false, Some(spec), false, start_seed, threads, secs, min_size, out_path);
                println!("Nether site hunt finished. Verified finds: {}", finds.len());
                return;
            }

            // Generalized RTX 5080 OpenCL + Mod-331 CRT + MC-Measure 26.3 engine for ALL 55 other Overworld biomes!
            let mut mcfg = MultiSearchConfig::default_for(spec, large, unbounded);
            if let Some(q) = q_max_override { mcfg.q_max = q; }
            if let Some(ms) = min_size {
                mcfg.min_report_area = ms;
                mcfg.min_coarse_area = (ms as f64 * 0.65) as u64;
            }

            println!(
                "Starting MYCELIUM-MULTI | biome={} (id={} y={}) | mode={} {} | noise={} ({}) | q_max={} | min_report={:.2}m (WR={:.2}m)",
                spec.name, spec.id, spec.sample_y,
                if large { "LARGE_BIOMES" } else { "SMALL_BIOMES" },
                if unbounded { "ALL_331x331" } else { "BOUNDED_30M" },
                spec.primary.short_name(), spec.mode_short(),
                mcfg.q_max, mcfg.min_report_area as f64 / 1e6,
                spec.wr_target(large, false) as f64 / 1e6
            );

            if let Err(e) = gpu_multi::run_multi_gpu_hunt(mcfg, start_seed, threads, secs, out_path) {
                eprintln!("GPU multi-biome error: {}", e);
                std::process::exit(1);
            }
        }
        "dashboard" => {
            let mut bind_addr = "127.0.0.1:8088".to_string();
            let mut pods: Vec<(String, String)> = Vec::new();
            let mut logs: Vec<(String, String)> = Vec::new();
            let mut default_large = true;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--http" => { i += 1; bind_addr = args[i].clone(); }
                    "--small" => default_large = false,
                    "--large" => default_large = true,
                    "--pod" => {
                        i += 1;
                        let raw = &args[i];
                        let (label, url) = match raw.split_once('=') {
                            Some((l, u)) if !l.contains("://") => (l.to_string(), u.to_string()),
                            _ => (format!("pod{}", pods.len()), raw.clone()),
                        };
                        pods.push((label, url));
                    }
                    "--log" => {
                        i += 1;
                        let raw = &args[i];
                        let (label, path) = match raw.split_once('=') {
                            Some((l, p)) => (l.to_string(), p.to_string()),
                            None => (format!("log{}", logs.len()), raw.clone()),
                        };
                        logs.push((label, path));
                    }
                    other => {
                        eprintln!("Unknown dashboard flag: {}", other);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            if let Err(e) = web_ui::run_dashboard_server(&bind_addr, &pods, &logs, default_large) {
                eprintln!("Dashboard error: {}", e);
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("Unknown command: {}", other);
            print_usage();
            std::process::exit(1);
        }
    }
}
