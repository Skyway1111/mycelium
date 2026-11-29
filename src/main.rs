mod connectivity;
mod biomes;
mod cpu_engine;
mod crt;
mod engine_control;
mod fleet;
mod gpu_crt;
mod gpu_multi;
mod gpu_opencl;
mod gpu_ulb;
#[cfg(feature = "gui")]
mod gui;
mod kernels;
mod mc_verify;
mod multi_crt;
mod noise;
mod rng;
mod sniper;
mod ulb_audit;
mod ulb_crt;
mod verifier;
mod web_ui;
mod wr_sync;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::biomes::{find_biome, print_biome_catalog};
use crate::crt::{dedup_candidates, process_crunchy_seed, process_gpu_a_hits, SearchConfig, SeedScratch, StageCounters};
use crate::mc_verify::{biome_at_quart, init_mc_lut, measure_exact, measure_exact_bounded, DIM_NETHER, DIM_OVERWORLD};
use crate::multi_crt::{audit_multi_seed, MultiSearchConfig};
use crate::rng::{check_seed_l2_scalar, seed_l2_score};
use crate::ulb_crt::UlbConfig;
use crate::verifier::{load_ulb_records, measure_exact_ulb, verify_exact_island, EXTENDED_WRS, KNOWN_WRS};

fn print_usage() {
    println!(
        "mycelium — Analytical Minecraft 1.18–26.3+ All-Biome WR Hunter (Mod-331 CRT + AVX-512 + RTX OpenCL)

USAGE:
  mycelium gui                           Launch native desktop GUI (configure, live analytics, deduplicated history, 2D map)
  mycelium list-biomes                   List all 56 Overworld + 4 Nether 26.3 biomes & current spreadsheet WRs
  mycelium sync-wrs [url|file] [--no-ai] [--reset]
                                         Scan Google Sheets URL or local .xlsx/.csv/.tsv and update current WR values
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
  mycelium ulb <hunt|verify|profile|measure|audit> [OPTIONS]
                                         Specialized 135 B/s ULB Mushroom Island white-whale engine (`ulb --help`)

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
    let _ = wr_sync::load_persisted_wrs();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "list-biomes" => print_biome_catalog(),
        "sync-wrs" => {
            if args.iter().any(|a| a == "--reset") {
                match wr_sync::reset_wrs_to_defaults() {
                    Ok(()) => println!("Reset all WR values back to compiled defaults."),
                    Err(e) => {
                        eprintln!("sync-wrs --reset failed: {e}");
                        std::process::exit(1);
                    }
                }
                return;
            }
            let include_ai = !args.iter().any(|a| a == "--no-ai");
            let source = args[1..]
                .iter()
                .find(|a| !a.starts_with("--"))
                .map(|s| s.as_str())
                .unwrap_or(wr_sync::OFFICIAL_SPREADSHEET_URL);
            match wr_sync::scan_and_apply_source(source, wr_sync::WrSheetTarget::Auto, include_ai) {
                Ok(rep) => {
                    println!(
                        "Synced {} ({} tab(s), {} row(s)): {} updated, {} unchanged",
                        rep.source,
                        rep.tabs_scanned,
                        rep.rows_matched,
                        rep.changes.len(),
                        rep.unchanged
                    );
                    for c in &rep.changes {
                        let tag = format!(
                            "{}{}",
                            if c.large { "LB" } else { "SB" },
                            if c.origin { "@0,0" } else { "" }
                        );
                        let pct = if c.old_area > 0 {
                            (c.new_area as f64 / c.old_area as f64 - 1.0) * 100.0
                        } else {
                            0.0
                        };
                        println!(
                            "  {:<25} {:<8} {:>13} -> {:>13} ({:+.1}%)",
                            c.biome_name, tag, c.old_area, c.new_area, pct
                        );
                    }
                }
                Err(e) => {
                    eprintln!("sync-wrs failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        "verify" => cmd_verify(),
        "measure" => cmd_measure(&args[1..]),
        "audit-sites" => audit_sites(&args[1..]),
        "verify-records" => {
            use std::io::BufRead;
            let large = args.iter().any(|a| a == "--large");
            let origin_only = args.iter().any(|a| a == "--origin");
            let probe = args.iter().any(|a| a == "--probe");
            let sniper = args.iter().any(|a| a == "--sniper");
            if sniper {
                if let Err(e) = gpu_crt::verify_sniper_profiles_gpu(large) {
                    eprintln!("verify-records --sniper failed: {}", e);
                    std::process::exit(1);
                }
                return;
            }
            let mut rows = Vec::new();
            for line in std::io::stdin().lock().lines().flatten() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() < 4 { continue; }
                let Ok(seed) = parts[1].parse::<i64>() else { continue };
                let Ok(x) = parts[2].parse::<i32>() else { continue };
                let Ok(z) = parts[3].parse::<i32>() else { continue };
                rows.push((parts[0].to_string(), seed as u64, x, z));
            }
            let res = if probe {
                gpu_crt::probe_records_gpu(&rows, large)
            } else {
                gpu_crt::verify_records_gpu(&rows, large, origin_only)
            };
            if let Err(e) = res {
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
            let mut origin_mode: Option<engine_control::SearchScope> = None;
            let mut sniper_flag = false;
            let mut biome_rules: std::collections::HashMap<String, engine_control::BiomeRule> =
                std::collections::HashMap::new();
            let mut channel_overrides: std::collections::HashMap<String, engine_control::ChannelTuning> =
                std::collections::HashMap::new();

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
                    "--min-area" => {
                        i += 1;
                        for entry in args[i].split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let (slug_q, raw_val) = entry
                                .split_once('=')
                                .expect("--min-area expects biome=blocks (e.g. forest=1.5B)");
                            let spec = find_biome(slug_q.trim()).unwrap_or_else(|| {
                                panic!("Unknown biome '{}' in --min-area", slug_q);
                            });
                            let clean = raw_val.trim().replace(['_', ','], "").to_ascii_lowercase();
                            let (num_s, mult) = if let Some(s) = clean.strip_suffix('b') {
                                (s, 1e9)
                            } else if let Some(s) = clean.strip_suffix('m') {
                                (s, 1e6)
                            } else if let Some(s) = clean.strip_suffix('k') {
                                (s, 1e3)
                            } else {
                                (clean.as_str(), 1.0)
                            };
                            let blocks = (num_s.parse::<f64>().expect("invalid --min-area value") * mult)
                                .round() as u64;
                            biome_rules.entry(spec.slug.to_string()).or_default().min_area = Some(blocks);
                        }
                    }
                    "--keep-hunting" => {
                        i += 1;
                        for slug_q in args[i].split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let spec = find_biome(slug_q).unwrap_or_else(|| {
                                panic!("Unknown biome '{}' in --keep-hunting", slug_q);
                            });
                            biome_rules.entry(spec.slug.to_string()).or_default().keep_hunting_past_wr = true;
                        }
                    }
                    "--ch-gate" => {
                        i += 1;
                        // Syntax: C_EXT:q_max=0.0008,hi_cut=0.26
                        let (ch_name, kvs) = args[i]
                            .split_once(':')
                            .expect("--ch-gate expects CHANNEL:key=val,... (e.g. C_EXT:q_max=0.0008)");
                        let entry = channel_overrides
                            .entry(ch_name.trim().to_ascii_uppercase())
                            .or_default();
                        for kv in kvs.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let (k, v) = kv.split_once('=').expect("invalid key=val in --ch-gate");
                            let fv: f32 = v.trim().parse().expect("invalid float in --ch-gate");
                            match k.trim() {
                                "q_max" | "p" => entry.q_max = Some(fv),
                                "hi_cut" => entry.hi_cut = Some(fv),
                                "lo_cut" => entry.lo_cut = Some(fv),
                                "sum_min" => entry.sum_min = Some(fv),
                                "ab01_min" => entry.ab01_min = Some(fv),
                                other => panic!("unknown --ch-gate field '{}'", other),
                            }
                        }
                    }
                    "--part-offset" => { i += 1; part_offset = args[i].parse().expect("invalid --part-offset"); }
                    "--large" => large = true,
                    "--bounded" => unbounded_override = Some(false),
                    "--unbounded" => unbounded_override = Some(true),
                    "--origin-turbo" | "--at-origin" => origin_mode = Some(engine_control::SearchScope::OriginOnlyTurbo),
                    "--origin-exact" => origin_mode = Some(engine_control::SearchScope::OriginOnlyExact),
                    "--sniper" => sniper_flag = true,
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
            let mut scope = origin_mode.unwrap_or(if unbounded {
                engine_control::SearchScope::Unbounded
            } else {
                engine_control::SearchScope::Bounded30M
            });

            if sniper_flag {
                if let Some(ref fb) = focus_biomes {
                    if fb.len() == 1 {
                        if let Some(spec) = find_biome(&fb[0]) {
                            if let Some(prof) = sniper::sniper_profile(spec.slug, large) {
                                if origin_mode.is_none() && unbounded_override.is_none() {
                                    scope = prof.scope;
                                }
                                channel_overrides
                                    .entry(prof.channel.to_string())
                                    .or_insert_with(|| prof.to_channel_tuning());
                                biome_rules
                                    .entry(spec.slug.to_string())
                                    .or_insert_with(|| prof.to_biome_rule());
                                println!(
                                    "[SNIPER] Loaded WR-verified {} profile for {}: {}",
                                    if large { "LB" } else { "SB" },
                                    spec.name,
                                    prof.summary_line()
                                );
                            }
                        }
                    }
                }
            }

            let fcfg = fleet::FleetConfig {
                gpu_filter,
                focus_biomes,
                large_biomes: large,
                unbounded: scope.is_unbounded(),
                scope,
                biome_rules,
                channel_overrides,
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
                control: None,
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
        "gui" => {
            #[cfg(feature = "gui")]
            {
                if let Err(e) = gui::launch_gui() {
                    eprintln!("GUI error: {}", e);
                    std::process::exit(1);
                }
            }
            #[cfg(not(feature = "gui"))]
            {
                eprintln!("This binary was built without the `gui` feature. Rebuild with `cargo build --release`.");
                std::process::exit(1);
            }
        }
        "ulb" => run_ulb_cli(&args[1..]),
        other => {
            eprintln!("Unknown command: {}", other);
            print_usage();
            std::process::exit(1);
        }
    }
}

fn print_ulb_usage() {
    println!(
        "mycelium ulb — Specialized ULB (Unbounded Large Biomes) Mushroom Island White-Whale Hunter
               All-GPU Meet-in-the-Middle Mod-331 CRT + AVX-512 + Zero-Dep Multi-GPU OpenCL

USAGE:
  mycelium ulb hunt [OPTIONS]      Hunt ULB Mushroom Islands across 1..N GPUs (default: whale preset)
  mycelium ulb verify [OPTIONS]    Run all 40 official ULB WRs through the LIVE GPU + CRT + exact pipeline
  mycelium ulb profile [OPTIONS]   Hardware-timed per-kernel GPU breakdown & funnel pass rates
  mycelium ulb measure <seed> <x> <z>
                                   Exact 1:4 ULB flood-fill measurement (cubiomes/MC 1.18-26.3 parity)
  mycelium ulb audit [tsv]         Print 40-record ULB anatomy table (default: ulb_records.tsv)

OPTIONS:
  --gpus <all|0,1,...>         OpenCL GPU indices to use (default: all)
  --preset <wr|whale|wide>     wr (turbo 200M+ WRs/hr, q<=1.15), whale (default, 19/20 Top20), wide (40/40)
  --q-max <float>              Override Stage-0 quadratic phase threshold (default: 1.50)
  --s8a <float>                Override Stage-2 0A 8-term score threshold (default: -14.95)
  --a04 <int>                  Override Stage-4 A04 count threshold (default: 40)
  --gate <name=value>          Override any UlbConfig gate by field name (e.g. --gate min_b01=23); repeatable
  --min-size <blocks>          Minimum exact verified area in blocks^2 to report (default: 175000000)
  --start <seed>               Starting 64-bit seed (shared across cluster pods)
  --node <name>                Node label for multi-pod dashboard (default: pod0)
  --part-offset <N>            Global 2^58-seed partition offset (e.g. 0 for pod0, 4 for pod1)
  --peers <url1,url2,...>      Peer pod base URLs to stream & merge into the live HTTP dashboard
  --threads <N>                CPU threads for CRT + async 3-tier verifier (default: all logical cores)
  --secs <N>                   Stop after N seconds (default: run forever)
  --out <file>                 Append verified hits to file (default: ulb_hits.log)
  --http <host:port>           Serve live ULB web dashboard (e.g. 0.0.0.0:8080)
  --hourly-rate <usd>          Cloud GPU hourly rate for live spend tracker on dashboard
  --exact-top <N>              In `verify`, run exact 1:4 verification on top N records (default: 3)
"
    );
}

fn run_ulb_cli(args: &[String]) {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_ulb_usage();
        return;
    }

    struct UlbCliOpts {
        cfg: UlbConfig,
        gpu_filter: Option<Vec<usize>>,
        start_seed: u64,
        threads: usize,
        secs: Option<f64>,
        out_path: Option<String>,
        http_bind: Option<String>,
        hourly_rate: f64,
        node_name: String,
        part_offset: usize,
        peers: Vec<String>,
        exact_top: usize,
    }

    let parse_ulb = |opts: &[String]| -> UlbCliOpts {
        let mut cfg = UlbConfig::white_whale();
        let mut gpu_filter: Option<Vec<usize>> = None;
        let mut start_seed = random_seed();
        let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let mut secs: Option<f64> = None;
        let mut out_path: Option<String> = None;
        let mut http_bind: Option<String> = None;
        let mut hourly_rate: f64 = 0.0;
        let mut node_name = "pod0".to_string();
        let mut part_offset = 0usize;
        let mut peers: Vec<String> = Vec::new();
        let mut exact_top = 3usize;

        let mut i = 0;
        while i < opts.len() {
            if opts[i] == "--preset" && i + 1 < opts.len() {
                cfg = match opts[i + 1].as_str() {
                    "wr" => UlbConfig::wr(),
                    "whale" => UlbConfig::white_whale(),
                    "wide" => UlbConfig::wide(),
                    other => panic!("unknown preset '{}', use wr, whale, or wide", other),
                };
            }
            i += 1;
        }

        i = 0;
        while i < opts.len() {
            match opts[i].as_str() {
                "--preset" => { i += 1; }
                "--gpus" => {
                    i += 1;
                    if !opts[i].eq_ignore_ascii_case("all") {
                        gpu_filter = Some(
                            opts[i]
                                .split(',')
                                .map(|s| s.trim().parse::<usize>().expect("invalid gpu index"))
                                .collect(),
                        );
                    }
                }
                "--q-max" => { i += 1; cfg.set("q_max", &opts[i]); }
                "--s8a" => { i += 1; cfg.set("s8_0a", &opts[i]); }
                "--a04" => { i += 1; cfg.set("min_a04", &opts[i]); }
                "--min-size" => { i += 1; cfg.set("min_report_area", &opts[i]); }
                "--gate" => {
                    i += 1;
                    let (k, v) = opts[i].split_once('=').expect("--gate expects name=value");
                    cfg.set(k, v);
                }
                "--start" => { i += 1; start_seed = opts[i].parse::<i64>().expect("invalid --start") as u64; }
                "--node" => { i += 1; node_name = opts[i].clone(); }
                "--part-offset" => { i += 1; part_offset = opts[i].parse().expect("invalid --part-offset"); }
                "--peers" => {
                    i += 1;
                    peers = opts[i]
                        .split(',')
                        .map(|s| s.trim().trim_end_matches('/').to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
                "--threads" => { i += 1; threads = opts[i].parse().expect("invalid --threads"); }
                "--secs" => { i += 1; secs = Some(opts[i].parse().expect("invalid --secs")); }
                "--out" => { i += 1; out_path = Some(opts[i].clone()); }
                "--http" => { i += 1; http_bind = Some(opts[i].clone()); }
                "--hourly-rate" => { i += 1; hourly_rate = opts[i].parse().expect("invalid --hourly-rate"); }
                "--exact-top" => { i += 1; exact_top = opts[i].parse().expect("invalid --exact-top"); }
                other => panic!("unknown ulb arg: {}", other),
            }
            i += 1;
        }

        UlbCliOpts {
            cfg, gpu_filter, start_seed, threads, secs, out_path,
            http_bind, hourly_rate, node_name, part_offset, peers, exact_top,
        }
    };

    match args[0].as_str() {
        "hunt" => {
            let o = parse_ulb(&args[1..]);
            let out = o.out_path.or_else(|| Some("ulb_hits.log".to_string()));
            if let Err(e) = gpu_ulb::run_ulb_hunt(
                o.cfg, o.gpu_filter, o.start_seed, o.threads, o.secs, out,
                o.http_bind, o.hourly_rate, o.node_name, o.part_offset, o.peers,
            ) {
                eprintln!("ULB hunt error: {}", e);
                std::process::exit(1);
            }
        }
        "verify" => {
            let o = parse_ulb(&args[1..]);
            let records = load_ulb_records();
            if let Err(e) = gpu_ulb::verify_ulb_records_gpu(&records, &o.cfg, o.exact_top) {
                eprintln!("ULB verify error: {}", e);
                std::process::exit(1);
            }
        }
        "profile" => {
            let o = parse_ulb(&args[1..]);
            if let Err(e) = gpu_ulb::profile_ulb_gpu(&o.cfg, o.secs.unwrap_or(5.0), o.start_seed) {
                eprintln!("ULB profile error: {}", e);
                std::process::exit(1);
            }
        }
        "measure" => {
            if args.len() < 4 {
                eprintln!("usage: mycelium ulb measure <seed> <x> <z>");
                std::process::exit(1);
            }
            let seed = args[1].parse::<i64>().expect("invalid seed") as u64;
            let x = args[2].parse::<i64>().expect("invalid x");
            let z = args[3].parse::<i64>().expect("invalid z");
            let t0 = Instant::now();
            match measure_exact_ulb(seed, x, z) {
                Some(isl) => println!(
                    "ULB Mushroom Fields | Seed={} | Centroid=({},{}) | 1:4 Cells={} | Area={} ({:.3}m) | Dims={}x{} | {} | {:.2}s",
                    isl.seed, isl.centroid_x, isl.centroid_z,
                    isl.area_blocks / 16, isl.area_blocks, isl.area_blocks as f64 / 1e6,
                    isl.width_blocks, isl.height_blocks,
                    if isl.is_bounded { "BOUNDED" } else { "UNBOUNDED" },
                    t0.elapsed().as_secs_f64()
                ),
                None => println!("No ULB Mushroom Fields found near ({}, {})", x, z),
            }
        }
        "audit" => {
            let path = args.get(1).map(|s| s.as_str()).unwrap_or("ulb_records.tsv");
            ulb_audit::run_ulb_audit(path);
        }
        other => {
            eprintln!("Unknown ulb command: {}", other);
            print_ulb_usage();
            std::process::exit(1);
        }
    }
}
