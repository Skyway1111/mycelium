// Without the GUI, its engine-control API (snapshots, interval planning, WR metadata) is unused.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

mod biomes;
mod cl;
mod connectivity;
mod cpu_engine;
mod crt;
mod engine_control;
mod fleet;
mod gpu_crt;
mod gpu_lava;
mod gpu_mushroom;
mod gpu_ulb;
#[cfg(feature = "gui")]
#[path = "../frontend/gui/mod.rs"]
mod gui;
mod kernels;
mod lava_verify;
mod mc_verify;
mod noise;
mod rng;
mod sniper;
mod ulb_audit;
mod ulb_crt;
mod verifier;
mod web_ui;
mod wr_sync;

use std::collections::HashMap;
use std::io::BufRead;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::biomes::{find_biome, print_biome_catalog, BiomeSpec};
use crate::crt::{dedup_candidates, process_crunchy_seed, process_gpu_a_hits, SearchConfig, SeedScratch, StageCounters};
use crate::engine_control::SearchScope;
use crate::mc_verify::{biome_at_quart, init_mc_lut, measure_exact, DIM_NETHER, DIM_OVERWORLD};
use crate::rng::{check_seed_l2_scalar, seed_l2_score};
use crate::ulb_crt::UlbConfig;
use crate::verifier::{load_ulb_records, measure_exact_ulb, verify_exact_island, EXTENDED_WRS, KNOWN_WRS};

const USAGE: &str = "mycelium — Analytical Minecraft 1.18–26.3+ All-Biome WR Hunter (Mod-331 CRT + AVX-512 + RTX OpenCL)

USAGE:
  mycelium gui                           Launch native desktop GUI (configure, live analytics, deduplicated history, 2D map)
  mycelium list-biomes                   List all 56 Overworld + 4 Nether 26.3 biomes & current spreadsheet WRs
  mycelium sync-wrs [url|file] [--no-ai] [--reset]
                                         Scan Google Sheets URL or local .xlsx/.csv/.tsv and update current WR values
  mycelium verify                        Verify Mushroom CPU+GPU CRT parity + 26.3 multi-biome MC-Measure parity
  mycelium proof [--secs N] [--large]    Live GPU proof-of-work across every unified GPU channel
  mycelium verify-records [--large] [--origin] [--probe | --sniper]
                                         Test spreadsheet WR seeds on stdin (`slug seed x z`) through the live GPU kernels
  mycelium audit-sites [--large] [--anchor | --at-origin] [--exact]
                                         Replay local connectivity on stdin rows: slug seed x z [y]
  mycelium measure <seed> <x> <z> [--large] [--y Y] [--nether] [--bounded]
                                         Exact MC-Measure 26.3 1:4 flood-fill (with official river bridging)
  mycelium bench [--large] [--secs N] [--q-max Q]
                                         Benchmark the AVX-512 CPU vs OpenCL GPU Mushroom Fields engines
  mycelium hunt [OPTIONS]                Hunt one biome (`fleet --focus <biome> --sniper`; Mushroom/Nether keep dedicated engines)
  mycelium fleet [OPTIONS]               Multi-GPU all-56-biomes unified GPU hunter with live leaderboard & web UI
  mycelium dashboard [OPTIONS]           Live multi-pod / local-log tabbed Biome Records web dashboard (Overall & 0,0)
  mycelium ulb <hunt|verify|profile|measure|audit> [OPTIONS]
                                         Specialized ULB Mushroom Island white-whale engine (`ulb --help`)
  mycelium lava <hunt|verify|profile|measure> [OPTIONS]
                                         Blazing-fast GPU Overworld Underground Lava Sea WR hunter (`lava --help`)

DASHBOARD OPTIONS:
  --http <addr:port>      Bind address (default: 127.0.0.1:8088)
  --pod [label=]<url>     Repeatable live fleet pod base URL (e.g. pod0=https://...-8080.proxy.runpod.net)
  --log [label=]<path>    Repeatable local fleet log file to inspect offline or alongside live pods
  --small                 Default to Small Biomes WR targets when inspecting offline logs (default: Large Biomes)

FLEET OPTIONS:
  --gpus <all|0,1,..>     OpenCL GPU indices to use (default: all detected GPUs)
  --preset <b1,b2,...>    Lock onto one or more biome presets (alias for --focus; see `list-biomes`)
  --focus <b1,b2,...>     Optional comma-separated biome slugs to focus on (default: all 56 Overworld biomes)
  --sniper                Single-biome focus: load its WR-verified channel gates and scope
  --origin-turbo | --origin-exact
                          Hunt (0,0) records only (`--at-origin` = turbo)
  --min-area <b=N,...>    Per-biome minimum exact area (e.g. forest=1.5B)
  --keep-hunting <b,...>  Keep ratcheting these biomes past their WR
  --ch-gate <CH:k=v,...>  Override channel gates (q_max, hi_cut, lo_cut, sum_min, ab01_min)
  --part-offset <N>       Disjoint 2^56-seed partition (0..255) for multi-pod clusters (default: 0)
  --unbounded             Search past the +/-30M Minecraft world border (default: bounded +/-30M for official WRs)
  --slice <secs>          Seconds per channel slice before GPU rotates to least-searched channel (default: 15)
  --refresh <secs>        Live leaderboard refresh interval in seconds (default: 5)
  --http <addr:port>      Serve live browser dashboard on addr:port (e.g. 0.0.0.0:8080)
  --rate <usd_per_hr>     Optional hourly rate shown in web dashboard spend tracker
  --plain                 Print snapshots without ANSI clear-screen (for log files / non-TTY)
  --large / --start / --threads / --secs / --out (default: mycelium_fleet_best.log)

HUNT OPTIONS:
  --preset <slug|all>     Target biome preset (alias for --biome; default: mushroom_fields; see `list-biomes`)
  --biome <slug|all>      Target biome slug (`all` hunts (0,0) records of every Overworld biome)
  --at-origin             Hunt (0,0) records only
  --backend <gpu|cpu>     Mushroom Fields compute backend (default: gpu if an OpenCL GPU is available)
  --large                 Search Large Biomes instead of Small Biomes
  --bounded / --unbounded World border +/-30M filter (default: bounded for all biomes except mushroom_fields)
  --demo                  Relaxed Mushroom Fields thresholds
  --q-max <float>         Override the Stage 0 gate (`q_max`)
  --start <seed>          Starting 64-bit seed (default: random)
  --part-offset <N>       Disjoint 2^56-seed partition offset for multi-pod clusters (default: 0)
  --threads <N>           CPU threads (default: all logical cores)
  --secs <N>              Stop after N seconds (default: run forever)
  --min-size <blocks>     Minimum exact area in blocks^2 to report
  --out <file>            Append verified hits to file
";

const ULB_USAGE: &str = "mycelium ulb — Specialized ULB (Unbounded Large Biomes) Mushroom Island White-Whale Hunter
               All-GPU Meet-in-the-Middle Mod-331 CRT + AVX-512 + Zero-Dep Multi-GPU OpenCL

USAGE:
  mycelium ulb hunt [OPTIONS]      Hunt ULB Mushroom Islands across 1..N GPUs (default: whale preset)
  mycelium ulb verify [OPTIONS]    Run all 40 official ULB WRs through the LIVE GPU + CRT + exact pipeline
  mycelium ulb profile [OPTIONS]   Hardware-timed per-kernel GPU breakdown & funnel pass rates
  mycelium ulb measure <seed> <x> <z>
                                   Exact 1:4 ULB flood-fill measurement (cubiomes/MC 1.18-26.3 parity)
  mycelium ulb audit [tsv]         Print 40-record ULB anatomy table (default: built-in ulb_records.tsv)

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
";

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}

/// Flag cursor over CLI arguments; a missing or malformed value exits with a message.
struct Args<'a>(std::slice::Iter<'a, String>);

impl<'a> Args<'a> {
    fn new(a: &'a [String]) -> Self {
        Self(a.iter())
    }

    fn next(&mut self) -> Option<&'a str> {
        self.0.next().map(String::as_str)
    }

    fn str(&mut self, flag: &str) -> &'a str {
        self.next().unwrap_or_else(|| die(format!("{flag} needs a value")))
    }

    fn val<T: std::str::FromStr>(&mut self, flag: &str) -> T {
        let s = self.str(flag);
        s.parse().unwrap_or_else(|_| die(format!("invalid {flag} value '{s}'")))
    }

    /// A seed given as a signed 64-bit integer (Minecraft's notation).
    fn seed(&mut self, flag: &str) -> u64 {
        self.val::<i64>(flag) as u64
    }

    fn list(&mut self, flag: &str) -> Vec<String> {
        self.str(flag).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    }
}

fn biome_or_die(slug: &str) -> &'static BiomeSpec {
    find_biome(slug).unwrap_or_else(|| die(format!("Unknown biome '{slug}'. Run `mycelium list-biomes`.")))
}

fn gpu_filter(s: &str) -> Option<Vec<usize>> {
    (!s.eq_ignore_ascii_case("all")).then(|| s.split(',').map(|v| v.trim().parse().unwrap_or_else(|_| die(format!("invalid gpu index '{v}'")))).collect())
}

fn all_threads() -> usize {
    std::thread::available_parallelism().map_or(8, |n| n.get())
}

fn random_seed() -> u64 {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    rng::mix64(t ^ 0x9e3779b97f4a7c15)
}

/// Rows `slug seed x z ...` from stdin (malformed lines skipped).
fn stdin_rows() -> Vec<(String, u64, i32, i32)> {
    std::io::stdin()
        .lock()
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| {
            let p: Vec<&str> = line.split_whitespace().collect();
            Some((p.first()?.to_string(), p.get(1)?.parse::<i64>().ok()? as u64, p.get(2)?.parse().ok()?, p.get(3)?.parse().ok()?))
        })
        .collect()
}

fn cmd_verify() -> Result<(), String> {
    println!("=== MYCELIUM 1.18–26.3 PRODUCTION VERIFICATION (CPU + RTX GPU KERNELS, q_max=0.0025) ===\n");
    let seeds = |large: bool| -> Vec<u64> { KNOWN_WRS.iter().filter(|w| w.large == large).map(|w| w.seed as u64).collect() };
    let gpu_present = cl::first_gpu().is_ok();
    let gpu = [false, true].map(|large| gpu_mushroom::verify_gpu_seeds(&seeds(large), &SearchConfig::wr_default(large, true)));
    let gpu_maps = match gpu {
        [Ok(sb), Ok(lb)] => Some([sb, lb]),
        [sb, lb] if gpu_present => return Err(format!("[FAIL] GPU present but verify_gpu_seeds failed: {:?} / {:?}", sb.err(), lb.err())),
        _ => None,
    };
    let near = |c: &crt::CrtCandidate, wr: &verifier::KnownWr| {
        let tol = if wr.large { 32000 } else { 8000 };
        (c.block_x - wr.x).abs() <= tol && (c.block_z - wr.z).abs() <= tol
    };

    let mut all_pass = true;
    for wr in KNOWN_WRS {
        let t0 = Instant::now();
        let cfg = SearchConfig::wr_default(wr.large, true);
        let q = seed_l2_score(wr.seed as u64, wr.large);
        let l2_pass = check_seed_l2_scalar(wr.seed as u64, wr.large, cfg.q_max);
        let mut scratch = SeedScratch::new();
        let mut cands = Vec::new();
        if l2_pass {
            process_crunchy_seed(wr.seed as u64, &cfg, &mut scratch, &mut StageCounters::default(), &mut cands);
            dedup_candidates(&mut cands, wr.large);
        }
        let cpu_rec = cands.iter().find(|c| near(c, wr)).copied();
        let gpu_rec = gpu_maps.as_ref().and_then(|m| m[wr.large as usize].get(&(wr.seed as u64))).and_then(|peaks| {
            let mut g = Vec::new();
            process_gpu_a_hits(wr.seed as u64, peaks, &cfg, &mut scratch, &mut StageCounters::default(), &mut g);
            dedup_candidates(&mut g, wr.large);
            g.iter().find(|c| near(c, wr)).copied()
        });
        let at = gpu_rec.or(cpu_rec);
        let exact = verify_exact_island(wr.seed as u64, at.map_or(wr.x, |c| c.block_x), at.map_or(wr.z, |c| c.block_z), wr.large, 1_000_000);
        let area_m = exact.as_ref().map_or(0.0, |i| i.area_blocks as f64 / 1e6);
        let area_ok = exact.is_some() && (area_m - wr.reported_m).abs() / wr.reported_m <= 0.005;
        let ok = l2_pass && cpu_rec.is_some() && (!gpu_present || gpu_rec.is_some()) && area_ok;
        all_pass &= ok;
        let dt = t0.elapsed().as_secs_f64();
        match (cpu_rec, exact.as_ref()) {
            (Some(c), Some(isl)) if ok => println!(
                "[PASS] {} | q={:.5} | {} CRT=({},{}) [A04={} B04={} coll={}] | exact={:.3}m vs WR={:.2}m | dims={}x{} | {:.2}s",
                wr.label, q, if gpu_present { "CPU+GPU" } else { "CPU" }, c.block_x, c.block_z, c.a_cnt, c.b_cnt, c.coll_cnt,
                area_m, wr.reported_m, isl.width_blocks, isl.height_blocks, dt
            ),
            _ => println!(
                "[FAIL] {} | q={:.5} l2={} cpu={} gpu={} area_ok={} exact={:.3}m vs {:.2}m | {:.2}s",
                wr.label, q, l2_pass, cpu_rec.is_some(), gpu_rec.is_some(), area_ok, area_m, wr.reported_m, dt
            ),
        }
    }

    println!("\n=== EXTENDED HISTORICAL CRT CHECK (downstream recall past Stage 0) ===");
    for wr in EXTENDED_WRS {
        let cfg = SearchConfig::wr_default(wr.large, true);
        let mut counters = StageCounters::default();
        let mut cands = Vec::new();
        process_crunchy_seed(wr.seed as u64, &cfg, &mut SeedScratch::new(), &mut counters, &mut cands);
        dedup_candidates(&mut cands, wr.large);
        let rec = cands.iter().find(|c| near(c, wr));
        println!(
            "[{}] {} | q={:.5} | CRT={} (A04={} B04={} cands={}) | WR={:.2}m",
            if rec.is_some() { "RECOVERED" } else { "MISS     " },
            wr.label, seed_l2_score(wr.seed as u64, wr.large),
            rec.map_or("none".to_string(), |c| format!("({},{}) coll={}", c.block_x, c.block_z, c.coll_cnt)),
            counters.passed_a04_seeds, counters.passed_b04_seeds, cands.len(), wr.reported_m
        );
    }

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
        let spec = biome_or_die(slug);
        let t0 = Instant::now();
        let area = measure_exact(seed as u64, false, spec.dim, spec.id, spec.sample_y, x, z, 20_000_000, false, None).map_or(0, |h| h.area_blocks);
        let pct_err = (area as f64 - expected as f64).abs() / expected as f64 * 100.0;
        all_pass &= pct_err <= 0.1;
        println!(
            "[{}] {:15} | seed={} pos=({},{}) y={} | got={} vs sheet={} (diff={:.4}%) | {:.2}s",
            if pct_err <= 0.1 { "PASS" } else { "FAIL" }, spec.name, seed, x, z, spec.sample_y, area, expected, pct_err, t0.elapsed().as_secs_f64()
        );
    }
    if all_pass { Ok(()) } else { Err("verification failed".into()) }
}

fn cmd_measure(args: &[String]) -> Result<(), String> {
    let [seed, x, z, rest @ ..] = args else { die("usage: mycelium measure <seed> <x> <z> [--large] [--y Y] [--nether] [--bounded]") };
    let p = |s: &String, what| s.parse::<i64>().unwrap_or_else(|_| die(format!("invalid {what} '{s}'")));
    let (seed, x, z) = (p(seed, "seed") as u64, p(x, "x") as i32, p(z, "z") as i32);
    let (mut large, mut bounded, mut y, mut dim) = (false, false, None, DIM_OVERWORLD);
    let mut a = Args::new(rest);
    while let Some(f) = a.next() {
        match f {
            "--large" => large = true,
            "--bounded" => bounded = true,
            "--nether" => dim = DIM_NETHER,
            "--y" => y = Some(a.val::<i32>(f)),
            other => die(format!("unknown arg: {other}")),
        }
    }
    let y = y.unwrap_or(if dim == DIM_NETHER { 64 } else { 256 });
    init_mc_lut();
    let t0 = Instant::now();
    let bid = biome_at_quart(seed, large, dim, x >> 2, y >> 2, z >> 2);
    let bname = biomes::find_biome_by_id(bid).map_or("unknown", |b| b.name);
    let max_cells = if large { 250_000_000 } else { 30_000_000 };
    match measure_exact(seed, large, dim, bid, y, x, z, max_cells, bounded, None) {
        Some(hit) => println!(
            "Biome: {} (id={}) {} | Y={} | Seed={} | Pos=({},{}) | 1:4 Size: {} | Blocks^2: {} ({:.3}m) | Dims={}x{} | {:.2}s",
            bname, bid, if large { "LB" } else { "SB" }, y, seed as i64, hit.block_x, hit.block_z, hit.area_blocks / 16,
            hit.area_blocks, hit.area_blocks as f64 / 1e6, hit.width_blocks, hit.height_blocks, t0.elapsed().as_secs_f64()
        ),
        None => println!("No biome found at ({},{},{})", x, y, z),
    }
    Ok(())
}

fn cmd_audit_sites(args: &[String]) -> Result<(), String> {
    let has = |f: &str| args.iter().any(|a| a == f);
    let (large, origin, anchor, exact) = (has("--large"), has("--at-origin"), has("--anchor"), has("--exact"));
    println!("biome seed x z y score minimum accepted selected_x selected_z exact");
    for (i, line) in std::io::stdin().lock().lines().map_while(Result::ok).enumerate() {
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
            return Err(format!("invalid site on line {}", i + 1));
        };
        if origin && (x != 0 || z != 0) {
            return Err(format!("origin audit requires 0 0 on line {}", i + 1));
        }
        let y = match v.get(4) {
            Some(s) => s.parse().map_err(|_| format!("invalid y on line {}", i + 1))?,
            None => b.record_y(large, origin),
        };
        let spec = BiomeSpec { sample_y: y, ..*b };
        let wr = spec.wr_target(large, origin);
        let (area, bx, bz) = connectivity::local(seed as u64, large, &spec, x, z, wr, !(origin || anchor));
        let minimum = wr.div_ceil(7);
        let accepted = area >= minimum;
        let measured = if exact && accepted {
            measure_exact(seed as u64, large, spec.dim, spec.id, y, bx, bz, 200_000_000, false, None).map_or("0".into(), |h| h.area_blocks.to_string())
        } else {
            "-".into()
        };
        println!("{} {} {} {} {} {} {} {} {} {} {}", b.slug, seed, x, z, y, area, minimum, accepted, bx, bz, measured);
    }
    Ok(())
}

fn cmd_verify_records(args: &[String]) -> Result<(), String> {
    let has = |f: &str| args.iter().any(|a| a == f);
    let large = has("--large");
    let res = if has("--sniper") {
        gpu_crt::verify_sniper_profiles_gpu(large)
    } else if has("--probe") {
        gpu_crt::probe_records_gpu(&stdin_rows(), large)
    } else {
        gpu_crt::verify_records_gpu(&stdin_rows(), large, has("--origin"))
    };
    res.map_err(|e| format!("verify-records failed: {e}"))
}

fn cmd_proof(args: &[String]) -> Result<(), String> {
    let (mut large, mut secs) = (false, 1.5f64);
    let mut a = Args::new(args);
    while let Some(f) = a.next() {
        match f {
            "--large" => large = true,
            "--secs" => secs = a.val(f),
            other => die(format!("unknown arg: {other}")),
        }
    }
    gpu_crt::bench_dual_channels(large, secs).map_err(|e| format!("proof failed: {e}"))
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let (mut large, mut secs, mut q_max) = (false, 5.0f64, None);
    let mut a = Args::new(args);
    while let Some(f) = a.next() {
        match f {
            "--large" => large = true,
            "--secs" => secs = a.val(f),
            "--q-max" => q_max = Some(a.val::<f32>(f)),
            other => die(format!("unknown arg: {other}")),
        }
    }
    let threads = all_threads();
    let mut cfg = SearchConfig::wr_default(large, true);
    cfg.q_max = q_max.unwrap_or(cfg.q_max);
    println!("=== BENCH 1: Pure Rust + GOLDEN AVX-512 CPU ({} threads, {:.1}s, q_max={}) ===", threads, secs, cfg.q_max);
    cpu_engine::run_cpu_hunt(cfg, 123456789, threads, Some(secs), None)?;
    match cl::first_gpu() {
        Ok(dev) => {
            println!("\n=== BENCH 2: RTX OpenCL GPU + AVX-512 Hybrid ({}, {:.1}s, q_max={}) ===", dev, secs, cfg.q_max);
            gpu_mushroom::run_gpu_hunt(cfg, 987654321, threads, Some(secs), None).map(|_| ()).map_err(|e| format!("GPU bench error: {e}"))
        }
        Err(e) => {
            println!("\n[INFO] Skipping GPU bench: {}", e);
            Ok(())
        }
    }
}

/// Parses a `--min-area` value such as `1.5B`, `800m`, `250_000k` into blocks^2.
fn parse_area(raw: &str) -> u64 {
    let clean = raw.trim().replace(['_', ','], "").to_ascii_lowercase();
    let (num, mult) = match clean.chars().last() {
        Some('b') => (&clean[..clean.len() - 1], 1e9),
        Some('m') => (&clean[..clean.len() - 1], 1e6),
        Some('k') => (&clean[..clean.len() - 1], 1e3),
        _ => (clean.as_str(), 1.0),
    };
    (num.parse::<f64>().unwrap_or_else(|_| die(format!("invalid --min-area value '{raw}'"))) * mult).round() as u64
}

fn cmd_fleet(args: &[String]) -> Result<(), String> {
    let mut c = fleet::FleetConfig {
        gpu_filter: None,
        focus_biomes: None,
        large_biomes: false,
        unbounded: false,
        scope: SearchScope::Bounded30M,
        biome_rules: HashMap::new(),
        channel_overrides: HashMap::new(),
        start_seed: random_seed(),
        part_offset: 0,
        cpu_threads: all_threads(),
        slice_secs: 15.0,
        refresh_secs: 5.0,
        max_seconds: None,
        out_path: "mycelium_fleet_best.log".into(),
        plain: false,
        http_bind: None,
        hourly_rate: 0.0,
        control: None,
    };
    let (mut unbounded, mut origin_mode, mut sniper) = (None, None, false);
    let mut a = Args::new(args);
    while let Some(f) = a.next() {
        match f {
            "--gpus" => c.gpu_filter = gpu_filter(a.str(f)),
            "--focus" | "--preset" => c.focus_biomes = Some(a.list(f)),
            "--min-area" => {
                for entry in a.list(f) {
                    let (slug, v) = entry.split_once('=').unwrap_or_else(|| die("--min-area expects biome=blocks (e.g. forest=1.5B)"));
                    c.biome_rules.entry(biome_or_die(slug.trim()).slug.to_string()).or_default().min_area = Some(parse_area(v));
                }
            }
            "--keep-hunting" => {
                for slug in a.list(f) {
                    c.biome_rules.entry(biome_or_die(&slug).slug.to_string()).or_default().keep_hunting_past_wr = true;
                }
            }
            "--ch-gate" => {
                // Syntax: C_EXT:q_max=0.0008,hi_cut=0.26
                let (ch, kvs) = a.str(f).split_once(':').unwrap_or_else(|| die("--ch-gate expects CHANNEL:key=val,... (e.g. C_EXT:q_max=0.0008)"));
                let t = c.channel_overrides.entry(ch.trim().to_ascii_uppercase()).or_default();
                for kv in kvs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let (k, v) = kv.split_once('=').unwrap_or_else(|| die(format!("invalid key=val '{kv}' in --ch-gate")));
                    let v = Some(v.trim().parse::<f32>().unwrap_or_else(|_| die(format!("invalid float in --ch-gate '{kv}'"))));
                    match k.trim() {
                        "q_max" | "p" => t.q_max = v,
                        "hi_cut" => t.hi_cut = v,
                        "lo_cut" => t.lo_cut = v,
                        "sum_min" => t.sum_min = v,
                        "ab01_min" => t.ab01_min = v,
                        other => die(format!("unknown --ch-gate field '{other}'")),
                    }
                }
            }
            "--part-offset" => c.part_offset = a.val(f),
            "--large" => c.large_biomes = true,
            "--bounded" => unbounded = Some(false),
            "--unbounded" => unbounded = Some(true),
            "--origin-turbo" | "--at-origin" => origin_mode = Some(SearchScope::OriginOnlyTurbo),
            "--origin-exact" => origin_mode = Some(SearchScope::OriginOnlyExact),
            "--sniper" => sniper = true,
            "--start" => c.start_seed = a.seed(f),
            "--threads" => c.cpu_threads = a.val(f),
            "--slice" => c.slice_secs = a.val(f),
            "--refresh" => c.refresh_secs = a.val(f),
            "--secs" => c.max_seconds = Some(a.val(f)),
            "--out" => c.out_path = a.str(f).to_string(),
            "--http" => c.http_bind = Some(a.str(f).to_string()),
            "--rate" => c.hourly_rate = a.val(f),
            "--plain" => c.plain = true,
            other => die(format!("unknown arg: {other}")),
        }
    }
    if c.part_offset >= 256 {
        die("--part-offset must be below 256 (2^64 / 2^56 partitions)");
    }
    // Default +/-30M bounded, except a mushroom_fields-only focus.
    let only_mushroom = c.focus_biomes.as_ref().map_or(false, |fb| !fb.is_empty() && fb.iter().all(|q| find_biome(q).map_or(false, |b| b.slug == "mushroom_fields")));
    c.scope = origin_mode.unwrap_or(if unbounded.unwrap_or(only_mushroom) { SearchScope::Unbounded } else { SearchScope::Bounded30M });
    let single = c.focus_biomes.as_deref().filter(|f| f.len() == 1).and_then(|f| find_biome(&f[0]));
    if let (true, Some(spec)) = (sniper, single) {
        if let Some(prof) = sniper::sniper_profile(spec.slug, c.large_biomes) {
            if origin_mode.is_none() && unbounded.is_none() {
                c.scope = prof.scope;
            }
            c.channel_overrides.entry(prof.channel.to_string()).or_insert_with(|| prof.to_channel_tuning());
            c.biome_rules.entry(spec.slug.to_string()).or_insert_with(|| prof.to_biome_rule());
            println!("[SNIPER] Loaded WR-verified {} profile for {}: {}", if c.large_biomes { "LB" } else { "SB" }, spec.name, prof.summary_line());
        }
    }
    c.unbounded = c.scope.is_unbounded();
    fleet::run_fleet(c).map_err(|e| format!("Fleet error: {e}"))
}

fn cmd_hunt(args: &[String]) -> Result<(), String> {
    let (mut biome, mut at_origin, mut backend, mut large, mut unbounded, mut demo) = ("mushroom_fields".to_string(), false, "auto".to_string(), false, None, false);
    let (mut q_max, mut min_size, mut out, mut start, mut part_offset, mut threads, mut secs) = (None, None, None, random_seed(), 0u64, all_threads(), None);
    let mut a = Args::new(args);
    while let Some(f) = a.next() {
        match f {
            "--biome" | "--preset" => biome = a.str(f).to_string(),
            "--at-origin" => at_origin = true,
            "--backend" => backend = a.str(f).to_string(),
            "--large" => large = true,
            "--bounded" => unbounded = Some(false),
            "--unbounded" => unbounded = Some(true),
            "--demo" => demo = true,
            "--q-max" => q_max = Some(a.val::<f32>(f)),
            "--start" => start = a.seed(f),
            "--part-offset" => part_offset = a.val(f),
            "--threads" => threads = a.val(f),
            "--secs" => secs = Some(a.val::<f64>(f)),
            "--min-size" => min_size = Some(a.val::<u64>(f)),
            "--out" => out = Some(a.str(f).to_string()),
            other => die(format!("unknown arg: {other}")),
        }
    }
    let all = biome.eq_ignore_ascii_case("all");
    let spec = (!all).then(|| biome_or_die(&biome));

    if let Some(spec) = spec.filter(|s| s.dim == DIM_NETHER) {
        let n = connectivity::run_site_hunt(spec, false, start, threads, secs, min_size, out.as_deref());
        println!("Nether site hunt finished. Verified finds: {}", n);
        return Ok(());
    }

    if let Some(spec) = spec.filter(|s| s.slug == "mushroom_fields" && !at_origin) {
        // Dedicated Mushroom Fields engine (unbounded unless --bounded).
        if part_offset > 0 {
            let s0 = (start ^ rng::XRSR_SILVER_RATIO).wrapping_add(part_offset.wrapping_mul(1 << 56).wrapping_mul(rng::XRSR_GOLDEN_RATIO));
            start = s0 ^ rng::XRSR_SILVER_RATIO;
        }
        let unbounded = unbounded.unwrap_or(true);
        let mut cfg = if demo { SearchConfig::fast_demo(large, unbounded) } else { SearchConfig::wr_default(large, unbounded) };
        cfg.q_max = q_max.unwrap_or(cfg.q_max);
        cfg.min_report_area = min_size.unwrap_or(cfg.min_report_area);
        let use_gpu = match backend.as_str() {
            "gpu" => true,
            "cpu" => false,
            _ => cl::first_gpu().is_ok(),
        };
        println!(
            "Starting MYCELIUM | biome={} | mode={} {} | backend={} | start={} | q_max={} | min_report={:.2}m",
            spec.name,
            if large { "LARGE_BIOMES" } else { "SMALL_BIOMES" },
            if unbounded { "ALL_331x331(Bounded+Unbounded)" } else { "BOUNDED_30M" },
            if use_gpu { "RTX_OPENCL+AVX512" } else { "PURE_RUST_AVX512" },
            start as i64, cfg.q_max, cfg.min_report_area as f64 / 1e6
        );
        if use_gpu {
            gpu_mushroom::run_gpu_hunt(cfg, start, threads, secs, out).map_err(|e| format!("GPU error: {e}"))?;
        } else {
            let finds = cpu_engine::run_cpu_hunt(cfg, start, threads, secs, out)?;
            println!("CPU hunt finished. Verified finds: {}", finds.len());
        }
        return Ok(());
    }

    // Every other Overworld hunt runs on the fleet: the biome's sniper profile, or (0,0) turbo.
    if demo || backend != "auto" {
        die("--demo and --backend only apply to mushroom_fields");
    }
    let origin = at_origin || all;
    let mut fa: Vec<String> = vec!["--sniper".into(), "--out".into(), out.unwrap_or_else(|| "mycelium_hunt_best.log".into())];
    let mut push = |a: &str, b: String| {
        fa.push(a.into());
        fa.push(b);
    };
    if let Some(spec) = spec {
        push("--focus", spec.slug.to_string());
        if let Some(q) = q_max {
            let scope = if origin { SearchScope::OriginOnlyTurbo } else { SearchScope::Bounded30M };
            let ch = sniper::sniper_profile(spec.slug, large).filter(|_| !origin).map_or_else(|| fleet::primary_channel_for_biome(spec.slug, scope), |p| p.channel);
            push("--ch-gate", format!("{ch}:q_max={q}"));
        }
        if let Some(m) = min_size {
            push("--min-area", format!("{}={}", spec.slug, m));
        }
    }
    push("--start", (start as i64).to_string());
    push("--part-offset", part_offset.to_string());
    push("--threads", threads.to_string());
    if let Some(s) = secs {
        push("--secs", s.to_string());
    }
    if large {
        fa.push("--large".into());
    }
    if origin {
        fa.push("--origin-turbo".into());
    } else if let Some(u) = unbounded {
        fa.push(if u { "--unbounded" } else { "--bounded" }.into());
    }
    cmd_fleet(&fa)
}

fn cmd_dashboard(args: &[String]) -> Result<(), String> {
    let (mut bind, mut pods, mut logs, mut default_large) = ("127.0.0.1:8088".to_string(), Vec::new(), Vec::new(), true);
    let mut a = Args::new(args);
    while let Some(f) = a.next() {
        match f {
            "--http" => bind = a.str(f).to_string(),
            "--small" => default_large = false,
            "--large" => default_large = true,
            "--pod" => {
                let raw = a.str(f);
                let (l, u) = raw.split_once('=').filter(|(l, _)| !l.contains("://")).map_or((format!("pod{}", pods.len()), raw), |(l, u)| (l.to_string(), u));
                pods.push((l, u.to_string()));
            }
            "--log" => {
                let raw = a.str(f);
                let (l, p) = raw.split_once('=').map_or((format!("log{}", logs.len()), raw), |(l, p)| (l.to_string(), p));
                logs.push((l, p.to_string()));
            }
            other => die(format!("Unknown dashboard flag: {other}")),
        }
    }
    web_ui::run_dashboard_server(&bind, &pods, &logs, default_large).map_err(|e| format!("Dashboard error: {e}"))
}

fn cmd_sync_wrs(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--reset") {
        wr_sync::reset_wrs_to_defaults().map_err(|e| format!("sync-wrs --reset failed: {e}"))?;
        println!("Reset all WR values back to compiled defaults.");
        return Ok(());
    }
    let include_ai = !args.iter().any(|a| a == "--no-ai");
    let source = args.iter().find(|a| !a.starts_with("--")).map_or(wr_sync::OFFICIAL_SPREADSHEET_URL, String::as_str);
    let rep = wr_sync::scan_and_apply_source(source, wr_sync::WrSheetTarget::Auto, include_ai).map_err(|e| format!("sync-wrs failed: {e}"))?;
    println!("Synced {} ({} tab(s), {} row(s)): {} updated, {} unchanged", rep.source, rep.tabs_scanned, rep.rows_matched, rep.changes.len(), rep.unchanged);
    for c in &rep.changes {
        let tag = format!("{}{}", if c.large { "LB" } else { "SB" }, if c.origin { "@0,0" } else { "" });
        let pct = if c.old_area > 0 { (c.new_area as f64 / c.old_area as f64 - 1.0) * 100.0 } else { 0.0 };
        println!("  {:<25} {:<8} {:>13} -> {:>13} ({:+.1}%)", c.biome_name, tag, c.old_area, c.new_area, pct);
    }
    Ok(())
}

fn cmd_gui() -> Result<(), String> {
    #[cfg(feature = "gui")]
    return gui::launch_gui().map_err(|e| format!("GUI error: {e}"));
    #[cfg(not(feature = "gui"))]
    Err("This binary was built without the `gui` feature. Rebuild with `cargo build --release`.".into())
}

fn cmd_ulb(args: &[String]) -> Result<(), String> {
    let Some((sub, rest)) = args.split_first().filter(|(s, _)| !matches!(s.as_str(), "-h" | "--help")) else {
        println!("{ULB_USAGE}");
        return Ok(());
    };
    match sub.as_str() {
        "measure" => {
            let [seed, x, z, ..] = rest else { die("usage: mycelium ulb measure <seed> <x> <z>") };
            let p = |s: &String| s.parse::<i64>().unwrap_or_else(|_| die(format!("invalid number '{s}'")));
            let t0 = Instant::now();
            match measure_exact_ulb(p(seed) as u64, p(x), p(z)) {
                Some(isl) => println!(
                    "ULB Mushroom Fields | Seed={} | Centroid=({},{}) | 1:4 Cells={} | Area={} ({:.3}m) | Dims={}x{} | {} | {:.2}s",
                    isl.seed, isl.centroid_x, isl.centroid_z, isl.area_blocks / 16, isl.area_blocks, isl.area_blocks as f64 / 1e6,
                    isl.width_blocks, isl.height_blocks, if isl.is_bounded { "BOUNDED" } else { "UNBOUNDED" }, t0.elapsed().as_secs_f64()
                ),
                None => println!("No ULB Mushroom Fields found near ({}, {})", x, z),
            }
            return Ok(());
        }
        "audit" => return ulb_audit::run_ulb_audit(rest.first().map(String::as_str)),
        "hunt" | "verify" | "profile" => {}
        other => {
            println!("{ULB_USAGE}");
            return Err(format!("Unknown ulb command: {other}"));
        }
    }

    // `--preset` picks the base config first so later gate flags override it in any order.
    let preset = rest.iter().position(|a| a == "--preset").and_then(|i| rest.get(i + 1));
    let mut cfg = match preset.map(String::as_str) {
        None | Some("whale") => UlbConfig::white_whale(),
        Some("wr") => UlbConfig::wr(),
        Some("wide") => UlbConfig::wide(),
        Some(other) => die(format!("unknown preset '{other}', use wr, whale, or wide")),
    };
    let (mut gpus, mut start, mut threads, mut secs, mut out, mut http) = (None, random_seed(), all_threads(), None, None, None);
    let (mut rate, mut node, mut part_offset, mut peers, mut exact_top) = (0.0f64, "pod0".to_string(), 0usize, Vec::new(), 3usize);
    let mut a = Args::new(rest);
    while let Some(f) = a.next() {
        match f {
            "--preset" => {
                a.str(f);
            }
            "--gpus" => gpus = gpu_filter(a.str(f)),
            "--q-max" => cfg.set("q_max", a.str(f)).unwrap_or_else(|e| die(e)),
            "--s8a" => cfg.set("s8_0a", a.str(f)).unwrap_or_else(|e| die(e)),
            "--a04" => cfg.set("min_a04", a.str(f)).unwrap_or_else(|e| die(e)),
            "--min-size" => cfg.set("min_report_area", a.str(f)).unwrap_or_else(|e| die(e)),
            "--gate" => {
                let (k, v) = a.str(f).split_once('=').unwrap_or_else(|| die("--gate expects name=value"));
                cfg.set(k, v).unwrap_or_else(|e| die(e));
            }
            "--start" => start = a.seed(f),
            "--node" => node = a.str(f).to_string(),
            "--part-offset" => part_offset = a.val(f),
            "--peers" => peers = a.list(f).into_iter().map(|s| s.trim_end_matches('/').to_string()).collect(),
            "--threads" => threads = a.val(f),
            "--secs" => secs = Some(a.val::<f64>(f)),
            "--out" => out = Some(a.str(f).to_string()),
            "--http" => http = Some(a.str(f).to_string()),
            "--hourly-rate" => rate = a.val(f),
            "--exact-top" => exact_top = a.val(f),
            other => die(format!("unknown ulb arg: {other}")),
        }
    }
    match sub.as_str() {
        "hunt" => {
            let run = gpu_ulb::UlbRun {
                gpu_filter: gpus,
                start_seed: start,
                cpu_threads: threads,
                max_seconds: secs,
                out_path: out.or(Some("ulb_hits.log".into())),
                http_bind: http,
                hourly_rate: rate,
                node_name: node,
                part_offset,
                peers,
                control: None,
            };
            gpu_ulb::run_ulb_hunt(cfg, run).map(|_| ()).map_err(|e| format!("ULB hunt error: {e}"))
        }
        "verify" => gpu_ulb::verify_ulb_records_gpu(&load_ulb_records(), &cfg, exact_top).map_err(|e| format!("ULB verify error: {e}")),
        _ => gpu_ulb::profile_ulb_gpu(&cfg, secs.unwrap_or(5.0), start).map_err(|e| format!("ULB profile error: {e}")),
    }
}

const LAVA_USAGE: &str = "mycelium lava — Blazing-Fast RTX GPU Overworld Underground Lava Sea WR Hunter
                6-Phase Neyman-Pearson PTX LUT + Sparse Monopole Torus CRT + 16x16 Bitboard Flood-Fill + Exact 3D Verifier

USAGE:
  mycelium lava hunt [OPTIONS]               Hunt Volume, Open Lava, Length & >=80%-Open Square WRs
  mycelium lava verify [OPTIONS]             Measure references and verify GPU spatial scan & Stage-0 replay
  mycelium lava profile [OPTIONS]            Hardware-timed per-kernel GPU breakdown on the RTX 5080
  mycelium lava measure <seed> <x> <z> [--all-copies]
                                             Exact vanilla 1.18-26.3 3D flood-fill measurement

OPTIONS:
  --preset <balanced|strict|wide>  balanced (default, 6-phase Neyman-Pearson), strict (tighter), wide (CRT_RAD=2 + 4-phase bypass)
  --gpus <all|0,1,...>         OpenCL GPU indices to use (default: all)
  --q-max <float>              Seed phase threshold (balanced default: 0.0090)
  --crt-rad <1|2>              Mod-331 CRT offset radius (default: 1)
  --sum-min <float>            CRT A01+B01 sum gate (default: 1.52)
  --ab01 <float>               Spatial plateau/spine score gate (default: 0.92)
  --min-gpu-vol <float>        Minimum GPU estimated volume to emit to CPU (default: 460000)
  --min-gpu-span <float>       Minimum GPU estimated length to emit to CPU (default: 900)
  --min-gpu-sq <float>         Minimum GPU estimated square side to emit to CPU (default: 384)
  --batch-m <int>              Millions of raw seeds per GPU batch (balanced default: 536)
  --start <seed>               Starting 64-bit seed (default: random)
  --threads <N>                CPU verifier threads (default: all logical cores)
  --secs <N>                   Stop after N seconds (default: run forever)
  --refresh <secs>             Terminal status print interval in seconds (default: 5)
  --out <file>                 Append verified WR hits to file (default: lava_hits.log)
  --http <addr>                Serve live web dashboard on addr (e.g. 0.0.0.0:8080)
";

fn cmd_lava(args: &[String]) -> Result<(), String> {
    let Some((sub, rest)) = args.split_first() else {
        println!("{LAVA_USAGE}");
        return Ok(());
    };
    if matches!(sub.as_str(), "-h" | "--help") {
        println!("{LAVA_USAGE}");
        return Ok(());
    }
    if sub == "measure" {
        let mut pos = Vec::new();
        let mut all_copies = false;
        let mut rad = 768i32;
        let mut a = Args::new(rest);
        while let Some(tok) = a.next() {
            match tok {
                "--all-copies" => all_copies = true,
                "--radius" => rad = a.val(tok),
                t if t.starts_with("--") => die(format!("unknown lava measure arg: {t}")),
                t => pos.push(t),
            }
        }
        if pos.len() < 3 {
            die("usage: mycelium lava measure <seed> <x> <z> [--all-copies]");
        }
        let seed: i64 = pos[0].parse().unwrap_or_else(|_| die("invalid seed"));
        let x: i32 = pos[1].parse().unwrap_or_else(|_| die("invalid x"));
        let z: i32 = pos[2].parse().unwrap_or_else(|_| die("invalid z"));
        let t0 = Instant::now();
        if all_copies {
            let res = lava_verify::measure_exact_all_copies(seed as u64, x, z, rad);
            println!("Measured {} periodic copies in {:.2}s:", res.len(), t0.elapsed().as_secs_f64());
            for r in res {
                println!(
                    "  /tp @s {:9} -53 {:9} | vol={:<8} open={:<7} surf={:<7} diam={:<7.1} sq80={}x{} (@ {},{}) bbox={}x{} clip={}",
                    r.best_x, r.best_z, r.volume, r.open_lava, r.surf_m55, r.diameter,
                    r.square80, r.square80, r.sq_x, r.sq_z, r.bbox_w, r.bbox_h, r.clipped
                );
            }
        } else if let Some(r) = lava_verify::measure_exact(seed as u64, x, z, rad) {
            println!(
                "Seed: {}  /tp @s {} -53 {} ({:.2}s)\n  volume={} | open_lava={} | surf_m55={} | diameter={:.1} | square80={}x{} (@ {},{}) | bbox={}x{} | clipped={}",
                r.seed, r.best_x, r.best_z, t0.elapsed().as_secs_f64(),
                r.volume, r.open_lava, r.surf_m55, r.diameter, r.square80, r.square80,
                r.sq_x, r.sq_z, r.bbox_w, r.bbox_h, r.clipped
            );
        } else {
            println!("No lava sea found near ({}, {})", x, z);
        }
        return Ok(());
    }

    let preset = rest.iter().position(|a| a == "--preset").and_then(|i| rest.get(i + 1));
    let mut cfg = match preset.map(String::as_str) {
        None | Some("balanced") => gpu_lava::LavaConfig::balanced(),
        Some("strict") => gpu_lava::LavaConfig::strict(),
        Some("wide") => gpu_lava::LavaConfig::wide(),
        Some(other) => die(format!("unknown lava preset '{other}', use balanced, wide, or strict")),
    };
    let (mut gpus, mut start, mut threads, mut secs, mut out, mut refresh, mut http_bind) = (
        None,
        random_seed(),
        all_threads(),
        None,
        "lava_hits.log".to_string(),
        5.0f64,
        None,
    );
    let mut a = Args::new(rest);
    while let Some(f) = a.next() {
        match f {
            "--preset" => { a.str(f); }
            "--gpus" => gpus = gpu_filter(a.str(f)),
            "--q-max" => cfg.q_max = a.val(f),
            "--crt-rad" => cfg.crt_rad = a.val(f),
            "--sum-min" => cfg.sum_min = a.val(f),
            "--ab01" => cfg.ab01_cut = a.val(f),
            "--min-gpu-vol" => cfg.min_gpu_vol = a.val(f),
            "--min-gpu-span" => cfg.min_gpu_span = a.val(f),
            "--min-gpu-sq" => cfg.min_gpu_sq = a.val(f),
            "--batch-m" => cfg.batch_seeds = a.val::<u64>(f) * 1_000_000,
            "--start" => start = a.seed(f),
            "--threads" => threads = a.val(f),
            "--secs" => secs = Some(a.val::<f64>(f)),
            "--refresh" => refresh = a.val(f),
            "--out" => out = a.str(f).to_string(),
            "--http" => http_bind = Some(a.str(f).to_string()),
            other => die(format!("unknown lava arg: {other}")),
        }
    }
    match sub.as_str() {
        "verify" => gpu_lava::verify_lava_records(&cfg),
        "profile" => gpu_lava::profile_lava_gpu(&cfg, secs.unwrap_or(5.0), start),
        "hunt" => gpu_lava::run_lava_hunt(
            cfg,
            gpu_lava::LavaRun {
                gpu_filter: gpus,
                start_seed: start,
                cpu_threads: threads,
                max_seconds: secs,
                out_path: out,
                refresh_secs: refresh,
                http_bind,
                control: None,
            },
        ),
        other => {
            println!("{LAVA_USAGE}");
            Err(format!("Unknown lava command: {other}"))
        }
    }
}

fn main() {
    let _ = wr_sync::load_persisted_wrs();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = args.split_first() else {
        println!("{USAGE}");
        return;
    };
    let res = match cmd.as_str() {
        "-h" | "--help" => {
            println!("{USAGE}");
            Ok(())
        }
        "list-biomes" => {
            print_biome_catalog();
            Ok(())
        }
        "sync-wrs" => cmd_sync_wrs(rest),
        "verify" => cmd_verify(),
        "measure" => cmd_measure(rest),
        "audit-sites" => cmd_audit_sites(rest),
        "verify-records" => cmd_verify_records(rest),
        "proof" | "bench-crt" => cmd_proof(rest),
        "bench" => cmd_bench(rest),
        "fleet" => cmd_fleet(rest),
        "hunt" => cmd_hunt(rest),
        "dashboard" => cmd_dashboard(rest),
        "gui" => cmd_gui(),
        "ulb" => cmd_ulb(rest),
        "lava" => cmd_lava(rest),
        other => {
            println!("{USAGE}");
            Err(format!("Unknown command: {other}"))
        }
    };
    if let Err(e) = res {
        die(e);
    }
}
