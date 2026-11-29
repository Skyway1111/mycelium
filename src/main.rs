mod crt;
mod gpu_ulb;
mod kernels;
mod noise;
mod rng;
mod ulb_audit;
mod verifier;
mod web_ui;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::crt::UlbConfig;
use crate::verifier::{load_ulb_records, measure_exact_ulb};

fn random_seed() -> u64 {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
    rng::mix64(t ^ 0x9e3779b97f4a7c15)
}

fn print_usage() {
    println!(
        "mycelium-ulb — Specialized ULB (Unbounded Large Biomes) Mushroom Island White-Whale Hunter
               All-GPU Meet-in-the-Middle Mod-331 CRT + AVX-512 + Zero-Dep Multi-GPU OpenCL

USAGE:
  mycelium hunt [OPTIONS]      Hunt ULB Mushroom Islands across 1..N GPUs (default: white-whale preset)
  mycelium verify [OPTIONS]    Run all 40 official ULB WRs through the LIVE GPU + CRT + exact pipeline
  mycelium profile [OPTIONS]   Hardware-timed per-kernel GPU breakdown & funnel pass rates
  mycelium measure <seed> <x> <z>
                               Exact 1:4 ULB flood-fill measurement (cubiomes/MC 1.18-26.3 parity)
  mycelium audit [tsv]         Print 40-record ULB anatomy table (default: ulb_records.tsv)

OPTIONS:
  --gpus <all|0,1,...>         OpenCL GPU indices to use (default: all)
  --preset <whale|wide>        whale (default: max 200M+ ULB whales/hr) or wide (40/40 recall)
  --q-max <float>              Override Stage-0 quadratic phase threshold (default: 1.50)
  --s8a <float>                Override Stage-2 0A 8-term score threshold (default: -14.95)
  --a04 <int>                  Override Stage-4 A04 count threshold (default: 40)
  --min-size <blocks>          Minimum exact verified area in blocks^2 to report (default: 175000000)
  --start <seed>               Starting 64-bit seed (default: random)
  --threads <N>                CPU threads for CRT + async 3-tier verifier (default: all logical cores)
  --secs <N>                   Stop after N seconds (default: run forever)
  --out <file>                 Append verified hits to file (default: ulb_hits.log)
  --http <host:port>           Serve live ULB web dashboard (e.g. 0.0.0.0:8080)
  --hourly-rate <usd>          Cloud GPU hourly rate for live spend tracker on dashboard
  --exact-top <N>              In `verify`, run exact 1:4 verification on top N records (default: 3)
"
    );
}

fn parse_config(args: &[String]) -> (UlbConfig, Option<Vec<usize>>, u64, usize, Option<f64>, Option<String>, Option<String>, f64, usize) {
    let mut cfg = UlbConfig::white_whale();
    let mut gpu_filter: Option<Vec<usize>> = None;
    let mut start_seed = random_seed();
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let mut secs: Option<f64> = None;
    let mut out_path: Option<String> = None;
    let mut http_bind: Option<String> = None;
    let mut hourly_rate: f64 = 0.0;
    let mut exact_top = 3usize;

    // First pass for --preset so overrides always win
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--preset" && i + 1 < args.len() {
            cfg = match args[i + 1].as_str() {
                "whale" => UlbConfig::white_whale(),
                "wide" => UlbConfig::wide(),
                other => panic!("unknown preset '{}', use whale or wide", other),
            };
        }
        i += 1;
    }

    i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => { i += 1; }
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
            "--q-max" => { i += 1; cfg.q_max = args[i].parse().expect("invalid --q-max"); }
            "--s8a" => { i += 1; cfg.s8_0a = args[i].parse().expect("invalid --s8a"); }
            "--a04" => { i += 1; cfg.min_a04 = args[i].parse().expect("invalid --a04"); }
            "--min-size" => { i += 1; cfg.min_report_area = args[i].parse().expect("invalid --min-size"); }
            "--start" => { i += 1; start_seed = args[i].parse::<i64>().expect("invalid --start") as u64; }
            "--threads" => { i += 1; threads = args[i].parse().expect("invalid --threads"); }
            "--secs" => { i += 1; secs = Some(args[i].parse().expect("invalid --secs")); }
            "--out" => { i += 1; out_path = Some(args[i].clone()); }
            "--http" => { i += 1; http_bind = Some(args[i].clone()); }
            "--hourly-rate" => { i += 1; hourly_rate = args[i].parse().expect("invalid --hourly-rate"); }
            "--exact-top" => { i += 1; exact_top = args[i].parse().expect("invalid --exact-top"); }
            other => panic!("unknown arg: {}", other),
        }
        i += 1;
    }

    (cfg, gpu_filter, start_seed, threads, secs, out_path, http_bind, hourly_rate, exact_top)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "hunt" => {
            let (cfg, gpu_filter, start_seed, threads, secs, out_path, http_bind, hourly_rate, _) = parse_config(&args[1..]);
            let out = out_path.or_else(|| Some("ulb_hits.log".to_string()));
            if let Err(e) = gpu_ulb::run_ulb_hunt(cfg, gpu_filter, start_seed, threads, secs, out, http_bind, hourly_rate) {
                eprintln!("Hunt error: {}", e);
                std::process::exit(1);
            }
        }
        "verify" => {
            let (cfg, _, _, _, _, _, _, _, exact_top) = parse_config(&args[1..]);
            let records = load_ulb_records();
            if let Err(e) = gpu_ulb::verify_ulb_records_gpu(&records, &cfg, exact_top) {
                eprintln!("Verify error: {}", e);
                std::process::exit(1);
            }
        }
        "profile" => {
            let (cfg, _, start_seed, _, secs, _, _, _, _) = parse_config(&args[1..]);
            if let Err(e) = gpu_ulb::profile_ulb_gpu(&cfg, secs.unwrap_or(5.0), start_seed) {
                eprintln!("Profile error: {}", e);
                std::process::exit(1);
            }
        }
        "measure" => {
            if args.len() < 4 {
                eprintln!("usage: mycelium measure <seed> <x> <z>");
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
            eprintln!("Unknown command: {}", other);
            print_usage();
            std::process::exit(1);
        }
    }
}
