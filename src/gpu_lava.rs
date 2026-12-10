//! Blazing-fast RTX/Blackwell OpenCL GPU + Multi-Core Exact 3D Verifier for Minecraft 1.18–26.3
//! Overworld Underground Lava Seas (`Y = -63..-55`).

use std::fs::OpenOptions;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::cl::{self, Buffer, Context, Device, Kernel, NoisePod, Pinned, Queue};
use crate::engine_control::{
    lock, total_covered_seeds, ChannelIntervalCursor, Fnv, LiveBiomeRow, LiveChannelInfo,
    LiveFindEvent, LiveGpuInfo, LiveSearchSnapshot, SearchControl, SearchPhase, SearchScope,
};
use crate::lava_verify::{
    coarse_check, measure_exact, measure_exact_all_copies, LavaExactResult, LAVA_CATEGORIES, VIDEO_RECORDS,
    VOLUME_REFERENCE, WR_VIDEO_LENGTH, WR_VIDEO_OPEN, WR_VIDEO_SQUARE80, WR_VIDEO_VOLUME,
};
use crate::rng::{
    build_stage0_lut_n, build_stage0_lut_targets, step_fork_state, HASH_CAVE_CHEESE, HASH_CAVE_LAYER, HASH_OCTAVE,
    XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO,
};
use crate::web_ui::{snapshot_json, spawn_lava_http_server};

pub const LAVA_CL_SRC: &str = include_str!("kernels/lava.cl");

/// Changes whenever the Lava Sea OpenCL kernels change (gates are fingerprinted from config).
pub fn engine_fingerprint() -> u64 {
    let mut h = Fnv::new();
    h.str(cl::COMMON_CL);
    h.str(LAVA_CL_SRC);
    h.0
}

/// Parsed entry from a `lava_hits.log` / `lava_wr_run.log` line.
#[derive(Clone, Debug)]
pub struct ParsedLavaLog {
    pub elapsed_secs: f64,
    pub seed: i64,
    pub x: i64,
    pub z: i64,
    pub volume: u64,
    pub open_lava: u64,
    pub diameter: f64,
    pub square80: i32,
    pub sq_x: i64,
    pub sq_z: i64,
    pub bbox_w: i64,
    pub bbox_h: i64,
}

/// Parses a durable Lava Sea log line written by `log_record` or runner-up logging.
pub fn parse_lava_log_line(line: &str) -> Option<ParsedLavaLog> {
    if !line.contains("seed=") || !line.contains("vol=") {
        return None;
    }
    let elapsed_secs = line
        .strip_prefix('[')
        .and_then(|s| s.split('s').next())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.0);
    let mut seed = None;
    let mut x = None;
    let mut z = None;
    let mut volume = None;
    let mut open_lava = 0u64;
    let mut diameter = 0.0f64;
    let mut square80 = 0i32;
    let mut sq_x = None;
    let mut sq_z = None;
    let mut bbox_w = 0i64;
    let mut bbox_h = 0i64;
    let toks: Vec<&str> = line.split_whitespace().collect();
    for i in 0..toks.len() {
        let t = toks[i];
        if let Some(v) = t.strip_prefix("seed=") {
            seed = v.parse().ok();
        } else if t == "@s" && i + 3 < toks.len() {
            x = toks[i + 1].parse().ok();
            z = toks[i + 3].parse().ok();
        } else if let Some(v) = t.strip_prefix("vol=") {
            volume = v.parse().ok();
        } else if let Some(v) = t.strip_prefix("open=") {
            open_lava = v.parse().unwrap_or(0);
        } else if let Some(v) = t.strip_prefix("diam=") {
            diameter = v.parse().unwrap_or(0.0);
        } else if let Some(v) = t.strip_prefix("sq80=") {
            square80 = v.split('x').next().and_then(|s| s.parse().ok()).unwrap_or(0);
        } else if t == "(@" && i + 1 < toks.len() {
            let pair = toks[i + 1].trim_end_matches(')');
            if let Some((a, b)) = pair.split_once(',') {
                sq_x = a.parse().ok();
                sq_z = b.parse().ok();
            }
        } else if let Some(v) = t.strip_prefix("bbox=") {
            if let Some((a, b)) = v.split_once('x') {
                bbox_w = a.parse().unwrap_or(0);
                bbox_h = b.parse().unwrap_or(0);
            }
        }
    }
    let (seed, x, z, volume) = (seed?, x?, z?, volume?);
    Some(ParsedLavaLog {
        elapsed_secs,
        seed,
        x,
        z,
        volume,
        open_lava,
        diameter,
        square80,
        sq_x: sq_x.unwrap_or(x),
        sq_z: sq_z.unwrap_or(z),
        bbox_w,
        bbox_h,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuLavaHit {
    pub seed: u64,
    pub block_x: i32,
    pub block_z: i32,
    pub gpu_vol: f32,
    pub gpu_span: f32,
    pub gpu_sq: f32,
    pub ab01_score: f32,
    pub pad: u32,
}

#[derive(Clone, Debug)]
pub struct LavaConfig {
    pub q_max: f32,
    pub core_q_fraction: f32,
    pub w_cc0: f32,
    pub w_cc1: f32,
    pub w_cc2: f32,
    pub w_cl: f32,
    pub crt_rad: i32,
    pub hi_cut: f32,
    pub lo_cut: f32,
    pub sum_min: f32,
    pub ab01_cut: f32,
    pub min_gpu_vol: f32,
    pub min_gpu_span: f32,
    pub min_gpu_sq: f32,
    pub batch_seeds: u64,
    pub max_stage0_seeds: usize,
    pub max_gpu_hits: usize,
    // CPU Tier-1 -> Tier-2 gates (dynamically ratcheted as records rise!)
    pub tier1_vol: u64,
    pub tier1_diam: f64,
    pub tier1_sq: i32,
}

impl LavaConfig {
    /// Neyman-Pearson optimal 6-phase WR hunter (w_cc0:w_cc1 = 2.6:1, w_cc2=0, cl0 @ -0.10)
    /// paired with the sparse monopole GPU scanner (~5x higher mega-lake discovery rate/sec).
    pub fn balanced() -> Self {
        Self {
            q_max: 0.0090,
            core_q_fraction: 0.0,
            w_cc0: 2.6,
            w_cc1: 1.0,
            w_cc2: 0.0,
            w_cl: 0.5,
            crt_rad: 1,
            hi_cut: 0.75,
            lo_cut: 0.57,
            sum_min: 1.52,
            ab01_cut: 0.92,
            min_gpu_vol: 460_000.0,
            min_gpu_span: 900.0,
            min_gpu_sq: 384.0,
            batch_seeds: 1 << 29,
            max_stage0_seeds: 8192,
            max_gpu_hits: 4096,
            tier1_vol: 360_000,
            tier1_diam: 780.0,
            tier1_sq: 290,
        }
    }

    /// Ultra-high raw-seed throughput preset (~120+ B/s) with tighter phase & spatial gates for 650K+ volume WRs.
    pub fn strict() -> Self {
        Self {
            q_max: 0.0075,
            hi_cut: 0.77,
            lo_cut: 0.59,
            sum_min: 1.56,
            batch_seeds: 1 << 30,
            ..Self::balanced()
        }
    }

    /// Deep-reach preset with CRT_RAD=2 and 4-phase core bypass (recovers noisy-cl0 seeds like 631K & long rivers).
    pub fn wide() -> Self {
        Self {
            q_max: 0.0105,
            core_q_fraction: 0.36,
            crt_rad: 2,
            hi_cut: 0.73,
            lo_cut: 0.55,
            sum_min: 1.46,
            ab01_cut: 0.80,
            batch_seeds: 1 << 26,
            ..Self::balanced()
        }
    }
}

struct Bank {
    seeds: Buffer<u64>,
    seeds_len: Buffer<u32>,
    n_0a: Buffer<NoisePod>,
    n_0b: Buffer<NoisePod>,
    n_1a: Buffer<NoisePod>,
    n_1b: Buffer<NoisePod>,
    n_cla: Buffer<NoisePod>,
    n_clb: Buffer<NoisePod>,
    hits: Buffer<GpuLavaHit>,
    hits_len: Buffer<u32>,
    stats: Buffer<u32>,
    overflow: Buffer<u32>,
    p_seeds_len: Pinned<u32>,
    p_hits_len: Pinned<u32>,
    p_stats: Pinned<u32>,
    p_overflow: Pinned<u32>,
    p_hits: Pinned<GpuLavaHit>,
}

impl Bank {
    fn new(ctx: &Context, q: &Queue, max_seeds: usize, max_hits: usize) -> cl::Result<Self> {
        Ok(Self {
            seeds: ctx.buffer(max_seeds)?,
            seeds_len: ctx.buffer(1)?,
            n_0a: ctx.buffer(max_seeds)?,
            n_0b: ctx.buffer(max_seeds)?,
            n_1a: ctx.buffer(max_seeds)?,
            n_1b: ctx.buffer(max_seeds)?,
            n_cla: ctx.buffer(max_seeds)?,
            n_clb: ctx.buffer(max_seeds)?,
            hits: ctx.buffer(max_hits)?,
            hits_len: ctx.buffer(1)?,
            stats: ctx.buffer(4)?,
            overflow: ctx.buffer(2)?,
            p_seeds_len: ctx.pinned(q, 1)?,
            p_hits_len: ctx.pinned(q, 1)?,
            p_stats: ctx.pinned(q, 4)?,
            p_overflow: ctx.pinned(q, 2)?,
            p_hits: ctx.pinned(q, max_hits)?,
        })
    }
}

struct LavaGpu {
    _ctx: Context,
    q: Queue,
    _prog: cl::Program,
    k_filter: Kernel,
    k_init: Kernel,
    k_scan: Kernel,
    lut_buf: Buffer<u32>,
    h0s: (u64, u64),
    h1s: (u64, u64),
    h2s: (u64, u64),
    banks: [Bank; 2],
}

impl LavaGpu {
    fn new(dev: &Device, cfg: &LavaConfig, profiling: bool) -> cl::Result<Self> {
        let ctx = Context::new(dev)?;
        let q = ctx.queue_with(profiling)?;
        let cc = HASH_CAVE_CHEESE;
        let cl_h = HASH_CAVE_LAYER;
        let opts = format!(
            "-cl-mad-enable -cl-no-signed-zeros \
             -DCC_LO=0x{:016x}UL -DCC_HI=0x{:016x}UL \
             -DCC_LO_LO=0x{:08x} -DCC_LO_HI=0x{:08x} -DCC_HI_LO=0x{:08x} -DCC_HI_HI=0x{:08x} \
             -DCL_LO=0x{:016x}UL -DCL_HI=0x{:016x}UL \
             -DOCT_M8_LO=0x{:016x}UL -DOCT_M8_HI=0x{:016x}UL \
             -DOCT_M7_LO=0x{:016x}UL -DOCT_M7_HI=0x{:016x}UL \
             -DOCT_M6_LO=0x{:016x}UL -DOCT_M6_HI=0x{:016x}UL \
             -DW_CC0={:.6}f -DW_CC1={:.6}f -DW_CC2={:.6}f -DW_CL={:.6}f -DCRT_RAD={} -DCORE_Q_FRACTION={:.6}f",
            cc.lo, cc.hi,
            cc.lo as u32, (cc.lo >> 32) as u32, cc.hi as u32, (cc.hi >> 32) as u32,
            cl_h.lo, cl_h.hi,
            HASH_OCTAVE[4].lo, HASH_OCTAVE[4].hi,
            HASH_OCTAVE[5].lo, HASH_OCTAVE[5].hi,
            HASH_OCTAVE[6].lo, HASH_OCTAVE[6].hi,
            cfg.w_cc0, cfg.w_cc1, cfg.w_cc2, cfg.w_cl, cfg.crt_rad, cfg.core_q_fraction
        );
        let prog = ctx.program(LAVA_CL_SRC, &opts)?;
        let k_filter = prog.kernel("lava_filter_q")?;
        let k_init = prog.kernel("lava_init_01")?;
        let k_scan = prog.kernel("lava_scan_crt")?;

        // octave_-8 (idx 4), octave_-7 (idx 5), octave_-6 (idx 6), octave_-5 (idx 7)
        let h0s = step_fork_state(HASH_OCTAVE[4]);
        let h1s = step_fork_state(HASH_OCTAVE[5]);
        let h2s = step_fork_state(HASH_OCTAVE[6]);
        let h3s = step_fork_state(HASH_OCTAVE[7]);
        let targets = [0.6458333333, 0.7916666667, 0.5833333333];
        // Fold oct 2 & oct 3 into the 8 KiB LUT (0 extra GPU ops; 100% recall on all WRs & 631K ref).
        let lut_w2 = cfg.w_cc2.max(0.12);
        let mut lut = build_stage0_lut_n(
            &[
                (h0s, cfg.w_cc0, targets[0]),
                (h1s, cfg.w_cc1, targets[1]),
                (h2s, lut_w2, targets[2]),
                (h3s, 0.04, 0.1666666667),
            ],
            cfg.q_max,
        );
        if cfg.core_q_fraction > 0.0 {
            let core_lut = build_stage0_lut_targets(
                [h0s, h1s, h2s], [cfg.w_cc0, cfg.w_cc1, 0.0], targets, cfg.q_max * cfg.core_q_fraction,
            );
            for (word, core) in lut.iter_mut().zip(core_lut) {
                *word |= core;
            }
        }
        let lut_buf = ctx.buffer_from(&lut)?;
        let b0 = Bank::new(&ctx, &q, cfg.max_stage0_seeds, cfg.max_gpu_hits)?;
        let b1 = Bank::new(&ctx, &q, cfg.max_stage0_seeds, cfg.max_gpu_hits)?;

        Ok(Self {
            _ctx: ctx,
            q,
            _prog: prog,
            k_filter,
            k_init,
            k_scan,
            lut_buf,
            h0s: (h0s.lo, h0s.hi),
            h1s: (h1s.lo, h1s.hi),
            h2s: (h2s.lo, h2s.hi),
            banks: [b0, b1],
        })
    }

    fn enqueue_batch(
        &mut self,
        bank_idx: usize,
        s0: u64,
        batch_seeds: u64,
        cfg: &LavaConfig,
        min_gpu_vol: f32,
        min_gpu_span: f32,
        min_gpu_sq: f32,
    ) -> cl::Result<()> {
        let b = &mut self.banks[bank_idx];
        self.q.zero(&b.seeds_len)?;
        self.q.zero(&b.hits_len)?;
        self.q.zero(&b.stats)?;
        self.q.zero(&b.overflow)?;

        let max_s = cfg.max_stage0_seeds as u32;
        let max_h = cfg.max_gpu_hits as u32;
        self.k_filter.args(
            0,
            &[
                &s0,
                &cfg.q_max,
                &b.seeds,
                &b.seeds_len,
                &max_s,
                &self.h0s.0,
                &self.h0s.1,
                &self.h1s.0,
                &self.h1s.1,
                &self.h2s.0,
                &self.h2s.1,
                &self.lut_buf,
                &XRSR_MIX1,
                &XRSR_MIX2,
                &b.overflow,
            ],
        )?;
        let gws_filter = ((batch_seeds.div_ceil(64)) as usize + 255) & !255;
        self.q.run(&self.k_filter, gws_filter, 256)?;

        self.k_init.args(
            0,
            &[&b.seeds, &b.seeds_len, &max_s, &b.n_0a, &b.n_0b, &b.n_1a, &b.n_1b, &b.n_cla, &b.n_clb],
        )?;
        let gws_init = (cfg.max_stage0_seeds + 31) & !31;
        self.q.run(&self.k_init, gws_init, 32)?;

        self.k_scan.args(
            0,
            &[
                &b.seeds,
                &b.seeds_len,
                &max_s,
                &b.n_0a,
                &b.n_0b,
                &b.n_1a,
                &b.n_1b,
                &b.n_cla,
                &b.n_clb,
                &cfg.hi_cut,
                &cfg.lo_cut,
                &cfg.sum_min,
                &cfg.ab01_cut,
                &min_gpu_vol,
                &min_gpu_span,
                &min_gpu_sq,
                &b.hits,
                &b.hits_len,
                &max_h,
                &b.stats,
            ],
        )?;
        self.q.run(&self.k_scan, cfg.max_stage0_seeds * 256, 256)?;

        self.q.read_pinned(&b.seeds_len, &mut b.p_seeds_len, 1)?;
        self.q.read_pinned(&b.hits_len, &mut b.p_hits_len, 1)?;
        self.q.read_pinned(&b.stats, &mut b.p_stats, 4)?;
        self.q.read_pinned(&b.overflow, &mut b.p_overflow, 2)?;
        self.q.read_pinned(&b.hits, &mut b.p_hits, cfg.max_gpu_hits)?;
        self.q.flush()?;
        Ok(())
    }
}

/// Measure known lakes and check whether the configured hunt recovers the same component.
pub fn verify_lava_records(cfg: &LavaConfig) -> Result<(), String> {
    println!("=== LAVA SEA VERIFY (Exact 3D Vanilla + Live GPU CRT Recall) ===");
    println!(
        "Video WRs: Volume={} | Open={} | Length={:.0} | Square80={}x{}\n",
        WR_VIDEO_VOLUME, WR_VIDEO_OPEN, WR_VIDEO_LENGTH, WR_VIDEO_SQUARE80, WR_VIDEO_SQUARE80
    );

    let mut references = Vec::new();
    for rec in VIDEO_RECORDS.iter().chain(std::iter::once(&VOLUME_REFERENCE)) {
        let t0 = Instant::now();
        let c = coarse_check(rec.seed as u64, rec.x, rec.z);
        let t_c = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let ex = measure_exact(rec.seed as u64, rec.x, rec.z, 768)
            .ok_or_else(|| format!("Exact measure failed on {}", rec.label))?;
        references.push((rec, ex));
        let t_e = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[EXACT] {:<35} seed={}\n  Coarse({:5.1}ms): est_vol={:<7} est_open={:<6} est_diam={:<6.1} est_sq={}\n  Exact ({:5.1}ms): vol={:<7} open={:<6} surf={:<6} diam={:<6.1} sq80={}x{} (bbox {}x{}, clipped={})",
            rec.label,
            rec.seed,
            t_c, c.est_volume, c.est_open, c.est_diam, c.est_sq,
            t_e, ex.volume, ex.open_lava, ex.surf_m55, ex.diameter, ex.square80, ex.square80, ex.bbox_w, ex.bbox_h, ex.clipped
        );
    }

    let dev = cl::first_gpu()?;
    println!("\n[GPU SPATIAL SCAN + STAGE-0 REPLAY] Testing references on {dev}");
    let mut replay = cfg.clone();
    replay.batch_seeds = 256 * 64;
    let mut gpu = LavaGpu::new(&dev, &replay, false)?;
    for (rec, reference) in references {
        let seed = rec.seed as u64;
        if reference.clipped != 0 {
            return Err(format!("Clipped reference component for {}", rec.label));
        }
        // 1. Direct Stage 1+2+3 spatial scan recall (verifies the sparse monopole scanner + CRT + CPU)
        let b = &mut gpu.banks[0];
        gpu.q.write(&b.seeds, &[seed])?;
        gpu.q.write(&b.seeds_len, &[1u32])?;
        gpu.q.zero(&b.hits_len)?;
        gpu.q.zero(&b.stats)?;
        gpu.q.zero(&b.overflow)?;
        let max_s = 1u32;
        let max_h = cfg.max_gpu_hits as u32;
        gpu.k_init.args(0, &[&b.seeds, &b.seeds_len, &max_s, &b.n_0a, &b.n_0b, &b.n_1a, &b.n_1b, &b.n_cla, &b.n_clb])?;
        gpu.q.run(&gpu.k_init, 32, 32)?;
        gpu.k_scan.args(0, &[
            &b.seeds, &b.seeds_len, &max_s, &b.n_0a, &b.n_0b, &b.n_1a, &b.n_1b, &b.n_cla, &b.n_clb,
            &cfg.hi_cut, &cfg.lo_cut, &cfg.sum_min, &cfg.ab01_cut,
            &cfg.min_gpu_vol, &cfg.min_gpu_span, &cfg.min_gpu_sq,
            &b.hits, &b.hits_len, &max_h, &b.stats,
        ])?;
        gpu.q.run(&gpu.k_scan, 256, 256)?;
        gpu.q.read_pinned(&b.hits_len, &mut b.p_hits_len, 1)?;
        gpu.q.read_pinned(&b.hits, &mut b.p_hits, cfg.max_gpu_hits)?;
        gpu.q.flush()?;
        let spatial_count = b.p_hits_len.wait()?[0] as usize;
        let spatial_hits = &b.p_hits.wait()?[..spatial_count.min(cfg.max_gpu_hits)];
        let mut spatial_match = false;
        for h in spatial_hits.iter().filter(|h| h.seed == seed) {
            let copies = verify_hit(h, cfg, &BestRecords::default());
            spatial_match = copies.iter().any(|r| r.clipped == 0 && r.volume == reference.volume
                && (r.sq_x, r.sq_z) == (reference.sq_x, reference.sq_z));
            if spatial_match { break; }
        }

        // 2. Full Stage-0 + Stage-1/2/3 hunt replay
        gpu.enqueue_batch(0, seed ^ XRSR_SILVER_RATIO, replay.batch_seeds, &replay,
            cfg.min_gpu_vol, cfg.min_gpu_span, cfg.min_gpu_sq)?;
        let bank = &mut gpu.banks[0];
        let survivors = bank.p_seeds_len.wait()?[0] as usize;
        let mut seeds = vec![0; survivors.min(cfg.max_stage0_seeds)];
        if survivors > 0 {
            gpu.q.read(&bank.seeds, &mut seeds)?;
        }
        let count = bank.p_hits_len.wait()?[0] as usize;
        if bank.p_overflow.wait()?[0] != 0 || bank.p_stats.wait()?[3] != 0 {
            return Err("Reference replay overflowed a GPU buffer".into());
        }
        let hits = &bank.p_hits.wait()?[..count];
        let mut full_match = false;
        for h in hits.iter().filter(|h| h.seed == seed) {
            let copies = verify_hit(h, cfg, &BestRecords::default());
            full_match = copies.iter().any(|r| r.clipped == 0 && r.volume == reference.volume
                && (r.sq_x, r.sq_z) == (reference.sq_x, reference.sq_z));
            if full_match { break; }
        }
        let s0_status = if seeds.contains(&seed) { "PASS" } else { "filtered" };
        let sp_status = if spatial_match { "MATCH" } else { "MISS" };
        let full_status = if full_match { "FULL MATCH" } else { s0_status };
        println!("  [spatial:{sp_status:<5} | stage0:{full_status:<10}] {} at ({}, {}), volume={}", rec.label, rec.x, rec.z, reference.volume);
        if rec.seed == VOLUME_REFERENCE.seed && (reference.volume <= 600_000 || !spatial_match ||
            (cfg.core_q_fraction > 0.0 && !full_match)) {
            return Err("600K reference failed its volume, spatial scan, or core-bypass replay check".into());
        }
    }
    Ok(())
}

/// Hardware-timed GPU kernel profiler for tuning q_max, batch size, and gates on the RTX 5080.
pub fn profile_lava_gpu(cfg: &LavaConfig, secs: f64, start_seed: u64) -> Result<(), String> {
    let dev = cl::first_gpu()?;
    println!("=== LAVA GPU PROFILE on {} ===", dev);
    println!(
        "q_max={} w_cc=({},{},{}) w_cl={} crt_rad={} hi={} lo={} sum={} ab01={} batch={}M",
        cfg.q_max, cfg.w_cc0, cfg.w_cc1, cfg.w_cc2, cfg.w_cl, cfg.crt_rad, cfg.hi_cut, cfg.lo_cut, cfg.sum_min, cfg.ab01_cut,
        cfg.batch_seeds / 1_000_000
    );

    let mut gpu = LavaGpu::new(&dev, cfg, true)?;
    let t0 = Instant::now();
    let mut batches = 0u64;
    let mut tot_raw = 0u64;
    let mut tot_s0 = 0u64;
    let mut tot_ab01 = 0u64;
    let mut tot_eval = 0u64;
    let mut tot_hits = 0u64;
    let mut tot_ovf = 0u64;
    let mut ns_filter = 0u64;
    let mut ns_init = 0u64;
    let mut ns_scan = 0u64;

    let mut s = start_seed ^ XRSR_SILVER_RATIO;
    while t0.elapsed().as_secs_f64() < secs {
        let b = &mut gpu.banks[0];
        gpu.q.zero(&b.seeds_len)?;
        gpu.q.zero(&b.hits_len)?;
        gpu.q.zero(&b.stats)?;
        gpu.q.zero(&b.overflow)?;

        let max_s = cfg.max_stage0_seeds as u32;
        let max_h = cfg.max_gpu_hits as u32;
        gpu.k_filter.args(
            0,
            &[
                &s, &cfg.q_max, &b.seeds, &b.seeds_len, &max_s,
                &gpu.h0s.0, &gpu.h0s.1, &gpu.h1s.0, &gpu.h1s.1, &gpu.h2s.0, &gpu.h2s.1,
                &gpu.lut_buf, &XRSR_MIX1, &XRSR_MIX2, &b.overflow,
            ],
        )?;
        let gws_filter = ((cfg.batch_seeds / 64) as usize + 255) & !255;
        let ev_f = gpu.q.run_timed(&gpu.k_filter, gws_filter, 256)?;

        gpu.k_init.args(0, &[&b.seeds, &b.seeds_len, &max_s, &b.n_0a, &b.n_0b, &b.n_1a, &b.n_1b, &b.n_cla, &b.n_clb])?;
        let gws_init = (cfg.max_stage0_seeds + 31) & !31;
        let ev_i = gpu.q.run_timed(&gpu.k_init, gws_init, 32)?;

        gpu.k_scan.args(
            0,
            &[
                &b.seeds, &b.seeds_len, &max_s, &b.n_0a, &b.n_0b, &b.n_1a, &b.n_1b, &b.n_cla, &b.n_clb,
                &cfg.hi_cut, &cfg.lo_cut, &cfg.sum_min, &cfg.ab01_cut,
                &cfg.min_gpu_vol, &cfg.min_gpu_span, &cfg.min_gpu_sq,
                &b.hits, &b.hits_len, &max_h, &b.stats,
            ],
        )?;
        let ev_s = gpu.q.run_timed(&gpu.k_scan, cfg.max_stage0_seeds * 256, 256)?;

        let mut sl = [0u32; 1];
        let mut hl = [0u32; 1];
        let mut st = [0u32; 4];
        let mut ov = [0u32; 2];
        gpu.q.read_all(&mut [(&b.seeds_len, &mut sl), (&b.hits_len, &mut hl), (&b.stats, &mut st), (&b.overflow, &mut ov)])?;

        ns_filter += ev_f.duration_ns();
        ns_init += ev_i.duration_ns();
        ns_scan += ev_s.duration_ns();
        batches += 1;
        tot_raw += cfg.batch_seeds;
        tot_s0 += sl[0] as u64;
        tot_ab01 += st[1] as u64;
        tot_eval += st[2] as u64;
        tot_hits += hl[0] as u64;
        tot_ovf += (ov[0] | st[3]) as u64;
        s = s.wrapping_add(cfg.batch_seeds.wrapping_mul(XRSR_GOLDEN_RATIO));
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let tot_ns = (ns_filter + ns_init + ns_scan).max(1) as f64;
    let ms_b = |ns: u64| ns as f64 / (batches.max(1) as f64 * 1e6);
    println!(
        "\nBatches: {} in {:.2}s -> {:.2} B raw seeds/s | Stage0: {:.1}/batch ({:.0} superseeds/s, pass={:.3e})",
        batches,
        elapsed,
        tot_raw as f64 / (elapsed * 1e9),
        tot_s0 as f64 / batches.max(1) as f64,
        tot_s0 as f64 / elapsed,
        tot_s0 as f64 / tot_raw.max(1) as f64,
    );
    println!(
        "Kernel times/batch: filter={:.2}ms ({:.1}%) | init={:.2}ms ({:.1}%) | scan_crt={:.2}ms ({:.1}%) | total={:.2}ms",
        ms_b(ns_filter), 100.0 * ns_filter as f64 / tot_ns,
        ms_b(ns_init), 100.0 * ns_init as f64 / tot_ns,
        ms_b(ns_scan), 100.0 * ns_scan as f64 / tot_ns,
        ms_b(ns_filter + ns_init + ns_scan)
    );
    println!(
        "Funnel/sec: ab01_pass={:.1}/s | eval_runs={:.1}/s | gpu_hits={:.1}/s | overflows={}",
        tot_ab01 as f64 / elapsed,
        tot_eval as f64 / elapsed,
        tot_hits as f64 / elapsed,
        tot_ovf
    );
    Ok(())
}

#[derive(Clone, Default)]
struct BestRecords {
    vol: Option<LavaExactResult>,
    open: Option<LavaExactResult>,
    diam: Option<LavaExactResult>,
    sq80: Option<LavaExactResult>,
}

fn verify_hit(hit: &GpuLavaHit, cfg: &LavaConfig, best: &BestRecords) -> Vec<LavaExactResult> {
    let coarse = coarse_check(hit.seed, hit.block_x, hit.block_z);
    let vol = best.vol.map_or(0, |r| (r.volume as f64 * 0.72) as u64);
    let diam = best.diam.map_or(0.0, |r| r.diameter * 0.78);
    let sq = best.sq80.map_or(0, |r| (r.square80 as f64 * 0.78) as i32);
    if coarse.est_volume < cfg.tier1_vol.max(vol)
        && coarse.est_diam < cfg.tier1_diam.max(diam)
        && coarse.est_sq < cfg.tier1_sq.max(sq) {
        return Vec::new();
    }
    let Some(ex) = measure_exact(hit.seed, coarse.best_x, coarse.best_z, 768) else {
        return Vec::new();
    };
    if ex.volume as f64 >= best.vol.map_or(WR_VIDEO_VOLUME, |r| r.volume) as f64 * 0.85
        || ex.open_lava as f64 >= best.open.map_or(WR_VIDEO_OPEN, |r| r.open_lava) as f64 * 0.85
        || ex.diameter >= best.diam.map_or(WR_VIDEO_LENGTH, |r| r.diameter) * 0.88
        || ex.square80 as f64 >= best.sq80.map_or(WR_VIDEO_SQUARE80, |r| r.square80) as f64 * 0.88 {
        let copies = measure_exact_all_copies(hit.seed, ex.best_x, ex.best_z, 768);
        if !copies.is_empty() { return copies; }
    }
    vec![ex]
}

pub struct LavaRun {
    pub gpu_filter: Option<Vec<usize>>,
    pub start_seed: u64,
    pub cpu_threads: usize,
    pub max_seconds: Option<f64>,
    pub out_path: String,
    pub refresh_secs: f64,
    pub http_bind: Option<String>,
    pub control: Option<Arc<SearchControl>>,
}

struct GpuLavaTelemetry {
    id: usize,
    name: String,
    cus: u32,
    raw_seeds: AtomicU64,
    overflows: AtomicU64,
}

#[derive(Clone, Copy)]
struct LavaBatch {
    s0: u64,
    offset: u64,
    count: u64,
}

fn log_record(out_path: &str, tag: &str, r: &LavaExactResult, elapsed_s: f64, raw_b: f64, quiet: bool) {
    let line = format!(
        "[{:8.1}s | {:7.1}B] {:<14} seed={:<20} /tp @s {:9} -53 {:9} | vol={:<8} open={:<7} diam={:<7.1} sq80={}x{} (@ {},{}) bbox={}x{}",
        elapsed_s, raw_b, tag, r.seed, r.best_x, r.best_z,
        r.volume, r.open_lava, r.diameter, r.square80, r.square80, r.sq_x, r.sq_z, r.bbox_w, r.bbox_h
    );
    if !quiet {
        println!("\n*** NEW {} ***\n{}\n", tag, line);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(out_path) {
        let _ = writeln!(f, "{}", line);
        let _ = f.flush();
    }
}

#[allow(clippy::too_many_arguments)]
fn lava_snapshot(
    best: &BestRecords,
    best_t: [f64; 4],
    events: &[LiveFindEvent],
    gpus: &[GpuLavaTelemetry],
    cursor: &ChannelIntervalCursor,
    raw: u64,
    s0: u64,
    gpu_hits: u64,
    t2: u64,
    el: f64,
    inst_bps: f64,
    phase: SearchPhase,
) -> LiveSearchSnapshot {
    let el = el.max(1e-6);
    let agg_bps = raw as f64 / el / 1e9;
    let make_row = |slug: &str, name: &str, wr: u64, rec: Option<LavaExactResult>, val_fn: fn(&LavaExactResult) -> (u64, i64, i64), found_t: f64| {
        let (area, seed, x, z, w, h) = match rec {
            Some(r) => {
                let (v, rx, rz) = val_fn(&r);
                (v, r.seed, rx, rz, r.bbox_w as i64, r.bbox_h as i64)
            }
            None => (0, 0, 0, 0, 0, 0),
        };
        let pct = 100.0 * area as f64 / wr.max(1) as f64;
        LiveBiomeRow {
            slug: slug.to_string(),
            name: name.to_string(),
            y: -53,
            area,
            wr,
            pct,
            seed,
            x,
            z,
            width: w,
            height: h,
            found_at_secs: if area > 0 { found_t } else { 0.0 },
            is_wr: area > wr,
            wr_orig: 0,
            orig_y: -53,
            orig_area: 0,
            orig_pct: 0.0,
            orig_seed: 0,
            orig_found_at_secs: 0.0,
            orig_is_wr: false,
            min_area_rule: None,
        }
    };
    let [c_vol, c_open, c_len, c_sq] = LAVA_CATEGORIES;
    let rows = vec![
        make_row(c_vol.slug, c_vol.name, c_vol.wr_target, best.vol, |r| (r.volume, r.best_x as i64, r.best_z as i64), best_t[0]),
        make_row(c_open.slug, c_open.name, c_open.wr_target, best.open, |r| (r.open_lava, r.best_x as i64, r.best_z as i64), best_t[1]),
        make_row(c_len.slug, c_len.name, c_len.wr_target, best.diam, |r| (r.diameter.round() as u64, r.best_x as i64, r.best_z as i64), best_t[2]),
        make_row(c_sq.slug, c_sq.name, c_sq.wr_target, best.sq80, |r| (r.square80 as u64, r.sq_x as i64, r.sq_z as i64), best_t[3]),
    ];
    let populated = rows.iter().filter(|r| r.area > 0).count();
    let wr_broken = rows.iter().filter(|r| r.is_wr).count();
    let gpus_out: Vec<LiveGpuInfo> = gpus
        .iter()
        .map(|g| {
            let gr = g.raw_seeds.load(Relaxed);
            LiveGpuInfo {
                id: g.id,
                name: g.name.clone(),
                cus: g.cus,
                bps: gr as f64 / el / 1e9,
                raw_seeds: gr,
                active_channel: "LAVA_SEA".to_string(),
                replays: g.overflows.load(Relaxed),
            }
        })
        .collect();
    let covered = cursor.covered_intervals();
    let covered_seeds = total_covered_seeds(&covered);
    let channel = LiveChannelInfo {
        name: "LAVA_SEA".to_string(),
        raw_seeds: raw,
        active_gpus: gpus_out.len(),
        biomes_count: 4,
        cursor_offset: cursor.current_offset(),
        target_seeds: cursor.target_total(),
        exhausted: cursor.is_exhausted(),
        covered_intervals: covered,
    };
    let status_message = match &phase {
        SearchPhase::Running => format!(
            "Lava Sea — {:.2} B/s | S0: {:.0}/s | GPU hits: {} | exact: {}",
            agg_bps,
            s0 as f64 / el,
            gpu_hits,
            t2,
        ),
        SearchPhase::Paused => "Paused — Lava Sea OpenCL kernels kept warm".to_string(),
        SearchPhase::Stopping => "Finishing queued exact 3D verifications...".to_string(),
        SearchPhase::Completed => "Requested Lava Sea seed range completed".to_string(),
        SearchPhase::Stopped => "Stopped cleanly — searched intervals saved".to_string(),
        SearchPhase::Error(e) => e.clone(),
        _ => "Working...".to_string(),
    };
    LiveSearchSnapshot {
        phase,
        status_message,
        elapsed_secs: el,
        large_biomes: false,
        unbounded: false,
        scope: SearchScope::Bounded30M,
        tot_raw: raw,
        covered_seeds,
        target_total_seeds: channel.target_seeds,
        agg_bps,
        inst_bps,
        populated,
        total_biomes: 4,
        wr_broken,
        orig_populated: 0,
        orig_wr_broken: 0,
        crt_total: gpu_hits,
        verified_total: t2,
        cpu_dropped: 0,
        gpus: gpus_out,
        channels: vec![channel],
        biomes: rows,
        events: events.to_vec(),
    }
}

pub fn run_lava_hunt(cfg: LavaConfig, run: LavaRun) -> Result<(), String> {
    let ctrl = run.control.clone().unwrap_or_else(SearchControl::headless);
    let quiet = ctrl.quiet_stdout;
    let devs = cl::select_gpus(run.gpu_filter.as_deref())?;
    {
        let mut s = lock(&ctrl.snapshot);
        s.phase = SearchPhase::Compiling;
        s.large_biomes = false;
        s.unbounded = false;
        s.total_biomes = 4;
        s.status_message = format!("Compiling Lava Sea 6-phase + sparse monopole kernels on {} GPU(s)...", devs.len());
    }
    if !quiet {
        println!("=== MYCELIUM LAVA SEA WR HUNTER ===");
        for d in &devs {
            println!("  GPU {}: {}", d.index, d);
        }
        println!(
            "  Targets (YouTube WRs): Vol > {} | Open > {} | Len > {:.0} | Sq80 > {}x{}",
            WR_VIDEO_VOLUME, WR_VIDEO_OPEN, WR_VIDEO_LENGTH, WR_VIDEO_SQUARE80, WR_VIDEO_SQUARE80
        );
        println!(
            "  Config: q_max={} crt_rad={} sum_min={} ab01={} gpu_gates=(vol>={:.0}, span>={:.0}, sq>={:.0}) threads={} out={}",
            cfg.q_max, cfg.crt_rad, cfg.sum_min, cfg.ab01_cut,
            cfg.min_gpu_vol, cfg.min_gpu_span, cfg.min_gpu_sq, run.cpu_threads, run.out_path
        );
        println!("  Start seed: {} | Limit: {:?}s\n", run.start_seed as i64, run.max_seconds);
    }

    let local_stop = Arc::new(AtomicBool::new(false));
    let raw_seeds = Arc::new(AtomicU64::new(0));
    let s0_seeds = Arc::new(AtomicU64::new(0));
    let gpu_hits_tot = Arc::new(AtomicU64::new(0));
    let cpu_t1 = Arc::new(AtomicU64::new(0));
    let cpu_t2 = Arc::new(AtomicU64::new(0));
    let gpu_ovf = Arc::new(AtomicU64::new(0));

    let gpu_tel: Arc<Vec<GpuLavaTelemetry>> = Arc::new(
        devs.iter()
            .map(|d| GpuLavaTelemetry {
                id: d.index,
                name: d.name.clone(),
                cus: d.cus,
                raw_seeds: AtomicU64::new(0),
                overflows: AtomicU64::new(0),
            })
            .collect(),
    );

    let cursor = Arc::new(ChannelIntervalCursor::new(
        ctrl.channel_intervals.get("LAVA_SEA").cloned().unwrap_or_else(|| vec![(0, u64::MAX)]),
        ctrl.finite_range,
    ));

    // Dynamic atomic thresholds for GPU emission (in u64 / scaled ints) so GPU stays sharp over 10 hours!
    let dyn_gpu_vol = Arc::new(AtomicU64::new(cfg.min_gpu_vol as u64));
    let dyn_gpu_span = Arc::new(AtomicU64::new(cfg.min_gpu_span as u64));
    let dyn_gpu_sq = Arc::new(AtomicU64::new(cfg.min_gpu_sq as u64));

    let best = Arc::new(Mutex::new(BestRecords::default()));
    let best_times = Arc::new(Mutex::new([0.0f64; 4]));
    let events = Arc::new(Mutex::new(Vec::<LiveFindEvent>::new()));
    let start_time = Instant::now();

    let http_stop = Arc::new(AtomicBool::new(false));
    let http_handle = if let Some(bind) = &run.http_bind {
        let snap_ref = Arc::clone(&ctrl.snapshot);
        let h = spawn_lava_http_server(
            bind.clone(),
            run.out_path.clone(),
            Arc::clone(&http_stop),
            Arc::new(move || snapshot_json(&lock(&snap_ref), 0.0)),
        )?;
        if !quiet {
            println!("  [HTTP] Live Lava Sea dashboard listening on http://{bind}");
        }
        Some(h)
    } else {
        None
    };

    let (tx, rx) = mpsc::sync_channel::<GpuLavaHit>(4096);
    let rx = Arc::new(Mutex::new(rx));

    // Spawn CPU verification worker pool
    let mut cpu_handles = Vec::new();
    for _ in 0..run.cpu_threads.max(1) {
        let rx = Arc::clone(&rx);
        let best = Arc::clone(&best);
        let best_times = Arc::clone(&best_times);
        let events = Arc::clone(&events);
        let ctrl_c = Arc::clone(&ctrl);
        let cpu_t1 = Arc::clone(&cpu_t1);
        let cpu_t2 = Arc::clone(&cpu_t2);
        let raw_seeds = Arc::clone(&raw_seeds);
        let dyn_gpu_vol = Arc::clone(&dyn_gpu_vol);
        let dyn_gpu_span = Arc::clone(&dyn_gpu_span);
        let dyn_gpu_sq = Arc::clone(&dyn_gpu_sq);
        let cfg_c = cfg.clone();
        let out_path = run.out_path.clone();

        cpu_handles.push(thread::spawn(move || {
            loop {
                if ctrl_c.stop.load(Relaxed) {
                    break;
                }
                let hit = {
                    let guard = lock(&rx);
                    guard.recv_timeout(Duration::from_millis(100))
                };
                let hit = match hit {
                    Ok(h) => h,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                };
                if ctrl_c.stop.load(Relaxed) {
                    break;
                }

                cpu_t1.fetch_add(1, Relaxed);
                let previous = lock(&best).clone();
                let copies = verify_hit(&hit, &cfg_c, &previous);
                if copies.is_empty() { continue; }
                cpu_t2.fetch_add(1, Relaxed);

                let elapsed_s = start_time.elapsed().as_secs_f64();
                let raw_b = raw_seeds.load(Relaxed) as f64 / 1e9;

                // Pick the single best copy across the ~9 periodic twins for each of the 4 categories!
                let best_c_vol = *copies.iter().max_by_key(|r| r.volume).unwrap();
                let best_c_open = *copies.iter().max_by_key(|r| r.open_lava).unwrap();
                let best_c_diam = *copies.iter().max_by(|a, b| a.diameter.total_cmp(&b.diameter)).unwrap();
                let best_c_sq = *copies.iter().max_by_key(|r| r.square80).unwrap();

                let mut b = lock(&best);
                let mut bt = lock(&best_times);
                let mut evs = lock(&events);
                let mut push_ev = |name: &str, area: u64, wr: u64, r: &LavaExactResult, x: i64, z: i64| {
                    evs.insert(0, LiveFindEvent {
                        name: name.to_string(),
                        area,
                        pct: 100.0 * area as f64 / wr.max(1) as f64,
                        seed: r.seed,
                        x,
                        z,
                        y: -53,
                        t: elapsed_s,
                        is_wr: area > wr,
                    });
                    if evs.len() > 60 {
                        evs.truncate(60);
                    }
                };

                let mut any_new = false;
                if b.vol.map_or(true, |cur| best_c_vol.volume > cur.volume) {
                    b.vol = Some(best_c_vol);
                    bt[0] = elapsed_s;
                    any_new = true;
                    let tag = if best_c_vol.volume > WR_VIDEO_VOLUME { "WR VOLUME!" } else { "BEST VOLUME" };
                    log_record(&out_path, tag, &best_c_vol, elapsed_s, raw_b, quiet);
                    push_ev("Lava Sea · Volume", best_c_vol.volume, WR_VIDEO_VOLUME, &best_c_vol, best_c_vol.best_x as i64, best_c_vol.best_z as i64);
                    let nv = ((best_c_vol.volume as f64 * 0.78) as u64).max(cfg_c.min_gpu_vol as u64);
                    dyn_gpu_vol.store(nv, Relaxed);
                }
                if b.open.map_or(true, |cur| best_c_open.open_lava > cur.open_lava) {
                    b.open = Some(best_c_open);
                    bt[1] = elapsed_s;
                    any_new = true;
                    let tag = if best_c_open.open_lava > WR_VIDEO_OPEN { "WR OPEN LAVA!" } else { "BEST OPEN" };
                    log_record(&out_path, tag, &best_c_open, elapsed_s, raw_b, quiet);
                    push_ev("Lava Sea · Open Lava", best_c_open.open_lava, WR_VIDEO_OPEN, &best_c_open, best_c_open.best_x as i64, best_c_open.best_z as i64);
                }
                if b.diam.map_or(true, |cur| best_c_diam.diameter > cur.diameter) {
                    b.diam = Some(best_c_diam);
                    bt[2] = elapsed_s;
                    any_new = true;
                    let tag = if best_c_diam.diameter > WR_VIDEO_LENGTH { "WR LONGEST!" } else { "BEST LONGEST" };
                    log_record(&out_path, tag, &best_c_diam, elapsed_s, raw_b, quiet);
                    push_ev("Lava Sea · Length", best_c_diam.diameter.round() as u64, WR_VIDEO_LENGTH as u64, &best_c_diam, best_c_diam.best_x as i64, best_c_diam.best_z as i64);
                    let ns = ((best_c_diam.diameter * 0.80) as u64).max(cfg_c.min_gpu_span as u64);
                    dyn_gpu_span.store(ns, Relaxed);
                }
                if b.sq80.map_or(true, |cur| best_c_sq.square80 > cur.square80) {
                    b.sq80 = Some(best_c_sq);
                    bt[3] = elapsed_s;
                    any_new = true;
                    let tag = if best_c_sq.square80 > WR_VIDEO_SQUARE80 { "WR SQUARE80!" } else { "BEST SQUARE80" };
                    log_record(&out_path, tag, &best_c_sq, elapsed_s, raw_b, quiet);
                    push_ev("Lava Sea · ≥80% Square", best_c_sq.square80 as u64, WR_VIDEO_SQUARE80 as u64, &best_c_sq, best_c_sq.sq_x as i64, best_c_sq.sq_z as i64);
                    // Only step gpu_sq from 384 -> 480 once exact sq80 >= 440 so 380-440 squares keep full recall!
                    let nq = if best_c_sq.square80 >= 440 { 480 } else { cfg_c.min_gpu_sq as u64 };
                    dyn_gpu_sq.store(nq, Relaxed);
                }
                // Log top WR-class runner-up (e.g. > 520k vol or > 1050 len or > 340 sq) once per seed
                if !any_new
                    && (best_c_vol.volume > 520_000
                        || best_c_open.open_lava > 140_000
                        || best_c_diam.diameter > 1050.0
                        || best_c_sq.square80 > 340)
                {
                    let r = best_c_vol;
                    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&out_path) {
                        let _ = writeln!(
                            f,
                            "[{:8.1}s | {:7.1}B] WR-CLASS       seed={:<20} /tp @s {:9} -53 {:9} | vol={:<8} open={:<7} diam={:<7.1} sq80={}x{} (@ {},{})",
                            elapsed_s, raw_b, r.seed, r.best_x, r.best_z,
                            r.volume, r.open_lava, r.diameter, r.square80, r.square80, r.sq_x, r.sq_z
                        );
                    }
                }
            }
        }));
    }

    // Spawn 1 GPU driver thread per GPU (2-bank ping-pong with pause/resume & interval cursor!)
    let mut gpu_handles = Vec::new();
    for (gi, dev) in devs.into_iter().enumerate() {
        let cfg_g = cfg.clone();
        let tx_g = tx.clone();
        let stop_g = Arc::clone(&local_stop);
        let ctrl_g = Arc::clone(&ctrl);
        let cursor_g = Arc::clone(&cursor);
        let tel_g = Arc::clone(&gpu_tel);
        let raw_seeds = Arc::clone(&raw_seeds);
        let s0_seeds = Arc::clone(&s0_seeds);
        let gpu_hits_tot = Arc::clone(&gpu_hits_tot);
        let gpu_ovf = Arc::clone(&gpu_ovf);
        let dyn_gpu_vol = Arc::clone(&dyn_gpu_vol);
        let dyn_gpu_span = Arc::clone(&dyn_gpu_span);
        let dyn_gpu_sq = Arc::clone(&dyn_gpu_sq);
        let start_s = run.start_seed ^ XRSR_SILVER_RATIO;

        gpu_handles.push(thread::spawn(move || -> Result<(), String> {
            let mut gpu = LavaGpu::new(&dev, &cfg_g, false)?;
            let is_stopped = || stop_g.load(Relaxed) || ctrl_g.stop.load(Relaxed);
            let is_paused = || ctrl_g.pause.load(Relaxed);
            let next_batch = || -> Option<LavaBatch> {
                if is_stopped() || is_paused() {
                    return None;
                }
                let (_, offset, count) = cursor_g.next_batch(cfg_g.batch_seeds)?;
                Some(LavaBatch {
                    s0: start_s.wrapping_add(offset.wrapping_mul(XRSR_GOLDEN_RATIO)),
                    offset,
                    count,
                })
            };

            let mut cur = 0usize;
            let mut in_flight: Option<LavaBatch> = None;
            if let Some(b) = next_batch() {
                gpu.enqueue_batch(
                    cur,
                    b.s0,
                    b.count,
                    &cfg_g,
                    dyn_gpu_vol.load(Relaxed) as f32,
                    dyn_gpu_span.load(Relaxed) as f32,
                    dyn_gpu_sq.load(Relaxed) as f32,
                )?;
                in_flight = Some(b);
            }

            loop {
                let Some(cur_b) = in_flight else {
                    if is_stopped() {
                        break;
                    }
                    if is_paused() {
                        thread::sleep(Duration::from_millis(50));
                        continue;
                    }
                    let Some(b) = next_batch() else { break };
                    gpu.enqueue_batch(
                        cur,
                        b.s0,
                        b.count,
                        &cfg_g,
                        dyn_gpu_vol.load(Relaxed) as f32,
                        dyn_gpu_span.load(Relaxed) as f32,
                        dyn_gpu_sq.load(Relaxed) as f32,
                    )?;
                    in_flight = Some(b);
                    continue;
                };

                let nxt = cur ^ 1;
                let nxt_b = next_batch();
                if let Some(nb) = nxt_b {
                    gpu.enqueue_batch(
                        nxt,
                        nb.s0,
                        nb.count,
                        &cfg_g,
                        dyn_gpu_vol.load(Relaxed) as f32,
                        dyn_gpu_span.load(Relaxed) as f32,
                        dyn_gpu_sq.load(Relaxed) as f32,
                    )?;
                }

                // Drain completed bank `cur` while `nxt` runs on GPU!
                let b = &mut gpu.banks[cur];
                let sl = b.p_seeds_len.wait()?[0] as u64;
                let hl = b.p_hits_len.wait()?[0] as usize;
                let st = b.p_stats.wait()?;
                let ov = b.p_overflow.wait()?;
                let hits = b.p_hits.wait()?;

                cursor_g.record_completed(cur_b.offset, cur_b.count);
                raw_seeds.fetch_add(cur_b.count, Relaxed);
                tel_g[gi].raw_seeds.fetch_add(cur_b.count, Relaxed);
                s0_seeds.fetch_add(sl, Relaxed);
                if (ov[0] | st[3]) != 0 {
                    gpu_ovf.fetch_add(1, Relaxed);
                    tel_g[gi].overflows.fetch_add(1, Relaxed);
                }
                let n = hl.min(cfg_g.max_gpu_hits);
                gpu_hits_tot.fetch_add(n as u64, Relaxed);
                for &h in &hits[..n] {
                    if is_stopped() {
                        break;
                    }
                    if tx_g.send(h).is_err() {
                        break;
                    }
                }
                cur = nxt;
                in_flight = nxt_b;
            }
            Ok(())
        }));
    }
    drop(tx);
    drop(rx);

    // Progress reporter + live GUI/HTTP snapshot loop
    let cli_refresh = run.refresh_secs.max(1.0);
    let mut last_cli_print = Instant::now();
    let mut prev_raw = 0u64;
    let mut prev_t = 0.0f64;
    let mut inst_bps = 0.0f64;

    loop {
        thread::sleep(Duration::from_millis(250));
        let el = start_time.elapsed().as_secs_f64();
        let rs = raw_seeds.load(Relaxed);
        let s0 = s0_seeds.load(Relaxed);
        let gh = gpu_hits_tot.load(Relaxed);
        let t1 = cpu_t1.load(Relaxed);
        let t2 = cpu_t2.load(Relaxed);
        let ov = gpu_ovf.load(Relaxed);

        let dt = el - prev_t;
        if dt >= 0.45 {
            inst_bps = rs.saturating_sub(prev_raw) as f64 / dt / 1e9;
            prev_raw = rs;
            prev_t = el;
        }

        let phase = if ctrl.stop.load(Relaxed) || local_stop.load(Relaxed) {
            SearchPhase::Stopping
        } else if ctrl.pause.load(Relaxed) {
            SearchPhase::Paused
        } else {
            SearchPhase::Running
        };

        let b = lock(&best).clone();
        let bt = *lock(&best_times);
        let evs = lock(&events).clone();
        *lock(&ctrl.snapshot) = lava_snapshot(
            &b, bt, &evs, &gpu_tel, &cursor, rs, s0, gh, t2, el, inst_bps, phase,
        );

        if !quiet && last_cli_print.elapsed().as_secs_f64() >= cli_refresh {
            last_cli_print = Instant::now();
            let fmt_v = b.vol.map_or("-".into(), |r| format!("{}", r.volume));
            let fmt_o = b.open.map_or("-".into(), |r| format!("{}", r.open_lava));
            let fmt_d = b.diam.map_or("-".into(), |r| format!("{:.1}", r.diameter));
            let fmt_q = b.sq80.map_or("-".into(), |r| format!("{}x{}", r.square80, r.square80));
            println!(
                "[{:7.1}s] {:6.2} B/s ({:7.1}B tot) | S0:{:5.0}/s | GPU_hits:{:5.1}/s | T1:{:5.1}/s T2:{:4.1}/s | ovf:{} || BEST: Vol={} Open={} Len={} Sq80={}",
                el,
                rs as f64 / (el.max(1e-6) * 1e9),
                rs as f64 / 1e9,
                s0 as f64 / el.max(1e-6),
                gh as f64 / el.max(1e-6),
                t1 as f64 / el.max(1e-6),
                t2 as f64 / el.max(1e-6),
                ov,
                fmt_v, fmt_o, fmt_d, fmt_q
            );
        }

        let all_gpus_done = gpu_handles.iter().all(|h| h.is_finished());
        let any_gpu_done = gpu_handles.iter().any(|h| h.is_finished());
        if ctrl.stop.load(Relaxed)
            || all_gpus_done
            || (any_gpu_done && !cursor.is_exhausted())
            || run.max_seconds.is_some_and(|lim| el >= lim)
        {
            local_stop.store(true, Relaxed);
            break;
        }
    }

    let mut gpu_err: Option<String> = None;
    for h in gpu_handles {
        match h.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => if gpu_err.is_none() { gpu_err = Some(e); },
            Err(_) => if gpu_err.is_none() { gpu_err = Some("GPU thread panicked".to_string()); },
        }
    }
    for h in cpu_handles {
        let _ = h.join();
    }
    http_stop.store(true, Relaxed);
    if let Some(h) = http_handle {
        let _ = h.join();
    }

    let final_phase = if let Some(ref e) = gpu_err {
        SearchPhase::Error(e.clone())
    } else if ctrl.finite_range && cursor.is_exhausted() && !ctrl.stop.load(Relaxed) {
        SearchPhase::Completed
    } else {
        SearchPhase::Stopped
    };
    {
        let el = start_time.elapsed().as_secs_f64();
        let b = lock(&best).clone();
        let bt = *lock(&best_times);
        let evs = lock(&events).clone();
        *lock(&ctrl.snapshot) = lava_snapshot(
            &b,
            bt,
            &evs,
            &gpu_tel,
            &cursor,
            raw_seeds.load(Relaxed),
            s0_seeds.load(Relaxed),
            gpu_hits_tot.load(Relaxed),
            cpu_t2.load(Relaxed),
            el,
            0.0,
            final_phase,
        );
    }

    if let Some(e) = gpu_err {
        return Err(e);
    }

    if !quiet {
        let b = lock(&best);
        println!("\n=== FINAL LAVA SEA SUMMARY ({:.1}s, {:.2}T raw seeds) ===",
            start_time.elapsed().as_secs_f64(), raw_seeds.load(Relaxed) as f64 / 1e12);
        if let Some(r) = b.vol {
            println!("  BIGGEST VOL : {:>10} (WR {:>7}) | seed={} /tp @s {} -53 {} (open={}, len={:.1}, sq80={}x{})",
                r.volume, WR_VIDEO_VOLUME, r.seed, r.best_x, r.best_z, r.open_lava, r.diameter, r.square80, r.square80);
        }
        if let Some(r) = b.open {
            println!("  MOST OPEN   : {:>10} (WR {:>7}) | seed={} /tp @s {} -53 {} (vol={}, len={:.1}, sq80={}x{})",
                r.open_lava, WR_VIDEO_OPEN, r.seed, r.best_x, r.best_z, r.volume, r.diameter, r.square80, r.square80);
        }
        if let Some(r) = b.diam {
            println!("  LONGEST     : {:>10.1} (WR {:>7.0}) | seed={} /tp @s {} -53 {} (vol={}, open={}, sq80={}x{})",
                r.diameter, WR_VIDEO_LENGTH, r.seed, r.best_x, r.best_z, r.volume, r.open_lava, r.square80, r.square80);
        }
        if let Some(r) = b.sq80 {
            println!("  BIGGEST SQ80: {:>5}x{:<4} (WR 315x315) | seed={} /tp @s {} -53 {} (vol={}, open={}, len={:.1}, sq@{},{})",
                r.square80, r.square80, r.seed, r.best_x, r.best_z, r.volume, r.open_lava, r.diameter, r.sq_x, r.sq_z);
        }
    }
    Ok(())
}
