//! Multi-GPU all-GPU meet-in-the-middle OpenCL engine for ULB (unbounded Large Biomes)
//! Mushroom Islands.
//!
//! 12 kernels per batch (`zero_batch_state -> filter_seeds_ulb -> init_01a -> scan_0(0A) ->
//! filter_a01 -> init_a24 -> filter_a04 -> init_01b -> scan_0(0B) -> filter_b01 -> init_b24 ->
//! filter_b04`) on 2 pinned ping-pong banks per GPU; only elite `(A04+B04)` seeds cross PCIe to
//! the CPU Mod-331 CRT pool and the async 3-tier verifier.

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::biomes::find_biome;
use crate::cl::{self, Buffer, Context, Device, Event, Kernel, Pinned, Queue};
use crate::engine_control::{
    lock, total_covered_seeds, ChannelIntervalCursor, LiveBiomeRow, LiveChannelInfo, LiveFindEvent, LiveGpuInfo,
    LiveSearchSnapshot, SearchControl, SearchPhase, SearchScope,
};
use crate::kernels::{flatten_kernel_4col, KERNEL_0A, KERNEL_0B};
use crate::noise::{ExactClimate, INPUT_FACTOR_B};
use crate::rng::{step_fork_state, HASH_OCTAVE, XRSR_GOLDEN_RATIO, XRSR_MIX1, XRSR_MIX2, XRSR_SILVER_RATIO};
use crate::crt::{dedup_candidates, CrtCandidate, SeedScratch, StageCounters};
use crate::ulb_crt::{process_ulb_pair_seed, UlbConfig};
use crate::verifier::{verify_ulb_3tier, UlbRecord, VerifiedIsland, VerifierScratch};
use crate::web_ui::{json_escape, spawn_ulb_http_server};

pub const ULB_CL_SRC: &str = include_str!("ulb.cl");

/// Changes whenever the ULB kernels change (gates are fingerprinted from the config).
pub fn engine_fingerprint() -> u64 {
    let mut h = crate::engine_control::Fnv::new();
    h.str(cl::COMMON_CL);
    h.str(ULB_CL_SRC);
    h.0
}

/// Current ULB Mushroom Fields world record (blocks^2).
const ULB_WR: u64 = 211_308_216;

/// Builds an exact 8 KiB (64 × 32 × 32 bit) Stage-0 lookup table indexed by:
///   a = (L >> 50) & 63, b = (L >> 34) & 31, c = (H >> 34) & 31 = (hxa >> 6) & 31.
/// Jointly checks all three Stack-A octaves (0A, 1A, 2A) over the exact 5-bit coupled
/// shared-bit offsets (L49, L33, H33, L32, H32) with conservative carry intervals. For
/// `q_max <= 1.25` the 0A/1A boxes are shrunk to 0.90 for speed (LUT pass 3.52% vs 3.61%),
/// which drops ~2.8e-6 of exact passers (e.g. LB seed -721297629476368770 at q = 1.1306).
fn build_ulb_stage0_lut(q_max: f32, w0: f32, w1: f32, w2: f32) -> [u32; 2048] {
    let hs = [
        step_fork_state(HASH_OCTAVE[1]), // octave_-11 (LB 0A)
        step_fork_state(HASH_OCTAVE[2]), // octave_-10 (LB 1A)
        step_fork_state(HASH_OCTAVE[3]), // octave_-9  (LB 2A)
    ];
    let ws = [w0 as f64, w1 as f64, w2 as f64];
    let qm = q_max as f64;
    let box_scale = if q_max <= 1.25 { 0.90f64 } else { 1.0f64 };
    let max_d = [
        (qm / ws[0]).sqrt() * box_scale,
        (qm / ws[1]).sqrt() * box_scale,
        (qm / ws[2]).sqrt(),
    ];

    let mut min_dist_128 = [0.0f64; 128];
    for base in 0..128usize {
        let mut best = 1.0f64;
        for off in 0..3usize {
            let bin = (base + off) & 127;
            let lo = bin as f64 / 128.0;
            let hi = (bin + 1) as f64 / 128.0;
            if lo <= 0.5 && 0.5 <= hi {
                best = 0.0;
                break;
            }
            let d = (lo - 0.5).abs().min((hi - 0.5).abs());
            if d < best {
                best = d;
            }
        }
        min_dist_128[base] = best;
    }

    let ha: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 50) & 63) as usize);
    let hb: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 34) & 31) as usize);
    let hc: [usize; 3] = std::array::from_fn(|k| ((hs[k].hi >> 34) & 31) as usize);
    let hl49: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 49) & 1) as usize);
    let hl33: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 33) & 1) as usize);
    let hh33: [usize; 3] = std::array::from_fn(|k| ((hs[k].hi >> 33) & 1) as usize);
    let hl32: [usize; 3] = std::array::from_fn(|k| ((hs[k].lo >> 32) & 1) as usize);
    let hh32: [usize; 3] = std::array::from_fn(|k| ((hs[k].hi >> 32) & 1) as usize);

    let mut offs: Vec<[usize; 3]> = Vec::with_capacity(32);
    for bits in 0..32usize {
        let l49 = (bits >> 4) & 1;
        let l33 = (bits >> 3) & 1;
        let h33 = (bits >> 2) & 1;
        let l32 = (bits >> 1) & 1;
        let h32 = bits & 1;
        let triple = std::array::from_fn(|k| {
            (l49 ^ hl49[k])
                + (((l33 ^ hl33[k]) + (h33 ^ hh33[k])) << 1)
                + (l32 ^ hl32[k])
                + (h32 ^ hh32[k])
        });
        if !offs.contains(&triple) {
            offs.push(triple);
        }
    }

    let mut lut = [0u32; 2048];
    for a in 0..64usize {
        for b in 0..32usize {
            let mut word = 0u32;
            for c in 0..32usize {
                let b0 = (((a ^ ha[0]) << 1) + (((b ^ hb[0]) + (c ^ hc[0])) << 2)) & 127;
                let b1 = (((a ^ ha[1]) << 1) + (((b ^ hb[1]) + (c ^ hc[1])) << 2)) & 127;
                let b2 = (((a ^ ha[2]) << 1) + (((b ^ hb[2]) + (c ^ hc[2])) << 2)) & 127;
                let mut possible = false;
                for &[o0, o1, o2] in &offs {
                    let d0 = min_dist_128[(b0 + o0) & 127];
                    if d0 > max_d[0] {
                        continue;
                    }
                    let q0 = ws[0] * d0 * d0;
                    if q0 >= qm {
                        continue;
                    }
                    let d1 = min_dist_128[(b1 + o1) & 127];
                    if d1 > max_d[1] {
                        continue;
                    }
                    let q1 = q0 + ws[1] * d1 * d1;
                    if q1 >= qm {
                        continue;
                    }
                    let d2 = min_dist_128[(b2 + o2) & 127];
                    if q1 + ws[2] * d2 * d2 < qm {
                        possible = true;
                        break;
                    }
                }
                if possible {
                    word |= 1u32 << c;
                }
            }
            lut[(a << 5) | b] = word;
        }
    }
    lut
}

#[derive(Clone, Copy)]
struct UlbLimits {
    batch_raw_seeds: u64,
    max_crunchy: u32,
    max_hits_0a: u32,
    max_hits_a01: u32,
    max_elite_a: u32,
    max_hits_0b: u32,
    max_hits_b01: u32,
    max_pairs: u32,
}

impl UlbLimits {
    fn for_config(cfg: &UlbConfig) -> Self {
        let batch_shift = if cfg.q_max <= 1.55 {
            30
        } else if cfg.q_max <= 1.75 {
            29
        } else if cfg.q_max <= 2.10 {
            28
        } else {
            27
        };
        Self {
            batch_raw_seeds: 1u64 << batch_shift,
            max_crunchy: 1 << 18,  // 262,144
            max_hits_0a: 1 << 20,  // 1,048,576
            max_hits_a01: 1 << 15, // 32,768
            max_elite_a: 1 << 14,  // 16,384
            max_hits_0b: 1 << 16,  // 65,536
            max_hits_b01: 1 << 14, // 16,384
            max_pairs: 1 << 12,    // 4,096
        }
    }

    fn for_verify() -> Self {
        Self {
            batch_raw_seeds: 256 * 64,
            max_crunchy: 4096,
            max_hits_0a: 65536,
            max_hits_a01: 8192,
            max_elite_a: 4096,
            max_hits_0b: 32768,
            max_hits_b01: 8192,
            max_pairs: 4096,
        }
    }
}


const STAGE_NAMES: [&str; 12] = [
    "zero_state", "filter_seeds", "init_01a", "scan_0a", "filter_a01", "init_a24",
    "filter_a04", "init_01b", "scan_0b", "filter_b01", "init_b24", "filter_b04",
];

/// A batch of `count` seeds `s0 + i * GOLDEN` at cursor `offset`.
#[derive(Clone, Copy, Default)]
struct Batch {
    s0: u64,
    offset: u64,
    count: u64,
}

/// One GPU's ULB pipeline: kernels bound to their device buffers plus two pinned readback banks.
struct UlbGpu {
    q: Queue,
    kernels: Vec<Kernel>,
    stats: Buffer<u32>,
    pairs: Buffer<u64>,
    banks: [(Pinned<u32>, Pinned<u64>, Batch); 2],
    _bufs: Vec<Buffer<u8>>,
    _tables: (Buffer<u32>, Buffer<f32>, Buffer<f32>),
    gws: [(usize, usize); 12],
    max_pairs: u32,
    _ctx: Context,
}

impl UlbGpu {
    fn new(dev: &Device, cfg: &UlbConfig, lim: &UlbLimits, profiling: bool) -> cl::Result<Self> {
        let ctx = Context::new(dev)?;
        let prog = ctx.program(ULB_CL_SRC, "-cl-mad-enable -cl-fast-relaxed-math")?;
        let q = ctx.queue_with(profiling)?;
        let raw = |n: u32, size: usize| ctx.buffer::<u8>(n as usize * size);
        let stats = ctx.buffer::<u32>(16)?;
        let pairs = ctx.buffer::<u64>(lim.max_pairs as usize)?;
        let lut = ctx.buffer_from(&build_ulb_stage0_lut(cfg.q_max, cfg.w0, cfg.w1, cfg.w2))?;
        let (kern_0a, kern_0b) = (ctx.buffer_from(&flatten_kernel_4col(&KERNEL_0A))?, ctx.buffer_from(&flatten_kernel_4col(&KERNEL_0B))?);
        let seeds = raw(lim.max_crunchy, 8)?;
        let oa = [raw(lim.max_crunchy, 272)?, raw(lim.max_crunchy, 272)?, raw(lim.max_crunchy, 272)?, raw(lim.max_crunchy, 272)?, raw(lim.max_crunchy, 272)?];
        let ob = [raw(lim.max_elite_a, 272)?, raw(lim.max_elite_a, 272)?, raw(lim.max_elite_a, 272)?, raw(lim.max_elite_a, 272)?, raw(lim.max_elite_a, 272)?];
        let (hits_0a, hits_a01) = (raw(lim.max_hits_0a, 12)?, raw(lim.max_hits_a01, 12)?);
        let (a_init, a_pass, a_best) = (raw(lim.max_crunchy, 4)?, raw(lim.max_crunchy, 4)?, raw(lim.max_crunchy, 4)?);
        let elite = raw(lim.max_elite_a, 4)?;
        let (hits_0b, hits_b01) = (raw(lim.max_hits_0b, 12)?, raw(lim.max_hits_b01, 12)?);
        let (b_init, b_pass) = (raw(lim.max_elite_a, 4)?, raw(lim.max_elite_a, 4)?);

        let k = |name: &str| prog.kernel(name);
        let ks = [
            k("zero_batch_state")?, k("filter_seeds_ulb")?, k("init_01a_ulb")?, k("scan_0_ulb")?,
            k("filter_a01_ulb")?, k("init_a24_ulb")?, k("filter_a04_ulb")?, k("init_01b_ulb")?,
            k("scan_0_ulb")?, k("filter_01_ulb")?, k("init_b24_ulb")?, k("filter_b04_ulb")?,
        ];
        let swar_a: f32 = 63.95 / -cfg.gate_0a;
        let swar_b: f32 = 63.95 / -cfg.gate_0b;
        let ifb0 = (1.0 / 2048.0) * INPUT_FACTOR_B as f32;
        let ifb1 = (1.0 / 1024.0) * INPUT_FACTOR_B as f32;
        let cell_b = (2048.0 / INPUT_FACTOR_B) as f32;
        ks[0].args(0, &[&stats, &a_init, &a_pass, &a_best, &lim.max_crunchy, &b_init, &b_pass, &lim.max_elite_a])?;
        ks[1].args(1, &[&cfg.q_max, &cfg.w0, &cfg.w1, &cfg.w2, &seeds, &stats, &lim.max_crunchy, &lut, &XRSR_MIX1, &XRSR_MIX2])?;
        ks[2].args(0, &[&seeds, &stats, &lim.max_crunchy, &oa[0], &oa[1]])?;
        // scan_0_ulb(0A): in = stats[0], out = stats[1], ovf = 1.
        ks[3].args(0, &[&stats, &0u32, &1u32, &1u32, &lim.max_crunchy, &oa[0], &kern_0a, &swar_a, &cfg.gate_0a, &cfg.s8_0a, &hits_0a, &lim.max_hits_0a])?;
        ks[4].args(0, &[&stats, &hits_0a, &lim.max_hits_0a, &oa[0], &oa[1], &cfg.min_a01_c128, &cfg.min_a01, &hits_a01, &lim.max_hits_a01])?;
        ks[5].args(0, &[&seeds, &hits_a01, &stats, &lim.max_hits_a01, &a_init, &oa[2], &oa[3], &oa[4]])?;
        ks[6].args(0, &[&hits_a01, &stats, &lim.max_hits_a01, &oa[0], &oa[1], &oa[2], &oa[3], &oa[4], &cfg.min_a04, &a_pass, &a_best, &elite, &lim.max_elite_a])?;
        ks[7].args(0, &[&seeds, &elite, &stats, &lim.max_elite_a, &ob[0], &ob[1]])?;
        // scan_0_ulb(0B): in = stats[3], out = stats[4], ovf = 5.
        ks[8].args(0, &[&stats, &3u32, &4u32, &5u32, &lim.max_elite_a, &ob[0], &kern_0b, &swar_b, &cfg.gate_0b, &cfg.s8_0b, &hits_0b, &lim.max_hits_0b])?;
        // filter_01_ulb(B01): in = stats[4], out = stats[5], ovf = 6.
        ks[9].args(0, &[&stats, &4u32, &5u32, &6u32, &hits_0b, &lim.max_hits_0b, &ob[0], &ob[1], &ifb0, &ifb1, &cell_b, &cfg.min_b01_c128, &cfg.min_b01, &hits_b01, &lim.max_hits_b01])?;
        ks[10].args(0, &[&seeds, &elite, &hits_b01, &stats, &lim.max_hits_b01, &b_init, &ob[2], &ob[3], &ob[4]])?;
        ks[11].args(0, &[&seeds, &elite, &a_best, &hits_b01, &stats, &lim.max_hits_b01, &ob[0], &ob[1], &ob[2], &ob[3], &ob[4], &cfg.min_b04, &cfg.min_ab_sum, &b_pass, &pairs, &lim.max_pairs])?;

        let cus = (dev.cus as usize).max(16);
        let gws = [
            (65536, 256),
            (0, 256), // filter: per batch
            ((lim.max_crunchy as usize).min(262_144), 32),
            (cus * 12 * 128, 128),
            (cus * 4 * 256, 256),
            ((lim.max_hits_a01 as usize).min(32768), 32),
            (cus * 3 * 256, 256),
            ((lim.max_elite_a as usize).min(16384), 32),
            (cus * 8 * 128, 128),
            (cus * 3 * 256, 256),
            ((lim.max_hits_b01 as usize).min(16384), 32),
            (cus * 3 * 256, 256),
        ];
        let bank = || -> cl::Result<_> { Ok((ctx.pinned::<u32>(&q, 16)?, ctx.pinned::<u64>(&q, lim.max_pairs as usize)?, Batch::default())) };
        let banks = [bank()?, bank()?];
        let mut bufs = vec![seeds, hits_0a, hits_a01, a_init, a_pass, a_best, elite, hits_0b, hits_b01, b_init, b_pass];
        bufs.extend(oa);
        bufs.extend(ob);
        Ok(Self {
            q,
            kernels: ks.into(),
            stats,
            pairs,
            banks,
            _bufs: bufs,
            _tables: (lut, kern_0a, kern_0b),
            gws,
            max_pairs: lim.max_pairs,
            _ctx: ctx,
        })
    }

    /// Enqueues all 12 stages for `count` raw seeds from `s0` (events when profiling).
    fn enqueue(&self, s0: u64, count: u64, timed: bool) -> cl::Result<Vec<Event>> {
        let filter_gws = (count.div_ceil(64).max(256) as usize).div_ceil(256) * 256;
        self.kernels[1].arg(0, &s0)?;
        let mut evs = Vec::new();
        for (i, k) in self.kernels.iter().enumerate() {
            let (gws, lws) = if i == 1 { (filter_gws, 256) } else { self.gws[i] };
            if timed {
                evs.push(self.q.run_timed(k, gws, lws)?);
            } else {
                self.q.run(k, gws, lws)?;
            }
        }
        Ok(evs)
    }

    /// Runs one batch synchronously: `(stats, pair seeds, per-stage events)`.
    fn run(&self, s0: u64, count: u64, timed: bool) -> cl::Result<([u32; 16], Vec<u64>, Vec<Event>)> {
        let evs = self.enqueue(s0, count, timed)?;
        let mut stats = [0u32; 16];
        self.q.read(&self.stats, &mut stats)?;
        let mut pairs = vec![0u64; stats[6].min(self.max_pairs) as usize];
        self.q.read(&self.pairs, &mut pairs)?;
        Ok((stats, pairs, evs))
    }

    /// Enqueues `b` and its async readback into pinned bank `bank`.
    fn launch(&mut self, bank: usize, b: Batch) -> cl::Result<()> {
        self.enqueue(b.s0, b.count, false)?;
        let (st, pr, meta) = &mut self.banks[bank];
        self.q.read_pinned(&self.stats, st, 16)?;
        self.q.read_pinned(&self.pairs, pr, self.max_pairs as usize)?;
        *meta = b;
        self.q.flush()
    }

    /// Waits for bank `bank`: `(stats, pair seeds, batch)`.
    fn wait(&mut self, bank: usize) -> cl::Result<([u32; 16], &[u64], Batch)> {
        let (st, pr, meta) = &mut self.banks[bank];
        let mut stats = [0u32; 16];
        stats.copy_from_slice(&st.wait()?[..16]);
        let n = stats[6].min(self.max_pairs) as usize;
        Ok((stats, &pr.wait()?[..n], *meta))
    }
}

/// Runs every official ULB leaderboard record through the live GPU kernels + CPU CRT.
pub fn verify_ulb_records_gpu(records: &[UlbRecord], cfg: &UlbConfig, exact_top_n: usize) -> Result<(), String> {
    let dev = cl::first_gpu()?;
    println!(
        "=== MYCELIUM ULB LIVE GPU VERIFICATION ({}, preset={}, q_max={:.2}, s8A={:.1}, A04={}, s8B={:.1}, B01={}, SUM={}) ===\n",
        dev.name, cfg.name, cfg.q_max, cfg.s8_0a, cfg.min_a04, cfg.s8_0b, cfg.min_b01, cfg.min_ab_sum
    );
    let lim = UlbLimits::for_verify();
    let gpu = UlbGpu::new(&dev, cfg, &lim, false)?;
    let (mut scratch, mut ver_scratch, mut cands) = (SeedScratch::new(), VerifierScratch::new(), Vec::new());
    let mut counters = StageCounters::default();
    // [gpu, gpu+crt] passes within the top 10 / 20 / all records.
    let mut tally = [[0usize; 3]; 2];
    for rec in records {
        let seed = rec.seed as u64;
        let (stats, pairs, _) = gpu.run(seed ^ XRSR_SILVER_RATIO, lim.batch_raw_seeds, false)?;
        let gpu_hit = pairs.contains(&seed);
        cands.clear();
        let crt_hit = gpu_hit
            .then(|| {
                process_ulb_pair_seed(seed, cfg, &mut scratch, &mut counters, &mut cands);
                dedup_candidates(&mut cands, true);
                cands.iter().find(|c| (c.block_x - rec.x).abs() <= 32_000 && (c.block_z - rec.z).abs() <= 32_000).copied()
            })
            .flatten();
        for (row, hit) in [(0, gpu_hit), (1, crt_hit.is_some())] {
            if hit {
                tally[row][2] += 1;
                tally[row][1] += (rec.rank <= 20) as usize;
                tally[row][0] += (rec.rank <= 10) as usize;
            }
        }
        let exact_str = match crt_hit.filter(|_| rec.rank as usize <= exact_top_n) {
            Some(c) => {
                let t0 = Instant::now();
                let cl = ExactClimate::from_seed(seed, true);
                match verify_ulb_3tier(seed, &cl, c.block_x, c.block_z, 150_000_000, &mut ver_scratch).1 {
                    Some(v) => format!(
                        " | exact={:.3}m (diff={:.3}%, {:.2}s)",
                        v.area_blocks as f64 / 1e6,
                        (v.area_blocks as f64 - rec.area as f64).abs() / rec.area as f64 * 100.0,
                        t0.elapsed().as_secs_f64()
                    ),
                    None => " | exact=MISS".to_string(),
                }
            }
            None => String::new(),
        };
        println!(
            "[{:<8}] #{:2} ({:6.2}m) seed={:20} | batch cr={:2} 0A={:3} A01={:2} elA={:2} 0B={:3} B01={:2} pair={:2} | crt={}{}",
            if crt_hit.is_some() { "PASS" } else if gpu_hit { "GPU-ONLY" } else { "MISS" },
            rec.rank, rec.area as f64 / 1e6, rec.seed,
            stats[0], stats[1], stats[2], stats[3], stats[4], stats[5], stats[6],
            crt_hit.map_or("none".to_string(), |c| format!("A={} B={} coll={}", c.a_cnt, c.b_cnt, c.coll_cnt)),
            exact_str
        );
    }
    println!("\n=== ULB GPU+CPU END-TO-END RECALL SUMMARY ({}) ===", cfg.name);
    println!("  Top 10 (196-211M): GPU={:2}/10  Full GPU+CRT={:2}/10", tally[0][0], tally[1][0]);
    println!("  Top 20 (191-211M): GPU={:2}/20  Full GPU+CRT={:2}/20", tally[0][1], tally[1][1]);
    println!("  All 40 (184-211M): GPU={:2}/40  Full GPU+CRT={:2}/40", tally[0][2], tally[1][2]);
    Ok(())
}

/// Hardware-timed per-kernel GPU profiler (`CL_QUEUE_PROFILING_ENABLE`).
pub fn profile_ulb_gpu(cfg: &UlbConfig, secs: f64, start_seed: u64) -> Result<(), String> {
    let dev = cl::first_gpu()?;
    let lim = UlbLimits::for_config(cfg);
    println!(
        "=== MYCELIUM ULB HARDWARE KERNEL PROFILER ({}, {} SMs) | preset={} q_max={:.2} batch=2^{} ({:.1}s) ===",
        dev.name, dev.cus, cfg.name, cfg.q_max, lim.batch_raw_seeds.trailing_zeros(), secs
    );
    let gpu = UlbGpu::new(&dev, cfg, &lim, true)?;
    let stride = lim.batch_raw_seeds.wrapping_mul(XRSR_GOLDEN_RATIO);
    let mut s = start_seed ^ XRSR_SILVER_RATIO;
    gpu.run(s, lim.batch_raw_seeds, true)?; // warmup
    s = s.wrapping_add(stride);
    let (mut stage_ns, mut tot, mut ovf) = ([0u64; 12], [0u64; 7], [0u32; 8]);
    let (mut tot_raw, mut batches) = (0u64, 0u64);
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        let (stats, _, evs) = gpu.run(s, lim.batch_raw_seeds, true)?;
        s = s.wrapping_add(stride);
        for (acc, e) in stage_ns.iter_mut().zip(&evs) {
            *acc += e.duration_ns();
        }
        tot_raw += lim.batch_raw_seeds;
        batches += 1;
        for k in 0..7 {
            tot[k] += stats[k] as u64;
        }
        for k in 0..8 {
            ovf[k] |= stats[8 + k];
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let gpu_ms = stage_ns.iter().sum::<u64>() as f64 * 1e-6;
    println!(
        "\nRan {} batches = {:.2}B seeds in {:.3}s -> {:.2} B seeds/s (GPU utilization {:.1}%)",
        batches, tot_raw as f64 / 1e9, wall, tot_raw as f64 / wall / 1e9, gpu_ms / (wall * 1000.0) * 100.0
    );
    println!("Overflow flags: {:?}", ovf);
    println!("\n{:<16} {:>10} {:>8} {:>12} {:>14} {:>14}", "STAGE", "TIME (ms)", "SHARE %", "ms/batch", "OUTPUTS", "PASS RATE");
    println!("{}", "-".repeat(80));
    // Stage i's output counter in `stats` (zero_state has none).
    let outputs: [Option<usize>; 12] = [None, Some(0), Some(0), Some(1), Some(2), Some(2), Some(3), Some(3), Some(4), Some(5), Some(5), Some(6)];
    let ratio = |a: u64, b: u64| a as f64 / b.max(1) as f64;
    for i in 0..12 {
        let ms = stage_ns[i] as f64 * 1e-6;
        let rate = match i {
            1 if tot[0] > 0 => format!("1 in {:.1}", ratio(tot_raw, tot[0])),
            3 if tot[0] > 0 => format!("{:.2}/seed", ratio(tot[1], tot[0])),
            4 if tot[1] > 0 => format!("1 in {:.1}", ratio(tot[1], tot[2])),
            6 if tot[2] > 0 => format!("1 in {:.1}", ratio(tot[2], tot[3])),
            8 if tot[3] > 0 => format!("{:.2}/seed", ratio(tot[4], tot[3])),
            9 if tot[4] > 0 => format!("1 in {:.1}", ratio(tot[4], tot[5])),
            11 if tot[3] > 0 => format!("1 in {:.1}", ratio(tot[3], tot[6])),
            _ => "-".to_string(),
        };
        println!(
            "{:<16} {:>10.2} {:>7.2}% {:>12.3} {:>14} {:>14}",
            STAGE_NAMES[i], ms, if gpu_ms > 0.0 { ms / gpu_ms * 100.0 } else { 0.0 }, ms / batches.max(1) as f64,
            outputs[i].map_or("-".to_string(), |k| tot[k].to_string()), rate
        );
    }
    println!("{}", "-".repeat(80));
    println!(
        "{:<16} {:>10.2} {:>7.2}% {:>12.3} {:>14} {:>14}",
        "GPU SUM", gpu_ms, 100.0, gpu_ms / batches.max(1) as f64, format!("{} pairs", tot[6]), format!("{:.1} pairs/s", tot[6] as f64 / wall)
    );
    Ok(())
}

#[derive(Clone)]
struct HitRecord {
    tag: &'static str,
    seed: i64,
    x: i64,
    z: i64,
    area: u64,
    w: i64,
    h: i64,
    a04: u32,
    b04: u32,
    coll: u32,
}

struct GpuTelemetry {
    id: usize,
    name: String,
    cus: u32,
    partition: usize,
    part_start_s0: u64,
    raw_seeds: AtomicU64,
    batches: AtomicU64,
    replays: AtomicU64,
}

/// Options of a ULB hunt (CLI or GUI).
pub struct UlbRun {
    pub gpu_filter: Option<Vec<usize>>,
    pub start_seed: u64,
    pub cpu_threads: usize,
    pub max_seconds: Option<f64>,
    pub out_path: Option<String>,
    pub http_bind: Option<String>,
    pub hourly_rate: f64,
    pub node_name: String,
    pub part_offset: usize,
    pub peers: Vec<String>,
    pub control: Option<Arc<SearchControl>>,
}

/// Raw seeds per GPU partition: GPU `p` searches `[p * 2^58, (p + 1) * 2^58)` (64 partitions).
const PART_SEEDS_PER_GPU: u64 = 1 << 58;

/// Counters and finds shared by the GPU drivers, CPU workers, HTTP server and monitor.
#[derive(Default)]
struct UlbStats {
    raw: AtomicU64,
    cr: AtomicU64,
    s0a: AtomicU64,
    a01: AtomicU64,
    ela: AtomicU64,
    pairs: AtomicU64,
    replays: AtomicU64,
    crt: AtomicU64,
    best_est: AtomicU64,
    best_exact: AtomicU64,
    hits: Mutex<Vec<HitRecord>>,
    finds: Mutex<Vec<VerifiedIsland>>,
    gpus_done: std::sync::atomic::AtomicUsize,
    cpu_live: std::sync::atomic::AtomicUsize,
}

/// Parses a durable ULB log line `TAG seed x z area WxH` (TAG = `ULB` or bounded `LB!`).
pub fn parse_hit_line(line: &str) -> Option<(i64, i64, i64, u64, i64, i64)> {
    let p: Vec<&str> = line.split_whitespace().collect();
    if p.len() < 6 || !matches!(p[0], "ULB" | "LB!") {
        return None;
    }
    let (w, h) = p[5].split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or((0, 0));
    Some((p[1].parse().ok()?, p[2].parse().ok()?, p[3].parse().ok()?, p[4].parse().ok()?, w, h))
}

/// Previously verified hits from the durable ULB log.
fn load_hits(path: &str) -> Vec<HitRecord> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    text.lines()
        .filter_map(parse_hit_line)
        .map(|(seed, x, z, area, w, h)| {
            let tag = if area > ULB_WR { "WR" } else if area >= 200_000_000 { "200M" } else { "ULB" };
            HitRecord { tag, seed, x, z, area, w, h, a04: 0, b04: 0, coll: 0 }
        })
        .collect()
}

/// CPU Mod-331 CRT on GPU-confirmed pair seeds; recycles buffers and queues candidates.
fn crt_worker(cfg: &UlbConfig, st: &UlbStats, pair_rx: &Mutex<mpsc::Receiver<Vec<u64>>>, pool_tx: mpsc::Sender<Vec<u64>>, ver_tx: mpsc::Sender<CrtCandidate>) {
    let (mut scratch, mut cnt) = (SeedScratch::new(), StageCounters::default());
    let mut cands = Vec::<CrtCandidate>::with_capacity(32);
    loop {
        let msg = lock(pair_rx).recv();
        let Ok(mut seeds) = msg else { break };
        cands.clear();
        for &seed in &seeds {
            process_ulb_pair_seed(seed, cfg, &mut scratch, &mut cnt, &mut cands);
        }
        seeds.clear();
        let _ = pool_tx.send(seeds);
        dedup_candidates(&mut cands, true);
        st.crt.fetch_add(cands.len() as u64, Relaxed);
        for c in &cands {
            let _ = ver_tx.send(*c);
        }
    }
    st.cpu_live.fetch_sub(1, Relaxed);
}

/// Exact 3-tier verification of CRT candidates; reports and logs hits at or above `min_report_area`.
fn verify_worker(cfg: &UlbConfig, st: &UlbStats, ver_rx: &Mutex<mpsc::Receiver<CrtCandidate>>, out_file: &Option<Mutex<std::fs::File>>) {
    let mut cached: Option<(u64, ExactClimate)> = None;
    let mut scratch = VerifierScratch::new();
    loop {
        let msg = lock(ver_rx).recv();
        let Ok(cand) = msg else { break };
        if cached.as_ref().map_or(true, |c| c.0 != cand.seed) {
            cached = Some((cand.seed, ExactClimate::from_seed(cand.seed, true)));
        }
        let Some((_, cl)) = cached.as_ref() else { continue };
        let (est, exact) = verify_ulb_3tier(cand.seed, cl, cand.block_x, cand.block_z, cfg.min_report_area, &mut scratch);
        st.best_est.fetch_max(est, Relaxed);
        let Some(isl) = exact else { continue };
        st.best_exact.fetch_max(isl.area_blocks, Relaxed);
        if isl.area_blocks < cfg.min_report_area {
            continue;
        }
        let tag = if isl.is_bounded { "LB!" } else { "ULB" };
        let banner = if isl.area_blocks > ULB_WR {
            " *** NEW ULB WORLD RECORD! WHITE WHALE! ***"
        } else if isl.area_blocks >= 200_000_000 {
            " *** 200M+ MONSTER! ***"
        } else {
            ""
        };
        println!(
            "[HIT {}] seed={} pos=({}, {}) area={:.3}m ({} blocks^2) dims={}x{} [A04={} B04={} coll={}]{}",
            tag, isl.seed, isl.centroid_x, isl.centroid_z, isl.area_blocks as f64 / 1e6, isl.area_blocks,
            isl.width_blocks, isl.height_blocks, cand.a_cnt, cand.b_cnt, cand.coll_cnt, banner
        );
        if let Some(f) = out_file {
            let mut g = lock(f);
            let res = writeln!(g, "{} {} {} {} {} {}x{}", tag, isl.seed, isl.centroid_x, isl.centroid_z, isl.area_blocks, isl.width_blocks, isl.height_blocks).and_then(|_| g.flush());
            if let Err(e) = res {
                eprintln!("[ULB] could not append hit {} to log: {}", isl.seed, e);
            }
        }
        lock(&st.hits).push(HitRecord {
            tag, seed: isl.seed, x: isl.centroid_x, z: isl.centroid_z, area: isl.area_blocks,
            w: isl.width_blocks, h: isl.height_blocks, a04: cand.a_cnt, b04: cand.b_cnt, coll: cand.coll_cnt,
        });
        lock(&st.finds).push(isl);
    }
    st.cpu_live.fetch_sub(1, Relaxed);
}

/// One GPU's 2-in-flight batch loop: batch N+1 is always enqueued before waiting on batch N.
#[allow(clippy::too_many_arguments)]
fn drive_gpu(
    gpu: &mut UlbGpu,
    ctrl: &SearchControl,
    (base, cursor): (u64, Arc<ChannelIntervalCursor>),
    tel: &GpuTelemetry,
    st: &UlbStats,
    lim: &UlbLimits,
    max_seconds: Option<f64>,
    t0: Instant,
    pair_tx: mpsc::Sender<Vec<u64>>,
    pool_rx: &Mutex<mpsc::Receiver<Vec<u64>>>,
) -> cl::Result<()> {
    let (stop, pause) = (|| ctrl.stop.load(Relaxed), || ctrl.pause.load(Relaxed));
    let mut replay: Vec<Batch> = Vec::new();
    let next = |replay: &mut Vec<Batch>| -> Option<Batch> {
        let in_time = max_seconds.map_or(true, |m| t0.elapsed().as_secs_f64() < m);
        if stop() || pause() || !(in_time || !replay.is_empty()) {
            return None;
        }
        replay.pop().or_else(|| {
            let (_, offset, count) = cursor.next_batch(lim.batch_raw_seeds)?;
            Some(Batch { s0: base.wrapping_add(offset.wrapping_mul(XRSR_GOLDEN_RATIO)), offset, count })
        })
    };
    let (mut cur, mut in_flight) = (0usize, false);
    if let Some(b) = next(&mut replay) {
        gpu.launch(cur, b)?;
        in_flight = true;
    }
    loop {
        if !in_flight {
            if stop() {
                break;
            }
            if pause() {
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            let Some(b) = next(&mut replay) else { break };
            gpu.launch(cur, b)?;
        }
        let nb = cur ^ 1;
        let queued = match next(&mut replay) {
            Some(b) => {
                gpu.launch(nb, b)?;
                true
            }
            None => false,
        };
        let (stats, pairs, b) = gpu.wait(cur)?;
        if stats[8..16].iter().any(|&f| f != 0) && b.count >= 65536 {
            let half = b.count / 2;
            replay.push(Batch { s0: b.s0.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO)), offset: b.offset + half, count: b.count - half });
            replay.push(Batch { count: half, ..b });
            st.replays.fetch_add(1, Relaxed);
            tel.replays.fetch_add(1, Relaxed);
        } else {
            if !pairs.is_empty() {
                let mut buf = lock(pool_rx).try_recv().unwrap_or_else(|_| Vec::with_capacity(pairs.len().max(64)));
                buf.clear();
                buf.extend_from_slice(pairs);
                let _ = pair_tx.send(buf);
            }
            cursor.record_completed(b.offset, b.count);
            tel.raw_seeds.fetch_add(b.count, Relaxed);
            tel.batches.fetch_add(1, Relaxed);
            st.raw.fetch_add(b.count, Relaxed);
            st.cr.fetch_add(stats[0].min(lim.max_crunchy) as u64, Relaxed);
            st.s0a.fetch_add(stats[1].min(lim.max_hits_0a) as u64, Relaxed);
            st.a01.fetch_add(stats[2].min(lim.max_hits_a01) as u64, Relaxed);
            st.ela.fetch_add(stats[3].min(lim.max_elite_a) as u64, Relaxed);
            st.pairs.fetch_add(pairs.len() as u64, Relaxed);
        }
        cur = nb;
        in_flight = queued;
    }
    Ok(())
}

/// `/api/status` JSON of the ULB dashboard.
fn ulb_status_json(cfg: &UlbConfig, run: &UlbRun, st: &UlbStats, gpus: &[GpuTelemetry], t0: Instant) -> String {
    let el = t0.elapsed().as_secs_f64().max(1e-6);
    let raw = st.raw.load(Relaxed);
    let mut s = String::with_capacity(4096);
    let peers: Vec<String> = run.peers.iter().map(|p| format!("\"{}\"", json_escape(p))).collect();
    let _ = write!(
        s,
        "{{\"node\":\"{}\",\"start_seed\":\"{}\",\"part_offset\":{},\"peers\":[{}],\"preset\":\"{}\",\"q_max\":{:.4},\"min_report\":{},\"disjoint_verified\":true,\"elapsed_secs\":{:.2},\"agg_bps\":{:.3},\"tot_raw\":{},\"tot_cr\":{},\"tot_0a\":{},\"tot_a01\":{},\"tot_ela\":{},\"tot_pairs\":{},\"tot_crt\":{},\"replays\":{},\"best_est\":{},\"best_exact\":{},\"hourly_rate\":{:.4},\"est_spend\":{:.4},\"gpus\":[",
        json_escape(&run.node_name), run.start_seed as i64, run.part_offset, peers.join(","), json_escape(cfg.name), cfg.q_max, cfg.min_report_area,
        el, raw as f64 / el / 1e9, raw, st.cr.load(Relaxed), st.s0a.load(Relaxed), st.a01.load(Relaxed), st.ela.load(Relaxed),
        st.pairs.load(Relaxed), st.crt.load(Relaxed), st.replays.load(Relaxed), st.best_est.load(Relaxed), st.best_exact.load(Relaxed),
        run.hourly_rate, run.hourly_rate * el / 3600.0,
    );
    for (i, g) in gpus.iter().enumerate() {
        let gr = g.raw_seeds.load(Relaxed);
        let _ = write!(
            s,
            "{}{{\"id\":{},\"name\":\"{}\",\"cus\":{},\"partition\":{},\"part_start_hex\":\"0x{:016x}\",\"raw_seeds\":{},\"batches\":{},\"replays\":{},\"bps\":{:.3}}}",
            if i > 0 { "," } else { "" }, g.id, json_escape(&g.name), g.cus, g.partition, g.part_start_s0, gr,
            g.batches.load(Relaxed), g.replays.load(Relaxed), gr as f64 / el / 1e9,
        );
    }
    s.push_str("],\"hits\":[");
    for (i, h) in lock(&st.hits).iter().enumerate() {
        let _ = write!(
            s,
            "{}{{\"tag\":\"{}\",\"seed\":\"{}\",\"x\":{},\"z\":{},\"area\":{},\"w\":{},\"h\":{},\"a04\":{},\"b04\":{},\"coll\":{}}}",
            if i > 0 { "," } else { "" }, h.tag, h.seed, h.x, h.z, h.area, h.w, h.h, h.a04, h.b04, h.coll
        );
    }
    s.push_str("]}");
    s
}

/// GUI snapshot of a ULB hunt (one `mushroom_fields` row, one `ULB_MUSHROOM` channel).
#[allow(clippy::too_many_arguments)]
fn ulb_snapshot(cfg: &UlbConfig, st: &UlbStats, gpus: &[GpuTelemetry], cursor: &ChannelIntervalCursor, gui: bool, t0: Instant, (wr, wr_orig): (u64, u64), phase: SearchPhase, inst_bps: f64) -> LiveSearchSnapshot {
    let el = t0.elapsed().as_secs_f64().max(1e-6);
    let raw = st.raw.load(Relaxed);
    let hits = lock(&st.hits).clone();
    let best = hits.iter().max_by_key(|h| h.area);
    let pct = |a: u64| 100.0 * a as f64 / wr.max(1) as f64;
    let events = hits
        .iter()
        .rev()
        .take(60)
        .map(|h| LiveFindEvent {
            name: format!("Mushroom Fields [{}]", h.tag),
            area: h.area,
            pct: pct(h.area),
            seed: h.seed,
            x: h.x,
            z: h.z,
            y: 256,
            t: el,
            is_wr: h.area > wr,
        })
        .collect();
    let row = LiveBiomeRow {
        slug: "mushroom_fields".to_string(),
        name: "Mushroom Fields (ULB)".to_string(),
        y: 256,
        area: best.map_or(0, |b| b.area),
        wr,
        pct: best.map_or(0.0, |b| pct(b.area)),
        seed: best.map_or(0, |b| b.seed),
        x: best.map_or(0, |b| b.x),
        z: best.map_or(0, |b| b.z),
        width: best.map_or(0, |b| b.w),
        height: best.map_or(0, |b| b.h),
        found_at_secs: if best.is_some() { el } else { 0.0 },
        is_wr: best.map_or(false, |b| b.area > wr),
        wr_orig,
        orig_y: 256,
        orig_area: 0,
        orig_pct: 0.0,
        orig_seed: 0,
        orig_found_at_secs: 0.0,
        orig_is_wr: false,
        min_area_rule: Some(cfg.min_report_area),
    };
    let gpus_out: Vec<LiveGpuInfo> = gpus
        .iter()
        .map(|g| {
            let gr = g.raw_seeds.load(Relaxed);
            LiveGpuInfo { id: g.id, name: g.name.clone(), cus: g.cus, bps: gr as f64 / el / 1e9, raw_seeds: gr, active_channel: "ULB_MUSHROOM".to_string(), replays: g.replays.load(Relaxed) }
        })
        .collect();
    let covered = if gui { cursor.covered_intervals() } else { Vec::new() };
    let channel = LiveChannelInfo {
        name: "ULB_MUSHROOM".to_string(),
        raw_seeds: raw,
        active_gpus: gpus_out.len(),
        biomes_count: 1,
        cursor_offset: if gui { cursor.current_offset() } else { raw },
        target_seeds: cursor.target_total(),
        exhausted: gui && cursor.is_exhausted(),
        covered_intervals: covered,
    };
    let status_message = match &phase {
        SearchPhase::Running => format!("ULB Mushroom Whale ({}) — {:.2} B/s | pairs: {} | CRT: {}", cfg.name, raw as f64 / el / 1e9, st.pairs.load(Relaxed), st.crt.load(Relaxed)),
        SearchPhase::Paused => "Paused — ULB OpenCL kernels kept warm".to_string(),
        SearchPhase::Stopping => "Finishing queued CRT & exact verifications...".to_string(),
        SearchPhase::Completed => "Requested ULB seed range completed".to_string(),
        SearchPhase::Stopped => "Stopped cleanly — searched intervals saved".to_string(),
        SearchPhase::Error(e) => e.clone(),
        _ => "Working...".to_string(),
    };
    LiveSearchSnapshot {
        phase,
        status_message,
        elapsed_secs: el,
        large_biomes: true,
        unbounded: true,
        scope: SearchScope::Unbounded,
        tot_raw: raw,
        covered_seeds: total_covered_seeds(&channel.covered_intervals),
        target_total_seeds: channel.target_seeds,
        agg_bps: raw as f64 / el / 1e9,
        inst_bps,
        populated: best.is_some() as usize,
        total_biomes: 1,
        wr_broken: best.map_or(false, |b| b.area > wr) as usize,
        orig_populated: 0,
        orig_wr_broken: 0,
        crt_total: st.crt.load(Relaxed),
        verified_total: hits.len() as u64,
        cpu_dropped: 0,
        gpus: gpus_out,
        channels: vec![channel],
        biomes: vec![row],
        events,
    }
}

/// Multi-GPU ULB white-whale hunt: strictly disjoint per-GPU 2^58-seed partitions (CLI) or the
/// GUI's shared interval cursor.
pub fn run_ulb_hunt(cfg: UlbConfig, run: UlbRun) -> Result<Vec<VerifiedIsland>, String> {
    let ctrl = run.control.clone().unwrap_or_else(SearchControl::headless);
    let quiet = ctrl.quiet_stdout;
    let devs = cl::select_gpus(run.gpu_filter.as_deref())?;
    let lim = UlbLimits::for_config(&cfg);
    if run.part_offset + devs.len() > 64 {
        return Err(format!("Partition range P{}..P{} exceeds 64 disjoint 2^58-seed slots", run.part_offset, run.part_offset + devs.len()));
    }
    {
        let mut s = lock(&ctrl.snapshot);
        s.phase = SearchPhase::Compiling;
        s.large_biomes = true;
        s.unbounded = true;
        s.total_biomes = 1;
        s.status_message = format!("Compiling 12-stage ULB Mushroom Whale kernels ({}) on {} GPU(s)...", cfg.name, devs.len());
    }

    // `s_base + i * GOLDEN` is a bijection on u64 (GOLDEN is odd), so offset-disjoint partitions
    // are seed-disjoint across pods sharing `--start`.
    let s_base = run.start_seed ^ XRSR_SILVER_RATIO;
    let part_starts: Vec<u64> = (0..devs.len())
        .map(|i| s_base.wrapping_add(((run.part_offset + i) as u64).wrapping_mul(PART_SEEDS_PER_GPU).wrapping_mul(XRSR_GOLDEN_RATIO)))
        .collect();
    let gui = run.control.is_some();
    let shared = Arc::new(ChannelIntervalCursor::new(
        ctrl.channel_intervals.get("ULB_MUSHROOM").cloned().unwrap_or_else(|| vec![(0, u64::MAX)]),
        ctrl.finite_range,
    ));
    let cursors: Vec<(u64, Arc<ChannelIntervalCursor>)> = part_starts
        .iter()
        .map(|&ps| if gui { (s_base, Arc::clone(&shared)) } else { (ps, Arc::new(ChannelIntervalCursor::new(vec![(0, PART_SEEDS_PER_GPU)], false))) })
        .collect();

    // One core per GPU driver + one for main/HTTP; CRT workers scale with GPUs.
    let max_workers = run.cpu_threads.saturating_sub(devs.len() + 1).max(2);
    let n_crt = (devs.len() * 8).min((max_workers * 3 / 4).max(1)).clamp(1, 48);
    let n_ver = max_workers.saturating_sub(n_crt).clamp(1, 16);
    if !quiet {
        println!(
            "=== MYCELIUM ULB WHITE-WHALE HUNTER [{}] | preset={} | {} GPU(s) + {} AVX-512 workers ({} CRT + {} verify) ===",
            run.node_name, cfg.name, devs.len(), n_crt + n_ver, n_crt, n_ver
        );
        println!(
            "  [PARTITION] {} OpenCL device(s), global partitions P{}..P{} (disjoint 2^58-seed ranges)",
            devs.len(), run.part_offset, run.part_offset + devs.len() - 1
        );
        for (i, d) in devs.iter().enumerate() {
            let gp = run.part_offset + i;
            println!("  [GPU {} | P{}] {} | range=[{}*2^58 .. {}*2^58) s0=0x{:016x}", d.index, gp, d, gp, gp + 1, part_starts[i]);
        }
        println!(
            "  start={} | q_max={:.3} | s8A={:.1} A01>={}(c>={}) A04>={} | s8B={:.1} B01>={} B04>={} SUM>={} | min_report={:.1}m | batch=2^{}",
            run.start_seed as i64, cfg.q_max, cfg.s8_0a, cfg.min_a01, cfg.min_a01_c128, cfg.min_a04,
            cfg.s8_0b, cfg.min_b01, cfg.min_b04, cfg.min_ab_sum, cfg.min_report_area as f64 / 1e6, lim.batch_raw_seeds.trailing_zeros()
        );
    }

    let st = UlbStats::default();
    st.cpu_live.store(n_crt + n_ver, Relaxed);
    let gpus: Vec<GpuTelemetry> = devs
        .iter()
        .enumerate()
        .map(|(i, d)| GpuTelemetry {
            id: d.index,
            name: d.name.clone(),
            cus: d.cus,
            partition: run.part_offset + i,
            part_start_s0: part_starts[i],
            raw_seeds: AtomicU64::new(0),
            batches: AtomicU64::new(0),
            replays: AtomicU64::new(0),
        })
        .collect();
    let out_path = run.out_path.clone().unwrap_or_else(|| "ulb_hits.log".to_string());
    {
        // Restored hits keep the dashboard table across restarts.
        let restored = load_hits(&out_path);
        st.best_exact.store(restored.iter().map(|h| h.area).max().unwrap_or(0), Relaxed);
        *lock(&st.hits) = restored;
    }
    let out_file = match &run.out_path {
        Some(p) => Some(Mutex::new(OpenOptions::new().create(true).append(true).open(p).map_err(|e| format!("failed to open {}: {}", p, e))?)),
        None => None,
    };

    // Recycled pair buffers (no allocation per batch) + CRT -> exact-verify queue.
    let (pair_tx, pair_rx) = mpsc::channel::<Vec<u64>>();
    let (pool_tx, pool_rx) = mpsc::channel::<Vec<u64>>();
    for _ in 0..(devs.len() * 8 + 8) {
        let _ = pool_tx.send(Vec::with_capacity(lim.max_pairs as usize));
    }
    let (ver_tx, ver_rx) = mpsc::channel::<CrtCandidate>();
    let (pair_rx, pool_rx, ver_rx) = (Mutex::new(pair_rx), Mutex::new(pool_rx), Mutex::new(ver_rx));
    let barrier = Barrier::new(devs.len() + 1);
    let errors = Mutex::new(Vec::<String>::new());
    let status = Arc::new(Mutex::new(ulb_status_json(&cfg, &run, &st, &gpus, Instant::now())));
    let mush = find_biome("mushroom_fields").map_or((0, 0), |b| (b.wr_lb, b.wr_lb_00));
    let mut t0 = Instant::now();

    let outcome = thread::scope(|s| -> Result<bool, String> {
        let (st, gpus, cfg, lim, pair_rx, ver_rx, pool_rx, out_file) = (&st, &gpus, &cfg, &lim, &pair_rx, &ver_rx, &pool_rx, &out_file);
        for _ in 0..n_crt {
            let (pool_tx, ver_tx) = (pool_tx.clone(), ver_tx.clone());
            s.spawn(move || crt_worker(cfg, st, pair_rx, pool_tx, ver_tx));
        }
        drop((ver_tx, pool_tx));
        for _ in 0..n_ver {
            s.spawn(move || verify_worker(cfg, st, ver_rx, out_file));
        }
        for (gi, dev) in devs.iter().enumerate() {
            let (pair_tx, cursor, ctrl, barrier, errors) = (pair_tx.clone(), cursors[gi].clone(), &ctrl, &barrier, &errors);
            let max_seconds = run.max_seconds;
            s.spawn(move || {
                let res = UlbGpu::new(dev, cfg, lim, false);
                if let Err(e) = &res {
                    lock(errors).push(format!("GPU{}: {}", dev.index, e));
                }
                barrier.wait();
                if let Ok(mut gpu) = res {
                    if let Err(e) = drive_gpu(&mut gpu, ctrl, cursor, &gpus[gi], st, lim, max_seconds, Instant::now(), pair_tx, pool_rx) {
                        lock(errors).push(format!("GPU{}: {}", dev.index, e));
                    }
                }
                st.gpus_done.fetch_add(1, Relaxed);
            });
        }
        drop(pair_tx);

        // The HTTP dashboard serves the status JSON the monitor republishes below.
        let http = match &run.http_bind {
            Some(bind) => {
                let status = Arc::clone(&status);
                match spawn_ulb_http_server(bind.clone(), out_path.clone(), Arc::clone(&ctrl.stop), Arc::new(move || lock(&status).clone())) {
                    Ok(h) => {
                        println!("  [HTTP DASHBOARD] listening on http://{}", bind);
                        Some(h)
                    }
                    Err(e) => {
                        lock(&errors).push(e);
                        None
                    }
                }
            }
            None => None,
        };
        barrier.wait();
        t0 = Instant::now();

        let publish = |phase: SearchPhase, inst_bps: f64| {
            *lock(&ctrl.snapshot) = ulb_snapshot(cfg, st, gpus, &shared, gui, t0, mush, phase, inst_bps);
            *lock(&status) = ulb_status_json(cfg, &run, st, gpus, t0);
        };
        let (mut last_print, mut last_tick, mut prev_raw) = (Instant::now(), Instant::now(), 0u64);
        let result = loop {
            thread::sleep(Duration::from_millis(200));
            let dt = last_tick.elapsed().as_secs_f64().max(1e-3);
            last_tick = Instant::now();
            let raw = st.raw.load(Relaxed);
            let inst_bps = raw.saturating_sub(prev_raw) as f64 / dt / 1e9;
            prev_raw = raw;
            if let Some(e) = lock(&errors).first().cloned() {
                ctrl.stop.store(true, Relaxed);
                break Err(e);
            }
            let gpus_done = st.gpus_done.load(Relaxed) == devs.len();
            let done = gpus_done && st.cpu_live.load(Relaxed) == 0;
            let phase = if gpus_done || ctrl.stop.load(Relaxed) { SearchPhase::Stopping } else if ctrl.pause.load(Relaxed) { SearchPhase::Paused } else { SearchPhase::Running };
            publish(phase, inst_bps);
            if !quiet && (last_print.elapsed().as_secs_f64() >= 2.0 || done) {
                let el = t0.elapsed().as_secs_f64().max(1e-6);
                let replays = st.replays.load(Relaxed);
                println!(
                    "[ULB {:6.1}s] {:7.2}B ({:6.2}B/s) | cr:{} -> 0A:{} -> A01:{} -> elA:{} -> pair:{} -> CRT:{} | best_est={:.1}m best={:.2}m{}",
                    el, raw as f64 / 1e9, raw as f64 / el / 1e9,
                    st.cr.load(Relaxed), st.s0a.load(Relaxed), st.a01.load(Relaxed), st.ela.load(Relaxed), st.pairs.load(Relaxed), st.crt.load(Relaxed),
                    st.best_est.load(Relaxed) as f64 / 1e6, st.best_exact.load(Relaxed) as f64 / 1e6,
                    if replays > 0 { format!(" replays={}", replays) } else { String::new() }
                );
                last_print = Instant::now();
            }
            if done {
                break Ok(!ctrl.stop.load(Relaxed));
            }
        };
        // All work is done (or abandoned): release the HTTP server.
        ctrl.stop.store(true, Relaxed);
        if let Some(h) = http {
            let _ = h.join();
        }
        result
    });

    let final_phase = match &outcome {
        Ok(true) => SearchPhase::Completed,
        Ok(false) => SearchPhase::Stopped,
        Err(e) => SearchPhase::Error(e.clone()),
    };
    *lock(&ctrl.snapshot) = ulb_snapshot(&cfg, &st, &gpus, &shared, gui, t0, mush, final_phase, 0.0);
    outcome?;
    if !quiet {
        let el = t0.elapsed().as_secs_f64().max(1e-6);
        let raw = st.raw.load(Relaxed);
        println!(
            "[DRAINED {:6.2}s] {:.2}B seeds -> {:.2}B/s end-to-end | pairs:{} -> CRT:{} | best_est={:.1}m best_exact={:.3}m",
            el, raw as f64 / 1e9, raw as f64 / el / 1e9, st.pairs.load(Relaxed), st.crt.load(Relaxed),
            st.best_est.load(Relaxed) as f64 / 1e6, st.best_exact.load(Relaxed) as f64 / 1e6
        );
    }
    let finds = lock(&st.finds).clone();
    Ok(finds)
}
