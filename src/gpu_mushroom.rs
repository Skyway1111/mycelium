//! Mushroom Fields GPU engine (`hunt --biome mushroom_fields`, `verify`, `bench`).
//!
//! `filter_seeds_l2` (GOLDEN-stride bijection + packed 3-byte top-6-bit integer gate) ->
//! `init_01a` (bank-conflict-free transposed shared-memory Fisher-Yates) -> `scan_0a` (cyclic
//! Z-sweep + exact re-score) -> `filter_a01` (warp-per-hit Octave-0/1 count) on two ping-pong
//! slots with overflow split-and-replay; CPU workers finish A04/B04 + Mod-331 CRT + exact verify.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::sync_channel;
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use crate::cl::{self, Buffer, Context, Kernel, Program, Queue};
use crate::crt::{dedup_candidates, process_gpu_a_hits, CrtCandidate, SearchConfig, SeedScratch, StageCounters};
use crate::engine_control::lock;
use crate::kernels::KERNEL_0A;
use crate::noise::ExactClimate;
use crate::rng::{step_fork_state, HASH_OCTAVE, W_L2_0, W_L2_1, W_L2_2, XRSR_GOLDEN_RATIO, XRSR_SILVER_RATIO};
use crate::verifier::{verify_exact_island_with_climate, VerifiedIsland};

const MUSHROOM_CL: &str = include_str!("mushroom.cl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuHitA01 {
    pub seed: u64,
    pub packed_nx_nz: u32,
    pub score_0a: f32,
}

/// Computes packed 3-byte carry-widened top-6-bit integer gate constants for `filter_seeds_l2`.
/// Sound for ANY `q_max`: `top6(r) === (a + b + c + delta) mod 64` with `delta in {0, 1, 2}`.
fn compute_s0_packed_gate(q_max: f32, large: bool) -> (u32, u32, u32, u32, u32) {
    let base_idx = if large { 1usize } else { 3usize };
    let hs = [
        step_fork_state(HASH_OCTAVE[base_idx]),
        step_fork_state(HASH_OCTAVE[base_idx + 1]),
        step_fork_state(HASH_OCTAVE[base_idx + 2]),
    ];
    let ws = [W_L2_0, W_L2_1, W_L2_2];

    let mut hl33_pack = 0u32;
    let mut hh33_pack = 0u32;
    let mut hl50_pack = 0u32;
    let mut add_lo_pack = 0u32;
    let mut bias_pack = 0u32;

    for k in 0..3usize {
        let shift = (k * 8) as u32;
        hl33_pack |= (((hs[k].lo >> 33) & 63) as u32) << shift;
        hh33_pack |= (((hs[k].hi >> 33) & 63) as u32) << shift;
        hl50_pack |= (((hs[k].lo >> 50) & 63) as u32) << shift;

        let max_d = (q_max / ws[k]).sqrt();
        if max_d >= 0.48 {
            // Trivially pass this lane: add_lo = 0, width = 63 => bias = 64 (max 63+64 = 127 < 128)
            bias_pack |= 64u32 << shift;
        } else {
            let t_lo = ((0.5 - max_d) * 64.0).floor().max(0.0) as i32;
            let t_hi = ((0.5 + max_d) * 64.0).ceil().min(63.0) as i32;
            let lo = (t_lo - 2).rem_euclid(64) as u32;
            let width = ((t_hi - t_lo + 3) as u32).min(63);
            let add_lo = (64 - lo) & 63; // adding add_lo mod 64 == subtracting lo mod 64 with zero cross-lane borrow!
            let bias = 127 - width;      // off <= width iff off + bias < 128 iff bit 7 == 0
            add_lo_pack |= add_lo << shift;
            bias_pack |= bias << shift;
        }
    }

    (hl33_pack, hh33_pack, hl50_pack, add_lo_pack, bias_pack)
}

/// Context, program and the 0A kernel table for the first GPU: `(ctx, program, table, label)`.
fn build_gpu(cfg: &SearchConfig) -> cl::Result<(Context, Program, Buffer<f32>, String)> {
    let dev = cl::first_gpu()?;
    let ctx = Context::new(&dev)?;
    let opts = format!(
        "-DLARGE_BIOMES={} -DSURV_FALLBACK={} -cl-mad-enable -cl-fast-relaxed-math",
        cfg.large_biomes as u8,
        (cfg.q_max > 0.004) as u8
    );
    let prog = ctx.program(MUSHROOM_CL, &opts)?;
    let flat: Vec<f32> = KERNEL_0A.iter().flatten().flatten().flatten().copied().collect();
    let kern = ctx.buffer_from(&flat)?;
    Ok((ctx, prog, kern, dev.to_string()))
}

/// Capacities of one slot's survivor / hit buffers.
#[derive(Clone, Copy)]
struct Caps {
    crunchy: u32,
    hits_0a: u32,
    hits_a01: u32,
}

/// One ping-pong slot: queue, the four stage kernels and their buffers.
struct Slot {
    q: Queue,
    filter: Kernel,
    init: Kernel,
    scan: Kernel,
    a01: Kernel,
    seeds_len: Buffer<u32>,
    hits_0a_len: Buffer<u32>,
    hits_a01: Buffer<GpuHitA01>,
    hits_a01_len: Buffer<u32>,
    ovf: Buffer<u32>,
    _bufs: [Buffer<u8>; 4],
    h_hits: Vec<GpuHitA01>,
    caps: Caps,
    /// `(s0, raw count)` of the batch in flight.
    flight: (u64, u64),
}

impl Slot {
    fn new(ctx: &Context, prog: &Program, kern: &Buffer<f32>, cfg: &SearchConfig, caps: Caps) -> cl::Result<Self> {
        let seeds = ctx.buffer::<u8>(caps.crunchy as usize * 8)?;
        let (oct0a, oct1a) = (ctx.buffer::<u8>(caps.crunchy as usize * 272)?, ctx.buffer::<u8>(caps.crunchy as usize * 272)?);
        let hits_0a = ctx.buffer::<u8>(caps.hits_0a as usize * 12)?;
        let (seeds_len, hits_0a_len, hits_a01_len, ovf) = (ctx.buffer(1)?, ctx.buffer(1)?, ctx.buffer(1)?, ctx.buffer(4)?);
        let hits_a01 = ctx.buffer::<GpuHitA01>(caps.hits_a01 as usize)?;
        let base = if cfg.large_biomes { 1usize } else { 3 };
        let [h0, h1, h2] = [0, 1, 2].map(|k| step_fork_state(HASH_OCTAVE[base + k]));
        let (hl33, hh33, hl50, add_lo, bias) = compute_s0_packed_gate(cfg.q_max, cfg.large_biomes);
        let min_a01 = cfg.min_a01_cnt.saturating_sub(1);

        let filter = prog.kernel("filter_seeds_l2")?;
        filter.args(1, &[&cfg.q_max, &seeds, &seeds_len, &caps.crunchy, &h0.lo, &h0.hi, &h1.lo, &h1.hi, &h2.lo, &h2.hi, &hl33, &hh33, &hl50, &add_lo, &bias, &ovf])?;
        let init = prog.kernel("init_01a")?;
        init.args(0, &[&seeds, &seeds_len, &caps.crunchy, &oct0a, &oct1a])?;
        let scan = prog.kernel("scan_0a")?;
        scan.args(0, &[&seeds_len, &caps.crunchy, &oct0a, kern, &cfg.thresh_0a, &hits_0a, &hits_0a_len, &caps.hits_0a, &ovf])?;
        let a01 = prog.kernel("filter_a01")?;
        a01.args(0, &[&seeds, &hits_0a, &hits_0a_len, &caps.hits_0a, &oct0a, &oct1a, &min_a01, &hits_a01, &hits_a01_len, &caps.hits_a01, &ovf])?;
        Ok(Self {
            q: ctx.queue()?,
            filter,
            init,
            scan,
            a01,
            seeds_len,
            hits_0a_len,
            hits_a01,
            hits_a01_len,
            ovf,
            _bufs: [seeds, oct0a, oct1a, hits_0a],
            h_hits: vec![GpuHitA01::default(); caps.hits_a01 as usize],
            caps,
            flight: (0, 0),
        })
    }

    fn enqueue(&mut self, s0: u64, raw_count: u64) -> cl::Result<()> {
        let q = &self.q;
        for b in [&self.seeds_len, &self.hits_0a_len, &self.hits_a01_len, &self.ovf] {
            q.zero(b)?;
        }
        self.filter.arg(0, &s0)?;
        q.run(&self.filter, ((raw_count / 32) as usize).max(256), 256)?;
        q.run(&self.init, self.caps.crunchy as usize, 128)?;
        q.run(&self.scan, 2048 * 256, 256)?;
        q.run(&self.a01, 1024 * 256, 256)?;
        q.flush()?;
        self.flight = (s0, raw_count);
        Ok(())
    }

    /// Waits for the batch: `(crunchy, 0A hits, A01 hits, overflow flags)`.
    fn counts(&self) -> cl::Result<(u32, u32, u32, [u32; 4])> {
        let (mut cr, mut h0a, mut ha01, mut ovf) = ([0u32], [0u32], [0u32], [0u32; 4]);
        self.q.read_all(&mut [(&self.seeds_len, &mut cr), (&self.hits_0a_len, &mut h0a), (&self.ovf, &mut ovf), (&self.hits_a01_len, &mut ha01)])?;
        Ok((cr[0], h0a[0], ha01[0], ovf))
    }

    fn hits(&mut self, n: u32) -> cl::Result<&mut [GpuHitA01]> {
        let n = n.min(self.caps.hits_a01) as usize;
        self.q.read(&self.hits_a01, &mut self.h_hits[..n])?;
        Ok(&mut self.h_hits[..n])
    }
}

/// Runs specific seeds through the production kernels and returns each seed's GPU A01 peaks
/// `(nx, nz, score_0a)`, so `mycelium verify` proves end-to-end GPU recall.
pub fn verify_gpu_seeds(seeds: &[u64], cfg: &SearchConfig) -> Result<HashMap<u64, Vec<(u8, u8, f32)>>, String> {
    let (ctx, prog, kern, _) = build_gpu(cfg)?;
    let mut slot = Slot::new(&ctx, &prog, &kern, cfg, Caps { crunchy: 4096, hits_0a: 65536, hits_a01: 16384 })?;
    let mut results: HashMap<u64, Vec<(u8, u8, f32)>> = HashMap::new();
    for &target in seeds {
        slot.enqueue(target ^ XRSR_SILVER_RATIO, 256 * 32)?;
        let (n_cr, n_0a, n_a01, ovf) = slot.counts()?;
        if ovf[0] != 0 || ovf[1] != 0 || ovf[2] != 0 {
            return Err(format!("GPU overflow during verify: {:?}", ovf));
        }
        let peaks: Vec<(u8, u8, f32)> = slot
            .hits(n_a01)?
            .iter()
            .filter(|h| h.seed == target)
            .map(|h| ((h.packed_nx_nz >> 8) as u8, (h.packed_nx_nz & 255) as u8, h.score_0a))
            .collect();
        if peaks.is_empty() {
            eprintln!("[GPU-VERIFY-DIAG] seed={} large={} -> batch cr={} 0a={} a01={} matched=0", target as i64, cfg.large_biomes, n_cr, n_0a, n_a01);
        } else {
            results.entry(target).or_default().extend(peaks);
        }
    }
    Ok(results)
}

/// Dispatches sorted flat `GpuHitA01` hits into owned chunks respecting seed boundaries (zero HashMap allocations!).
fn dispatch_flat_hits(
    hits: &mut [GpuHitA01],
    cpu_threads: usize,
    tx: &std::sync::mpsc::SyncSender<Vec<GpuHitA01>>,
) {
    if hits.is_empty() {
        return;
    }
    hits.sort_unstable_by_key(|h| h.seed);
    let target_chunk = (hits.len() / cpu_threads.max(1)).max(16);
    let mut start = 0usize;
    while start < hits.len() {
        let mut end = (start + target_chunk).min(hits.len());
        // Keep all hits for the same seed together in one chunk
        let last_seed = hits[end - 1].seed;
        while end < hits.len() && hits[end].seed == last_seed {
            end += 1;
        }
        let _ = tx.send(hits[start..end].to_vec());
        start = end;
    }
}

/// Live GPU + CPU mushroom hunt from `start_seed` (until `max_seconds`).
pub fn run_gpu_hunt(cfg: SearchConfig, start_seed: u64, cpu_threads: usize, max_seconds: Option<f64>, output_path: Option<String>) -> Result<Vec<VerifiedIsland>, String> {
    let (ctx, prog, kern, label) = build_gpu(&cfg)?;
    // Wide q_max grows the 6-D pass volume as q_max^3: shrink batches to keep buffers in bounds.
    let shift_down = ((cfg.q_max / 0.0025).powi(3).max(1.0).log2().ceil().max(0.0) as u32).min(5);
    let batch: u64 = 1 << (28 - shift_down);
    let caps = Caps { crunchy: if cfg.q_max > 0.0035 { 1 << 17 } else { 1 << 16 }, hits_0a: 1 << 19, hits_a01: 1 << 15 };
    println!(
        "[GPU] Initialized {} + {} AVX-512 workers (double-buffered, batch=2^{} seeds, max_cr={})",
        label, cpu_threads, 28 - shift_down, caps.crunchy
    );
    let mut slots = [Slot::new(&ctx, &prog, &kern, &cfg, caps)?, Slot::new(&ctx, &prog, &kern, &cfg, caps)?];
    let out_file = match output_path {
        Some(p) => Some(Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&p).map_err(|e| format!("failed to open {}: {}", p, e))?)),
        None => None,
    };
    let finds = Mutex::new(Vec::<VerifiedIsland>::new());
    let (a04, b04, crt, best) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let (tx, rx) = sync_channel::<Vec<GpuHitA01>>(16);
    let rx = Mutex::new(rx);
    let t0 = Instant::now();

    let tot_raw = thread::scope(|s| -> Result<u64, String> {
        for _ in 0..cpu_threads {
            s.spawn(|| {
                let mut scratch = SeedScratch::new();
                let mut cands = Vec::<CrtCandidate>::with_capacity(32);
                let mut peaks = Vec::<(u8, u8, f32)>::with_capacity(16);
                loop {
                    let msg = lock(&rx).recv();
                    let Ok(hits) = msg else { break };
                    let mut c = StageCounters::default();
                    cands.clear();
                    for run in hits.chunk_by(|a, b| a.seed == b.seed) {
                        peaks.clear();
                        peaks.extend(run.iter().map(|h| ((h.packed_nx_nz >> 8) as u8, (h.packed_nx_nz & 255) as u8, h.score_0a)));
                        process_gpu_a_hits(run[0].seed, &peaks, &cfg, &mut scratch, &mut c, &mut cands);
                    }
                    dedup_candidates(&mut cands, cfg.large_biomes);
                    a04.fetch_add(c.passed_a04_seeds, Relaxed);
                    b04.fetch_add(c.passed_b04_seeds, Relaxed);
                    crt.fetch_add(cands.len() as u64, Relaxed);
                    let mut climate: Option<(u64, ExactClimate)> = None;
                    for cand in &cands {
                        if climate.as_ref().map_or(true, |c| c.0 != cand.seed) {
                            climate = Some((cand.seed, ExactClimate::from_seed(cand.seed, cfg.large_biomes)));
                        }
                        let Some((_, cl)) = climate.as_ref() else { continue };
                        let Some(isl) = verify_exact_island_with_climate(cand.seed, cl, cand.block_x, cand.block_z, cfg.large_biomes, cfg.min_report_area) else { continue };
                        if !cfg.unbounded && !isl.is_bounded {
                            continue;
                        }
                        best.fetch_max(isl.area_blocks, Relaxed);
                        if isl.area_blocks < cfg.min_report_area {
                            continue;
                        }
                        let tag = match (isl.large_biomes, isl.is_bounded) {
                            (false, true) => "SB ",
                            (false, false) => "USB",
                            (true, true) => "LB ",
                            (true, false) => "ULB",
                        };
                        println!(
                            "[HIT {}] seed={} pos=({}, {}) area={:.3}m ({} blocks^2) dims={}x{}",
                            tag, isl.seed, isl.centroid_x, isl.centroid_z, isl.area_blocks as f64 / 1e6, isl.area_blocks, isl.width_blocks, isl.height_blocks
                        );
                        if let Some(f) = &out_file {
                            if let Err(e) = writeln!(lock(f), "{} {} {} {} {}", tag.trim(), isl.seed, isl.centroid_x, isl.centroid_z, isl.area_blocks) {
                                eprintln!("[GPU] could not append hit {} to log: {}", isl.seed, e);
                            }
                        }
                        lock(&finds).push(isl);
                    }
                }
            });
        }

        let stride = batch.wrapping_mul(XRSR_GOLDEN_RATIO);
        let mut next_s = start_seed ^ XRSR_SILVER_RATIO;
        let mut replay: Vec<(u64, u64)> = Vec::new();
        let (mut last_print, mut tot_raw, mut tot_cr, mut tot_0a, mut tot_a01, mut replays) = (Instant::now(), 0u64, 0u64, 0u64, 0u64, 0u64);
        slots[0].enqueue(next_s, batch)?;
        next_s = next_s.wrapping_add(stride);
        let mut cur = 0usize;
        loop {
            let launching = max_seconds.map_or(true, |m| t0.elapsed().as_secs_f64() < m) || !replay.is_empty();
            if launching {
                let (s0, cnt) = replay.pop().unwrap_or_else(|| {
                    let s0 = next_s;
                    next_s = next_s.wrapping_add(stride);
                    (s0, batch)
                });
                slots[cur ^ 1].enqueue(s0, cnt)?;
            }
            let slot = &mut slots[cur];
            let (n_cr, n_0a, n_a01, ovf) = slot.counts()?;
            let global_ovf = (ovf[0] & 2) != 0 || (ovf[1] & 4) != 0 || ovf[2] != 0;
            let (s0, count) = slot.flight;
            if global_ovf && count >= 65536 {
                // Split and replay in two halves so no seed is silently lost.
                let half = count / 2;
                replay.push((s0.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO)), count - half));
                replay.push((s0, half));
                replays += 1;
                eprintln!("[OVERFLOW-REPLAY] flags={:?} (cr={}, 0a={}, a01={}) -> splitting {} into 2x{}", ovf, n_cr, n_0a, n_a01, count, half);
            } else {
                if (ovf[0] & 1) != 0 || (ovf[1] & 3) != 0 {
                    eprintln!("[WARN] local buffer saturation flags={:?} (consider lowering --q-max or batch)", ovf);
                }
                let hits = slot.hits(n_a01)?;
                tot_a01 += hits.len() as u64;
                dispatch_flat_hits(hits, cpu_threads, &tx);
                tot_raw += count;
                tot_cr += n_cr.min(caps.crunchy) as u64;
                tot_0a += n_0a.min(caps.hits_0a) as u64;
            }
            let el = t0.elapsed().as_secs_f64();
            if last_print.elapsed().as_secs_f64() >= 2.0 || !launching {
                println!(
                    "[GPU+CPU {:5.1}s] {:.2}B seeds ({:.2}B/s) | cr:{} -> 0A:{} -> A01:{} -> A04:{} -> B04:{} -> CRT:{} | best={:.2}m{}",
                    el, tot_raw as f64 / 1e9, tot_raw as f64 / el.max(1e-6) / 1e9, tot_cr, tot_0a, tot_a01,
                    a04.load(Relaxed), b04.load(Relaxed), crt.load(Relaxed), best.load(Relaxed) as f64 / 1e6,
                    if replays > 0 { format!(" replays={}", replays) } else { String::new() }
                );
                last_print = Instant::now();
            }
            if !launching {
                break;
            }
            cur ^= 1;
        }
        drop(tx);
        Ok(tot_raw)
    })?;
    // The scope joined the CPU workers, so the queue is fully drained here.
    let el = t0.elapsed().as_secs_f64().max(1e-6);
    println!(
        "[DRAINED {:5.2}s] {:.2}B seeds -> {:.2}B/s end-to-end | A04:{} -> B04:{} -> CRT:{} | best={:.2}m",
        el, tot_raw as f64 / 1e9, tot_raw as f64 / el / 1e9, a04.load(Relaxed), b04.load(Relaxed), crt.load(Relaxed), best.load(Relaxed) as f64 / 1e6
    );
    Ok(finds.into_inner().unwrap_or_else(|e| e.into_inner()))
}
