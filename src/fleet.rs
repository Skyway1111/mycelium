//! Multi-GPU fleet (`mycelium fleet` and the GUI): every selected Overworld biome on every GPU.
//!
//! GPU threads pull batches from per-channel interval cursors (no duplicate work across GPUs),
//! rotate channels by WR-progress priority and hand collisions to a CPU pool that ratchets exact
//! MC-Measure verifications. A batch's seed range is recorded as covered only once all of its
//! candidates are verified. One [`LiveSearchSnapshot`] feeds the GUI, the HTTP dashboard and the
//! terminal leaderboard.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Relaxed, SeqCst}};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Barrier, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::biomes::{GateMode, NoiseKind, ALL_BIOMES};
use crate::cl::{self, Context, Device};
use crate::connectivity::Scout;
use crate::engine_control::{
    lock, total_covered_seeds, BiomeRule, ChannelIntervalCursor, ChannelTuning, LiveBiomeRow, LiveChannelInfo,
    LiveFindEvent, LiveGpuInfo, LiveSearchSnapshot, SearchControl, SearchPhase, SearchScope,
};
use crate::gpu_crt::{
    build_dual_channels, compile_channel, origin_turbo_gates, score_crt_collision, stage0_pass_rate,
    ChannelConsts, CoarseGrid, DualChannelKind, DualChannelSpec, GpuCrtColl, GpuLatticeHit, Job, Pass,
    Slot, MAX_CRUNCHY, MAX_OUT,
};
use crate::mc_verify::{init_mc_lut, measure_exact, ExactBiomeHit, DIM_OVERWORLD};
use crate::rng::{mix64, XRSR_GOLDEN_RATIO, XRSR_SILVER_RATIO};
use crate::web_ui::{snapshot_json, spawn_http_server};

#[derive(Clone)]
pub struct FleetConfig {
    pub gpu_filter: Option<Vec<usize>>,
    pub focus_biomes: Option<Vec<String>>,
    pub large_biomes: bool,
    pub unbounded: bool,
    pub scope: SearchScope,
    pub biome_rules: HashMap<String, BiomeRule>,
    pub channel_overrides: HashMap<String, ChannelTuning>,
    pub start_seed: u64,
    pub part_offset: usize,
    pub cpu_threads: usize,
    pub slice_secs: f64,
    pub refresh_secs: f64,
    pub max_seconds: Option<f64>,
    pub out_path: String,
    pub plain: bool,
    pub http_bind: Option<String>,
    pub hourly_rate: f64,
    pub control: Option<Arc<SearchControl>>,
}

/// Seeds per channel per `--part-offset` partition: channel offsets stay below this, so
/// partitions `p * 2^56` never overlap.
const PARTITION_SEEDS: u64 = 1 << 56;

pub fn list_opencl_gpus() -> Result<Vec<(usize, String, u32)>, String> {
    Ok(cl::select_gpus(None)?.into_iter().map(|g| (g.index, g.name, g.cus)).collect())
}

/// `(channel name, biome count)` of the channels `run_fleet` would execute.
pub fn preview_fleet_channels(focus: Option<&[String]>, large: bool, scope: SearchScope) -> Vec<(String, usize)> {
    plan_channels(focus, large, scope, &HashMap::new())
        .0
        .iter()
        .map(|(s, _)| (s.name.to_string(), s.all_indices().len()))
        .collect()
}

/// Calibrated default GPU channel gate parameters (single source of truth for engine & GUI).
pub fn default_channel_tuning(channel_name: &str, large: bool) -> ChannelTuning {
    match channel_name {
        "ORIG_TURBO" => ChannelTuning {
            q_max: Some(if large { 0.00045 } else { 0.00032 }),
            q_w0: Some(0.75),
            q_w1: Some(0.25),
            hi_cut: Some(0.90),
            ..Default::default()
        },
        "ORIG_EXACT" => ChannelTuning { hi_cut: Some(0.86), ..Default::default() },
        _ => build_dual_channels(None, large)
            .into_iter()
            .find(|c| c.name == channel_name)
            .map_or_else(ChannelTuning::default, |ch| {
                let crt = ch.kind != DualChannelKind::Lattice;
                ChannelTuning {
                    q_max: crt.then_some(ch.q_max),
                    q_w0: crt.then_some(ch.q_w0),
                    q_w1: crt.then_some(ch.q_w1),
                    hi_cut: Some(ch.hi_cut),
                    lo_cut: Some(ch.lo_cut),
                    sum_min: crt.then_some(ch.sum_min),
                    ab01_min: crt.then_some(ch.ab01_min),
                    top_k: crt.then_some(ch.top_k),
                }
            }),
    }
}

/// Primary GPU channel driving a given Overworld biome slug in the given `SearchScope`.
pub fn primary_channel_for_biome(slug: &str, scope: SearchScope) -> &'static str {
    match scope {
        SearchScope::OriginOnlyTurbo => "ORIG_TURBO",
        SearchScope::OriginOnlyExact => "ORIG_EXACT",
        _ => build_dual_channels(None, false)
            .iter()
            .find(|ch| ch.kind != DualChannelKind::Lattice && (ch.pos_biomes.iter().chain(&ch.neg_biomes)).any(|b| b.slug == slug))
            .map_or("LATTICE", |ch| ch.name),
    }
}

fn apply_channel_tuning(spec: &mut DualChannelSpec, t: &ChannelTuning) {
    let set = |dst: &mut f32, v: Option<f32>, allow_zero: bool| {
        if let Some(v) = v.filter(|v| v.is_finite() && (*v > 0.0 || (allow_zero && *v == 0.0))) {
            *dst = v;
        }
    };
    set(&mut spec.q_max, t.q_max, false);
    set(&mut spec.q_w0, t.q_w0, true);
    set(&mut spec.q_w1, t.q_w1, true);
    set(&mut spec.hi_cut, t.hi_cut, false);
    set(&mut spec.lo_cut, t.lo_cut, true);
    set(&mut spec.sum_min, t.sum_min, true);
    set(&mut spec.ab01_min, t.ab01_min, true);
    if let Some(tk) = t.top_k {
        spec.top_k = tk.clamp(6, 96);
    }
}

/// Fixed per-kind channel salts (GUI) so interval bookkeeping survives channel-list changes.
fn canonical_salt_index(kind: DualChannelKind) -> u64 {
    use DualChannelKind::*;
    match kind {
        AllExt => 1,
        WFlat => 2,
        Lattice => 3,
        CExt => 4,
        TExt => 5,
        EExt => 6,
        HExt => 7,
        WExt => 8,
        OriginTurbo => 9,
        OriginExact => 10,
    }
}

/// `ORIG_TURBO` sub-channel bit: 0 C, 1 T, 2 E, 3 H extreme, 4 T flat (mid-band), 5 W extreme, 6 W flat.
fn origin_turbo_bit(spec: &crate::biomes::BiomeSpec) -> u32 {
    if spec.river() {
        1 << 6
    } else if spec.primary == NoiseKind::Weirdness {
        1 << 5
    } else if spec.mode == GateMode::MidBandFlat {
        1 << 4
    } else {
        match spec.primary {
            NoiseKind::Continentalness => 1 << 0,
            NoiseKind::Temperature => 1 << 1,
            NoiseKind::Erosion => 1 << 2,
            NoiseKind::Humidity => 1 << 3,
            NoiseKind::Weirdness => 1 << 5,
        }
    }
}

/// Raw seeds per batch. Sizes every Stage-0 gated channel (`C/T/E/H/W_EXT`, `W_FLAT`, `ALL_EXT`,
/// `ORIG_TURBO`) from its true correlation-exact Stage-0 pass rate (`stage0_pass_rate`, accurate
/// to ~2-3% across 0.1x-50x Xoroshiro hash correlations) so survivors stay ~2.7x under
/// `MAX_CRUNCHY` without starving the GPU. Any unexpected `MAX_OUT` overflow also shrinks the
/// channel's live batch atomically in `harvest`.
fn batch_raw_for_channel(
    spec: &DualChannelSpec,
    subs: &[DualChannelSpec],
    large: bool,
    overrides: &HashMap<String, ChannelTuning>,
) -> u64 {
    let target_from_crt = |s: &DualChannelSpec| -> f64 {
        let mut target = MAX_CRUNCHY as f64 * 0.375; // 49,152 (~2.7x below MAX_CRUNCHY = 131,072)
        if s.ab01_min < 0.25 {
            let signs = if s.only_pos || s.only_neg { 1.0 } else { 2.0 };
            let max_per_seed = (s.top_k as f64 * signs).max(6.0);
            target = target.min((MAX_OUT as f64 * 0.5 / max_per_seed).max(256.0));
        }
        target
    };
    let raw_for = |target_crunchy: f64, p_pass: f64| -> u64 {
        let raw = ((target_crunchy / p_pass.max(1e-9)) as u64).clamp(1 << 17, 1 << 28);
        (raw & !0xFFFF).max(1 << 17)
    };
    match spec.kind {
        DualChannelKind::Lattice | DualChannelKind::OriginExact => 1 << 22,
        DualChannelKind::AllExt => subs
            .iter()
            .map(|s| {
                let p = stage0_pass_rate(s.gate_noise, s.flat_w, s.q_max, (s.q_w0, s.q_w1), large);
                raw_for(target_from_crt(s), p)
            })
            .min()
            .unwrap_or(1 << 28),
        DualChannelKind::OriginTurbo => {
            let active = spec.pos_indices.iter().fold(0u32, |m, &bi| m | origin_turbo_bit(&ALL_BIOMES[bi]));
            let gates = origin_turbo_gates(large, overrides);
            let max_p = gates
                .iter()
                .enumerate()
                .filter(|&(c, _)| active == 0 || (active & (1 << c)) != 0)
                .map(|(_, &(nk, flat, q))| stage0_pass_rate(nk, flat, q, (0.75, 0.25), large))
                .fold(0.0f64, f64::max);
            let target = (MAX_CRUNCHY as f64 * 0.375).min(MAX_OUT as f64 * 0.75);
            raw_for(target, max_p)
        }
        _ => {
            let p = stage0_pass_rate(spec.gate_noise, spec.flat_w, spec.q_max, (spec.q_w0, spec.q_w1), large);
            raw_for(target_from_crt(spec), p)
        }
    }
}

type Plan = Vec<(DualChannelSpec, Vec<DualChannelSpec>)>;

/// The channels to execute (`(spec, fused sub-specs)`) and the sorted active biome indices.
fn plan_channels(focus: Option<&[String]>, large: bool, scope: SearchScope, overrides: &HashMap<String, ChannelTuning>) -> (Plan, Vec<usize>) {
    let mut raw = build_dual_channels(focus, large);
    for ch in &mut raw {
        if let Some(t) = overrides.get(ch.name) {
            apply_channel_tuning(ch, t);
        }
    }
    let mut active: Vec<usize> = raw.iter().flat_map(|c| c.all_indices()).collect();
    active.sort_unstable();
    active.dedup();
    if raw.is_empty() {
        return (Vec::new(), active);
    }

    if scope.is_origin_only() {
        let single = (active.len() == 1).then(|| ALL_BIOMES[active[0]].slug);
        let sniper = single.map(crate::sniper::biome_climate);
        // SNIPER_LAT scores live in [0.9, 2.5+] vs [0.86, 1.50] for 56-biome mode.
        let (kind, name, hi_cut) = match scope {
            SearchScope::OriginOnlyTurbo => (DualChannelKind::OriginTurbo, "ORIG_TURBO", if single.is_some() { 1.35 } else { 0.90 }),
            _ => (
                DualChannelKind::OriginExact,
                "ORIG_EXACT",
                single.map_or(0.86, |slug| {
                    crate::sniper::sniper_profile(slug, large).filter(|p| p.channel == "ORIG_EXACT").map_or(1.45, |p| p.hi_cut)
                }),
            ),
        };
        let mut spec = DualChannelSpec::synthetic(kind, name, active.clone(), hi_cut, sniper);
        if let Some(t) = overrides.get(name) {
            apply_channel_tuning(&mut spec, t);
        }
        return (vec![(spec, Vec::new())], active);
    }

    // Single-biome sniper: with an explicit channel override, drop the unrelated channels
    // (e.g. LATTICE) so all GPU time stays on the tuned channel.
    if active.len() == 1 {
        let tuned: Vec<&str> = raw.iter().filter(|c| c.kind != DualChannelKind::Lattice && overrides.contains_key(c.name)).map(|c| c.name).collect();
        if !tuned.is_empty() {
            raw.retain(|c| tuned.contains(&c.name));
        } else if overrides.contains_key("LATTICE") {
            raw.retain(|c| c.kind == DualChannelKind::Lattice);
        }
    }

    // With all 5 extreme channels present, fuse their Stage-0 into one ALL_EXT pass sharing
    // mix64 + the root Xoroshiro.
    use DualChannelKind::*;
    let ext = [CExt, TExt, EExt, HExt, WExt];
    let mut plan = Vec::new();
    if ext.iter().all(|k| raw.iter().any(|c| c.kind == *k)) {
        let subs: Vec<DualChannelSpec> = ext
            .iter()
            .filter_map(|k| raw.iter().position(|c| c.kind == *k).map(|p| raw.remove(p)))
            .collect();
        let mut union: Vec<usize> = subs.iter().flat_map(|s| s.all_indices()).collect();
        union.sort_unstable();
        union.dedup();
        let mut all = DualChannelSpec::synthetic(AllExt, "ALL_EXT", union, 0.0, None);
        all.only_pos = false;
        plan.push((all, subs));
    }
    plan.extend(raw.into_iter().map(|c| (c, Vec::new())));
    (plan, active)
}

struct ChannelRuntime {
    spec: DualChannelSpec,
    subs: Vec<DualChannelSpec>,
    biomes_count: usize,
    base_s0: u64,
    batch: AtomicU64,
    cursor: ChannelIntervalCursor,
    raw: AtomicU64,
    gpu_millis: AtomicU64,
    active_gpus: AtomicUsize,
}

struct GpuTelemetry {
    name: String,
    cus: u32,
    raw: AtomicU64,
    active_channel: AtomicUsize,
    replays: AtomicU64,
}

#[derive(Clone)]
struct LeaderEntry {
    hit: ExactBiomeHit,
    found_at_secs: f64,
    is_wr: bool,
}

/// Exact-verification ratchet and leaderboard of one record category (world or `(0,0)`).
struct Board {
    best: Vec<AtomicU64>,
    claimed: Vec<AtomicU64>,
    in_flight: Vec<AtomicU64>,
    leaders: Mutex<Vec<Option<LeaderEntry>>>,
}

impl Board {
    fn new() -> Self {
        let n = ALL_BIOMES.len();
        let zeros = || (0..n).map(|_| AtomicU64::new(0)).collect();
        Self { best: zeros(), claimed: zeros(), in_flight: zeros(), leaders: Mutex::new(vec![None; n]) }
    }
}

/// A GPU batch whose candidates are still queued; its range is recorded as covered when the
/// last chunk is verified (a Stop in between leaves it unsearched for the next session).
struct Pending {
    ch: usize,
    offset: u64,
    count: u64,
    left: AtomicUsize,
}

impl Pending {
    fn finish(&self, f: &Fleet) {
        if self.left.fetch_sub(1, AcqRel) == 1 {
            f.channels[self.ch].cursor.record_completed(self.offset, self.count);
        }
    }
}

enum Work {
    Crt { ch: usize, sub: Option<usize>, colls: Vec<GpuCrtColl> },
    Lattice { hits: Vec<GpuLatticeHit> },
}

impl Work {
    fn len(&self) -> usize {
        match self {
            Work::Crt { colls, .. } => colls.len(),
            Work::Lattice { hits } => hits.len(),
        }
    }
}

struct CpuWork {
    pending: Arc<Pending>,
    work: Work,
}

/// State shared by the GPU drivers, the CPU verify pool and the monitor.
struct Fleet {
    large: bool,
    bounded: bool,
    scope: SearchScope,
    channels: Vec<ChannelRuntime>,
    rules: Vec<BiomeRule>,
    active: Vec<usize>,
    gpus: Vec<GpuTelemetry>,
    world: Board,
    origin: Board,
    events: Mutex<Vec<LiveFindEvent>>,
    out_path: String,
    out_lock: Mutex<()>,
    ctrl: Arc<SearchControl>,
    crt_total: AtomicU64,
    verified_total: AtomicU64,
    cpu_dropped: AtomicU64,
    gpus_finished: AtomicUsize,
    cpu_live: AtomicUsize,
    errors: Mutex<Vec<String>>,
    start: OnceLock<Instant>,
    /// Seconds into the run when the last GPU finished (rates exclude the CPU drain after it).
    gpu_secs: OnceLock<f64>,
}

impl Fleet {
    fn stopped(&self) -> bool {
        self.ctrl.stop.load(Relaxed)
    }

    fn paused(&self) -> bool {
        self.ctrl.pause.load(Relaxed)
    }

    fn now_s(&self) -> f64 {
        self.start.get().map_or(0.0, |t| t.elapsed().as_secs_f64())
    }

    fn board(&self, origin: bool) -> &Board {
        if origin { &self.origin } else { &self.world }
    }

    /// Whether biome `bidx` already beat its WR / `min_area` target (and isn't kept hunting).
    fn wr_done(&self, bidx: usize, origin: bool) -> bool {
        let rule = &self.rules[bidx];
        if rule.keep_hunting_past_wr {
            return false;
        }
        let wr = ALL_BIOMES[bidx].wr_target(self.large, origin);
        self.board(origin).best[bidx].load(Relaxed) > rule.min_area.map_or(wr, |m| m.max(wr))
    }

    /// `(WRs broken, unbeaten biomes at >= 85% of WR)` over the Overworld.
    fn wr_progress(&self) -> (usize, usize) {
        let (mut broken, mut hot) = (0, 0);
        for (bidx, spec) in ALL_BIOMES.iter().enumerate().filter(|(_, b)| b.dim == DIM_OVERWORLD) {
            if self.wr_done(bidx, false) {
                broken += 1;
            } else if self.world.best[bidx].load(Relaxed) as f64 * 100.0 / spec.wr_target(self.large, false).max(1) as f64 >= 85.0 {
                hot += 1;
            }
        }
        (broken, hot)
    }

    /// Scheduling weight from a channel's unbeaten biomes. In the endgame (>= 32 WRs broken and
    /// >= 6 unbeaten at 85%+) GPUs lock onto the 85%+ channels.
    fn priority(&self, ch: &ChannelRuntime) -> u64 {
        let is_lat = ch.spec.kind == DualChannelKind::Lattice;
        let (broken, hot) = self.wr_progress();
        let sniper = broken >= 32 && hot >= 6;
        let (mut w, mut any_unb, mut any_orig_unb) = (0u64, false, false);
        for bidx in ch.spec.all_indices() {
            let spec = &ALL_BIOMES[bidx];
            any_orig_unb |= is_lat && !self.wr_done(bidx, true);
            if self.wr_done(bidx, false) {
                continue;
            }
            any_unb = true;
            if is_lat && !is_lattice_primary(spec.slug) {
                continue;
            }
            let pct = self.world.best[bidx].load(Relaxed) as f64 * 100.0 / spec.wr_target(self.large, false).max(1) as f64;
            let base = match (sniper, pct) {
                (true, p) if p >= 90.0 => 20,
                (true, p) if p >= 85.0 => 10,
                (true, _) => 0,
                (false, p) if p >= 90.0 => 18,
                (false, p) if p >= 80.0 => 10,
                (false, p) if p >= 70.0 => 5,
                (false, p) if p >= 55.0 => 2,
                _ => 1,
            };
            w += base * self.rules[bidx].eff_priority();
        }
        if is_lat && any_orig_unb {
            // Keep GPU_ORIG hunting (0,0) records even when the mid-band biomes are done.
            return w.max(6);
        }
        if is_lat && w == 0 && any_unb && !sniper {
            return 2;
        }
        w
    }

    /// Next channel for GPU `gi`: fewest active GPUs, then least priority-weighted GPU time.
    fn pick_channel(&self, prev: Option<usize>, gi: usize) -> Option<usize> {
        let n = self.channels.len();
        let avail: Vec<bool> = self.channels.iter().map(|c| !c.cursor.is_exhausted()).collect();
        let n_avail = avail.iter().filter(|&&a| a).count();
        if n_avail == 0 {
            return None;
        }
        if n == 1 {
            return Some(0);
        }
        let weights: Vec<u64> = (0..n).map(|i| if avail[i] { self.priority(&self.channels[i]) } else { 0 }).collect();
        let any_unbeaten = weights.iter().any(|&w| w > 0);
        let eligible = |i: usize| avail[i] && (!any_unbeaten || weights[i] > 0);
        (0..n)
            .filter(|&i| eligible(i))
            .filter(|&i| !(prev == Some(i) && n_avail > 1 && (0..n).any(|j| j != i && eligible(j))))
            .min_by_key(|&i| {
                let c = &self.channels[i];
                let eff_millis = c.gpu_millis.load(Relaxed) * 100 / weights[i].max(1);
                (c.active_gpus.load(Relaxed), eff_millis, (i + n - gi % n) % n)
            })
            .or_else(|| (0..n).find(|&i| avail[i]))
    }

    /// Ratchets one coarse candidate into an exact MC-Measure flood fill when it can still beat
    /// the biome's best (`refine`: coarse grid to re-measure borderline candidates at).
    fn verify(&self, bidx: usize, seed: u64, mut x: i32, mut z: i32, mut coarse: u64, y: i32, origin: bool, refine: Option<CoarseGrid>) {
        if self.stopped() {
            return;
        }
        let spec = &ALL_BIOMES[bidx];
        let rule = &self.rules[bidx];
        let b = self.board(origin);
        let min_req = rule.min_area.unwrap_or(0);
        let cur_best = b.best[bidx].load(Relaxed);
        let wr = spec.wr_target(self.large, origin);
        if !rule.keep_hunting_past_wr && cur_best > wr.max(min_req) {
            return;
        }
        // LB mega-biome exact fills take 20-90 s (coarse ~2 ms): floor exact verification at ~30%
        // WR (0.45 x 0.65) and run one mega verify at a time unless it's a >= 90% WR contender.
        let mega = self.large && wr >= 200_000_000;
        let mega_floor = if self.large && wr >= 300_000_000 { (wr as f64 * 0.45) as u64 } else { 0 };
        let ratio = rule
            .coarse_ratio
            .filter(|r| r.is_finite())
            .map_or(if spec.river() { 0.45 } else if self.large { 0.75 } else { 0.62 }, |r| r.clamp(0.10, 1.00) as f64);
        let thresh = (cur_best.max(min_req).max(mega_floor) as f64 * ratio) as u64;
        if coarse < thresh {
            // A coarse grid can split an island at narrow necks (ratios down to ~0.54 observed),
            // so re-measure borderline candidates at half the step before rejecting them.
            let Some(g) = refine.filter(|_| coarse * 2 >= thresh) else { return };
            let (c2, x2, z2) = g.refine(seed, self.large, spec.id, y, x, z);
            if c2 < thresh {
                return;
            }
            (coarse, x, z) = (c2, x2, z2);
        }
        let claimed = b.claimed[bidx].load(Relaxed);
        if cur_best == 0 && claimed > 0 && coarse <= (claimed as f64 * 0.90) as u64 {
            return;
        }
        // Contenders always verify; others skip when a much larger candidate is mid-flood-fill.
        let contender = wr > 0 && coarse >= (wr as f64 * 0.90) as u64;
        let in_flight = &b.in_flight[bidx];
        if !contender {
            if mega {
                if in_flight.compare_exchange(0, coarse, AcqRel, Relaxed).is_err() {
                    return;
                }
            } else {
                let infl = in_flight.load(Relaxed);
                if infl > 0 && coarse <= (infl as f64 * 0.92) as u64 {
                    return;
                }
                in_flight.fetch_max(coarse, Relaxed);
            }
        }
        let (vx, vz) = if origin { (0, 0) } else { (x, z) };
        let max_cells = if self.large { 200_000_000 } else { 20_000_000 };
        let eff_y = rule.sample_y.unwrap_or(y);
        let exact = measure_exact(seed, self.large, DIM_OVERWORLD, spec.id, eff_y, vx, vz, max_cells, origin || self.bounded, Some(&self.ctrl.stop));
        if !contender {
            let _ = in_flight.compare_exchange(coarse, 0, Relaxed, Relaxed);
        }
        let Some(exact) = exact else { return };
        b.claimed[bidx].fetch_max(coarse, Relaxed);
        self.verified_total.fetch_add(1, Relaxed);
        if exact.area_blocks < min_req {
            return;
        }
        self.record(origin, bidx, &exact, y, true);
        // A giant (0,0) biome is also a valid +/-30M Overall candidate.
        if origin {
            self.record(false, bidx, &exact, y, false);
        }
    }

    /// Records a verified exact hit if it beats the board's best: leaderboard, event, durable log.
    fn record(&self, origin: bool, bidx: usize, exact: &ExactBiomeHit, y: i32, event: bool) {
        let spec = &ALL_BIOMES[bidx];
        let area = exact.area_blocks;
        let b = self.board(origin);
        if area <= b.best[bidx].fetch_max(area, SeqCst) {
            return;
        }
        let wr = spec.wr_target(self.large, origin);
        let is_wr = area > wr;
        let t = self.now_s();
        let pct = 100.0 * area as f64 / wr.max(1) as f64;
        {
            let mut l = lock(&b.leaders);
            if l[bidx].as_ref().map_or(true, |o| area > o.hit.area_blocks) {
                l[bidx] = Some(LeaderEntry { hit: exact.clone(), found_at_secs: t, is_wr });
            }
        }
        if event {
            let mut evs = lock(&self.events);
            evs.insert(0, LiveFindEvent {
                name: if origin { format!("[0,0] {}", spec.name) } else { spec.name.to_string() },
                area,
                pct,
                seed: exact.seed as i64,
                x: exact.block_x,
                z: exact.block_z,
                y: exact.sample_y,
                t,
                is_wr,
            });
            evs.truncate(80);
        }
        let tag = match (origin, is_wr) {
            (true, true) => "NEW_ORIG_WR",
            (true, false) => "NEW_ORIG_BEST",
            (false, true) => "NEW_WR",
            (false, false) => "NEW_BEST",
        };
        let line = format!(
            "{} biome={} lb={} origin={} y={} seed={} x={} z={} area={} cells={} dims={}x{} wr={} pct={:.2}% t={:.1}s",
            tag, spec.slug, self.large, origin, y, exact.seed as i64, exact.block_x, exact.block_z,
            area, area / 16, exact.width_blocks, exact.height_blocks, wr, pct, t,
        );
        let _g = lock(&self.out_lock);
        let res = std::fs::OpenOptions::new().create(true).append(true).open(&self.out_path).and_then(|mut f| writeln!(f, "{}", line));
        if let Err(e) = res {
            eprintln!("[FLEET] could not append to {}: {} | {}", self.out_path, e, line);
        }
    }

    /// Restores leaders and ratchets from a previous run's durable log: `(world, origin)` restored.
    fn restore(&self, path: &str) -> (usize, usize) {
        let Ok(content) = std::fs::read_to_string(path) else { return (0, 0) };
        let mut restored = (0, 0);
        for f in content.lines().filter_map(parse_log_line).filter(|f| f.large == self.large) {
            let b = self.board(f.origin);
            let prev = b.best[f.bidx].fetch_max(f.area, Relaxed);
            if f.area <= prev {
                continue;
            }
            if prev == 0 {
                if f.origin { restored.1 += 1 } else { restored.0 += 1 }
            }
            let (x, z) = if f.origin { (0, 0) } else { (f.x, f.z) };
            lock(&b.leaders)[f.bidx] = Some(LeaderEntry {
                hit: ExactBiomeHit { seed: f.seed as u64, sample_y: f.y, block_x: x, block_z: z, area_blocks: f.area, width_blocks: 0, height_blocks: 0 },
                found_at_secs: 0.0,
                is_wr: f.area > ALL_BIOMES[f.bidx].wr_target(self.large, f.origin),
            });
        }
        restored
    }

    fn snapshot(&self, phase: SearchPhase, inst_bps: f64) -> LiveSearchSnapshot {
        let elapsed = self.now_s();
        let secs = self.gpu_secs.get().copied().unwrap_or(elapsed).max(1e-6);
        let tot_raw: u64 = self.gpus.iter().map(|g| g.raw.load(Relaxed)).sum();
        let world = lock(&self.world.leaders).clone();
        let orig = lock(&self.origin.leaders).clone();
        let biomes: Vec<LiveBiomeRow> = self
            .active
            .iter()
            .map(|&bidx| {
                let spec = &ALL_BIOMES[bidx];
                let (wr, wr_orig) = (spec.wr_target(self.large, false), spec.wr_target(self.large, true));
                let pct = |area: u64, wr: u64| 100.0 * area as f64 / wr.max(1) as f64;
                let o = orig[bidx].as_ref();
                let w = world[bidx].as_ref();
                LiveBiomeRow {
                    slug: spec.slug.to_string(),
                    name: spec.name.to_string(),
                    y: w.map_or(self.rules[bidx].sample_y.unwrap_or(spec.sample_y), |l| l.hit.sample_y),
                    area: w.map_or(0, |l| l.hit.area_blocks),
                    wr,
                    pct: w.map_or(0.0, |l| pct(l.hit.area_blocks, wr)),
                    seed: w.map_or(0, |l| l.hit.seed as i64),
                    x: w.map_or(0, |l| l.hit.block_x),
                    z: w.map_or(0, |l| l.hit.block_z),
                    width: w.map_or(0, |l| l.hit.width_blocks),
                    height: w.map_or(0, |l| l.hit.height_blocks),
                    found_at_secs: w.map_or(0.0, |l| l.found_at_secs),
                    is_wr: w.map_or(false, |l| l.is_wr),
                    wr_orig,
                    orig_y: o.map_or(spec.record_y(self.large, true), |l| l.hit.sample_y),
                    orig_area: o.map_or(0, |l| l.hit.area_blocks),
                    orig_pct: o.map_or(0.0, |l| pct(l.hit.area_blocks, wr_orig)),
                    orig_seed: o.map_or(0, |l| l.hit.seed as i64),
                    orig_found_at_secs: o.map_or(0.0, |l| l.found_at_secs),
                    orig_is_wr: o.map_or(false, |l| l.is_wr),
                    min_area_rule: self.rules[bidx].min_area,
                }
            })
            .collect();
        let gpus = self
            .gpus
            .iter()
            .enumerate()
            .map(|(id, g)| {
                let raw = g.raw.load(Relaxed);
                LiveGpuInfo {
                    id,
                    name: g.name.clone(),
                    cus: g.cus,
                    bps: raw as f64 / secs / 1e9,
                    raw_seeds: raw,
                    active_channel: self.channels.get(g.active_channel.load(Relaxed)).map_or("-", |c| c.spec.name).to_string(),
                    replays: g.replays.load(Relaxed),
                }
            })
            .collect();
        let channels: Vec<LiveChannelInfo> = self
            .channels
            .iter()
            .map(|c| LiveChannelInfo {
                name: c.spec.name.to_string(),
                raw_seeds: c.raw.load(Relaxed),
                active_gpus: c.active_gpus.load(Relaxed),
                biomes_count: c.biomes_count,
                cursor_offset: c.cursor.current_offset(),
                target_seeds: c.cursor.target_total(),
                exhausted: c.cursor.is_exhausted(),
                covered_intervals: c.cursor.covered_intervals(),
            })
            .collect();
        let status_message = match &phase {
            SearchPhase::Running => format!(
                "Hunting {} biome(s) across {} channel(s) on {} GPU(s)",
                self.active.len(),
                self.channels.len(),
                self.gpus.len()
            ),
            SearchPhase::Paused => "Paused — OpenCL kernels kept warm for instant resume".to_string(),
            SearchPhase::Stopping => "Finishing queued CPU verifications...".to_string(),
            SearchPhase::Completed => "Requested seed range completed".to_string(),
            SearchPhase::Stopped => "Stopped cleanly — searched intervals saved".to_string(),
            SearchPhase::Error(e) => e.clone(),
            _ => "Working...".to_string(),
        };
        LiveSearchSnapshot {
            phase,
            status_message,
            elapsed_secs: elapsed,
            large_biomes: self.large,
            unbounded: !self.bounded,
            scope: self.scope,
            tot_raw,
            covered_seeds: channels.iter().map(|c| total_covered_seeds(&c.covered_intervals)).sum(),
            target_total_seeds: self.ctrl.finite_range.then(|| channels.iter().filter_map(|c| c.target_seeds).fold(0u64, u64::saturating_add)),
            agg_bps: tot_raw as f64 / secs / 1e9,
            inst_bps,
            populated: self.active.iter().filter(|&&i| world[i].is_some()).count(),
            total_biomes: self.active.len(),
            wr_broken: self.active.iter().filter(|&&i| world[i].as_ref().map_or(false, |l| l.is_wr)).count(),
            orig_populated: self.active.iter().filter(|&&i| orig[i].is_some()).count(),
            orig_wr_broken: self.active.iter().filter(|&&i| orig[i].as_ref().map_or(false, |l| l.is_wr)).count(),
            crt_total: self.crt_total.load(Relaxed),
            verified_total: self.verified_total.load(Relaxed),
            cpu_dropped: self.cpu_dropped.load(Relaxed),
            gpus,
            channels,
            biomes,
            events: lock(&self.events).clone(),
        }
    }

    fn publish(&self, phase: SearchPhase, inst_bps: f64) {
        let s = self.snapshot(phase, inst_bps);
        *lock(&self.ctrl.snapshot) = s;
    }
}

/// One `NEW_{BEST,WR,ORIG_BEST,ORIG_WR}` line of the fleet's durable log.
pub struct LoggedFind {
    pub origin: bool,
    pub bidx: usize,
    pub large: bool,
    pub y: i32,
    pub seed: i64,
    pub x: i64,
    pub z: i64,
    pub area: u64,
    pub width: i64,
    pub height: i64,
    pub t: f64,
}

/// Parses a durable-log line written by `Fleet::record` (None for other lines or zero areas).
pub fn parse_log_line(line: &str) -> Option<LoggedFind> {
    let mut it = line.split_whitespace();
    let origin = match it.next()? {
        "NEW_ORIG_BEST" | "NEW_ORIG_WR" => true,
        "NEW_BEST" | "NEW_WR" => false,
        _ => return None,
    };
    let kv: HashMap<&str, &str> = it.filter_map(|t| t.split_once('=')).collect();
    let num = |k: &str| kv.get(k).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
    let (width, height) = kv.get("dims").and_then(|d| d.split_once('x')).map_or((0, 0), |(w, h)| (w.parse().unwrap_or(0), h.parse().unwrap_or(0)));
    let area = num("area") as u64;
    (area > 0).then_some(())?;
    Some(LoggedFind {
        origin,
        bidx: ALL_BIOMES.iter().position(|b| Some(&b.slug) == kv.get("biome"))?,
        large: kv.get("lb").map_or(true, |v| *v == "true"),
        y: kv.get("y").and_then(|v| v.parse().ok()).unwrap_or(256),
        seed: num("seed"),
        x: num("x"),
        z: num("z"),
        area,
        width,
        height,
        t: kv.get("t").and_then(|v| v.trim_end_matches('s').parse().ok()).unwrap_or(0.0),
    })
}

/// Pure mid-band biomes whose primary channel is `LATTICE` (its scheduling weight tracks only these).
fn is_lattice_primary(slug: &str) -> bool {
    matches!(
        slug,
        "ocean" | "cold_ocean" | "lukewarm_ocean" | "forest" | "plains" | "savanna" | "taiga" | "jungle"
            | "old_growth_birch_forest" | "birch_forest" | "sparse_jungle" | "beach"
    )
}

/// CPU verify pool worker: scores collisions / lattice hits and runs exact verifications. Exits
/// on Stop, or once every GPU is done and the queue is drained.
fn cpu_worker(f: &Fleet, rx: &Mutex<Receiver<CpuWork>>) {
    let scout_orig = Scout::new(&f.active, f.large, true);
    let scout_lat = Scout::new(&f.active, f.large, false);
    loop {
        let msg = lock(rx).recv();
        let Ok(CpuWork { pending, work }) = msg else { break };
        if f.stopped() {
            break;
        }
        f.crt_total.fetch_add(work.len() as u64, Relaxed);
        match work {
            Work::Crt { ch, sub, colls } => {
                let rt = &f.channels[ch];
                let spec = sub.map_or(&rt.spec, |s| &rt.subs[s]);
                for coll in colls.into_iter().take_while(|_| !f.stopped()) {
                    score_crt_collision(coll, spec, f.large, |bi| f.wr_done(bi, false), |bidx, y, area, bx, bz, grid| {
                        f.verify(bidx, coll.seed, bx, bz, area, y, false, grid)
                    });
                }
            }
            Work::Lattice { hits } => {
                for h in hits.into_iter().take_while(|_| !f.stopped()) {
                    // Strict (0,0) check for origin records; nearby snap for +/-30M lattice records.
                    let origin = h.kind < 3;
                    let scout = if origin { &scout_orig } else { &scout_lat };
                    scout.site(h.seed, f.large, h.block_x, h.block_z, origin, !origin, Some(100_000), |bi| f.wr_done(bi, origin), |bidx, y, area, bx, bz| {
                        f.verify(bidx, h.seed, bx, bz, area, y, origin, None)
                    });
                }
            }
        }
        if !f.stopped() {
            pending.finish(f);
        }
    }
    f.cpu_live.fetch_sub(1, SeqCst);
}

/// One GPU's double-buffered batch driver.
struct GpuWorker<'f> {
    f: &'f Fleet,
    gi: usize,
    slots: [Slot; 2],
    tx: SyncSender<CpuWork>,
    cur: Option<usize>,
    slice_start: Instant,
    replay: Vec<Job>,
    lat_orig_next: bool,
}

impl GpuWorker<'_> {
    fn switch(&mut self, to: Option<usize>) {
        if let Some(c) = self.cur {
            self.f.channels[c].active_gpus.fetch_sub(1, Relaxed);
        }
        if let Some(n) = to {
            self.f.channels[n].active_gpus.fetch_add(1, Relaxed);
            self.f.gpus[self.gi].active_channel.store(n, Relaxed);
        }
        self.cur = to;
        self.slice_start = Instant::now();
    }

    /// Ends the current time slice: charge its GPU time and move to the best channel.
    fn rotate(&mut self) {
        let Some(c) = self.cur else { return };
        self.f.channels[c].gpu_millis.fetch_add(self.slice_start.elapsed().as_millis() as u64, Relaxed);
        match self.f.pick_channel(Some(c), self.gi) {
            Some(n) if n != c => self.switch(Some(n)),
            _ => self.slice_start = Instant::now(),
        }
    }

    fn next_range(&mut self, ch_i: usize) -> Option<Job> {
        let ch = &self.f.channels[ch_i];
        let batch = ch.batch.load(Relaxed);
        let (want, pass) = match ch.spec.kind {
            DualChannelKind::Lattice => {
                self.lat_orig_next = !self.lat_orig_next;
                if self.lat_orig_next { (batch, Pass::Orig) } else { (8192, Pass::Lat) }
            }
            DualChannelKind::AllExt => (batch, Pass::Fused),
            DualChannelKind::OriginTurbo => (batch, Pass::OrigTurbo),
            DualChannelKind::OriginExact => (batch, Pass::OrigExact),
            _ => (batch, Pass::Crt),
        };
        let (_, offset, count) = ch.cursor.next_batch(want)?;
        Some(Job { ch: ch_i, s0: ch.base_s0.wrapping_add(offset.wrapping_mul(XRSR_GOLDEN_RATIO)), offset, count, pass })
    }

    /// Replays first, then the current channel; an exhausted channel moves the GPU on.
    fn next_job(&mut self) -> Option<Job> {
        if let Some(j) = self.replay.pop() {
            return Some(j);
        }
        let c = self.cur?;
        if let Some(j) = self.next_range(c) {
            return Some(j);
        }
        let n = self.f.pick_channel(Some(c), self.gi);
        self.switch(n);
        self.next_range(n?)
    }

    /// Sub-channel mask of a fused batch: only channels with unbeaten biomes (all if none).
    fn amask(&self, job: &Job) -> u32 {
        let ch = &self.f.channels[job.ch];
        let mask = match job.pass {
            Pass::Fused => ch.subs.iter().enumerate().fold(0, |m, (c, sub)| {
                if sub.all_indices().into_iter().any(|bi| !self.f.wr_done(bi, false)) { m | 1 << c } else { m }
            }),
            Pass::OrigTurbo => {
                let bits = |only_unbeaten: bool| {
                    ch.spec.pos_indices.iter().filter(|&&bi| !only_unbeaten || !self.f.wr_done(bi, true)).fold(0, |m, &bi| m | origin_turbo_bit(&ALL_BIOMES[bi]))
                };
                match bits(true) { 0 => bits(false), m => m }
            }
            _ => return 0,
        };
        if mask == 0 { 0x1F } else { mask }
    }

    fn launch(&mut self, si: usize, job: Job) -> cl::Result<()> {
        let amask = self.amask(&job);
        self.slots[si].enqueue(job, amask)
    }

    /// Top-16 collisions on sides that still have unbeaten biomes, in CPU-sized chunks.
    fn select_crt(f: &Fleet, colls: &[GpuCrtColl], spec: &DualChannelSpec, ch: usize, sub: Option<usize>, out: &mut Vec<Work>) {
        let max_unbeaten_pct = |idxs: &[usize]| {
            idxs.iter()
                .filter_map(|&bi| {
                    let (best, wr) = (f.world.best[bi].load(Relaxed), ALL_BIOMES[bi].wr_target(f.large, false).max(1));
                    (best <= wr).then(|| best as f64 * 100.0 / wr as f64)
                })
                .fold(-1.0f64, f64::max)
        };
        let (pos, neg) = (max_unbeaten_pct(&spec.pos_indices), max_unbeaten_pct(&spec.neg_indices));
        let (broken, hot) = f.wr_progress();
        let sniper = broken >= 32 && hot >= 6;
        let keep_pos = pos >= 0.0 && !(sniper && neg >= 85.0 && pos < 80.0);
        let keep_neg = neg >= 0.0 && !(sniper && pos >= 85.0 && neg < 80.0);
        let mut kept: Vec<GpuCrtColl> = colls.iter().copied().filter(|c| if c.sign_flag != 0 { keep_pos } else { keep_neg }).collect();
        kept.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        kept.truncate(16);
        let n = kept.len().div_ceil(2).max(4);
        out.extend(kept.chunks(n).map(|c| Work::Crt { ch, sub, colls: c.to_vec() }));
    }

    /// Per-bucket elite lattice/origin hits (mid-band land, oceans when unbeaten, extremes).
    fn select_lattice(f: &Fleet, hits: &[GpuLatticeHit], origin_pass: bool, out: &mut Vec<Work>) {
        let ocean_open = ["ocean", "cold_ocean", "lukewarm_ocean"]
            .iter()
            .any(|s| ALL_BIOMES.iter().position(|b| b.slug == *s).map_or(false, |bi| !f.wr_done(bi, origin_pass)));
        let (mut mid, mut ocn, mut ext) = (Vec::new(), Vec::new(), Vec::new());
        for &h in hits {
            match h.kind {
                0 | 5 => mid.push(h),
                1 | 4 => {
                    if ocean_open {
                        ocn.push(h)
                    }
                }
                _ => ext.push(h),
            }
        }
        // GPU_LAT runs ~5x more batches/s than GPU_ORIG: keep fewer elites so CPUs stay ahead.
        let quotas = match (origin_pass, ocean_open) {
            (true, true) => [8, 4, 8],
            (true, false) => [16, 0, 8],
            (false, true) => [4, 2, 2],
            (false, false) => [6, 0, 2],
        };
        let mut sel = Vec::with_capacity(32);
        for (v, q) in [mid, ocn, ext].iter_mut().zip(quotas) {
            v.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
            sel.extend_from_slice(&v[..v.len().min(q)]);
        }
        let n = sel.len().div_ceil(2).max(4);
        out.extend(sel.chunks(n).map(|c| Work::Lattice { hits: c.to_vec() }));
    }

    /// Collects a finished batch: splits and replays it on overflow, otherwise ships its elite
    /// candidates to the CPU pool (never blocking the GPU thread on a saturated queue).
    fn harvest(&mut self, si: usize) -> cl::Result<()> {
        let f = self.f;
        let counts = self.slots[si].read_counts()?;
        let Some(fl) = self.slots[si].flight.take() else { return Ok(()) };
        if f.stopped() {
            return Ok(()); // unread results: the range stays unsearched
        }
        let job = fl.job;
        // Kernels round CRT/fused batches up to 16384/8192 seeds, so halves below that can't
        // shrink the work: replay only while a split still divides it.
        let min_split = if matches!(job.pass, Pass::Crt | Pass::Fused | Pass::OrigTurbo) { 2 * 16384 } else { 4096 };
        if (counts.ovf[0] | counts.ovf[1] | counts.ovf[2]) != 0 && job.count >= min_split {
            let half = job.count / 2;
            if job.pass != Pass::Lat {
                let align = if matches!(job.pass, Pass::Crt | Pass::Fused | Pass::OrigTurbo) { 1 << 16 } else { 4096 };
                let shrunk = (half & !(align - 1)).max(min_split);
                f.channels[job.ch].batch.fetch_min(shrunk, Relaxed);
            }
            self.replay.push(Job { s0: job.s0.wrapping_add(half.wrapping_mul(XRSR_GOLDEN_RATIO)), offset: job.offset + half, count: job.count - half, ..job });
            self.replay.push(Job { count: half, ..job });
            f.gpus[self.gi].replays.fetch_add(1, Relaxed);
            return Ok(());
        }
        let eff = if matches!(job.pass, Pass::Fused | Pass::OrigTurbo) { job.count * fl.amask.count_ones().max(1) as u64 } else { job.count };
        f.channels[job.ch].raw.fetch_add(eff, Relaxed);
        f.gpus[self.gi].raw.fetch_add(eff, Relaxed);

        let mut work = Vec::new();
        let ch = &f.channels[job.ch];
        match job.pass {
            Pass::Fused => {
                for c in (0..5).filter(|c| fl.amask & (1 << c) != 0 && counts.fused[*c] > 0) {
                    let colls = self.slots[si].colls(Some(c), counts.fused[c])?;
                    Self::select_crt(f, colls, &ch.subs[c], job.ch, Some(c), &mut work);
                }
            }
            Pass::Crt if counts.out > 0 => {
                let colls = self.slots[si].colls(None, counts.out)?;
                Self::select_crt(f, colls, &ch.spec, job.ch, None, &mut work);
            }
            _ if counts.out > 0 && job.pass != Pass::Crt => {
                let hits = self.slots[si].lhits(counts.out)?;
                Self::select_lattice(f, hits, job.pass.origin(), &mut work);
            }
            _ => {}
        }
        let pending = Arc::new(Pending { ch: job.ch, offset: job.offset, count: job.count, left: AtomicUsize::new(work.len() + 1) });
        let mut work = work.into_iter();
        while let Some(w) = work.next() {
            let n = w.len() as u64;
            if self.tx.try_send(CpuWork { pending: Arc::clone(&pending), work: w }).is_err() {
                // CPU pool saturated: drop this and the remaining chunks (counted as done).
                let rest: Vec<Work> = work.collect();
                f.cpu_dropped.fetch_add(n + rest.iter().map(|w| w.len() as u64).sum::<u64>(), Relaxed);
                for _ in 0..=rest.len() {
                    pending.finish(f);
                }
                break;
            }
        }
        pending.finish(f);
        Ok(())
    }

    fn run(&mut self, max_seconds: Option<f64>, slice_secs: f64) -> cl::Result<()> {
        let f = self.f;
        let t0 = *f.start.get_or_init(Instant::now);
        let n_ch = f.channels.len();
        let first = f.pick_channel(None, self.gi);
        self.switch(first);
        let mut cur = 0usize;
        let mut in_flight = false;
        if let Some(job) = self.next_job() {
            self.launch(cur, job)?;
            in_flight = true;
        }
        while !f.stopped() {
            if !in_flight {
                if f.paused() {
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
                let Some(job) = self.next_job() else { break };
                self.launch(cur, job)?;
            }
            let paused = f.paused();
            let time_left = max_seconds.map_or(true, |m| t0.elapsed().as_secs_f64() < m) && !f.stopped() && !paused;
            if time_left && n_ch > 1 && self.slice_start.elapsed().as_secs_f64() >= slice_secs {
                self.rotate();
            }
            let next = cur ^ 1;
            let queued = time_left && match self.next_job() {
                Some(job) => {
                    self.launch(next, job)?;
                    true
                }
                None => false,
            };
            self.harvest(cur)?;
            in_flight = queued;
            if queued {
                cur = next;
                continue;
            }
            if f.stopped() || max_seconds.map_or(false, |m| t0.elapsed().as_secs_f64() >= m) {
                break;
            }
            if !paused && self.replay.is_empty() && self.cur.is_none() {
                break;
            }
        }
        self.switch(None);
        Ok(())
    }
}

/// One GPU thread: compile every channel into both slots, meet the start barrier, drive batches.
fn gpu_thread(f: &Fleet, gi: usize, dev: &Device, tx: SyncSender<CpuWork>, barrier: &Barrier, fused: bool, fcfg: &FleetConfig) {
    let setup = || -> cl::Result<(Context, [Slot; 2], Vec<ChannelConsts>)> {
        let ctx = Context::new(dev)?;
        let mut slots = [Slot::new(&ctx, fused)?, Slot::new(&ctx, fused)?];
        let consts = f
            .channels
            .iter()
            .map(|ch| compile_channel(&ctx, &ch.spec, &ch.subs, &fcfg.channel_overrides, f.large, !f.bounded, &mut slots))
            .collect::<cl::Result<_>>()?;
        Ok((ctx, slots, consts))
    };
    let fail = |e: String| lock(&f.errors).push(format!("GPU{}: {}", gi, e));
    let res = setup().map_err(fail);
    barrier.wait();
    if let Ok((_ctx, slots, _consts)) = res {
        let mut w = GpuWorker { f, gi, slots, tx, cur: None, slice_start: Instant::now(), replay: Vec::new(), lat_orig_next: false };
        if let Err(e) = w.run(fcfg.max_seconds, fcfg.slice_secs) {
            fail(e);
        }
    }
    f.gpus_finished.fetch_add(1, SeqCst);
}

fn fmt_area(a: u64) -> String {
    match a {
        0 => "-".to_string(),
        a if a >= 1_000_000_000 => format!("{:.3}B", a as f64 / 1e9),
        a if a >= 1_000_000 => format!("{:.3}m", a as f64 / 1e6),
        a => format!("{:.1}k", a as f64 / 1e3),
    }
}

/// Terminal leaderboard (world records, or `(0,0)` records for origin-only scopes).
fn render_terminal(s: &LiveSearchSnapshot, out_path: &str, plain: bool, final_frame: bool) {
    let origin = s.scope.is_origin_only();
    let mut rows: Vec<(f64, &LiveBiomeRow)> = s
        .biomes
        .iter()
        .map(|r| {
            let area = if origin { r.orig_area } else { r.area };
            (if area > 0 { if origin { r.orig_pct } else { r.pct } } else { -1.0 }, r)
        })
        .collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let shown_wr = rows.iter().filter(|(_, r)| if origin { r.orig_is_wr } else { r.is_wr }).count();
    let populated = rows.iter().filter(|(p, _)| *p >= 0.0).count();
    let el = s.elapsed_secs as u64;
    let scope_tag = match s.scope {
        SearchScope::Bounded30M => "BOUNDED_30M",
        SearchScope::Unbounded => "ALL_331x331",
        SearchScope::OriginOnlyTurbo => "ORIGIN_TURBO",
        SearchScope::OriginOnlyExact => "ORIGIN_EXACT",
    };
    let mut buf = String::with_capacity(8192);
    buf.push_str(if !plain && !final_frame { "\x1b[2J\x1b[H" } else { "\n" });
    buf.push_str(&format!(
        "=== MYCELIUM FLEET | {:02}:{:02}:{:02} | {} {} | {} GPUs @ {:.2} B/s ({:.3}T raw) | {}/{} biomes | WRs BROKEN: {} | GPU_HITS:{} ver:{} ===\n",
        el / 3600, (el % 3600) / 60, el % 60,
        if s.large_biomes { "LARGE_BIOMES" } else { "SMALL_BIOMES" }, scope_tag,
        s.gpus.len(), s.agg_bps, s.tot_raw as f64 / 1e12, populated, s.biomes.len(), shown_wr, s.crt_total, s.verified_total,
    ));
    let any_replays = s.gpus.iter().any(|g| g.replays > 0);
    for g in &s.gpus {
        buf.push_str(&format!(
            "  GPU{}: {} ({} SMs) | {:6.2} B/s ({:.3}T) | active={:<8}{}\n",
            g.id, g.name, g.cus, g.bps, g.raw_seeds as f64 / 1e12, g.active_channel,
            if any_replays { format!(" | ovf={}", g.replays) } else { String::new() }
        ));
    }
    buf.push_str(&format!("  Durable log: {}\n", out_path));
    buf.push_str(&format!("{:<25} | {:>10} | {:>10} | {:>7} | {:>21} | {:<23} | STATUS\n", "BIOME", "BEST FOUND", "WR TARGET", "%WR", "SEED", "(X, Z)"));
    buf.push_str(&"-".repeat(118));
    buf.push('\n');
    for (pct, r) in rows {
        let wr = if origin { r.wr_orig } else { r.wr };
        if pct < 0.0 {
            buf.push_str(&format!("{:<25} | {:>10} | {:>10} | {:>7} | {:>21} | {:<23} | searching...\n", r.slug, "-", fmt_area(wr), "-", "-", "-"));
            continue;
        }
        let (area, seed, xz, t, is_wr) = if origin {
            (r.orig_area, r.orig_seed, "(0,0)".to_string(), r.orig_found_at_secs, r.orig_is_wr)
        } else {
            (r.area, r.seed, format!("({},{})", r.x, r.z), r.found_at_secs, r.is_wr)
        };
        let tag = if is_wr { "*** NEW WR ***" } else if pct >= 85.0 { "CLOSE (85%+)" } else if pct >= 50.0 { "STRONG" } else { "FOUND" };
        buf.push_str(&format!(
            "{:<25} | {:>10} | {:>10} | {:>6.1}% | {:>21} | {:<23} | {} ({:.0}s)\n",
            r.slug, fmt_area(area), fmt_area(wr), pct, seed, xz, tag, t
        ));
    }
    let mut out = std::io::stdout();
    let _ = out.write_all(buf.as_bytes());
    let _ = out.flush();
}

pub fn run_fleet(fcfg: FleetConfig) -> Result<(), String> {
    init_mc_lut();
    let devices = cl::select_gpus(fcfg.gpu_filter.as_deref())?;
    let (plan, active) = plan_channels(fcfg.focus_biomes.as_deref(), fcfg.large_biomes, fcfg.scope, &fcfg.channel_overrides);
    if plan.is_empty() {
        return Err("No matching Overworld biomes selected for fleet.".into());
    }
    let ctrl = fcfg.control.clone().unwrap_or_else(SearchControl::headless);
    let quiet = ctrl.quiet_stdout;
    let fused = plan.iter().any(|(s, _)| matches!(s.kind, DualChannelKind::AllExt | DualChannelKind::OriginTurbo));
    {
        let mut s = lock(&ctrl.snapshot);
        s.phase = SearchPhase::Compiling;
        s.large_biomes = fcfg.large_biomes;
        s.unbounded = fcfg.unbounded;
        s.scope = fcfg.scope;
        s.total_biomes = active.len();
        s.status_message = format!("Compiling {} OpenCL channel(s) on {} GPU(s)...", plan.len(), devices.len());
    }
    if !quiet {
        let mode_tag = match fcfg.scope {
            SearchScope::OriginOnlyTurbo => " [ORIG_TURBO]",
            SearchScope::OriginOnlyExact => " [ORIG_EXACT]",
            _ if fused => " [FUSED-5 ALL_EXT]",
            _ => "",
        };
        let region_tag = match fcfg.scope {
            SearchScope::OriginOnlyTurbo | SearchScope::OriginOnlyExact => "(0,0) ONLY",
            SearchScope::Unbounded => "UNBOUNDED",
            SearchScope::Bounded30M => "+/-30M & 0,0",
        };
        println!(
            "[FLEET] Initializing {} GPU(s) + {} CPU workers across {} unified GPU channel(s){} covering {} Overworld 26.3 biomes ({})...",
            devices.len(), fcfg.cpu_threads, plan.len(), mode_tag, active.len(), region_tag,
        );
        for g in &devices {
            println!("  - GPU{}: {}", g.index, g);
        }
    }

    let part_shift = (fcfg.part_offset as u64).wrapping_mul(PARTITION_SEEDS).wrapping_mul(XRSR_GOLDEN_RATIO);
    let channels = plan
        .into_iter()
        .enumerate()
        .map(|(i, (spec, subs))| {
            let salt_idx = if ctrl.canonical_salts { canonical_salt_index(spec.kind) } else { i as u64 + 1 };
            let salt = mix64(salt_idx.wrapping_mul(XRSR_GOLDEN_RATIO));
            let intervals = ctrl.channel_intervals.get(spec.name).cloned().unwrap_or_else(|| vec![(0, PARTITION_SEEDS)]);
            ChannelRuntime {
                biomes_count: spec.all_indices().len(),
                base_s0: ((fcfg.start_seed ^ salt) ^ XRSR_SILVER_RATIO).wrapping_add(part_shift),
                batch: AtomicU64::new(batch_raw_for_channel(&spec, &subs, fcfg.large_biomes, &fcfg.channel_overrides)),
                cursor: ChannelIntervalCursor::new(intervals, ctrl.finite_range),
                spec,
                subs,
                raw: AtomicU64::new(0),
                gpu_millis: AtomicU64::new(0),
                active_gpus: AtomicUsize::new(0),
            }
        })
        .collect();
    let fleet = Fleet {
        large: fcfg.large_biomes,
        bounded: !fcfg.unbounded,
        scope: fcfg.scope,
        channels,
        rules: ALL_BIOMES.iter().map(|b| fcfg.biome_rules.get(b.slug).cloned().unwrap_or_default()).collect(),
        active,
        gpus: devices
            .iter()
            .map(|g| GpuTelemetry { name: g.name.clone(), cus: g.cus, raw: AtomicU64::new(0), active_channel: AtomicUsize::new(0), replays: AtomicU64::new(0) })
            .collect(),
        world: Board::new(),
        origin: Board::new(),
        events: Mutex::new(Vec::with_capacity(81)),
        out_path: fcfg.out_path.clone(),
        out_lock: Mutex::new(()),
        ctrl: Arc::clone(&ctrl),
        crt_total: AtomicU64::new(0),
        verified_total: AtomicU64::new(0),
        cpu_dropped: AtomicU64::new(0),
        gpus_finished: AtomicUsize::new(0),
        cpu_live: AtomicUsize::new(fcfg.cpu_threads),
        errors: Mutex::new(Vec::new()),
        start: OnceLock::new(),
        gpu_secs: OnceLock::new(),
    };
    let (restored, restored_orig) = fleet.restore(&fcfg.out_path);
    if (restored > 0 || restored_orig > 0) && !quiet {
        println!("[FLEET] Restored {} world + {} (0,0) origin biome leaders & ratchets from {}", restored, restored_orig, fcfg.out_path);
    }

    let (tx, rx) = sync_channel::<CpuWork>((devices.len() * 64).max(256));
    let rx = Mutex::new(rx);
    let barrier = Barrier::new(devices.len() + 1);
    let compile_t0 = Instant::now();
    let f = &fleet;
    let outcome = thread::scope(|s| -> Result<bool, String> {
        for _ in 0..fcfg.cpu_threads {
            s.spawn(|| cpu_worker(f, &rx));
        }
        for (gi, dev) in devices.iter().enumerate() {
            let tx = tx.clone();
            let (barrier, fcfg) = (&barrier, &fcfg);
            s.spawn(move || gpu_thread(f, gi, dev, tx, barrier, fused, fcfg));
        }
        drop(tx);
        barrier.wait();
        f.start.get_or_init(Instant::now);
        if let Some(e) = lock(&f.errors).first().cloned() {
            ctrl.stop.store(true, SeqCst);
            return Err(e);
        }
        if !quiet {
            println!("[FLEET] All {} GPU(s) compiled {} channels in {:.2}s. Hunting LIVE!", devices.len(), f.channels.len(), compile_t0.elapsed().as_secs_f64());
        }
        f.publish(SearchPhase::Running, 0.0);
        let http = match &fcfg.http_bind {
            Some(bind) => {
                let (snap, rate) = (Arc::clone(&ctrl.snapshot), fcfg.hourly_rate);
                match spawn_http_server(bind.clone(), fcfg.out_path.clone(), Arc::clone(&ctrl.stop), Arc::new(move || snapshot_json(&lock(&snap), rate))) {
                    Ok(h) => {
                        println!("[FLEET] Live browser dashboard listening on http://{}", bind);
                        Some(h)
                    }
                    Err(e) => {
                        ctrl.stop.store(true, SeqCst);
                        return Err(e);
                    }
                }
            }
            None => None,
        };

        let (mut last_draw, mut last_tick, mut prev_raw) = (Instant::now(), Instant::now(), 0u64);
        let n_gpus = devices.len();
        let result = loop {
            thread::sleep(Duration::from_millis(200));
            let dt = last_tick.elapsed().as_secs_f64().max(1e-3);
            last_tick = Instant::now();
            let raw: u64 = f.gpus.iter().map(|g| g.raw.load(Relaxed)).sum();
            let inst_bps = raw.saturating_sub(prev_raw) as f64 / dt / 1e9;
            prev_raw = raw;
            if let Some(e) = lock(&f.errors).first().cloned() {
                ctrl.stop.store(true, SeqCst);
                break Err(e);
            }
            let gpus_done = f.gpus_finished.load(SeqCst) >= n_gpus;
            if gpus_done {
                f.gpu_secs.get_or_init(|| f.now_s());
            }
            if gpus_done && f.cpu_live.load(SeqCst) == 0 {
                break Ok(!f.stopped());
            }
            let phase = if gpus_done || f.stopped() {
                SearchPhase::Stopping
            } else if f.paused() {
                SearchPhase::Paused
            } else {
                SearchPhase::Running
            };
            f.publish(phase, inst_bps);
            if !quiet && last_draw.elapsed().as_secs_f64() >= fcfg.refresh_secs {
                render_terminal(&lock(&ctrl.snapshot), &fcfg.out_path, fcfg.plain, false);
                last_draw = Instant::now();
            }
        };
        // All work is done (or abandoned): release the HTTP server.
        ctrl.stop.store(true, SeqCst);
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
    fleet.publish(final_phase, 0.0);
    if !quiet {
        render_terminal(&lock(&ctrl.snapshot), &fcfg.out_path, true, true);
    }
    outcome.map(|_| ())
}
