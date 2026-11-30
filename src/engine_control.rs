//! Shared engine control, live telemetry snapshots, and exact seed-interval deduplication
//! used by `fleet.rs`, `gpu_ulb.rs`, and the native desktop GUI (`src/gui/`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Locks `m`, ignoring poisoning (a panicking holder aborts the process under `panic = "abort"`).
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// FNV-1a: a hash that is stable across builds, for persisted coverage fingerprints.
pub struct Fnv(pub u64);

impl Fnv {
    pub fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    pub fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x00000100000001b3);
        }
    }

    pub fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    pub fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.bytes(s.as_bytes());
    }

    pub fn opt_f32(&mut self, v: Option<f32>) {
        match v {
            None => self.u64(0),
            Some(x) => {
                self.u64(1);
                self.u64((x as f64 * 1_000_000.0).round() as i64 as u64);
            }
        }
    }

    pub fn opt_u64(&mut self, v: Option<u64>) {
        match v {
            None => self.u64(0),
            Some(x) => {
                self.u64(1);
                self.u64(x);
            }
        }
    }
}

/// Merge overlapping or adjacent half-open intervals `[start, end)`.
pub fn merge_intervals(mut intervals: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    intervals.retain(|&(a, b)| a < b);
    if intervals.is_empty() {
        return intervals;
    }
    intervals.sort_unstable_by_key(|&(a, b)| (a, b));
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(intervals.len());
    let mut cur = intervals[0];
    for &(a, b) in &intervals[1..] {
        if a <= cur.1 {
            if b > cur.1 {
                cur.1 = b;
            }
        } else {
            out.push(cur);
            cur = (a, b);
        }
    }
    out.push(cur);
    out
}

/// Subtract sorted/unsorted `covered` intervals from `requested = [req_start, req_end)`.
/// Returns sorted, disjoint unsearched sub-intervals inside `[req_start, req_end)`.
pub fn subtract_intervals(requested: (u64, u64), covered: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let (req_start, req_end) = requested;
    if req_start >= req_end {
        return Vec::new();
    }
    let merged = merge_intervals(covered.to_vec());
    let mut out = Vec::new();
    let mut cur = req_start;
    for (a, b) in merged {
        if b <= cur {
            continue;
        }
        if a >= req_end {
            break;
        }
        if a > cur {
            out.push((cur, a.min(req_end)));
        }
        cur = b.min(req_end);
        if cur >= req_end {
            break;
        }
    }
    if cur < req_end {
        out.push((cur, req_end));
    }
    out
}

/// Returns the first offset `>= from` that is not inside any interval of `covered`.
pub fn next_unsearched_offset(from: u64, covered: &[(u64, u64)]) -> u64 {
    let merged = merge_intervals(covered.to_vec());
    let mut cur = from;
    for (a, b) in merged {
        if b <= cur {
            continue;
        }
        if a > cur {
            break;
        }
        cur = b;
    }
    cur
}

/// Total number of unique seeds covered across all intervals.
pub fn total_covered_seeds(intervals: &[(u64, u64)]) -> u64 {
    let merged = merge_intervals(intervals.to_vec());
    let mut sum = 0u64;
    for (a, b) in merged {
        sum = sum.saturating_add(b.saturating_sub(a));
    }
    sum
}

/// Number of seeds inside `requested = [req_start, req_end)` that overlap `covered`.
pub fn overlap_seeds(requested: (u64, u64), covered: &[(u64, u64)]) -> u64 {
    let (rs, re) = requested;
    if rs >= re {
        return 0;
    }
    let total_req = re.saturating_sub(rs);
    let rem = total_covered_seeds(&subtract_intervals(requested, covered));
    total_req.saturating_sub(rem)
}

/// Thread-safe interval cursor for a single GPU channel.
/// Hands out non-overlapping `[start, start + count)` seed slices strictly inside `remaining`,
/// and records completed slices into `covered` for exact cross-session deduplication.
#[derive(Debug)]
pub struct ChannelIntervalCursor {
    state: Mutex<CursorState>,
}

#[derive(Debug)]
struct CursorState {
    remaining: Vec<(u64, u64)>,
    rem_idx: usize,
    cur_pos: u64,
    covered: Vec<(u64, u64)>,
    batch_seq: u64,
    target_total: Option<u64>,
}

impl ChannelIntervalCursor {
    pub fn new(remaining_intervals: Vec<(u64, u64)>, finite: bool) -> Self {
        let merged = merge_intervals(remaining_intervals);
        let cur_pos = merged.first().map_or(0, |&(a, _)| a);
        let target_total = if finite {
            Some(total_covered_seeds(&merged))
        } else {
            None
        };
        Self {
            state: Mutex::new(CursorState {
                remaining: merged,
                rem_idx: 0,
                cur_pos,
                covered: Vec::new(),
                batch_seq: 0,
                target_total,
            }),
        }
    }

    /// Claim the next batch of up to `max_count` seeds.
    /// Returns `Some((batch_seq, start_offset, count))`, or `None` if all intervals are exhausted.
    pub fn next_batch(&self, max_count: u64) -> Option<(u64, u64, u64)> {
        let mut st = lock(&self.state);
        while st.rem_idx < st.remaining.len() {
            let (_a, b) = st.remaining[st.rem_idx];
            if st.cur_pos >= b {
                st.rem_idx += 1;
                if st.rem_idx < st.remaining.len() {
                    st.cur_pos = st.remaining[st.rem_idx].0;
                }
                continue;
            }
            let avail = b.saturating_sub(st.cur_pos);
            let take = avail.min(max_count).max(1);
            let start = st.cur_pos;
            st.cur_pos = start.saturating_add(take);
            if st.cur_pos >= b {
                st.rem_idx += 1;
                if st.rem_idx < st.remaining.len() {
                    st.cur_pos = st.remaining[st.rem_idx].0;
                }
            }
            let seq = st.batch_seq;
            st.batch_seq = st.batch_seq.wrapping_add(1);
            return Some((seq, start, take));
        }
        None
    }

    /// Mark `[start, start + count)` as actually searched & completed on the GPU.
    pub fn record_completed(&self, start: u64, count: u64) {
        if count == 0 {
            return;
        }
        let end = start.saturating_add(count);
        let mut st = lock(&self.state);
        if let Some(last) = st.covered.last_mut() {
            if last.1 == start {
                last.1 = end;
                return;
            }
        }
        st.covered.push((start, end));
        if st.covered.len() > 256 {
            let merged = merge_intervals(std::mem::take(&mut st.covered));
            st.covered = merged;
        }
    }

    pub fn is_exhausted(&self) -> bool {
        let st = lock(&self.state);
        st.rem_idx >= st.remaining.len()
    }

    pub fn current_offset(&self) -> u64 {
        let st = lock(&self.state);
        st.cur_pos
    }

    pub fn target_total(&self) -> Option<u64> {
        let st = lock(&self.state);
        st.target_total
    }

    pub fn covered_intervals(&self) -> Vec<(u64, u64)> {
        let st = lock(&self.state);
        merge_intervals(st.covered.clone())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SearchScope {
    /// Official ±30M world border (Overall + (0,0) origin)
    Bounded30M,
    /// Full 331×331 CRT lattice past ±30M
    Unbounded,
    /// Dedicated (0, 0) Origin ONLY — PTX yo-gated turbo (~250–450 B/s!)
    OriginOnlyTurbo,
    /// Dedicated (0, 0) Origin ONLY — Zero-q exhaustive 100% recall
    OriginOnlyExact,
}

impl SearchScope {
    pub fn is_origin_only(self) -> bool {
        matches!(self, SearchScope::OriginOnlyTurbo | SearchScope::OriginOnlyExact)
    }

    pub fn is_unbounded(self) -> bool {
        matches!(self, SearchScope::Unbounded)
    }

}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BiomeRule {
    /// Minimum exact area in blocks² required to verify & report (None = report every improvement).
    pub min_area: Option<u64>,
    /// Keep hunting and ratcheting this biome even after surpassing the official WR / min_area.
    pub keep_hunting_past_wr: bool,
    /// Optional custom Y level override for this biome.
    pub sample_y: Option<i32>,
    /// Priority weight multiplier (1 = normal, 2 = high, 4 = focus).
    pub priority_boost: u32,
    /// Optional coarse-to-exact pre-filter ratio override (default 0.62 SB / 0.75 LB / 0.45 rivers).
    pub coarse_ratio: Option<f32>,
}

impl BiomeRule {
    pub fn eff_priority(&self) -> u64 {
        self.priority_boost.clamp(1, 8) as u64
    }
}

/// Optional per-channel GPU Stage-0 / CRT / Origin gate overrides (`None` = calibrated engine default).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChannelTuning {
    /// Stage-0 `yo` quadratic phase gate (`q_max` / `p` threshold).
    pub q_max: Option<f32>,
    /// Optional Stage-0 Octave-0 weight (default `0.75` for extreme CRT, `1.0` for flat W).
    pub q_w0: Option<f32>,
    /// Optional Stage-0 Octave-1 weight (default `0.25` for extreme CRT, `1.0` for flat W).
    pub q_w1: Option<f32>,
    /// Primary high-peak I2+I4 threshold (or `(0,0)` Origin score cutoff).
    pub hi_cut: Option<f32>,
    /// Secondary pairing I2+I4 threshold (or Lattice score cutoff).
    pub lo_cut: Option<f32>,
    /// Combined `A+B` CRT pair sum threshold.
    pub sum_min: Option<f32>,
    /// 4-octave `A01+B01` score gate minimum.
    pub ab01_min: Option<f32>,
    /// Optional CRT `TOP_K` collisions emitted per seed (default `6`, higher for multi-constraint snipers).
    pub top_k: Option<u32>,
}

impl ChannelTuning {
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchPhase {
    Idle,
    Initializing,
    Compiling,
    Running,
    Paused,
    Stopping,
    Completed,
    Stopped,
    Error(String),
}

impl SearchPhase {
    pub fn is_active(&self) -> bool {
        matches!(
            self,
            SearchPhase::Initializing
                | SearchPhase::Compiling
                | SearchPhase::Running
                | SearchPhase::Paused
                | SearchPhase::Stopping
        )
    }

    pub fn label(&self) -> &'static str {
        match self {
            SearchPhase::Idle => "IDLE",
            SearchPhase::Initializing => "INITIALIZING",
            SearchPhase::Compiling => "COMPILING CL",
            SearchPhase::Running => "RUNNING",
            SearchPhase::Paused => "PAUSED",
            SearchPhase::Stopping => "STOPPING",
            SearchPhase::Completed => "COMPLETED",
            SearchPhase::Stopped => "STOPPED",
            SearchPhase::Error(_) => "ERROR",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LiveGpuInfo {
    pub id: usize,
    pub name: String,
    pub cus: u32,
    pub bps: f64,
    pub raw_seeds: u64,
    pub active_channel: String,
    pub replays: u64,
}

#[derive(Clone, Debug)]
pub struct LiveChannelInfo {
    pub name: String,
    pub raw_seeds: u64,
    pub active_gpus: usize,
    pub biomes_count: usize,
    pub cursor_offset: u64,
    pub target_seeds: Option<u64>,
    pub exhausted: bool,
    pub covered_intervals: Vec<(u64, u64)>,
}

#[derive(Clone, Debug)]
pub struct LiveBiomeRow {
    pub slug: String,
    pub name: String,
    pub y: i32,
    pub area: u64,
    pub wr: u64,
    pub pct: f64,
    pub seed: i64,
    pub x: i64,
    pub z: i64,
    pub width: i64,
    pub height: i64,
    pub found_at_secs: f64,
    pub is_wr: bool,
    pub wr_orig: u64,
    pub orig_y: i32,
    pub orig_area: u64,
    pub orig_pct: f64,
    pub orig_seed: i64,
    pub orig_found_at_secs: f64,
    pub orig_is_wr: bool,
    pub min_area_rule: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct LiveFindEvent {
    pub name: String,
    pub area: u64,
    pub pct: f64,
    pub seed: i64,
    pub x: i64,
    pub z: i64,
    pub y: i32,
    pub t: f64,
    pub is_wr: bool,
}

#[derive(Clone, Debug)]
pub struct LiveSearchSnapshot {
    pub phase: SearchPhase,
    pub status_message: String,
    pub elapsed_secs: f64,
    pub large_biomes: bool,
    pub unbounded: bool,
    pub scope: SearchScope,
    pub tot_raw: u64,
    /// Seeds whose candidates were fully verified (exact progress toward `target_total_seeds`).
    pub covered_seeds: u64,
    pub target_total_seeds: Option<u64>,
    pub agg_bps: f64,
    pub inst_bps: f64,
    pub populated: usize,
    pub total_biomes: usize,
    pub wr_broken: usize,
    pub orig_populated: usize,
    pub orig_wr_broken: usize,
    pub crt_total: u64,
    pub verified_total: u64,
    pub cpu_dropped: u64,
    pub gpus: Vec<LiveGpuInfo>,
    pub channels: Vec<LiveChannelInfo>,
    pub biomes: Vec<LiveBiomeRow>,
    pub events: Vec<LiveFindEvent>,
}

impl Default for LiveSearchSnapshot {
    fn default() -> Self {
        Self {
            phase: SearchPhase::Idle,
            status_message: "Ready to configure and start a search.".to_string(),
            elapsed_secs: 0.0,
            large_biomes: true,
            unbounded: false,
            scope: SearchScope::Bounded30M,
            tot_raw: 0,
            covered_seeds: 0,
            target_total_seeds: None,
            agg_bps: 0.0,
            inst_bps: 0.0,
            populated: 0,
            total_biomes: 0,
            wr_broken: 0,
            orig_populated: 0,
            orig_wr_broken: 0,
            crt_total: 0,
            verified_total: 0,
            cpu_dropped: 0,
            gpus: Vec::new(),
            channels: Vec::new(),
            biomes: Vec::new(),
            events: Vec::new(),
        }
    }
}

/// Shared control handle passed from the GUI into `fleet::run_fleet` or `gpu_ulb::run_ulb_hunt_controlled`.
pub struct SearchControl {
    pub stop: Arc<AtomicBool>,
    pub pause: Arc<AtomicBool>,
    /// Per-channel pre-planned remaining intervals `[start, end)` to search (already has prior runs subtracted).
    pub channel_intervals: HashMap<String, Vec<(u64, u64)>>,
    /// Whether the requested range is finite (when true, stop automatically once all channels exhaust their intervals).
    pub finite_range: bool,
    /// Use fixed canonical per-channel salts (by channel kind rather than Vec index) for deterministic dedup.
    pub canonical_salts: bool,
    /// Suppress ANSI clear-screen stdout chatter when driven by GUI.
    pub quiet_stdout: bool,
    /// Live telemetry snapshot updated by the running engine.
    pub snapshot: Arc<Mutex<LiveSearchSnapshot>>,
}

impl SearchControl {
    pub fn new(
        channel_intervals: HashMap<String, Vec<(u64, u64)>>,
        finite_range: bool,
    ) -> Arc<Self> {
        let target_total = if finite_range {
            let sum: u64 = channel_intervals
                .values()
                .map(|iv| total_covered_seeds(iv))
                .fold(0u64, |acc, x| acc.saturating_add(x));
            Some(sum)
        } else {
            None
        };
        let mut snap = LiveSearchSnapshot::default();
        snap.phase = SearchPhase::Initializing;
        snap.status_message = "Initializing OpenCL devices...".to_string();
        snap.target_total_seeds = target_total;
        Arc::new(Self {
            stop: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
            channel_intervals,
            finite_range,
            canonical_salts: true,
            quiet_stdout: true,
            snapshot: Arc::new(Mutex::new(snap)),
        })
    }

    /// Control for a CLI run: index-based channel salts, terminal output, unbounded range.
    pub fn headless() -> Arc<Self> {
        Arc::new(Self {
            stop: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
            channel_intervals: HashMap::new(),
            finite_range: false,
            canonical_salts: false,
            quiet_stdout: false,
            snapshot: Arc::new(Mutex::new(LiveSearchSnapshot::default())),
        })
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.pause.store(false, Ordering::SeqCst);
        {
            let mut s = lock(&self.snapshot);
            if s.phase.is_active() {
                s.phase = SearchPhase::Stopping;
                s.status_message = "Stopping GPU & CPU workers cleanly...".to_string();
            }
        }
    }

    pub fn set_paused(&self, paused: bool) {
        self.pause.store(paused, Ordering::SeqCst);
        {
            let mut s = lock(&self.snapshot);
            if matches!(s.phase, SearchPhase::Running | SearchPhase::Paused) {
                s.phase = if paused {
                    SearchPhase::Paused
                } else {
                    SearchPhase::Running
                };
                s.status_message = if paused {
                    "Paused — OpenCL kernels kept warm for instant resume".to_string()
                } else {
                    "Hunting LIVE".to_string()
                };
            }
        }
    }

    pub fn is_paused(&self) -> bool {
        self.pause.load(Ordering::Relaxed)
    }
}
