//! Persistent search session log & cross-session seed-interval deduplication ledger.
//!
//! Guarantees that stopped/restarted sessions never re-search the same seed twice by recording
//! exact `[start_offset, end_offset)` intervals per `(engine, large_biomes, unbounded, base_seed, channel)`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::biomes::find_biome;
use crate::engine_control::{
    merge_intervals, next_unsearched_offset, overlap_seeds, subtract_intervals, total_covered_seeds,
    BiomeRule, ChannelTuning, LiveSearchSnapshot, SearchPhase, SearchScope,
};
use crate::ulb_crt::UlbConfig;

pub const HISTORY_FILE: &str = "mycelium_gui_history.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ScopeKind {
    Bounded30M,
    Unbounded,
    OriginOnlyTurbo,
    OriginOnlyExact,
}

impl Default for ScopeKind {
    fn default() -> Self {
        ScopeKind::Bounded30M
    }
}

impl ScopeKind {
    pub fn to_engine(self) -> SearchScope {
        match self {
            ScopeKind::Bounded30M => SearchScope::Bounded30M,
            ScopeKind::Unbounded => SearchScope::Unbounded,
            ScopeKind::OriginOnlyTurbo => SearchScope::OriginOnlyTurbo,
            ScopeKind::OriginOnlyExact => SearchScope::OriginOnlyExact,
        }
    }

    pub fn from_engine(s: SearchScope) -> Self {
        match s {
            SearchScope::Bounded30M => ScopeKind::Bounded30M,
            SearchScope::Unbounded => ScopeKind::Unbounded,
            SearchScope::OriginOnlyTurbo => ScopeKind::OriginOnlyTurbo,
            SearchScope::OriginOnlyExact => ScopeKind::OriginOnlyExact,
        }
    }

    pub fn is_origin_only(self) -> bool {
        matches!(self, ScopeKind::OriginOnlyTurbo | ScopeKind::OriginOnlyExact)
    }

    pub fn is_unbounded(self) -> bool {
        matches!(self, ScopeKind::Unbounded)
    }

    pub fn short_label(self) -> &'static str {
        match self {
            ScopeKind::Bounded30M => "±30M",
            ScopeKind::Unbounded => "Unbounded",
            ScopeKind::OriginOnlyTurbo => "Spawn (0, 0) turbo",
            ScopeKind::OriginOnlyExact => "Spawn (0, 0) exhaustive",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BiomeRuleConfig {
    pub min_area: Option<u64>,
    pub keep_hunting_past_wr: bool,
    pub sample_y: Option<i32>,
    pub priority_boost: u32,
    #[serde(default)]
    pub coarse_ratio: Option<f32>,
}

impl BiomeRuleConfig {
    pub fn is_default(&self) -> bool {
        self.min_area.is_none()
            && !self.keep_hunting_past_wr
            && self.sample_y.is_none()
            && self.priority_boost <= 1
            && self.coarse_ratio.is_none()
    }

    pub fn from_engine(r: &BiomeRule) -> Self {
        Self {
            min_area: r.min_area,
            keep_hunting_past_wr: r.keep_hunting_past_wr,
            sample_y: r.sample_y,
            priority_boost: r.priority_boost,
            coarse_ratio: r.coarse_ratio,
        }
    }

    pub fn to_engine(&self) -> BiomeRule {
        BiomeRule {
            min_area: self.min_area,
            keep_hunting_past_wr: self.keep_hunting_past_wr,
            sample_y: self.sample_y,
            priority_boost: self.priority_boost,
            coarse_ratio: self.coarse_ratio,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChannelTuningConfig {
    pub q_max: Option<f32>,
    #[serde(default)]
    pub q_w0: Option<f32>,
    #[serde(default)]
    pub q_w1: Option<f32>,
    pub hi_cut: Option<f32>,
    pub lo_cut: Option<f32>,
    pub sum_min: Option<f32>,
    pub ab01_min: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
}

impl ChannelTuningConfig {
    pub fn is_default(&self) -> bool {
        self.q_max.is_none()
            && self.q_w0.is_none()
            && self.q_w1.is_none()
            && self.hi_cut.is_none()
            && self.lo_cut.is_none()
            && self.sum_min.is_none()
            && self.ab01_min.is_none()
            && self.top_k.is_none()
    }

    pub fn from_engine(t: &ChannelTuning) -> Self {
        Self {
            q_max: t.q_max,
            q_w0: t.q_w0,
            q_w1: t.q_w1,
            hi_cut: t.hi_cut,
            lo_cut: t.lo_cut,
            sum_min: t.sum_min,
            ab01_min: t.ab01_min,
            top_k: t.top_k,
        }
    }

    pub fn to_engine(&self) -> ChannelTuning {
        ChannelTuning {
            q_max: self.q_max,
            q_w0: self.q_w0,
            q_w1: self.q_w1,
            hi_cut: self.hi_cut,
            lo_cut: self.lo_cut,
            sum_min: self.sum_min,
            ab01_min: self.ab01_min,
            top_k: self.top_k,
        }
    }
}

/// Complete serializable mirror of every live `UlbConfig` Stage-0..Stage-6 gate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UlbTuningConfig {
    pub q_max: f32,
    pub w0: f32,
    pub w1: f32,
    pub w2: f32,
    pub gate_0a: f32,
    pub s8_0a: f32,
    pub min_a01_c128: u32,
    pub min_a01: u32,
    pub min_a04: u32,
    pub gate_0b: f32,
    pub s8_0b: f32,
    pub min_b01_c128: u32,
    pub min_b01: u32,
    pub min_b04: u32,
    pub min_ab_sum: u32,
    pub min_coll_cnt: u32,
    pub min_report_area: u64,
}

impl UlbTuningConfig {
    pub fn from_ulb(c: UlbConfig) -> Self {
        Self {
            q_max: c.q_max,
            w0: c.w0,
            w1: c.w1,
            w2: c.w2,
            gate_0a: c.gate_0a,
            s8_0a: c.s8_0a,
            min_a01_c128: c.min_a01_c128,
            min_a01: c.min_a01,
            min_a04: c.min_a04,
            gate_0b: c.gate_0b,
            s8_0b: c.s8_0b,
            min_b01_c128: c.min_b01_c128,
            min_b01: c.min_b01,
            min_b04: c.min_b04,
            min_ab_sum: c.min_ab_sum,
            min_coll_cnt: c.min_coll_cnt,
            min_report_area: c.min_report_area,
        }
    }

    pub fn from_preset_name(name: &str) -> Self {
        let cfg = match name {
            "wr" => UlbConfig::wr(),
            "wide" => UlbConfig::wide(),
            _ => UlbConfig::white_whale(),
        };
        Self::from_ulb(cfg)
    }

    pub fn to_ulb(self, name: &'static str) -> UlbConfig {
        UlbConfig {
            name,
            q_max: self.q_max.max(0.05),
            w0: self.w0.max(0.0),
            w1: self.w1.max(0.0),
            w2: self.w2.max(0.0),
            gate_0a: self.gate_0a,
            s8_0a: self.s8_0a,
            min_a01_c128: self.min_a01_c128,
            min_a01: self.min_a01,
            min_a04: self.min_a04,
            gate_0b: self.gate_0b,
            s8_0b: self.s8_0b,
            min_b01_c128: self.min_b01_c128,
            min_b01: self.min_b01,
            min_b04: self.min_b04,
            min_ab_sum: self.min_ab_sum,
            min_coll_cnt: self.min_coll_cnt,
            min_report_area: self.min_report_area,
        }
    }
}

impl Default for UlbTuningConfig {
    fn default() -> Self {
        Self::from_ulb(UlbConfig::white_whale())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchPreset {
    pub id: String,
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub builtin: bool,
    pub engine: EngineMode,
    pub large_biomes: bool,
    pub scope: ScopeKind,
    /// Empty means All 56 Overworld biomes.
    pub selected_biomes: Vec<String>,
    #[serde(default)]
    pub biome_rules: BTreeMap<String, BiomeRuleConfig>,
    #[serde(default)]
    pub channel_tuning: BTreeMap<String, ChannelTuningConfig>,
    #[serde(default)]
    pub ulb_preset: String,
    #[serde(default)]
    pub ulb_tuning: Option<UlbTuningConfig>,
}

pub fn builtin_presets() -> Vec<SearchPreset> {
    let mut forest_rules = BTreeMap::new();
    forest_rules.insert(
        "forest".to_string(),
        BiomeRuleConfig {
            min_area: Some(1_500_000_000),
            keep_hunting_past_wr: true,
            sample_y: None,
            priority_boost: 4,
            coarse_ratio: None,
        },
    );

    let mut ultra_ulb = UlbTuningConfig::from_ulb(UlbConfig::wr());
    ultra_ulb.q_max = 0.85;
    ultra_ulb.min_a04 = 44;
    ultra_ulb.min_ab_sum = 92;
    ultra_ulb.min_report_area = 200_000_000;

    vec![
        SearchPreset {
            id: "builtin_ulb_wr".into(),
            name: "Mushroom · WR turbo (p < 1.15)".into(),
            description: "Fast 200M+ ULB Mushroom Whale preset: Stage-0 p < 1.15, A04 ≥ 40, A+B ≥ 89, ≥ 175M.".into(),
            tag: "ULB".into(),
            builtin: true,
            engine: EngineMode::UlbMushroom,
            large_biomes: true,
            scope: ScopeKind::Unbounded,
            selected_biomes: vec!["mushroom_fields".into()],
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "wr".into(),
            ulb_tuning: Some(UlbTuningConfig::from_ulb(UlbConfig::wr())),
        },
        SearchPreset {
            id: "builtin_ulb_whale".into(),
            name: "Mushroom · white whale (p < 1.50)".into(),
            description: "Calibrated 100% recall on all 200M+ ULB leaderboard records: p < 1.50, A04 ≥ 40, A+B ≥ 86.".into(),
            tag: "ULB".into(),
            builtin: true,
            engine: EngineMode::UlbMushroom,
            large_biomes: true,
            scope: ScopeKind::Unbounded,
            selected_biomes: vec!["mushroom_fields".into()],
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "whale".into(),
            ulb_tuning: Some(UlbTuningConfig::from_ulb(UlbConfig::white_whale())),
        },
        SearchPreset {
            id: "builtin_ulb_wide".into(),
            name: "Mushroom · wide recall".into(),
            description: "Maximum recall across all 40 official ULB records: p < 1.50, gate_0a -12.0, A04 ≥ 35, ≥ 165M.".into(),
            tag: "ULB".into(),
            builtin: true,
            engine: EngineMode::UlbMushroom,
            large_biomes: true,
            scope: ScopeKind::Unbounded,
            selected_biomes: vec!["mushroom_fields".into()],
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "wide".into(),
            ulb_tuning: Some(UlbTuningConfig::from_ulb(UlbConfig::wide())),
        },
        SearchPreset {
            id: "builtin_ulb_ultra".into(),
            name: "Mushroom · ultra-fast (p < 0.85)".into(),
            description: "Tight Stage-0 phase gate (p < 0.85) + A04 ≥ 44 + ≥ 200M report floor for maximum GPU B/s.".into(),
            tag: "ULB".into(),
            builtin: true,
            engine: EngineMode::UlbMushroom,
            large_biomes: true,
            scope: ScopeKind::Unbounded,
            selected_biomes: vec!["mushroom_fields".into()],
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "wr".into(),
            ulb_tuning: Some(ultra_ulb),
        },
        SearchPreset {
            id: "builtin_fleet_sb_all".into(),
            name: "All biomes · Default world".into(),
            description: "Full 7-channel RTX Fleet across all 56 Overworld biomes inside ±30M world border.".into(),
            tag: "FLEET".into(),
            builtin: true,
            engine: EngineMode::Fleet,
            large_biomes: false,
            scope: ScopeKind::Bounded30M,
            selected_biomes: Vec::new(),
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "whale".into(),
            ulb_tuning: None,
        },
        SearchPreset {
            id: "builtin_fleet_lb_all".into(),
            name: "All biomes · Large Biomes".into(),
            description: "Full 7-channel RTX Fleet for Large Biomes (±30M) with LB-calibrated Stage-0 & AB01 gates.".into(),
            tag: "FLEET".into(),
            builtin: true,
            engine: EngineMode::Fleet,
            large_biomes: true,
            scope: ScopeKind::Bounded30M,
            selected_biomes: Vec::new(),
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "whale".into(),
            ulb_tuning: None,
        },
        SearchPreset {
            id: "builtin_origin_turbo".into(),
            name: "All biomes · at spawn (0, 0)".into(),
            description: "Dedicated PTX yo-gated (0, 0) sweep (~197 B/s on RTX 5080) skipping 331×331 grid scan.".into(),
            tag: "(0,0)".into(),
            builtin: true,
            engine: EngineMode::Fleet,
            large_biomes: false,
            scope: ScopeKind::OriginOnlyTurbo,
            selected_biomes: Vec::new(),
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "whale".into(),
            ulb_tuning: None,
        },
        SearchPreset {
            id: "builtin_giant_forest".into(),
            name: "Giant Forest ≥ 1.5B · Large Biomes".into(),
            description: "Large Biomes Forest hunt that ignores everything under 1.5B blocks and keeps hunting past WR.".into(),
            tag: "SNIPER".into(),
            builtin: true,
            engine: EngineMode::Fleet,
            large_biomes: true,
            scope: ScopeKind::Bounded30M,
            selected_biomes: vec!["forest".into()],
            biome_rules: forest_rules,
            channel_tuning: BTreeMap::new(),
            ulb_preset: "whale".into(),
            ulb_tuning: None,
        },
        SearchPreset {
            id: "builtin_caves_lb".into(),
            name: "Caves · Large Biomes".into(),
            description: "Focused hunt on Dripstone Caves, Lush Caves, and Deep Dark in Large Biomes.".into(),
            tag: "CAVES".into(),
            builtin: true,
            engine: EngineMode::Fleet,
            large_biomes: true,
            scope: ScopeKind::Bounded30M,
            selected_biomes: vec!["dripstone_caves".into(), "lush_caves".into(), "deep_dark".into()],
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            ulb_preset: "whale".into(),
            ulb_tuning: None,
        },
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EngineMode {
    Fleet,
    UlbMushroom,
}

impl EngineMode {
    pub fn label(self) -> &'static str {
        match self {
            EngineMode::Fleet => "Standard",
            EngineMode::UlbMushroom => "Mushroom specialist",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionStatus {
    Running,
    Paused,
    Stopped,
    Completed,
    Imported,
    Failed(String),
}

impl SessionStatus {
    pub fn label(&self) -> &'static str {
        match self {
            SessionStatus::Running => "RUNNING",
            SessionStatus::Paused => "PAUSED",
            SessionStatus::Stopped => "STOPPED",
            SessionStatus::Completed => "COMPLETED",
            SessionStatus::Imported => "IMPORTED",
            SessionStatus::Failed(_) => "FAILED",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionConfig {
    pub engine: EngineMode,
    pub large_biomes: bool,
    pub unbounded: bool,
    #[serde(default)]
    pub scope: Option<ScopeKind>,
    /// Empty means "All 56 Overworld biomes".
    pub selected_biomes: Vec<String>,
    #[serde(default)]
    pub biome_rules: BTreeMap<String, BiomeRuleConfig>,
    #[serde(default)]
    pub channel_tuning: BTreeMap<String, ChannelTuningConfig>,
    /// Canonical base seed (`0` = shared canonical permutation stream for seamless dedup).
    pub base_seed: u64,
    pub range_start: u64,
    pub range_end: Option<u64>,
    pub auto_skip_searched: bool,
    pub ulb_preset: String,
    #[serde(default)]
    pub ulb_tuning: Option<UlbTuningConfig>,
    pub gpu_indices: Vec<usize>,
    pub cpu_threads: usize,
    pub slice_secs: f64,
}

impl SessionConfig {
    pub fn resolved_scope(&self) -> ScopeKind {
        self.scope.unwrap_or(if self.unbounded {
            ScopeKind::Unbounded
        } else {
            ScopeKind::Bounded30M
        })
    }

    /// Deterministic fingerprint of all search-space & filtering parameters that affect
    /// whether a previously scanned seed range is still valid to skip.
    ///
    /// Changing biomes, coarse ratio, min size, Y level, GPU gates, or ULB tuning yields a
    /// distinct fingerprint so prior coverage from different settings is never wrongly skipped.
    /// Hardware settings (`gpu_indices`, `cpu_threads`, `slice_secs`) and range bounds are excluded.
    pub fn search_fingerprint(&self) -> u64 {
        struct Fnv(u64);
        impl Fnv {
            fn bytes(&mut self, bytes: &[u8]) {
                for &b in bytes {
                    self.0 ^= b as u64;
                    self.0 = self.0.wrapping_mul(0x00000100000001b3);
                }
            }
            fn u64(&mut self, v: u64) {
                self.bytes(&v.to_le_bytes());
            }
            fn str(&mut self, s: &str) {
                self.u64(s.len() as u64);
                self.bytes(s.as_bytes());
            }
            fn opt_f32(&mut self, v: Option<f32>) {
                match v {
                    None => self.u64(0),
                    Some(x) => {
                        self.u64(1);
                        self.u64((x as f64 * 1_000_000.0).round() as i64 as u64);
                    }
                }
            }
            fn opt_u64(&mut self, v: Option<u64>) {
                match v {
                    None => self.u64(0),
                    Some(x) => {
                        self.u64(1);
                        self.u64(x);
                    }
                }
            }
        }

        let mut h = Fnv(0xcbf29ce484222325);
        h.u64(match self.engine {
            EngineMode::Fleet => 1,
            EngineMode::UlbMushroom => 2,
        });
        h.u64(self.large_biomes as u64);
        h.u64(match self.resolved_scope() {
            ScopeKind::Bounded30M => 1,
            ScopeKind::Unbounded => 2,
            ScopeKind::OriginOnlyTurbo => 3,
            ScopeKind::OriginOnlyExact => 4,
        });
        h.u64(self.base_seed);

        match self.engine {
            EngineMode::UlbMushroom => {
                let ut = self
                    .ulb_tuning
                    .unwrap_or_else(|| UlbTuningConfig::from_preset_name(&self.ulb_preset));
                let eff_min = self
                    .biome_rules
                    .get("mushroom_fields")
                    .and_then(|r| r.min_area)
                    .unwrap_or(ut.min_report_area);
                h.opt_f32(Some(ut.q_max));
                h.opt_f32(Some(ut.w0));
                h.opt_f32(Some(ut.w1));
                h.opt_f32(Some(ut.w2));
                h.opt_f32(Some(ut.gate_0a));
                h.opt_f32(Some(ut.s8_0a));
                h.u64(ut.min_a01_c128 as u64);
                h.u64(ut.min_a01 as u64);
                h.u64(ut.min_a04 as u64);
                h.opt_f32(Some(ut.gate_0b));
                h.opt_f32(Some(ut.s8_0b));
                h.u64(ut.min_b01_c128 as u64);
                h.u64(ut.min_b01 as u64);
                h.u64(ut.min_b04 as u64);
                h.u64(ut.min_ab_sum as u64);
                h.u64(ut.min_coll_cnt as u64);
                h.u64(eff_min);
            }
            EngineMode::Fleet => {
                let mut biomes = self.selected_biomes.clone();
                biomes.sort();
                biomes.dedup();
                h.u64(biomes.len() as u64);
                for b in &biomes {
                    h.str(b);
                }
                for (slug, r) in &self.biome_rules {
                    if r.is_default() {
                        continue;
                    }
                    h.str(slug);
                    h.opt_u64(r.min_area);
                    h.u64(r.keep_hunting_past_wr as u64);
                    h.opt_u64(r.sample_y.map(|y| y as i64 as u64));
                    h.u64(r.priority_boost.max(1) as u64);
                    h.opt_f32(r.coarse_ratio);
                }
                h.u64(0x5555_AAAA);
                for (ch, t) in &self.channel_tuning {
                    if t.is_default() {
                        continue;
                    }
                    h.str(ch);
                    h.opt_f32(t.q_max);
                    h.opt_f32(t.q_w0);
                    h.opt_f32(t.q_w1);
                    h.opt_f32(t.hi_cut);
                    h.opt_f32(t.lo_cut);
                    h.opt_f32(t.sum_min);
                    h.opt_f32(t.ab01_min);
                    h.opt_u64(t.top_k.map(|k| k as u64));
                }
            }
        }
        h.0
    }

    /// Concise human-readable label for this coverage bucket in the History ledger.
    pub fn coverage_label(&self) -> String {
        let stream = if self.base_seed == 0 {
            "shared stream".to_string()
        } else {
            format!("base {}", self.base_seed as i64)
        };
        match self.engine {
            EngineMode::UlbMushroom => {
                let ut = self
                    .ulb_tuning
                    .unwrap_or_else(|| UlbTuningConfig::from_preset_name(&self.ulb_preset));
                format!("Mushroom specialist · p<{:.2} · {stream}", ut.q_max)
            }
            EngineMode::Fleet => {
                let b_lbl = match self.selected_biomes.len() {
                    0 => "All 56 biomes".to_string(),
                    1 => crate::biomes::find_biome(&self.selected_biomes[0])
                        .map_or_else(|| self.selected_biomes[0].clone(), |b| b.name.to_string()),
                    n => format!("{n} biomes"),
                };
                let mut extras = Vec::new();
                let n_rules = self.biome_rules.values().filter(|r| !r.is_default()).count();
                if n_rules > 0 {
                    if n_rules == 1 {
                        if let Some(r) = self.biome_rules.values().find(|r| !r.is_default()) {
                            if let Some(cr) = r.coarse_ratio {
                                extras.push(format!("c{cr:.2}"));
                            }
                            if let Some(m) = r.min_area {
                                extras.push(format!("≥{:.1}M", m as f64 / 1e6));
                            }
                        }
                    } else {
                        extras.push(format!("{n_rules} rules"));
                    }
                }
                let chs: Vec<&str> = self
                    .channel_tuning
                    .iter()
                    .filter(|(_, c)| !c.is_default())
                    .map(|(k, _)| k.as_str())
                    .collect();
                if !chs.is_empty() {
                    extras.push(format!("{} gates", chs.join("+")));
                }
                let tail = if extras.is_empty() {
                    String::new()
                } else {
                    format!(" · {}", extras.join(" "))
                };
                format!(
                    "{b_lbl} · {} · {}{tail} · {stream}",
                    if self.large_biomes { "Large Biomes" } else { "Default" },
                    self.resolved_scope().short_label(),
                )
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelCoverage {
    pub channel: String,
    pub raw_seeds: u64,
    pub intervals: Vec<(u64, u64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordedFind {
    pub biome_slug: String,
    pub biome_name: String,
    pub large_biomes: bool,
    pub is_origin: bool,
    pub is_wr: bool,
    pub area: u64,
    pub wr_target: u64,
    pub pct: f64,
    pub seed: i64,
    pub x: i64,
    pub z: i64,
    pub y: i32,
    pub width: i64,
    pub height: i64,
    pub found_at_secs: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchSession {
    pub id: u64,
    pub name: String,
    pub started_at_unix: u64,
    pub ended_at_unix: Option<u64>,
    pub elapsed_secs: f64,
    pub status: SessionStatus,
    pub config: SessionConfig,
    pub total_raw_seeds: u64,
    pub peak_bps: f64,
    pub avg_bps: f64,
    pub wrs_broken: usize,
    pub biomes_found: usize,
    pub channel_coverage: Vec<ChannelCoverage>,
    pub finds: Vec<RecordedFind>,
    pub log_path: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SearchHistory {
    pub next_id: u64,
    pub sessions: Vec<SearchSession>,
    #[serde(default)]
    pub custom_presets: Vec<SearchPreset>,
}

#[derive(Clone, Debug)]
pub struct CoverageGroupSummary {
    pub label: String,
    pub session_count: usize,
    pub channels: Vec<(String, Vec<(u64, u64)>, u64, u64)>, // (name, merged_intervals, unique_seeds, next_unsearched)
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl SearchHistory {
    pub fn load_default() -> Self {
        let mut h = Self::load_from(Path::new(HISTORY_FILE));
        // Any session left marked Running/Paused from a prior crash becomes Stopped cleanly.
        let mut dirty = false;
        for s in &mut h.sessions {
            if matches!(s.status, SessionStatus::Running | SessionStatus::Paused) {
                s.status = SessionStatus::Stopped;
                if s.ended_at_unix.is_none() {
                    s.ended_at_unix = Some(now_unix());
                }
                dirty = true;
            }
        }
        if h.next_id == 0 {
            h.next_id = h.sessions.iter().map(|s| s.id).max().unwrap_or(0) + 1;
        }
        if dirty {
            let _ = h.save_default();
        }
        h
    }

    pub fn load_from(path: &Path) -> Self {
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(parsed) = serde_json::from_str::<Self>(&raw) {
                return parsed;
            }
        }
        Self {
            next_id: 1,
            sessions: Vec::new(),
            custom_presets: Vec::new(),
        }
    }

    pub fn all_presets(&self) -> Vec<SearchPreset> {
        let mut out = builtin_presets();
        out.extend(self.custom_presets.iter().cloned());
        out
    }

    pub fn upsert_preset(&mut self, mut preset: SearchPreset) -> String {
        preset.builtin = false;
        if preset.id.trim().is_empty() || preset.id.starts_with("builtin_") {
            preset.id = format!("custom_{}_{}", now_unix(), self.custom_presets.len() + 1);
        }
        if preset.tag.trim().is_empty() {
            preset.tag = "CUSTOM".to_string();
        }
        let id = preset.id.clone();
        if let Some(existing) = self.custom_presets.iter_mut().find(|p| p.id == id) {
            *existing = preset;
        } else {
            self.custom_presets.push(preset);
        }
        let _ = self.save_default();
        id
    }

    pub fn delete_preset(&mut self, preset_id: &str) -> bool {
        let before = self.custom_presets.len();
        self.custom_presets.retain(|p| p.id != preset_id);
        let removed = self.custom_presets.len() != before;
        if removed {
            let _ = self.save_default();
        }
        removed
    }

    pub fn save_default(&self) -> Result<(), String> {
        self.save_to(Path::new(HISTORY_FILE))
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| format!("Serialize error: {}", e))?;
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        std::fs::write(&tmp, json.as_bytes()).map_err(|e| format!("Write error: {}", e))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("Rename error: {}", e))?;
        Ok(())
    }

    pub fn alloc_session_id(&mut self) -> u64 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        id
    }

    pub fn begin_session(&mut self, name: String, config: SessionConfig, log_path: String) -> u64 {
        let id = self.alloc_session_id();
        let sess = SearchSession {
            id,
            name,
            started_at_unix: now_unix(),
            ended_at_unix: None,
            elapsed_secs: 0.0,
            status: SessionStatus::Running,
            config,
            total_raw_seeds: 0,
            peak_bps: 0.0,
            avg_bps: 0.0,
            wrs_broken: 0,
            biomes_found: 0,
            channel_coverage: Vec::new(),
            finds: Vec::new(),
            log_path,
        };
        self.sessions.insert(0, sess);
        let _ = self.save_default();
        id
    }

    /// Sync live telemetry snapshot into the active session record.
    pub fn update_session_from_snapshot(
        &mut self,
        session_id: u64,
        snap: &LiveSearchSnapshot,
        peak_bps: f64,
        finalize: bool,
    ) {
        let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) else {
            return;
        };
        sess.elapsed_secs = snap.elapsed_secs;
        sess.total_raw_seeds = snap.tot_raw;
        sess.avg_bps = snap.agg_bps;
        sess.peak_bps = sess.peak_bps.max(peak_bps).max(snap.inst_bps).max(snap.agg_bps);
        sess.wrs_broken = snap.wr_broken + snap.orig_wr_broken;
        sess.biomes_found = snap.populated;

        sess.channel_coverage = snap
            .channels
            .iter()
            .map(|c| ChannelCoverage {
                channel: c.name.clone(),
                raw_seeds: c.raw_seeds,
                intervals: merge_intervals(c.covered_intervals.clone()),
            })
            .collect();

        // Merge live biome leaders + event hits into deduplicated session finds.
        let mut best_map: HashMap<(String, bool), RecordedFind> = HashMap::new();
        for f in &sess.finds {
            best_map.insert((f.biome_slug.clone(), f.is_origin), f.clone());
        }
        for b in &snap.biomes {
            if b.area > 0 {
                let key = (b.slug.clone(), false);
                let replace = best_map.get(&key).map_or(true, |old| b.area > old.area);
                if replace {
                    best_map.insert(
                        key,
                        RecordedFind {
                            biome_slug: b.slug.clone(),
                            biome_name: b.name.clone(),
                            large_biomes: snap.large_biomes,
                            is_origin: false,
                            is_wr: b.is_wr,
                            area: b.area,
                            wr_target: b.wr,
                            pct: b.pct,
                            seed: b.seed,
                            x: b.x,
                            z: b.z,
                            y: b.y,
                            width: b.width,
                            height: b.height,
                            found_at_secs: b.found_at_secs,
                        },
                    );
                }
            }
            if b.orig_area > 0 {
                let key = (b.slug.clone(), true);
                let replace = best_map.get(&key).map_or(true, |old| b.orig_area > old.area);
                if replace {
                    best_map.insert(
                        key,
                        RecordedFind {
                            biome_slug: b.slug.clone(),
                            biome_name: b.name.clone(),
                            large_biomes: snap.large_biomes,
                            is_origin: true,
                            is_wr: b.orig_is_wr,
                            area: b.orig_area,
                            wr_target: b.wr_orig,
                            pct: b.orig_pct,
                            seed: b.orig_seed,
                            x: 0,
                            z: 0,
                            y: b.orig_y,
                            width: 0,
                            height: 0,
                            found_at_secs: b.orig_found_at_secs,
                        },
                    );
                }
            }
        }
        let mut finds: Vec<RecordedFind> = best_map.into_values().collect();
        finds.sort_by(|a, b| b.pct.total_cmp(&a.pct).then_with(|| b.area.cmp(&a.area)));
        sess.finds = finds;

        sess.status = match &snap.phase {
            SearchPhase::Running | SearchPhase::Initializing | SearchPhase::Compiling => {
                if finalize {
                    SessionStatus::Stopped
                } else {
                    SessionStatus::Running
                }
            }
            SearchPhase::Paused => SessionStatus::Paused,
            SearchPhase::Completed => SessionStatus::Completed,
            SearchPhase::Stopped | SearchPhase::Stopping | SearchPhase::Idle => SessionStatus::Stopped,
            SearchPhase::Error(e) => SessionStatus::Failed(e.clone()),
        };

        if finalize {
            sess.ended_at_unix = Some(now_unix());
        }
        let _ = self.save_default();
    }

    pub fn delete_session(&mut self, id: u64) {
        self.sessions.retain(|s| s.id != id);
        let _ = self.save_default();
    }

    /// Collect and merge ALL previously searched intervals matching `cfg`'s exact search fingerprint.
    pub fn covered_intervals(&self, cfg: &SessionConfig, channel: &str) -> Vec<(u64, u64)> {
        let target_fp = cfg.search_fingerprint();
        let mut all = Vec::new();
        for s in &self.sessions {
            if s.config.search_fingerprint() == target_fp {
                for cov in &s.channel_coverage {
                    if cov.channel == channel {
                        all.extend_from_slice(&cov.intervals);
                    }
                }
            }
        }
        merge_intervals(all)
    }

    /// Compute exact unsearched intervals for every requested channel given a config, range & auto-skip.
    pub fn plan_channel_intervals(
        &self,
        cfg: &SessionConfig,
        channels: &[String],
        range_start: u64,
        range_end: Option<u64>,
        auto_skip: bool,
    ) -> HashMap<String, Vec<(u64, u64)>> {
        let req_end = range_end.unwrap_or(u64::MAX);
        let mut plan = HashMap::new();
        for ch in channels {
            if auto_skip {
                let cov = self.covered_intervals(cfg, ch);
                let rem = subtract_intervals((range_start, req_end), &cov);
                plan.insert(ch.clone(), rem);
            } else if range_start < req_end {
                plan.insert(ch.clone(), vec![(range_start, req_end)]);
            } else {
                plan.insert(ch.clone(), Vec::new());
            }
        }
        plan
    }

    /// Preview how many seeds are already covered & overlapping across the given channels for `cfg`.
    pub fn preview_dedup(
        &self,
        cfg: &SessionConfig,
        channels: &[String],
        range_start: u64,
        range_end: Option<u64>,
    ) -> (u64, u64, u64) {
        let mut total_prior = 0u64;
        let mut total_overlap = 0u64;
        let mut max_next_unsearched = range_start;
        for ch in channels {
            let cov = self.covered_intervals(cfg, ch);
            total_prior = total_prior.saturating_add(total_covered_seeds(&cov));
            let next_u = next_unsearched_offset(range_start, &cov);
            if next_u > max_next_unsearched {
                max_next_unsearched = next_u;
            }
            if let Some(re) = range_end {
                total_overlap = total_overlap.saturating_add(overlap_seeds((range_start, re), &cov));
            } else {
                let ov = overlap_seeds((range_start, u64::MAX), &cov);
                total_overlap = total_overlap.saturating_add(ov);
            }
        }
        (total_prior, total_overlap, max_next_unsearched)
    }

    pub fn all_coverage_groups(&self) -> Vec<CoverageGroupSummary> {
        let mut groups: BTreeMap<u64, (String, usize, BTreeMap<String, Vec<(u64, u64)>>)> =
            BTreeMap::new();
        for s in &self.sessions {
            if s.channel_coverage.is_empty() {
                continue;
            }
            let fp = s.config.search_fingerprint();
            let entry = groups
                .entry(fp)
                .or_insert_with(|| (s.config.coverage_label(), 0, BTreeMap::new()));
            entry.1 += 1;
            for cov in &s.channel_coverage {
                entry
                    .2
                    .entry(cov.channel.clone())
                    .or_default()
                    .extend_from_slice(&cov.intervals);
            }
        }
        groups
            .into_iter()
            .map(|(_fingerprint, (label, session_count, ch_map))| {
                let channels = ch_map
                    .into_iter()
                    .map(|(ch, ivs)| {
                        let merged = merge_intervals(ivs);
                        let uniq = total_covered_seeds(&merged);
                        let next_u = next_unsearched_offset(0, &merged);
                        (ch, merged, uniq, next_u)
                    })
                    .collect();
                CoverageGroupSummary {
                    label,
                    session_count,
                    channels,
                }
            })
            .collect()
    }

    /// Global best recorded find for a biome across all history sessions (for UI badges & Unbeaten WR filter).
    pub fn best_find_for_biome(&self, slug: &str, large_biomes: bool, is_origin: bool) -> Option<&RecordedFind> {
        self.sessions
            .iter()
            .flat_map(|s| s.finds.iter())
            .filter(|f| f.biome_slug == slug && f.large_biomes == large_biomes && f.is_origin == is_origin)
            .max_by_key(|f| f.area)
    }

    pub fn total_unique_seeds_all(&self) -> u64 {
        self.all_coverage_groups()
            .iter()
            .flat_map(|g| g.channels.iter())
            .map(|(_, _, uniq, _)| *uniq)
            .fold(0u64, |a, b| a.saturating_add(b))
    }

    /// Import an existing `mycelium fleet` or `mycelium ulb` log file into history!
    pub fn import_log_file(&mut self, path: &Path) -> Result<(u64, usize), String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let mut best_map: HashMap<(String, bool, bool), RecordedFind> = HashMap::new();
        let mut detected_large = true;
        let mut is_ulb = false;

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("NEW_BEST ")
                || trimmed.starts_with("NEW_WR ")
                || trimmed.starts_with("NEW_ORIG_BEST ")
                || trimmed.starts_with("NEW_ORIG_WR ")
            {
                let is_orig = trimmed.starts_with("NEW_ORIG_");
                let mut slug = "";
                let mut lb = true;
                let mut y = 256i32;
                let mut seed = 0i64;
                let mut x = 0i64;
                let mut z = 0i64;
                let mut area = 0u64;
                let mut w = 0i64;
                let mut h = 0i64;
                let mut t = 0.0f64;
                for tok in trimmed.split_whitespace().skip(1) {
                    if let Some((k, v)) = tok.split_once('=') {
                        match k {
                            "biome" => slug = v,
                            "lb" => lb = v == "true",
                            "y" => y = v.parse().unwrap_or(256),
                            "seed" => seed = v.parse().unwrap_or(0),
                            "x" => x = v.parse().unwrap_or(0),
                            "z" => z = v.parse().unwrap_or(0),
                            "area" => area = v.parse().unwrap_or(0),
                            "dims" => {
                                if let Some((ws, hs)) = v.split_once('x') {
                                    w = ws.parse().unwrap_or(0);
                                    h = hs.parse().unwrap_or(0);
                                }
                            }
                            "t" => t = v.trim_end_matches('s').parse().unwrap_or(0.0),
                            _ => {}
                        }
                    }
                }
                if area == 0 {
                    continue;
                }
                detected_large = lb;
                if let Some(spec) = find_biome(slug) {
                    let wr = spec.wr_target(lb, is_orig);
                    let key = (spec.slug.to_string(), lb, is_orig);
                    let replace = best_map.get(&key).map_or(true, |old| area > old.area);
                    if replace {
                        best_map.insert(
                            key,
                            RecordedFind {
                                biome_slug: spec.slug.to_string(),
                                biome_name: spec.name.to_string(),
                                large_biomes: lb,
                                is_origin: is_orig,
                                is_wr: area > wr,
                                area,
                                wr_target: wr,
                                pct: 100.0 * (area as f64) / (wr.max(1) as f64),
                                seed,
                                x,
                                z,
                                y,
                                width: w,
                                height: h,
                                found_at_secs: t,
                            },
                        );
                    }
                }
            } else if trimmed.contains("seed=") && trimmed.contains("area=") {
                // ULB log line format
                is_ulb = true;
                let mut seed = 0i64;
                let mut x = 0i64;
                let mut z = 0i64;
                let mut area = 0u64;
                for tok in trimmed.split_whitespace() {
                    if let Some((k, v)) = tok.split_once('=') {
                        match k {
                            "seed" => seed = v.parse().unwrap_or(0),
                            "x" => x = v.parse().unwrap_or(0),
                            "z" => z = v.parse().unwrap_or(0),
                            "area" => area = v.parse().unwrap_or(0),
                            _ => {}
                        }
                    }
                }
                if area > 0 {
                    let spec = find_biome("mushroom_fields").unwrap();
                    let wr = spec.wr_lb;
                    let key = ("mushroom_fields".to_string(), true, false);
                    if best_map.get(&key).map_or(true, |old| area > old.area) {
                        best_map.insert(
                            key,
                            RecordedFind {
                                biome_slug: "mushroom_fields".to_string(),
                                biome_name: "Mushroom Fields".to_string(),
                                large_biomes: true,
                                is_origin: false,
                                is_wr: area > wr,
                                area,
                                wr_target: wr,
                                pct: 100.0 * (area as f64) / (wr.max(1) as f64),
                                seed,
                                x,
                                z,
                                y: 256,
                                width: 0,
                                height: 0,
                                found_at_secs: 0.0,
                            },
                        );
                    }
                }
            }
        }

        if best_map.is_empty() {
            return Err(format!("No verified mycelium finds found in {}", path.display()));
        }

        let mut finds: Vec<RecordedFind> = best_map.into_values().collect();
        finds.sort_by(|a, b| b.pct.total_cmp(&a.pct).then_with(|| b.area.cmp(&a.area)));
        let n_finds = finds.len();
        let wrs = finds.iter().filter(|f| f.is_wr).count();
        let id = self.alloc_session_id();
        let fname = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());

        self.sessions.insert(
            0,
            SearchSession {
                id,
                name: format!("Imported · {}", fname),
                started_at_unix: now_unix(),
                ended_at_unix: Some(now_unix()),
                elapsed_secs: 0.0,
                status: SessionStatus::Imported,
                config: SessionConfig {
                    engine: if is_ulb { EngineMode::UlbMushroom } else { EngineMode::Fleet },
                    large_biomes: detected_large,
                    unbounded: is_ulb,
                    scope: Some(if is_ulb { ScopeKind::Unbounded } else { ScopeKind::Bounded30M }),
                    selected_biomes: if is_ulb {
                        vec!["mushroom_fields".to_string()]
                    } else {
                        Vec::new()
                    },
                    biome_rules: BTreeMap::new(),
                    channel_tuning: BTreeMap::new(),
                    base_seed: 0,
                    range_start: 0,
                    range_end: None,
                    auto_skip_searched: true,
                    ulb_preset: "whale".to_string(),
                    ulb_tuning: None,
                    gpu_indices: Vec::new(),
                    cpu_threads: 8,
                    slice_secs: 15.0,
                },
                total_raw_seeds: 0,
                peak_bps: 0.0,
                avg_bps: 0.0,
                wrs_broken: wrs,
                biomes_found: n_finds,
                channel_coverage: Vec::new(),
                finds,
                log_path: path.display().to_string(),
            },
        );
        let _ = self.save_default();
        Ok((id, n_finds))
    }
}
