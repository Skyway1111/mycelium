//! New Search screen: search setup form, seed range with cross-session dedup, and the biome picker
//! (with per-biome rules and GPU gate overrides for power users).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::{self, Receiver};

use eframe::egui::{self, Align, Color32, CornerRadius, Layout, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};

use crate::biomes::{find_biome, wr_override_count, BiomeSpec, ALL_BIOMES};
use crate::engine_control::merge_intervals;
use crate::fleet::{default_channel_tuning, preview_fleet_channels, primary_channel_for_biome};
use crate::sniper::{all_sniper_profiles, sniper_profile, SniperProfile};
use crate::wr_sync::{
    pick_spreadsheet_file, reset_wrs_to_defaults, scan_and_apply_source, WrSheetTarget,
    WrSyncReport, OFFICIAL_SPREADSHEET_URL,
};
use crate::gui::history::{
    BiomeRuleConfig, ChannelTuningConfig, EngineMode, LavaTuningConfig, ScopeKind, SearchHistory,
    SearchPreset, SessionConfig, UlbTuningConfig,
};
use crate::lava_verify::{WR_VIDEO_LENGTH, WR_VIDEO_OPEN, WR_VIDEO_SQUARE80, WR_VIDEO_VOLUME};
use crate::gui::theme::{
    text_field,
    biome_color, dim, fmt_area, fmt_seeds, group_label, inset, link, page_header, panel,
    panel_title, parse_seed_count, parse_seed_u64, primary_button, segmented, small, ACCENT,
    BAD, BG_INPUT, BG_RAISED, BORDER, BORDER_STRONG, CTRL_H, FS_SMALL, GAP, GOOD, R_CTRL, TEXT,
    TEXT_DIM, TEXT_FAINT, WARN,
};
use crate::mc_verify::DIM_OVERWORLD;
use crate::rng::mix64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeMode {
    Continuous,
    FixedCount,
    ExplicitBounds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamOrigin {
    Canonical,
    CustomSeed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RulesSubTab {
    BiomeAndGate,
    AllChannels,
}

pub struct ConfigureState {
    pub session_label: String,
    pub engine: EngineMode,
    pub large_biomes: bool,
    pub scope: ScopeKind,
    pub ulb_preset: String,
    pub ulb_tuning: UlbTuningConfig,
    pub ulb_min_area_text: String,
    pub lava_preset: String,
    pub lava_tuning: LavaTuningConfig,

    // Presets
    pub active_preset_id: Option<String>,
    pub show_save_preset: bool,
    pub save_preset_name: String,
    pub save_preset_desc: String,
    pub save_preset_overwrite_id: Option<String>,

    // Seed range & deduplication
    pub stream_origin: StreamOrigin,
    pub custom_seed_text: String,
    pub range_mode: RangeMode,
    pub start_offset_text: String,
    pub seed_count_text: String,
    pub end_offset_text: String,
    pub auto_skip_searched: bool,

    // Biome selection (empty = All 56 Overworld) & per-biome/channel advanced rules
    pub selected_biomes: BTreeSet<String>,
    pub biome_search: String,
    focus_search: bool,
    pub biome_rules: BTreeMap<String, BiomeRuleConfig>,
    pub channel_tuning: BTreeMap<String, ChannelTuningConfig>,
    pub show_advanced_rules: bool,
    pub rules_subtab: RulesSubTab,
    pub editing_rule_biome: String,
    pub editing_channel: String,
    pub rule_min_area_text: String,
    pub rule_y_text: String,
    pub rule_coarse_text: String,

    // WR spreadsheet sync / upload modal
    pub show_wr_sync: bool,
    pub wr_sync_url: String,
    pub wr_sync_file: String,
    pub wr_sync_target: WrSheetTarget,
    pub wr_sync_include_ai: bool,
    wr_sync_rx: Option<Receiver<Result<WrSyncReport, String>>>,
    pub wr_sync_result: Option<Result<WrSyncReport, String>>,

    // Hardware
    pub selected_gpus: BTreeSet<usize>,
    pub cpu_threads: usize,
    pub max_cpu_threads: usize,
    pub slice_secs: f64,
}

impl ConfigureState {
    pub fn new(detected_gpus: &[(usize, String, u32)]) -> Self {
        let max_cpu = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let ulb_tuning = UlbTuningConfig::from_preset_name("whale");
        Self {
            session_label: String::new(),
            engine: EngineMode::Fleet,
            large_biomes: true,
            scope: ScopeKind::Bounded30M,
            ulb_preset: "whale".to_string(),
            ulb_min_area_text: fmt_compact_input(ulb_tuning.min_report_area),
            ulb_tuning,
            lava_preset: "balanced".to_string(),
            lava_tuning: LavaTuningConfig::from_preset_name("balanced"),
            active_preset_id: Some("builtin_fleet_lb_all".to_string()),
            show_save_preset: false,
            save_preset_name: String::new(),
            save_preset_desc: String::new(),
            save_preset_overwrite_id: None,
            stream_origin: StreamOrigin::Canonical,
            custom_seed_text: "0".to_string(),
            range_mode: RangeMode::Continuous,
            start_offset_text: "0".to_string(),
            seed_count_text: "100B".to_string(),
            end_offset_text: "100B".to_string(),
            auto_skip_searched: true,
            selected_biomes: BTreeSet::new(),
            biome_search: String::new(),
            focus_search: true,
            biome_rules: BTreeMap::new(),
            channel_tuning: BTreeMap::new(),
            show_advanced_rules: false,
            rules_subtab: RulesSubTab::BiomeAndGate,
            editing_rule_biome: "forest".to_string(),
            editing_channel: "C_EXT".to_string(),
            rule_min_area_text: String::new(),
            rule_y_text: String::new(),
            rule_coarse_text: String::new(),
            show_wr_sync: false,
            wr_sync_url: OFFICIAL_SPREADSHEET_URL.to_string(),
            wr_sync_file: String::new(),
            wr_sync_target: WrSheetTarget::Auto,
            wr_sync_include_ai: true,
            wr_sync_rx: None,
            wr_sync_result: None,
            selected_gpus: detected_gpus.iter().map(|g| g.0).collect(),
            cpu_threads: max_cpu,
            max_cpu_threads: max_cpu,
            slice_secs: 15.0,
        }
    }

    /// Why Start is disabled, if it is.
    fn launch_blocker(&self, detected_gpus: &[(usize, String, u32)]) -> Option<String> {
        if detected_gpus.is_empty() {
            return Some("No OpenCL GPU detected — check NVIDIA / OpenCL drivers.".into());
        }
        if self.selected_gpus.is_empty() {
            return Some("Select at least one GPU under Advanced.".into());
        }
        self.resolved_base_seed().err().or_else(|| self.resolved_range().err())
    }

    /// True when the current settings still equal what `p` would load.
    fn matches_preset(&self, p: &SearchPreset) -> bool {
        let nd = |m: &BTreeMap<String, BiomeRuleConfig>| m.iter().filter(|(_, v)| !v.is_default()).count();
        let nc = |m: &BTreeMap<String, ChannelTuningConfig>| m.iter().filter(|(_, v)| !v.is_default()).count();
        if self.engine != p.engine || nd(&self.biome_rules) != p.biome_rules.len() || nc(&self.channel_tuning) != p.channel_tuning.len() {
            return false;
        }
        match self.engine {
            EngineMode::LavaSea => Some(self.lava_tuning) == p.lava_tuning,
            EngineMode::UlbMushroom => Some(self.ulb_tuning) == p.ulb_tuning,
            EngineMode::Fleet => {
                self.large_biomes == p.large_biomes
                    && self.scope == p.scope
                    && self.selected_biomes.len() == p.selected_biomes.len()
                    && p.selected_biomes.iter().all(|b| self.selected_biomes.contains(b))
                    && p.biome_rules.iter().all(|(k, v)| self.biome_rules.get(k) == Some(v))
                    && p.channel_tuning.iter().all(|(k, v)| self.channel_tuning.get(k) == Some(v))
            }
        }
    }

    /// One-line plain-language order summary shown next to Start.
    fn summary(&self) -> String {
        let range = match self.resolved_range() {
            Ok((s, None)) => format!("seeds from {} until stopped", fmt_seeds(s)),
            Ok((s, Some(e))) => format!("{} seeds from {}", fmt_seeds(e - s), fmt_seeds(s)),
            Err(_) => "invalid seed range".into(),
        };
        format!("{} · {range}", self.describe())
    }

    /// What is being searched, in plain words. Also the default session name.
    fn describe(&self) -> String {
        match self.engine {
            EngineMode::LavaSea => format!("Lava Sea · {} · q < {:.4}", self.lava_preset, self.lava_tuning.q_max),
            EngineMode::UlbMushroom => format!("Mushroom Fields · Large Biomes · unbounded · p < {:.2}", self.ulb_tuning.q_max),
            EngineMode::Fleet => {
                let b = match self.selected_biomes.len() {
                    0 => "All 56 biomes".to_string(),
                    1 => find_biome(self.selected_biomes.iter().next().unwrap()).map_or("1 biome".into(), |b| b.name.to_string()),
                    n => format!("{n} biomes"),
                };
                format!("{} · {} · {}", b, if self.large_biomes { "Large Biomes" } else { "Default world" }, self.scope.short_label())
            }
        }
    }

    pub fn select_rule_biome(&mut self, slug: &str) {
        self.editing_rule_biome = slug.to_string();
        if let Some(rule) = self.biome_rules.get(slug) {
            self.rule_min_area_text = rule.min_area.map_or(String::new(), fmt_compact_input);
            self.rule_y_text = rule.sample_y.map_or(String::new(), |y| y.to_string());
            self.rule_coarse_text = rule
                .coarse_ratio
                .map_or(String::new(), |r| format!("{:.2}", r));
        } else {
            self.rule_min_area_text.clear();
            self.rule_y_text.clear();
            self.rule_coarse_text.clear();
        }
    }

    pub fn apply_preset(&mut self, preset: &SearchPreset) {
        self.active_preset_id = Some(preset.id.clone());
        self.engine = preset.engine;
        self.large_biomes = preset.large_biomes;
        self.scope = preset.scope;
        self.selected_biomes = preset.selected_biomes.iter().cloned().collect();
        self.biome_rules = preset.biome_rules.clone();
        self.channel_tuning = preset.channel_tuning.clone();
        self.ulb_preset = if preset.ulb_preset.is_empty() {
            "whale".to_string()
        } else {
            preset.ulb_preset.clone()
        };
        self.ulb_tuning = preset
            .ulb_tuning
            .unwrap_or_else(|| UlbTuningConfig::from_preset_name(&self.ulb_preset));
        self.ulb_min_area_text = fmt_compact_input(self.ulb_tuning.min_report_area);
        self.lava_preset = if preset.lava_preset.is_empty() {
            "balanced".to_string()
        } else {
            preset.lava_preset.clone()
        };
        self.lava_tuning = preset
            .lava_tuning
            .unwrap_or_else(|| LavaTuningConfig::from_preset_name(&self.lava_preset));
        if let Some(first_rule) = self.biome_rules.keys().next().cloned() {
            self.select_rule_biome(&first_rule);
        } else if let Some(first_b) = self.selected_biomes.iter().next().cloned() {
            self.select_rule_biome(&first_b);
        } else {
            let cur = self.editing_rule_biome.clone();
            self.select_rule_biome(&cur);
        }
        self.show_save_preset = false;
    }

    pub fn apply_sniper_profile(&mut self, prof: &SniperProfile) {
        self.active_preset_id = Some(format!(
            "sniper:{}:{}",
            if prof.large { "lb" } else { "sb" },
            prof.slug
        ));
        self.engine = EngineMode::Fleet;
        self.large_biomes = prof.large;
        self.scope = ScopeKind::from_engine(prof.scope);
        self.selected_biomes.clear();
        self.selected_biomes.insert(prof.slug.to_string());
        self.biome_rules.clear();
        self.biome_rules.insert(
            prof.slug.to_string(),
            BiomeRuleConfig::from_engine(&prof.to_biome_rule()),
        );
        self.channel_tuning.clear();
        self.channel_tuning.insert(
            prof.channel.to_string(),
            ChannelTuningConfig::from_engine(&prof.to_channel_tuning()),
        );
        self.editing_channel = prof.channel.to_string();
        self.select_rule_biome(prof.slug);
        self.show_save_preset = false;
    }

    pub fn active_sniper_profile(&self) -> Option<&'static SniperProfile> {
        if self.engine != EngineMode::Fleet || self.selected_biomes.len() != 1 {
            return None;
        }
        let slug = self.selected_biomes.iter().next()?;
        let prof = sniper_profile(slug, self.large_biomes)?;
        if self.scope.is_origin_only()
            || (self.channel_tuning.len() == 1
                && self.channel_tuning.get(prof.channel)
                    == Some(&ChannelTuningConfig::from_engine(&prof.to_channel_tuning())))
        {
            Some(prof)
        } else {
            None
        }
    }

    pub fn snapshot_as_preset(&self, id: String, name: String, description: String) -> SearchPreset {
        let mut clean_rules = BTreeMap::new();
        for (k, v) in &self.biome_rules {
            if !v.is_default() {
                clean_rules.insert(k.clone(), v.clone());
            }
        }
        let mut clean_ch = BTreeMap::new();
        for (k, v) in &self.channel_tuning {
            if !v.is_default() {
                clean_ch.insert(k.clone(), v.clone());
            }
        }
        SearchPreset {
            id,
            name,
            description,
            tag: match self.engine {
                EngineMode::LavaSea => "LAVA".to_string(),
                EngineMode::UlbMushroom => "ULB".to_string(),
                EngineMode::Fleet if self.scope.is_origin_only() => "(0,0)".to_string(),
                EngineMode::Fleet => "CUSTOM".to_string(),
            },
            builtin: false,
            engine: self.engine,
            large_biomes: match self.engine {
                EngineMode::UlbMushroom => true,
                EngineMode::LavaSea => false,
                EngineMode::Fleet => self.large_biomes,
            },
            scope: self.effective_scope(),
            selected_biomes: match self.engine {
                EngineMode::UlbMushroom => vec!["mushroom_fields".to_string()],
                EngineMode::LavaSea => Vec::new(),
                EngineMode::Fleet => self.selected_biomes.iter().cloned().collect(),
            },
            biome_rules: clean_rules,
            channel_tuning: clean_ch,
            ulb_preset: self.ulb_preset.clone(),
            ulb_tuning: if self.engine == EngineMode::UlbMushroom {
                Some(self.ulb_tuning)
            } else {
                None
            },
            lava_preset: self.lava_preset.clone(),
            lava_tuning: if self.engine == EngineMode::LavaSea {
                Some(self.lava_tuning)
            } else {
                None
            },
        }
    }

    pub fn set_ulb_template(&mut self, key: &str) {
        self.ulb_preset = key.to_string();
        self.ulb_tuning = UlbTuningConfig::from_preset_name(key);
        self.ulb_min_area_text = fmt_compact_input(self.ulb_tuning.min_report_area);
    }

    pub fn set_lava_template(&mut self, key: &str) {
        self.lava_preset = key.to_string();
        self.lava_tuning = LavaTuningConfig::from_preset_name(key);
    }

    pub fn effective_scope(&self) -> ScopeKind {
        match self.engine {
            EngineMode::UlbMushroom => ScopeKind::Unbounded,
            EngineMode::LavaSea => ScopeKind::Bounded30M,
            EngineMode::Fleet => self.scope,
        }
    }

    pub fn load_from_session_config(&mut self, cfg: &SessionConfig, next_start: Option<u64>) {
        self.engine = cfg.engine;
        self.large_biomes = cfg.large_biomes;
        self.scope = cfg.resolved_scope();
        self.ulb_preset = cfg.ulb_preset.clone();
        self.ulb_tuning = cfg
            .ulb_tuning
            .unwrap_or_else(|| UlbTuningConfig::from_preset_name(&cfg.ulb_preset));
        self.ulb_min_area_text = fmt_compact_input(self.ulb_tuning.min_report_area);
        self.lava_preset = if cfg.lava_preset.is_empty() {
            "balanced".to_string()
        } else {
            cfg.lava_preset.clone()
        };
        self.lava_tuning = cfg
            .lava_tuning
            .unwrap_or_else(|| LavaTuningConfig::from_preset_name(&self.lava_preset));
        self.channel_tuning = cfg.channel_tuning.clone();
        self.active_preset_id = None;
        if cfg.base_seed == 0 {
            self.stream_origin = StreamOrigin::Canonical;
            self.custom_seed_text = "0".to_string();
        } else {
            self.stream_origin = StreamOrigin::CustomSeed;
            self.custom_seed_text = (cfg.base_seed as i64).to_string();
        }
        let start = next_start.unwrap_or(cfg.range_start);
        self.start_offset_text = fmt_compact_input(start);
        match cfg.range_end {
            None => {
                self.range_mode = RangeMode::Continuous;
            }
            Some(end) => {
                if end > start {
                    self.range_mode = RangeMode::ExplicitBounds;
                    self.end_offset_text = fmt_compact_input(end);
                } else {
                    self.range_mode = RangeMode::Continuous;
                }
            }
        }
        self.auto_skip_searched = true;
        self.selected_biomes = cfg.selected_biomes.iter().cloned().collect();
        self.biome_rules = cfg.biome_rules.clone();
        let cur_edit = self.editing_rule_biome.clone();
        self.select_rule_biome(&cur_edit);
        if !cfg.gpu_indices.is_empty() {
            self.selected_gpus = cfg.gpu_indices.iter().copied().collect();
        }
        self.cpu_threads = cfg.cpu_threads.clamp(1, self.max_cpu_threads);
        self.slice_secs = cfg.slice_secs.clamp(2.0, 120.0);
    }

    pub fn resolved_base_seed(&self) -> Result<u64, String> {
        match self.stream_origin {
            StreamOrigin::Canonical => Ok(0),
            StreamOrigin::CustomSeed => {
                parse_seed_u64(&self.custom_seed_text).ok_or_else(|| "Invalid custom base seed".into())
            }
        }
    }

    pub fn resolved_range(&self) -> Result<(u64, Option<u64>), String> {
        let start = if self.start_offset_text.trim().is_empty() {
            0
        } else {
            parse_seed_count(&self.start_offset_text)
                .ok_or_else(|| "Invalid start seed offset (use e.g. 0, 50B, 1.5T)".to_string())?
        };
        match self.range_mode {
            RangeMode::Continuous => Ok((start, None)),
            RangeMode::FixedCount => {
                let cnt = parse_seed_count(&self.seed_count_text)
                    .filter(|&c| c > 0)
                    .ok_or_else(|| "Invalid seed count (use e.g. 10B, 100B, 1T)".to_string())?;
                Ok((start, Some(start.saturating_add(cnt))))
            }
            RangeMode::ExplicitBounds => {
                let end = parse_seed_count(&self.end_offset_text)
                    .ok_or_else(|| "Invalid end seed offset".to_string())?;
                if end <= start {
                    return Err("End offset must be strictly greater than start offset".into());
                }
                Ok((start, Some(end)))
            }
        }
    }

    pub fn active_channels(&self) -> Vec<(String, usize)> {
        match self.engine {
            EngineMode::LavaSea => vec![("LAVA_SEA".to_string(), 4)],
            EngineMode::UlbMushroom => vec![("ULB_MUSHROOM".to_string(), 1)],
            EngineMode::Fleet => {
                let focus: Option<Vec<String>> = if self.selected_biomes.is_empty() {
                    None
                } else {
                    Some(self.selected_biomes.iter().cloned().collect())
                };
                let mut chs = preview_fleet_channels(focus.as_deref(), self.large_biomes, self.scope.to_engine());
                // Match run_fleet single-biome sniper isolation: drop unused channels when focusing 1 biome with explicit gate tuning
                if self.selected_biomes.len() == 1 && !self.channel_tuning.is_empty() {
                    let filtered: Vec<_> = chs
                        .iter()
                        .filter(|(nm, _)| self.channel_tuning.get(nm).map_or(false, |c| !c.is_default()))
                        .cloned()
                        .collect();
                    if !filtered.is_empty() {
                        chs = filtered;
                    }
                }
                chs
            }
        }
    }

    pub fn is_wr_syncing(&self) -> bool {
        self.wr_sync_rx.is_some()
    }

    pub fn poll_wr_sync(&mut self) {
        if let Some(rx) = &self.wr_sync_rx {
            match rx.try_recv() {
                Ok(res) => {
                    self.wr_sync_result = Some(res);
                    self.wr_sync_rx = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.wr_sync_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    pub fn start_wr_sync(&mut self, source: String, ctx: &egui::Context) {
        let target = self.wr_sync_target;
        let include_ai = self.wr_sync_include_ai;
        let (tx, rx) = mpsc::channel();
        self.wr_sync_rx = Some(rx);
        self.wr_sync_result = None;
        let ctx_c = ctx.clone();
        std::thread::spawn(move || {
            let res = scan_and_apply_source(&source, target, include_ai);
            let _ = tx.send(res);
            ctx_c.request_repaint();
        });
    }

    /// Snapshot of current search settings used for per-preset / per-tuning seed deduplication.
    pub fn dedup_config(&self, base_seed: u64) -> SessionConfig {
        let selected_biomes: Vec<String> = match self.engine {
            EngineMode::UlbMushroom => vec!["mushroom_fields".to_string()],
            EngineMode::LavaSea => Vec::new(),
            EngineMode::Fleet => self.selected_biomes.iter().cloned().collect(),
        };
        let large = match self.engine {
            EngineMode::UlbMushroom => true,
            EngineMode::LavaSea => false,
            EngineMode::Fleet => self.large_biomes,
        };
        let scope = self.effective_scope();
        let biome_rules = self
            .biome_rules
            .iter()
            .filter(|(_, v)| !v.is_default())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let channel_tuning = self
            .channel_tuning
            .iter()
            .filter(|(_, v)| !v.is_default())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        SessionConfig {
            engine: self.engine,
            large_biomes: large,
            unbounded: scope.is_unbounded(),
            scope: Some(scope),
            selected_biomes,
            biome_rules,
            channel_tuning,
            base_seed,
            range_start: 0,
            range_end: None,
            auto_skip_searched: self.auto_skip_searched,
            ulb_preset: self.ulb_preset.clone(),
            ulb_tuning: if self.engine == EngineMode::UlbMushroom {
                Some(self.ulb_tuning)
            } else {
                None
            },
            lava_preset: self.lava_preset.clone(),
            lava_tuning: if self.engine == EngineMode::LavaSea {
                Some(self.lava_tuning)
            } else {
                None
            },
            gpu_indices: Vec::new(),
            cpu_threads: self.cpu_threads,
            slice_secs: self.slice_secs,
        }
    }

    pub fn build_session_config(&self) -> Result<(String, SessionConfig), String> {
        let base_seed = self.resolved_base_seed()?;
        let (range_start, range_end) = self.resolved_range()?;
        let selected_biomes: Vec<String> = match self.engine {
            EngineMode::UlbMushroom => vec!["mushroom_fields".to_string()],
            EngineMode::LavaSea => Vec::new(),
            EngineMode::Fleet => self.selected_biomes.iter().cloned().collect(),
        };
        let large = match self.engine {
            EngineMode::UlbMushroom => true,
            EngineMode::LavaSea => false,
            EngineMode::Fleet => self.large_biomes,
        };
        let scope = self.effective_scope();
        let unbounded = scope.is_unbounded();
        let mut clean_rules = BTreeMap::new();
        for (k, v) in &self.biome_rules {
            if !v.is_default() {
                clean_rules.insert(k.clone(), v.clone());
            }
        }
        let mut clean_channels = BTreeMap::new();
        for (k, v) in &self.channel_tuning {
            if !v.is_default() {
                clean_channels.insert(k.clone(), v.clone());
            }
        }

        let auto_name = match self.session_label.trim() {
            "" => self.describe(),
            l => l.to_string(),
        };

        Ok((
            auto_name,
            SessionConfig {
                engine: self.engine,
                large_biomes: large,
                unbounded,
                scope: Some(scope),
                selected_biomes,
                biome_rules: clean_rules,
                channel_tuning: clean_channels,
                base_seed,
                range_start,
                range_end,
                auto_skip_searched: self.auto_skip_searched,
                ulb_preset: self.ulb_preset.clone(),
                ulb_tuning: if self.engine == EngineMode::UlbMushroom {
                    Some(self.ulb_tuning)
                } else {
                    None
                },
                lava_preset: self.lava_preset.clone(),
                lava_tuning: if self.engine == EngineMode::LavaSea {
                    Some(self.lava_tuning)
                } else {
                    None
                },
                gpu_indices: self.selected_gpus.iter().copied().collect(),
                cpu_threads: self.cpu_threads,
                slice_secs: self.slice_secs,
            },
        ))
    }
}

fn fmt_compact_input(n: u64) -> String {
    if n == 0 {
        return "0".to_string();
    }
    if n % 1_000_000_000_000 == 0 {
        format!("{}T", n / 1_000_000_000_000)
    } else if n % 1_000_000_000 == 0 {
        format!("{}B", n / 1_000_000_000)
    } else if n >= 1_000_000_000 && n % 100_000_000 == 0 {
        format!("{:.1}B", n as f64 / 1e9)
    } else if n % 1_000_000 == 0 {
        format!("{}M", n / 1_000_000)
    } else if n >= 1_000_000 && n % 100_000 == 0 {
        format!("{:.1}M", n as f64 / 1e6)
    } else {
        n.to_string()
    }
}

pub enum ConfigureAction {
    None,
    LaunchSearch,
    GoToMonitor,
    SavePreset(SearchPreset),
    DeletePreset(String),
}

const LABEL_W: f32 = 92.0;

/// Left-hand form label column so every control in a panel starts at the same x.
fn form_row(ui: &mut Ui, label: &str, add: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(Vec2::new(LABEL_W, CTRL_H), Layout::left_to_right(Align::Center), |ui| {
            ui.set_width(LABEL_W);
            ui.label(dim(label));
        });
        ui.vertical(add);
    });
    ui.add_space(4.0);
}

pub fn render_configure(
    ui: &mut Ui,
    state: &mut ConfigureState,
    history: &SearchHistory,
    detected_gpus: &[(usize, String, u32)],
    is_running: bool,
) -> ConfigureAction {
    let mut action = ConfigureAction::None;
    let blocker = state.launch_blocker(detected_gpus);

    page_header(ui, "New search", &state.summary(), |ui| {
        if is_running {
            if primary_button(ui, "Go to live search", true).clicked() {
                action = ConfigureAction::GoToMonitor;
            }
            ui.label(small("A search is already running"));
        } else {
            let r = primary_button(ui, "Start search", blocker.is_none());
            if let Some(b) = &blocker {
                ui.label(RichText::new(b).size(FS_SMALL).color(BAD));
            }
            if r.clicked() {
                action = ConfigureAction::LaunchSearch;
            }
        }
    });

    let left_w = (ui.available_width() * 0.4).clamp(440.0, 480.0);

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(Vec2::new(left_w, 0.0), Layout::top_down(Align::LEFT), |ui| {
                ui.set_width(left_w);
                if let Some(a) = render_setup_panel(ui, state, history) {
                    action = a;
                }
                ui.add_space(GAP);
                render_seed_range_panel(ui, state, history);
                ui.add_space(GAP);
                render_advanced_panel(ui, state, detected_gpus);
            });
            ui.add_space(GAP);
            ui.vertical(|ui| match state.engine {
                EngineMode::Fleet => render_biome_panel(ui, state, history),
                EngineMode::UlbMushroom => render_ulb_panel(ui, state),
                EngineMode::LavaSea => render_lava_panel(ui, state),
            });
        });
    });

    action
}

fn render_setup_panel(ui: &mut Ui, state: &mut ConfigureState, history: &SearchHistory) -> Option<ConfigureAction> {
    let mut action = None;
    let presets = history.all_presets();
    let current = presets.iter().find(|p| state.matches_preset(p)).cloned();
    let active_sn = state.active_sniper_profile();

    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());
        panel_title(ui, "What to search", |_| {});

        form_row(ui, "Preset", |ui| {
            ui.horizontal(|ui| {
                let label = current
                    .as_ref()
                    .map(|p| p.name.as_str())
                    .or_else(|| active_sn.map(|_| "Biome sniper"))
                    .unwrap_or("Custom settings");
                egui::ComboBox::from_id_salt("preset_combo")
                    .selected_text(label)
                    .width(ui.available_width() - 70.0)
                    .show_ui(ui, |ui| {
                        for (builtin, heading) in [(true, "Built-in"), (false, "Saved")] {
                            let group: Vec<_> = presets.iter().filter(|p| p.builtin == builtin).collect();
                            if group.is_empty() {
                                continue;
                            }
                            ui.label(small(heading));
                            for p in group {
                                let sel = current.as_ref().map_or(false, |c| c.id == p.id);
                                if ui.selectable_label(sel, &p.name).on_hover_text(&p.description).clicked() {
                                    state.apply_preset(p);
                                }
                            }
                        }
                    });
                let save_lbl = if state.show_save_preset { "Cancel" } else { "Save…" };
                if link(ui, save_lbl).on_hover_text("Save the current settings as a preset").clicked() {
                    state.show_save_preset = !state.show_save_preset;
                    state.save_preset_overwrite_id = None;
                    if state.show_save_preset {
                        state.save_preset_name = if let Some(p) = &current {
                            format!("{} (copy)", p.name)
                        } else if let Some(sn) = active_sn {
                            let nm = find_biome(sn.slug).map_or(sn.slug, |b| b.name);
                            format!("{nm} sniper ({})", if sn.large { "LB" } else { "SB" })
                        } else {
                            "My preset".to_string()
                        };
                        state.save_preset_desc.clear();
                    }
                }
            });
            match &current {
                Some(p) => {
                    ui.label(small(&p.description));
                    if !p.builtin && link(ui, "Delete this preset").clicked() {
                        action = Some(ConfigureAction::DeletePreset(p.id.clone()));
                    }
                }
                None => {
                    if let Some(p) = state.active_preset_id.as_deref().and_then(|id| presets.iter().find(|p| p.id == id && !p.builtin)) {
                        if link(ui, &format!("Update \"{}\" with these settings", p.name)).clicked() {
                            action = Some(ConfigureAction::SavePreset(state.snapshot_as_preset(p.id.clone(), p.name.clone(), p.description.clone())));
                        }
                    }
                }
            }
            if state.show_save_preset {
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        text_field(&mut state.save_preset_name, ui.available_width() - 60.0, "Preset name", false),
                    );
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let can = !state.save_preset_name.trim().is_empty();
                    if (ui.add_enabled(can, egui::Button::new("Save")).clicked() || enter) && can {
                        let preset = state.snapshot_as_preset(
                            state.save_preset_overwrite_id.clone().unwrap_or_default(),
                            state.save_preset_name.trim().to_string(),
                            state.save_preset_desc.trim().to_string(),
                        );
                        state.show_save_preset = false;
                        action = Some(ConfigureAction::SavePreset(preset));
                    }
                });
                ui.add(
                    text_field(&mut state.save_preset_desc, ui.available_width(), "Notes (optional)", false),
                );
            }
        });

        // 1-click WR-tuned single-biome Sniper Presets (56 LB + 56 SB) — hidden when in dedicated Mushroom specialist mode
        if state.engine == EngineMode::Fleet {
            let is_origin = state.scope.is_origin_only();
            let orig_ch = if state.scope == ScopeKind::OriginOnlyExact {
                "ORIG_EXACT"
            } else {
                "ORIG_TURBO"
            };
            form_row(ui, "Biome sniper", |ui| {
                let active_sn = state.active_sniper_profile();
                let sn_label = active_sn.map_or_else(
                    || format!("Pick any biome ({})…", if state.large_biomes { "LB" } else { "SB" }),
                    |p| {
                        let nm = find_biome(p.slug).map_or(p.slug, |b| b.name);
                        let ch = if is_origin { orig_ch } else { p.channel };
                        format!("{nm} · {ch}")
                    },
                );
                let mut chosen: Option<&'static SniperProfile> = None;
                egui::ComboBox::from_id_salt("sniper_combo")
                    .selected_text(sn_label)
                    .width(ui.available_width())
                    .height(380.0)
                    .show_ui(ui, |ui| {
                        let mut list: Vec<&'static SniperProfile> = all_sniper_profiles(state.large_biomes).iter().collect();
                        list.sort_by_key(|p| find_biome(p.slug).map_or(p.slug, |b| b.name));
                        for p in list {
                            let spec = find_biome(p.slug);
                            let nm = spec.map_or(p.slug, |b| b.name);
                            let sel = active_sn.map_or(false, |a| a.slug == p.slug && a.large == p.large);
                            let wr = spec.map_or(p.wr_area, |b| b.wr_target(state.large_biomes, is_origin));
                            let meta = crate::wr_sync::get_wr_meta(p.slug, state.large_biomes, is_origin);
                            let ch = if is_origin { orig_ch } else { p.channel };
                            let row_txt = format!("{nm}  [{ch}]");
                            let hover = if is_origin {
                                match meta.and_then(|m| m.seed) {
                                    Some(seed) => format!("{orig_ch} · (0, 0) WR {} (seed {seed})", fmt_area(wr)),
                                    None => format!("{orig_ch} · (0, 0) WR {}", fmt_area(wr)),
                                }
                            } else {
                                let seed = meta.and_then(|m| m.seed).unwrap_or(p.wr_seed);
                                format!("{} · WR {} (seed {seed})", p.summary_line(), fmt_area(wr))
                            };
                            if ui.selectable_label(sel, row_txt).on_hover_text(hover).clicked() {
                                chosen = Some(p);
                            }
                        }
                    });
                if let Some(p) = chosen {
                    let prev_scope = state.scope;
                    state.apply_sniper_profile(p);
                    if prev_scope.is_origin_only() {
                        state.scope = prev_scope;
                        state.channel_tuning.clear();
                    }
                }
                if let Some(p) = state.active_sniper_profile() {
                    let wr = find_biome(p.slug)
                        .map_or(p.wr_area, |b| b.wr_target(state.large_biomes, is_origin));
                    let meta = crate::wr_sync::get_wr_meta(p.slug, state.large_biomes, is_origin);
                    let (summary, hover) = if is_origin {
                        let txt = format!("✓ {orig_ch} · climate filter · (0, 0) WR {}", fmt_area(wr));
                        let tip = match meta {
                            Some(m) if m.seed.is_some() => {
                                let by = if m.found_by.is_empty() {
                                    String::new()
                                } else {
                                    format!(" by {}", m.found_by)
                                };
                                format!(
                                    "Current (0, 0) WR: {} blocks² · seed {}{by}",
                                    fmt_area(wr),
                                    m.seed.unwrap()
                                )
                            }
                            _ => format!("Current (0, 0) WR: {} blocks²", fmt_area(wr)),
                        };
                        (txt, tip)
                    } else {
                        let txt = format!("✓ {} · WR {}", p.summary_line(), fmt_area(wr));
                        let tip = match meta.and_then(|m| m.seed) {
                            Some(seed) if seed != p.wr_seed => format!(
                                "Current WR: {} blocks² (seed {seed}) · Gates verified on seed {} ({}, {})",
                                fmt_area(wr),
                                p.wr_seed,
                                p.wr_x,
                                p.wr_z
                            ),
                            _ => format!("Verified against WR seed {} ({}, {})", p.wr_seed, p.wr_x, p.wr_z),
                        };
                        (txt, tip)
                    };
                    ui.add(
                        egui::Label::new(RichText::new(summary).size(FS_SMALL).color(GOOD)).wrap(),
                    )
                    .on_hover_text(hover);
                } else {
                    ui.add(
                        egui::Label::new(small("WR-calibrated single-channel gates, octave weights & climate filter.")).wrap(),
                    );
                }
            });
        }

        ui.separator();
        ui.add_space(4.0);

        form_row(ui, "Engine", |ui| {
            if segmented(
                ui,
                &mut state.engine,
                &[
                    (EngineMode::Fleet, "Biomes", "General Overworld biome hunter (bounded, unbounded, or spawn)"),
                    (EngineMode::UlbMushroom, "Mushroom", "Dedicated Large Biomes Mushroom Fields hunter (~135 B/s)"),
                    (EngineMode::LavaSea, "Lava Sea", "Underground Lava Sea WR hunter (Y = -63..-55, ~60–96 B/s)"),
                ],
            ) {
                match state.engine {
                    EngineMode::UlbMushroom => {
                        state.large_biomes = true;
                        state.scope = ScopeKind::Unbounded;
                    }
                    EngineMode::LavaSea => {
                        state.large_biomes = false;
                        state.scope = ScopeKind::Bounded30M;
                    }
                    EngineMode::Fleet => {}
                }
            }
        });

        match state.engine {
            EngineMode::Fleet => {
                form_row(ui, "World type", |ui| {
                    let prev_sn = state.active_sniper_profile();
                    let prev_scope = state.scope;
                    if segmented(
                        ui,
                        &mut state.large_biomes,
                        &[(false, "Default", "Normal biome size"), (true, "Large Biomes", "4× scale world preset")],
                    ) {
                        if let Some(prev) = prev_sn {
                            if let Some(next_p) = sniper_profile(prev.slug, state.large_biomes) {
                                state.apply_sniper_profile(next_p);
                                if prev_scope.is_origin_only() {
                                    state.scope = prev_scope;
                                    state.channel_tuning.clear();
                                }
                            }
                        }
                    }
                });

                #[derive(Clone, Copy, PartialEq)]
                enum Region {
                    Bounded,
                    Unbounded,
                    Spawn,
                }
                let mut region = match state.scope {
                    ScopeKind::Bounded30M => Region::Bounded,
                    ScopeKind::Unbounded => Region::Unbounded,
                    _ => Region::Spawn,
                };
                form_row(ui, "Region", |ui| {
                    if segmented(
                        ui,
                        &mut region,
                        &[
                            (Region::Bounded, "±30M", ""),
                            (Region::Unbounded, "Unbounded", ""),
                            (Region::Spawn, "Spawn (0, 0)", ""),
                        ],
                    ) {
                        state.scope = match region {
                            Region::Bounded => ScopeKind::Bounded30M,
                            Region::Unbounded => ScopeKind::Unbounded,
                            Region::Spawn => ScopeKind::OriginOnlyTurbo,
                        };
                    }
                    ui.label(small(match state.scope {
                        ScopeKind::Bounded30M => "Biome can be anywhere inside the world border.",
                        ScopeKind::Unbounded => "Also counts land beyond the ±30M world border.",
                        ScopeKind::OriginOnlyTurbo => "Biome must cover block (0, 0). Fast, phase-gated.",
                        ScopeKind::OriginOnlyExact => "Biome must cover block (0, 0). Checks every seed (slow, 100% recall).",
                    }));
                    if state.scope.is_origin_only() {
                        segmented(
                            ui,
                            &mut state.scope,
                            &[
                                (ScopeKind::OriginOnlyTurbo, "Turbo", "Phase-gated, ~197 B/s on RTX 5080"),
                                (ScopeKind::OriginOnlyExact, "Exhaustive", "Every seed, ~63 M/s on RTX 5080"),
                            ],
                        );
                    }
                });
            }
            EngineMode::UlbMushroom => {
                form_row(ui, "Template", |ui| {
                    let mut k: &str = match state.ulb_preset.as_str() {
                        "wr" => "wr",
                        "wide" => "wide",
                        _ => "whale",
                    };
                    if segmented(
                        ui,
                        &mut k,
                        &[
                            ("wr", "WR turbo", "p < 1.15 · fastest"),
                            ("whale", "White whale", "p < 1.50 · 100% recall on 200M+ records"),
                            ("wide", "Wide recall", "p < 1.50 · A04 ≥ 35 · 40/40 ULB recall"),
                        ],
                    ) {
                        state.set_ulb_template(k);
                    }
                    ui.label(small("Fine-tune individual gates on the right."));
                });
            }
            EngineMode::LavaSea => {
                form_row(ui, "Template", |ui| {
                    let mut k: &str = match state.lava_preset.as_str() {
                        "strict" => "strict",
                        "wide" => "wide",
                        _ => "balanced",
                    };
                    if segmented(
                        ui,
                        &mut k,
                        &[
                            ("balanced", "Balanced", "q < 0.0090 · 6-phase Neyman-Pearson · ~60 B/s"),
                            ("strict", "Strict", "q < 0.0075 · tighter gates for 600K+ volume · ~96 B/s"),
                            ("wide", "Wide CRT-2", "CRT radius 2 + 4-phase bypass · recovers 631K & long rivers"),
                        ],
                    ) {
                        state.set_lava_template(k);
                    }
                    ui.label(small("Hunts Volume, Open Lava, Length & ≥80% Square WRs at Y = -63..-55."));
                });
            }
        }
    });
    action
}

fn render_seed_range_panel(ui: &mut Ui, state: &mut ConfigureState, history: &SearchHistory) {
    let active_chs: Vec<String> = state.active_channels().into_iter().map(|(n, _)| n).collect();

    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());
        panel_title(ui, "Seed range", |_| {});

        form_row(ui, "Length", |ui| {
            segmented(
                ui,
                &mut state.range_mode,
                &[
                    (RangeMode::Continuous, "Until stopped", ""),
                    (RangeMode::FixedCount, "Fixed count", ""),
                    (RangeMode::ExplicitBounds, "Exact range", ""),
                ],
            );
        });

        let num_field = |ui: &mut Ui, text: &mut String, hint: &str| {
            ui.add(text_field(text, 110.0, &hint, true))
        };
        form_row(ui, "Start at", |ui| {
            ui.horizontal(|ui| {
                num_field(ui, &mut state.start_offset_text, "0");
                match state.range_mode {
                    RangeMode::Continuous => {}
                    RangeMode::FixedCount => {
                        ui.label(dim("count"));
                        num_field(ui, &mut state.seed_count_text, "100B");
                    }
                    RangeMode::ExplicitBounds => {
                        ui.label(dim("end"));
                        num_field(ui, &mut state.end_offset_text, "100B");
                    }
                }
            });
            if state.range_mode == RangeMode::FixedCount {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    for p in ["10B", "50B", "100B", "500B", "1T"] {
                        if link(ui, p).clicked() {
                            state.seed_count_text = p.to_string();
                        }
                    }
                });
            } else {
                ui.label(small("Accepts 0, 500M, 50B, 1.5T…"));
            }
        });

        form_row(ui, "", |ui| {
            ui.checkbox(&mut state.auto_skip_searched, "Skip seeds already searched");
            ui.add(
                egui::Label::new(small(
                    "Tracked per preset & tuning — changing biomes, gates, or coarse ratio starts a fresh range.",
                ))
                .wrap(),
            );
        });

        match (state.resolved_base_seed(), state.resolved_range()) {
            (Ok(base_seed), Ok((rs, re))) => {
                let dedup_cfg = state.dedup_config(base_seed);
                let (prior, overlap, next_u) =
                    history.preview_dedup(&dedup_cfg, &active_chs, rs, re);
                inset().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if prior == 0 {
                        ui.label(dim("Fresh range — nothing searched yet with these settings."));
                        return;
                    }
                    let (txt, col) = if overlap == 0 {
                        (format!("{} searched before with these settings; none overlap this range.", fmt_seeds(prior)), TEXT_DIM)
                    } else if state.auto_skip_searched {
                        (format!("{} already searched with these settings — will be skipped.", fmt_seeds(overlap)), GOOD)
                    } else {
                        (format!("{} in this range were already searched and will be repeated.", fmt_seeds(overlap)), WARN)
                    };
                    ui.label(RichText::new(txt).color(col));
                    if let Some(ch) = active_chs.first() {
                        let cov = history.covered_intervals(&dedup_cfg, ch);
                        paint_mini_coverage_bar(ui, &cov, rs, re);
                    }
                    if next_u > rs && link(ui, &format!("Start at first unsearched seed ({})", fmt_seeds(next_u))).clicked() {
                        state.start_offset_text = fmt_compact_input(next_u);
                    }
                });
            }
            (Err(e), _) | (_, Err(e)) => {
                ui.label(RichText::new(e).color(BAD));
            }
        }
    });
}

fn render_advanced_panel(ui: &mut Ui, state: &mut ConfigureState, detected_gpus: &[(usize, String, u32)]) {
    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());
        egui::CollapsingHeader::new(RichText::new("Advanced").strong())
            .id_salt("cfg_advanced")
            .show(ui, |ui| {
                ui.add_space(4.0);
                form_row(ui, "Name", |ui| {
                    ui.add(
                        text_field(&mut state.session_label, ui.available_width(), "Auto-generated if blank", false),
                    );
                });
                form_row(ui, "Seed stream", |ui| {
                    segmented(
                        ui,
                        &mut state.stream_origin,
                        &[
                            (StreamOrigin::Canonical, "Shared", "Canonical stream — coverage is shared across all sessions"),
                            (StreamOrigin::CustomSeed, "Custom", "Start the stream from your own base seed"),
                        ],
                    );
                    if state.stream_origin == StreamOrigin::CustomSeed {
                        ui.horizontal(|ui| {
                            ui.add(
                                text_field(&mut state.custom_seed_text, 190.0, "i64 or 0x…", true),
                            );
                            if ui.button("Random").clicked() {
                                let t = std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .map_or(1, |d| d.as_nanos() as u64);
                                state.custom_seed_text = (mix64(t ^ 0x9e3779b97f4a7c15) as i64).to_string();
                            }
                        });
                    }
                });
                if detected_gpus.len() != 1 {
                    form_row(ui, "GPUs", |ui| {
                        if detected_gpus.is_empty() {
                            ui.label(RichText::new("None detected").color(BAD));
                        }
                        for (idx, name, cus) in detected_gpus {
                            let mut on = state.selected_gpus.contains(idx);
                            if ui.checkbox(&mut on, format!("{name} ({cus} SM)")).changed() {
                                if on {
                                    state.selected_gpus.insert(*idx);
                                } else {
                                    state.selected_gpus.remove(idx);
                                }
                            }
                        }
                    });
                }
                form_row(ui, "CPU threads", |ui| {
                    ui.add(egui::Slider::new(&mut state.cpu_threads, 1..=state.max_cpu_threads.max(1)));
                });
                if state.active_channels().len() > 1 {
                    form_row(ui, "Channel slice", |ui| {
                        ui.add(egui::Slider::new(&mut state.slice_secs, 3.0..=60.0).fixed_decimals(0).suffix(" s"));
                        ui.label(small("Seconds spent per GPU channel before rotating to the next."));
                    });
                }
            });
    });
}

const BIOME_GROUPS: &[(&str, &[&str])] = &[
    ("Caves", &["dripstone_caves", "deep_dark", "lush_caves", "sulfur_caves"]),
    ("Hot", &["desert", "warm_ocean", "badlands", "wooded_badlands", "eroded_badlands"]),
    ("Cold", &["frozen_ocean", "snowy_taiga", "deep_frozen_ocean", "snowy_plains", "ice_spikes", "frozen_river", "snowy_beach"]),
    ("Oceans", &["ocean", "deep_ocean", "warm_ocean", "lukewarm_ocean", "deep_lukewarm_ocean", "cold_ocean", "deep_cold_ocean", "frozen_ocean", "deep_frozen_ocean"]),
    ("Rivers", &["river", "frozen_river"]),
    ("Peaks & swamps", &["swamp", "mangrove_swamp", "grove", "snowy_slopes", "frozen_peaks", "jagged_peaks", "stony_peaks", "stony_shore"]),
];

fn render_biome_panel(ui: &mut Ui, state: &mut ConfigureState, history: &SearchHistory) {
    let overworld: Vec<&BiomeSpec> = ALL_BIOMES.iter().filter(|b| b.dim == DIM_OVERWORLD).collect();
    let large = state.large_biomes;
    let is_origin = state.scope.is_origin_only();
    let n_custom = state.biome_rules.values().filter(|r| !r.is_default()).count()
        + state.channel_tuning.values().filter(|c| !c.is_default()).count();

    let query = state.biome_search.trim().to_ascii_lowercase();
    let filtered: Vec<&BiomeSpec> = overworld
        .iter()
        .copied()
        .filter(|b| query.is_empty() || b.name.to_ascii_lowercase().contains(&query) || b.slug.contains(&query))
        .collect();

    panel().show(ui, |ui| {
        let mut submit = false;
        panel_title(ui, "Biomes", |ui| {
            let lbl = if n_custom > 0 { format!("Rules & GPU gates ({n_custom})") } else { "Rules & GPU gates".to_string() };
            if link(ui, &lbl).clicked() {
                state.show_advanced_rules = !state.show_advanced_rules;
            }
            let wr_ov = wr_override_count();
            let wr_lbl = if wr_ov > 0 { "Update WRs ●" } else { "Update WRs" };
            if link(ui, wr_lbl)
                .on_hover_text("Scan a WR spreadsheet (.xlsx / .csv / Google Sheets URL) to update all current WR targets")
                .clicked()
            {
                state.show_wr_sync = !state.show_wr_sync;
            }
            let resp = ui.add(
                text_field(&mut state.biome_search, 200.0, "Type to find a biome…", false),
            );
            if std::mem::take(&mut state.focus_search) {
                resp.request_focus();
            }
            submit = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        });
        if submit && filtered.len() == 1 {
            state.selected_biomes.insert(filtered[0].slug.to_string());
            state.biome_search.clear();
        }

        // Selection summary + one-click groups
        ui.horizontal_wrapped(|ui| {
            let channels = state.active_channels();
            let ch_tip = channels.iter().map(|(n, c)| format!("{n}: {c} biomes")).collect::<Vec<_>>().join("\n");
            let summary = match state.selected_biomes.len() {
                0 => "Searching all 56 — click biomes to narrow".to_string(),
                n => format!("{n} selected"),
            };
            ui.label(RichText::new(summary).strong()).on_hover_text(format!("GPU channels\n{ch_tip}"));
            ui.add_space(8.0);
            ui.spacing_mut().item_spacing.x = 12.0;
            if !query.is_empty() && !filtered.is_empty() && link(ui, &format!("Select {} shown", filtered.len())).clicked() {
                state.selected_biomes.extend(filtered.iter().map(|b| b.slug.to_string()));
            }
            for (name, slugs) in BIOME_GROUPS {
                if link(ui, name).clicked() {
                    state.selected_biomes = slugs.iter().map(|s| s.to_string()).collect();
                }
            }
            if link(ui, "Not yet beaten").on_hover_text("Biomes where you have not beaten the world record").clicked() {
                state.selected_biomes = overworld
                    .iter()
                    .filter(|b| !history.best_find_for_biome(b.slug, large, is_origin).map_or(false, |f| f.is_wr))
                    .map(|b| b.slug.to_string())
                    .collect();
            }
            if !state.selected_biomes.is_empty() && link(ui, "Clear").clicked() {
                state.selected_biomes.clear();
            }
        });
        ui.add_space(6.0);

        let cols = ((ui.available_width() / 230.0).floor() as usize).clamp(1, 4);
        let gap = 6.0;
        let tile_w = (ui.available_width() - gap * (cols as f32 - 1.0)) / cols as f32;
        if filtered.is_empty() {
            ui.label(dim(format!("No biome matches \"{}\".", state.biome_search)));
        }
        for row in filtered.chunks(cols) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for b in row {
                    let pb = history.best_find_for_biome(b.slug, large, is_origin);
                    let rule = state.biome_rules.get(b.slug).filter(|r| !r.is_default());
                    let sel = state.selected_biomes.contains(b.slug);
                    let resp = biome_row(ui, tile_w, b, large, is_origin, pb.map(|f| (f.pct, f.is_wr)), rule, sel);
                    if resp.secondary_clicked() {
                        state.select_rule_biome(b.slug);
                        state.rules_subtab = RulesSubTab::BiomeAndGate;
                        state.show_advanced_rules = true;
                    } else if resp.clicked() {
                        if !state.selected_biomes.remove(b.slug) {
                            state.selected_biomes.insert(b.slug.to_string());
                        }
                        if state.selected_biomes.len() == overworld.len() {
                            state.selected_biomes.clear();
                        }
                    }
                }
            });
        }
        ui.add_space(4.0);
        ui.label(small("Right side: your best as % of the world record, or the record size. Right-click a biome for rules."));
        if n_custom > 0 {
            render_active_rules_strip(ui, state);
        }
    });

    if state.show_advanced_rules {
        let mut open = true;
        egui::Window::new("Rules & GPU gates")
            .id(egui::Id::new("rules_window"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(510.0)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ui.ctx().screen_rect().center())
            .show(ui.ctx(), |ui| render_rules_panel(ui, state, &overworld, large, is_origin));
        state.show_advanced_rules &= open;
    }
}

pub fn render_wr_sync_window(ctx: &egui::Context, state: &mut ConfigureState) {
    if !state.show_wr_sync {
        return;
    }
    let mut open = true;
    egui::Window::new("Update world records")
        .id(egui::Id::new("wr_sync_window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(540.0)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(ctx.screen_rect().center())
        .show(ctx, |ui| render_wr_sync_modal(ui, state));
    state.show_wr_sync &= open;
}

fn render_wr_sync_modal(ui: &mut Ui, state: &mut ConfigureState) {
    ui.add_space(4.0);
    ui.add(
        egui::Label::new(small(
            "Scans the official Minecraft Biomes spreadsheet (Google Sheets URL, .xlsx workbook, or .csv/.tsv export) and updates WR targets across all Overworld modes. You can also drag and drop a file onto this window.",
        ))
        .wrap(),
    );
    ui.add_space(8.0);

    let busy = state.is_wr_syncing();

    form_row(ui, "Google Sheet", |ui| {
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 108.0).max(160.0);
            ui.add(text_field(&mut state.wr_sync_url, w, "https://docs.google.com/spreadsheets/d/…", false));
            if ui
                .add_enabled(!busy && !state.wr_sync_url.trim().is_empty(), egui::Button::new("Sync live"))
                .on_hover_text("Fetch all Overworld tabs directly from Google Sheets")
                .clicked()
            {
                let url = state.wr_sync_url.trim().to_string();
                state.start_wr_sync(url, ui.ctx());
            }
        });
    });

    form_row(ui, "Local file", |ui| {
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 166.0).max(120.0);
            ui.add(text_field(&mut state.wr_sync_file, w, ".xlsx, .csv, .tsv, or RECORDS_*.md", false));
            if ui
                .add_enabled(!busy, egui::Button::new("Browse…"))
                .clicked()
            {
                if let Some(p) = pick_spreadsheet_file() {
                    state.wr_sync_file = p.clone();
                    state.start_wr_sync(p, ui.ctx());
                }
            }
            if ui
                .add_enabled(!busy && !state.wr_sync_file.trim().is_empty(), egui::Button::new("Scan"))
                .clicked()
            {
                let p = state.wr_sync_file.trim().to_string();
                state.start_wr_sync(p, ui.ctx());
            }
        });
    });

    form_row(ui, "Target sheet", |ui| {
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("wr_target_combo")
                .selected_text(state.wr_sync_target.label())
                .width(170.0)
                .show_ui(ui, |ui| {
                    for t in [
                        WrSheetTarget::Auto,
                        WrSheetTarget::LargeBiomes,
                        WrSheetTarget::LargeBiomesOrigin,
                        WrSheetTarget::DefaultWorld,
                        WrSheetTarget::DefaultWorldOrigin,
                    ] {
                        ui.selectable_value(&mut state.wr_sync_target, t, t.label());
                    }
                });
            ui.checkbox(&mut state.wr_sync_include_ai, "Include AI Assisted tabs")
                .on_hover_text("Takes the higher of human and AI Assisted records per biome");
        });
        ui.label(small("Auto-detect classifies all tabs in a Google Sheet or .xlsx workbook automatically."));
    });

    let ov_cnt = wr_override_count();
    ui.horizontal(|ui| {
        if busy {
            ui.spinner();
            ui.label(dim("Scanning spreadsheet…"));
        } else if ov_cnt > 0 {
            ui.label(small(format!("{ov_cnt} synced WR value(s) active (saved in .mycelium_wrs.tsv)")));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if link(ui, "Reset to built-in defaults").clicked() {
                    let _ = reset_wrs_to_defaults();
                    state.wr_sync_result = None;
                }
            });
        } else {
            ui.label(small("Using built-in WR values."));
        }
    });

    if let Some(res) = &state.wr_sync_result {
        ui.add_space(6.0);
        inset().show(ui, |ui| {
            ui.set_width(ui.available_width());
            match res {
                Ok(rep) => {
                    let msg = if rep.changes.is_empty() {
                        format!(
                            "✓ {} — {} rows checked, all {} WR values already up to date.",
                            rep.source, rep.rows_matched, rep.unchanged
                        )
                    } else {
                        format!(
                            "✓ {} — updated {} WR(s) ({} unchanged across {} rows).",
                            rep.source,
                            rep.changes.len(),
                            rep.unchanged,
                            rep.rows_matched
                        )
                    };
                    ui.label(RichText::new(msg).color(GOOD));
                    if !rep.changes.is_empty() {
                        ui.add_space(6.0);
                        egui::ScrollArea::vertical()
                            .id_salt("wr_diff_scroll")
                            .max_height(190.0)
                            .show(ui, |ui| {
                                egui::Grid::new("wr_diff_grid")
                                    .num_columns(4)
                                    .spacing([12.0, 4.0])
                                    .show(ui, |ui| {
                                        for c in &rep.changes {
                                            let mode = format!(
                                                "{}{}",
                                                if c.large { "LB" } else { "Default" },
                                                if c.origin { " (0,0)" } else { "" }
                                            );
                                            let pct = if c.old_area > 0 {
                                                (c.new_area as f64 / c.old_area as f64 - 1.0) * 100.0
                                            } else {
                                                0.0
                                            };
                                            ui.label(RichText::new(c.biome_name).size(FS_SMALL).color(TEXT));
                                            ui.label(small(mode));
                                            ui.label(
                                                RichText::new(format!("{} → {}", fmt_area(c.old_area), fmt_area(c.new_area)))
                                                    .monospace()
                                                    .size(FS_SMALL)
                                                    .color(TEXT_DIM),
                                            );
                                            ui.label(
                                                RichText::new(format!("{pct:+.1}%"))
                                                    .monospace()
                                                    .size(FS_SMALL)
                                                    .color(if c.new_area > c.old_area { WARN } else { GOOD }),
                                            );
                                            ui.end_row();
                                        }
                                    });
                            });
                    }
                }
                Err(e) => {
                    ui.add(egui::Label::new(RichText::new(e).color(BAD)).wrap());
                }
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn biome_row(
    ui: &mut Ui,
    width: f32,
    b: &BiomeSpec,
    large: bool,
    is_origin: bool,
    pb: Option<(f64, bool)>,
    rule: Option<&BiomeRuleConfig>,
    selected: bool,
) -> egui::Response {
    let wr = b.wr_target(large, is_origin);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 30.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let r = CornerRadius::same(R_CTRL);
    let fill = if selected { Color32::from_rgb(26, 40, 60) } else if hovered { BG_RAISED } else { BG_INPUT };
    p.rect_filled(rect, r, fill);
    p.rect_stroke(
        rect,
        r,
        Stroke::new(1.0_f32, if selected { ACCENT.gamma_multiply(0.7) } else if hovered { BORDER_STRONG } else { BORDER }),
        egui::StrokeKind::Inside,
    );

    // Checkbox
    let cb = Rect::from_center_size(Pos2::new(rect.left() + 15.0, rect.center().y), Vec2::splat(14.0));
    if selected {
        p.rect_filled(cb, CornerRadius::same(3), ACCENT);
        let s = Stroke::new(1.8_f32, Color32::WHITE);
        p.line_segment([cb.left_center() + Vec2::new(3.0, 0.0), cb.center_bottom() + Vec2::new(-1.0, -3.5)], s);
        p.line_segment([cb.center_bottom() + Vec2::new(-1.0, -3.5), cb.right_top() + Vec2::new(-3.0, 3.5)], s);
    } else {
        p.rect_stroke(cb, CornerRadius::same(3), Stroke::new(1.0_f32, BORDER_STRONG), egui::StrokeKind::Inside);
    }
    // Biome color swatch
    let sw = Rect::from_center_size(Pos2::new(rect.left() + 34.0, rect.center().y), Vec2::new(4.0, 16.0));
    p.rect_filled(sw, CornerRadius::same(1), biome_color(b.id));

    let font = egui::FontId::proportional(13.0);
    let mfont = egui::FontId::monospace(11.0);
    let (right_txt, right_col) = if let Some(rl) = rule {
        (format_rule_tag(rl), WARN)
    } else if let Some((pct, is_wr)) = pb {
        (if is_wr { "WR".to_string() } else { format!("{pct:.0}%") }, if is_wr { WARN } else { GOOD })
    } else {
        (fmt_area(wr), TEXT_FAINT)
    };
    let rg = p.layout_no_wrap(right_txt, mfont, right_col);
    let rx = rect.right() - 10.0 - rg.size().x;
    p.galley(Pos2::new(rx, rect.center().y - rg.size().y * 0.5), rg, right_col);
    let name_max = rx - (rect.left() + 44.0) - 6.0;
    let ng = p.layout(b.name.to_string(), font, if selected { TEXT } else { TEXT_DIM }, name_max.max(20.0));
    let ng = if ng.rows.len() > 1 {
        p.layout_no_wrap(b.name.to_string(), egui::FontId::proportional(11.5), if selected { TEXT } else { TEXT_DIM })
    } else {
        ng
    };
    p.galley(Pos2::new(rect.left() + 44.0, rect.center().y - ng.size().y * 0.5), ng, TEXT);

    let mut tip = format!("{}\nWorld record: {} blocks²", b.name, fmt_area(wr));
    if let Some((pct, is_wr)) = pb {
        tip += &format!("\nYour best: {pct:.1}% of WR{}", if is_wr { " (record!)" } else { "" });
    }
    if let Some(rl) = rule {
        tip += &format!("\nRule: {}", format_rule_tag(rl));
    }
    tip += "\n\nClick to select · Right-click for rules";
    resp.on_hover_text(tip)
}

fn render_ulb_panel(ui: &mut Ui, state: &mut ConfigureState) {
    let base = UlbTuningConfig::from_preset_name(&state.ulb_preset);
    panel().show(ui, |ui| {
        let dirty = state.ulb_tuning != base;
        let mut reset = false;
        panel_title(ui, "Mushroom Fields gates", |ui| {
            if dirty {
                reset = ui.button("Reset to template").clicked();
                ui.label(RichText::new("modified").size(FS_SMALL).color(WARN));
            }
        });
        if reset {
            let key = state.ulb_preset.clone();
            state.set_ulb_template(&key);
        }
        ui.label(small("Tighter gates = more seeds/sec but may miss records; looser = higher recall."));
        ui.add_space(8.0);

        let t = &mut state.ulb_tuning;
        let drag_f = |ui: &mut Ui, v: &mut f32, speed: f64, lo: f32, hi: f32, dec: usize| {
            ui.add(egui::DragValue::new(v).speed(speed).range(lo..=hi).fixed_decimals(dec));
        };
        let drag_u = |ui: &mut Ui, v: &mut u32, hi: u32| {
            ui.add(egui::DragValue::new(v).speed(1).range(0..=hi));
        };

        group_label(ui, "Stage 0 · phase gate");
        egui::Grid::new("ulb_s0").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
            ui.label(dim("p (q_max) <"));
            ui.horizontal(|ui| {
                drag_f(ui, &mut t.q_max, 0.01, 0.10, 4.00, 2);
                ui.spacing_mut().item_spacing.x = 12.0;
                for v in [0.85f32, 1.15, 1.50, 2.00] {
                    if link(ui, &format!("{v:.2}")).clicked() {
                        t.q_max = v;
                    }
                }
            });
            ui.end_row();
            ui.label(dim("Octave weights"));
            ui.horizontal(|ui| {
                ui.label(small("w0"));
                drag_f(ui, &mut t.w0, 0.5, 0.0, 1000.0, 1);
                ui.label(small("w1"));
                drag_f(ui, &mut t.w1, 0.2, 0.0, 500.0, 1);
                ui.label(small("w2"));
                drag_f(ui, &mut t.w2, 0.1, 0.0, 200.0, 1);
            });
            ui.end_row();
        });
        ui.add_space(10.0);

        ui.columns(2, |cols| {
            for (i, ui) in cols.iter_mut().enumerate() {
                let (title, g4, s8, c128, m01, m04) = if i == 0 {
                    ("Stages 2–4 · A side", &mut t.gate_0a, &mut t.s8_0a, &mut t.min_a01_c128, &mut t.min_a01, &mut t.min_a04)
                } else {
                    ("Stages 5B–5C · B side", &mut t.gate_0b, &mut t.s8_0b, &mut t.min_b01_c128, &mut t.min_b01, &mut t.min_b04)
                };
                group_label(ui, title);
                egui::Grid::new(("ulb_side", i)).num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                    ui.label(dim("4-term gate"));
                    drag_f(ui, g4, 0.1, -30.0, 0.0, 2);
                    ui.end_row();
                    ui.label(dim("8-term gate"));
                    drag_f(ui, s8, 0.1, -40.0, 0.0, 2);
                    ui.end_row();
                    ui.label(dim("min 01 (c128)"));
                    drag_u(ui, c128, 128);
                    ui.end_row();
                    ui.label(dim("min 01 (256)"));
                    drag_u(ui, m01, 256);
                    ui.end_row();
                    ui.label(dim("min 04 (5-oct)"));
                    drag_u(ui, m04, 256);
                    ui.end_row();
                });
            }
        });
        ui.add_space(10.0);

        group_label(ui, "Stage 6 · CRT & report floor");
        egui::Grid::new("ulb_s6").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
            ui.label(dim("min A04+B04"));
            drag_u(ui, &mut t.min_ab_sum, 512);
            ui.end_row();
            ui.label(dim("min coll (10-oct)"));
            drag_u(ui, &mut t.min_coll_cnt, 256);
            ui.end_row();
            ui.label(dim("Min report area"));
            ui.horizontal(|ui| {
                let resp = ui.add(
                    text_field(&mut state.ulb_min_area_text, 90.0, "175M", true),
                );
                if resp.changed() {
                    if let Some(v) = parse_seed_count(state.ulb_min_area_text.trim()).filter(|&v| v > 0) {
                        t.min_report_area = v;
                    }
                }
                ui.spacing_mut().item_spacing.x = 12.0;
                for v in [150_000_000u64, 175_000_000, 195_000_000, 200_000_000] {
                    if link(ui, &fmt_compact_input(v)).clicked() {
                        t.min_report_area = v;
                        state.ulb_min_area_text = fmt_compact_input(v);
                    }
                }
            });
            ui.end_row();
        });
    });
}

fn render_lava_panel(ui: &mut Ui, state: &mut ConfigureState) {
    let base = LavaTuningConfig::from_preset_name(&state.lava_preset);
    panel().show(ui, |ui| {
        let dirty = state.lava_tuning != base;
        let mut reset = false;
        panel_title(ui, "Lava Sea gates", |ui| {
            if dirty {
                reset = ui.button("Reset to template").clicked();
                ui.label(RichText::new("modified").size(FS_SMALL).color(WARN));
            }
        });
        if reset {
            let key = state.lava_preset.clone();
            state.set_lava_template(&key);
        }
        ui.label(small(
            "6-phase Neyman-Pearson LUT + sparse Oct-0/1 monopole torus + CRT flood-fill + exact vanilla 3D verifier.",
        ));
        ui.add_space(6.0);

        inset().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(small("Targets (YouTube WRs):"));
                ui.label(RichText::new(format!("Vol > {}", fmt_area(WR_VIDEO_VOLUME))).size(FS_SMALL).color(WARN));
                ui.label(small("·"));
                ui.label(RichText::new(format!("Open > {}", fmt_area(WR_VIDEO_OPEN))).size(FS_SMALL).color(WARN));
                ui.label(small("·"));
                ui.label(RichText::new(format!("Len > {:.0}b", WR_VIDEO_LENGTH)).size(FS_SMALL).color(WARN));
                ui.label(small("·"));
                ui.label(RichText::new(format!("Sq80 > {}×{}", WR_VIDEO_SQUARE80, WR_VIDEO_SQUARE80)).size(FS_SMALL).color(WARN));
            });
        });
        ui.add_space(10.0);

        let t = &mut state.lava_tuning;
        let drag_f = |ui: &mut Ui, v: &mut f32, speed: f64, lo: f32, hi: f32, dec: usize| {
            ui.add(egui::DragValue::new(v).speed(speed).range(lo..=hi).fixed_decimals(dec));
        };

        group_label(ui, "Stage 0 · 6-phase Neyman-Pearson gate");
        egui::Grid::new("lava_s0").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
            ui.label(dim("q_max <"));
            ui.horizontal(|ui| {
                drag_f(ui, &mut t.q_max, 0.0002, 0.0020, 0.0400, 4);
                ui.spacing_mut().item_spacing.x = 12.0;
                for v in [0.0075f32, 0.0090, 0.0105, 0.0140] {
                    if link(ui, &format!("{v:.4}")).clicked() {
                        t.q_max = v;
                    }
                }
            });
            ui.end_row();
            ui.label(dim("Core 4-phase bypass"));
            ui.horizontal(|ui| {
                drag_f(ui, &mut t.core_q_fraction, 0.01, 0.0, 0.80, 2);
                ui.label(small("0 = off · 0.36 = bypass cave_layer when cc0+cc1 are ultra-tight"));
            });
            ui.end_row();
            ui.label(dim("Phase weights"));
            ui.horizontal(|ui| {
                ui.label(small("cc0"));
                drag_f(ui, &mut t.w_cc0, 0.05, 0.0, 10.0, 2);
                ui.label(small("cc1"));
                drag_f(ui, &mut t.w_cc1, 0.05, 0.0, 10.0, 2);
                ui.label(small("cl0"));
                drag_f(ui, &mut t.w_cl, 0.05, 0.0, 5.0, 2);
            });
            ui.end_row();
        });
        ui.add_space(10.0);

        group_label(ui, "Stages 2–3 · Sparse monopole torus & CRT");
        egui::Grid::new("lava_s23").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
            ui.label(dim("CRT radius"));
            segmented(
                ui,
                &mut t.crt_rad,
                &[
                    (1, "±1 (9 tiles)", "Fastest (~60–96 B/s)"),
                    (2, "±2 (25 tiles)", "Wider spatial reach for split peaks & long rivers"),
                ],
            );
            ui.end_row();
            ui.label(dim("Peak / sum gates"));
            ui.horizontal(|ui| {
                ui.label(small("hi"));
                drag_f(ui, &mut t.hi_cut, 0.01, 0.40, 1.20, 2);
                ui.label(small("lo"));
                drag_f(ui, &mut t.lo_cut, 0.01, 0.30, 1.10, 2);
                ui.label(small("sum"));
                drag_f(ui, &mut t.sum_min, 0.01, 0.80, 2.20, 2);
                ui.label(small("ab01"));
                drag_f(ui, &mut t.ab01_cut, 0.01, 0.40, 1.50, 2);
            });
            ui.end_row();
        });
        ui.add_space(10.0);

        group_label(ui, "GPU emission & batch size");
        egui::Grid::new("lava_emit").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
            ui.label(dim("Min GPU vol / span / sq"));
            ui.horizontal(|ui| {
                ui.label(small("vol"));
                drag_f(ui, &mut t.min_gpu_vol, 5000.0, 150_000.0, 900_000.0, 0);
                ui.label(small("span"));
                drag_f(ui, &mut t.min_gpu_span, 10.0, 400.0, 1600.0, 0);
                ui.label(small("sq"));
                drag_f(ui, &mut t.min_gpu_sq, 8.0, 160.0, 640.0, 0);
            });
            ui.end_row();
            ui.label(dim("Batch size (M seeds)"));
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut t.batch_m).speed(8).range(16..=2048));
                ui.spacing_mut().item_spacing.x = 12.0;
                for v in [67u32, 268, 536, 1073] {
                    if link(ui, &format!("{v}M")).clicked() {
                        t.batch_m = v;
                    }
                }
            });
            ui.end_row();
        });
    });
}

fn render_rules_panel(ui: &mut Ui, state: &mut ConfigureState, overworld: &[&BiomeSpec], large: bool, is_origin: bool) {
    let single_biome_slug: Option<String> = if state.selected_biomes.len() == 1 {
        state.selected_biomes.iter().next().cloned()
    } else {
        None
    };
    let is_single_biome = single_biome_slug.is_some();
    let active_chs: Vec<String> = state.active_channels().into_iter().map(|(n, _)| n).collect();
    let multi_channel = active_chs.len() > 1;
    if !multi_channel {
        state.rules_subtab = RulesSubTab::BiomeAndGate;
    }
    if let Some(ref only_slug) = single_biome_slug {
        if state.editing_rule_biome != *only_slug {
            state.select_rule_biome(only_slug);
        }
    }

    ui.add_space(4.0);
    let has_overrides = !state.biome_rules.is_empty() || !state.channel_tuning.is_empty();
    if multi_channel || has_overrides {
        ui.horizontal(|ui| {
            if multi_channel {
                segmented(
                    ui,
                    &mut state.rules_subtab,
                    &[(RulesSubTab::BiomeAndGate, "Per biome", ""), (RulesSubTab::AllChannels, "GPU channels", "")],
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if has_overrides && link(ui, "Reset all").clicked() {
                    state.biome_rules.clear();
                    state.channel_tuning.clear();
                    state.rule_min_area_text.clear();
                    state.rule_y_text.clear();
                    state.rule_coarse_text.clear();
                }
            });
        });
        ui.add_space(8.0);
    }

    if multi_channel && state.rules_subtab == RulesSubTab::AllChannels {
        if !active_chs.contains(&state.editing_channel) {
            if let Some(first) = active_chs.first() {
                state.editing_channel = first.clone();
            }
        }
        form_row(ui, "Channel", |ui| {
            egui::ComboBox::from_id_salt("ch_combo").selected_text(state.editing_channel.as_str()).show_ui(ui, |ui| {
                for ch in &active_chs {
                    let custom = state.channel_tuning.get(ch.as_str()).map_or(false, |c| !c.is_default());
                    let lbl = if custom { format!("{ch}  (modified)") } else { ch.clone() };
                    ui.selectable_value(&mut state.editing_channel, ch.clone(), lbl);
                }
            });
        });
        let ch = state.editing_channel.clone();
        render_channel_gates(ui, state, &ch, large);
        render_active_rules_strip(ui, state);
        return;
    }

    let cur_slug = state.editing_rule_biome.clone();
    let spec = find_biome(&cur_slug).unwrap_or(overworld[0]);
    let wr = spec.wr_target(large, is_origin);

    form_row(ui, "Biome", |ui| {
        if is_single_biome {
            ui.horizontal(|ui| {
                let (sw, _) = ui.allocate_exact_size(Vec2::new(5.0, 16.0), Sense::hover());
                ui.painter().rect_filled(sw, CornerRadius::same(1), biome_color(spec.id));
                ui.label(RichText::new(spec.name).strong().color(TEXT));
            });
        } else {
            let mut picked = cur_slug.clone();
            let selectable: Vec<&BiomeSpec> = overworld
                .iter()
                .copied()
                .filter(|b| state.selected_biomes.is_empty() || state.selected_biomes.contains(b.slug))
                .collect();
            egui::ComboBox::from_id_salt("rule_biome_combo")
                .selected_text(spec.name)
                .width(220.0)
                .height(400.0)
                .show_ui(ui, |ui| {
                    for b in &selectable {
                        let has = state.biome_rules.get(b.slug).map_or(false, |r| !r.is_default());
                        let lbl = if has { format!("{}  (rule)", b.name) } else { b.name.to_string() };
                        ui.selectable_value(&mut picked, b.slug.to_string(), lbl);
                    }
                });
            if picked != cur_slug {
                state.select_rule_biome(&picked);
            }
        }
        ui.horizontal(|ui| {
            ui.label(small(format!(
                "{} world record {} blocks²",
                if is_origin { "(0, 0)" } else { "Overall" },
                fmt_area(wr)
            )));
            if !is_origin {
                if let Some(sn) = sniper_profile(&state.editing_rule_biome, large) {
                    if state.active_sniper_profile().map_or(true, |a| a.slug != sn.slug || a.large != sn.large) {
                        ui.add_space(6.0);
                        if link(ui, &format!("Load {} sniper", sn.channel))
                            .on_hover_text(format!("Apply WR-calibrated sniper preset: {}", sn.summary_line()))
                            .clicked()
                        {
                            state.apply_sniper_profile(sn);
                        }
                    }
                }
            }
        });
    });

    let slug = state.editing_rule_biome.clone();
    let mut rule = state.biome_rules.get(&slug).cloned().unwrap_or_default();

    form_row(ui, "Min size", |ui| {
        ui.horizontal(|ui| {
            let resp = ui.add(
                text_field(&mut state.rule_min_area_text, 90.0, "any", true),
            );
            if resp.changed() {
                let t = state.rule_min_area_text.trim();
                if t.is_empty() {
                    rule.min_area = None;
                } else if let Some(v) = parse_seed_count(t) {
                    rule.min_area = (v > 0).then_some(v);
                }
            }
            ui.spacing_mut().item_spacing.x = 12.0;
            for (lbl, mult) in [("50%", 0.5), ("85%", 0.85), ("100%", 1.0), ("150%", 1.5)] {
                if link(ui, lbl).on_hover_text(format!("{lbl} of world record")).clicked() {
                    let v = ((wr as f64) * mult).round() as u64;
                    rule.min_area = Some(v);
                    state.rule_min_area_text = fmt_compact_input(v);
                }
            }
            if rule.min_area.is_some() && link(ui, "any").clicked() {
                rule.min_area = None;
                state.rule_min_area_text.clear();
            }
        });
        ui.label(small("Only report finds at least this large (blocks²)."));
    });

    if !is_single_biome {
        form_row(ui, "Priority", |ui| {
            let mut p = rule.priority_boost.max(1);
            if segmented(
                ui,
                &mut p,
                &[
                    (1u32, "1×", "Normal CPU verification priority"),
                    (2, "2×", "Higher CPU verification priority when multiple biomes compete"),
                    (4, "4×", "Highest priority — verified first by CPU worker threads"),
                ],
            ) {
                rule.priority_boost = p;
            }
            ui.add(
                egui::Label::new(small(
                    "CPU verification weight — higher values get checked first when multiple biomes compete.",
                ))
                .wrap(),
            );
        });
    }

    let def_ratio = if spec.river() { 0.45 } else if large { 0.75 } else { 0.62 };
    form_row(ui, "Coarse ratio", |ui| {
        ui.horizontal(|ui| {
            let resp = ui.add(
                text_field(&mut state.rule_coarse_text, 64.0, &format!("{def_ratio:.2}"), true),
            );
            if resp.changed() {
                let t = state.rule_coarse_text.trim();
                if t.is_empty() {
                    rule.coarse_ratio = None;
                } else if let Ok(v) = t.parse::<f32>() {
                    if v.is_finite() {
                        rule.coarse_ratio = Some(v.clamp(0.10, 1.00));
                    }
                }
            }
            if rule.coarse_ratio.is_some() && link(ui, &format!("default ({def_ratio:.2})")).clicked() {
                rule.coarse_ratio = None;
                state.rule_coarse_text.clear();
            }
        });
        ui.add(
            egui::Label::new(small(
                "Fast grid pre-filter — skips slow exact flood-fill if the coarse estimate is below ratio × target (lower = higher recall, slower).",
            ))
            .wrap(),
        );
    });

    if spec.is_underground() {
        let def_y = spec.record_y(large, is_origin);
        form_row(ui, "Y level", |ui| {
            ui.horizontal(|ui| {
                let resp = ui.add(
                    text_field(&mut state.rule_y_text, 64.0, &def_y.to_string(), true),
                );
                if resp.changed() {
                    let t = state.rule_y_text.trim();
                    if t.is_empty() {
                        rule.sample_y = None;
                    } else if let Ok(y) = t.parse::<i32>() {
                        rule.sample_y = Some(y.clamp(-64, 320));
                    }
                }
                if rule.sample_y.is_some() && link(ui, &format!("default (Y={def_y})")).clicked() {
                    rule.sample_y = None;
                    state.rule_y_text.clear();
                }
            });
            ui.label(small(format!(
                "Cave depth in blocks where {} is sampled (default Y={def_y}).",
                spec.name
            )));
        });
    } else if rule.sample_y.is_some() {
        rule.sample_y = None;
        state.rule_y_text.clear();
    }

    form_row(ui, "", |ui| {
        ui.checkbox(&mut rule.keep_hunting_past_wr, "Keep hunting after beating the record");
    });

    // Batch apply to the current selection (only actionable when searching multiple biomes)
    if !is_single_biome {
        form_row(ui, "Apply to all", |ui| {
            ui.horizontal(|ui| {
                let targets: Vec<&BiomeSpec> = overworld
                    .iter()
                    .copied()
                    .filter(|b| state.selected_biomes.is_empty() || state.selected_biomes.contains(b.slug))
                    .collect();
                if ui.button("Min size = WR").on_hover_text("Set min size to the world record for every selected biome").clicked() {
                    for b in &targets {
                        state.biome_rules.entry(b.slug.to_string()).or_default().min_area = Some(b.wr_target(large, is_origin));
                    }
                    rule.min_area = Some(wr);
                    state.rule_min_area_text = fmt_compact_input(wr);
                }
                if ui.button("Keep hunting").on_hover_text("Keep hunting past the record for every selected biome").clicked() {
                    for b in &targets {
                        state.biome_rules.entry(b.slug.to_string()).or_default().keep_hunting_past_wr = true;
                    }
                    rule.keep_hunting_past_wr = true;
                }
            });
            ui.label(small("Applies to the selected biomes (or all 56 if none are selected)."));
        });
    }

    let prev = state.biome_rules.get(&slug).cloned().unwrap_or_default();
    if rule != prev {
        if rule.is_default() {
            state.biome_rules.remove(&slug);
        } else {
            state.biome_rules.insert(slug.clone(), rule);
        }
    }

    ui.add_space(6.0);
    let ch = if is_origin {
        primary_channel_for_biome(&slug, state.effective_scope().to_engine()).to_string()
    } else {
        state
            .active_sniper_profile()
            .filter(|p| p.slug == slug)
            .map(|p| p.channel.to_string())
            .or_else(|| {
                if state.selected_biomes.len() == 1
                    && state.selected_biomes.contains(&slug)
                    && state.channel_tuning.len() == 1
                {
                    state.channel_tuning.keys().next().cloned()
                } else {
                    None
                }
            })
            .unwrap_or_else(|| primary_channel_for_biome(&slug, state.effective_scope().to_engine()).to_string())
    };
    render_channel_gates(ui, state, &ch, large);
    render_active_rules_strip(ui, state);
}

fn render_channel_gates(ui: &mut Ui, state: &mut ConfigureState, ch_name: &str, large: bool) {
    let def = default_channel_tuning(ch_name, large);
    let mut cur = state.channel_tuning.get(ch_name).cloned().unwrap_or_default();

    inset().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            group_label(ui, &format!("GPU gates · {} · {}", ch_name, if large { "Large Biomes" } else { "Default" }));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !cur.is_default() && link(ui, "Reset").clicked() {
                    cur = ChannelTuningConfig::default();
                }
            });
        });
        ui.label(small("Tighter gates = faster seeds/s; looser = higher recall. Hover any label for details."));
        ui.add_space(4.0);
        egui::Grid::new(("gates", ch_name)).num_columns(4).spacing([12.0, 6.0]).show(ui, |ui| {
            let fields: [(&str, Option<f32>, &mut Option<f32>, f64, f32, f32, usize, &str); 7] = [
                ("p (q_max) <", def.q_max, &mut cur.q_max, 0.00005, 0.00002, 0.10, 5, "Stage-0 phase-alignment threshold — smaller skips more seeds (faster), larger checks more seeds"),
                (
                    if ch_name.starts_with("ORIG_") || ch_name == "LATTICE" { "orig_cut" } else { "hi_cut" },
                    def.hi_cut, &mut cur.hi_cut, 0.005, 0.05, 6.0, 3,
                    if ch_name.starts_with("ORIG_") || ch_name == "LATTICE" {
                        "Minimum 2-octave climate score at (0, 0) to send to CPU"
                    } else {
                        "Primary CRT peak threshold on A/B octave-0 field"
                    },
                ),
                (
                    if ch_name == "LATTICE" { "lat_cut" } else { "lo_cut" },
                    def.lo_cut, &mut cur.lo_cut, 0.005, 0.01, 6.0, 3,
                    if ch_name == "LATTICE" {
                        "Minimum 2-octave lattice climate score across ±30M to send to CPU"
                    } else {
                        "Secondary CRT partner peak threshold"
                    },
                ),
                ("sum_min", def.sum_min, &mut cur.sum_min, 0.005, 0.10, 2.0, 3, "Minimum combined A + B peak sum to form a CRT collision"),
                ("ab01_min", def.ab01_min, &mut cur.ab01_min, 0.005, 0.05, 2.0, 3, "Minimum 4-octave (A01+B01) plateau score to pass Stage 1"),
                ("q_w0", def.q_w0, &mut cur.q_w0, 0.01, 0.0, 1.0, 3, "Stage-0 weight on Octave 0 (raise toward 0.98 for Oct-0-dominated giants like Warm Ocean)"),
                ("q_w1", def.q_w1, &mut cur.q_w1, 0.01, 0.0, 1.0, 3, "Stage-0 weight on Octave 1 (lower toward 0.02 when Octave 1 can drift)"),
            ];
            let mut col = 0;
            for (lbl, default, slot, speed, lo, hi, dec, tip) in fields {
                let Some(d) = default else { continue };
                let eps = if dec == 5 { 1e-6 } else { 1e-4 };
                let mut v = slot.unwrap_or(d);
                let modified = slot.map_or(false, |sv| (sv - d).abs() >= eps);
                ui.label(RichText::new(lbl).color(if modified { WARN } else { TEXT_DIM }))
                    .on_hover_text(format!("{tip} (default {d:.dec$})"));
                if ui.add(egui::DragValue::new(&mut v).speed(speed).range(lo..=hi).fixed_decimals(dec)).changed() {
                    *slot = if (v - d).abs() < eps { None } else { Some(v) };
                }
                col += 1;
                if col % 2 == 0 {
                    ui.end_row();
                }
            }
            if let Some(def_tk) = def.top_k {
                let mut tk = cur.top_k.unwrap_or(def_tk);
                ui.label(RichText::new("top_k").color(if cur.top_k.is_some() { WARN } else { TEXT_DIM }))
                    .on_hover_text(format!("Max CRT collisions emitted per seed/sign (default {def_tk})"));
                if ui.add(egui::DragValue::new(&mut tk).speed(1).range(6..=96)).changed() {
                    cur.top_k = if tk == def_tk { None } else { Some(tk) };
                }
                col += 1;
                if col % 2 == 0 {
                    ui.end_row();
                }
            }
        });
    });

    if cur.is_default() {
        state.channel_tuning.remove(ch_name);
    } else {
        state.channel_tuning.insert(ch_name.to_string(), cur);
    }
}

/// Removable list of every active override; click to edit, ✕ to remove.
fn render_active_rules_strip(ui: &mut Ui, state: &mut ConfigureState) {
    let rules: Vec<(String, String)> = state
        .biome_rules
        .iter()
        .filter(|(_, r)| !r.is_default())
        .map(|(k, r)| (k.clone(), format!("{} {}", find_biome(k).map_or(k.as_str(), |b| b.name), format_rule_tag(r))))
        .collect();
    let chans: Vec<String> = state.channel_tuning.iter().filter(|(_, c)| !c.is_default()).map(|(k, _)| k.clone()).collect();
    if rules.is_empty() && chans.is_empty() {
        return;
    }
    ui.add_space(6.0);
    group_label(ui, "Active overrides");
    let mut edit_rule = None;
    let mut rm_rule = None;
    let mut edit_ch = None;
    let mut rm_ch = None;
    ui.horizontal_wrapped(|ui| {
        for (slug, txt) in &rules {
            if link(ui, txt).clicked() {
                edit_rule = Some(slug.clone());
            }
            if ui.small_button("×").on_hover_text("Remove rule").clicked() {
                rm_rule = Some(slug.clone());
            }
            ui.add_space(8.0);
        }
        for ch in &chans {
            if link(ui, &format!("{ch} gates")).clicked() {
                edit_ch = Some(ch.clone());
            }
            if ui.small_button("×").on_hover_text("Reset channel").clicked() {
                rm_ch = Some(ch.clone());
            }
            ui.add_space(8.0);
        }
    });
    if let Some(s) = rm_rule {
        state.biome_rules.remove(&s);
        if state.editing_rule_biome == s {
            state.select_rule_biome(&s);
        }
    }
    if let Some(s) = edit_rule {
        state.select_rule_biome(&s);
        state.rules_subtab = RulesSubTab::BiomeAndGate;
        state.show_advanced_rules = true;
    }
    if let Some(c) = rm_ch {
        state.channel_tuning.remove(&c);
    }
    if let Some(c) = edit_ch {
        state.editing_channel = c;
        state.rules_subtab = RulesSubTab::AllChannels;
        state.show_advanced_rules = true;
    }
}

fn format_rule_tag(r: &BiomeRuleConfig) -> String {
    let mut parts = Vec::new();
    if let Some(m) = r.min_area {
        parts.push(format!("≥{}", fmt_area(m)));
    }
    if r.keep_hunting_past_wr {
        parts.push("∞".to_string());
    }
    if let Some(y) = r.sample_y {
        parts.push(format!("Y{y}"));
    }
    if let Some(cr) = r.coarse_ratio {
        parts.push(format!("c{cr:.2}"));
    }
    if r.priority_boost > 1 {
        parts.push(format!("{}×", r.priority_boost));
    }
    parts.join(" ")
}

/// Horizontal bar of previously searched intervals (green) over the requested window (accent tint).
pub fn paint_mini_coverage_bar(ui: &mut Ui, covered: &[(u64, u64)], req_start: u64, req_end: Option<u64>) {
    let merged = merge_intervals(covered.to_vec());
    let max_cov = merged.last().map_or(0, |&(_, b)| b);
    let horizon = req_end
        .unwrap_or_else(|| max_cov.max(req_start).saturating_add(50_000_000_000))
        .max(max_cov)
        .max(1) as f64;

    let width = ui.available_width().max(60.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 6.0), Sense::hover());
    let p = ui.painter();
    let r = CornerRadius::same(2);
    p.rect_filled(rect, r, BG_RAISED);
    let x = |v: u64| rect.left() + rect.width() * (v as f64 / horizon).clamp(0.0, 1.0) as f32;
    let (rx0, rx1) = (x(req_start), req_end.map_or(rect.right(), x));
    if rx1 > rx0 {
        p.rect_filled(Rect::from_x_y_ranges(rx0..=rx1, rect.y_range()), r, ACCENT.gamma_multiply(0.35));
    }
    for (a, b) in merged {
        let (x0, x1) = (x(a), x(b));
        p.rect_filled(Rect::from_x_y_ranges(x0..=x1.max(x0 + 2.0), rect.y_range()), r, GOOD);
    }
}
