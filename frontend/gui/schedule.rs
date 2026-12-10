//! Scheduled multi-biome WR hunting queue ("set it and forget it").
//! Lets the user pick a WR category (LB/Default, Overall/(0,0)), auto-select all biomes
//! they don't yet hold the WR for (from the synced spreadsheet + local Mycelium history),
//! set a per-biome time limit (e.g. 10 min), and sequentially snipe each biome as a normal
//! History session with durable logs and seed deduplication.

use std::collections::BTreeMap;
use std::time::Instant;

use eframe::egui::{self, Align, Color32, CornerRadius, Layout, RichText, Sense, Stroke, Ui, Vec2};

use crate::biomes::{find_biome, BiomeSpec, ALL_BIOMES};
use crate::engine_control::LiveSearchSnapshot;
use crate::fleet::preview_fleet_channels;
use crate::gui::configure::ConfigureState;
use crate::gui::history::{
    BiomeRuleConfig, ChannelTuningConfig, EngineMode, ScopeKind, SearchHistory, SessionConfig,
};
use crate::gui::records::RecordsCategory;
use crate::gui::theme::{
    biome_color, danger_button, dim, dot, fmt_area, fmt_duration, fmt_seeds, inset, link,
    page_header, panel, panel_title, primary_button, progress_bar, segmented, small,
    stat_strip, text_field, ACCENT, BG_RAISED, BORDER, FS_SMALL, GAP, GOOD, R_CTRL, TEXT,
    TEXT_DIM, TEXT_FAINT, WARN,
};
use crate::mc_verify::DIM_OVERWORLD;
use crate::sniper::sniper_profile;
use crate::wr_sync::get_wr_meta;

fn pill(ui: &mut Ui, text: &str, color: Color32) {
    let bg = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 32);
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 110)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(egui::Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.0).strong().color(color));
        });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleSort {
    SmallestWr,
    LargestWr,
    ClosestPct,
    Name,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleItemStatus {
    Queued,
    Running,
    Done,
    BrokeWr,
    Skipped,
    Error,
}

#[derive(Clone, Debug)]
pub struct ScheduleItem {
    pub slug: String,
    pub status: ScheduleItemStatus,
    pub session_id: Option<u64>,
    pub best_area: u64,
    pub wr_target: u64,
    pub seeds_searched: u64,
    pub elapsed_secs: f64,
    pub note: String,
}

impl ScheduleItem {
    pub fn new(slug: &str, large: bool, origin: bool) -> Self {
        let wr_target = find_biome(slug).map_or(0, |b| b.wr_target(large, origin));
        Self {
            slug: slug.to_string(),
            status: ScheduleItemStatus::Queued,
            session_id: None,
            best_area: 0,
            wr_target,
            seeds_searched: 0,
            elapsed_secs: 0.0,
            note: String::new(),
        }
    }
}

pub struct ScheduleState {
    pub category: RecordsCategory,
    pub origin_turbo: bool,
    pub owner_handle: String,
    pub minutes_per_biome: u32,
    pub minutes_text: String,
    pub stop_on_wr: bool,
    pub loop_queue: bool,
    pub auto_skip_searched: bool,
    pub sort_order: ScheduleSort,
    pub search: String,
    pub queue: Vec<ScheduleItem>,

    // Runtime execution state (driven by MyceliumApp::poll_active_run)
    pub running: bool,
    pub current_idx: usize,
    pub round: u32,
    pub started_at: Option<Instant>,
    pub item_started_at: Option<Instant>,
    pub active_session_id: Option<u64>,
    pub skip_requested: bool,
}

impl ScheduleState {
    pub fn new(history: &SearchHistory) -> Self {
        let mut st = Self {
            category: RecordsCategory::LargeBiomes,
            origin_turbo: true,
            owner_handle: "Skyway1111".to_string(),
            minutes_per_biome: 10,
            minutes_text: "10".to_string(),
            stop_on_wr: true,
            loop_queue: false,
            auto_skip_searched: true,
            sort_order: ScheduleSort::SmallestWr,
            search: String::new(),
            queue: Vec::new(),
            running: false,
            current_idx: 0,
            round: 1,
            started_at: None,
            item_started_at: None,
            active_session_id: None,
            skip_requested: false,
        };
        st.select_missing_wrs(history);
        st
    }

    pub fn per_biome_secs(&self) -> f64 {
        (self.minutes_per_biome.max(1) as f64) * 60.0
    }

    pub fn user_owns_wr(&self, slug: &str, history: &SearchHistory) -> bool {
        let large = self.category.large();
        let origin = self.category.origin();
        let wr = find_biome(slug).map_or(0, |b| b.wr_target(large, origin));

        // 1. Check local Mycelium history (for Overall, a (0,0) WR find also counts!)
        if let Some(f) = history.best_find_for_biome(slug, large, origin) {
            if f.is_wr || (wr > 0 && f.area >= wr) {
                return true;
            }
        }
        if !origin {
            if let Some(f) = history.best_find_for_biome(slug, large, true) {
                if wr > 0 && f.area >= wr {
                    return true;
                }
            }
        }

        // 2. Check synced spreadsheet holder name
        let handle = self.owner_handle.trim().to_ascii_lowercase();
        if !handle.is_empty() {
            if let Some(meta) = get_wr_meta(slug, large, origin) {
                if !meta.found_by.is_empty()
                    && meta.found_by.to_ascii_lowercase().contains(&handle)
                {
                    return true;
                }
            }
        }
        false
    }

    pub fn select_missing_wrs(&mut self, history: &SearchHistory) {
        let large = self.category.large();
        let origin = self.category.origin();
        self.queue = ALL_BIOMES
            .iter()
            .filter(|b| b.dim == DIM_OVERWORLD && !self.user_owns_wr(b.slug, history))
            .map(|b| ScheduleItem::new(b.slug, large, origin))
            .collect();
        self.apply_sort(history);
    }

    pub fn select_all(&mut self, history: &SearchHistory) {
        let large = self.category.large();
        let origin = self.category.origin();
        self.queue = ALL_BIOMES
            .iter()
            .filter(|b| b.dim == DIM_OVERWORLD)
            .map(|b| ScheduleItem::new(b.slug, large, origin))
            .collect();
        self.apply_sort(history);
    }

    pub fn refresh_targets(&mut self) {
        let large = self.category.large();
        let origin = self.category.origin();
        for it in &mut self.queue {
            it.wr_target = find_biome(&it.slug).map_or(0, |b| b.wr_target(large, origin));
        }
    }

    pub fn apply_sort(&mut self, history: &SearchHistory) {
        let large = self.category.large();
        let origin = self.category.origin();
        match self.sort_order {
            ScheduleSort::SmallestWr => {
                self.queue.sort_by_key(|it| find_biome(&it.slug).map_or(u64::MAX, |b| b.wr_target(large, origin)));
            }
            ScheduleSort::LargestWr => {
                self.queue.sort_by(|a, b| {
                    let wa = find_biome(&a.slug).map_or(0, |x| x.wr_target(large, origin));
                    let wb = find_biome(&b.slug).map_or(0, |x| x.wr_target(large, origin));
                    wb.cmp(&wa)
                });
            }
            ScheduleSort::ClosestPct => {
                self.queue.sort_by(|a, b| {
                    let pa = history.best_find_for_biome(&a.slug, large, origin).map_or(0.0, |f| f.pct);
                    let pb = history.best_find_for_biome(&b.slug, large, origin).map_or(0.0, |f| f.pct);
                    pb.total_cmp(&pa)
                });
            }
            ScheduleSort::Name => {
                self.queue.sort_by(|a, b| {
                    let na = find_biome(&a.slug).map_or(a.slug.as_str(), |x| x.name);
                    let nb = find_biome(&b.slug).map_or(b.slug.as_str(), |x| x.name);
                    na.cmp(nb)
                });
            }
        }
    }

    pub fn contains_slug(&self, slug: &str) -> bool {
        self.queue.iter().any(|it| it.slug == slug)
    }

    pub fn toggle_slug(&mut self, slug: &str) {
        if let Some(pos) = self.queue.iter().position(|it| it.slug == slug) {
            self.queue.remove(pos);
        } else {
            self.queue.push(ScheduleItem::new(
                slug,
                self.category.large(),
                self.category.origin(),
            ));
        }
    }

    /// Build a standard `SessionConfig` + channel list for a scheduled biome,
    /// reusing the user's hardware settings from `ConfigureState` and each biome's
    /// WR-calibrated Sniper Profile so it runs & logs identically to a manual search.
    pub fn build_item_session(
        &self,
        slug: &str,
        configure: &ConfigureState,
    ) -> Result<(String, SessionConfig, Vec<String>), String> {
        let large = self.category.large();
        let origin = self.category.origin();
        let spec = find_biome(slug).ok_or_else(|| format!("Unknown biome: {slug}"))?;

        let mut biome_rules = BTreeMap::new();
        let mut channel_tuning = BTreeMap::new();
        let scope = if origin {
            if self.origin_turbo {
                ScopeKind::OriginOnlyTurbo
            } else {
                ScopeKind::OriginOnlyExact
            }
        } else if let Some(prof) = sniper_profile(slug, large) {
            biome_rules.insert(
                slug.to_string(),
                BiomeRuleConfig::from_engine(&prof.to_biome_rule()),
            );
            channel_tuning.insert(
                prof.channel.to_string(),
                ChannelTuningConfig::from_engine(&prof.to_channel_tuning()),
            );
            ScopeKind::from_engine(prof.scope)
        } else {
            ScopeKind::Bounded30M
        };

        if origin {
            if let Some(prof) = sniper_profile(slug, large) {
                biome_rules.insert(
                    slug.to_string(),
                    BiomeRuleConfig::from_engine(&prof.to_biome_rule()),
                );
            }
        }

        // Remove default-only entries so search_fingerprint matches manual sniper runs cleanly
        biome_rules.retain(|_, v| !v.is_default());
        channel_tuning.retain(|_, v| !v.is_default());

        let base_seed = configure.resolved_base_seed().unwrap_or(0);
        let cfg = SessionConfig {
            engine: EngineMode::Fleet,
            large_biomes: large,
            unbounded: scope.is_unbounded(),
            scope: Some(scope),
            selected_biomes: vec![slug.to_string()],
            biome_rules,
            channel_tuning: channel_tuning.clone(),
            ulb_preset: "whale".to_string(),
            ulb_tuning: None,
            lava_preset: "balanced".to_string(),
            lava_tuning: None,
            base_seed,
            range_start: 0,
            range_end: None,
            auto_skip_searched: self.auto_skip_searched,
            gpu_indices: configure.selected_gpus.iter().copied().collect(),
            cpu_threads: configure.cpu_threads,
            slice_secs: configure.slice_secs,
        };

        let focus = [slug.to_string()];
        let mut chs = preview_fleet_channels(Some(&focus), large, scope.to_engine());
        if !channel_tuning.is_empty() {
            let filtered: Vec<_> = chs
                .iter()
                .filter(|(nm, _)| channel_tuning.get(nm).map_or(false, |c| !c.is_default()))
                .cloned()
                .collect();
            if !filtered.is_empty() {
                chs = filtered;
            }
        }
        let channels: Vec<String> = chs.into_iter().map(|(n, _)| n).collect();
        if channels.is_empty() {
            return Err(format!("No GPU channel available for {}", spec.name));
        }

        let scope_lbl = match scope {
            ScopeKind::OriginOnlyTurbo => "Spawn (0, 0) turbo",
            ScopeKind::OriginOnlyExact => "Spawn (0, 0) exact",
            ScopeKind::Unbounded => "Unbounded",
            ScopeKind::Bounded30M => "±30M",
        };
        let name = format!(
            "[Schedule] {} · {} · {} ({}m)",
            spec.name,
            if large { "Large Biomes" } else { "Default" },
            scope_lbl,
            self.minutes_per_biome
        );
        Ok((name, cfg, channels))
    }

    pub fn nav_hint(&self) -> Option<String> {
        if !self.running || self.queue.is_empty() {
            return None;
        }
        let idx = (self.current_idx + 1).min(self.queue.len());
        let rem = self
            .item_started_at
            .map(|t| (self.per_biome_secs() - t.elapsed().as_secs_f64()).max(0.0))
            .unwrap_or(0.0);
        Some(format!("{idx}/{} · {}", self.queue.len(), fmt_duration(rem)))
    }
}

pub enum ScheduleAction {
    None,
    OpenWrSync,
    StartSchedule,
    SkipCurrent,
    StopSchedule,
    ViewLive,
    ViewHistory,
}

pub fn render_schedule(
    ui: &mut Ui,
    state: &mut ScheduleState,
    history: &SearchHistory,
    configure: &ConfigureState,
    live_snap: &LiveSearchSnapshot,
    any_run_active: bool,
    wr_syncing: bool,
) -> ScheduleAction {
    let mut action = ScheduleAction::None;
    let large = state.category.large();
    let origin = state.category.origin();
    let overworld: Vec<&BiomeSpec> = ALL_BIOMES.iter().filter(|b| b.dim == DIM_OVERWORLD).collect();

    let owned_cnt = overworld.iter().filter(|b| state.user_owns_wr(b.slug, history)).count();
    let missing_cnt = overworld.len().saturating_sub(owned_cnt);
    let total_secs = (state.queue.len() as f64) * state.per_biome_secs();

    page_header(
        ui,
        "Schedule",
        &format!(
            "{} · {} owned, {} missing · {} queued ({})",
            state.category.label(),
            owned_cnt,
            missing_cnt,
            state.queue.len(),
            fmt_duration(total_secs)
        ),
        |ui| {
            if state.running {
                if danger_button(ui, "Stop schedule").clicked() {
                    action = ScheduleAction::StopSchedule;
                }
                if ui.button("Skip biome").clicked() {
                    action = ScheduleAction::SkipCurrent;
                }
                if ui.button("Open Live").clicked() {
                    action = ScheduleAction::ViewLive;
                }
            } else {
                let can_start = !state.queue.is_empty() && !any_run_active;
                let lbl = format!("Start schedule ({})", state.queue.len());
                if primary_button(ui, &lbl, can_start).clicked() {
                    action = ScheduleAction::StartSchedule;
                }
                let sync_lbl = if wr_syncing { "Syncing…" } else { "Upload / Sync WRs" };
                if ui
                    .add_enabled(!wr_syncing, egui::Button::new(sync_lbl))
                    .on_hover_text("Scan a Google Sheets URL or .xlsx/.csv spreadsheet to update current WRs & holders")
                    .clicked()
                {
                    action = ScheduleAction::OpenWrSync;
                }
            }
        },
    );

    if !state.running && any_run_active {
        inset().show(ui, |ui| {
            ui.horizontal(|ui| {
                dot(ui, WARN);
                ui.label(dim("A manual search is currently running. Stop it before starting a schedule."));
            });
        });
        ui.add_space(GAP);
    }

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        // Active Schedule Banner (when running or finished with results)
        if state.running || state.queue.iter().any(|it| it.status != ScheduleItemStatus::Queued) {
            render_progress_card(ui, state, live_snap, &mut action);
            ui.add_space(GAP);
        }

        // Top 2-column layout: Settings + Queue on left/top, Biome picker below/right
        let w = ui.available_width();
        let side_by_side = w >= 980.0;

        if side_by_side {
            let left_w = 400.0_f32;
            let right_w = (w - left_w - GAP).max(320.0);
            let col_top_y = ui.cursor().top();
            // Estimate right-hand biome grid height so the Queue panel extends flush with it (and fills the viewport).
            let q_filter = state.search.trim().to_ascii_lowercase();
            let shown_cnt = overworld
                .iter()
                .filter(|b| q_filter.is_empty() || b.name.to_ascii_lowercase().contains(&q_filter) || b.slug.contains(&q_filter))
                .count()
                .max(1);
            let est_cols = (((right_w - 28.0).max(200.0) / 225.0).floor() as usize).clamp(1, 4);
            let est_rows = (shown_cnt + est_cols - 1) / est_cols;
            let est_right_h = 104.0 + (est_rows as f32) * 44.0;
            let view_rem_h = (ui.clip_rect().bottom() - col_top_y - 14.0).max(0.0);
            let col_target_h = est_right_h.max(view_rem_h);

            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(Vec2::new(left_w, col_target_h), Layout::top_down(Align::LEFT), |ui| {
                    ui.set_width(left_w);
                    render_settings_panel(ui, state, history, configure);
                    ui.add_space(GAP);
                    let used_h = (ui.cursor().top() - col_top_y).max(0.0);
                    let queue_scroll_h = (col_target_h - used_h - 68.0).max(320.0);
                    render_queue_panel(ui, state, &mut action, queue_scroll_h);
                });
                ui.add_space(GAP);
                ui.allocate_ui_with_layout(Vec2::new(right_w, col_target_h), Layout::top_down(Align::LEFT), |ui| {
                    ui.set_width(right_w);
                    render_biome_selector(ui, state, history, &overworld, missing_cnt);
                });
            });
        } else {
            render_settings_panel(ui, state, history, configure);
            ui.add_space(GAP);
            render_queue_panel(ui, state, &mut action, 320.0);
            ui.add_space(GAP);
            render_biome_selector(ui, state, history, &overworld, missing_cnt);
        }
    });

    let _ = (large, origin);
    action
}

fn render_progress_card(
    ui: &mut Ui,
    state: &ScheduleState,
    live_snap: &LiveSearchSnapshot,
    action: &mut ScheduleAction,
) {
    let total = state.queue.len().max(1);
    let done_cnt = state
        .queue
        .iter()
        .filter(|it| matches!(it.status, ScheduleItemStatus::Done | ScheduleItemStatus::BrokeWr | ScheduleItemStatus::Skipped))
        .count();
    let wr_cnt = state
        .queue
        .iter()
        .filter(|it| it.status == ScheduleItemStatus::BrokeWr)
        .count();

    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if state.running {
            let cur_item = state.queue.get(state.current_idx);
            let cur_name = cur_item
                .and_then(|it| find_biome(&it.slug).map(|b| b.name))
                .unwrap_or("—");
            let item_elapsed = live_snap.elapsed_secs;
            let limit = state.per_biome_secs();
            let rem = (limit - item_elapsed).max(0.0);
            let frac = (item_elapsed / limit.max(1.0)).clamp(0.0, 1.0) as f32;

            let cur_best = cur_item
                .and_then(|it| live_snap.biomes.iter().find(|b| b.slug == it.slug))
                .map(|b| {
                    if state.category.origin() {
                        (b.orig_area, b.wr_orig)
                    } else {
                        (b.area, b.wr)
                    }
                });
            let best_txt = match cur_best {
                Some((area, wr)) if area > 0 => {
                    let pct = (area as f64) * 100.0 / (wr.max(1) as f64);
                    format!("{} ({:.1}%)", fmt_area(area), pct)
                }
                _ => "searching…".to_string(),
            };

            ui.horizontal(|ui| {
                dot(ui, GOOD);
                ui.label(
                    RichText::new(format!(
                        "Round {} · Biome {} / {} — {}",
                        state.round,
                        (state.current_idx + 1).min(total),
                        total,
                        cur_name
                    ))
                    .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if link(ui, "View in Live →").clicked() {
                        *action = ScheduleAction::ViewLive;
                    }
                });
            });
            ui.add_space(6.0);
            progress_bar(ui, frac, 6.0, ACCENT);
            ui.add_space(8.0);
            stat_strip(
                ui,
                &[
                    ("Time left", fmt_duration(rem), format!("of {} limit", fmt_duration(limit)), TEXT),
                    ("Current best", best_txt, format!("{:.1} B/s", live_snap.inst_bps), TEXT),
                    ("Progress", format!("{done_cnt} / {total}"), "biomes completed".to_string(), TEXT),
                    ("New WRs", wr_cnt.to_string(), "this schedule".to_string(), if wr_cnt > 0 { WARN } else { TEXT }),
                ],
            );
        } else {
            ui.horizontal(|ui| {
                dot(ui, if wr_cnt > 0 { WARN } else { GOOD });
                ui.label(
                    RichText::new(format!(
                        "Last schedule run: {done_cnt} / {total} biomes finished · {wr_cnt} new WR(s)"
                    ))
                    .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if link(ui, "View in History →").clicked() {
                        *action = ScheduleAction::ViewHistory;
                    }
                });
            });
        }
    });
}

fn render_settings_panel(
    ui: &mut Ui,
    state: &mut ScheduleState,
    history: &SearchHistory,
    configure: &ConfigureState,
) {
    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());
        panel_title(ui, "Goal & timing", |_| {});
        ui.add_enabled_ui(!state.running, |ui| {
            // Category picker
            ui.label(small("WR category"));
            ui.add_space(3.0);
            let mut cat = state.category;
            if segmented(
                ui,
                &mut cat,
                &[
                    (RecordsCategory::LargeBiomes, "LB", "Large Biomes ±30M"),
                    (RecordsCategory::LargeBiomesOrigin, "LB (0,0)", "Large Biomes at spawn (0, 0)"),
                    (RecordsCategory::DefaultWorld, "Default", "Default Overworld ±30M"),
                    (RecordsCategory::DefaultWorldOrigin, "Def (0,0)", "Default Overworld at spawn (0, 0)"),
                ],
            ) {
                state.category = cat;
                state.select_missing_wrs(history);
            }

            if state.category.origin() {
                ui.add_space(8.0);
                ui.label(small("Spawn (0, 0) mode"));
                ui.add_space(3.0);
                segmented(
                    ui,
                    &mut state.origin_turbo,
                    &[
                        (true, "Turbo", "Phase-gated ~170–195 B/s (best for extreme & Weirdness biomes)"),
                        (false, "Exhaustive", "Checks every seed ~250–350 M/s (best for mid-band Forest/Plains/Oceans)"),
                    ],
                );
            }

            ui.add_space(10.0);
            ui.label(small("Time limit per biome"));
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                let resp = ui.add(text_field(&mut state.minutes_text, 64.0, "10", true));
                if resp.changed() {
                    if let Ok(m) = state.minutes_text.trim().parse::<u32>() {
                        state.minutes_per_biome = m.clamp(1, 1440);
                    }
                }
                ui.label(dim("min"));
                ui.add_space(6.0);
                for (lbl, mins) in [("5m", 5u32), ("10m", 10), ("15m", 15), ("30m", 30), ("1h", 60)] {
                    let active = state.minutes_per_biome == mins;
                    if ui.selectable_label(active, lbl).clicked() {
                        state.minutes_per_biome = mins;
                        state.minutes_text = mins.to_string();
                    }
                }
            });

            ui.add_space(10.0);
            ui.label(small("Your spreadsheet handle (for \"Missing WRs\")"));
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.add(text_field(&mut state.owner_handle, 180.0, "Skyway1111", false));
                if ui
                    .button("Select missing")
                    .on_hover_text("Queue every biome in this category not held by your handle or beaten in Mycelium")
                    .clicked()
                {
                    state.select_missing_wrs(history);
                }
            });

            ui.add_space(10.0);
            ui.checkbox(
                &mut state.stop_on_wr,
                "Move to next biome immediately when WR is broken",
            );
            ui.checkbox(
                &mut state.loop_queue,
                "Loop continuously on remaining unbeaten biomes",
            );
            ui.checkbox(
                &mut state.auto_skip_searched,
                "Skip seeds already searched (per biome & tuning)",
            );

            ui.add_space(6.0);
            let n_gpus = configure.selected_gpus.len();
            let gpu_txt = if n_gpus == 0 {
                "all GPUs".to_string()
            } else {
                format!("{n_gpus} GPU(s)")
            };
            ui.label(small(format!(
                "Uses each biome's WR-tuned sniper profile on {} · {} CPU threads. Every run saves to History & logs/.",
                gpu_txt, configure.cpu_threads
            )));
        });
    });
}

fn render_queue_panel(
    ui: &mut Ui,
    state: &mut ScheduleState,
    action: &mut ScheduleAction,
    scroll_height: f32,
) {
    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());
        panel_title(ui, &format!("Queue ({})", state.queue.len()), |ui| {
            if !state.running && !state.queue.is_empty() {
                if link(ui, "Clear").clicked() {
                    state.queue.clear();
                }
            }
        });

        if state.queue.is_empty() {
            ui.label(dim("No biomes queued. Click \"Select missing\" or pick biomes from the grid."));
            return;
        }

        let mut move_up: Option<usize> = None;
        let mut move_dn: Option<usize> = None;
        let mut remove_idx: Option<usize> = None;

        egui::ScrollArea::vertical()
            .id_salt("sched_queue_scroll")
            .min_scrolled_height(scroll_height)
            .max_height(scroll_height)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (i, item) in state.queue.iter().enumerate() {
                    let spec = find_biome(&item.slug);
                    let nm = spec.map_or(item.slug.as_str(), |b| b.name);
                    let col = spec.map_or(TEXT_DIM, |b| biome_color(b.id));
                    let is_cur = state.running && i == state.current_idx;

                    let frame_fill = if is_cur {
                        Color32::from_rgba_unmultiplied(64, 130, 240, 28)
                    } else if item.status == ScheduleItemStatus::BrokeWr {
                        Color32::from_rgba_unmultiplied(240, 176, 48, 22)
                    } else {
                        Color32::TRANSPARENT
                    };

                    egui::Frame::new()
                        .fill(frame_fill)
                        .corner_radius(CornerRadius::same(R_CTRL))
                        .inner_margin(egui::Margin::symmetric(6, 4))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(small(format!("{:>2}.", i + 1)));
                                let (sw, _) = ui.allocate_exact_size(Vec2::new(4.0, 14.0), Sense::hover());
                                ui.painter().rect_filled(sw, CornerRadius::same(1), col);
                                ui.label(RichText::new(nm).color(if is_cur { TEXT } else { TEXT_DIM }).strong());

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if !state.running {
                                        if ui.small_button("×").clicked() {
                                            remove_idx = Some(i);
                                        }
                                        if i + 1 < state.queue.len() && ui.small_button("↓").clicked() {
                                            move_dn = Some(i);
                                        }
                                        if i > 0 && ui.small_button("↑").clicked() {
                                            move_up = Some(i);
                                        }
                                    }
                                    match item.status {
                                        ScheduleItemStatus::Queued => {
                                            ui.label(small(fmt_area(item.wr_target)));
                                        }
                                        ScheduleItemStatus::Running => {
                                            pill(ui, "RUNNING", GOOD);
                                        }
                                        ScheduleItemStatus::BrokeWr => {
                                            pill(ui, &format!("NEW WR · {}", fmt_area(item.best_area)), WARN);
                                        }
                                        ScheduleItemStatus::Done => {
                                            let pct = if item.wr_target > 0 {
                                                (item.best_area as f64) * 100.0 / (item.wr_target as f64)
                                            } else {
                                                0.0
                                            };
                                            ui.label(small(format!(
                                                "{:.1}% · {}",
                                                pct,
                                                fmt_seeds(item.seeds_searched)
                                            )));
                                        }
                                        ScheduleItemStatus::Skipped => {
                                            ui.label(small("skipped"));
                                        }
                                        ScheduleItemStatus::Error => {
                                            pill(ui, "ERR", Color32::from_rgb(230, 80, 80));
                                        }
                                    }
                                });
                            });
                        });
                }
            });

        if let Some(i) = move_up {
            state.queue.swap(i, i - 1);
        } else if let Some(i) = move_dn {
            state.queue.swap(i, i + 1);
        } else if let Some(i) = remove_idx {
            state.queue.remove(i);
        }
        let _ = action;
    });
}

fn render_biome_selector(
    ui: &mut Ui,
    state: &mut ScheduleState,
    history: &SearchHistory,
    overworld: &[&BiomeSpec],
    missing_cnt: usize,
) {
    let large = state.category.large();
    let origin = state.category.origin();
    let q = state.search.trim().to_ascii_lowercase();
    let filtered: Vec<&BiomeSpec> = overworld
        .iter()
        .copied()
        .filter(|b| q.is_empty() || b.name.to_ascii_lowercase().contains(&q) || b.slug.contains(&q))
        .collect();

    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());
        panel_title(ui, "Biomes to schedule", |ui| {
            ui.add(text_field(&mut state.search, 180.0, "Filter biomes…", false));
        });

        ui.add_enabled_ui(!state.running, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                if link(ui, &format!("Missing WRs ({missing_cnt})")).clicked() {
                    state.select_missing_wrs(history);
                }
                if link(ui, "All 56").clicked() {
                    state.select_all(history);
                }
                if !state.queue.is_empty() && link(ui, "Clear").clicked() {
                    state.queue.clear();
                }
                ui.add_space(10.0);
                ui.label(small("Order:"));
                let mut sort = state.sort_order;
                if segmented(
                    ui,
                    &mut sort,
                    &[
                        (ScheduleSort::SmallestWr, "Smallest WR", "Start with smaller/faster WRs"),
                        (ScheduleSort::LargestWr, "Largest WR", "Start with giant WRs"),
                        (ScheduleSort::ClosestPct, "Closest %", "Start with biomes you're closest to breaking"),
                        (ScheduleSort::Name, "A–Z", "Alphabetical"),
                    ],
                ) {
                    state.sort_order = sort;
                    state.apply_sort(history);
                }
            });
            ui.add_space(8.0);

            let cols = ((ui.available_width() / 225.0).floor() as usize).clamp(1, 4);
            let gap = 6.0;
            let tile_w = (ui.available_width() - gap * (cols as f32 - 1.0)) / cols as f32;

            for row in filtered.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for b in row {
                        let sel = state.contains_slug(b.slug);
                        let owned = state.user_owns_wr(b.slug, history);
                        let wr = b.wr_target(large, origin);
                        let ch = if origin {
                            if state.origin_turbo { "TURBO" } else { "EXACT" }
                        } else {
                            sniper_profile(b.slug, large).map_or("AUTO", |p| p.channel)
                        };
                        let holder = get_wr_meta(b.slug, large, origin)
                            .map(|m| m.found_by)
                            .unwrap_or_default();

                        let (rect, resp) = ui.allocate_exact_size(Vec2::new(tile_w, 40.0), Sense::click());
                        let fill = if sel {
                            Color32::from_rgba_unmultiplied(64, 130, 240, 34)
                        } else if resp.hovered() {
                            BG_RAISED
                        } else {
                            Color32::from_rgb(20, 22, 28)
                        };
                        let stroke = if sel {
                            Stroke::new(1.0_f32, ACCENT)
                        } else if owned {
                            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(80, 190, 120, 70))
                        } else {
                            Stroke::new(1.0_f32, BORDER)
                        };
                        let p = ui.painter();
                        p.rect(rect, CornerRadius::same(R_CTRL), fill, stroke, egui::StrokeKind::Inside);
                        let sw = egui::Rect::from_min_size(rect.min + Vec2::new(6.0, 8.0), Vec2::new(4.0, rect.height() - 16.0));
                        p.rect_filled(sw, CornerRadius::same(1), biome_color(b.id));

                        p.text(
                            rect.min + Vec2::new(16.0, 13.0),
                            egui::Align2::LEFT_CENTER,
                            b.name,
                            egui::FontId::proportional(12.5),
                            if sel { TEXT } else if owned { TEXT_DIM } else { TEXT },
                        );
                        let sub = format!("WR {} · {ch}", fmt_area(wr));
                        p.text(
                            rect.min + Vec2::new(16.0, 28.0),
                            egui::Align2::LEFT_CENTER,
                            sub,
                            egui::FontId::monospace(FS_SMALL - 0.5),
                            TEXT_FAINT,
                        );
                        if owned {
                            p.text(
                                egui::pos2(rect.max.x - 8.0, rect.min.y + 13.0),
                                egui::Align2::RIGHT_CENTER,
                                "OWNED",
                                egui::FontId::proportional(9.5),
                                GOOD,
                            );
                        } else if !holder.is_empty() {
                            p.text(
                                egui::pos2(rect.max.x - 8.0, rect.min.y + 13.0),
                                egui::Align2::RIGHT_CENTER,
                                &holder,
                                egui::FontId::proportional(9.5),
                                TEXT_FAINT,
                            );
                        }

                        let tip = if origin {
                            format!(
                                "{} · Spawn (0, 0) {} · WR {}",
                                b.name,
                                if state.origin_turbo { "Turbo (~170–195 B/s)" } else { "Exhaustive (~60–190 M/s)" },
                                fmt_area(wr)
                            )
                        } else if ch == "ORIG_EXACT" {
                            format!(
                                "{} · ORIG_EXACT at (0, 0) (~60–80 M/s)\nMid-band biome (no extreme noise tail for CRT); checking independent (0, 0) seeds beats ±30M lattice and breaks both Overall & (0, 0) WRs.",
                                b.name
                            )
                        } else if ch == "LATTICE" {
                            format!(
                                "{} · LATTICE ±30M + (0, 0)\nMid-band biome (no extreme noise tail for CRT).",
                                b.name
                            )
                        } else {
                            format!(
                                "{} · {} across ±30M (CRT turbo) · WR {}",
                                b.name,
                                ch,
                                fmt_area(wr)
                            )
                        };
                        if resp.on_hover_text(tip).clicked() {
                            state.toggle_slug(b.slug);
                        }
                    }
                });
                ui.add_space(4.0);
            }
        });
    });
}
