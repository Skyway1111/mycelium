//! Native GPU-accelerated desktop GUI for Mycelium (`eframe` / `egui` over OpenGL `glow`).
//! Zero Electron, zero browser engine, in-process RTX OpenCL + AVX-512 telemetry & control.

pub mod configure;
pub mod history;
pub mod inspector;
pub mod monitor;
pub mod records;
pub mod schedule;
pub mod sessions;
pub mod theme;

use std::path::Path;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use eframe::egui::{self, Align, Frame, Layout, Margin, RichText, Stroke, Vec2};

use crate::engine_control::{
    next_unsearched_offset, LiveSearchSnapshot, SearchControl, SearchPhase,
};
use crate::fleet::{list_opencl_gpus, run_fleet, FleetConfig};
use crate::gpu_lava::{run_lava_hunt, LavaConfig, LavaRun};
use crate::gpu_ulb::{run_ulb_hunt, UlbRun};
use crate::gui::configure::{render_configure, render_wr_sync_window, ConfigureAction, ConfigureState};
use crate::gui::history::{EngineMode, ScopeKind, SearchHistory, SessionConfig, SessionStatus};
use crate::gui::inspector::{render_inspector, InspectorState};
use crate::gui::monitor::{render_monitor, LeaderboardTab, MonitorAction, MonitorState};
use crate::gui::records::{render_records, RecordsAction, RecordsState};
use crate::gui::schedule::{
    render_schedule, ScheduleAction, ScheduleItemStatus, ScheduleState,
};
use crate::gui::sessions::{render_sessions, SessionsAction, SessionsState};
use crate::sniper::sniper_profile;
use crate::gui::theme::{
    danger_button, dim, dot, fmt_seeds, inset, install_theme, nav_tab, small, BAD, BG_APP,
    BG_PANEL, BORDER, FS_SMALL, FS_TITLE, GAP, GOOD, TEXT_DIM, TEXT_FAINT, WARN,
};
use crate::ulb_crt::UlbConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NavPage {
    Configure,
    Schedule,
    Monitor,
    Sessions,
    Records,
    Inspector,
}

struct ActiveRun {
    session_id: u64,
    session_name: String,
    control: Arc<SearchControl>,
    worker: Option<JoinHandle<()>>,
    last_persist: Instant,
}

pub struct MyceliumApp {
    page: NavPage,
    detected_gpus: Vec<(usize, String, u32)>,
    gpu_detect_err: Option<String>,
    history: SearchHistory,
    configure: ConfigureState,
    schedule: ScheduleState,
    monitor: MonitorState,
    sessions: SessionsState,
    records: RecordsState,
    inspector: InspectorState,
    active_run: Option<ActiveRun>,
    last_snapshot: LiveSearchSnapshot,
    last_session_name: String,
    banner_error: Option<String>,
}

impl MyceliumApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_theme(&cc.egui_ctx);
        let (detected_gpus, gpu_detect_err) = match list_opencl_gpus() {
            Ok(g) => (g, None),
            Err(e) => (Vec::new(), Some(e)),
        };
        let history = SearchHistory::load_default();
        let mut configure = ConfigureState::new(&detected_gpus);
        // Reopen with the last real search's settings so Start simply continues it (dedup skips covered seeds).
        if let Some(last) = history.sessions.iter().find(|s| s.status != SessionStatus::Imported) {
            configure.load_from_session_config(&last.config, None);
        }
        let schedule = ScheduleState::new(&history);
        Self {
            page: NavPage::Configure,
            detected_gpus,
            gpu_detect_err,
            history,
            configure,
            schedule,
            monitor: MonitorState::default(),
            sessions: SessionsState::default(),
            records: RecordsState::default(),
            inspector: InspectorState::default(),
            active_run: None,
            last_snapshot: LiveSearchSnapshot::default(),
            last_session_name: String::new(),
            banner_error: None,
        }
    }

    fn launch_search(&mut self) {
        if self.active_run.is_some() {
            return;
        }
        self.banner_error = None;

        let (name, cfg) = match self.configure.build_session_config() {
            Ok(v) => v,
            Err(e) => {
                self.banner_error = Some(e);
                return;
            }
        };

        let channels: Vec<String> = self
            .configure
            .active_channels()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        let _ = self.launch_session(name, cfg, channels, None, true);
    }

    fn launch_session(
        &mut self,
        name: String,
        cfg: SessionConfig,
        channels: Vec<String>,
        max_seconds: Option<f64>,
        switch_to_live: bool,
    ) -> Option<u64> {
        if self.active_run.is_some() {
            return None;
        }
        if channels.is_empty() {
            self.banner_error = Some("None of the selected biomes can be searched in this region.".into());
            return None;
        }

        let scope = cfg.resolved_scope();
        let plan = self.history.plan_channel_intervals(
            &cfg,
            &channels,
            cfg.range_start,
            cfg.range_end,
            cfg.auto_skip_searched,
        );
        let any_work = plan.values().any(|ivs| !ivs.is_empty());
        if !any_work {
            self.banner_error = Some(
                "Every seed in this range has already been searched. Extend the range or untick \"Skip seeds already searched\"."
                    .into(),
            );
            return None;
        }

        let finite = cfg.range_end.is_some();
        let control = SearchControl::new(plan, finite);

        let _ = std::fs::create_dir_all("logs");
        let next_id_preview = self.history.next_id.max(1);
        let log_path = format!("logs/session_{}.log", next_id_preview);
        let session_id = self
            .history
            .begin_session(name.clone(), cfg.clone(), log_path.clone());

        self.monitor.reset_for_new_run();
        self.monitor.tab = if scope.is_origin_only() {
            LeaderboardTab::Origin00
        } else {
            LeaderboardTab::Overall
        };
        self.last_session_name = name.clone();
        self.last_snapshot = crate::engine_control::lock(&control.snapshot).clone();

        let ctrl_worker = Arc::clone(&control);
        let gpu_filter = if cfg.gpu_indices.is_empty() {
            None
        } else {
            Some(cfg.gpu_indices.clone())
        };

        let handle = thread::spawn(move || {
            let res: Result<(), String> = match cfg.engine {
                EngineMode::Fleet => {
                    let focus = if cfg.selected_biomes.is_empty() {
                        None
                    } else {
                        Some(cfg.selected_biomes.clone())
                    };
                    let engine_rules = cfg
                        .biome_rules
                        .iter()
                        .map(|(k, v)| (k.clone(), v.to_engine()))
                        .collect();
                    let channel_overrides = cfg
                        .channel_tuning
                        .iter()
                        .map(|(k, v)| (k.clone(), v.to_engine()))
                        .collect();
                    let fcfg = FleetConfig {
                        gpu_filter,
                        focus_biomes: focus,
                        large_biomes: cfg.large_biomes,
                        unbounded: scope.is_unbounded(),
                        scope: scope.to_engine(),
                        biome_rules: engine_rules,
                        channel_overrides,
                        start_seed: cfg.base_seed,
                        part_offset: 0,
                        cpu_threads: cfg.cpu_threads,
                        slice_secs: cfg.slice_secs,
                        refresh_secs: 5.0,
                        max_seconds,
                        out_path: log_path,
                        plain: true,
                        http_bind: None,
                        hourly_rate: 0.0,
                        control: Some(Arc::clone(&ctrl_worker)),
                    };
                    run_fleet(fcfg)
                }
                EngineMode::UlbMushroom => {
                    let mut ucfg = if let Some(ut) = cfg.ulb_tuning {
                        let name: &'static str = match cfg.ulb_preset.as_str() {
                            "wr" => "wr",
                            "wide" => "wide",
                            _ => "whale",
                        };
                        ut.to_ulb(name)
                    } else {
                        match cfg.ulb_preset.as_str() {
                            "wr" => UlbConfig::wr(),
                            "wide" => UlbConfig::wide(),
                            _ => UlbConfig::white_whale(),
                        }
                    };
                    if let Some(mr) = cfg.biome_rules.get("mushroom_fields").and_then(|r| r.min_area) {
                        ucfg.min_report_area = mr;
                    }
                    let run = UlbRun {
                        gpu_filter,
                        start_seed: cfg.base_seed,
                        cpu_threads: cfg.cpu_threads,
                        max_seconds,
                        out_path: Some(log_path),
                        http_bind: None,
                        hourly_rate: 0.0,
                        node_name: "local".to_string(),
                        part_offset: 0,
                        peers: Vec::new(),
                        control: Some(Arc::clone(&ctrl_worker)),
                    };
                    run_ulb_hunt(ucfg, run).map(|_| ())
                }
                EngineMode::LavaSea => {
                    let lcfg = if let Some(lt) = cfg.lava_tuning {
                        lt.to_lava()
                    } else {
                        match cfg.lava_preset.as_str() {
                            "strict" => LavaConfig::strict(),
                            "wide" => LavaConfig::wide(),
                            _ => LavaConfig::balanced(),
                        }
                    };
                    let run = LavaRun {
                        gpu_filter,
                        start_seed: cfg.base_seed,
                        cpu_threads: cfg.cpu_threads,
                        max_seconds,
                        out_path: log_path,
                        refresh_secs: 5.0,
                        http_bind: None,
                        control: Some(Arc::clone(&ctrl_worker)),
                    };
                    run_lava_hunt(lcfg, run)
                }
            };

            if let Err(e) = res {
                if let Ok(mut s) = ctrl_worker.snapshot.lock() {
                    if !matches!(s.phase, SearchPhase::Error(_)) {
                        s.phase = SearchPhase::Error(e.clone());
                        s.status_message = e;
                    }
                }
            }
        });

        self.active_run = Some(ActiveRun {
            session_id,
            session_name: name,
            control,
            worker: Some(handle),
            last_persist: Instant::now(),
        });
        if switch_to_live {
            self.page = NavPage::Monitor;
        }
        Some(session_id)
    }

    fn start_schedule(&mut self) {
        if self.active_run.is_some() || self.schedule.queue.is_empty() {
            return;
        }
        self.banner_error = None;
        self.schedule.refresh_targets();
        for it in &mut self.schedule.queue {
            it.status = ScheduleItemStatus::Queued;
            it.session_id = None;
            it.best_area = 0;
            it.seeds_searched = 0;
            it.elapsed_secs = 0.0;
            it.note.clear();
        }
        self.schedule.running = true;
        self.schedule.current_idx = 0;
        self.schedule.round = 1;
        self.schedule.started_at = Some(Instant::now());
        self.schedule.item_started_at = None;
        self.schedule.active_session_id = None;
        self.schedule.skip_requested = false;
        self.launch_scheduled_current();
    }

    fn launch_scheduled_current(&mut self) {
        while self.schedule.running {
            if self.schedule.current_idx >= self.schedule.queue.len() {
                if self.schedule.loop_queue {
                    let mut any_left = false;
                    for it in &mut self.schedule.queue {
                        if it.status != ScheduleItemStatus::BrokeWr {
                            it.status = ScheduleItemStatus::Queued;
                            any_left = true;
                        }
                    }
                    if any_left {
                        self.schedule.round += 1;
                        self.schedule.current_idx = 0;
                    } else {
                        self.schedule.running = false;
                        return;
                    }
                } else {
                    self.schedule.running = false;
                    return;
                }
            }

            let idx = self.schedule.current_idx;
            if self.schedule.queue[idx].status != ScheduleItemStatus::Queued {
                self.schedule.current_idx += 1;
                continue;
            }

            let slug = self.schedule.queue[idx].slug.clone();
            match self.schedule.build_item_session(&slug, &self.configure) {
                Ok((name, cfg, channels)) => {
                    let limit = Some(self.schedule.per_biome_secs());
                    if let Some(sid) = self.launch_session(name, cfg, channels, limit, false) {
                        self.schedule.queue[idx].status = ScheduleItemStatus::Running;
                        self.schedule.queue[idx].session_id = Some(sid);
                        self.schedule.active_session_id = Some(sid);
                        self.schedule.item_started_at = Some(Instant::now());
                        self.schedule.skip_requested = false;
                        return;
                    } else {
                        self.schedule.queue[idx].status = ScheduleItemStatus::Error;
                        self.schedule.current_idx += 1;
                    }
                }
                Err(e) => {
                    self.schedule.queue[idx].status = ScheduleItemStatus::Error;
                    self.schedule.queue[idx].note = e;
                    self.schedule.current_idx += 1;
                }
            }
        }
    }

    fn skip_scheduled_current(&mut self) {
        if self.schedule.running {
            self.schedule.skip_requested = true;
            self.stop_active_search();
        }
    }

    fn stop_schedule(&mut self) {
        self.schedule.running = false;
        self.schedule.skip_requested = false;
        self.schedule.item_started_at = None;
        self.schedule.active_session_id = None;
        self.stop_active_search();
    }

    fn stop_active_search(&mut self) {
        if let Some(ref run) = self.active_run {
            run.control.request_stop();
        }
    }

    fn toggle_pause_active(&mut self) {
        if let Some(ref run) = self.active_run {
            let cur = run.control.is_paused();
            run.control.set_paused(!cur);
        }
    }

    fn poll_active_run(&mut self) {
        let mut finished = false;
        let mut request_sched_stop = false;
        if let Some(ref mut run) = self.active_run {
            if let Ok(snap) = run.control.snapshot.lock() {
                self.last_snapshot = snap.clone();
            }
            if self.last_snapshot.phase == SearchPhase::Running {
                self.monitor
                    .push_sample(self.last_snapshot.elapsed_secs, self.last_snapshot.inst_bps);
                if self.schedule.running && !run.control.is_paused() {
                    let broke = if self.schedule.category.origin() {
                        self.last_snapshot.orig_wr_broken > 0
                    } else {
                        self.last_snapshot.wr_broken > 0
                    };
                    if (self.schedule.stop_on_wr && broke)
                        || self.last_snapshot.elapsed_secs >= self.schedule.per_biome_secs()
                    {
                        request_sched_stop = true;
                    }
                }
            }
            if run.last_persist.elapsed() >= Duration::from_secs(5) {
                self.history.update_session_from_snapshot(
                    run.session_id,
                    &self.last_snapshot,
                    self.monitor.peak_bps,
                    false,
                );
                run.last_persist = Instant::now();
            }
            if let Some(ref h) = run.worker {
                if h.is_finished() {
                    finished = true;
                }
            }
        }
        if request_sched_stop {
            self.stop_active_search();
        }

        if finished {
            if let Some(mut run) = self.active_run.take() {
                if let Some(h) = run.worker.take() {
                    let _ = h.join();
                }
                if let Ok(snap) = run.control.snapshot.lock() {
                    self.last_snapshot = snap.clone();
                }
                self.history.update_session_from_snapshot(
                    run.session_id,
                    &self.last_snapshot,
                    self.monitor.peak_bps,
                    true,
                );
            }

            if self.schedule.running {
                let idx = self.schedule.current_idx;
                let is_orig = self.schedule.category.origin();
                if let Some(item) = self.schedule.queue.get_mut(idx) {
                    let (best_area, broke_wr) = self
                        .last_snapshot
                        .biomes
                        .iter()
                        .find(|b| b.slug == item.slug)
                        .map_or((0, false), |b| {
                            if is_orig {
                                (b.orig_area, b.orig_is_wr)
                            } else {
                                (b.area, b.is_wr)
                            }
                        });
                    item.best_area = item.best_area.max(best_area);
                    item.seeds_searched = item.seeds_searched.saturating_add(self.last_snapshot.tot_raw);
                    item.elapsed_secs += self.last_snapshot.elapsed_secs;
                    item.status = if self.schedule.skip_requested {
                        ScheduleItemStatus::Skipped
                    } else if broke_wr {
                        ScheduleItemStatus::BrokeWr
                    } else {
                        ScheduleItemStatus::Done
                    };
                }
                self.schedule.skip_requested = false;
                self.schedule.item_started_at = None;
                self.schedule.active_session_id = None;
                self.schedule.current_idx += 1;
                self.launch_scheduled_current();
            }
        }
    }

    fn resume_from_session(&mut self, session_id: u64) {
        let Some(sess) = self
            .history
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .cloned()
        else {
            return;
        };

        // Compute the highest next-unsearched offset across this session's covered channels
        let mut next_start = sess.config.range_start;
        for cov in &sess.channel_coverage {
            let merged = self.history.covered_intervals(&sess.config, &cov.channel);
            let nu = next_unsearched_offset(sess.config.range_start, &merged);
            if nu > next_start {
                next_start = nu;
            }
        }

        self.configure
            .load_from_session_config(&sess.config, Some(next_start));
        self.configure.session_label = String::new();
        self.page = NavPage::Configure;
    }

    fn render_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("nav")
            .exact_height(44.0)
            .frame(Frame::new().fill(BG_PANEL).stroke(Stroke::new(1.0_f32, BORDER)).inner_margin(Margin::symmetric(16, 0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("Mycelium").size(FS_TITLE).strong());
                    ui.add_space(20.0);
                    ui.spacing_mut().item_spacing.x = 0.0;

                    let live_hint = self.active_run.as_ref().map(|_| match self.last_snapshot.phase {
                        SearchPhase::Running => (format!("{:.1} B/s", self.last_snapshot.inst_bps), GOOD),
                        SearchPhase::Paused => ("paused".to_string(), WARN),
                        _ => ("starting".to_string(), TEXT_DIM),
                    });
                    let hist_hint = (!self.history.sessions.is_empty()).then(|| self.history.sessions.len().to_string());
                    let wr_cnt: usize = self
                        .history
                        .sessions
                        .iter()
                        .flat_map(|s| &s.finds)
                        .filter(|f| f.is_wr)
                        .map(|f| (f.biome_slug.as_str(), f.large_biomes, f.is_origin))
                        .collect::<std::collections::HashSet<_>>()
                        .len();
                    let wr_hint = (wr_cnt > 0).then(|| format!("{wr_cnt} WR"));
                    let sched_hint = self.schedule.nav_hint();
                    let tabs = [
                        (NavPage::Configure, "New search", None),
                        (NavPage::Schedule, "Schedule", sched_hint.as_deref().map(|t| (t, GOOD))),
                        (NavPage::Monitor, "Live", live_hint.as_ref().map(|(t, c)| (t.as_str(), *c))),
                        (NavPage::Sessions, "History", hist_hint.as_deref().map(|t| (t, TEXT_FAINT))),
                        (NavPage::Records, "World records", wr_hint.as_deref().map(|t| (t, WARN))),
                        (NavPage::Inspector, "Seed map", None),
                    ];
                    for (page, title, hint) in tabs {
                        if nav_tab(ui, title, hint, self.page == page).clicked() {
                            self.page = page;
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let Some(run) = self.active_run.as_ref() else { return };
                        let paused = run.control.is_paused();
                        let stopping = self.last_snapshot.phase == SearchPhase::Stopping;
                        let sched_running = self.schedule.running;
                        let mut stop = false;
                        let mut skip = false;
                        let mut pause = false;
                        ui.add_enabled_ui(!stopping, |ui| {
                            stop = danger_button(ui, if sched_running { "Stop all" } else { "Stop" }).clicked();
                            if sched_running {
                                skip = ui.button("Skip").clicked();
                            }
                            pause = ui.button(if paused { "Resume" } else { "Pause" }).clicked();
                        });
                        ui.label(dim(&run.session_name));
                        dot(ui, if paused { WARN } else { GOOD });
                        if stop {
                            self.stop_schedule();
                        } else if skip {
                            self.skip_scheduled_current();
                        }
                        if pause {
                            self.toggle_pause_active();
                        }
                    });
                });
            });
    }

    fn render_status_bar(&self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status")
            .exact_height(26.0)
            .frame(Frame::new().fill(BG_PANEL).stroke(Stroke::new(1.0_f32, BORDER)).inner_margin(Margin::symmetric(16, 0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    if self.detected_gpus.is_empty() {
                        ui.label(RichText::new("No OpenCL GPU found").size(FS_SMALL).color(BAD));
                        if let Some(e) = &self.gpu_detect_err {
                            ui.label(small(e));
                        }
                    }
                    for (idx, name, cus) in &self.detected_gpus {
                        let short = name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "");
                        ui.label(small(format!("GPU {idx}: {short} · {cus} SM")));
                        ui.label(small("·"));
                    }
                    ui.label(small(format!("{} CPU threads", self.configure.max_cpu_threads)));
                    let uniq = self.history.total_unique_seeds_all();
                    if uniq > 0 {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(small(format!("{} unique seeds searched across all sessions", fmt_seeds(uniq))));
                        });
                    }
                });
            });
    }
}

impl eframe::App for MyceliumApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_active_run();
        let was_wr_syncing = self.configure.is_wr_syncing();
        self.configure.poll_wr_sync();
        if was_wr_syncing && !self.configure.is_wr_syncing() {
            self.schedule.refresh_targets();
        }

        // Drag-and-drop a WR spreadsheet (.xlsx/.csv/.tsv/.md) anywhere onto the window to scan it immediately
        let dropped: Vec<std::path::PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for path in dropped {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "xlsx" | "csv" | "tsv" | "txt" | "md") {
                let pstr = path.to_string_lossy().into_owned();
                self.configure.wr_sync_file = pstr.clone();
                self.configure.show_wr_sync = true;
                self.configure.start_wr_sync(pstr, ctx);
                break;
            }
        }

        if self.active_run.is_some() || self.inspector.is_busy() || self.configure.is_wr_syncing() {
            ctx.request_repaint_after(Duration::from_millis(180));
        }

        self.render_top_bar(ctx);
        self.render_status_bar(ctx);

        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_APP).inner_margin(Margin::same(16)))
            .show(ctx, |ui| {
                if let Some(err) = self.banner_error.clone() {
                    inset().stroke(Stroke::new(1.0_f32, BAD)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(err).color(BAD));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Dismiss").clicked() {
                                    self.banner_error = None;
                                }
                            });
                        });
                    });
                    ui.add_space(GAP);
                }

                match self.page {
                    NavPage::Configure => {
                        let act = render_configure(
                            ui,
                            &mut self.configure,
                            &self.history,
                            &self.detected_gpus,
                            self.active_run.is_some(),
                        );
                        match act {
                            ConfigureAction::LaunchSearch => self.launch_search(),
                            ConfigureAction::GoToMonitor => self.page = NavPage::Monitor,
                            ConfigureAction::SavePreset(preset) => {
                                let saved_id = self.history.upsert_preset(preset);
                                self.configure.active_preset_id = Some(saved_id);
                            }
                            ConfigureAction::DeletePreset(id) => {
                                self.history.delete_preset(&id);
                                if self.configure.active_preset_id.as_deref() == Some(id.as_str()) {
                                    self.configure.active_preset_id = None;
                                }
                            }
                            ConfigureAction::None => {}
                        }
                    }
                    NavPage::Schedule => {
                        let act = render_schedule(
                            ui,
                            &mut self.schedule,
                            &self.history,
                            &self.configure,
                            &self.last_snapshot,
                            self.active_run.is_some(),
                            self.configure.is_wr_syncing(),
                        );
                        match act {
                            ScheduleAction::OpenWrSync => {
                                self.configure.show_wr_sync = true;
                            }
                            ScheduleAction::StartSchedule => {
                                self.start_schedule();
                            }
                            ScheduleAction::SkipCurrent => {
                                self.skip_scheduled_current();
                            }
                            ScheduleAction::StopSchedule => {
                                self.stop_schedule();
                            }
                            ScheduleAction::ViewLive => {
                                self.page = NavPage::Monitor;
                            }
                            ScheduleAction::ViewHistory => {
                                self.page = NavPage::Sessions;
                            }
                            ScheduleAction::None => {}
                        }
                    }
                    NavPage::Monitor => {
                        let is_paused = self
                            .active_run
                            .as_ref()
                            .map_or(false, |r| r.control.is_paused());
                        let name = self
                            .active_run
                            .as_ref()
                            .map_or(self.last_session_name.as_str(), |r| r.session_name.as_str())
                            .to_string();
                        let act = render_monitor(
                            ui,
                            &mut self.monitor,
                            &self.last_snapshot,
                            &name,
                            is_paused,
                        );
                        match act {
                            MonitorAction::GoToConfigure => self.page = NavPage::Configure,
                            MonitorAction::Inspect(req) => {
                                self.inspector.load_request(req, ctx);
                                self.page = NavPage::Inspector;
                            }
                            MonitorAction::None => {}
                        }
                    }
                    NavPage::Sessions => {
                        let active_sid = self.active_run.as_ref().map(|r| r.session_id);
                        let act = render_sessions(ui, &mut self.sessions, &self.history, active_sid);
                        match act {
                            SessionsAction::ResumeSession { session_id } => {
                                self.resume_from_session(session_id);
                            }
                            SessionsAction::DeleteSession { session_id } => {
                                self.history.delete_session(session_id);
                            }
                            SessionsAction::ImportLog(path) => {
                                match self.history.import_log_file(Path::new(&path)) {
                                    Ok((sid, cnt)) => {
                                        self.sessions.selected_session_id = Some(sid);
                                        self.sessions.import_feedback =
                                            Some((format!("Imported {} finds", cnt), true));
                                    }
                                    Err(e) => {
                                        self.sessions.import_feedback = Some((e, false));
                                    }
                                }
                            }
                            SessionsAction::Inspect(req) => {
                                self.inspector.load_request(req, ctx);
                                self.page = NavPage::Inspector;
                            }
                            SessionsAction::None => {}
                        }
                    }
                    NavPage::Records => {
                        let live_snap = self.active_run.as_ref().map(|_| &self.last_snapshot);
                        let act = render_records(
                            ui,
                            &mut self.records,
                            &self.history,
                            live_snap,
                            self.configure.is_wr_syncing(),
                        );
                        match act {
                            RecordsAction::OpenWrSync => {
                                self.configure.show_wr_sync = true;
                            }
                            RecordsAction::SnipeBiome { slug, large, origin } => {
                                if let Some(prof) = sniper_profile(&slug, large) {
                                    self.configure.apply_sniper_profile(prof);
                                    if origin && !self.configure.scope.is_origin_only() {
                                        self.configure.scope = ScopeKind::OriginOnlyTurbo;
                                        self.configure.channel_tuning.clear();
                                    }
                                } else {
                                    self.configure.engine = EngineMode::Fleet;
                                    self.configure.large_biomes = large;
                                    self.configure.scope = if origin {
                                        ScopeKind::OriginOnlyTurbo
                                    } else {
                                        ScopeKind::Bounded30M
                                    };
                                    self.configure.selected_biomes.clear();
                                    self.configure.selected_biomes.insert(slug);
                                    self.configure.channel_tuning.clear();
                                }
                                self.page = NavPage::Configure;
                            }
                            RecordsAction::HuntLava => {
                                self.configure.engine = EngineMode::LavaSea;
                                self.configure.large_biomes = false;
                                self.configure.scope = ScopeKind::Bounded30M;
                                self.page = NavPage::Configure;
                            }
                            RecordsAction::Inspect(req) => {
                                self.inspector.load_request(req, ctx);
                                self.page = NavPage::Inspector;
                            }
                            RecordsAction::None => {}
                        }
                    }
                    NavPage::Inspector => {
                        render_inspector(ui, &mut self.inspector);
                    }
                }
            });
        render_wr_sync_window(ctx, &mut self.configure);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // Persist covered intervals immediately and wait briefly for GPU teardown without hanging on long CPU flood-fills.
        if let Some(mut run) = self.active_run.take() {
            run.control.request_stop();
            let deadline = Instant::now() + Duration::from_secs(2);
            if let Some(h) = run.worker.take() {
                while !h.is_finished() && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(40));
                }
                if h.is_finished() {
                    let _ = h.join();
                }
            }
            if let Ok(snap) = run.control.snapshot.lock() {
                self.last_snapshot = snap.clone();
            }
            self.history.update_session_from_snapshot(
                run.session_id,
                &self.last_snapshot,
                self.monitor.peak_bps,
                true,
            );
        }
    }
}

pub fn launch_gui() -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Mycelium")
            .with_inner_size(Vec2::new(1380.0, 860.0))
            .with_min_inner_size(Vec2::new(980.0, 640.0)),
        ..Default::default()
    };

    eframe::run_native(
        "Mycelium",
        options,
        Box::new(|cc| Ok(Box::new(MyceliumApp::new(cc)))),
    )
    .map_err(|e| format!("GUI error: {}", e))
}
