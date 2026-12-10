//! Live screen: progress, throughput, per-biome leaderboard and recent finds of the running search.

use std::collections::VecDeque;

use eframe::egui::{self, Align, Color32, CornerRadius, FontId, Layout, Pos2, RichText, Sense, Shape, Stroke, Ui, Vec2};

use crate::engine_control::{LiveSearchSnapshot, SearchPhase};
use crate::gui::theme::{
    dot,
    text_field,
    cell, dim, fmt_duration, fmt_metric, fmt_seeds, fmt_tp, group_label, link, mono,
    page_header, panel, panel_title, primary_button, progress_bar, segmented, slug_swatch, small,
    stat_strip, table_header, table_row, ACCENT, BAD, BORDER, FS_SMALL, GAP, GOOD, TEXT, TEXT_DIM,
    TEXT_FAINT, WARN,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaderboardTab {
    Overall,
    Origin00,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaderboardFilter {
    All,
    WrsOnly,
    Close85,
    Found,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaderboardSort {
    PctWr,
    Area,
    Name,
}

pub struct MonitorState {
    pub throughput_history: VecDeque<(f64, f64)>, // (elapsed_secs, inst_bps)
    pub peak_bps: f64,
    pub tab: LeaderboardTab,
    pub filter: LeaderboardFilter,
    pub sort: LeaderboardSort,
    pub search_query: String,
    pub toast_msg: Option<(String, std::time::Instant)>,
}

impl Default for MonitorState {
    fn default() -> Self {
        Self {
            throughput_history: VecDeque::with_capacity(240),
            peak_bps: 0.0,
            tab: LeaderboardTab::Overall,
            filter: LeaderboardFilter::All,
            sort: LeaderboardSort::PctWr,
            search_query: String::new(),
            toast_msg: None,
        }
    }
}

impl MonitorState {
    pub fn reset_for_new_run(&mut self) {
        self.throughput_history.clear();
        self.peak_bps = 0.0;
    }

    pub fn push_sample(&mut self, elapsed: f64, inst_bps: f64) {
        if let Some(&(last_t, _)) = self.throughput_history.back() {
            if (elapsed - last_t).abs() < 0.15 {
                return;
            }
        }
        if inst_bps > self.peak_bps {
            self.peak_bps = inst_bps;
        }
        self.throughput_history.push_back((elapsed, inst_bps));
        while self.throughput_history.len() > 240 {
            self.throughput_history.pop_front();
        }
    }

    pub fn notify(&mut self, msg: impl Into<String>) {
        self.toast_msg = Some((msg.into(), std::time::Instant::now()));
    }
}

pub struct InspectRequest {
    pub seed: i64,
    pub x: i64,
    pub z: i64,
    pub y: i32,
    pub large_biomes: bool,
    pub bounded: bool,
}

pub enum MonitorAction {
    None,
    GoToConfigure,
    Inspect(InspectRequest),
}


fn phase_color(phase: &SearchPhase) -> Color32 {
    match phase {
        SearchPhase::Running | SearchPhase::Completed => GOOD,
        SearchPhase::Paused | SearchPhase::Stopping => WARN,
        SearchPhase::Error(_) => BAD,
        SearchPhase::Initializing | SearchPhase::Compiling => ACCENT,
        SearchPhase::Idle | SearchPhase::Stopped => TEXT_DIM,
    }
}

fn scope_text(snap: &LiveSearchSnapshot) -> &'static str {
    if snap.scope.is_origin_only() {
        "spawn (0, 0)"
    } else if snap.unbounded {
        "unbounded"
    } else {
        "±30M"
    }
}

pub fn render_monitor(
    ui: &mut Ui,
    state: &mut MonitorState,
    snap: &LiveSearchSnapshot,
    session_name: &str,
    _is_paused: bool,
) -> MonitorAction {
    let mut action = MonitorAction::None;
    if state.toast_msg.as_ref().map_or(false, |(_, ts)| ts.elapsed().as_secs_f64() > 2.5) {
        state.toast_msg = None;
    }

    if snap.phase == SearchPhase::Idle {
        page_header(ui, "Live search", "", |_| {});
        panel().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.add_space(48.0);
                ui.label(RichText::new("No search running").size(16.0).strong());
                ui.add_space(4.0);
                ui.label(dim("Pick the biomes you want and press Start search."));
                ui.add_space(16.0);
                if primary_button(ui, "New search", true).clicked() {
                    action = MonitorAction::GoToConfigure;
                }
                ui.add_space(48.0);
            });
        });
        return action;
    }

    let is_lava = snap.biomes.first().map_or(false, |b| b.slug.starts_with("lava_"));
    let title = if session_name.is_empty() { "Live search" } else { session_name };
    let subtitle = if is_lava {
        format!("Lava Sea · Y = -53 · {}", snap.status_message)
    } else {
        format!(
            "{} · {} · {}",
            if snap.large_biomes { "Large Biomes" } else { "Default world" },
            scope_text(snap),
            snap.status_message
        )
    };
    page_header(ui, title, &subtitle, |ui| {
        if !snap.phase.is_active() && primary_button(ui, "New search", true).clicked() {
            action = MonitorAction::GoToConfigure;
        }
        let c = phase_color(&snap.phase);
        ui.label(RichText::new(snap.phase.label().to_lowercase()).color(c));
        dot(ui, c);
        if let Some((msg, _)) = &state.toast_msg {
            ui.label(RichText::new(msg).color(GOOD));
        }
    });

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if let Some(target) = snap.target_total_seeds.filter(|&t| t > 0) {
            let done = snap.covered_seeds;
            let pct = (done as f64 / target as f64).clamp(0.0, 1.0);
            let eta = if snap.agg_bps > 0.001 && done < target {
                format!(" · {} left", fmt_duration((target - done) as f64 / (snap.agg_bps * 1e9)))
            } else {
                String::new()
            };
            ui.horizontal(|ui| {
                ui.label(dim(format!("{} of {} seeds ({:.1}%){}", fmt_seeds(done), fmt_seeds(target), pct * 100.0, eta)));
            });
            progress_bar(ui, pct as f32, 6.0, ACCENT);
            ui.add_space(GAP);
        }

        let live_bps = if snap.phase == SearchPhase::Running { snap.inst_bps } else { snap.agg_bps };
        let is_orig = snap.scope.is_origin_only();
        let (rec_val, rec_sub, rec_col) = if is_lava {
            (
                format!("{} / 4", snap.wr_broken),
                "YouTube lava sea WRs".to_string(),
                if snap.wr_broken > 0 { WARN } else { TEXT },
            )
        } else if is_orig {
            (
                snap.orig_wr_broken.to_string(),
                if snap.wr_broken > 0 {
                    format!("at spawn · {} overall", snap.wr_broken)
                } else {
                    "at spawn (0, 0)".to_string()
                },
                if snap.orig_wr_broken > 0 { WARN } else { TEXT },
            )
        } else {
            (
                snap.wr_broken.to_string(),
                format!("{} at spawn", snap.orig_wr_broken),
                if snap.wr_broken + snap.orig_wr_broken > 0 { WARN } else { TEXT },
            )
        };
        let (found_lbl, found_val, found_sub) = if is_lava {
            (
                "Categories",
                format!("{} / {}", snap.populated, snap.total_biomes),
                "Vol · Open · Len · Sq80".to_string(),
            )
        } else if is_orig {
            (
                "Biomes found",
                format!("{} / {}", snap.orig_populated, snap.total_biomes),
                "at spawn (0, 0)".to_string(),
            )
        } else {
            (
                "Biomes found",
                format!("{} / {}", snap.populated, snap.total_biomes),
                format!("{} at spawn", snap.orig_populated),
            )
        };
        stat_strip(
            ui,
            &[
                ("Speed", format!("{live_bps:.2} B/s"), format!("avg {:.2} · peak {:.2}", snap.agg_bps, state.peak_bps), TEXT),
                ("Seeds searched", fmt_seeds(snap.tot_raw), format!("in {}", fmt_duration(snap.elapsed_secs)), TEXT),
                ("Records broken", rec_val, rec_sub, rec_col),
                (found_lbl, found_val, found_sub, TEXT),
                (
                    if is_lava { "GPU hits" } else { "Verified" },
                    fmt_seeds(snap.crt_total),
                    if is_lava {
                        format!("{} exact 3D verified", snap.verified_total)
                    } else {
                        format!("{} exact · {} dropped", snap.verified_total, snap.cpu_dropped)
                    },
                    if snap.cpu_dropped > 0 { WARN } else { TEXT },
                ),
            ],
        );
        ui.add_space(GAP);

        let w = ui.available_width();
        ui.horizontal_top(|ui| {
            let left = ((w - GAP) * 0.62).floor();
            ui.allocate_ui_with_layout(Vec2::new(left, 0.0), Layout::top_down(Align::LEFT), |ui| {
                ui.set_width(left);
                render_throughput(ui, state, snap);
            });
            ui.add_space(GAP);
            ui.vertical(|ui| render_hardware(ui, snap));
        });
        ui.add_space(GAP);

        ui.horizontal_top(|ui| {
            let left = ((w - GAP) * 0.66).floor();
            ui.allocate_ui_with_layout(Vec2::new(left, 0.0), Layout::top_down(Align::LEFT), |ui| {
                ui.set_width(left);
                if let Some(r) = render_leaderboard(ui, state, snap) {
                    action = MonitorAction::Inspect(r);
                }
            });
            ui.add_space(GAP);
            ui.vertical(|ui| {
                if let Some(r) = render_finds(ui, state, snap) {
                    action = MonitorAction::Inspect(r);
                }
            });
        });
    });

    action
}

fn render_throughput(ui: &mut Ui, state: &MonitorState, snap: &LiveSearchSnapshot) {
    panel().show(ui, |ui| {
        panel_title(ui, "Throughput", |ui| {
            ui.label(small("billion seeds / sec"));
        });
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 170.0), Sense::hover());
        let p = ui.painter();
        let inner = egui::Rect::from_min_max(rect.min + Vec2::new(34.0, 8.0), rect.max - Vec2::new(4.0, 8.0));
        let max_y = state.peak_bps.max(snap.agg_bps).max(1.0) * 1.15;
        let grid = Stroke::new(1.0_f32, BORDER);
        for step in 0..=3 {
            let frac = step as f32 / 3.0;
            let y = inner.bottom() - frac * inner.height();
            p.hline(inner.x_range(), y, grid);
            p.text(Pos2::new(inner.left() - 6.0, y), egui::Align2::RIGHT_CENTER, format!("{:.0}", max_y * frac as f64), FontId::monospace(FS_SMALL), TEXT_FAINT);
        }
        let n = state.throughput_history.len();
        if n < 2 {
            p.text(inner.center(), egui::Align2::CENTER_CENTER, "Waiting for samples…", FontId::proportional(13.0), TEXT_FAINT);
            return;
        }
        let pts: Vec<Pos2> = state
            .throughput_history
            .iter()
            .enumerate()
            .map(|(i, &(_, bps))| {
                Pos2::new(
                    inner.left() + (i as f32 / (n - 1) as f32) * inner.width(),
                    inner.bottom() - ((bps / max_y).clamp(0.0, 1.0) as f32) * inner.height(),
                )
            })
            .collect();
        let fill = ACCENT.gamma_multiply(0.12);
        for w in pts.windows(2) {
            p.add(Shape::convex_polygon(
                vec![w[0], w[1], Pos2::new(w[1].x, inner.bottom()), Pos2::new(w[0].x, inner.bottom())],
                fill,
                Stroke::NONE,
            ));
        }
        p.add(Shape::line(pts.clone(), Stroke::new(1.5_f32, ACCENT)));
        if snap.agg_bps > 0.01 {
            let y = inner.bottom() - ((snap.agg_bps / max_y).clamp(0.0, 1.0) as f32) * inner.height();
            p.add(Shape::dashed_line(&[Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)], Stroke::new(1.0_f32, TEXT_FAINT), 4.0, 4.0));
        }
        if let Some(hp) = resp.hover_pos().filter(|h| inner.contains(*h)) {
            let idx = ((((hp.x - inner.left()) / inner.width()) * (n - 1) as f32).round() as usize).min(n - 1);
            let (t, bps) = state.throughput_history[idx];
            let pt = pts[idx];
            p.vline(pt.x, inner.y_range(), Stroke::new(1.0_f32, TEXT_FAINT));
            p.circle_filled(pt, 3.0, TEXT);
            p.text(
                Pos2::new((pt.x + 8.0).min(inner.right() - 120.0), inner.top()),
                egui::Align2::LEFT_TOP,
                format!("{bps:.2} B/s at {}", fmt_duration(t)),
                FontId::monospace(FS_SMALL),
                TEXT,
            );
        }
    });
}

fn render_hardware(ui: &mut Ui, snap: &LiveSearchSnapshot) {
    panel().show(ui, |ui| {
        ui.set_min_height(170.0 + 32.0);
        panel_title(ui, "GPUs", |_| {});
        for g in &snap.gpus {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("GPU {} · {}", g.id, g.name)).strong());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(mono(format!("{:.2} B/s", g.bps)));
                });
            });
            ui.label(small(format!("{} · {} SM · {} seeds · {} replays", g.active_channel, g.cus, fmt_seeds(g.raw_seeds), g.replays)));
            ui.add_space(4.0);
        }
        if snap.channels.is_empty() {
            return;
        }
        ui.add_space(4.0);
        group_label(ui, "Channels");
        let total: u64 = snap.channels.iter().map(|c| c.raw_seeds).sum::<u64>().max(1);
        for ch in &snap.channels {
            let frac = ch.target_seeds.map_or(ch.raw_seeds as f64 / total as f64, |t| ch.raw_seeds as f64 / t.max(1) as f64);
            ui.horizontal(|ui| {
                ui.label(mono(&ch.name));
                let unit = if ch.name == "LAVA_SEA" { "categories" } else { "biomes" };
                ui.label(small(format!("{} {unit}", ch.biomes_count)));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let s = if ch.exhausted { format!("{} · done", fmt_seeds(ch.raw_seeds)) } else { fmt_seeds(ch.raw_seeds) };
                    ui.label(small(s)).on_hover_text(format!("cursor {}", fmt_seeds(ch.cursor_offset)));
                });
            });
            progress_bar(ui, frac as f32, 3.0, if ch.exhausted { GOOD } else { ACCENT });
            ui.add_space(2.0);
        }
    });
}

fn render_leaderboard(ui: &mut Ui, state: &mut MonitorState, snap: &LiveSearchSnapshot) -> Option<InspectRequest> {
    let mut req = None;
    let is_lava = snap.biomes.first().map_or(false, |b| b.slug.starts_with("lava_"));
    if is_lava {
        state.tab = LeaderboardTab::Overall;
    }
    panel().show(ui, |ui| {
        panel_title(ui, if is_lava { "Lava Sea WR categories" } else { "Best per biome" }, |ui| {
            if !is_lava {
                ui.add(text_field(&mut state.search_query, 160.0, "Find biome…", false));
            }
        });
        ui.horizontal(|ui| {
            if !is_lava {
                segmented(
                    ui,
                    &mut state.tab,
                    &[
                        (LeaderboardTab::Overall, "Anywhere", "Best region anywhere in the search area"),
                        (LeaderboardTab::Origin00, "At spawn", "Best region covering block (0, 0)"),
                    ],
                );
                ui.add_space(8.0);
            }
            segmented(
                ui,
                &mut state.filter,
                &[
                    (LeaderboardFilter::All, "All", ""),
                    (LeaderboardFilter::Found, "Found", ""),
                    (LeaderboardFilter::Close85, "≥ 85%", "At least 85% of the world record"),
                    (LeaderboardFilter::WrsOnly, "Records", "Beat the world record"),
                ],
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                egui::ComboBox::from_id_salt("lb_sort")
                    .width(110.0)
                    .selected_text(match state.sort {
                        LeaderboardSort::PctWr => "% of record",
                        LeaderboardSort::Area => "Size",
                        LeaderboardSort::Name => "Name",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut state.sort, LeaderboardSort::PctWr, "% of record");
                        ui.selectable_value(&mut state.sort, LeaderboardSort::Area, "Size");
                        ui.selectable_value(&mut state.sort, LeaderboardSort::Name, "Name");
                    });
                ui.label(dim("Sort"));
            });
        });
        ui.add_space(8.0);

        let orig = state.tab == LeaderboardTab::Origin00;
        let q = state.search_query.trim().to_ascii_lowercase();
        let val = |b: &crate::engine_control::LiveBiomeRow| if orig { (b.orig_area, b.orig_pct, b.orig_is_wr) } else { (b.area, b.pct, b.is_wr) };
        let mut rows: Vec<_> = snap
            .biomes
            .iter()
            .filter(|b| q.is_empty() || b.name.to_ascii_lowercase().contains(&q) || b.slug.contains(&q))
            .filter(|b| {
                let (area, pct, wr) = val(b);
                match state.filter {
                    LeaderboardFilter::All => true,
                    LeaderboardFilter::WrsOnly => wr,
                    LeaderboardFilter::Close85 => pct >= 85.0,
                    LeaderboardFilter::Found => area > 0,
                }
            })
            .collect();
        match state.sort {
            LeaderboardSort::PctWr => rows.sort_by(|a, b| val(b).1.total_cmp(&val(a).1).then_with(|| a.name.cmp(&b.name))),
            LeaderboardSort::Area => rows.sort_by(|a, b| val(b).0.cmp(&val(a).0).then_with(|| a.name.cmp(&b.name))),
            LeaderboardSort::Name => rows.sort_by(|a, b| a.name.cmp(&b.name)),
        }

        let avail = ui.available_width() - 16.0;
        let seed_w = if avail > 780.0 { 170.0 } else { 0.0 }; // seed column only when it fits
        let name_w = (avail - (84.0 + 84.0 + 130.0 + 150.0) - seed_w).max(140.0);
        let cols = [(if is_lava { "CATEGORY" } else { "BIOME" }, name_w), ("BEST", 84.0), ("RECORD", 84.0), ("% OF RECORD", 130.0), ("SEED", seed_w), ("", 150.0)];
        table_header(ui, &cols);
        egui::ScrollArea::vertical().id_salt("lb_scroll").max_height(420.0).min_scrolled_height(420.0).show(ui, |ui| {
            if rows.is_empty() {
                ui.add_space(12.0);
                ui.label(dim("Nothing matches this filter yet."));
                return;
            }
            for (i, b) in rows.into_iter().enumerate() {
                let (area, wr, pct, seed, x, z, y, is_wr) = if orig {
                    (b.orig_area, b.wr_orig, b.orig_pct, b.orig_seed, 0i64, 0i64, b.orig_y, b.orig_is_wr)
                } else {
                    (b.area, b.wr, b.pct, b.seed, b.x, b.z, b.y, b.is_wr)
                };
                let found = area > 0;
                table_row(ui, i, false, |ui| {
                    cell(ui, cols[0].1, |ui| {
                        let sw = slug_swatch(&b.slug);
                        let (r, _) = ui.allocate_exact_size(Vec2::new(12.0, 14.0), Sense::hover());
                        ui.painter().rect_filled(egui::Rect::from_center_size(r.center(), Vec2::new(4.0, 14.0)), CornerRadius::same(1), sw);
                        ui.label(RichText::new(&b.name).color(if found { TEXT } else { TEXT_DIM }));
                    });
                    cell(ui, cols[1].1, |ui| {
                        ui.label(mono(fmt_metric(&b.slug, area)).color(if is_wr { WARN } else if found { TEXT } else { TEXT_FAINT }));
                    });
                    cell(ui, cols[2].1, |ui| {
                        let (t, c) = match b.min_area_rule {
                            Some(m) => (format!("≥{}", fmt_metric(&b.slug, m)), WARN),
                            None => (fmt_metric(&b.slug, wr), TEXT_DIM),
                        };
                        ui.label(mono(t).color(c));
                    });
                    cell(ui, cols[3].1, |ui| {
                        if found {
                            ui.allocate_ui(Vec2::new(60.0, 4.0), |ui| {
                                progress_bar(ui, (pct / 100.0) as f32, 4.0, if is_wr { WARN } else { ACCENT });
                            });
                            ui.add_space(8.0);
                            ui.label(mono(format!("{pct:.1}%")).color(if is_wr { WARN } else { TEXT_DIM }));
                        } else {
                            ui.label(mono("—").color(TEXT_FAINT));
                        }
                    });
                    if seed_w > 0.0 {
                        cell(ui, seed_w, |ui| {
                            ui.label(mono(if found { seed.to_string() } else { "—".into() }).color(TEXT_DIM));
                        });
                    }
                    if found {
                        cell(ui, cols[5].1, |ui| {
                            ui.spacing_mut().item_spacing.x = 12.0;
                            if link(ui, "Seed").on_hover_text(format!("Copy seed {seed}")).clicked() {
                                ui.ctx().copy_text(seed.to_string());
                                state.notify(format!("Copied seed {seed}"));
                            }
                            let tp = fmt_tp(x, y, z);
                            if link(ui, "/tp").on_hover_text(format!("Copy {tp}")).clicked() {
                                ui.ctx().copy_text(tp.clone());
                                state.notify(format!("Copied {tp}"));
                            }
                            if link(ui, "Map").on_hover_text("Inspect on Seed map").clicked() {
                                req = Some(InspectRequest {
                                    seed,
                                    x,
                                    z,
                                    y,
                                    large_biomes: snap.large_biomes,
                                    bounded: !snap.unbounded,
                                });
                            }
                        });
                    }
                });
            }
        });
    });
    req
}

fn render_finds(ui: &mut Ui, state: &mut MonitorState, snap: &LiveSearchSnapshot) -> Option<InspectRequest> {
    let mut req = None;
    panel().show(ui, |ui| {
        panel_title(ui, "Recent finds", |ui| {
            ui.label(small(format!("{}", snap.events.len())));
        });
        egui::ScrollArea::vertical().id_salt("finds_scroll").max_height(470.0).min_scrolled_height(470.0).show(ui, |ui| {
            if snap.events.is_empty() {
                ui.label(dim("New personal bests and records show up here as soon as they are verified."));
                return;
            }
            for (i, ev) in snap.events.iter().enumerate() {
                if i > 0 {
                    ui.separator();
                }
                ui.horizontal(|ui| {
                    if ev.is_wr {
                        ui.label(RichText::new("RECORD").size(FS_SMALL).strong().color(WARN));
                    }
                    ui.label(RichText::new(&ev.name).strong());
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(small(fmt_duration(ev.t)));
                    });
                });
                let slug_hint = if ev.name.contains("Square") {
                    "lava_square80"
                } else if ev.name.contains("Length") {
                    "lava_length"
                } else {
                    ""
                };
                ui.label(mono(format!("{} · {:.1}% · ({}, {})", fmt_metric(slug_hint, ev.area), ev.pct, ev.x, ev.z)).color(if ev.is_wr { WARN } else { TEXT_DIM }));
                ui.horizontal(|ui| {
                    ui.label(small(ev.seed.to_string()));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 12.0;
                        if link(ui, "Map").clicked() {
                            req = Some(InspectRequest {
                                seed: ev.seed,
                                x: ev.x,
                                z: ev.z,
                                y: ev.y,
                                large_biomes: snap.large_biomes,
                                bounded: !snap.unbounded,
                            });
                        }
                        if link(ui, "Copy").on_hover_text("Copy seed and /tp command").clicked() {
                            ui.ctx().copy_text(format!("{} {}", ev.seed, fmt_tp(ev.x, ev.y, ev.z)));
                            state.notify("Copied seed and /tp");
                        }
                    });
                });
            }
        });
    });
    req
}
