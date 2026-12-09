//! History screen: past sessions, their verified finds, log import and the cross-session coverage ledger.

use eframe::egui::{self, Align, Color32, CornerRadius, Layout, Pos2, RichText, Sense, Ui, Vec2};

use crate::biomes::find_biome;
use crate::gui::configure::paint_mini_coverage_bar;
use crate::gui::history::{EngineMode, SearchHistory, SearchSession, SessionStatus};
use crate::gui::monitor::InspectRequest;
use crate::gui::theme::{
    text_field,
    cell, danger_button, dim, fmt_duration, fmt_metric, fmt_seeds, fmt_tp, fmt_unix_utc, link,
    mono, page_header, panel, panel_title, primary_button, slug_swatch, small, stat_strip,
    table_header, table_row, ACCENT_SOFT, BAD, BG_RAISED, FS_SMALL, GAP, GOOD, R_CTRL, TEXT,
    TEXT_DIM, TEXT_FAINT, WARN,
};

pub struct SessionsState {
    pub selected_session_id: Option<u64>,
    pub import_path: String,
    pub import_feedback: Option<(String, bool)>,
    pub find_search: String,
    pub detected_logs: Vec<String>,
    confirm_delete: Option<u64>,
}

impl Default for SessionsState {
    fn default() -> Self {
        let mut detected_logs: Vec<String> = std::fs::read_dir(".")
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("log"))
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
            .collect();
        detected_logs.sort();
        Self {
            selected_session_id: None,
            import_path: detected_logs.first().cloned().unwrap_or_default(),
            import_feedback: None,
            find_search: String::new(),
            detected_logs,
            confirm_delete: None,
        }
    }
}

pub enum SessionsAction {
    None,
    ResumeSession { session_id: u64 },
    DeleteSession { session_id: u64 },
    ImportLog(String),
    Inspect(InspectRequest),
}

fn status_color(st: &SessionStatus) -> Color32 {
    match st {
        SessionStatus::Running | SessionStatus::Completed => GOOD,
        SessionStatus::Paused => WARN,
        SessionStatus::Failed(_) => BAD,
        SessionStatus::Stopped | SessionStatus::Imported => TEXT_DIM,
    }
}

pub fn render_sessions(
    ui: &mut Ui,
    state: &mut SessionsState,
    history: &SearchHistory,
    active_session_id: Option<u64>,
) -> SessionsAction {
    let mut action = SessionsAction::None;

    if !history.sessions.iter().any(|s| Some(s.id) == state.selected_session_id) {
        state.selected_session_id = history.sessions.first().map(|s| s.id);
    }

    page_header(ui, "History", "Every search is saved here. Seeds you've already searched are skipped automatically.", |ui| {
        let can = !state.import_path.trim().is_empty();
        if ui.add_enabled(can, egui::Button::new("Import log")).clicked() {
            action = SessionsAction::ImportLog(state.import_path.trim().to_string());
        }
        if state.detected_logs.is_empty() {
            ui.add(text_field(&mut state.import_path, 220.0, "path/to/fleet.log", false));
        } else {
            egui::ComboBox::from_id_salt("log_pick")
                .width(220.0)
                .selected_text(if state.import_path.is_empty() { "Choose a .log file" } else { state.import_path.as_str() })
                .show_ui(ui, |ui| {
                    for lg in &state.detected_logs {
                        ui.selectable_value(&mut state.import_path, lg.clone(), lg);
                    }
                });
        }
        if let Some((msg, ok)) = &state.import_feedback {
            ui.label(RichText::new(msg).color(if *ok { GOOD } else { BAD }));
        }
    });

    let finds_total: usize = history.sessions.iter().map(|s| s.finds.len()).sum();
    let wrs_total = history.sessions.iter().flat_map(|s| &s.finds).filter(|f| f.is_wr).count();
    let groups = history.all_coverage_groups();

    if history.sessions.is_empty() {
        panel().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.add_space(48.0);
                ui.label(RichText::new("No searches yet").size(16.0).strong());
                ui.add_space(4.0);
                ui.label(dim("Searches you run appear here. Older CLI runs can be imported with Import log (top right)."));
                ui.add_space(48.0);
            });
        });
        return action;
    }

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        stat_strip(
            ui,
            &[
                ("Sessions", history.sessions.len().to_string(), "saved in mycelium_gui_history.json".into(), TEXT),
                ("Unique seeds searched", fmt_seeds(history.total_unique_seeds_all()), format!("across {} mode(s)", groups.len()), TEXT),
                ("Records", wrs_total.to_string(), "world records beaten".into(), if wrs_total > 0 { WARN } else { TEXT }),
                ("Finds", finds_total.to_string(), "verified biome bests".into(), TEXT),
            ],
        );
        ui.add_space(GAP);

        let w = ui.available_width();
        let list_w = ((w - GAP) * 0.34).clamp(280.0, 420.0);
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(Vec2::new(list_w, 0.0), Layout::top_down(Align::LEFT), |ui| {
                ui.set_width(list_w);
                panel().show(ui, |ui| {
                    panel_title(ui, "Sessions", |_| {});
                    egui::ScrollArea::vertical().id_salt("sess_list").max_height(560.0).min_scrolled_height(560.0).show(ui, |ui| {
                        for s in &history.sessions {
                            if session_row(ui, s, state.selected_session_id == Some(s.id), active_session_id == Some(s.id)).clicked() {
                                state.selected_session_id = Some(s.id);
                                state.confirm_delete = None;
                            }
                        }
                    });
                });
            });
            ui.add_space(GAP);
            ui.vertical(|ui| {
                let sel = state.selected_session_id.and_then(|id| history.sessions.iter().find(|s| s.id == id));
                if let Some(s) = sel {
                    if let Some(a) = render_detail(ui, state, s, active_session_id == Some(s.id)) {
                        action = a;
                    }
                }
            });
        });
        ui.add_space(GAP);

        panel().show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::CollapsingHeader::new(RichText::new("Seed coverage by preset & settings").strong())
                .id_salt("coverage_ledger")
                .show(ui, |ui| {
                    ui.label(small("Merged searched intervals per preset, biome selection & gate tuning. Changing gates or coarse ratio starts a fresh range."));
                    ui.add_space(8.0);
                    if groups.is_empty() {
                        ui.label(dim("Nothing recorded yet."));
                    }
                    for g in &groups {
                        ui.label(
                            RichText::new(format!("{} · {} session(s)", g.label, g.session_count))
                                .strong(),
                        );
                        for (ch, ivs, uniq, next_u) in &g.channels {
                            ui.horizontal(|ui| {
                                ui.label(mono(ch));
                                ui.label(small(format!("{} searched · next unsearched {}", fmt_seeds(*uniq), fmt_seeds(*next_u))));
                            });
                            paint_mini_coverage_bar(ui, ivs, *next_u, None);
                            ui.add_space(4.0);
                        }
                        ui.add_space(8.0);
                    }
                });
        });
    });

    action
}

fn session_row(ui: &mut Ui, s: &SearchSession, selected: bool, live: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 46.0), Sense::click());
    let p = ui.painter();
    let fill = if selected { ACCENT_SOFT } else if resp.hovered() { BG_RAISED } else { Color32::TRANSPARENT };
    p.rect_filled(rect, CornerRadius::same(R_CTRL), fill);
    let x = rect.left() + 8.0;
    let right = rect.right() - 8.0;
    let (st, sc) = if live { ("live", GOOD) } else { (s.status.label(), status_color(&s.status)) };
    let sg = p.layout_no_wrap(st.to_lowercase(), egui::FontId::proportional(FS_SMALL), sc);
    p.galley(Pos2::new(right - sg.size().x, rect.top() + 7.0), sg.clone(), sc);
    let ng = p.layout(s.name.clone(), egui::FontId::proportional(13.0), TEXT, right - x - sg.size().x - 8.0);
    p.galley(Pos2::new(x, rect.top() + 6.0), ng, TEXT);
    let sub = format!("{} · {} seeds · {} finds", fmt_unix_utc(s.started_at_unix), fmt_seeds(s.total_raw_seeds), s.finds.len());
    let sub_g = p.layout_no_wrap(sub, egui::FontId::proportional(FS_SMALL), TEXT_FAINT);
    p.galley(Pos2::new(x, rect.bottom() - 7.0 - sub_g.size().y), sub_g, TEXT_FAINT);
    if s.wrs_broken > 0 {
        let wg = p.layout_no_wrap(format!("{} WR", s.wrs_broken), egui::FontId::proportional(FS_SMALL), WARN);
        p.galley(Pos2::new(right - wg.size().x, rect.bottom() - 7.0 - wg.size().y), wg, WARN);
    }
    resp
}

fn render_detail(ui: &mut Ui, state: &mut SessionsState, s: &SearchSession, live: bool) -> Option<SessionsAction> {
    let mut act = None;
    panel().show(ui, |ui| {
        panel_title(ui, &s.name, |ui| {
            if live {
                ui.label(RichText::new("running").color(GOOD));
                return;
            }
            if state.confirm_delete == Some(s.id) {
                if danger_button(ui, "Confirm delete").clicked() {
                    act = Some(SessionsAction::DeleteSession { session_id: s.id });
                    state.confirm_delete = None;
                }
                if ui.button("Cancel").clicked() {
                    state.confirm_delete = None;
                }
            } else {
                if ui.button("Delete").clicked() {
                    state.confirm_delete = Some(s.id);
                }
                if primary_button(ui, "Continue this search", true)
                    .on_hover_text("Load these settings into New search, starting after the seeds already covered")
                    .clicked()
                {
                    act = Some(SessionsAction::ResumeSession { session_id: s.id });
                }
            }
        });

        let c = &s.config;
        let biomes = if c.engine == EngineMode::LavaSea {
            "Lava Sea (4 WR categories)".to_string()
        } else {
            match c.selected_biomes.len() {
                0 => "All 56".to_string(),
                1 => find_biome(&c.selected_biomes[0]).map_or(c.selected_biomes[0].clone(), |b| b.name.to_string()),
                n => format!("{n} biomes"),
            }
        };
        let rows: [(&str, String); 8] = [
            ("Status", s.status.label().to_lowercase()),
            ("Started", fmt_unix_utc(s.started_at_unix)),
            ("Duration", fmt_duration(s.elapsed_secs)),
            ("Seeds", format!("{} · avg {:.2} B/s · peak {:.2} B/s", fmt_seeds(s.total_raw_seeds), s.avg_bps, s.peak_bps)),
            ("Engine", c.engine.label().to_string()),
            ("World", format!("{} · {}", if c.large_biomes { "Large Biomes" } else { "Default" }, c.resolved_scope().short_label())),
            ("Biomes", if c.biome_rules.is_empty() { biomes } else { format!("{biomes} · {} rule(s)", c.biome_rules.len()) }),
            ("Log", if s.log_path.is_empty() { "—".into() } else { s.log_path.clone() }),
        ];
        egui::Grid::new("sess_kv").num_columns(4).spacing([16.0, 4.0]).show(ui, |ui| {
            for (i, (k, v)) in rows.into_iter().enumerate() {
                ui.label(dim(k));
                ui.label(v);
                if i % 2 == 1 {
                    ui.end_row();
                }
            }
        });
        if !s.channel_coverage.is_empty() {
            egui::CollapsingHeader::new(dim("Searched intervals")).id_salt(("ivs", s.id)).show(ui, |ui| {
                for cov in &s.channel_coverage {
                    let ivs: Vec<String> = cov.intervals.iter().take(4).map(|(a, b)| format!("[{}..{})", fmt_seeds(*a), fmt_seeds(*b))).collect();
                    ui.label(mono(format!("{} ({}): {}", cov.channel, fmt_seeds(cov.raw_seeds), if ivs.is_empty() { "—".into() } else { ivs.join(", ") })).color(TEXT_DIM));
                }
            });
        }

        ui.add_space(GAP);
        ui.separator();
        ui.add_space(4.0);
        panel_title(ui, &format!("Finds ({})", s.finds.len()), |ui| {
            ui.add(text_field(&mut state.find_search, 160.0, "Filter by biome or seed…", false));
        });

        let q = state.find_search.trim().to_ascii_lowercase();
        let finds: Vec<_> = s
            .finds
            .iter()
            .filter(|f| q.is_empty() || f.biome_name.to_ascii_lowercase().contains(&q) || f.biome_slug.contains(&q) || f.seed.to_string().contains(&q))
            .collect();
        if finds.is_empty() {
            ui.label(dim(if s.finds.is_empty() { "No verified finds in this session." } else { "No finds match the filter." }));
            return;
        }
        let avail = ui.available_width() - 16.0;
        let seed_w = if avail > 620.0 { 170.0 } else { 0.0 }; // seed column only when it fits
        let name_w = (avail - (90.0 + 80.0 + 130.0) - seed_w).max(140.0);
        let cols = [("BIOME", name_w), ("SIZE", 90.0), ("% REC", 80.0), ("SEED", seed_w), ("", 130.0)];
        table_header(ui, &cols);
        egui::ScrollArea::vertical().id_salt(("finds", s.id)).max_height(360.0).min_scrolled_height(360.0).show(ui, |ui| {
            for (i, f) in finds.into_iter().enumerate() {
                table_row(ui, i, false, |ui| {
                    cell(ui, cols[0].1, |ui| {
                        let sw = slug_swatch(&f.biome_slug);
                        let (r, _) = ui.allocate_exact_size(Vec2::new(12.0, 14.0), Sense::hover());
                        ui.painter().rect_filled(egui::Rect::from_center_size(r.center(), Vec2::new(4.0, 14.0)), CornerRadius::same(1), sw);
                        ui.label(&f.biome_name);
                        if f.is_origin {
                            ui.label(small(" at spawn"));
                        }
                    });
                    cell(ui, cols[1].1, |ui| {
                        ui.label(mono(fmt_metric(&f.biome_slug, f.area)).color(if f.is_wr { WARN } else { TEXT }));
                    });
                    cell(ui, cols[2].1, |ui| {
                        ui.label(mono(format!("{:.1}%", f.pct)).color(if f.is_wr { WARN } else { TEXT_DIM }));
                    });
                    if seed_w > 0.0 {
                        cell(ui, seed_w, |ui| {
                            ui.label(mono(f.seed.to_string()).color(TEXT_DIM));
                        });
                    }
                    cell(ui, cols[4].1, |ui| {
                        if link(ui, "Seed").on_hover_text(format!("Copy seed {}", f.seed)).clicked() {
                            ui.ctx().copy_text(f.seed.to_string());
                        }
                        let tp = fmt_tp(f.x, f.y, f.z);
                        if link(ui, "/tp").on_hover_text(format!("Copy {tp}")).clicked() {
                            ui.ctx().copy_text(tp);
                        }
                        if link(ui, "Map").clicked() {
                            act = Some(SessionsAction::Inspect(InspectRequest {
                                seed: f.seed,
                                x: f.x,
                                z: f.z,
                                y: f.y,
                                large_biomes: f.large_biomes,
                                bounded: !s.config.unbounded,
                            }));
                        }
                    });
                });
            }
        });
    });
    act
}
