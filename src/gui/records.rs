//! World records screen: full 56-biome Overworld WR browser across all 4 spreadsheet categories
//! (Large Biomes, Large Biomes (0,0), Default, Default (0,0)), highlighting every record
//! personally found or beaten by the user with Mycelium.

use std::time::{Duration, Instant};

use eframe::egui::{self, Align, Color32, CornerRadius, FontId, Layout, Rect, RichText, Sense, Stroke, Ui, Vec2};

use crate::biomes::{wr_override_count, BiomeSpec, ALL_BIOMES};
use crate::engine_control::LiveSearchSnapshot;
use crate::gui::history::{RecordedFind, SearchHistory};
use crate::gui::monitor::InspectRequest;
use crate::gui::theme::{
    cell, dim, fmt_metric, link, page_header, panel, primary_button, segmented, slug_swatch,
    stat_strip, table_header, text_field, BG_RAISED, BORDER, FS_SMALL, GAP, GOOD, R_CTRL,
    ROW_H, TEXT, TEXT_DIM, TEXT_FAINT, WARN,
};
use crate::lava_verify::{
    VIDEO_RECORDS, WR_VIDEO_LENGTH, WR_VIDEO_OPEN, WR_VIDEO_SQUARE80, WR_VIDEO_VOLUME,
};
use crate::mc_verify::DIM_OVERWORLD;
use crate::sniper::sniper_profile;
use crate::wr_sync::{get_wr_meta, wr_meta_count};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordsCategory {
    LargeBiomes,
    LargeBiomesOrigin,
    DefaultWorld,
    DefaultWorldOrigin,
    LavaSeas,
}

impl RecordsCategory {
    pub fn large(self) -> bool {
        matches!(self, RecordsCategory::LargeBiomes | RecordsCategory::LargeBiomesOrigin)
    }

    pub fn origin(self) -> bool {
        matches!(self, RecordsCategory::LargeBiomesOrigin | RecordsCategory::DefaultWorldOrigin)
    }

    pub fn is_lava(self) -> bool {
        matches!(self, RecordsCategory::LavaSeas)
    }

    pub fn label(self) -> &'static str {
        match self {
            RecordsCategory::LargeBiomes => "Large Biomes",
            RecordsCategory::LargeBiomesOrigin => "Large Biomes (0, 0)",
            RecordsCategory::DefaultWorld => "Default",
            RecordsCategory::DefaultWorldOrigin => "Default (0, 0)",
            RecordsCategory::LavaSeas => "Lava Seas (Y = -53)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordsFilter {
    All,
    MyWrs,
    FoundByMe,
    Unbeaten,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordsSort {
    WrSize,
    MyPct,
    Name,
}

pub struct RecordsState {
    pub category: RecordsCategory,
    pub filter: RecordsFilter,
    pub sort: RecordsSort,
    pub search: String,
    pub toast: Option<(String, Instant)>,
}

impl Default for RecordsState {
    fn default() -> Self {
        Self {
            category: RecordsCategory::LargeBiomes,
            filter: RecordsFilter::All,
            sort: RecordsSort::WrSize,
            search: String::new(),
            toast: None,
        }
    }
}

impl RecordsState {
    pub fn notify(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }
}

pub enum RecordsAction {
    None,
    OpenWrSync,
    SnipeBiome { slug: String, large: bool, origin: bool },
    HuntLava,
    Inspect(InspectRequest),
}

struct UserBest {
    area: u64,
    seed: i64,
    x: i64,
    z: i64,
    y: i32,
    is_wr: bool,
}

fn best_user_find(
    history: &SearchHistory,
    live_snap: Option<&LiveSearchSnapshot>,
    slug: &str,
    large: bool,
    origin: bool,
) -> Option<UserBest> {
    let mut best: Option<UserBest> = history
        .best_find_for_biome(slug, large, origin)
        .map(|f: &RecordedFind| UserBest {
            area: f.area,
            seed: f.seed,
            x: f.x,
            z: f.z,
            y: f.y,
            is_wr: f.is_wr,
        });

    if let Some(snap) = live_snap {
        if snap.large_biomes == large {
            if let Some(e) = snap.biomes.iter().find(|e| e.slug == slug) {
                let (area, seed, x, z, y, is_wr) = if origin {
                    (e.orig_area, e.orig_seed, 0, 0, e.orig_y, e.orig_is_wr)
                } else {
                    (e.area, e.seed, e.x, e.z, e.y, e.is_wr)
                };
                if area > 0 && best.as_ref().map_or(true, |b| area > b.area) {
                    best = Some(UserBest { area, seed, x, z, y, is_wr });
                }
            }
        }
    }
    best
}

struct RecordRow {
    slug: &'static str,
    name: &'static str,
    record_y: i32,
    is_lava: bool,
    sheet_wr: u64,
    display_wr: u64,
    user_best: Option<UserBest>,
    user_holds_wr: bool,
    pct: f64,
    seed: Option<i64>,
    coords: Option<(i64, i64)>,
    holder: String,
    date: String,
}

pub fn render_records(
    ui: &mut Ui,
    state: &mut RecordsState,
    history: &SearchHistory,
    live_snap: Option<&LiveSearchSnapshot>,
    is_wr_syncing: bool,
) -> RecordsAction {
    let mut action = RecordsAction::None;
    let is_lava = state.category.is_lava();
    let large = state.category.large();
    let origin = state.category.origin();

    let ov_cnt = wr_override_count();
    let meta_cnt = wr_meta_count();
    let subtitle = if is_lava {
        "Overworld underground Lava Sea records (Y = -63..-55) · Volume, Open Lava, Length & ≥80% Square".to_string()
    } else if meta_cnt > 0 {
        format!("Official Minecraft 26.3 Overworld records · {} · synced from spreadsheet", state.category.label())
    } else if ov_cnt > 0 {
        format!("Official Minecraft 26.3 Overworld records · {} · {ov_cnt} synced values", state.category.label())
    } else {
        format!("Official Minecraft 26.3 Overworld records · {} · built-in snapshot (sync to load holders & latest WRs)", state.category.label())
    };

    page_header(ui, "World records", &subtitle, |ui| {
        if let Some((msg, t)) = &state.toast {
            if t.elapsed() < Duration::from_secs(3) {
                ui.label(RichText::new(msg).size(FS_SMALL).color(GOOD));
            }
        }
        let btn_lbl = if is_wr_syncing { "Syncing…" } else { "Update WRs" };
        if primary_button(ui, btn_lbl, !is_wr_syncing)
            .on_hover_text("Sync live from Google Sheets or upload a .xlsx / .csv WR spreadsheet")
            .clicked()
        {
            action = RecordsAction::OpenWrSync;
        }
    });

    let mut all_rows = if is_lava {
        lava_record_rows(history, live_snap)
    } else {
        record_rows(history, live_snap, large, origin)
    };
    render_summary(ui, &all_rows, is_lava);
    ui.add_space(GAP);

    panel().show(ui, |ui| {
        ui.set_width(ui.available_width());

        // Top toolbar: category switcher + filter + sort + search
        ui.horizontal_wrapped(|ui| {
            segmented(
                ui,
                &mut state.category,
                &[
                    (RecordsCategory::LargeBiomes, "Large Biomes", "Full ±30M Large Biomes world records"),
                    (RecordsCategory::LargeBiomesOrigin, "Large (0, 0)", "Large Biomes covering spawn (0, 0)"),
                    (RecordsCategory::DefaultWorld, "Default", "Full ±30M Default world records"),
                    (RecordsCategory::DefaultWorldOrigin, "Default (0, 0)", "Default world covering spawn (0, 0)"),
                    (RecordsCategory::LavaSeas, "Lava Seas", "Underground Overworld Lava Sea records (Y = -53)"),
                ],
            );
            ui.add_space(8.0);
            segmented(
                ui,
                &mut state.filter,
                &[
                    (RecordsFilter::All, "All", "Show all 56 Overworld biomes"),
                    (RecordsFilter::MyWrs, "My WRs", "Only records you personally broke in Mycelium"),
                    (RecordsFilter::FoundByMe, "Found", "Biomes where you have a recorded find"),
                    (RecordsFilter::Unbeaten, "Unbeaten", "Biomes where you have not beaten the WR yet"),
                ],
            );
            ui.add_space(8.0);
            segmented(
                ui,
                &mut state.sort,
                &[
                    (RecordsSort::WrSize, "WR size", "Sort by largest world record"),
                    (RecordsSort::MyPct, "My %", "Sort by your highest % of WR"),
                    (RecordsSort::Name, "Name", "Sort alphabetically"),
                ],
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(text_field(&mut state.search, 190.0, "Filter biome or holder…", false));
            });
        });

        ui.add_space(8.0);

        let q = state.search.trim().to_ascii_lowercase();
        all_rows.retain(|r| {
            let f_ok = match state.filter {
                RecordsFilter::All => true,
                RecordsFilter::MyWrs => r.user_holds_wr,
                RecordsFilter::FoundByMe => r.user_best.is_some(),
                RecordsFilter::Unbeaten => !r.user_holds_wr,
            };
            if !f_ok {
                return false;
            }
            if q.is_empty() {
                return true;
            }
            r.name.to_ascii_lowercase().contains(&q)
                || r.slug.contains(&q)
                || r.holder.to_ascii_lowercase().contains(&q)
                || r.seed.map_or(false, |s| s.to_string().contains(&q))
        });

        match state.sort {
            RecordsSort::WrSize => all_rows.sort_by(|a, b| b.display_wr.cmp(&a.display_wr)),
            RecordsSort::MyPct => all_rows.sort_by(|a, b| {
                b.user_holds_wr
                    .cmp(&a.user_holds_wr)
                    .then_with(|| b.pct.total_cmp(&a.pct))
                    .then_with(|| b.display_wr.cmp(&a.display_wr))
            }),
            RecordsSort::Name => all_rows.sort_by(|a, b| a.name.cmp(b.name)),
        }

        let avail = (ui.available_width() - 16.0).max(600.0);
        let w_rank = 34.0;
        let w_wr = 104.0;
        let w_best = 148.0;
        let w_seed = 174.0;
        let w_coords = if origin { 76.0 } else { 154.0 };
        let w_actions = 96.0;
        let flex = (avail - w_rank - w_wr - w_best - w_seed - w_coords - w_actions).max(260.0);
        let w_biome = (flex * 0.62).clamp(180.0, 290.0);
        let w_holder = (flex - w_biome).max(110.0);

        table_header(
            ui,
            &[
                ("#", w_rank),
                (if is_lava { "Category" } else { "Biome" }, w_biome),
                ("Current WR", w_wr),
                ("Your best", w_best),
                ("WR seed", w_seed),
                ("Coords", w_coords),
                ("Holder", w_holder),
                ("", w_actions),
            ],
        );

        let scroll_h = (ui.available_height() - 8.0).max(220.0);
        egui::ScrollArea::vertical()
            .id_salt("records_table_scroll")
            .max_height(scroll_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if all_rows.is_empty() {
                    ui.add_space(28.0);
                    ui.vertical_centered(|ui| {
                        ui.label(dim("No biomes match this filter."));
                    });
                    return;
                }
                for (idx, r) in all_rows.iter().enumerate() {
                    render_record_row(ui, idx, r, [w_rank, w_biome, w_wr, w_best, w_seed, w_coords, w_holder, w_actions], state, (large, origin), &mut action);
                }
            });
    });

    action
}

/// One row per Overworld biome: the sheet WR, your best (history or live run) and who holds it.
fn record_rows(history: &SearchHistory, live_snap: Option<&LiveSearchSnapshot>, large: bool, origin: bool) -> Vec<RecordRow> {
    let overworld: Vec<&'static BiomeSpec> = ALL_BIOMES
        .iter()
        .filter(|b| b.dim == DIM_OVERWORLD)
        .collect();

    overworld
        .iter()
        .map(|&spec| {
            let sheet_wr = spec.wr_target(large, origin);
            let meta = get_wr_meta(spec.slug, large, origin);
            let user_best = best_user_find(history, live_snap, spec.slug, large, origin);
            let user_holds_wr = user_best
                .as_ref()
                .map_or(false, |u| u.area >= sheet_wr || u.is_wr);
            let display_wr = user_best
                .as_ref()
                .map_or(sheet_wr, |u| u.area.max(sheet_wr));
            let pct = user_best
                .as_ref()
                .map_or(0.0, |u| (u.area as f64) * 100.0 / (sheet_wr.max(1) as f64));

            // Prefer user's own winning seed/coords when they broke the WR with Mycelium;
            // otherwise show synced spreadsheet metadata, falling back to built-in sniper WR seed.
            let (seed, coords, holder, date) = if let Some(u) = user_best.as_ref().filter(|_| user_holds_wr) {
                (
                    Some(u.seed),
                    Some((u.x, u.z)),
                    "You (Mycelium)".to_string(),
                    "found here".to_string(),
                )
            } else if let Some(m) = meta {
                let coords = if origin {
                    Some((0, 0))
                } else {
                    match (m.x, m.z) {
                        (Some(x), Some(z)) => Some((x as i64, z as i64)),
                        _ => None,
                    }
                };
                (m.seed, coords, m.found_by, m.date)
            } else if !origin {
                if let Some(sp) = sniper_profile(spec.slug, large) {
                    (
                        Some(sp.wr_seed),
                        Some((sp.wr_x as i64, sp.wr_z as i64)),
                        String::new(),
                        String::new(),
                    )
                } else {
                    (None, None, String::new(), String::new())
                }
            } else {
                (None, Some((0, 0)), String::new(), String::new())
            };

            RecordRow {
                slug: spec.slug,
                name: spec.name,
                record_y: spec.record_y(large, origin),
                is_lava: false,
                sheet_wr,
                display_wr,
                user_best,
                user_holds_wr,
                pct,
                seed,
                coords,
                holder,
                date,
            }
        })
        .collect()
}

fn lava_record_rows(history: &SearchHistory, live_snap: Option<&LiveSearchSnapshot>) -> Vec<RecordRow> {
    let cats: [(&'static str, &'static str, u64, usize); 4] = [
        ("lava_volume", "Lava Sea · Volume", WR_VIDEO_VOLUME, 0),
        ("lava_open", "Lava Sea · Open Lava", WR_VIDEO_OPEN, 0),
        ("lava_length", "Lava Sea · Length", WR_VIDEO_LENGTH as u64, 1),
        ("lava_square80", "Lava Sea · ≥80% Square", WR_VIDEO_SQUARE80 as u64, 2),
    ];
    cats.into_iter()
        .map(|(slug, name, sheet_wr, ref_idx)| {
            let mut user_best = history.best_lava_find(slug).map(|f| UserBest {
                area: f.area,
                seed: f.seed,
                x: f.x,
                z: f.z,
                y: f.y,
                is_wr: f.is_wr,
            });
            if let Some(snap) = live_snap {
                if let Some(e) = snap.biomes.iter().find(|e| e.slug == slug) {
                    if e.area > 0 && user_best.as_ref().map_or(true, |b| e.area > b.area) {
                        user_best = Some(UserBest {
                            area: e.area,
                            seed: e.seed,
                            x: e.x,
                            z: e.z,
                            y: e.y,
                            is_wr: e.is_wr,
                        });
                    }
                }
            }
            let user_holds_wr = user_best.as_ref().map_or(false, |u| u.area > sheet_wr || u.is_wr);
            let display_wr = user_best.as_ref().map_or(sheet_wr, |u| u.area.max(sheet_wr));
            let pct = user_best.as_ref().map_or(0.0, |u| 100.0 * u.area as f64 / sheet_wr.max(1) as f64);
            let vid = VIDEO_RECORDS.get(ref_idx);
            let (seed, coords, holder, date) = if let Some(u) = user_best.as_ref().filter(|_| user_holds_wr) {
                (Some(u.seed), Some((u.x, u.z)), "You (Mycelium)".to_string(), "found here".to_string())
            } else if let Some(v) = vid {
                (Some(v.seed), Some((v.x as i64, v.z as i64)), "YouTube WR".to_string(), String::new())
            } else {
                (None, None, "YouTube WR".to_string(), String::new())
            };
            RecordRow {
                slug,
                name,
                record_y: -53,
                is_lava: true,
                sheet_wr,
                display_wr,
                user_best,
                user_holds_wr,
                pct,
                seed,
                coords,
                holder,
                date,
            }
        })
        .collect()
}

/// Category summary strip: WRs beaten, biomes found, closest unbeaten, largest WR.
fn render_summary(ui: &mut Ui, all_rows: &[RecordRow], is_lava: bool) {
    let total_biomes = all_rows.len();
    let my_wrs_cnt = all_rows.iter().filter(|r| r.user_holds_wr).count();
    let found_cnt = all_rows.iter().filter(|r| r.user_best.is_some()).count();
    let closest_unbeat = all_rows
        .iter()
        .filter(|r| !r.user_holds_wr && r.user_best.is_some())
        .max_by(|a, b| a.pct.total_cmp(&b.pct));
    let largest = all_rows.iter().max_by_key(|r| r.display_wr);

    stat_strip(
        ui,
        &[
            (
                "Beaten by you",
                format!("{my_wrs_cnt} / {total_biomes}"),
                if my_wrs_cnt > 0 {
                    "world records found with Mycelium".into()
                } else {
                    "none beaten in this category yet".into()
                },
                if my_wrs_cnt > 0 { WARN } else { TEXT },
            ),
            (
                if is_lava { "Categories found" } else { "Biomes found" },
                format!("{found_cnt} / {total_biomes}"),
                if is_lava {
                    "lava sea categories with a recorded best".into()
                } else {
                    "biomes with a personal best recorded".into()
                },
                if found_cnt > 0 { GOOD } else { TEXT },
            ),
            (
                "Closest unbeaten",
                closest_unbeat.map_or_else(|| "—".into(), |r| format!("{:.1}%", r.pct)),
                closest_unbeat.map_or_else(
                    || "run a search to start tracking".into(),
                    |r| format!("{} ({})", r.name, r.user_best.as_ref().map_or_else(String::new, |u| fmt_metric(r.slug, u.area))),
                ),
                TEXT,
            ),
            (
                "Largest WR",
                largest.map_or_else(|| "—".into(), |r| fmt_metric(r.slug, r.display_wr)),
                largest.map_or_else(String::new, |r| r.name.to_string()),
                TEXT,
            ),
        ],
    );
}

/// One table row of the records page (`w` = column widths, `(large, origin)` = category).
fn render_record_row(ui: &mut Ui, idx: usize, r: &RecordRow, w: [f32; 8], state: &mut RecordsState, (large, origin): (bool, bool), action: &mut RecordsAction) {
    let [w_rank, w_biome, w_wr, w_best, w_seed, w_coords, w_holder, w_actions] = w;
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), ROW_H + 2.0), Sense::hover());
    let p = ui.painter();
    let bg = if r.user_holds_wr {
        if resp.hovered() {
            Color32::from_rgba_unmultiplied(234, 179, 8, 34)
        } else {
            Color32::from_rgba_unmultiplied(234, 179, 8, 18)
        }
    } else if resp.hovered() {
        BG_RAISED
    } else if idx % 2 == 1 {
        Color32::from_rgb(19, 22, 27)
    } else {
        Color32::TRANSPARENT
    };
    p.rect_filled(rect, CornerRadius::same(R_CTRL), bg);
    if r.user_holds_wr {
        let bar = Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height()));
        p.rect_filled(bar, CornerRadius::same(1), WARN);
    }

    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect.shrink2(Vec2::new(8.0, 0.0)))
            .layout(Layout::left_to_right(Align::Center)),
    );
    child.spacing_mut().item_spacing.x = 0.0;

    // #
    cell(&mut child, w_rank, |ui| {
        ui.label(RichText::new(format!("{}", idx + 1)).monospace().size(FS_SMALL).color(TEXT_FAINT));
    });

    // Biome + color swatch + YOUR WR pill
    cell(&mut child, w_biome, |ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        let (sw, _) = ui.allocate_exact_size(Vec2::new(4.0, 15.0), Sense::hover());
        ui.painter().rect_filled(sw, CornerRadius::same(1), slug_swatch(r.slug));
        let name_txt = RichText::new(r.name).color(if r.user_holds_wr { Color32::WHITE } else { TEXT });
        ui.label(if r.user_holds_wr { name_txt.strong() } else { name_txt });
        if r.user_holds_wr {
            let badge = ui.painter().layout_no_wrap(
                "YOUR WR".to_string(),
                FontId::proportional(9.5),
                Color32::from_rgb(20, 16, 6),
            );
            let (br, _) = ui.allocate_exact_size(badge.size() + Vec2::new(10.0, 4.0), Sense::hover());
            ui.painter().rect_filled(br, CornerRadius::same(3), WARN);
            ui.painter().galley(br.center() - badge.size() * 0.5, badge, Color32::from_rgb(20, 16, 6));
        }
    });

    // Current WR
    cell(&mut child, w_wr, |ui| {
        let tip = if r.is_lava {
            if r.user_holds_wr && r.display_wr > r.sheet_wr {
                format!("Your WR: {}\nPrevious YouTube WR: {}", r.display_wr, r.sheet_wr)
            } else {
                format!("YouTube WR: {}", r.display_wr)
            }
        } else if r.user_holds_wr && r.display_wr > r.sheet_wr {
            format!(
                "Your WR: {} blocks² ({} cells)\nPrevious spreadsheet WR: {} blocks²",
                r.display_wr,
                r.display_wr / 16,
                r.sheet_wr
            )
        } else {
            format!("{} blocks² ({} 1:4 cells)", r.display_wr, r.display_wr / 16)
        };
        ui.label(
            RichText::new(fmt_metric(r.slug, r.display_wr))
                .monospace()
                .color(if r.user_holds_wr { WARN } else { TEXT })
                .strong(),
        )
        .on_hover_text(tip);
    });

    // Your best
    cell(&mut child, w_best, |ui| {
        if let Some(u) = &r.user_best {
            let col = if r.user_holds_wr {
                WARN
            } else if r.pct >= 85.0 {
                GOOD
            } else {
                TEXT_DIM
            };
            ui.label(
                RichText::new(format!("{} ({:.1}%)", fmt_metric(r.slug, u.area), r.pct))
                    .monospace()
                    .size(FS_SMALL)
                    .color(col),
            )
            .on_hover_text(format!("Your best seed: {} at ({}, {})", u.seed, u.x, u.z));
        } else {
            ui.label(RichText::new("—").color(TEXT_FAINT));
        }
    });

    // WR seed (click to copy)
    cell(&mut child, w_seed, |ui| {
        if let Some(seed) = r.seed {
            let s = seed.to_string();
            let resp = ui
                .add(
                    egui::Button::new(
                        RichText::new(&s)
                            .monospace()
                            .size(FS_SMALL)
                            .color(if r.user_holds_wr { WARN } else { TEXT_DIM }),
                    )
                    .frame(false),
                )
                .on_hover_text("Click to copy seed");
            if resp.clicked() {
                ui.ctx().copy_text(s.clone());
                state.notify(format!("Copied {} seed: {s}", r.name));
            }
        } else {
            ui.label(RichText::new("—").color(TEXT_FAINT));
        }
    });

    // Coords
    cell(&mut child, w_coords, |ui| {
        if let Some((x, z)) = r.coords {
            let txt = if x == 0 && z == 0 {
                "(0, 0)".to_string()
            } else {
                format!("{x}, {z}")
            };
            ui.label(RichText::new(txt).monospace().size(FS_SMALL).color(TEXT_DIM));
        } else {
            ui.label(RichText::new("—").color(TEXT_FAINT));
        }
    });

    // Holder / date
    cell(&mut child, w_holder, |ui| {
        if !r.holder.is_empty() {
            let txt = if r.date.is_empty() || r.user_holds_wr {
                r.holder.clone()
            } else {
                format!("{} · {}", r.holder, r.date)
            };
            ui.label(
                RichText::new(txt)
                    .size(FS_SMALL)
                    .color(if r.user_holds_wr { WARN } else { TEXT_DIM }),
            );
        } else {
            ui.label(RichText::new("—").color(TEXT_FAINT));
        }
    });

    // Actions: Snipe/Hunt + Map
    cell(&mut child, w_actions, |ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        if r.is_lava {
            if link(ui, "Hunt")
                .on_hover_text("Open Lava Sea hunter in New search")
                .clicked()
            {
                *action = RecordsAction::HuntLava;
            }
        } else if link(ui, "Snipe")
            .on_hover_text(format!("Load {} sniper preset in New search", r.name))
            .clicked()
        {
            *action = RecordsAction::SnipeBiome {
                slug: r.slug.to_string(),
                large,
                origin,
            };
        }
        if let (Some(seed), Some((x, z))) = (r.seed, r.coords) {
            if link(ui, "Map")
                .on_hover_text("Inspect this WR seed in Seed map")
                .clicked()
            {
                let y = if r.user_holds_wr {
                    r.user_best.as_ref().map_or(r.record_y, |u| u.y)
                } else {
                    r.record_y
                };
                *action = RecordsAction::Inspect(InspectRequest {
                    seed,
                    x,
                    z,
                    y,
                    large_biomes: if r.is_lava { false } else { large },
                    bounded: true,
                });
            }
        }
    });

    // Hairline divider
    let y = rect.bottom();
    ui.painter().hline(rect.x_range(), y, Stroke::new(0.5_f32, BORDER.gamma_multiply(0.5)));
}
