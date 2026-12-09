//! Seed map screen: 2D biome preview around any coordinate plus exact flood-fill measurement.

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use eframe::egui::{self, Color32, ColorImage, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, TextureOptions, Ui, Vec2};

use crate::biomes::find_biome_by_id;
use crate::gui::monitor::InspectRequest;
use crate::gui::theme::{
    text_field,
    biome_color, dim, fmt_area, link, mono, page_header, panel, panel_title, parse_seed_u64,
    primary_button, segmented, slug_swatch, small, BAD, BG_INPUT, BORDER, CTRL_H, GAP, TEXT,
    TEXT_DIM, WARN,
};
use crate::lava_verify::{
    measure_exact as measure_lava_exact, LavaExactResult, WR_VIDEO_LENGTH, WR_VIDEO_OPEN,
    WR_VIDEO_SQUARE80, WR_VIDEO_VOLUME,
};
use crate::mc_verify::{
    biome_at_quart, biome_grid_quart, init_mc_lut, measure_exact, ExactBiomeHit, DIM_OVERWORLD,
};

const MAP_RES: usize = 220;

struct MapResult {
    seed: u64,
    center_x: i64,
    center_z: i64,
    y: i32,
    large: bool,
    blocks_per_px: i32,
    biome_ids: Vec<i32>,
    image: ColorImage,
    render_ms: f64,
}

struct ExactResult {
    biome_name: String,
    biome_id: i32,
    hit: Option<ExactBiomeHit>,
    wr_target: u64,
    large: bool,
    bounded: bool,
    elapsed_secs: f64,
}

struct LavaInspectResult {
    res: Option<LavaExactResult>,
    elapsed_secs: f64,
}

pub struct InspectorState {
    pub seed_text: String,
    pub x_text: String,
    pub z_text: String,
    pub y_text: String,
    pub large_biomes: bool,
    pub bounded: bool,
    pub blocks_per_px: i32,

    map_pending: Arc<Mutex<Option<MapResult>>>,
    map_busy: Arc<std::sync::atomic::AtomicBool>,
    map_gen: Arc<std::sync::atomic::AtomicU64>,
    exact_pending: Arc<Mutex<Option<ExactResult>>>,
    exact_busy: Arc<std::sync::atomic::AtomicBool>,
    lava_pending: Arc<Mutex<Option<LavaInspectResult>>>,
    lava_busy: Arc<std::sync::atomic::AtomicBool>,

    texture: Option<TextureHandle>,
    last_map: Option<(u64, i64, i64, i32, bool, i32, Vec<i32>, f64)>,
    /// Biomes on the current map, most common first: (id, pixel count).
    legend: Vec<(i32, usize)>,
    last_exact: Option<ExactResult>,
    last_lava: Option<LavaInspectResult>,
    error_msg: Option<String>,
}

impl Default for InspectorState {
    fn default() -> Self {
        Self {
            seed_text: "8939618315013941613".to_string(),
            x_text: "12581663".to_string(),
            z_text: "12582241".to_string(),
            y_text: "256".to_string(),
            large_biomes: false,
            bounded: true,
            blocks_per_px: 32,
            map_pending: Arc::new(Mutex::new(None)),
            map_busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            map_gen: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            exact_pending: Arc::new(Mutex::new(None)),
            exact_busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            lava_pending: Arc::new(Mutex::new(None)),
            lava_busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            texture: None,
            last_map: None,
            legend: Vec::new(),
            last_exact: None,
            last_lava: None,
            error_msg: None,
        }
    }
}

impl InspectorState {
    pub fn load_request(&mut self, req: InspectRequest, ctx: &egui::Context) {
        self.seed_text = req.seed.to_string();
        self.x_text = req.x.to_string();
        self.z_text = req.z.to_string();
        self.y_text = req.y.to_string();
        self.large_biomes = req.large_biomes;
        self.bounded = req.bounded;
        self.blocks_per_px = if req.y <= -48 {
            16
        } else if req.large_biomes {
            128
        } else {
            32
        };
        self.last_exact = None;
        self.last_lava = None;
        self.error_msg = None;
        self.trigger_map_render(ctx);
        if req.y <= -48 {
            self.trigger_lava_measure(ctx);
        }
    }

    pub fn is_busy(&self) -> bool {
        self.map_busy.load(std::sync::atomic::Ordering::Relaxed)
            || self.exact_busy.load(std::sync::atomic::Ordering::Relaxed)
            || self.lava_busy.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn parsed_inputs(&self) -> Result<(u64, i64, i64, i32), String> {
        let seed = parse_seed_u64(&self.seed_text).ok_or_else(|| "Invalid 64-bit seed".to_string())?;
        let x = self
            .x_text
            .trim()
            .parse::<i64>()
            .map_err(|_| "Invalid X coordinate".to_string())?;
        let z = self
            .z_text
            .trim()
            .parse::<i64>()
            .map_err(|_| "Invalid Z coordinate".to_string())?;
        let y = self
            .y_text
            .trim()
            .parse::<i32>()
            .map_err(|_| "Invalid Y coordinate".to_string())?;
        Ok((seed, x, z, y))
    }

    pub fn trigger_map_render(&mut self, ctx: &egui::Context) {
        let (seed, cx, cz, y) = match self.parsed_inputs() {
            Ok(v) => v,
            Err(e) => {
                self.error_msg = Some(e);
                return;
            }
        };
        self.error_msg = None;
        let large = self.large_biomes;
        let bpp = self.blocks_per_px.max(4) & !3; // multiple of 4 keeps quart steps exact
        let pending = Arc::clone(&self.map_pending);
        let busy = Arc::clone(&self.map_busy);
        let gen = Arc::clone(&self.map_gen);
        let my_gen = gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let ctx_clone = ctx.clone();

        busy.store(true, std::sync::atomic::Ordering::SeqCst);
        thread::spawn(move || {
            init_mc_lut();
            let t0 = Instant::now();
            let half = (MAP_RES as i64) / 2;
            let qy = y >> 2;
            let mut ids = vec![0i32; MAP_RES * MAP_RES];
            // One generator seed per thread; zoom is a multiple of 4 blocks, so quart steps are exact.
            let step = bpp / 4;
            let qx0 = ((cx - half * bpp as i64) >> 2) as i32;
            let qz0 = ((cz - half * bpp as i64) >> 2) as i32;
            let threads = thread::available_parallelism().map_or(4, |n| n.get());
            let rows_per = MAP_RES.div_ceil(threads);
            thread::scope(|sc| {
                for (ci, chunk) in ids.chunks_mut(MAP_RES * rows_per).enumerate() {
                    let qz = qz0 + (ci * rows_per) as i32 * step;
                    sc.spawn(move || biome_grid_quart(seed, large, DIM_OVERWORLD, qx0, qz, qy, step, MAP_RES, chunk));
                }
            });

            // Convert biome IDs to crisp pixels with subtle edge outlining
            let mut pixels = Vec::with_capacity(MAP_RES * MAP_RES);
            for py in 0..MAP_RES {
                for px in 0..MAP_RES {
                    let id = ids[py * MAP_RES + px];
                    let mut c = biome_color(id);
                    let is_edge = (px + 1 < MAP_RES && ids[py * MAP_RES + px + 1] != id)
                        || (py + 1 < MAP_RES && ids[(py + 1) * MAP_RES + px] != id);
                    if is_edge {
                        c = Color32::from_rgb(
                            (c.r() as u16 * 68 / 100) as u8,
                            (c.g() as u16 * 68 / 100) as u8,
                            (c.b() as u16 * 68 / 100) as u8,
                        );
                    }
                    pixels.push(c);
                }
            }

            let image = ColorImage {
                size: [MAP_RES, MAP_RES],
                pixels,
            };
            let res = MapResult {
                seed,
                center_x: cx,
                center_z: cz,
                y,
                large,
                blocks_per_px: bpp,
                biome_ids: ids,
                image,
                render_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
            if gen.load(std::sync::atomic::Ordering::SeqCst) != my_gen {
                return; // superseded by a newer render
            }
            if let Ok(mut g) = pending.lock() {
                *g = Some(res);
            }
            busy.store(false, std::sync::atomic::Ordering::SeqCst);
            ctx_clone.request_repaint();
        });
    }

    pub fn trigger_exact_measure(&mut self, ctx: &egui::Context) {
        let (seed, cx, cz, y) = match self.parsed_inputs() {
            Ok(v) => v,
            Err(e) => {
                self.error_msg = Some(e);
                return;
            }
        };
        if self.exact_busy.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        self.error_msg = None;
        let large = self.large_biomes;
        let bounded = self.bounded;
        let pending = Arc::clone(&self.exact_pending);
        let busy = Arc::clone(&self.exact_busy);
        let ctx_clone = ctx.clone();

        busy.store(true, std::sync::atomic::Ordering::SeqCst);
        thread::spawn(move || {
            init_mc_lut();
            let t0 = Instant::now();
            let bid = biome_at_quart(seed, large, DIM_OVERWORLD, (cx >> 2) as i32, y >> 2, (cz >> 2) as i32);
            let spec = find_biome_by_id(bid);
            let biome_name = spec.map_or("Unknown Biome", |b| b.name).to_string();
            let is_origin = cx == 0 && cz == 0;
            let wr_target = spec.map_or(0, |b| b.wr_target(large, is_origin));
            let max_cells = if large { 250_000_000 } else { 30_000_000 };
            let hit = measure_exact(
                seed,
                large,
                DIM_OVERWORLD,
                bid,
                y,
                cx as i32,
                cz as i32,
                max_cells,
                bounded,
                None,
            );
            let res = ExactResult {
                biome_name,
                biome_id: bid,
                hit,
                wr_target,
                large,
                bounded,
                elapsed_secs: t0.elapsed().as_secs_f64(),
            };
            if let Ok(mut g) = pending.lock() {
                *g = Some(res);
            }
            busy.store(false, std::sync::atomic::Ordering::SeqCst);
            ctx_clone.request_repaint();
        });
    }

    pub fn trigger_lava_measure(&mut self, ctx: &egui::Context) {
        let (seed, cx, cz, _) = match self.parsed_inputs() {
            Ok(v) => v,
            Err(e) => {
                self.error_msg = Some(e);
                return;
            }
        };
        if self.lava_busy.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        self.error_msg = None;
        let pending = Arc::clone(&self.lava_pending);
        let busy = Arc::clone(&self.lava_busy);
        let ctx_clone = ctx.clone();

        busy.store(true, std::sync::atomic::Ordering::SeqCst);
        thread::spawn(move || {
            let t0 = Instant::now();
            let res = measure_lava_exact(seed, cx as i32, cz as i32, 768);
            let out = LavaInspectResult {
                res,
                elapsed_secs: t0.elapsed().as_secs_f64(),
            };
            if let Ok(mut g) = pending.lock() {
                *g = Some(out);
            }
            busy.store(false, std::sync::atomic::Ordering::SeqCst);
            ctx_clone.request_repaint();
        });
    }

    fn poll_async(&mut self, ctx: &egui::Context) {
        if let Ok(mut g) = self.map_pending.lock() {
            if let Some(res) = g.take() {
                let mut counts = std::collections::HashMap::new();
                for &id in &res.biome_ids {
                    *counts.entry(id).or_insert(0usize) += 1;
                }
                self.legend = counts.into_iter().collect();
                self.legend.sort_by(|a, b| b.1.cmp(&a.1));
                let tex = ctx.load_texture("biome_minimap", res.image, TextureOptions::NEAREST);
                self.texture = Some(tex);
                self.last_map = Some((
                    res.seed,
                    res.center_x,
                    res.center_z,
                    res.y,
                    res.large,
                    res.blocks_per_px,
                    res.biome_ids,
                    res.render_ms,
                ));
            }
        }
        if let Ok(mut g) = self.exact_pending.lock() {
            if let Some(res) = g.take() {
                self.last_exact = Some(res);
            }
        }
        if let Ok(mut g) = self.lava_pending.lock() {
            if let Some(res) = g.take() {
                self.last_lava = Some(res);
            }
        }
    }
}

pub fn render_inspector(ui: &mut Ui, state: &mut InspectorState) {
    let ctx = ui.ctx().clone();
    state.poll_async(&ctx);
    let map_busy = state.map_busy.load(std::sync::atomic::Ordering::Relaxed);
    let exact_busy = state.exact_busy.load(std::sync::atomic::Ordering::Relaxed);
    let lava_busy = state.lava_busy.load(std::sync::atomic::Ordering::Relaxed);
    if state.texture.is_none() && !map_busy && state.error_msg.is_none() {
        state.trigger_map_render(&ctx);
    }

    page_header(ui, "Seed map", "Preview biomes around any coordinate, then measure exact biome area or underground Lava Sea 3D volume.", |_| {});

    let left_w = (ui.available_width() * 0.34).clamp(340.0, 420.0);
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(Vec2::new(left_w, 0.0), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                ui.set_width(left_w);
                panel().show(ui, |ui| render_location(ui, state, &ctx, map_busy, exact_busy, lava_busy));
            });
            ui.add_space(GAP);
            ui.vertical(|ui| panel().show(ui, |ui| render_map(ui, state, &ctx, map_busy)));
        });
    });
}

fn render_location(ui: &mut Ui, state: &mut InspectorState, ctx: &egui::Context, map_busy: bool, exact_busy: bool, lava_busy: bool) {
    panel_title(ui, "Location", |_| {});
    let mut rerender = false;
    let field = |ui: &mut Ui, t: &mut String, w: f32| {
        let r = ui.add(text_field(t, w, "", true));
        r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
    };
    egui::Grid::new("insp_form").num_columns(2).spacing([12.0, 6.0]).min_row_height(CTRL_H).show(ui, |ui| {
        ui.label(dim("Seed"));
        rerender |= field(ui, &mut state.seed_text, 230.0);
        ui.end_row();
        ui.label(dim("X  /  Z"));
        ui.horizontal(|ui| {
            rerender |= field(ui, &mut state.x_text, 111.0);
            rerender |= field(ui, &mut state.z_text, 111.0);
        });
        ui.end_row();
        ui.label(dim("Y"));
        ui.horizontal(|ui| {
            rerender |= field(ui, &mut state.y_text, 60.0);
            ui.spacing_mut().item_spacing.x = 12.0;
            for (lbl, y) in [("surface", "256"), ("caves", "0"), ("lava", "-53"), ("deep", "-64")] {
                if link(ui, lbl).on_hover_text(format!("Y = {y}")).clicked() {
                    state.y_text = y.to_string();
                    rerender = true;
                }
            }
        });
        ui.end_row();
        ui.label(dim("World type"));
        rerender |= segmented(ui, &mut state.large_biomes, &[(false, "Default", ""), (true, "Large Biomes", "")]);
        ui.end_row();
        ui.label(dim("Zoom"));
        rerender |= segmented(
            ui,
            &mut state.blocks_per_px,
            &[(16, "16", "blocks per pixel"), (32, "32", "blocks per pixel"), (64, "64", "blocks per pixel"), (128, "128", "blocks per pixel"), (256, "256", "blocks per pixel")],
        );
        ui.end_row();
        ui.label("");
        ui.checkbox(&mut state.bounded, "Stop measuring at the ±30M border");
        ui.end_row();
    });
    if rerender {
        state.trigger_map_render(ctx);
    }

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        let lbl = if exact_busy { "Measuring…" } else { "Measure biome" };
        if primary_button(ui, lbl, !exact_busy)
            .on_hover_text("Exact 1:4 flood-fill of the biome at X / Z (can take a few seconds)")
            .clicked()
        {
            state.trigger_exact_measure(ctx);
        }
        let lava_lbl = if lava_busy { "Measuring lava…" } else { "Measure lava sea" };
        if ui
            .add_enabled(!lava_busy, egui::Button::new(lava_lbl))
            .on_hover_text("Exact vanilla 1.18–26.3 3D flood-fill of the underground Lava Sea (Y = -63..-55) near X / Z")
            .clicked()
        {
            state.trigger_lava_measure(ctx);
        }
        if ui.add_enabled(!map_busy, egui::Button::new(if map_busy { "Rendering…" } else { "Refresh map" })).clicked() {
            state.trigger_map_render(ctx);
        }
    });
    if let Some(err) = &state.error_msg {
        ui.label(RichText::new(err).color(BAD));
    }

    if let Some(lres) = &state.last_lava {
        ui.add_space(GAP);
        ui.separator();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::new(4.0, 16.0), Sense::hover());
            ui.painter().rect_filled(r, CornerRadius::same(1), slug_swatch("lava_volume"));
            ui.label(RichText::new("Lava Sea (exact 3D)").size(15.0).strong());
        });
        if let Some(l) = &lres.res {
            let any_wr = l.volume > WR_VIDEO_VOLUME
                || l.open_lava > WR_VIDEO_OPEN
                || l.diameter > WR_VIDEO_LENGTH
                || l.square80 > WR_VIDEO_SQUARE80;
            ui.label(
                RichText::new(format!("{} blocks", l.volume))
                    .font(egui::FontId::monospace(20.0))
                    .color(if any_wr { WARN } else { TEXT }),
            );
            egui::Grid::new("lava_exact_kv").num_columns(2).spacing([16.0, 3.0]).show(ui, |ui| {
                for (k, v, wr) in [
                    ("Volume", format!("{} ({:.1}% WR)", l.volume, 100.0 * l.volume as f64 / WR_VIDEO_VOLUME as f64), l.volume > WR_VIDEO_VOLUME),
                    ("Open lava", format!("{} ({:.1}% WR)", l.open_lava, 100.0 * l.open_lava as f64 / WR_VIDEO_OPEN as f64), l.open_lava > WR_VIDEO_OPEN),
                    ("Length", format!("{:.1}b ({:.1}% WR)", l.diameter, 100.0 * l.diameter / WR_VIDEO_LENGTH), l.diameter > WR_VIDEO_LENGTH),
                    ("≥80% Square", format!("{}×{} ({:.1}% WR)", l.square80, l.square80, 100.0 * l.square80 as f64 / WR_VIDEO_SQUARE80 as f64), l.square80 > WR_VIDEO_SQUARE80),
                    ("Surface Y=-55", format!("{} · bbox {}×{}", l.surf_m55, l.bbox_w, l.bbox_h), false),
                    ("Took", format!("{:.2}s{}", lres.elapsed_secs, if l.clipped != 0 { " (clipped)" } else { "" }), false),
                ] {
                    ui.label(dim(k));
                    ui.label(mono(v).color(if wr { WARN } else { TEXT_DIM }));
                    ui.end_row();
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Copy seed").clicked() {
                    ui.ctx().copy_text(l.seed.to_string());
                }
                if ui.button("Copy /tp (-53)").clicked() {
                    ui.ctx().copy_text(format!("/tp @s {} -53 {}", l.best_x, l.best_z));
                }
            });
        } else {
            ui.label(dim(format!("No underground lava sea found near X / Z ({:.2}s).", lres.elapsed_secs)));
        }
    }

    let Some(res) = &state.last_exact else { return };
    ui.add_space(GAP);
    ui.separator();
    ui.add_space(4.0);
    let is_wr = res.hit.as_ref().map_or(false, |h| res.wr_target > 0 && h.area_blocks > res.wr_target);
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::new(4.0, 16.0), Sense::hover());
        ui.painter().rect_filled(r, CornerRadius::same(1), biome_color(res.biome_id));
        ui.label(RichText::new(&res.biome_name).size(15.0).strong());
        if is_wr {
            ui.label(RichText::new("beats the world record").color(WARN));
        }
    });
    let Some(hit) = &res.hit else {
        ui.label(dim("No region of that biome could be measured here."));
        return;
    };
    let pct = if res.wr_target > 0 { 100.0 * hit.area_blocks as f64 / res.wr_target as f64 } else { 0.0 };
    ui.label(RichText::new(format!("{} blocks²", fmt_area(hit.area_blocks))).font(egui::FontId::monospace(20.0)).color(if is_wr { WARN } else { TEXT }));
    egui::Grid::new("exact_kv").num_columns(2).spacing([16.0, 3.0]).show(ui, |ui| {
        for (k, v) in [
            ("% of record", format!("{pct:.2}%  (record {})", fmt_area(res.wr_target))),
            ("Exact area", format!("{} blocks² · {} cells", hit.area_blocks, hit.area_blocks / 16)),
            ("Bounding box", format!("{} × {} blocks", hit.width_blocks, hit.height_blocks)),
            ("Mode", format!("{} · {}", if res.large { "Large Biomes" } else { "Default" }, if res.bounded { "±30M" } else { "unbounded" })),
            ("Took", format!("{:.2}s", res.elapsed_secs)),
        ] {
            ui.label(dim(k));
            ui.label(mono(v).color(TEXT_DIM));
            ui.end_row();
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Copy seed").clicked() {
            ui.ctx().copy_text((hit.seed as i64).to_string());
        }
        if ui.button("Copy /tp").clicked() {
            ui.ctx().copy_text(format!("/tp @s {} ~ {}", hit.block_x, hit.block_z));
        }
    });
}

fn render_map(ui: &mut Ui, state: &mut InspectorState, ctx: &egui::Context, map_busy: bool) {
    let info = state.last_map.as_ref().map(|(_, cx, cz, y, lb, bpp, _, ms)| {
        let span = (*bpp as i64) * MAP_RES as i64;
        format!("({cx}, {cz}) · Y {y} · {} · {span}×{span} blocks · {ms:.0} ms", if *lb { "Large Biomes" } else { "Default" })
    });
    panel_title(ui, "Map", |ui| {
        if map_busy {
            ui.label(small("rendering…"));
        } else if let Some(i) = &info {
            ui.label(small(i));
        }
    });

    let fit_h = ui.clip_rect().bottom() - ui.cursor().top() - 32.0;
    let side = (ui.available_width() - 190.0).min(fit_h).max(280.0);
    let mut resp = None;
    ui.horizontal_top(|ui| {
        let (rect, r) = ui.allocate_exact_size(Vec2::splat(side), Sense::click());
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(4), BG_INPUT);
        if let Some(tex) = &state.texture {
            p.image(tex.id(), rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            let c = rect.center();
            for s in [Stroke::new(3.0_f32, Color32::BLACK), Stroke::new(1.5_f32, Color32::WHITE)] {
                p.hline((c.x - 9.0)..=(c.x + 9.0), c.y, s);
                p.vline(c.x, (c.y - 9.0)..=(c.y + 9.0), s);
            }
        }
        p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, BORDER), egui::StrokeKind::Inside);
        resp = Some((rect, r));

        ui.add_space(8.0);
        ui.vertical(|ui| {
            let total = (MAP_RES * MAP_RES) as f32;
            for &(id, n) in state.legend.iter().take(((side - 8.0) / 20.0) as usize) {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(10.0, 14.0), Sense::hover());
                    ui.painter().rect_filled(r, CornerRadius::same(2), biome_color(id));
                    ui.label(RichText::new(find_biome_by_id(id).map_or("Unknown", |b| b.name)).color(TEXT_DIM));
                    ui.label(small(format!("{:.0}%", 100.0 * n as f32 / total)));
                });
            }
        });
    });
    let (rect, resp) = resp.unwrap();

    let mut readout = "Hover to identify a biome · click to recenter".to_string();
    let mut recenter = None;
    if let (Some((_, cx, cz, _, _, bpp, ids, _)), Some(hp)) = (&state.last_map, resp.hover_pos()) {
        let px = (((hp.x - rect.left()) / rect.width()).clamp(0.0, 0.9999) * MAP_RES as f32) as usize;
        let py = (((hp.y - rect.top()) / rect.height()).clamp(0.0, 0.9999) * MAP_RES as f32) as usize;
        let half = MAP_RES as i64 / 2;
        let wx = cx + (px as i64 - half) * *bpp as i64;
        let wz = cz + (py as i64 - half) * *bpp as i64;
        let bid = ids[py * MAP_RES + px];
        readout = format!("({wx}, {wz}) · {}", find_biome_by_id(bid).map_or("Unknown", |b| b.name));
        if resp.clicked() {
            recenter = Some((wx, wz));
        }
    }
    ui.add_space(4.0);
    ui.label(mono(readout).color(TEXT_DIM));
    if let Some((x, z)) = recenter {
        state.x_text = x.to_string();
        state.z_text = z.to_string();
        state.last_exact = None;
        state.trigger_map_render(ctx);
    }
}
