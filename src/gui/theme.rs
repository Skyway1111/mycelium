//! Design tokens (color, radius, type scale) and the handful of shared widgets every screen uses.

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame,
    Layout, Margin, Rect, Response, RichText, Sense, Stroke, TextStyle, Ui, Vec2,
};

// Surfaces
pub const BG_APP: Color32 = Color32::from_rgb(15, 17, 21);
pub const BG_PANEL: Color32 = Color32::from_rgb(22, 25, 31);
pub const BG_RAISED: Color32 = Color32::from_rgb(30, 34, 42);
pub const BG_INPUT: Color32 = Color32::from_rgb(12, 14, 17);
pub const BORDER: Color32 = Color32::from_rgb(46, 52, 63);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(62, 69, 82);

// Text
pub const TEXT: Color32 = Color32::from_rgb(228, 231, 236);
pub const TEXT_DIM: Color32 = Color32::from_rgb(158, 165, 177);
pub const TEXT_FAINT: Color32 = Color32::from_rgb(106, 113, 126);

// One accent + status colors. WARN doubles as "world record" gold.
pub const ACCENT: Color32 = Color32::from_rgb(77, 156, 255);
pub const ACCENT_SOFT: Color32 = Color32::from_rgb(28, 52, 86);
pub const GOOD: Color32 = Color32::from_rgb(70, 190, 125);
pub const WARN: Color32 = Color32::from_rgb(232, 172, 62);
pub const BAD: Color32 = Color32::from_rgb(232, 88, 88);

// Geometry
pub const R_CTRL: u8 = 4;
pub const R_PANEL: u8 = 6;
pub const GAP: f32 = 12.0;
pub const CTRL_H: f32 = 26.0;
pub const ROW_H: f32 = 28.0;

// Type scale
pub const FS_SMALL: f32 = 11.0;
pub const FS_BODY: f32 = 13.0;
pub const FS_TITLE: f32 = 15.0;
pub const FS_PAGE: f32 = 20.0;

pub fn install_theme(ctx: &egui::Context) {
    load_system_fonts(ctx);

    let mut v = egui::Visuals::dark();
    v.override_text_color = Some(TEXT);
    v.panel_fill = BG_APP;
    v.window_fill = BG_PANEL;
    v.extreme_bg_color = BG_INPUT;
    v.faint_bg_color = BG_RAISED;
    v.code_bg_color = BG_INPUT;
    v.window_stroke = Stroke::new(1.0_f32, BORDER);
    v.window_corner_radius = CornerRadius::same(R_PANEL);
    v.menu_corner_radius = CornerRadius::same(R_PANEL);
    v.window_shadow = egui::epaint::Shadow { offset: [0, 6], blur: 24, spread: 0, color: Color32::from_black_alpha(140) };
    v.popup_shadow = egui::epaint::Shadow::NONE;
    v.selection.bg_fill = ACCENT_SOFT;
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.hyperlink_color = ACCENT;

    let r = CornerRadius::same(R_CTRL);
    let w = &mut v.widgets;
    for (st, fill, stroke, fg) in [
        (&mut w.noninteractive, BG_PANEL, BORDER, TEXT),
        (&mut w.inactive, BG_RAISED, BORDER, TEXT),
        (&mut w.hovered, Color32::from_rgb(38, 43, 53), BORDER_STRONG, TEXT),
        (&mut w.active, ACCENT_SOFT, ACCENT, TEXT),
        (&mut w.open, BG_RAISED, BORDER_STRONG, TEXT),
    ] {
        st.bg_fill = fill;
        st.weak_bg_fill = fill;
        st.bg_stroke = Stroke::new(1.0_f32, stroke);
        st.fg_stroke = Stroke::new(1.0_f32, fg);
        st.corner_radius = r;
        st.expansion = 0.0;
    }
    ctx.set_visuals(v);

    let mut s = (*ctx.style()).clone();
    s.text_styles = [
        (TextStyle::Small, FontId::proportional(FS_SMALL)),
        (TextStyle::Body, FontId::proportional(FS_BODY)),
        (TextStyle::Button, FontId::proportional(FS_BODY)),
        (TextStyle::Heading, FontId::proportional(FS_TITLE)),
        (TextStyle::Monospace, FontId::monospace(12.5)),
    ]
    .into();
    s.spacing.item_spacing = Vec2::new(8.0, 6.0);
    s.spacing.button_padding = Vec2::new(10.0, 3.0);
    s.spacing.interact_size = Vec2::new(24.0, CTRL_H);
    s.spacing.window_margin = Margin::same(12);
    s.spacing.combo_width = 200.0;
    s.spacing.scroll.bar_width = 8.0;
    s.spacing.scroll.floating = true;
    s.interaction.tooltip_delay = 0.3;
    ctx.set_style(s);
}

fn load_system_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let mut add = |key: &str, family: FontFamily, candidates: &[&str]| {
        if let Some(bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) {
            fonts.font_data.insert(key.to_owned(), FontData::from_owned(bytes).into());
            fonts.families.entry(family).or_default().insert(0, key.to_owned());
        }
    };
    add(
        "sans",
        FontFamily::Proportional,
        &[
            "/usr/share/fonts/rsms-inter-fonts/Inter-Regular.ttf",
            "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
        ],
    );
    add(
        "mono",
        FontFamily::Monospace,
        &[
            "/usr/share/fonts/jetbrains-mono-fonts/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
            "/usr/share/fonts/google-noto/NotoSansMono-Regular.ttf",
            "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
        ],
    );
    ctx.set_fonts(fonts);
}

// ==================== TEXT ====================

pub fn small(t: impl Into<String>) -> RichText {
    RichText::new(t).size(FS_SMALL).color(TEXT_FAINT)
}

pub fn dim(t: impl Into<String>) -> RichText {
    RichText::new(t).size(FS_BODY).color(TEXT_DIM)
}

pub fn mono(t: impl Into<String>) -> RichText {
    RichText::new(t).monospace().color(TEXT)
}

/// Page title + one-line subtitle on the left, `right` widgets right-aligned.
pub fn page_header(ui: &mut Ui, title: &str, subtitle: &str, right: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.label(RichText::new(title).size(FS_PAGE).strong());
            if !subtitle.is_empty() {
                ui.label(dim(subtitle));
            }
        });
        ui.with_layout(Layout::right_to_left(Align::Center), right);
    });
    ui.add_space(GAP);
}

// ==================== CONTAINERS ====================

pub fn panel() -> Frame {
    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(R_PANEL))
        .inner_margin(Margin::same(12))
}

pub fn inset() -> Frame {
    Frame::new()
        .fill(BG_INPUT)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(R_CTRL))
        .inner_margin(Margin::symmetric(10, 8))
}

/// Panel title row with optional right-aligned controls. Fixed height so panels line up.
pub fn panel_title(ui: &mut Ui, title: &str, right: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(
        Vec2::new(ui.available_width(), CTRL_H),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(RichText::new(title).size(FS_TITLE).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), right);
        },
    );
    ui.add_space(8.0);
}

/// Small uppercase group label inside a panel.
pub fn group_label(ui: &mut Ui, t: &str) {
    ui.label(RichText::new(t.to_uppercase()).size(FS_SMALL).color(TEXT_FAINT).strong());
}

/// Horizontal strip of stats inside one panel, separated by vertical rules.
pub fn stat_strip(ui: &mut Ui, items: &[(&str, String, String, Color32)]) {
    panel().show(ui, |ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 54.0), Sense::hover());
        let col_w = rect.width() / items.len().max(1) as f32;
        for (i, (label, value, sub, color)) in items.iter().enumerate() {
            let x0 = rect.left() + col_w * i as f32;
            if i > 0 {
                ui.painter().vline(x0, rect.y_range(), Stroke::new(1.0_f32, BORDER));
            }
            let pad = if i > 0 { 16.0 } else { 0.0 };
            let col = Rect::from_min_max(egui::pos2(x0 + pad, rect.top()), egui::pos2(x0 + col_w - 8.0, rect.bottom()));
            let mut c = ui.new_child(egui::UiBuilder::new().max_rect(col).layout(Layout::top_down(Align::LEFT)));
            c.spacing_mut().item_spacing.y = 2.0;
            group_label(&mut c, label);
            c.label(RichText::new(value).font(FontId::monospace(19.0)).color(*color));
            c.label(small(sub.as_str()));
        }
    });
}

// ==================== CONTROLS ====================

/// Single-line input with the standard control height. `mono` for numbers and seeds.
pub fn text_field<'a>(text: &'a mut String, width: f32, hint: &str, mono: bool) -> egui::TextEdit<'a> {
    let t = egui::TextEdit::singleline(text)
        .desired_width(width)
        .hint_text(hint)
        .margin(Margin::symmetric(6, 5));
    if mono {
        t.font(TextStyle::Monospace)
    } else {
        t
    }
}

/// Solid accent call-to-action. Exactly one per screen.
pub fn primary_button(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    let (fill, fg) = if enabled { (ACCENT, Color32::WHITE) } else { (BG_RAISED, TEXT_FAINT) };
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(text).strong().color(fg))
            .fill(fill)
            .stroke(Stroke::NONE)
            .min_size(Vec2::new(0.0, CTRL_H)),
    )
}

pub fn danger_button(ui: &mut Ui, text: &str) -> Response {
    ui.add(egui::Button::new(RichText::new(text).color(BAD)))
}

/// Frameless accent text button for low-weight actions.
pub fn link(ui: &mut Ui, text: &str) -> Response {
    ui.add(egui::Button::new(RichText::new(text).color(ACCENT)).frame(false))
}

/// Joined button group for mutually exclusive choices. Returns true when the value changed.
pub fn segmented<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, options: &[(T, &str, &str)]) -> bool {
    let font = FontId::proportional(FS_BODY);
    let galleys: Vec<_> = options
        .iter()
        .map(|(_, l, _)| ui.painter().layout_no_wrap(l.to_string(), font.clone(), TEXT))
        .collect();
    let seg_w = galleys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 20.0;
    let n = options.len();
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let mut outer = Rect::NOTHING;
        for (i, ((val, _, tip), galley)) in options.iter().zip(galleys).enumerate() {
            let (seg, mut resp) = ui.allocate_exact_size(Vec2::new(seg_w, CTRL_H), Sense::click());
            if !tip.is_empty() {
                resp = resp.on_hover_text(*tip);
            }
            outer = outer.union(seg);
            let sel = *value == *val;
            let (l, r) = (if i == 0 { R_CTRL } else { 0 }, if i + 1 == n { R_CTRL } else { 0 });
            let fill = if sel { ACCENT_SOFT } else if resp.hovered() { BG_RAISED } else { BG_INPUT };
            let p = ui.painter();
            p.rect_filled(seg, CornerRadius { nw: l, sw: l, ne: r, se: r }, fill);
            if i > 0 {
                p.vline(seg.left(), seg.y_range(), Stroke::new(1.0_f32, BORDER_STRONG));
            }
            p.galley(seg.center() - galley.size() * 0.5, galley, if sel { Color32::WHITE } else { TEXT_DIM });
            if resp.clicked() && !sel {
                *value = *val;
                changed = true;
            }
        }
        ui.painter().rect_stroke(outer, CornerRadius::same(R_CTRL), Stroke::new(1.0_f32, BORDER_STRONG), egui::StrokeKind::Inside);
    });
    changed
}

pub fn dot(ui: &mut Ui, color: Color32) {
    let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    ui.painter().circle_filled(r.center(), 4.0, color);
}

pub fn progress_bar(ui: &mut Ui, frac: f32, height: f32, fill: Color32) {
    let width = ui.available_width().max(40.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let p = ui.painter();
    let r = CornerRadius::same(2);
    p.rect_filled(rect, r, BG_RAISED);
    let f = frac.clamp(0.0, 1.0);
    if f > 0.001 {
        p.rect_filled(Rect::from_min_size(rect.min, Vec2::new(rect.width() * f, height)), r, fill);
    }
}

/// Top navigation tab: text with an accent underline when active, optional trailing hint text.
pub fn nav_tab(ui: &mut Ui, title: &str, hint: Option<(&str, Color32)>, active: bool) -> Response {
    let font = FontId::proportional(FS_BODY);
    let g = ui.painter().layout_no_wrap(title.to_string(), font.clone(), TEXT);
    let hg = hint.map(|(h, c)| (ui.painter().layout_no_wrap(h.to_string(), FontId::monospace(FS_SMALL), c), c));
    let w = g.size().x + hg.as_ref().map_or(0.0, |(h, _)| h.size().x + 8.0) + 24.0;
    let h = ui.available_height();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let p = ui.painter();
    let col = if active { TEXT } else if resp.hovered() { TEXT } else { TEXT_DIM };
    let x0 = rect.left() + 12.0;
    p.galley(egui::pos2(x0, rect.center().y - g.size().y * 0.5), g.clone(), col);
    if let Some((hg, c)) = hg {
        p.galley(egui::pos2(x0 + g.size().x + 8.0, rect.center().y - hg.size().y * 0.5), hg, c);
    }
    if active {
        p.rect_filled(
            Rect::from_min_max(egui::pos2(rect.left() + 6.0, rect.bottom() - 2.0), egui::pos2(rect.right() - 6.0, rect.bottom())),
            CornerRadius::ZERO,
            ACCENT,
        );
    }
    resp
}

// ==================== TABLES ====================

/// Fixed-width table cell; text is left-aligned and vertically centered.
pub fn cell(ui: &mut Ui, width: f32, add: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(Vec2::new(width, ROW_H), Layout::left_to_right(Align::Center), |ui| {
        ui.set_width(width);
        ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
        ui.spacing_mut().item_spacing.x = 12.0;
        add(ui);
    });
}

pub fn table_header(ui: &mut Ui, cols: &[(&str, f32)]) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add_space(8.0);
        for (name, w) in cols.iter().filter(|c| c.1 > 0.0) {
            cell(ui, *w, |ui| {
                ui.label(RichText::new(*name).size(FS_SMALL).strong().color(TEXT_FAINT));
            });
        }
    });
    let r = ui.available_rect_before_wrap();
    ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0_f32, BORDER));
}

/// Full-width clickable table row with zebra striping, hover and selection fills.
pub fn table_row(ui: &mut Ui, idx: usize, selected: bool, add: impl FnOnce(&mut Ui)) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), ROW_H), Sense::click());
    let fill = if selected {
        ACCENT_SOFT
    } else if resp.hovered() {
        BG_RAISED
    } else if idx % 2 == 1 {
        Color32::from_rgb(19, 22, 27)
    } else {
        Color32::TRANSPARENT
    };
    ui.painter().rect_filled(rect, CornerRadius::same(R_CTRL), fill);
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect.shrink2(Vec2::new(8.0, 0.0)))
            .layout(Layout::left_to_right(Align::Center)),
    );
    child.spacing_mut().item_spacing.x = 0.0;
    add(&mut child);
    resp
}

// ==================== FORMATTING HELPERS ====================

pub fn fmt_seeds(n: u64) -> String {
    if n == 0 {
        "0".to_string()
    } else if n >= 1_000_000_000_000 {
        format!("{:.2}T", n as f64 / 1e12)
    } else if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

pub fn fmt_area(a: u64) -> String {
    if a == 0 {
        "-".to_string()
    } else if a >= 1_000_000_000 {
        format!("{:.3}B", a as f64 / 1e9)
    } else if a >= 1_000_000 {
        format!("{:.2}M", a as f64 / 1e6)
    } else if a >= 1_000 {
        format!("{:.1}K", a as f64 / 1e3)
    } else {
        a.to_string()
    }
}

pub fn fmt_metric(slug: &str, value: u64) -> String {
    if value == 0 {
        return "-".to_string();
    }
    match slug {
        "lava_square80" => format!("{value}×{value}"),
        "lava_length" => format!("{value}b"),
        _ => fmt_area(value),
    }
}

pub fn fmt_tp(x: i64, y: i32, z: i64) -> String {
    if y < 0 {
        format!("/tp @s {x} {y} {z}")
    } else {
        format!("/tp @s {x} ~ {z}")
    }
}

pub fn slug_swatch(slug: &str) -> Color32 {
    match slug {
        "lava_volume" => Color32::from_rgb(245, 108, 36),
        "lava_open" => Color32::from_rgb(255, 148, 42),
        "lava_length" => Color32::from_rgb(232, 76, 48),
        "lava_square80" => Color32::from_rgb(245, 184, 58),
        _ => crate::biomes::find_biome(slug).map_or(TEXT_FAINT, |b| biome_color(b.id)),
    }
}

pub fn fmt_duration(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let sec = s % 60;
    if h > 0 {
        format!("{}h {:02}m {:02}s", h, m, sec)
    } else if m > 0 {
        format!("{}m {:02}s", m, sec)
    } else {
        format!("{:.1}s", secs.max(0.0))
    }
}

/// Format a Unix timestamp into `YYYY-MM-DD HH:MM` UTC without external date crates.
pub fn fmt_unix_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86400) as i64;
    let rem = unix_secs % 86400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    // Civil date from days since 1970-01-01 (Howard Hinnant algorithm)
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02} {:02}:{:02} UTC", year, m, d, hh, mm)
}

/// Parse human-friendly seed counts like `10B`, `2.5T`, `500M`, `100_000_000`, `0`.
pub fn parse_seed_count(raw: &str) -> Option<u64> {
    let s = raw.trim().replace([',', '_', ' '], "");
    if s.is_empty() {
        return None;
    }
    let last = s.chars().last()?;
    let (num_part, mult) = match last.to_ascii_uppercase() {
        'K' => (&s[..s.len() - 1], 1_000.0),
        'M' => (&s[..s.len() - 1], 1_000_000.0),
        'B' | 'G' => (&s[..s.len() - 1], 1_000_000_000.0),
        'T' => (&s[..s.len() - 1], 1_000_000_000_000.0),
        'Q' => (&s[..s.len() - 1], 1_000_000_000_000_000.0),
        _ => (s.as_str(), 1.0),
    };
    if mult == 1.0 {
        num_part.parse::<u64>().ok()
    } else {
        let v = num_part.parse::<f64>().ok()?;
        if v < 0.0 || !v.is_finite() {
            return None;
        }
        Some((v * mult).round() as u64)
    }
}

/// Parse a signed/unsigned/hex 64-bit seed string.
pub fn parse_seed_u64(raw: &str) -> Option<u64> {
    let s = raw.trim().replace([',', '_'], "");
    if s.is_empty() {
        return Some(0);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return u64::from_str_radix(hex, 16).ok();
    }
    if let Ok(v) = s.parse::<i64>() {
        return Some(v as u64);
    }
    s.parse::<u64>().ok()
}

/// Authentic Minecraft biome color palette (matching cubiomes / Chunkbase convention)
/// for all 56 Overworld + 4 Nether 26.3 biomes.
pub fn biome_color(id: i32) -> Color32 {
    match id {
        0 => Color32::from_rgb(0, 0, 112),         // Ocean
        1 => Color32::from_rgb(141, 179, 96),      // Plains
        2 => Color32::from_rgb(250, 148, 24),      // Desert
        3 => Color32::from_rgb(96, 96, 96),        // Windswept Hills
        4 => Color32::from_rgb(5, 102, 33),        // Forest
        5 => Color32::from_rgb(11, 102, 89),       // Taiga
        6 => Color32::from_rgb(7, 249, 178),       // Swamp
        7 => Color32::from_rgb(0, 0, 255),         // River
        10 => Color32::from_rgb(112, 112, 214),    // Frozen Ocean
        11 => Color32::from_rgb(160, 160, 255),    // Frozen River
        12 => Color32::from_rgb(235, 245, 255),    // Snowy Plains
        14 => Color32::from_rgb(255, 0, 255),      // Mushroom Fields
        16 => Color32::from_rgb(250, 222, 85),     // Beach
        21 => Color32::from_rgb(83, 123, 9),       // Jungle
        23 => Color32::from_rgb(98, 139, 23),      // Sparse Jungle
        24 => Color32::from_rgb(0, 0, 48),         // Deep Ocean
        25 => Color32::from_rgb(162, 162, 132),    // Stony Shore
        26 => Color32::from_rgb(250, 240, 192),    // Snowy Beach
        27 => Color32::from_rgb(48, 116, 68),      // Birch Forest
        29 => Color32::from_rgb(64, 81, 26),       // Dark Forest
        30 => Color32::from_rgb(49, 85, 74),       // Snowy Taiga
        32 => Color32::from_rgb(89, 102, 81),      // Old Growth Pine Taiga
        34 => Color32::from_rgb(80, 112, 80),      // Windswept Forest
        35 => Color32::from_rgb(189, 178, 95),     // Savanna
        36 => Color32::from_rgb(167, 157, 100),    // Savanna Plateau
        37 => Color32::from_rgb(217, 69, 21),      // Badlands
        38 => Color32::from_rgb(176, 151, 101),    // Wooded Badlands
        44 => Color32::from_rgb(0, 0, 172),        // Warm Ocean
        45 => Color32::from_rgb(0, 0, 144),        // Lukewarm Ocean
        46 => Color32::from_rgb(32, 32, 112),      // Cold Ocean
        48 => Color32::from_rgb(0, 0, 64),         // Deep Lukewarm Ocean
        49 => Color32::from_rgb(32, 32, 56),       // Deep Cold Ocean
        50 => Color32::from_rgb(64, 64, 144),      // Deep Frozen Ocean
        129 => Color32::from_rgb(181, 219, 136),   // Sunflower Plains
        131 => Color32::from_rgb(136, 136, 136),   // Windswept Gravelly Hills
        132 => Color32::from_rgb(45, 142, 73),     // Flower Forest
        140 => Color32::from_rgb(180, 220, 220),   // Ice Spikes
        155 => Color32::from_rgb(88, 156, 108),    // Old Growth Birch Forest
        160 => Color32::from_rgb(129, 142, 121),   // Old Growth Spruce Taiga
        163 => Color32::from_rgb(229, 218, 135),   // Windswept Savanna
        165 => Color32::from_rgb(255, 109, 61),    // Eroded Badlands
        168 => Color32::from_rgb(118, 142, 20),    // Bamboo Jungle
        170 => Color32::from_rgb(94, 56, 48),      // Soul Sand Valley
        171 => Color32::from_rgb(221, 8, 8),       // Crimson Forest
        172 => Color32::from_rgb(73, 144, 123),    // Warped Forest
        173 => Color32::from_rgb(64, 54, 54),      // Basalt Deltas
        174 => Color32::from_rgb(193, 165, 143),   // Dripstone Caves
        175 => Color32::from_rgb(223, 150, 52),    // Lush Caves
        177 => Color32::from_rgb(140, 164, 112),   // Meadow
        178 => Color32::from_rgb(223, 236, 229),   // Grove
        179 => Color32::from_rgb(218, 237, 244),   // Snowy Slopes
        180 => Color32::from_rgb(192, 192, 192),   // Jagged Peaks
        181 => Color32::from_rgb(234, 245, 251),   // Frozen Peaks
        182 => Color32::from_rgb(209, 209, 209),   // Stony Peaks
        183 => Color32::from_rgb(10, 37, 46),      // Deep Dark
        184 => Color32::from_rgb(36, 196, 142),    // Mangrove Swamp
        185 => Color32::from_rgb(247, 185, 204),   // Cherry Grove
        186 => Color32::from_rgb(105, 109, 106),   // Pale Garden
        187 => Color32::from_rgb(214, 204, 72),    // Sulfur Caves
        188 => Color32::from_rgb(72, 138, 88),     // Dappled Forest
        _ => Color32::from_rgb(90, 100, 115),
    }
}
