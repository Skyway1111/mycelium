#![allow(dead_code)]
//! Spreadsheet scanner & live World Record updater (zero external crate dependencies).
//!
//! Supports:
//! - Live sync from any public Google Sheets URL (auto-discovers all Overworld + AI Assisted tabs)
//! - Local `.xlsx` workbooks (multi-sheet scan via `unzip -p`)
//! - Local `.csv` / `.tsv` / Markdown (`RECORDS_*.md`) exports (file path, OS file picker, or drag-and-drop)
//!
//! Synced values populate the lock-free `WR_OVERRIDES` table in `biomes.rs` and persist to
//! `.mycelium_wrs.tsv`, so both CLI and GUI immediately use the updated WR targets everywhere.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::{OnceLock, RwLock};

use crate::biomes::{
    clear_wr_overrides, dump_wr_overrides, find_biome, set_wr_override, ALL_BIOMES,
};
use crate::mc_verify::DIM_OVERWORLD;

#[derive(Clone, Debug, Default)]
pub struct WrRecordMeta {
    pub area: u64,
    pub seed: Option<i64>,
    pub x: Option<i32>,
    pub z: Option<i32>,
    pub found_by: String,
    pub date: String,
}

static WR_META: OnceLock<RwLock<HashMap<(&'static str, bool, bool), WrRecordMeta>>> = OnceLock::new();

fn meta_map() -> &'static RwLock<HashMap<(&'static str, bool, bool), WrRecordMeta>> {
    WR_META.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn get_wr_meta(slug: &str, large: bool, origin: bool) -> Option<WrRecordMeta> {
    let spec = find_biome(slug)?;
    let map = meta_map().read().ok()?;
    let cur = map.get(&(spec.slug, large, origin)).cloned();
    if !origin {
        if let Some(mut og) = map.get(&(spec.slug, large, true)).cloned() {
            let cur_area = cur.as_ref().map_or(0, |m| m.area);
            if og.area > cur_area {
                if og.x.is_none() && og.z.is_none() {
                    og.x = Some(0);
                    og.z = Some(0);
                }
                return Some(og);
            }
        }
    }
    cur
}

pub fn wr_meta_count() -> usize {
    meta_map().read().map_or(0, |m| m.len())
}

pub const OFFICIAL_SPREADSHEET_URL: &str =
    "https://docs.google.com/spreadsheets/d/1uiC9-eObIh16oEemAKQoRGp2elyv5nlDcnu_c5lxOtM";

const PERSIST_PATH: &str = ".mycelium_wrs.tsv";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrSheetTarget {
    Auto,
    LargeBiomes,
    LargeBiomesOrigin,
    DefaultWorld,
    DefaultWorldOrigin,
}

impl WrSheetTarget {
    pub fn label(self) -> &'static str {
        match self {
            WrSheetTarget::Auto => "Auto-detect",
            WrSheetTarget::LargeBiomes => "Large Biomes",
            WrSheetTarget::LargeBiomesOrigin => "Large Biomes (0, 0)",
            WrSheetTarget::DefaultWorld => "Default",
            WrSheetTarget::DefaultWorldOrigin => "Default (0, 0)",
        }
    }
}

#[derive(Clone, Debug)]
pub struct WrChange {
    pub biome_name: &'static str,
    pub slug: &'static str,
    pub large: bool,
    pub origin: bool,
    pub old_area: u64,
    pub new_area: u64,
}

#[derive(Clone, Debug)]
pub struct WrSyncReport {
    pub source: String,
    pub tabs_scanned: usize,
    pub rows_matched: usize,
    pub changes: Vec<WrChange>,
    pub unchanged: usize,
}

pub fn load_persisted_wrs() -> usize {
    let Ok(txt) = std::fs::read_to_string(PERSIST_PATH) else {
        return 0;
    };
    let mut loaded = 0usize;
    let mut meta_guard = meta_map().write().ok();
    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = t.split('\t').collect();
        if cols.len() < 4 {
            continue;
        }
        let Some(spec) = find_biome(cols[0].trim()) else {
            continue;
        };
        let large = cols[1].trim() == "1" || cols[1].trim().eq_ignore_ascii_case("true");
        let origin = cols[2].trim() == "1" || cols[2].trim().eq_ignore_ascii_case("true");
        if let Ok(area) = cols[3].trim().parse::<u64>() {
            if area > 0 && set_wr_override(spec.slug, large, origin, area) {
                loaded += 1;
                if let Some(ref mut m) = meta_guard {
                    let seed = cols.get(4).and_then(|s| s.trim().parse::<i64>().ok());
                    let x = cols.get(5).and_then(|s| s.trim().parse::<i32>().ok());
                    let z = cols.get(6).and_then(|s| s.trim().parse::<i32>().ok());
                    let found_by = cols.get(7).map_or(String::new(), |s| s.trim().to_string());
                    let date = cols.get(8).map_or(String::new(), |s| s.trim().to_string());
                    m.insert(
                        (spec.slug, large, origin),
                        WrRecordMeta { area, seed, x, z, found_by, date },
                    );
                }
            }
        }
    }
    loaded
}

pub fn save_persisted_wrs() -> Result<(), String> {
    let items = dump_wr_overrides();
    let meta = meta_map().read().ok();
    let mut out = String::from("# slug\tlarge\torigin\tarea_blocks2\tseed\tx\tz\tfound_by\tdate\n");
    for (slug, large, origin, area) in items {
        let m = meta.as_ref().and_then(|map| map.get(&(slug, large, origin)));
        let seed_s = m.and_then(|r| r.seed).map_or(String::new(), |v| v.to_string());
        let x_s = m.and_then(|r| r.x).map_or(String::new(), |v| v.to_string());
        let z_s = m.and_then(|r| r.z).map_or(String::new(), |v| v.to_string());
        let who = m.map_or("", |r| r.found_by.as_str()).replace('\t', " ");
        let dt = m.map_or("", |r| r.date.as_str()).replace('\t', " ");
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            slug,
            if large { 1 } else { 0 },
            if origin { 1 } else { 0 },
            area,
            seed_s,
            x_s,
            z_s,
            who,
            dt
        ));
    }
    let tmp = format!("{PERSIST_PATH}.tmp");
    std::fs::write(&tmp, out).map_err(|e| format!("Failed writing {tmp}: {e}"))?;
    std::fs::rename(&tmp, PERSIST_PATH).map_err(|e| format!("Failed saving {PERSIST_PATH}: {e}"))
}

pub fn reset_wrs_to_defaults() -> Result<(), String> {
    clear_wr_overrides();
    if let Ok(mut m) = meta_map().write() {
        m.clear();
    }
    if Path::new(PERSIST_PATH).exists() {
        std::fs::remove_file(PERSIST_PATH)
            .map_err(|e| format!("Failed removing {PERSIST_PATH}: {e}"))?;
    }
    Ok(())
}

/// Classify a sheet tab name into `(large_biomes, at_origin, is_ai_assisted)`.
/// Returns `None` for non-Overworld tabs (Nether, End, Notes, etc.).
pub fn classify_tab_name(name: &str) -> Option<(bool, bool, bool)> {
    let low = name.trim().to_ascii_lowercase();
    if low.contains("nether") || low.contains("the end") || low == "end" {
        return None;
    }
    if !low.contains("overworld") && !low.contains("large biome") && !low.contains("default") {
        return None;
    }
    let large = low.contains("large");
    let origin = low.contains("0,0")
        || low.contains("0, 0")
        || low.contains("origin")
        || low.contains("spawn");
    let is_ai = low.contains("ai");
    Some((large, origin, is_ai))
}

/// Scan any input: Google Sheets URL, local `.xlsx`, or local `.csv` / `.tsv` / `.md`.
pub fn scan_and_apply_source(
    source: &str,
    target: WrSheetTarget,
    include_ai: bool,
) -> Result<WrSyncReport, String> {
    let s = source.trim();
    if s.is_empty() {
        return Err("Provide a Google Sheets URL or path to a .xlsx / .csv / .tsv file.".into());
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return sync_from_url(s, target, include_ai);
    }
    scan_and_apply_file(Path::new(s), target, include_ai)
}

pub fn scan_and_apply_file(
    path: &Path,
    target: WrSheetTarget,
    include_ai: bool,
) -> Result<WrSyncReport, String> {
    if !path.exists() {
        return Err(format!("File not found: {}", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "xlsx" {
        return scan_xlsx_file(path, include_ai);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("spreadsheet");
    scan_delimited_text(&text, fname, target)
}

/// Sync directly from a Google Sheets URL (or direct CSV URL).
pub fn sync_from_url(
    url: &str,
    target: WrSheetTarget,
    include_ai: bool,
) -> Result<WrSyncReport, String> {
    if let Some(sheet_id) = extract_google_sheet_id(url) {
        let html_url = format!("https://docs.google.com/spreadsheets/d/{sheet_id}/htmlview");
        let html = curl_get(&html_url)?;
        let tabs = extract_google_sheet_tabs(&html);
        let mut merged: HashMap<(&'static str, bool, bool), WrRecordMeta> = HashMap::new();
        let mut tabs_scanned = 0usize;
        let mut rows_matched = 0usize;

        if !tabs.is_empty() {
            for (tab_name, gid) in &tabs {
                let Some((large, origin, is_ai)) = classify_tab_name(tab_name) else {
                    continue;
                };
                if is_ai && !include_ai {
                    continue;
                }
                let matches_target = match target {
                    WrSheetTarget::Auto => true,
                    WrSheetTarget::LargeBiomes => large && !origin,
                    WrSheetTarget::LargeBiomesOrigin => large && origin,
                    WrSheetTarget::DefaultWorld => !large && !origin,
                    WrSheetTarget::DefaultWorldOrigin => !large && origin,
                };
                if !matches_target {
                    continue;
                }
                let csv_url = format!(
                    "https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
                );
                let csv = curl_get(&csv_url)?;
                let (entries, _) = parse_delimited_entries(&csv);
                if !entries.is_empty() {
                    tabs_scanned += 1;
                    rows_matched += entries.len();
                    for (slug, mut rec) in entries {
                        if origin {
                            rec.x = Some(0);
                            rec.z = Some(0);
                        }
                        merged
                            .entry((slug, large, origin))
                            .and_modify(|cur| {
                                if rec.area > cur.area {
                                    *cur = rec.clone();
                                }
                            })
                            .or_insert(rec);
                    }
                }
            }
        }

        // Fallback if the sheet had a single unnamed/custom tab (or explicit gid= in URL)
        if tabs_scanned == 0 {
            let gid_part = extract_gid(url)
                .map(|g| format!("&gid={g}"))
                .unwrap_or_default();
            let csv_url = format!(
                "https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv{gid_part}"
            );
            let csv = curl_get(&csv_url)?;
            return scan_delimited_text(&csv, url, target);
        }

        return apply_merged_wrs(
            format!("Google Sheet ({tabs_scanned} tab(s))"),
            tabs_scanned,
            rows_matched,
            merged,
        );
    }

    // Generic CSV/TSV URL
    let text = curl_get(url)?;
    scan_delimited_text(&text, url, target)
}

fn curl_get(url: &str) -> Result<String, String> {
    let out = Command::new("curl")
        .args(["-fsSL", "--max-time", "20", url])
        .output()
        .map_err(|e| format!("Failed to invoke curl: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("HTTP fetch failed for {url}: {}", err.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn extract_google_sheet_id(url: &str) -> Option<String> {
    let marker = "/spreadsheets/d/";
    let idx = url.find(marker)?;
    let rest = &url[idx + marker.len()..];
    let id: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if id.len() >= 16 { Some(id) } else { None }
}

fn extract_gid(url: &str) -> Option<String> {
    let idx = url.find("gid=")?;
    let rest = &url[idx + 4..];
    let g: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if g.is_empty() { None } else { Some(g) }
}

fn extract_google_sheet_tabs(html: &str) -> Vec<(String, String)> {
    let mut tabs = Vec::new();
    let mut rest = html;
    let needle = "items.push({name: \"";
    while let Some(pos) = rest.find(needle) {
        let after = &rest[pos + needle.len()..];
        let Some(name_end) = after.find('"') else {
            break;
        };
        let name = after[..name_end].replace("\\\"", "\"").replace("\\/", "/");
        let after_name = &after[name_end + 1..];
        if let Some(gid_pos) = after_name.find("gid: \"") {
            let g_after = &after_name[gid_pos + 6..];
            if let Some(g_end) = g_after.find('"') {
                let gid = g_after[..g_end].to_string();
                if gid.chars().all(|c| c.is_ascii_digit()) && !gid.is_empty() {
                    tabs.push((name, gid));
                }
            }
        }
        rest = after_name;
    }
    tabs
}

/// Scan a local CSV / TSV / Markdown file (also handles pasted text).
pub fn scan_delimited_text(
    text: &str,
    label: &str,
    target: WrSheetTarget,
) -> Result<WrSyncReport, String> {
    // Special case: Mycelium's own RECORDS_LB.md / RECORDS_SB.md with separate sections
    if text.contains("## Overworld Large Biomes") || text.contains("## Overworld Small Biomes") {
        return scan_markdown_records(text, label);
    }
    let (entries, has_xz) = parse_delimited_entries(text);
    if entries.is_empty() {
        return Err(format!(
            "No biome WR rows found in {label}. Expected columns like Biome + Blocks^2 (or Size 1:4)."
        ));
    }
    let (large, origin) = match target {
        WrSheetTarget::LargeBiomes => (true, false),
        WrSheetTarget::LargeBiomesOrigin => (true, true),
        WrSheetTarget::DefaultWorld => (false, false),
        WrSheetTarget::DefaultWorldOrigin => (false, true),
        WrSheetTarget::Auto => infer_bucket_from_entries(label, &entries, has_xz),
    };
    let mut merged: HashMap<(&'static str, bool, bool), WrRecordMeta> = HashMap::new();
    let rows_matched = entries.len();
    for (slug, mut rec) in entries {
        if origin {
            rec.x = Some(0);
            rec.z = Some(0);
        }
        merged
            .entry((slug, large, origin))
            .and_modify(|cur| {
                if rec.area > cur.area {
                    *cur = rec.clone();
                }
            })
            .or_insert(rec);
    }
    apply_merged_wrs(
        format!(
            "{label} → {}{}",
            if large { "Large Biomes" } else { "Default" },
            if origin { " (0, 0)" } else { "" }
        ),
        1,
        rows_matched,
        merged,
    )
}

fn infer_bucket_from_entries(
    label: &str,
    entries: &[(&'static str, WrRecordMeta)],
    has_xz: bool,
) -> (bool, bool) {
    if let Some((l, o, _)) = classify_tab_name(label) {
        return (l, o);
    }
    let low = label.to_ascii_lowercase();
    let origin = !has_xz
        || low.contains("0,0")
        || low.contains("0_0")
        || low.contains("00")
        || low.contains("origin")
        || low.contains("spawn");
    let large = if low.contains("large") || low.contains("_lb") || low.contains(" lb") {
        true
    } else if low.contains("small") || low.contains("default") || low.contains("_sb") {
        false
    } else {
        // Exact per-biome log-distance vote against each biome's compiled SB vs LB WR
        // (accurate even on sparse tabs containing only small biomes like Beach or River!)
        let mut lb_votes = 0usize;
        let mut sb_votes = 0usize;
        for (slug, r) in entries {
            if let Some(spec) = find_biome(slug) {
                let a = (r.area.max(1) as f64).ln();
                let d_lb = (a - (spec.wr_default(true, origin).max(1) as f64).ln()).abs();
                let d_sb = (a - (spec.wr_default(false, origin).max(1) as f64).ln()).abs();
                if d_lb < d_sb {
                    lb_votes += 1;
                } else {
                    sb_votes += 1;
                }
            }
        }
        lb_votes >= sb_votes
    };
    (large, origin)
}

fn scan_markdown_records(text: &str, label: &str) -> Result<WrSyncReport, String> {
    let mut merged: HashMap<(&'static str, bool, bool), WrRecordMeta> = HashMap::new();
    let mut cur_bucket: Option<(bool, bool)> = None;
    let mut section_buf = String::new();
    let mut tabs = 0usize;
    let mut rows = 0usize;

    let flush = |bucket: Option<(bool, bool)>,
                 buf: &mut String,
                 merged: &mut HashMap<(&'static str, bool, bool), WrRecordMeta>,
                 tabs: &mut usize,
                 rows: &mut usize| {
        if let Some((large, origin)) = bucket {
            let (entries, _) = parse_delimited_entries(buf);
            if !entries.is_empty() {
                *tabs += 1;
                *rows += entries.len();
                for (slug, mut rec) in entries {
                    if origin {
                        rec.x = Some(0);
                        rec.z = Some(0);
                    }
                    merged
                        .entry((slug, large, origin))
                        .and_modify(|cur| {
                            if rec.area > cur.area {
                                *cur = rec.clone();
                            }
                        })
                        .or_insert(rec);
                }
            }
        }
        buf.clear();
    };

    for line in text.lines() {
        if line.starts_with("## ") {
            flush(cur_bucket, &mut section_buf, &mut merged, &mut tabs, &mut rows);
            cur_bucket = classify_tab_name(&line[3..]).map(|(l, o, _)| (l, o));
        } else if cur_bucket.is_some() {
            section_buf.push_str(line);
            section_buf.push('\n');
        }
    }
    flush(cur_bucket, &mut section_buf, &mut merged, &mut tabs, &mut rows);

    if merged.is_empty() {
        return Err(format!("No Overworld record tables found in {label}."));
    }
    apply_merged_wrs(label.to_string(), tabs, rows, merged)
}

/// Parse CSV / TSV / Markdown rows into `(biome_slug, WrRecordMeta)` pairs + `has_xz_columns`.
fn parse_delimited_entries(text: &str) -> (Vec<(&'static str, WrRecordMeta)>, bool) {
    let mut non_empty: Vec<&str> = text
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.trim().is_empty())
        .collect();
    if non_empty.is_empty() {
        return (Vec::new(), true);
    }

    // Detect delimiter from first 5 lines
    let sample = non_empty.iter().take(5).copied().collect::<Vec<_>>().join("\n");
    let is_md = sample.lines().any(|l| l.trim_start().starts_with('|') && l.matches('|').count() >= 4);
    let delim = if is_md {
        '|'
    } else if sample.matches('\t').count() > sample.matches(',').count() {
        '\t'
    } else {
        ','
    };

    let rows: Vec<Vec<String>> = non_empty
        .drain(..)
        .filter(|l| !(is_md && l.trim().starts_with("|---")))
        .map(|l| split_row(l, delim, is_md))
        .collect();

    parse_table_rows(&rows)
}

fn split_row(line: &str, delim: char, is_md: bool) -> Vec<String> {
    if is_md {
        let trimmed = line.trim().trim_start_matches('|').trim_end_matches('|');
        return trimmed.split('|').map(|s| s.trim().to_string()).collect();
    }
    if delim == '\t' {
        return line.split('\t').map(|s| s.trim().trim_matches('"').to_string()).collect();
    }
    // RFC-4180 CSV parser
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.trim().is_empty() {
            cur.clear();
            in_quotes = true;
        } else if c == delim {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

fn parse_table_rows(rows: &[Vec<String>]) -> (Vec<(&'static str, WrRecordMeta)>, bool) {
    let mut header_idx = None;
    let mut biome_col = None;
    let mut blocks_col = None;
    let mut cells_col = None;
    let mut seed_col = None;
    let mut x_col = None;
    let mut z_col = None;
    let mut finder_col = None;
    let mut date_col = None;
    let mut has_xz = false;

    for (ri, row) in rows.iter().enumerate().take(8) {
        let mut bc = None;
        let mut blc = None;
        let mut cc = None;
        let mut sc = None;
        let mut xc = None;
        let mut zc = None;
        let mut fc = None;
        let mut dc = None;
        for (ci, raw) in row.iter().enumerate() {
            let h = raw.trim().to_ascii_lowercase();
            if h == "biome" || h.contains("biome name") {
                bc = Some(ci);
            } else if h.contains("blocks^2")
                || h.contains("blocks²")
                || h.contains("blocks2")
                || h == "blocks"
                || h == "area"
                || (h.contains("confirmed") && h.contains("blocks"))
            {
                if !h.contains("prev") {
                    blc = Some(ci);
                }
            } else if h.contains("size (1:4)")
                || h.contains("size 1:4")
                || h.contains("1:4")
                || h == "cells"
                || h == "size"
            {
                if !h.contains("prev") {
                    cc = Some(ci);
                }
            } else if h == "seed" {
                sc = Some(ci);
            } else if h == "x" || h == "x coord" {
                xc = Some(ci);
            } else if h == "z" || h == "z coord" {
                zc = Some(ci);
            } else if h.contains("found by") || h == "finder" || h == "holder" {
                fc = Some(ci);
            } else if h.contains("date") {
                dc = Some(ci);
            }
        }
        if bc.is_some() && (blc.is_some() || cc.is_some()) {
            header_idx = Some(ri);
            biome_col = bc;
            blocks_col = blc;
            cells_col = cc;
            seed_col = sc;
            x_col = xc;
            z_col = zc;
            finder_col = fc;
            date_col = dc;
            has_xz = xc.is_some() && zc.is_some();
            break;
        }
    }

    let (Some(h_idx), Some(b_col)) = (header_idx, biome_col) else {
        return (Vec::new(), true);
    };

    let mut out = Vec::new();
    for row in &rows[h_idx + 1..] {
        let Some(raw_biome) = row.get(b_col) else {
            continue;
        };
        let Some(spec) = match_overworld_biome(raw_biome) else {
            continue;
        };
        let blocks = blocks_col
            .and_then(|c| row.get(c))
            .and_then(|s| parse_area_u64(s))
            .or_else(|| {
                cells_col
                    .and_then(|c| row.get(c))
                    .and_then(|s| parse_area_u64(s))
                    .map(|cells| cells.saturating_mul(16))
            });
        if let Some(area) = blocks {
            if area > 0 {
                let seed = seed_col.and_then(|c| row.get(c)).and_then(|s| parse_i64_cell(s));
                let x = x_col.and_then(|c| row.get(c)).and_then(|s| parse_i32_cell(s));
                let z = z_col.and_then(|c| row.get(c)).and_then(|s| parse_i32_cell(s));
                let found_by = finder_col
                    .and_then(|c| row.get(c))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let date = date_col
                    .and_then(|c| row.get(c))
                    .map(|s| format_date_cell(s))
                    .unwrap_or_default();
                out.push((
                    spec.slug,
                    WrRecordMeta {
                        area,
                        seed,
                        x,
                        z,
                        found_by,
                        date,
                    },
                ));
            }
        }
    }
    (out, has_xz)
}

fn parse_i64_cell(s: &str) -> Option<i64> {
    let t = s
        .trim()
        .trim_matches(|c: char| c == '`' || c == '"' || c == '\'' || c == '*');
    let clean: String = t.chars().filter(|c| !matches!(c, ',' | ' ' | '_')).collect();
    clean.parse::<i64>().ok()
}

fn parse_i32_cell(s: &str) -> Option<i32> {
    let t = s
        .trim()
        .trim_matches(|c: char| c == '`' || c == '"' || c == '\'' || c == '*');
    let clean: String = t.chars().filter(|c| !matches!(c, ',' | ' ' | '_')).collect();
    if let Ok(v) = clean.parse::<i32>() {
        return Some(v);
    }
    clean
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v.round() as i32)
}

fn format_date_cell(s: &str) -> String {
    let t = s.trim();
    // Skip raw Excel serial dates (e.g. "46354.0") when CSV dates are human-readable
    if t.chars().all(|c| c.is_ascii_digit() || c == '.') && t.len() >= 5 {
        return String::new();
    }
    t.to_string()
}

fn match_overworld_biome(raw: &str) -> Option<&'static crate::biomes::BiomeSpec> {
    let cleaned = raw
        .trim()
        .trim_matches(|c: char| c == '*' || c == '`' || c == '"' || c == '\'')
        .split('(')
        .next()
        .unwrap_or("")
        .trim();
    if cleaned.is_empty() {
        return None;
    }
    let spec = find_biome(cleaned).or_else(|| {
        let low = cleaned.to_ascii_lowercase();
        ALL_BIOMES
            .iter()
            .find(|b| b.name.eq_ignore_ascii_case(&low))
    })?;
    if spec.dim == DIM_OVERWORLD {
        Some(spec)
    } else {
        None
    }
}

fn parse_area_u64(s: &str) -> Option<u64> {
    let trimmed = s.trim().trim_matches(|c: char| c == '*' || c == '`' || c == '"' || c == '\'');
    if trimmed.is_empty() {
        return None;
    }
    // Fast exact path for integers or scientific notation (e.g. XLSX `1.195188368E9` or CSV `1,195,188,368`)
    let no_commas: String = trimmed
        .chars()
        .filter(|c| !matches!(c, ',' | '_' | ' '))
        .collect();
    if let Ok(v) = no_commas.parse::<u64>() {
        return Some(v);
    }
    if let Ok(v) = no_commas.parse::<f64>() {
        if v.is_finite() && v > 0.0 {
            return Some(v.round() as u64);
        }
    }
    let cleaned: String = no_commas
        .chars()
        .filter(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-'))
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    cleaned
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.round() as u64)
}

/// Multi-sheet `.xlsx` scanner using `unzip -p` (zero external Rust dependencies).
fn scan_xlsx_file(path: &Path, include_ai: bool) -> Result<WrSyncReport, String> {
    let workbook_xml = unzip_entry(path, "xl/workbook.xml")?;
    let rels_xml = unzip_entry(path, "xl/_rels/workbook.xml.rels")?;
    let shared_strings = unzip_entry(path, "xl/sharedStrings.xml")
        .map(|xml| parse_xlsx_shared_strings(&xml))
        .unwrap_or_default();

    let rel_map = parse_xlsx_rels(&rels_xml);
    let sheets = parse_xlsx_sheet_list(&workbook_xml);
    if sheets.is_empty() {
        return Err(format!("No sheets found inside {}", path.display()));
    }

    let mut merged: HashMap<(&'static str, bool, bool), WrRecordMeta> = HashMap::new();
    let mut tabs_scanned = 0usize;
    let mut rows_matched = 0usize;

    for (name, rid) in &sheets {
        let classified = classify_tab_name(name);
        // Google Sheets exports duplicate >31-char tab names (like "AI Assisted - Overworld Large Biomes at 0,0")
        // as "Sheet10"; infer their bucket from columns + median biome area when `include_ai` is enabled.
        let is_generic_sheet = name.starts_with("Sheet")
            && name.len() > 5
            && name[5..].chars().all(|c| c.is_ascii_digit());
        if classified.is_none() && !(is_generic_sheet && include_ai) {
            continue;
        }
        if let Some((_, _, true)) = classified {
            if !include_ai {
                continue;
            }
        }
        let Some(target) = rel_map.get(rid.as_str()) else {
            continue;
        };
        let entry_path = if target.starts_with("xl/") {
            target.clone()
        } else {
            format!("xl/{}", target.trim_start_matches('/'))
        };
        let Ok(sheet_xml) = unzip_entry(path, &entry_path) else {
            continue;
        };
        let rows = parse_xlsx_sheet_rows(&sheet_xml, &shared_strings);
        let (entries, has_xz) = parse_table_rows(&rows);
        if !entries.is_empty() {
            let (large, origin) = match classified {
                Some((l, o, _)) => (l, o),
                None => infer_bucket_from_entries(name, &entries, has_xz),
            };
            tabs_scanned += 1;
            rows_matched += entries.len();
            for (slug, mut rec) in entries {
                if origin {
                    rec.x = Some(0);
                    rec.z = Some(0);
                }
                merged
                    .entry((slug, large, origin))
                    .and_modify(|cur| {
                        if rec.area > cur.area {
                            *cur = rec.clone();
                        }
                    })
                    .or_insert(rec);
            }
        }
    }

    if tabs_scanned == 0 {
        return Err(format!(
            "No Overworld sheets matched inside {}. Expected tabs named like \"Overworld Large Biomes\".",
            path.display()
        ));
    }

    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workbook.xlsx");
    apply_merged_wrs(format!("{fname} ({tabs_scanned} sheets)"), tabs_scanned, rows_matched, merged)
}

fn unzip_entry(zip_path: &Path, entry: &str) -> Result<String, String> {
    let out = Command::new("unzip")
        .arg("-p")
        .arg(zip_path)
        .arg(entry)
        .output()
        .map_err(|e| format!("Failed to invoke unzip (needed for .xlsx): {e}"))?;
    if !out.status.success() {
        return Err(format!("Missing {entry} in {}", zip_path.display()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn xml_attr<'a>(tag: &'a str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let idx = tag.find(&needle)?;
    let rest = &tag[idx + needle.len()..];
    let end = rest.find('"')?;
    Some(xml_unescape(&rest[..end]))
}

fn xml_unescape(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn parse_xlsx_rels(xml: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("<Relationship ") {
        let after = &rest[pos..];
        let Some(end) = after.find('>') else {
            break;
        };
        let tag = &after[..end];
        if let (Some(id), Some(target)) = (xml_attr(tag, "Id"), xml_attr(tag, "Target")) {
            map.insert(id, target);
        }
        rest = &after[end + 1..];
    }
    map
}

fn parse_xlsx_sheet_list(xml: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("<sheet ") {
        let after = &rest[pos..];
        let Some(end) = after.find('>') else {
            break;
        };
        let tag = &after[..end];
        if let (Some(name), Some(rid)) = (xml_attr(tag, "name"), xml_attr(tag, "r:id")) {
            out.push((name, rid));
        }
        rest = &after[end + 1..];
    }
    out
}

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("<si") {
        let after = &rest[pos..];
        let Some(end) = after.find("</si>") else {
            break;
        };
        let block = &after[..end];
        let mut s = String::new();
        let mut sub = block;
        while let Some(tp) = sub.find("<t") {
            let ta = &sub[tp..];
            let Some(gt) = ta.find('>') else {
                break;
            };
            let content = &ta[gt + 1..];
            let Some(te) = content.find("</t>") else {
                break;
            };
            s.push_str(&xml_unescape(&content[..te]));
            sub = &content[te + 4..];
        }
        out.push(s);
        rest = &after[end + 5..];
    }
    out
}

fn xlsx_col_index(cell_ref: &str) -> usize {
    let mut col = 0usize;
    for b in cell_ref.bytes() {
        if b.is_ascii_alphabetic() {
            col = col * 26 + ((b.to_ascii_uppercase() - b'A') as usize + 1);
        } else {
            break;
        }
    }
    col.saturating_sub(1)
}

fn parse_xlsx_sheet_rows(xml: &str, shared: &[String]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut rest = xml;
    while let Some(rpos) = rest.find("<row ") {
        let ra = &rest[rpos..];
        let Some(rend) = ra.find("</row>") else {
            break;
        };
        let rblock = &ra[..rend];
        let mut row: Vec<String> = Vec::new();
        let mut sub = rblock;
        while let Some(cpos) = sub.find("<c ") {
            let ca = &sub[cpos..];
            let Some(cgt) = ca.find('>') else {
                break;
            };
            let tag = &ca[..cgt];
            let self_closing = tag.ends_with('/');
            let col = xml_attr(tag, "r")
                .map(|r| xlsx_col_index(&r))
                .unwrap_or(row.len());
            let ctype = xml_attr(tag, "t").unwrap_or_default();
            let (val, next_sub) = if self_closing {
                (String::new(), &ca[cgt + 1..])
            } else {
                let Some(cend) = ca.find("</c>") else {
                    break;
                };
                let body = &ca[cgt + 1..cend];
                let v = if ctype == "inlineStr" {
                    extract_tag_text(body, "<t", "</t>").unwrap_or_default()
                } else {
                    let raw = extract_tag_text(body, "<v", "</v>").unwrap_or_default();
                    if ctype == "s" {
                        raw.parse::<usize>()
                            .ok()
                            .and_then(|idx| shared.get(idx))
                            .cloned()
                            .unwrap_or_default()
                    } else {
                        raw
                    }
                };
                (v, &ca[cend + 4..])
            };
            if col >= row.len() {
                row.resize(col + 1, String::new());
            }
            row[col] = val;
            sub = next_sub;
        }
        if row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(row);
        }
        rest = &ra[rend + 6..];
    }
    rows
}

fn extract_tag_text(xml: &str, open_prefix: &str, close_tag: &str) -> Option<String> {
    let pos = xml.find(open_prefix)?;
    let after = &xml[pos..];
    let gt = after.find('>')?;
    let body = &after[gt + 1..];
    let end = body.find(close_tag)?;
    Some(xml_unescape(&body[..end]))
}

fn apply_merged_wrs(
    source: String,
    tabs_scanned: usize,
    rows_matched: usize,
    merged: HashMap<(&'static str, bool, bool), WrRecordMeta>,
) -> Result<WrSyncReport, String> {
    let mut changes = Vec::new();
    let mut unchanged = 0usize;
    let mut meta_guard = meta_map().write().ok();

    for ((slug, large, origin), rec) in merged {
        let Some(spec) = find_biome(slug) else {
            continue;
        };
        let old_area = spec.wr_target(large, origin);
        set_wr_override(slug, large, origin, rec.area);
        if let Some(ref mut m) = meta_guard {
            m.insert((slug, large, origin), rec.clone());
        }
        if rec.area != old_area {
            changes.push(WrChange {
                biome_name: spec.name,
                slug,
                large,
                origin,
                old_area,
                new_area: rec.area,
            });
        } else {
            unchanged += 1;
        }
    }
    drop(meta_guard);

    changes.sort_by(|a, b| {
        let ra = a.new_area as f64 / a.old_area.max(1) as f64;
        let rb = b.new_area as f64 / b.old_area.max(1) as f64;
        rb.total_cmp(&ra)
    });

    save_persisted_wrs()?;

    Ok(WrSyncReport {
        source,
        tabs_scanned,
        rows_matched,
        changes,
        unchanged,
    })
}

/// Open a native Linux file picker (`zenity` / `kdialog`) for `.xlsx` / `.csv` / `.tsv` / `.md`.
pub fn pick_spreadsheet_file() -> Option<String> {
    if let Ok(out) = Command::new("zenity")
        .args([
            "--file-selection",
            "--title=Select WR Spreadsheet (.xlsx, .csv, .tsv)",
            "--file-filter=Spreadsheets | *.xlsx *.csv *.tsv *.txt *.md",
            "--file-filter=All files | *",
        ])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !p.is_empty() {
                return Some(p);
            }
        }
    }
    if let Ok(out) = Command::new("kdialog")
        .args([
            "--getopenfilename",
            ".",
            "*.xlsx *.csv *.tsv *.txt *.md|Spreadsheets",
        ])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !p.is_empty() {
                return Some(p);
            }
        }
    }
    None
}
