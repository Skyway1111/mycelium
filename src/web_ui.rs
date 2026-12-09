//! Zero-dependency HTTP dashboards: live `fleet --http`, `ulb hunt --http`, and the standalone
//! multi-pod / log aggregator (`mycelium dashboard`).
//!
//! Fleet routes: `/` tabbed Overall / (0,0) dashboard, `/api/catalog` biome specs and WR targets,
//! `/api/config` data sources, `/api/status` live snapshot JSON, `/api/log` durable finds log.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::biomes::ALL_BIOMES;
use crate::engine_control::LiveSearchSnapshot;
use crate::mc_verify::DIM_OVERWORLD;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");
const ULB_DASHBOARD_HTML: &str = include_str!("ulb_dashboard.html");

type Reply = (&'static str, &'static str, Vec<u8>);
const HTML: &str = "text/html; charset=utf-8";
const JSON: &str = "application/json; charset=utf-8";
const TEXT: &str = "text/plain; charset=utf-8";

fn ok(ctype: &'static str, body: impl Into<Vec<u8>>) -> Reply {
    ("200 OK", ctype, body.into())
}

fn not_found() -> Reply {
    ("404 Not Found", TEXT, b"Not Found\n".to_vec())
}

fn file_or(path: &str, missing: &[u8]) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|_| missing.to_vec())
}

pub fn catalog_json() -> String {
    let mut j = String::from("[");
    for (i, b) in ALL_BIOMES.iter().filter(|b| b.dim == DIM_OVERWORLD).enumerate() {
        let _ = write!(
            j,
            "{}{{\"slug\":\"{}\",\"name\":\"{}\",\"id\":{},\"y\":{},\"wr_sb\":{},\"wr_sb_00\":{},\"wr_lb\":{},\"wr_lb_00\":{}}}",
            if i > 0 { "," } else { "" },
            b.slug, json_escape(b.name), b.id, b.sample_y, b.wr_sb, b.wr_sb_00, b.wr_lb, b.wr_lb_00
        );
    }
    j.push(']');
    j
}

/// `/api/status` JSON of a fleet snapshot (biomes sorted by % of WR, best first).
pub fn snapshot_json(s: &LiveSearchSnapshot, hourly_rate: f64) -> String {
    let mut j = String::with_capacity(24576);
    let _ = write!(
        j,
        "{{\"elapsed_secs\":{:.2},\"large_biomes\":{},\"unbounded\":{},\"hourly_rate\":{:.4},\"est_spend\":{:.4},\"tot_raw\":{},\"agg_bps\":{:.3},\"populated\":{},\"total_biomes\":{},\"wr_broken\":{},\"orig_populated\":{},\"orig_wr_broken\":{},\"crt_total\":{},\"verified_total\":{},\"cpu_dropped\":{},\"gpus\":[",
        s.elapsed_secs, s.large_biomes, s.unbounded, hourly_rate, hourly_rate * s.elapsed_secs / 3600.0, s.tot_raw, s.agg_bps,
        s.populated, s.total_biomes, s.wr_broken, s.orig_populated, s.orig_wr_broken, s.crt_total, s.verified_total, s.cpu_dropped
    );
    for (i, g) in s.gpus.iter().enumerate() {
        let _ = write!(
            j,
            "{}{{\"id\":{},\"name\":\"{}\",\"cus\":{},\"bps\":{:.2},\"raw_seeds\":{},\"active_channel\":\"{}\",\"replays\":{}}}",
            if i > 0 { "," } else { "" }, g.id, json_escape(&g.name), g.cus, g.bps, g.raw_seeds, g.active_channel, g.replays
        );
    }
    j.push_str("],\"channels\":[");
    for (i, c) in s.channels.iter().enumerate() {
        let _ = write!(
            j,
            "{}{{\"name\":\"{}\",\"raw_seeds\":{},\"active_gpus\":{},\"biomes_count\":{}}}",
            if i > 0 { "," } else { "" }, c.name, c.raw_seeds, c.active_gpus, c.biomes_count
        );
    }
    j.push_str("],\"biomes\":[");
    let mut rows: Vec<_> = s.biomes.iter().collect();
    rows.sort_by(|a, b| (b.area > 0).cmp(&(a.area > 0)).then(b.pct.total_cmp(&a.pct)));
    for (i, r) in rows.iter().enumerate() {
        let _ = write!(
            j,
            "{}{{\"slug\":\"{}\",\"name\":\"{}\",\"y\":{},\"area\":{},\"wr\":{},\"pct\":{:.2},\"seed\":\"{}\",\"x\":{},\"z\":{},\"t\":{:.1},\"is_wr\":{},\"wr_orig\":{},\"orig_y\":{},\"orig_area\":{},\"orig_pct\":{:.2},\"orig_seed\":\"{}\",\"orig_t\":{:.1},\"orig_is_wr\":{}}}",
            if i > 0 { "," } else { "" },
            r.slug, json_escape(&r.name), r.y, r.area, r.wr, r.pct, r.seed, r.x, r.z, r.found_at_secs, r.is_wr,
            r.wr_orig, r.orig_y, r.orig_area, r.orig_pct, r.orig_seed, r.orig_found_at_secs, r.orig_is_wr
        );
    }
    j.push_str("],\"events\":[");
    for (i, e) in s.events.iter().enumerate() {
        let _ = write!(
            j,
            "{}{{\"name\":\"{}\",\"area\":{},\"pct\":{:.2},\"seed\":\"{}\",\"x\":{},\"z\":{},\"t\":{:.1},\"is_wr\":{}}}",
            if i > 0 { "," } else { "" }, json_escape(&e.name), e.area, e.pct, e.seed, e.x, e.z, e.t, e.is_wr
        );
    }
    j.push_str("]}");
    j
}

fn read_request_path(stream: &mut TcpStream) -> String {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut req_buf = [0u8; 2048];
    let n = stream.read(&mut req_buf).unwrap_or(0);
    let req = String::from_utf8_lossy(&req_buf[..n]);
    let path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
    path.split('?').next().unwrap_or("/").to_string()
}

fn respond(mut stream: TcpStream, route: &impl Fn(&str) -> Reply) {
    let (status, ctype, body) = route(&read_request_path(&mut stream));
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status, ctype, body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
}

/// Serves `route` on `bind_addr` from a background thread until `stop` is set.
fn spawn_server(bind_addr: &str, stop: Arc<AtomicBool>, route: impl Fn(&str) -> Reply + Send + 'static) -> Result<thread::JoinHandle<()>, String> {
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("Failed to bind HTTP dashboard on {}: {}", bind_addr, e))?;
    listener.set_nonblocking(true).map_err(|e| format!("Failed to set nonblocking listener: {}", e))?;
    Ok(thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => respond(stream, &route),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(60)),
                Err(_) => thread::sleep(Duration::from_millis(100)),
            }
        }
    }))
}

pub fn spawn_http_server<F>(bind_addr: String, out_path: String, stop: Arc<AtomicBool>, snapshot_json: Arc<F>) -> Result<thread::JoinHandle<()>, String>
where
    F: Fn() -> String + Send + Sync + 'static,
{
    let catalog = catalog_json();
    let config = "{\"default_large\":true,\"sources\":[{\"label\":\"local\",\"url\":\"\",\"kind\":\"pod\"}]}";
    spawn_server(&bind_addr, stop, move |path| match path {
        "/" | "/index.html" => ok(HTML, DASHBOARD_HTML),
        "/api/catalog" => ok(JSON, catalog.clone()),
        "/api/config" => ok(JSON, config),
        "/api/status" => ok(JSON, snapshot_json()),
        "/api/log" => ok(TEXT, file_or(&out_path, b"(no verified finds logged yet)\n")),
        "/health" => ok(TEXT, "ok\n"),
        _ => not_found(),
    })
}

pub fn spawn_ulb_http_server<F>(bind_addr: String, out_path: String, stop: Arc<AtomicBool>, snapshot_json: Arc<F>) -> Result<thread::JoinHandle<()>, String>
where
    F: Fn() -> String + Send + Sync + 'static,
{
    spawn_server(&bind_addr, stop, move |path| match path {
        "/" | "/index.html" => ok(HTML, ULB_DASHBOARD_HTML),
        "/api/status" => ok(JSON, snapshot_json()),
        "/api/log" => ok(TEXT, file_or(&out_path, b"(no verified ULB hits logged yet)\n")),
        "/health" => ok(TEXT, "ok\n"),
        _ => not_found(),
    })
}

pub fn spawn_lava_http_server<F>(bind_addr: String, out_path: String, stop: Arc<AtomicBool>, snapshot_json: Arc<F>) -> Result<thread::JoinHandle<()>, String>
where
    F: Fn() -> String + Send + Sync + 'static,
{
    use crate::lava_verify::{WR_VIDEO_LENGTH, WR_VIDEO_OPEN, WR_VIDEO_SQUARE80, WR_VIDEO_VOLUME};
    let catalog = format!(
        "[{{\"slug\":\"lava_volume\",\"name\":\"Lava Sea · Volume\",\"id\":-1,\"y\":-53,\"wr_sb\":{v},\"wr_sb_00\":0,\"wr_lb\":{v},\"wr_lb_00\":0}},\
          {{\"slug\":\"lava_open\",\"name\":\"Lava Sea · Open Lava\",\"id\":-2,\"y\":-53,\"wr_sb\":{o},\"wr_sb_00\":0,\"wr_lb\":{o},\"wr_lb_00\":0}},\
          {{\"slug\":\"lava_length\",\"name\":\"Lava Sea · Length\",\"id\":-3,\"y\":-53,\"wr_sb\":{l},\"wr_sb_00\":0,\"wr_lb\":{l},\"wr_lb_00\":0}},\
          {{\"slug\":\"lava_square80\",\"name\":\"Lava Sea · >=80% Square\",\"id\":-4,\"y\":-53,\"wr_sb\":{q},\"wr_sb_00\":0,\"wr_lb\":{q},\"wr_lb_00\":0}}]",
        v = WR_VIDEO_VOLUME,
        o = WR_VIDEO_OPEN,
        l = WR_VIDEO_LENGTH as u64,
        q = WR_VIDEO_SQUARE80 as u64,
    );
    let config = "{\"default_large\":false,\"sources\":[{\"label\":\"lava\",\"url\":\"\",\"kind\":\"pod\"}]}";
    spawn_server(&bind_addr, stop, move |path| match path {
        "/" | "/index.html" => ok(HTML, DASHBOARD_HTML),
        "/api/catalog" => ok(JSON, catalog.clone()),
        "/api/config" => ok(JSON, config),
        "/api/status" => ok(JSON, snapshot_json()),
        "/api/log" => ok(TEXT, file_or(&out_path, b"(no verified lava hits logged yet)\n")),
        "/health" => ok(TEXT, "ok\n"),
        _ => not_found(),
    })
}

/// Standalone multi-pod & local-log aggregator web dashboard (`mycelium dashboard`).
pub fn run_dashboard_server(bind_addr: &str, pods: &[(String, String)], logs: &[(String, String)], default_large: bool) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("Failed to bind dashboard on {}: {}", bind_addr, e))?;
    let catalog = catalog_json();
    let sources: Vec<String> = pods
        .iter()
        .map(|(label, url)| format!("{{\"label\":\"{}\",\"url\":\"{}\",\"kind\":\"pod\"}}", json_escape(label), json_escape(url)))
        .chain(logs.iter().enumerate().map(|(i, (label, _))| format!("{{\"label\":\"{}\",\"url\":\"/api/local-log/{}\",\"kind\":\"log\"}}", json_escape(label), i)))
        .collect();
    let config = format!("{{\"default_large\":{},\"sources\":[{}]}}", default_large, sources.join(","));
    println!("[DASHBOARD] Listening on http://{} ({} pod(s), {} local log(s))", bind_addr, pods.len(), logs.len());
    let route = |path: &str| match path {
        "/" | "/index.html" => ok(HTML, DASHBOARD_HTML),
        "/api/catalog" => ok(JSON, catalog.clone()),
        "/api/config" => ok(JSON, config.clone()),
        "/health" => ok(TEXT, "ok\n"),
        p => match p.strip_prefix("/api/local-log/").map(str::parse::<usize>) {
            Some(Ok(i)) => logs.get(i).map_or_else(not_found, |(_, path)| ok(TEXT, file_or(path, b"(log file empty or unreadable)\n"))),
            Some(Err(_)) => ("400 Bad Request", TEXT, b"Bad Request\n".to_vec()),
            None => not_found(),
        },
    };
    for stream in listener.incoming().flatten() {
        respond(stream, &route);
    }
    Ok(())
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
