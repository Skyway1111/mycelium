//! Zero-dependency live HTTP web dashboard for `mycelium fleet` (`--http 0.0.0.0:8080`)
//! and standalone multi-pod / log aggregator (`mycelium dashboard`).
//! Serves:
//!   GET /           -> Tabbed Overall / (0,0) Origin 56-biome records dashboard with expandable per-biome history
//!   GET /api/catalog-> All 56 Overworld biome specs & official WR targets (single source of truth from `biomes.rs`)
//!   GET /api/config -> Configured pod / local log sources for the dashboard frontend
//!   GET /api/status -> Live JSON snapshot of aggregate throughput, per-GPU telemetry, all 56 biomes, recent finds
//!   GET /api/log    -> Full durable fleet finds log (`text/plain`)

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::biomes::ALL_BIOMES;
use crate::mc_verify::DIM_OVERWORLD;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

pub fn catalog_json() -> String {
    let mut j = String::with_capacity(8192);
    j.push('[');
    let mut first = true;
    for b in ALL_BIOMES.iter().filter(|b| b.dim == DIM_OVERWORLD) {
        if !first {
            j.push(',');
        }
        first = false;
        j.push_str(&format!(
            "{{\"slug\":\"{}\",\"name\":\"{}\",\"id\":{},\"y\":{},\"wr_sb\":{},\"wr_sb_00\":{},\"wr_lb\":{},\"wr_lb_00\":{}}}",
            b.slug,
            json_escape(b.name),
            b.id,
            b.sample_y,
            b.wr_sb,
            b.wr_sb_00,
            b.wr_lb,
            b.wr_lb_00
        ));
    }
    j.push(']');
    j
}

fn write_http(mut stream: TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status,
        ctype,
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn read_request_path(stream: &mut TcpStream) -> String {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut req_buf = [0u8; 2048];
    let n = stream.read(&mut req_buf).unwrap_or(0);
    let req = String::from_utf8_lossy(&req_buf[..n]);
    let path = req
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/");
    path.split('?').next().unwrap_or("/").to_string()
}

pub fn spawn_http_server<F>(
    bind_addr: String,
    out_path: String,
    stop_flag: Arc<AtomicBool>,
    snapshot_json: Arc<F>,
) -> Result<thread::JoinHandle<()>, String>
where
    F: Fn() -> String + Send + Sync + 'static,
{
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Failed to bind HTTP dashboard on {}: {}", bind_addr, e))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to set nonblocking listener: {}", e))?;

    let catalog = catalog_json().into_bytes();
    let config = b"{\"default_large\":true,\"sources\":[{\"label\":\"local\",\"url\":\"\",\"kind\":\"pod\"}]}".to_vec();

    Ok(thread::spawn(move || {
        while !stop_flag.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let clean_path = read_request_path(&mut stream);
                    let (status, ctype, body): (&str, &str, Vec<u8>) = match clean_path.as_str() {
                        "/" | "/index.html" => ("200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.as_bytes().to_vec()),
                        "/api/catalog" => ("200 OK", "application/json; charset=utf-8", catalog.clone()),
                        "/api/config" => ("200 OK", "application/json; charset=utf-8", config.clone()),
                        "/api/status" => ("200 OK", "application/json; charset=utf-8", snapshot_json().into_bytes()),
                        "/api/log" => {
                            let content = std::fs::read(&out_path)
                                .unwrap_or_else(|_| b"(no verified finds logged yet)\n".to_vec());
                            ("200 OK", "text/plain; charset=utf-8", content)
                        }
                        "/health" => ("200 OK", "text/plain; charset=utf-8", b"ok\n".to_vec()),
                        _ => ("404 Not Found", "text/plain; charset=utf-8", b"Not Found\n".to_vec()),
                    };
                    write_http(stream, status, ctype, &body);
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(60));
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }))
}

/// Standalone multi-pod & local-log aggregator web dashboard (`mycelium dashboard`).
pub fn run_dashboard_server(
    bind_addr: &str,
    pods: &[(String, String)],
    logs: &[(String, String)],
    default_large: bool,
) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("Failed to bind dashboard on {}: {}", bind_addr, e))?;

    let catalog = catalog_json().into_bytes();
    let mut cfg = format!("{{\"default_large\":{},\"sources\":[", default_large);
    let mut first = true;
    for (label, url) in pods {
        if !first {
            cfg.push(',');
        }
        first = false;
        cfg.push_str(&format!(
            "{{\"label\":\"{}\",\"url\":\"{}\",\"kind\":\"pod\"}}",
            json_escape(label),
            json_escape(url)
        ));
    }
    for (idx, (label, _path)) in logs.iter().enumerate() {
        if !first {
            cfg.push(',');
        }
        first = false;
        cfg.push_str(&format!(
            "{{\"label\":\"{}\",\"url\":\"/api/local-log/{}\",\"kind\":\"log\"}}",
            json_escape(label),
            idx
        ));
    }
    cfg.push_str("]}");
    let config = cfg.into_bytes();

    println!(
        "[DASHBOARD] Listening on http://{} ({} pod(s), {} local log(s))",
        bind_addr,
        pods.len(),
        logs.len()
    );

    for incoming in listener.incoming() {
        if let Ok(mut stream) = incoming {
            let clean_path = read_request_path(&mut stream);
            let (status, ctype, body): (&str, &str, Vec<u8>) = if clean_path == "/" || clean_path == "/index.html" {
                ("200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.as_bytes().to_vec())
            } else if clean_path == "/api/catalog" {
                ("200 OK", "application/json; charset=utf-8", catalog.clone())
            } else if clean_path == "/api/config" {
                ("200 OK", "application/json; charset=utf-8", config.clone())
            } else if clean_path == "/health" {
                ("200 OK", "text/plain; charset=utf-8", b"ok\n".to_vec())
            } else if let Some(rest) = clean_path.strip_prefix("/api/local-log/") {
                if let Ok(idx) = rest.parse::<usize>() {
                    if let Some((_, path)) = logs.get(idx) {
                        let content = std::fs::read(path)
                            .unwrap_or_else(|_| b"(log file empty or unreadable)\n".to_vec());
                        ("200 OK", "text/plain; charset=utf-8", content)
                    } else {
                        ("404 Not Found", "text/plain; charset=utf-8", b"Not Found\n".to_vec())
                    }
                } else {
                    ("400 Bad Request", "text/plain; charset=utf-8", b"Bad Request\n".to_vec())
                }
            } else {
                ("404 Not Found", "text/plain; charset=utf-8", b"Not Found\n".to_vec())
            };
            write_http(stream, status, ctype, &body);
        }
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

// ==================== ULB MUSHROOM WEB DASHBOARD ====================

pub fn spawn_ulb_http_server<F>(
    bind_addr: String,
    out_path: String,
    stop_flag: Arc<AtomicBool>,
    snapshot_json: Arc<F>,
) -> Result<thread::JoinHandle<()>, String>
where
    F: Fn() -> String + Send + Sync + 'static,
{
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Failed to bind HTTP dashboard on {}: {}", bind_addr, e))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to set nonblocking listener: {}", e))?;

    Ok(thread::spawn(move || {
        while !stop_flag.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                    let mut req_buf = [0u8; 2048];
                    let n = stream.read(&mut req_buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&req_buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    let clean_path = path.split('?').next().unwrap_or("/");

                    let (status, ctype, body): (&str, &str, Vec<u8>) = match clean_path {
                        "/" | "/index.html" => ("200 OK", "text/html; charset=utf-8", ULB_DASHBOARD_HTML.as_bytes().to_vec()),
                        "/api/status" => ("200 OK", "application/json; charset=utf-8", snapshot_json().into_bytes()),
                        "/api/log" => {
                            let content = std::fs::read(&out_path)
                                .unwrap_or_else(|_| b"(no verified ULB hits logged yet)\n".to_vec());
                            ("200 OK", "text/plain; charset=utf-8", content)
                        }
                        "/health" => ("200 OK", "text/plain; charset=utf-8", b"ok\n".to_vec()),
                        _ => ("404 Not Found", "text/plain; charset=utf-8", b"Not Found\n".to_vec()),
                    };

                    let header = format!(
                        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                        status,
                        ctype,
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(50));
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }))
}


const ULB_DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MYCELIUM ULB — White-Whale Mushroom Island Hunt</title>
<style>
  :root {
    --bg: #0b0e14;
    --card: #121722;
    --card2: #181f2e;
    --border: #242e42;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #22c55e;
    --gold: #f59e0b;
    --purple: #a855f7;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap { max-width: 1420px; margin: 0 auto; padding: 20px 20px 60px; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .dot {
    width: 11px; height: 11px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 12px var(--green); animation: pulse 2s infinite;
  }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.4px; }
  .sub { font-size: 12px; color: var(--muted); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  button, select, a.btn {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 13px; outline: none;
    text-decoration: none; cursor: pointer; font-weight: 600;
  }
  button:hover, a.btn:hover { border-color: var(--accent); }
  .stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }
  .stat {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px;
  }
  .stat.wr-box { border-color: rgba(245, 158, 11, 0.55); background: linear-gradient(135deg, #1b1710, #121722); }
  .stat .k { font-size: 11px; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); }
  .stat .v { font-size: 24px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .stat .s { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .wr-banner {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 18px; margin-bottom: 16px;
  }
  .wr-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .wr-track { width: 100%; height: 12px; background: #1c2434; border-radius: 999px; overflow: hidden; }
  .wr-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #a855f7, #f59e0b); border-radius: 999px; transition: width 0.4s; }
  .gpus {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }
  .gpu {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; display: flex; justify-content: space-between; align-items: center; gap: 10px;
  }
  .gpu .name { font-weight: 600; font-size: 13px; }
  .gpu .meta { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .gpu .rate { text-align: right; font-weight: 700; color: var(--accent); font-size: 16px; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .funnel {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 8px; margin-bottom: 18px;
  }
  .fstep {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px;
  }
  .fstep .k { font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .fstep .v { font-size: 16px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .fstep .s { font-size: 11px; color: var(--muted); }
  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.3);
  }
  .pill.wr { background: rgba(245,158,11,0.2); color: #fbbf24; border-color: rgba(245,158,11,0.55); }
  .pill.monster { background: rgba(168,85,247,0.2); color: #c084fc; border-color: rgba(168,85,247,0.5); }
  .pill.ok { background: rgba(34,197,94,0.14); color: #4ade80; border-color: rgba(34,197,94,0.35); }
  .panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
  }
  .panel-hd {
    padding: 12px 16px; border-bottom: 1px solid var(--border);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
  }
  .panel-hd h2 { margin: 0; font-size: 14px; letter-spacing: 0.4px; text-transform: uppercase; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th {
    text-align: left; padding: 9px 12px; font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.5px; color: var(--muted); background: rgba(255,255,255,0.02);
    border-bottom: 1px solid var(--border);
  }
  td { padding: 9px 12px; border-bottom: 1px solid rgba(36,46,66,0.6); font-variant-numeric: tabular-nums; }
  tr:hover td { background: rgba(56,189,248,0.04); }
  tr.is-wr td { background: rgba(245,158,11,0.08); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
  .copy { cursor: pointer; padding: 2px 6px; border-radius: 5px; border: 1px solid transparent; }
  .copy:hover { background: var(--card2); border-color: var(--border); }
  .toast {
    position: fixed; bottom: 20px; right: 20px; background: var(--card2); border: 1px solid var(--accent);
    color: var(--text); padding: 8px 14px; border-radius: 8px; font-size: 13px; opacity: 0;
    pointer-events: none; transition: opacity 0.2s;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <div class="dot" id="dot"></div>
      <div>
        <h1>MYCELIUM ULB — White-Whale Mushroom Island Hunter</h1>
        <div class="sub" id="subline">Connecting...</div>
      </div>
    </div>
    <div class="controls">
      <select id="intervalSel">
        <option value="5000" selected>Refresh: 5s</option>
        <option value="15000">Refresh: 15s</option>
        <option value="30000">Refresh: 30s</option>
        <option value="60000">Refresh: 60s</option>
        <option value="0">Manual</option>
      </select>
      <button onclick="refresh()">Refresh Now</button>
      <button onclick="exportMergedLog()">Export All Hits</button>
      <a class="btn" href="/api/log" target="_blank">Local Log</a>
    </div>
  </div>

  <div class="stats" id="stats"></div>

  <div class="wr-banner" id="wrBanner"></div>

  <div class="gpus" id="gpus"></div>

  <div class="funnel" id="funnel"></div>

  <div class="panel">
    <div class="panel-hd">
      <h2>Verified ULB Mushroom Islands (Exact 1:4 Flood-Fill)</h2>
      <span class="sub" id="hitCount">0 verified</span>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Exact Area</th>
            <th>% of WR</th>
            <th>Dims (blocks)</th>
            <th>Seed (click to copy)</th>
            <th>Centroid /tp (click to copy)</th>
            <th>CRT / Node</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
  </div>
</div>
<div class="toast" id="toast"></div>

<script>
const WR_TARGET = 211308216;
let MERGED = null;
let timer = null;

function fmtSeeds(n) {
  if (n >= 1e15) return (n / 1e15).toFixed(3) + ' Q';
  if (n >= 1e12) return (n / 1e12).toFixed(3) + ' T';
  if (n >= 1e9)  return (n / 1e9).toFixed(2) + ' B';
  if (n >= 1e6)  return (n / 1e6).toFixed(2) + ' M';
  return n.toLocaleString();
}
function fmtArea(n) {
  if (!n) return '-';
  return (n / 1e6).toFixed(3) + ' M';
}
function fmtTime(s) {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  if (h > 0) return `${h}h ${m}m ${sec}s`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}
function copyText(txt, label) {
  navigator.clipboard.writeText(txt).then(() => {
    const t = document.getElementById('toast');
    t.textContent = `Copied ${label}: ${txt}`;
    t.classList.add('show');
    setTimeout(() => t.classList.remove('show'), 1800);
  });
}
function exportMergedLog() {
  if (!MERGED) return;
  const lines = MERGED.hits.map(h => `${h.tag} ${h.seed} ${h.x} ${h.z} ${h.area} ${h.w}x${h.h} # ${h.node} A=${h.a04} B=${h.b04} C=${h.coll}`);
  const blob = new Blob([(lines.join('\n') || '# no verified hits yet') + '\n'], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'ulb_cluster_hits.log';
  a.click();
}

function mergeCluster(nodes, failedPeers) {
  const allGpus = [];
  const allHits = [];
  const seenParts = new Set();
  const seenS0 = new Set();
  const startSeeds = new Set();
  let overlapErr = false;

  let agg_bps = 0, tot_raw = 0, tot_cr = 0, tot_0a = 0, tot_a01 = 0, tot_ela = 0;
  let tot_pairs = 0, tot_crt = 0, replays = 0, best_est = 0, best_exact = 0;
  let hourly_rate = 0, est_spend = 0, max_elapsed = 0;

  for (const n of nodes) {
    const nodeName = n.node || 'pod0';
    if (n.start_seed) startSeeds.add(String(n.start_seed));
    agg_bps += n.agg_bps || 0;
    tot_raw += n.tot_raw || 0;
    tot_cr += n.tot_cr || 0;
    tot_0a += n.tot_0a || 0;
    tot_a01 += n.tot_a01 || 0;
    tot_ela += n.tot_ela || 0;
    tot_pairs += n.tot_pairs || 0;
    tot_crt += n.tot_crt || 0;
    replays += n.replays || 0;
    best_est = Math.max(best_est, n.best_est || 0);
    best_exact = Math.max(best_exact, n.best_exact || 0);
    hourly_rate += n.hourly_rate || 0;
    est_spend += n.est_spend || 0;
    max_elapsed = Math.max(max_elapsed, n.elapsed_secs || 0);

    for (const g of (n.gpus || [])) {
      if (seenParts.has(g.partition) || seenS0.has(g.part_start_hex)) overlapErr = true;
      seenParts.add(g.partition);
      seenS0.add(g.part_start_hex);
      allGpus.push({ ...g, node: nodeName });
    }
    for (const h of (n.hits || [])) {
      allHits.push({ ...h, node: nodeName });
    }
  }
  allGpus.sort((a, b) => a.partition - b.partition);
  allHits.sort((a, b) => b.area - a.area);

  const primary = nodes[0];
  const disjointOk = !overlapErr && allGpus.length > 0 && (nodes.length <= 1 || startSeeds.size === 1);
  return {
    nodeCount: nodes.length,
    failedPeers,
    preset: primary.preset,
    q_max: primary.q_max,
    min_report: primary.min_report,
    disjoint_verified: disjointOk,
    elapsed_secs: max_elapsed,
    agg_bps, tot_raw, tot_cr, tot_0a, tot_a01, tot_ela, tot_pairs, tot_crt,
    replays, best_est, best_exact, hourly_rate, est_spend,
    gpus: allGpus,
    hits: allHits,
  };
}

function render() {
  if (!MERGED) return;
  const d = MERGED;
  const disjointBadge = d.disjoint_verified
    ? `<span class="pill ok">CLUSTER AUDIT: ${d.gpus.length}/${d.gpus.length} GPUs ACROSS ${d.nodeCount} POD(S) DISJOINT (0% OVERLAP)</span>`
    : '<span class="pill wr">WARNING: PARTITION OVERLAP OR SEED MISMATCH</span>';
  const failNote = d.failedPeers > 0 ? ` · <span class="pill wr">${d.failedPeers} peer offline</span>` : '';
  document.getElementById('subline').innerHTML =
    `preset=${d.preset} · q_max=${d.q_max.toFixed(2)} · min_report=${(d.min_report/1e6).toFixed(1)}M · ${disjointBadge}${failNote} · updated ${new Date().toLocaleTimeString()}`;

  const spendHtml = d.hourly_rate > 0
    ? `<div class="stat"><div class="k">Est. Cluster Spend</div><div class="v">$${d.est_spend.toFixed(2)}</div><div class="s">$${d.hourly_rate.toFixed(2)}/hr · ${(d.agg_bps*3.6/d.hourly_rate).toFixed(0)} T/$</div></div>`
    : '';
  document.getElementById('stats').innerHTML = `
    <div class="stat"><div class="k">Cluster Speed</div><div class="v" style="color:var(--accent)">${d.agg_bps.toFixed(1)} B/s</div><div class="s">${(d.agg_bps * 3.6).toFixed(2)} T seeds/hr (${d.gpus.length} GPUs)</div></div>
    <div class="stat"><div class="k">Raw Seeds Scanned</div><div class="v">${fmtSeeds(d.tot_raw)}</div><div class="s">Partitioned 2^58/GPU</div></div>
    <div class="stat"><div class="k">Elapsed</div><div class="v">${fmtTime(d.elapsed_secs)}</div><div class="s">Replays: ${d.replays}</div></div>
    <div class="stat wr-box"><div class="k">Best Exact Verified</div><div class="v" style="color:#fbbf24">${fmtArea(d.best_exact)}</div><div class="s">Best Tier-2 est: ${fmtArea(d.best_est)}</div></div>
    <div class="stat"><div class="k">Verified Hits</div><div class="v">${d.hits.length}</div><div class="s">&ge; ${(d.min_report/1e6).toFixed(1)}M blocks&sup2;</div></div>
    ${spendHtml}
  `;

  const bestVal = Math.max(d.best_exact, d.best_est);
  const pct = (d.best_exact / WR_TARGET) * 100;
  const pctFill = Math.min(100, (bestVal / WR_TARGET) * 100);
  document.getElementById('wrBanner').innerHTML = `
    <div class="wr-head">
      <div><strong>ULB World Record Target:</strong> <span class="mono">211,308,216 blocks&sup2; (211.308 M)</span></div>
      <div class="mono" style="color:${d.best_exact > WR_TARGET ? '#fbbf24' : 'var(--accent)'}">
        Best Exact: ${d.best_exact.toLocaleString()} (${pct.toFixed(2)}% of WR)
      </div>
    </div>
    <div class="wr-track"><div class="wr-fill" style="width:${pctFill.toFixed(2)}%"></div></div>
  `;

  document.getElementById('gpus').innerHTML = d.gpus.map(g => `
    <div class="gpu">
      <div>
        <div class="name">${g.node} · GPU${g.id}: ${g.name} <span class="pill ok">P${g.partition}</span></div>
        <div class="meta">${g.cus} SMs · batches: ${g.batches.toLocaleString()} · s0=${g.part_start_hex}</div>
      </div>
      <div class="rate">${g.bps.toFixed(1)} B/s<div class="meta">${fmtSeeds(g.raw_seeds)}</div></div>
    </div>
  `).join('');

  const el = Math.max(d.elapsed_secs, 1e-6);
  document.getElementById('funnel').innerHTML = `
    <div class="fstep"><div class="k">Stage 0 Crunchy</div><div class="v">${fmtSeeds(d.tot_cr)}</div><div class="s">${d.tot_cr > 0 ? '1 in ' + Math.round(d.tot_raw / d.tot_cr).toLocaleString() : '-'}</div></div>
    <div class="fstep"><div class="k">Stage 2 0A Peaks</div><div class="v">${fmtSeeds(d.tot_0a)}</div><div class="s">${d.tot_cr > 0 ? (d.tot_0a / d.tot_cr).toFixed(2) + '/seed' : '-'}</div></div>
    <div class="fstep"><div class="k">Stage 3 A01</div><div class="v">${fmtSeeds(d.tot_a01)}</div><div class="s">${d.tot_a01 > 0 ? '1 in ' + (d.tot_0a / d.tot_a01).toFixed(1) : '-'}</div></div>
    <div class="fstep"><div class="k">Stage 4 Elite A</div><div class="v">${fmtSeeds(d.tot_ela)}</div><div class="s">${(d.tot_ela / el).toFixed(0)}/s</div></div>
    <div class="fstep"><div class="k">Stage 5 GPU Pairs</div><div class="v">${fmtSeeds(d.tot_pairs)}</div><div class="s">${(d.tot_pairs / el).toFixed(1)} pairs/s</div></div>
    <div class="fstep"><div class="k">Stage 6 CPU CRT</div><div class="v">${d.tot_crt.toLocaleString()}</div><div class="s">${(d.tot_crt / el).toFixed(2)} cands/s</div></div>
  `;

  document.getElementById('hitCount').textContent = `${d.hits.length} verified hit(s) across ${d.nodeCount} pod(s)`;
  document.getElementById('tbody').innerHTML = d.hits.length === 0
    ? `<tr><td colspan="8" style="color:var(--muted);text-align:center;padding:24px;">Hunting across ${d.gpus.length} GPU(s) on ${d.nodeCount} pod(s) — waiting for first &ge; ${(d.min_report/1e6).toFixed(1)}M ULB island...</td></tr>`
    : d.hits.map((h, i) => {
        const isWr = h.area > WR_TARGET;
        const isMonster = h.area >= 200000000;
        const p = (h.area / WR_TARGET * 100).toFixed(2);
        const tp = `/tp @s ${h.x} 120 ${h.z}`;
        const pill = isWr ? '<span class="pill wr">NEW WR!</span>'
          : (isMonster ? '<span class="pill monster">200M+ WHALE</span>' : `<span class="pill ok">${h.tag}</span>`);
        return `<tr class="${isWr ? 'is-wr' : ''}">
          <td class="mono">#${i + 1}</td>
          <td><strong>${fmtArea(h.area)}</strong><div class="sub mono">${h.area.toLocaleString()}</div></td>
          <td class="mono">${p}%</td>
          <td class="mono">${h.w.toLocaleString()} &times; ${h.h.toLocaleString()}</td>
          <td><span class="mono copy" onclick="copyText('${h.seed}','seed')">${h.seed}</span></td>
          <td><span class="mono copy" title="Click to copy ${tp}" onclick="copyText('${tp}','/tp command')">(${h.x.toLocaleString()}, ${h.z.toLocaleString()})</span></td>
          <td class="mono">${(h.a04 || h.b04 || h.coll) ? `A=${h.a04} B=${h.b04} C=${h.coll}` : 'saved log'} &middot; ${h.node}</td>
          <td>${pill}</td>
        </tr>`;
      }).join('');
}

async function refresh() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const local = await r.json();
    const urlPeers = (new URLSearchParams(window.location.search).get('peers') || '')
      .split(',').map(s => s.trim().replace(/\/+$/, '')).filter(Boolean);
    const peerList = [...new Set([...(local.peers || []), ...urlPeers])];
    const nodes = [local];
    let failedPeers = 0;
    if (peerList.length > 0) {
      const results = await Promise.allSettled(
        peerList.map(u => fetch(u + '/api/status', { cache: 'no-store' }).then(res => {
          if (!res.ok) throw new Error('HTTP ' + res.status);
          return res.json();
        }))
      );
      for (const res of results) {
        if (res.status === 'fulfilled') nodes.push(res.value);
        else failedPeers++;
      }
    }
    MERGED = mergeCluster(nodes, failedPeers);
    document.getElementById('dot').style.background = failedPeers > 0 ? 'var(--gold)' : 'var(--green)';
    render();
  } catch (e) {
    document.getElementById('dot').style.background = 'var(--red)';
    document.getElementById('subline').textContent = 'Connection error: ' + e.message;
  }
}

function resetTimer() {
  if (timer) clearInterval(timer);
  const ms = parseInt(document.getElementById('intervalSel').value, 10);
  if (ms > 0) timer = setInterval(refresh, ms);
}
document.getElementById('intervalSel').addEventListener('change', resetTimer);
refresh();
resetTimer();
</script>
</body>
</html>
"##;
