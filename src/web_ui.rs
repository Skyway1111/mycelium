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
