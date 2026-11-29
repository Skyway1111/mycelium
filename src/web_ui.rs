//! Zero-dependency live HTTP web dashboard for `mycelium hunt` (`--http 0.0.0.0:8080`).
//! Serves:
//!   GET /           -> Live auto-refreshing ULB White-Whale dashboard (per-GPU telemetry, disjoint seed ranges, WR bar, hits table)
//!   GET /api/status -> Live JSON snapshot of aggregate B/s, per-GPU partitions & rates, pipeline funnel, verified hits
//!   GET /api/log    -> Full durable verified hits log (`text/plain`)
//!   GET /health     -> `ok`

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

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
                        "/" | "/index.html" => ("200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.as_bytes().to_vec()),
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

const DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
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
      <a class="btn" href="/api/log" target="_blank">Raw Log</a>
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
            <th>CRT Scores</th>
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
let DATA = null;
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

function render() {
  if (!DATA) return;
  const d = DATA;
  const disjointBadge = d.disjoint_verified
    ? '<span class="pill ok">DISJOINT RANGES VERIFIED (0% OVERLAP)</span>'
    : '<span class="pill wr">CHECK PARTITIONS</span>';
  document.getElementById('subline').innerHTML =
    `preset=${d.preset} · q_max=${d.q_max.toFixed(2)} · min_report=${(d.min_report/1e6).toFixed(1)}M · ${d.gpus.length} GPU(s) · ${disjointBadge} · updated ${new Date().toLocaleTimeString()}`;

  const spendHtml = d.hourly_rate > 0
    ? `<div class="stat"><div class="k">Est. Cloud Spend</div><div class="v">$${d.est_spend.toFixed(2)}</div><div class="s">$${d.hourly_rate.toFixed(2)}/hr · ${(d.agg_bps*3.6/d.hourly_rate).toFixed(0)} T/$</div></div>`
    : '';
  document.getElementById('stats').innerHTML = `
    <div class="stat"><div class="k">Aggregate Speed</div><div class="v" style="color:var(--accent)">${d.agg_bps.toFixed(1)} B/s</div><div class="s">${(d.agg_bps * 3.6).toFixed(2)} T seeds/hr</div></div>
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
        <div class="name">GPU${g.id}: ${g.name} <span class="pill ok">P${g.partition}</span></div>
        <div class="meta">${g.cus} SMs · batches: ${g.batches.toLocaleString()} · range [${g.part_start_hex}..+${g.batches}]</div>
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

  const hits = [...d.hits].sort((a, b) => b.area - a.area);
  document.getElementById('hitCount').textContent = `${hits.length} verified hit(s)`;
  document.getElementById('tbody').innerHTML = hits.length === 0
    ? `<tr><td colspan="8" style="color:var(--muted);text-align:center;padding:24px;">Hunting across ${d.gpus.length} GPU(s) — waiting for first &ge; ${(d.min_report/1e6).toFixed(1)}M ULB island...</td></tr>`
    : hits.map((h, i) => {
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
          <td><span class="mono copy" onclick="copyText('${tp}','/tp command')">(${h.x.toLocaleString()}, ${h.z.toLocaleString()})</span></td>
          <td class="mono">A=${h.a04} B=${h.b04} C=${h.coll}</td>
          <td>${pill}</td>
        </tr>`;
      }).join('');
}

async function refresh() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    DATA = await r.json();
    document.getElementById('dot').style.background = 'var(--green)';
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
