//! Zero-dependency live HTTP web dashboard for `mycelium fleet` (`--http 0.0.0.0:8080`).
//! Serves:
//!   GET /           -> Live auto-refreshing 56-biome dashboard (15s/30s/60s interval, search, copy seed & /tp)
//!   GET /api/status -> Live JSON snapshot of aggregate throughput, per-GPU telemetry, all 56 biomes, recent finds
//!   GET /api/log    -> Full durable fleet finds log (`text/plain`)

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
                                .unwrap_or_else(|_| b"(no verified finds logged yet)\n".to_vec());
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
                    thread::sleep(Duration::from_millis(60));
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
<title>MYCELIUM FLEET — Live 56-Biome WR Hunt</title>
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
  button, select, input {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 13px; outline: none;
  }
  button { cursor: pointer; font-weight: 600; }
  button:hover { border-color: var(--accent); }
  .stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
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
  .gpus {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px; margin-bottom: 18px;
  }
  .gpu {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 14px; display: flex; justify-content: space-between; align-items: center;
  }
  .gpu .name { font-weight: 600; font-size: 13px; }
  .gpu .meta { font-size: 12px; color: var(--muted); }
  .gpu .rate { text-align: right; font-weight: 700; color: var(--accent); font-size: 15px; font-variant-numeric: tabular-nums; }
  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.3);
  }
  .pill.wr { background: rgba(245,158,11,0.18); color: #fbbf24; border-color: rgba(245,158,11,0.5); }
  .pill.close { background: rgba(168,85,247,0.18); color: #c084fc; border-color: rgba(168,85,247,0.45); }
  .pill.strong { background: rgba(34,197,94,0.14); color: #4ade80; border-color: rgba(34,197,94,0.35); }
  .pill.idle { background: rgba(139,155,180,0.1); color: var(--muted); border-color: var(--border); }
  .grid2 { display: grid; grid-template-columns: 1fr 340px; gap: 16px; align-items: start; }
  @media (max-width: 1080px) { .grid2 { grid-template-columns: 1fr; } }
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
    border-bottom: 1px solid var(--border); position: sticky; top: 0;
  }
  td { padding: 8px 12px; border-bottom: 1px solid rgba(36,46,66,0.6); font-variant-numeric: tabular-nums; }
  tr:hover td { background: rgba(56,189,248,0.04); }
  tr.is-wr td { background: rgba(245,158,11,0.07); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
  .bar-wrap { width: 92px; height: 7px; background: #1e2738; border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .bar { height: 100%; background: var(--accent); border-radius: 99px; }
  .bar.wr { background: linear-gradient(90deg, #f59e0b, #fde047); }
  .bar.close { background: var(--purple); }
  .bar.strong { background: var(--green); }
  .copy {
    cursor: pointer; padding: 2px 6px; border-radius: 5px; border: 1px solid transparent;
    transition: background 0.15s;
  }
  .copy:hover { background: var(--card2); border-color: var(--border); }
  .events { max-height: 760px; overflow-y: auto; padding: 8px 12px; }
  .ev {
    padding: 8px 10px; border-bottom: 1px solid rgba(36,46,66,0.6); font-size: 12px;
  }
  .ev:last-child { border-bottom: none; }
  .ev.wr { background: rgba(245,158,11,0.09); border-radius: 8px; margin-bottom: 4px; border: 1px solid rgba(245,158,11,0.3); }
  .toast {
    position: fixed; bottom: 18px; right: 18px; background: #1e293b; color: #fff;
    border: 1px solid var(--accent); padding: 8px 14px; border-radius: 8px;
    font-size: 13px; opacity: 0; pointer-events: none; transition: opacity 0.2s;
  }
  .toast.show { opacity: 1; }
  a.dl { color: var(--accent); text-decoration: none; font-size: 12px; font-weight: 600; }
  a.dl:hover { text-decoration: underline; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <div class="dot" id="dot"></div>
      <div>
        <h1>MYCELIUM FLEET — Live 56-Biome 26.3 WR Hunt</h1>
        <div class="sub" id="subline">Connecting to fleet...</div>
      </div>
    </div>
    <div class="controls">
      <select id="intervalSel">
        <option value="15000">Auto: 15s</option>
        <option value="30000" selected>Auto: 30s</option>
        <option value="60000">Auto: 60s</option>
        <option value="0">Auto: Off</option>
      </select>
      <button onclick="refresh()">Refresh Now</button>
      <a class="dl" href="/api/log" target="_blank">Download Log</a>
    </div>
  </div>

  <div class="stats" id="stats"></div>
  <div class="gpus" id="gpus"></div>

  <div class="grid2">
    <div class="panel">
      <div class="panel-hd">
        <h2>All 56 Overworld Biomes Leaderboard</h2>
        <div class="controls">
          <input id="search" type="text" placeholder="Filter biome..." oninput="render()" />
          <select id="filterMode" onchange="render()">
            <option value="all">All Biomes</option>
            <option value="wr">WRs Broken Only</option>
            <option value="50">50%+ of WR</option>
          </select>
        </div>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th>Biome</th>
              <th>Best Found</th>
              <th>WR Target</th>
              <th>Progress</th>
              <th>Seed (click to copy)</th>
              <th>Coords (copy /tp)</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody id="tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="panel">
      <div class="panel-hd">
        <h2>Recent Breakthroughs</h2>
        <span class="sub" id="evCount">0 events</span>
      </div>
      <div class="events" id="events"></div>
    </div>
  </div>
</div>
<div class="toast" id="toast">Copied!</div>

<script>
let DATA = null;
let timer = null;

function fmtArea(a) {
  if (!a || a <= 0) return '-';
  if (a >= 1e9) return (a / 1e9).toFixed(3) + 'B';
  if (a >= 1e6) return (a / 1e6).toFixed(3) + 'm';
  return (a / 1e3).toFixed(1) + 'k';
}
function fmtSeeds(n) {
  if (n >= 1e15) return (n / 1e15).toFixed(3) + 'Q';
  if (n >= 1e12) return (n / 1e12).toFixed(2) + 'T';
  if (n >= 1e9) return (n / 1e9).toFixed(1) + 'B';
  return String(n);
}
function fmtTime(s) {
  s = Math.floor(s || 0);
  const h = String(Math.floor(s / 3600)).padStart(2, '0');
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
  const sec = String(s % 60).padStart(2, '0');
  return `${h}:${m}:${sec}`;
}
function copyText(txt, label) {
  navigator.clipboard.writeText(txt).then(() => {
    const t = document.getElementById('toast');
    t.textContent = 'Copied ' + label;
    t.classList.add('show');
    setTimeout(() => t.classList.remove('show'), 1400);
  });
}

function render() {
  if (!DATA) return;
  const d = DATA;
  const modeStr = (d.large_biomes ? 'LARGE BIOMES' : 'SMALL BIOMES') + ' · ' + (d.unbounded ? 'UNBOUNDED 331×331' : 'BOUNDED ±30M (Official WR)');
  document.getElementById('subline').textContent =
    `${modeStr} · Updated ${new Date().toLocaleTimeString()} · CRT checked: ${d.crt_total.toLocaleString()} · Verified: ${d.verified_total.toLocaleString()}`;

  const spendHtml = d.hourly_rate > 0
    ? `<div class="stat"><div class="k">Est. Cloud Spend</div><div class="v">$${d.est_spend.toFixed(2)}</div><div class="s">$${d.hourly_rate.toFixed(2)}/hr rate</div></div>`
    : '';
  document.getElementById('stats').innerHTML = `
    <div class="stat"><div class="k">Aggregate Speed</div><div class="v" style="color:var(--accent)">${d.agg_bps.toFixed(1)} B/s</div><div class="s">${d.gpus.length} GPU(s) active</div></div>
    <div class="stat"><div class="k">Raw Seeds Scanned</div><div class="v">${fmtSeeds(d.tot_raw)}</div><div class="s">Zero duplicate work</div></div>
    <div class="stat"><div class="k">Elapsed</div><div class="v">${fmtTime(d.elapsed_secs)}</div><div class="s">${d.channels.length} shared channels</div></div>
    <div class="stat"><div class="k">Biomes Found</div><div class="v">${d.populated} / ${d.total_biomes}</div><div class="s">Exact MC-Measure 26.3</div></div>
    <div class="stat wr-box"><div class="k">World Records Broken</div><div class="v" style="color:#fbbf24">${d.wr_broken}</div><div class="s">Above spreadsheet WR</div></div>
    ${spendHtml}
  `;

  document.getElementById('gpus').innerHTML = d.gpus.map(g => `
    <div class="gpu">
      <div>
        <div class="name">GPU${g.id}: ${g.name}</div>
        <div class="meta">${g.cus} SMs · Channel <span class="pill">${g.active_channel}</span></div>
      </div>
      <div class="rate">${g.bps.toFixed(1)} B/s<div class="meta">${fmtSeeds(g.raw_seeds)}</div></div>
    </div>
  `).join('');

  const q = document.getElementById('search').value.trim().toLowerCase();
  const fm = document.getElementById('filterMode').value;
  const rows = d.biomes.filter(b => {
    if (q && !b.name.toLowerCase().includes(q) && !b.slug.toLowerCase().includes(q)) return false;
    if (fm === 'wr' && !b.is_wr) return false;
    if (fm === '50' && b.pct < 50) return false;
    return true;
  });

  document.getElementById('tbody').innerHTML = rows.map(b => {
    const cls = b.is_wr ? 'wr' : (b.pct >= 85 ? 'close' : (b.pct >= 50 ? 'strong' : (b.area > 0 ? '' : 'idle')));
    const statusTxt = b.is_wr ? 'NEW WR!' : (b.pct >= 85 ? 'CLOSE' : (b.pct >= 50 ? 'STRONG' : (b.area > 0 ? 'FOUND' : 'SEARCHING')));
    const w = Math.min(100, Math.max(0, b.pct));
    const seedCell = b.area > 0
      ? `<span class="mono copy" onclick="copyText('${b.seed}','seed')">${b.seed}</span>`
      : `<span class="mono" style="color:var(--muted)">-</span>`;
    const tpCmd = `/tp @s ${b.x} ${b.y === 256 ? 120 : b.y} ${b.z}`;
    const coordCell = b.area > 0
      ? `<span class="mono copy" title="Click to copy ${tpCmd}" onclick="copyText('${tpCmd}','/tp command')">(${b.x.toLocaleString()}, ${b.z.toLocaleString()})</span>`
      : `<span class="mono" style="color:var(--muted)">-</span>`;
    return `<tr class="${b.is_wr ? 'is-wr' : ''}">
      <td><strong>${b.name}</strong><div class="sub mono">${b.slug} · y=${b.y}</div></td>
      <td><strong>${fmtArea(b.area)}</strong></td>
      <td style="color:var(--muted)">${fmtArea(b.wr)}</td>
      <td><div class="bar-wrap"><div class="bar ${cls}" style="width:${w}%"></div></div><span class="mono">${b.area > 0 ? b.pct.toFixed(1)+'%' : '-'}</span></td>
      <td>${seedCell}</td>
      <td>${coordCell}</td>
      <td><span class="pill ${cls}">${statusTxt}</span></td>
    </tr>`;
  }).join('');

  document.getElementById('evCount').textContent = `${d.events.length} recent`;
  document.getElementById('events').innerHTML = d.events.length === 0
    ? '<div class="ev" style="color:var(--muted)">Waiting for first verified breakthroughs...</div>'
    : d.events.map(e => `
      <div class="ev ${e.is_wr ? 'wr' : ''}">
        <div><span class="pill ${e.is_wr ? 'wr' : 'strong'}">${e.is_wr ? 'NEW WR' : 'NEW BEST'}</span> <strong>${e.name}</strong> — <strong>${fmtArea(e.area)}</strong> (${e.pct.toFixed(1)}% WR)</div>
        <div class="sub mono" style="margin-top:3px">seed=${e.seed} @ (${e.x}, ${e.z}) · t=${fmtTime(e.t)}</div>
      </div>
    `).join('');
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
