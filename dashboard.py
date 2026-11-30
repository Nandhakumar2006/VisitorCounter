"""Enterprise Multi-Page Analytics & Livestream Console for Visitor Counter (zero extra dependencies).

View an existing output folder or launch streams directly from the UI:
    python dashboard.py --out out/ --port 8080

Run a video/RTSP stream immediately on startup:
    python dashboard.py --source data/record_20250620_190324.mp4 --config config.json --out out_live/
"""
import argparse
import json
import os
import sqlite3
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import cv2

from run import load_config
from vcount.models import load_models
from vcount.pipeline import Pipeline, run
from vcount.source import open_source
from vcount.store import Store
from vcount.vis import Visualizer


class LiveState:
    def __init__(self, out_dir: Path, config_path: str, source_label: str = ""):
        self.out_dir = out_dir
        self.config_path = config_path
        self.source_label = source_label
        self.has_stream = bool(source_label)
        self.lock = threading.Lock()
        self.latest_jpg = None
        self.status = "running" if self.has_stream else "idle"
        self.final_metrics = None
        self.error = None
        self.stop_event = None
        self.worker = None

    def set_frame(self, bgr_frame):
        h, w = bgr_frame.shape[:2]
        if w > 960:
            bgr_frame = cv2.resize(bgr_frame, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.latest_jpg = buf.tobytes()

    def get_frame(self):
        with self.lock:
            return self.latest_jpg

    def start_stream(self, source_str: str, save_vis: str = None):
        self.stop_stream()
        with self.lock:
            self.source_label = source_str
            self.has_stream = True
            self.status = "running"
            self.final_metrics = None
            self.error = None
            self.latest_jpg = None
            self.stop_event = threading.Event()
        self.worker = threading.Thread(
            target=_run_pipeline_worker,
            args=(source_str, self.config_path, str(self.out_dir), save_vis, self, self.stop_event),
            daemon=True,
        )
        self.worker.start()

    def stop_stream(self):
        if self.stop_event is not None:
            self.stop_event.set()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=5)
        with self.lock:
            if self.status == "running":
                self.status = "done"

    def finish(self, metrics, error=None):
        with self.lock:
            self.final_metrics = metrics
            self.error = error
            self.status = "error" if error else "done"


def _read_state(out_dir: Path, live: LiveState):
    db_path = out_dir / "visitors.db"
    faces, events = [], []
    if db_path.exists():
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            faces = con.execute("SELECT face_id, created_video_s, created_at FROM faces ORDER BY face_id ASC").fetchall()
            events = con.execute(
                "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
                "FROM events ORDER BY id DESC LIMIT 250"
            ).fetchall()
        except sqlite3.Error:
            pass
        finally:
            con.close()

    metrics = live.final_metrics or {}
    if not metrics:
        mp = out_dir / "metrics.json"
        if mp.exists():
            try:
                metrics = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass

    scorecard = {}
    sp = out_dir / "scorecard.json"
    if sp.exists():
        try:
            scorecard = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    inside = set()
    first_crop = {}
    for fid, ev_type, _, _, _, _, _, crop, _ in reversed(events):
        (inside.add if ev_type == "entry" else inside.discard)(fid)
        if ev_type == "entry" and fid not in first_crop:
            first_crop[fid] = crop

    visitors = [
        {
            "face_id": fid,
            "first_seen_s": vs,
            "created_at": created,
            "crop": first_crop.get(fid, ""),
            "inside": fid in inside,
        }
        for fid, vs, created in faces
    ]

    return {
        "status": live.status,
        "error": live.error,
        "has_stream": live.has_stream,
        "source": live.source_label,
        "unique_visitors": len(faces),
        "inside_now": len(inside),
        "entries": sum(1 for e in events if e[1] == "entry"),
        "exits": sum(1 for e in events if e[1] == "exit"),
        "metrics": metrics,
        "scorecard": scorecard,
        "visitors": visitors,
        "events": [
            {
                "face_id": fid,
                "event": ev_type,
                "video_time_s": vt,
                "bbox": [x1, y1, x2, y2],
                "crop": crop,
                "created_at": created,
            }
            for fid, ev_type, vt, x1, y1, x2, y2, crop, created in events
        ],
    }


def _render_shell(active_page: str) -> str:
    nav_items = [
        ("/", "live", "Live Monitor & Stream"),
        ("/visitors", "visitors", "Visitors Gallery"),
        ("/events", "events", "Event Logs"),
        ("/performance", "performance", "Performance & Scorecard"),
    ]
    nav_html = "".join(
        f'<a href="{href}" class="nav-link {"active" if key == active_page else ""}">{label}</a>'
        for href, key, label in nav_items
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SentinelCount AI — Visitor Analytics</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: #090d16;
    --surface: #111827;
    --surface-2: #161f30;
    --sidebar: #060911;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #1e293b;
    --accent: #14b8a6;
    --accent-glow: rgba(20, 184, 166, 0.16);
    --green: #10b981;
    --green-soft: rgba(16, 185, 129, 0.16);
    --rose: #f43f5e;
    --rose-soft: rgba(244, 63, 94, 0.16);
    --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'Inter', system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); display: flex; min-height: 100vh; }}
  .mono {{ font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }}

  .sidebar {{ width: 250px; background: var(--sidebar); border-right: 1px solid var(--border); padding: 24px 16px; display: flex; flex-direction: column; gap: 6px; flex-shrink: 0; }}
  .brand {{ font-size: 18px; font-weight: 800; padding: 0 10px 18px; border-bottom: 1px solid var(--border); margin-bottom: 10px; letter-spacing: -.02em; }}
  .brand span {{ color: var(--accent); }}
  .nav-link {{ display: block; color: var(--muted); text-decoration: none; padding: 11px 14px; border-radius: 10px; font-size: 13.5px; font-weight: 500; transition: 0.15s; border: 1px solid transparent; }}
  .nav-link:hover {{ background: var(--surface); color: var(--text); }}
  .nav-link.active {{ background: var(--accent-glow); color: #2dd4bf; border-color: rgba(20, 184, 166, 0.35); font-weight: 600; }}
  .sidebar-foot {{ margin-top: auto; padding: 14px 10px 0; border-top: 1px solid var(--border); font-size: 11.5px; color: var(--muted); line-height: 1.5; word-break: break-all; }}

  .main {{ flex: 1; padding: 26px 30px; overflow-y: auto; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }}
  .topbar h1 {{ margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -.02em; }}
  .pill {{ display: inline-flex; align-items: center; gap: 7px; padding: 5px 13px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: .03em; }}
  .pill.running {{ background: var(--accent-glow); color: #2dd4bf; border: 1px solid rgba(20, 184, 166, 0.4); }}
  .pill.done {{ background: var(--green-soft); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }}
  .pill.idle {{ background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }}
  .pill.error {{ background: var(--rose-soft); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.4); }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; background: currentColor; animation: pulse 1.2s infinite; }}
  .pill.done .dot, .pill.idle .dot, .pill.error .dot {{ animation: none; }}
  @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.25; }} }}

  .stream-bar {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; margin-bottom: 18px; }}
  .stream-bar input {{ flex: 1; min-width: 240px; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px; font-size: 13px; outline: none; }}
  .stream-bar input:focus {{ border-color: var(--accent); }}
  .btn {{ border: none; border-radius: 8px; padding: 9px 16px; font-size: 13px; font-weight: 600; cursor: pointer; transition: 0.15s; }}
  .btn-start {{ background: var(--accent); color: #042f2e; }}
  .btn-start:hover {{ background: #2dd4bf; }}
  .btn-stop {{ background: var(--rose-soft); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.35); }}
  .btn-stop:hover {{ background: rgba(244, 63, 94, 0.28); }}

  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .card {{ background: linear-gradient(180deg, var(--surface-2) 0%, var(--surface) 100%); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .k-label {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); }}
  .k-val {{ font-size: 27px; font-weight: 700; margin-top: 6px; color: #f8fafc; font-variant-numeric: tabular-nums; }}
  .k-val.accent {{ color: #2dd4bf; }}

  #final-banner {{ display: none; margin-bottom: 18px; background: var(--green-soft); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45); border-radius: 12px; padding: 14px 18px; font-size: 13.5px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 1020px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .panel-title {{ font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .07em; margin-bottom: 12px; }}
  .stream-img {{ width: 100%; border-radius: 10px; background: #030712; display: block; border: 1px solid var(--border); min-height: 240px; object-fit: contain; }}

  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); font-size: 13px; }}
  th {{ color: var(--muted); font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
  td img {{ width: 42px; height: 42px; border-radius: 8px; object-fit: cover; border: 1px solid #334155; }}
  .badge {{ padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: .03em; }}
  .badge.entry {{ background: var(--green-soft); color: #34d399; }}
  .badge.exit {{ background: var(--rose-soft); color: #fb7185; }}

  .v-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 14px; }}
  .v-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px; display: flex; gap: 12px; align-items: center; }}
  .v-card img {{ width: 58px; height: 58px; border-radius: 10px; object-fit: cover; border: 2px solid rgba(20, 184, 166, 0.45); }}

  .toolbar {{ display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }}
  .toolbar input, .toolbar select {{ padding: 9px 12px; border: 1px solid var(--border); border-radius: 8px; font-size: 13px; background: var(--bg); color: var(--text); outline: none; }}
</style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">Sentinel<span>Count</span> AI</div>
    {nav_html}
    <div class="sidebar-foot" id="source-foot">CPU Edge Pipeline · ONNX Runtime</div>
  </aside>
  <main class="main">
    <div class="topbar">
      <h1 id="page-title"></h1>
      <span id="status-pill" class="pill idle"><span class="dot"></span><span id="status-text">IDLE</span></span>
    </div>
    <div id="final-banner"></div>
    <div id="page-content"></div>
  </main>
<script>
const ACTIVE_PAGE = "{active_page}";
const TITLES = {{
  live: "Live Monitor & Livestream",
  visitors: "Visitors Gallery",
  events: "Entry / Exit Event Logs",
  performance: "Performance & Scorecard"
}};
document.getElementById("page-title").textContent = TITLES[ACTIVE_PAGE] || "Dashboard";

let filterType = "all";
let searchQuery = "";
let streamMounted = false;

async function startStream() {{
  const src = document.getElementById("src-input").value.trim();
  if (!src) return;
  streamMounted = false;
  await fetch("/api/start", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ source: src }})
  }});
  refresh();
}}

async function stopStream() {{
  await fetch("/api/stop", {{ method: "POST" }});
  refresh();
}}

function renderLive(s) {{
  const m = s.metrics || {{}};
  return `
    <div class="stream-bar">
      <input id="src-input" class="mono" placeholder="Enter RTSP URL (rtsp://...) or video path (data/record_20250620_190324.mp4)" value="${{s.source || ''}}">
      <button class="btn btn-start" onclick="startStream()">Start Stream</button>
      <button class="btn btn-stop" onclick="stopStream()">Stop</button>
    </div>
    <div class="kpis">
      <div class="card"><div class="k-label">Unique Visitors</div><div class="k-val accent">${{s.unique_visitors}}</div></div>
      <div class="card"><div class="k-label">Inside Now</div><div class="k-val">${{s.inside_now}}</div></div>
      <div class="card"><div class="k-label">Entries / Exits</div><div class="k-val">${{s.entries}} / ${{s.exits}}</div></div>
      <div class="card"><div class="k-label">Throughput</div><div class="k-val">${{m.fps ? m.fps + ' fps' : '—'}}</div></div>
      <div class="card"><div class="k-label">Median Latency</div><div class="k-val">${{m.latency_ms_p50 ? m.latency_ms_p50 + ' ms' : '—'}}</div></div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="panel-title">Live Detection &amp; Tracking Stream</div>
        <img class="stream-img" src="/stream.mjpg?ts=${{Date.now()}}" alt="Start a video or RTSP livestream above to view live tracking...">
      </div>
      <div class="card">
        <div class="panel-title">Recent Activity</div>
        <table>
          <thead><tr><th>Face</th><th>Visitor</th><th>Event</th><th>Time</th></tr></thead>
          <tbody>
            ${{s.events.slice(0, 10).map(e => `
              <tr>
                <td><img src="/${{e.crop}}" loading="lazy"></td>
                <td><b>Visitor #${{e.face_id}}</b></td>
                <td><span class="badge ${{e.event}}">${{e.event.toUpperCase()}}</span></td>
                <td class="mono">${{e.video_time_s.toFixed(2)}}s</td>
              </tr>`).join('') || '<tr><td colspan="4" style="color:var(--muted)">No events yet.</td></tr>'}}
          </tbody>
        </table>
      </div>
    </div>`;
}}

function renderVisitors(s) {{
  if (!s.visitors.length) return '<div class="card">No visitors registered yet.</div>';
  return `<div class="v-grid">
    ${{s.visitors.map(v => `
      <div class="v-card">
        ${{v.crop ? `<img src="/${{v.crop}}" loading="lazy">` : ''}}
        <div>
          <div style="font-weight:700;font-size:15px;">Visitor #${{v.face_id}}</div>
          <div class="mono" style="font-size:12px;color:var(--muted);margin:3px 0 6px;">First: ${{v.first_seen_s.toFixed(2)}}s</div>
          <span class="badge ${{v.inside ? 'entry' : 'exit'}}">${{v.inside ? 'INSIDE' : 'EXITED'}}</span>
        </div>
      </div>`).join('')}}
  </div>`;
}}

function renderEvents(s) {{
  const filtered = s.events.filter(e =>
    (filterType === "all" || e.event === filterType) &&
    (!searchQuery || String(e.face_id).includes(searchQuery))
  );
  return `
    <div class="card">
      <div class="toolbar">
        <input id="q-in" placeholder="Filter by Visitor ID..." value="${{searchQuery}}" oninput="searchQuery=this.value">
        <select onchange="filterType=this.value">
          <option value="all" ${{filterType==='all'?'selected':''}}>All Events</option>
          <option value="entry" ${{filterType==='entry'?'selected':''}}>Entries Only</option>
          <option value="exit" ${{filterType==='exit'?'selected':''}}>Exits Only</option>
        </select>
      </div>
      <table>
        <thead><tr><th>Face</th><th>Visitor</th><th>Event</th><th>Video Time</th><th>BBox</th><th>Logged At</th></tr></thead>
        <tbody>
          ${{filtered.map(e => `
            <tr>
              <td><img src="/${{e.crop}}" loading="lazy"></td>
              <td><b>Visitor #${{e.face_id}}</b></td>
              <td><span class="badge ${{e.event}}">${{e.event.toUpperCase()}}</span></td>
              <td class="mono">${{e.video_time_s.toFixed(2)}}s</td>
              <td class="mono">[${{e.bbox.join(', ')}}]</td>
              <td class="mono">${{e.created_at}}</td>
            </tr>`).join('') || '<tr><td colspan="6" style="color:var(--muted)">No matching events.</td></tr>'}}
        </tbody>
      </table>
    </div>`;
}}

function renderPerformance(s) {{
  const m = s.metrics || {{}};
  const sc = s.scorecard || {{}};
  const cpu = sc.cpu || {{}};
  const mem = sc.memory_mb || {{}};
  return `
    <div class="kpis">
      <div class="card"><div class="k-label">Throughput</div><div class="k-val accent">${{m.fps || '—'}} fps</div></div>
      <div class="card"><div class="k-label">p50 Latency</div><div class="k-val">${{m.latency_ms_p50 || '—'}} ms</div></div>
      <div class="card"><div class="k-label">p95 Latency</div><div class="k-val">${{m.latency_ms_p95 || '—'}} ms</div></div>
      <div class="card"><div class="k-label">Peak Memory</div><div class="k-val">${{mem.peak ? mem.peak + ' MB' : '—'}}</div></div>
      <div class="card"><div class="k-label">CPU Seconds</div><div class="k-val">${{cpu.cpu_s !== undefined ? cpu.cpu_s + 's' : '—'}}</div></div>
    </div>
    <div class="card">
      <div class="panel-title">Pipeline Run Details</div>
      <table>
        <tbody>
          <tr><td><b>Frames Processed</b></td><td class="mono">${{m.frames_processed || '—'}} / ${{m.frames_read || '—'}}</td></tr>
          <tr><td><b>Wall Clock Time</b></td><td class="mono">${{m.wall_s ? m.wall_s + ' s' : '—'}}</td></tr>
          <tr><td><b>Worst-Case Frame Latency</b></td><td class="mono">${{m.latency_ms_max ? m.latency_ms_max + ' ms' : '—'}}</td></tr>
          <tr><td><b>Unmodified Baseline</b></td><td class="mono">3.21 fps · 12,806.8 ms p50 · 908 MB peak RAM</td></tr>
        </tbody>
      </table>
    </div>`;
}}

async function refresh() {{
  try {{
    const r = await fetch('/api/state');
    const s = await r.json();
    if (s.source) document.getElementById('source-foot').textContent = `Source: ${{s.source}}`;

    const pill = document.getElementById('status-pill');
    const stText = document.getElementById('status-text');
    pill.className = `pill ${{s.status}}`;
    stText.textContent = s.status === 'running' ? 'LIVE STREAM' : (s.status === 'done' ? 'FINAL RESULTS' : (s.status === 'error' ? 'ERROR' : 'IDLE'));

    const m = s.metrics || {{}};
    const fb = document.getElementById('final-banner');
    if (s.status === 'error') {{
      fb.style.display = 'block';
      fb.style.background = 'var(--rose-soft)';
      fb.style.color = '#fb7185';
      fb.textContent = `Stream error: ${{s.error}}`;
    }} else if (s.status === 'done') {{
      fb.style.display = 'block';
      fb.style.background = 'var(--green-soft)';
      fb.style.color = '#6ee7b7';
      fb.innerHTML = `<b>Completed!</b> Counted <b>${{s.unique_visitors}} unique visitors</b> (${{s.entries}} entries, ${{s.exits}} exits) across <b>${{m.frames_processed || 0}} frames</b> at <b>${{m.fps || '—'}} fps</b> (p50 latency <b>${{m.latency_ms_p50 || '—'}} ms</b>).`;
    }} else {{
      fb.style.display = 'none';
    }}

    const root = document.getElementById('page-content');
    if (ACTIVE_PAGE === 'live') {{
      if (!streamMounted) {{
        root.innerHTML = renderLive(s);
        streamMounted = true;
      }} else {{
        const tmp = document.createElement('div');
        tmp.innerHTML = renderLive(s);
        root.querySelector('.kpis').innerHTML = tmp.querySelector('.kpis').innerHTML;
        root.querySelector('tbody').innerHTML = tmp.querySelector('tbody').innerHTML;
      }}
    }} else if (ACTIVE_PAGE === 'visitors') {{
      root.innerHTML = renderVisitors(s);
    }} else if (ACTIVE_PAGE === 'events') {{
      const focused = document.activeElement && document.activeElement.id === 'q-in';
      if (!focused) root.innerHTML = renderEvents(s);
    }} else if (ACTIVE_PAGE === 'performance') {{
      root.innerHTML = renderPerformance(s);
    }}
  }} catch (err) {{}}
}}
refresh();
setInterval(refresh, 600);
</script>
</body>
</html>"""


PAGE_ROUTES = {
    "/": "live",
    "/index.html": "live",
    "/visitors": "visitors",
    "/events": "events",
    "/performance": "performance",
}


def make_handler(out_dir: Path, live: LiveState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(self.path.split("?", 1)[0])
            if path in PAGE_ROUTES:
                body = _render_shell(PAGE_ROUTES[path]).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                body = json.dumps(_read_state(out_dir, live)).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_sent = None
                try:
                    while True:
                        jpg = live.get_frame()
                        if jpg is not None and jpg is not last_sent:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            self.wfile.flush()
                            last_sent = jpg
                        elif live.status in ("done", "error") and last_sent is not None:
                            break
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            target = (out_dir / path.lstrip("/")).resolve()
            if out_dir.resolve() in target.parents and target.is_file():
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = unquote(self.path.split("?", 1)[0])
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            if path == "/api/start":
                data = json.loads(raw.decode("utf-8"))
                src = data.get("source", "").strip()
                if src:
                    live.start_stream(src)
                self._json_ok({"ok": True})
                return
            if path == "/api/stop":
                live.stop_stream()
                self._json_ok({"ok": True})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def _json_ok(self, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return Handler


def _run_pipeline_worker(source_str: str, config_path: str, out_dir: str, save_vis: str, live: LiveState, stop: threading.Event):
    try:
        cfg = load_config(config_path)
        source_name = "rtsp_stream" if "://" in source_str else Path(source_str).stem
        store = Store(out_dir, source_name=source_name)
        detector, embedder = load_models(cfg)
        vis = Visualizer(save_vis, on_frame=live.set_frame)
        pipeline = Pipeline(cfg, detector, embedder, store, vis=vis)
        source = open_source(source_str)
        try:
            metrics = run(pipeline, source, stop)
        finally:
            source.close()
            vis.close()
            store.close()
        tmp = Path(out_dir) / "metrics.json.tmp"
        tmp.write_text(json.dumps(metrics, indent=2))
        os.replace(tmp, Path(out_dir) / "metrics.json")
        live.finish(metrics)
    except Exception as exc:
        live.finish(None, error=str(exc))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--source", help="optional video file or rtsp:// URL to run live in the dashboard")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--save-vis", help="optional path to also save annotated MP4")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source_label = Path(args.source).name if args.source and "://" not in args.source else (args.source or "")
    live = LiveState(out_dir, args.config, source_label=source_label)

    if args.source:
        live.start_stream(args.source, save_vis=args.save_vis)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(out_dir, live))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Dashboard running at {url} (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        live.stop_stream()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
