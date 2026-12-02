"""Clean, product-grade Consumer Web UI (`GET /`) — zero Harbor, container, or agent internals exposed."""

from __future__ import annotations

import json

from flotilla.models.app import SwarmApp


def render_consumer_ui(swarm_app: SwarmApp, *, requires_api_key: bool = False) -> str:
    """Render the self-contained Consumer Chat / Session Web App."""
    info_json = json.dumps(swarm_app.public_info(), separators=(",", ":")).replace("</", "<\\/")
    auth_flag = "true" if requires_api_key else "false"
    title = swarm_app.name

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  :root {{
    --bg: #0c1018;
    --panel: #131926;
    --panel2: #192234;
    --border: #263248;
    --text: #eef3fb;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 14px; height: 100vh; display: grid; grid-template-columns: 270px 1fr; overflow: hidden;
  }}
  aside {{
    background: var(--panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; min-height: 0;
  }}
  .app-head {{
    padding: 16px; border-bottom: 1px solid var(--border);
  }}
  .app-title {{ font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 8px; }}
  .badge {{
    font-size: 10px; padding: 2px 6px; border-radius: 999px;
    background: rgba(56,189,248,.15); color: #7dd3fc; font-weight: 600;
  }}
  .app-desc {{ color: var(--muted); font-size: 12px; margin-top: 6px; line-height: 1.45; }}
  .new-btn {{
    margin: 12px; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--accent);
    background: rgba(56,189,248,.14); color: #e0f2fe; font-weight: 600; cursor: pointer;
  }}
  .new-btn:hover {{ background: rgba(56,189,248,.22); }}
  .sess-list {{ flex: 1; overflow-y: auto; padding: 0 10px 12px; display: flex; flex-direction: column; gap: 6px; }}
  .sess-item {{
    padding: 9px 10px; border-radius: 8px; border: 1px solid transparent;
    background: transparent; cursor: pointer; text-align: left; color: var(--text);
  }}
  .sess-item:hover {{ background: var(--panel2); }}
  .sess-item.active {{ background: var(--panel2); border-color: var(--border); }}
  .sess-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 12px; }}
  .sess-prev {{ color: var(--muted); font-size: 11px; margin-top: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .dot.running {{ background: var(--accent); animation: pulse 1.3s infinite; }}
  .dot.idle, .dot.completed {{ background: var(--green); }}
  .dot.failed, .dot.cancelled {{ background: var(--red); }}
  @keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .3; }} }}

  main {{ display: flex; flex-direction: column; min-height: 0; }}
  .topbar {{
    padding: 12px 20px; border-bottom: 1px solid var(--border); background: var(--panel);
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }}
  .status-pill {{
    display: inline-flex; align-items: center; gap: 7px; font-size: 12px; font-weight: 600;
    padding: 4px 10px; border-radius: 999px; background: var(--panel2); border: 1px solid var(--border);
  }}
  .stop-btn {{
    padding: 5px 12px; border-radius: 6px; border: 1px solid rgba(239,68,68,.5);
    background: rgba(239,68,68,.15); color: #fecaca; font-weight: 600; cursor: pointer; display: none;
  }}
  .chat {{
    flex: 1; overflow-y: auto; padding: 20px 24px; display: flex; flex-direction: column; gap: 14px;
    max-width: 880px; width: 100%; margin: 0 auto;
  }}
  .welcome {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; line-height: 1.55;
  }}
  .inputs-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-top: 14px;
  }}
  .field label {{ display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 600; }}
  .field input {{
    width: 100%; padding: 8px 10px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--bg); color: var(--text); font-size: 13px;
  }}
  .msg {{
    max-width: 82%; padding: 12px 15px; border-radius: 12px; line-height: 1.5;
    white-space: pre-wrap; word-break: break-word;
  }}
  .msg.user {{
    align-self: flex-end; background: #1d4ed8; color: #fff; border-bottom-right-radius: 4px;
  }}
  .msg.assistant {{
    align-self: flex-start; background: var(--panel); border: 1px solid var(--border);
    border-bottom-left-radius: 4px;
  }}
  .msg.progress {{
    align-self: flex-start; background: transparent; border: 1px dashed var(--border);
    color: var(--muted); font-size: 12px; padding: 7px 12px;
  }}
  .artifacts {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
  .art-chip {{
    display: inline-flex; align-items: center; gap: 5px; text-decoration: none;
    padding: 4px 10px; border-radius: 999px; font-size: 12px;
    background: rgba(56,189,248,.12); border: 1px solid rgba(56,189,248,.35); color: #bae6fd;
  }}
  .composer {{
    border-top: 1px solid var(--border); background: var(--panel); padding: 14px 20px;
  }}
  .composer-inner {{
    max-width: 880px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
  }}
  textarea {{
    flex: 1; resize: none; min-height: 44px; max-height: 160px; padding: 11px 13px;
    border-radius: 10px; border: 1px solid var(--border); background: var(--bg);
    color: var(--text); font-family: inherit; font-size: 14px; outline: none;
  }}
  textarea:focus {{ border-color: var(--accent); }}
  .send-btn {{
    padding: 11px 18px; border-radius: 10px; border: none;
    background: var(--accent); color: #0b1120; font-weight: 700; cursor: pointer;
  }}
  .send-btn:disabled {{ opacity: .45; cursor: not-allowed; }}
  .key-bar {{ padding: 8px 12px; border-top: 1px solid var(--border); font-size: 11px; color: var(--muted); }}
  .key-bar input {{ width: 100%; margin-top: 4px; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--text); }}
</style>
</head>
<body>
<aside>
  <div class="app-head">
    <div class="app-title">
      <span id="appName"></span>
      <span class="badge" id="appVersion"></span>
    </div>
    <div class="app-desc" id="appDesc"></div>
  </div>
  <button class="new-btn" onclick="newSession()">+ New Session</button>
  <div class="sess-list" id="sessList"></div>
  <div class="key-bar" id="keyBar" style="display:none">
    API Key
    <input type="password" id="apiKeyInput" placeholder="Enter API key" onchange="saveKey(this.value)" />
  </div>
</aside>

<main>
  <div class="topbar">
    <div class="status-pill"><span id="statusDot" class="dot idle"></span><span id="statusText">Ready</span></div>
    <button id="stopBtn" class="stop-btn" onclick="stopActive()">Stop</button>
  </div>

  <div class="chat" id="chat"></div>

  <div class="composer">
    <div class="composer-inner">
      <textarea id="promptBox" rows="1" placeholder="Send a message..." onkeydown="onKey(event)"></textarea>
      <button id="sendBtn" class="send-btn" onclick="submitPrompt()">Send</button>
    </div>
  </div>
</main>

<script>
const APP = {info_json};
const REQUIRES_KEY = {auth_flag};
let API_KEY = localStorage.getItem('flotilla_api_key') || '';
let ACTIVE_SESSION = null;
let ACTIVE_STATUS = 'ready';
let SSE = null;
let LIVE_PROGRESS = '';

document.getElementById('appName').textContent = APP.name;
document.getElementById('appVersion').textContent = 'v' + (APP.version || '0.1.0');
document.getElementById('appDesc').textContent = APP.description || 'Interactive Swarm App';
if (REQUIRES_KEY) {{
  document.getElementById('keyBar').style.display = 'block';
  document.getElementById('apiKeyInput').value = API_KEY;
}}

function saveKey(v) {{ API_KEY = v.trim(); localStorage.setItem('flotilla_api_key', API_KEY); refreshSessions(); }}

function headers() {{
  const h = {{ 'Content-Type': 'application/json' }};
  if (API_KEY) h['Authorization'] = 'Bearer ' + API_KEY;
  return h;
}}

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function setStatus(st, detail) {{
  ACTIVE_STATUS = st;
  const dot = document.getElementById('statusDot');
  dot.className = 'dot ' + (st === 'ready' ? 'idle' : st);
  document.getElementById('statusText').textContent = detail || st;
  document.getElementById('stopBtn').style.display = st === 'running' ? 'inline-block' : 'none';
  document.getElementById('promptBox').placeholder =
    st === 'running' ? 'Send a live message or answer while running...' :
    (ACTIVE_SESSION && APP.mode === 'session') ? 'Send a follow-up message...' :
    'Describe what you need...';
}}

function renderWelcome() {{
  const chat = document.getElementById('chat');
  const fields = Object.entries(APP.inputs || {{}});
  let inputsHtml = '';
  if (fields.length > 0) {{
    inputsHtml = '<div class="inputs-grid">' + fields.map(([k, f]) => `
      <div class="field">
        <label>${{esc(k)}}${{f.required ? ' *' : ''}}</label>
        <input id="inp_${{esc(k)}}" value="${{esc(f.default ?? '')}}" placeholder="${{esc(f.description || f.type)}}" />
      </div>
    `).join('') + '</div>';
  }}
  chat.innerHTML = `
    <div class="welcome">
      <strong>${{esc(APP.name)}}</strong>
      <div style="color:var(--muted);margin-top:6px">${{esc(APP.welcome_message || APP.description || 'Start a conversation below.')}}</div>
      ${{inputsHtml}}
    </div>
  `;
}}

function collectInputs() {{
  const out = {{}};
  for (const [k, f] of Object.entries(APP.inputs || {{}})) {{
    const el = document.getElementById('inp_' + k);
    if (el && el.value !== '') out[k] = el.value;
  }}
  return out;
}}

function renderSession(data) {{
  const chat = document.getElementById('chat');
  let html = '';
  for (const m of (data.messages || [])) {{
    const artHtml = (m.artifacts && m.artifacts.length)
      ? '<div class="artifacts">' + m.artifacts.map(a =>
          `<a class="art-chip" href="/sessions/${{encodeURIComponent(data.session_id)}}/artifacts/${{encodeURIComponent(a)}}${{API_KEY ? '?api_key=' + encodeURIComponent(API_KEY) : ''}}" target="_blank">↓ ${{esc(a)}}</a>`
        ).join('') + '</div>'
      : '';
    html += `<div class="msg ${{esc(m.role)}}">${{esc(m.content)}}${{artHtml}}</div>`;
  }}
  if (data.status === 'running' && LIVE_PROGRESS) {{
    html += `<div class="msg progress">${{esc(LIVE_PROGRESS)}}</div>`;
  }}
  if (data.error) {{
    html += `<div class="msg assistant" style="border-color:rgba(239,68,68,.5);color:#fecaca">Error: ${{esc(data.error)}}</div>`;
  }}
  chat.innerHTML = html || '<div class="welcome">Session started...</div>';
  chat.scrollTop = chat.scrollHeight;
  setStatus(data.status, data.status === 'idle' ? 'Ready for follow-up' : data.status);
}}

async function refreshSessions() {{
  try {{
    const res = await fetch('/sessions', {{ headers: headers() }});
    if (!res.ok) return;
    const list = await res.json();
    const box = document.getElementById('sessList');
    box.innerHTML = list.map(s => `
      <button class="sess-item ${{s.session_id === ACTIVE_SESSION ? 'active' : ''}}" onclick="openSession('${{esc(s.session_id)}}')">
        <div class="sess-top">
          <span style="font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${{esc(s.session_id)}}</span>
          <span class="dot ${{esc(s.status)}}"></span>
        </div>
        <div class="sess-prev">${{esc(s.preview || s.status)}}</div>
      </button>
    `).join('');
  }} catch (_e) {{}}
}}

function closeStream() {{ if (SSE) {{ SSE.close(); SSE = null; }} }}

async function openSession(sid) {{
  closeStream();
  ACTIVE_SESSION = sid;
  LIVE_PROGRESS = '';
  const res = await fetch('/sessions/' + encodeURIComponent(sid), {{ headers: headers() }});
  if (!res.ok) return;
  const data = await res.json();
  renderSession(data);
  refreshSessions();
  connectStream(sid);
}}

function connectStream(sid) {{
  closeStream();
  const q = API_KEY ? '?api_key=' + encodeURIComponent(API_KEY) : '';
  SSE = new EventSource('/sessions/' + encodeURIComponent(sid) + '/stream' + q);
  SSE.onmessage = async (ev) => {{
    try {{
      const payload = JSON.parse(ev.data);
      if (payload.type === 'progress') {{
        LIVE_PROGRESS = payload.detail || 'Working...';
      }} else if (payload.type === 'status' && payload.status !== 'running') {{
        LIVE_PROGRESS = '';
      }}
      const res = await fetch('/sessions/' + encodeURIComponent(sid), {{ headers: headers() }});
      if (res.ok) renderSession(await res.json());
      refreshSessions();
    }} catch (_e) {{}}
  }};
}}

function newSession() {{
  closeStream();
  ACTIVE_SESSION = null;
  LIVE_PROGRESS = '';
  setStatus('ready', 'Ready');
  renderWelcome();
  refreshSessions();
}}

async function submitPrompt() {{
  const box = document.getElementById('promptBox');
  const text = box.value.trim();
  if (!text) return;
  box.value = '';
  if (!ACTIVE_SESSION) {{
    const res = await fetch('/sessions', {{
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({{ message: text, inputs: collectInputs() }}),
    }});
    if (!res.ok) {{ alert('Failed starting session: ' + await res.text()); return; }}
    const data = await res.json();
    await openSession(data.session_id);
  }} else {{
    const res = await fetch('/sessions/' + encodeURIComponent(ACTIVE_SESSION) + '/messages', {{
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({{ message: text }}),
    }});
    if (!res.ok) {{ alert('Failed sending message: ' + await res.text()); return; }}
    const data = await res.json();
    renderSession(data.session);
    connectStream(ACTIVE_SESSION);
  }}
}}

async function stopActive() {{
  if (!ACTIVE_SESSION) return;
  const res = await fetch('/sessions/' + encodeURIComponent(ACTIVE_SESSION) + '/stop', {{
    method: 'POST', headers: headers(),
  }});
  if (res.ok) {{
    renderSession(await res.json());
    refreshSessions();
  }}
}}

function onKey(e) {{
  if (e.key === 'Enter' && !e.shiftKey) {{
    e.preventDefault();
    submitPrompt();
  }}
}}

renderWelcome();
refreshSessions();
</script>
</body>
</html>
"""


def render_builder_dashboard(swarm_app: SwarmApp, *, requires_auth: bool = False) -> str:
    """Render the self-contained Builder Mission Control Dashboard (`GET /builder`)."""
    wf = swarm_app.resolve_workflow()
    models = sorted({spec.model for spec in wf.agents.values() if spec.model})
    max_peers = max(
        (
            job.swarm.effective_board().max_peers
            for job in wf.jobs.values()
            if job.swarm is not None
        ),
        default=1,
    )
    meta = {
        "name": swarm_app.name,
        "version": swarm_app.version,
        "description": swarm_app.description,
        "models": models,
        "max_peers": max_peers,
        "jobs": len(wf.jobs),
    }
    meta_json = json.dumps(meta, separators=(",", ":")).replace("</", "<\\/")
    auth_flag = "true" if requires_auth else "false"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Flotilla Builder — {swarm_app.name}</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: #111827;
    --panel2: #161f32;
    --border: #243047;
    --text: #e5edf8;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 13.5px; min-height: 100vh;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    padding: 12px 22px; background: var(--panel); border-bottom: 1px solid var(--border);
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }}
  .logo {{
    width: 26px; height: 26px; border-radius: 7px;
    background: linear-gradient(135deg, #0ea5e9, #8b5cf6);
    display: inline-flex; align-items: center; justify-content: center; font-weight: 800; color: #fff;
  }}
  .pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 999px;
    font-size: 11px; font-weight: 600; border: 1px solid var(--border); background: var(--panel2);
  }}
  .pill.running {{ border-color: rgba(56,189,248,.45); color: #7dd3fc; background: rgba(56,189,248,.14); }}
  .pill.idle, .pill.completed {{ border-color: rgba(34,197,94,.4); color: #86efac; background: rgba(34,197,94,.12); }}
  .pill.failed, .pill.cancelled {{ border-color: rgba(239,68,68,.4); color: #fca5a5; background: rgba(239,68,68,.12); }}
  .dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--accent); }}
  .dot.live {{ background: var(--green); animation: pulse 1.3s infinite; }}
  @keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .3; }} }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 20px 22px 48px; display: flex; flex-direction: column; gap: 18px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }}
  .stat {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .stat-k {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }}
  .stat-v {{ font-size: 20px; font-weight: 700; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .models {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .model-chip {{
    font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 2px 8px; border-radius: 6px; background: var(--panel2); border: 1px solid var(--border); color: #bae6fd;
  }}
  .launch-row {{ display: flex; gap: 10px; align-items: stretch; margin-top: 10px; }}
  textarea {{
    flex: 1; min-height: 58px; resize: vertical; padding: 10px 12px; border-radius: 8px;
    border: 1px solid var(--border); background: #0c1220; color: var(--text);
    font: inherit; line-height: 1.45;
  }}
  button, a.btn {{
    display: inline-flex; align-items: center; justify-content: center; gap: 6px; text-decoration: none;
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 13px; cursor: pointer; font-size: 12.5px; font-weight: 600;
  }}
  button:hover, a.btn:hover {{ border-color: var(--accent); }}
  button.primary, a.btn.primary {{ background: rgba(56,189,248,.16); border-color: var(--accent); color: #e0f2fe; }}
  button.danger {{ background: rgba(239,68,68,.14); border-color: rgba(239,68,68,.45); color: #fecaca; }}
  button.active {{ background: rgba(56,189,248,.18); border-color: var(--accent); color: #bae6fd; }}
  .toolbar {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  .filters {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .sess-grid {{ display: flex; flex-direction: column; gap: 10px; }}
  .sess-card {{
    display: grid; grid-template-columns: 1fr auto; gap: 12px; align-items: center;
    padding: 13px 15px; border-radius: 10px; background: var(--panel2); border: 1px solid var(--border);
  }}
  .sess-card:hover {{ border-color: rgba(56,189,248,.55); }}
  .sess-id {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; font-weight: 700; color: #f8fafc; }}
  .sess-prompt {{ color: #cbd5e1; margin-top: 6px; line-height: 1.45; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }}
  .sess-meta {{ display: flex; gap: 14px; flex-wrap: wrap; margin-top: 7px; font-size: 11.5px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .sess-actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .empty {{ padding: 28px; text-align: center; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="logo">F</span>
    <span>Flotilla Builder · {swarm_app.name}</span>
    <span class="pill">v{swarm_app.version}</span>
    <span class="pill running"><span class="dot live"></span>AUTO-SYNC</span>
  </div>
  <div style="display:flex;gap:8px;align-items:center">
    <a class="btn" href="/">Consumer Chat ↗</a>
    <button onclick="refresh()">Refresh</button>
  </div>
</header>

<div class="wrap">
  <div class="stats" id="stats"></div>

  <div class="card">
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px">
      <strong>Launch New Autonomous Swarm</strong>
      <span style="color:var(--muted);font-size:12px" id="capLabel"></span>
    </div>
    <div class="models" id="modelChips"></div>
    <div class="launch-row">
      <textarea id="promptInput" placeholder="Give the swarm an open-ended research or engineering problem..."></textarea>
      <button class="primary" id="btnLaunch" onclick="launchSwarm()">Launch Swarm →</button>
    </div>
  </div>

  <div class="card">
    <div class="toolbar">
      <strong style="font-size:14px">Running &amp; Past Swarms</strong>
      <div class="filters">
        <button class="active" data-f="all" onclick="setFilter('all', this)">All</button>
        <button data-f="running" onclick="setFilter('running', this)">Running</button>
        <button data-f="idle" onclick="setFilter('idle', this)">Idle / Done</button>
        <button data-f="failed" onclick="setFilter('failed', this)">Failed / Stopped</button>
      </div>
    </div>
    <div class="sess-grid" id="sessList"><div class="empty">Loading sessions...</div></div>
  </div>
</div>

<script>
const APP_META = {meta_json};
const REQUIRES_AUTH = {auth_flag};
let FILTER = 'all';
let SESSIONS = [];

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function authKey() {{
  const p = new URLSearchParams(window.location.search);
  const k = p.get('builder_key') || p.get('api_key') || localStorage.getItem('flotilla_builder_key') || '';
  if (k) localStorage.setItem('flotilla_builder_key', k);
  return k;
}}

function qs() {{
  const k = authKey();
  return k ? `?builder_key=${{encodeURIComponent(k)}}` : '';
}}

function headers() {{
  const h = {{ 'Content-Type': 'application/json' }};
  const k = authKey();
  if (k) h['Authorization'] = 'Bearer ' + k;
  return h;
}}

function setFilter(f, btn) {{
  FILTER = f;
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderSessions();
}}

function renderMeta() {{
  document.getElementById('capLabel').textContent = `Elastic cluster budget: up to ${{APP_META.max_peers}} concurrent sandboxes`;
  document.getElementById('modelChips').innerHTML = (APP_META.models || [])
    .map(m => `<span class="model-chip">${{esc(m)}}</span>`).join('');
}}

function renderSessions() {{
  const running = SESSIONS.filter(s => s.status === 'running').length;
  const totalCost = SESSIONS.reduce((acc, s) => acc + Number(s.total_cost_usd || 0), 0);
  document.getElementById('stats').innerHTML = `
    <div class="stat"><div class="stat-k">Running Now</div><div class="stat-v" style="color:${{running ? '#38bdf8' : '#e5edf8'}}">${{running}}</div></div>
    <div class="stat"><div class="stat-k">Total Sessions</div><div class="stat-v">${{SESSIONS.length}}</div></div>
    <div class="stat"><div class="stat-k">Max Sandboxes / Swarm</div><div class="stat-v">${{APP_META.max_peers}}</div></div>
    <div class="stat"><div class="stat-k">Cumulative Cost</div><div class="stat-v">$${{totalCost.toFixed(4)}}</div></div>
  `;

  const filtered = SESSIONS.filter(s => {{
    if (FILTER === 'running') return s.status === 'running';
    if (FILTER === 'idle') return ['idle', 'completed'].includes(s.status);
    if (FILTER === 'failed') return ['failed', 'cancelled'].includes(s.status);
    return true;
  }});

  const el = document.getElementById('sessList');
  if (filtered.length === 0) {{
    el.innerHTML = `<div class="empty">No swarm sessions match this filter.</div>`;
    return;
  }}

  el.innerHTML = filtered.map(s => {{
    const firstUser = (s.messages || []).find(m => m.role === 'user');
    const promptTxt = firstUser ? firstUser.content : '(no prompt recorded)';
    const vizUrl = `/builder/sessions/${{encodeURIComponent(s.session_id)}}/viz${{qs()}}`;
    const isRun = s.status === 'running';
    const updated = String(s.updated_at || s.created_at || '').replace('T', ' ').slice(0, 19);
    const artCount = Array.isArray(s.artifacts) ? s.artifacts.length : Object.keys(s.artifacts || {{}}).length;
    return `
      <div class="sess-card">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <span class="pill ${{esc(s.status)}}"><span class="dot ${{isRun ? 'live' : ''}}"></span>${{esc(s.status)}}</span>
            <span class="sess-id">${{esc(s.session_id)}}</span>
          </div>
          <div class="sess-prompt">${{esc(promptTxt)}}</div>
          <div class="sess-meta">
            <span>turns: ${{s.turns || 1}}</span>
            <span>cost: $${{Number(s.total_cost_usd || 0).toFixed(4)}}</span>
            <span>artifacts: ${{artCount}}</span>
            <span>updated: ${{esc(updated)}} UTC</span>
          </div>
        </div>
        <div class="sess-actions">
          ${{isRun ? `<button class="danger" onclick="stopSession('${{esc(s.session_id)}}')">Stop</button>` : ''}}
          <a class="btn primary" href="${{vizUrl}}">Open Viz →</a>
        </div>
      </div>
    `;
  }}).join('');
}}

async function refresh() {{
  try {{
    const res = await fetch('/builder/sessions' + qs(), {{ headers: headers(), cache: 'no-store' }});
    if (res.status === 401 && REQUIRES_AUTH) {{
      const k = prompt('Enter Flotilla builder_key / api_key:');
      if (k) {{ localStorage.setItem('flotilla_builder_key', k); return refresh(); }}
      return;
    }}
    if (!res.ok) return;
    SESSIONS = await res.json();
    renderSessions();
  }} catch (_err) {{}}
}}

async function launchSwarm() {{
  const input = document.getElementById('promptInput');
  const msg = input.value.trim();
  if (!msg) return;
  const btn = document.getElementById('btnLaunch');
  btn.disabled = true;
  btn.textContent = 'Launching...';
  try {{
    const res = await fetch('/sessions', {{
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({{ message: msg, inputs: {{}} }}),
    }});
    if (!res.ok) {{
      alert('Failed launching swarm: ' + await res.text());
      return;
    }}
    const data = await res.json();
    window.location.href = `/builder/sessions/${{encodeURIComponent(data.session_id)}}/viz${{qs()}}`;
  }} finally {{
    btn.disabled = false;
    btn.textContent = 'Launch Swarm →';
  }}
}}

async function stopSession(sid) {{
  if (!confirm(`Stop running swarm ${{sid}}?`)) return;
  await fetch(`/sessions/${{encodeURIComponent(sid)}}/stop`, {{ method: 'POST', headers: headers() }});
  refresh();
}}

renderMeta();
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""
