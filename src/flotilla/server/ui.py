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
