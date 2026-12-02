"""Swarm & Workflow visualizer: state loader, self-contained interactive HTML, and Rich terminal view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from flotilla.bridges.collab import CollabTranscript
from flotilla.events import EventLog, SwarmEvent
from flotilla.models.run import RunManifest


def _load_all_events(run_dir: Path) -> list[SwarmEvent]:
    """Load master `events.jsonl` plus any live trial `events.jsonl`, deduplicated by `event_id`."""
    seen: set[str] = set()
    events: list[SwarmEvent] = []

    def _ingest(path: Path) -> None:
        if not path.is_file():
            return
        for ev in EventLog.load(path):
            if ev.event_id in seen:
                continue
            seen.add(ev.event_id)
            events.append(ev)

    _ingest(run_dir / "events.jsonl")
    trials_dir = run_dir / "trials"
    if trials_dir.is_dir():
        for trial_events in sorted(trials_dir.glob("*/events.jsonl")):
            _ingest(trial_events)

    events.sort(key=lambda e: e.ts)
    return events


def _discover_transcripts(run_dir: Path) -> list[Path]:
    found: list[Path] = []
    seen_real: set[Path] = set()
    for candidate in sorted(run_dir.rglob("room-transcript.json")):
        if not candidate.is_file():
            continue
        real = candidate.resolve()
        if real not in seen_real:
            seen_real.add(real)
            found.append(candidate)
    return found


def _synthesize_events_from_transcript(
    transcript: CollabTranscript, *, node_name: str
) -> list[SwarmEvent]:
    """Backfill visualization events for runs that only have `room-transcript.json`."""
    out: list[SwarmEvent] = []
    if transcript.membership_events:
        for idx, me in enumerate(transcript.membership_events):
            if me.action in ("joined", "spawned"):
                out.append(
                    SwarmEvent(
                        event_id=f"tr_{transcript.room_id}_m_{idx}",
                        ts=me.ts,
                        kind="peer_joined",
                        node=node_name,
                        room_id=transcript.room_id,
                        peer=me.peer,
                        actor=me.actor,
                        data={
                            "agent": me.agent,
                            "service": me.service,
                            "dynamic": me.action == "spawned",
                        },
                    )
                )
            elif me.action == "removed":
                out.append(
                    SwarmEvent(
                        event_id=f"tr_{transcript.room_id}_m_{idx}",
                        ts=me.ts,
                        kind="peer_removed",
                        node=node_name,
                        room_id=transcript.room_id,
                        peer=me.peer,
                        actor=me.actor,
                        data={"reason": me.reason or "removed"},
                    )
                )
            elif me.action == "done":
                out.append(
                    SwarmEvent(
                        event_id=f"tr_{transcript.room_id}_m_{idx}",
                        ts=me.ts,
                        kind="peer_done",
                        node=node_name,
                        room_id=transcript.room_id,
                        peer=me.peer,
                        data={"summary": me.reason or "done"},
                    )
                )
    else:
        base_ts = transcript.messages[0].ts if transcript.messages else "1970-01-01T00:00:00Z"
        for idx, peer in enumerate(transcript.participants):
            out.append(
                SwarmEvent(
                    event_id=f"tr_{transcript.room_id}_p_{idx}",
                    ts=base_ts,
                    kind="peer_joined",
                    node=node_name,
                    room_id=transcript.room_id,
                    peer=peer,
                    data={"dynamic": False},
                )
            )

    for msg in transcript.messages:
        out.append(
            SwarmEvent(
                event_id=f"tr_{transcript.room_id}_msg_{msg.seq}",
                ts=msg.ts,
                kind="message",
                node=node_name,
                room_id=transcript.room_id,
                actor=msg.sender,
                target=msg.to,
                data={"seq": msg.seq, "tag": msg.tag, "body": msg.body},
            )
        )
    return out


def load_viz_state(run_dir: Path | str) -> dict[str, Any]:
    """Load complete manifest, live/recorded events, workflow nodes, and swarm rooms."""
    rdir = Path(run_dir).resolve()
    manifest_path = rdir / "run-manifest.json"
    manifest: RunManifest | None = None
    if manifest_path.is_file():
        try:
            manifest = RunManifest.load(manifest_path)
        except Exception:  # noqa: BLE001
            manifest = None

    events = _load_all_events(rdir)
    rooms_with_events = {ev.room_id for ev in events if ev.room_id}

    # Backfill from any room-transcript.json whose room has no event stream yet.
    for tpath in _discover_transcripts(rdir):
        try:
            tr = CollabTranscript.model_validate_json(tpath.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if tr.room_id not in rooms_with_events:
            events.extend(_synthesize_events_from_transcript(tr, node_name=tpath.parent.name))
            rooms_with_events.add(tr.room_id)
    events.sort(key=lambda e: e.ts)

    # Build node index combining manifest records and live node_started/node_finished events.
    nodes_by_name: dict[str, dict[str, Any]] = {}
    if manifest is not None:
        for rec in manifest.nodes:
            nodes_by_name[rec.name] = {
                "name": rec.name,
                "kind": rec.kind,
                "status": rec.status,
                "agent_name": rec.agent_name,
                "harness": rec.harness,
                "model": rec.model,
                "image": rec.environment.docker_image,
                "provider": rec.environment.provider,
                "cost_usd": rec.cost_usd,
                "rewards": rec.rewards,
                "outputs": sorted(set(rec.outputs.keys())),
                "started_at": rec.started_at.isoformat(),
                "finished_at": rec.finished_at.isoformat(),
                "error": rec.error,
                "dynamic": False,
            }

    handoffs: list[dict[str, Any]] = []
    seen_handoffs: set[tuple[str, str, str]] = set()
    rooms: dict[str, dict[str, Any]] = {}

    for ev in events:
        if ev.kind == "node_started" and ev.node:
            entry = nodes_by_name.setdefault(
                ev.node,
                {
                    "name": ev.node,
                    "kind": ev.data.get("kind", "agent"),
                    "status": "running",
                    "agent_name": ev.data.get("agent"),
                    "harness": ev.data.get("harness"),
                    "model": ev.data.get("model"),
                    "image": ev.data.get("image"),
                    "provider": ev.data.get("provider"),
                    "cost_usd": 0.0,
                    "rewards": None,
                    "outputs": [],
                    "started_at": ev.ts,
                    "finished_at": None,
                    "error": None,
                    "dynamic": bool(ev.data.get("dynamic", False)),
                },
            )
            if ev.data.get("dynamic"):
                entry["dynamic"] = True
        elif ev.kind == "node_finished" and ev.node:
            entry = nodes_by_name.setdefault(
                ev.node,
                {"name": ev.node, "kind": ev.data.get("kind", "agent")},
            )
            entry["status"] = ev.data.get("status", entry.get("status", "succeeded"))
            entry["cost_usd"] = ev.data.get("cost_usd", entry.get("cost_usd", 0.0))
            if ev.data.get("outputs"):
                entry["outputs"] = ev.data["outputs"]
            if ev.data.get("rewards") is not None:
                entry["rewards"] = ev.data["rewards"]
            if ev.data.get("error"):
                entry["error"] = ev.data["error"]
            entry["finished_at"] = ev.ts
        elif ev.kind == "artifact_handoff" and ev.actor and ev.target:
            key = (ev.actor, ev.target, str(ev.data.get("mount_as", "")))
            if key not in seen_handoffs:
                seen_handoffs.add(key)
                handoffs.append(
                    {
                        "from": ev.actor,
                        "to": ev.target,
                        "artifact": ev.data.get("artifact", "*"),
                        "mount_as": ev.data.get("mount_as", ""),
                        "ts": ev.ts,
                    }
                )
        elif ev.room_id:
            room = rooms.setdefault(
                ev.room_id,
                {
                    "room_id": ev.room_id,
                    "node": ev.node or ev.room_id,
                    "peers": {},
                    "messages": [],
                    "membership": [],
                    "dynamic": False,
                },
            )
            if ev.kind == "peer_joined" and ev.peer:
                is_dyn = bool(ev.data.get("dynamic", False))
                if is_dyn:
                    room["dynamic"] = True
                room["peers"][ev.peer] = {
                    "name": ev.peer,
                    "agent": ev.data.get("agent"),
                    "service": ev.data.get("service"),
                    "leader": bool(ev.data.get("leader", False)),
                    "dynamic": is_dyn,
                    "spawned_by": ev.actor if is_dyn else None,
                    "status": "active",
                    "removed_by": None,
                    "remove_reason": None,
                    "done_summary": None,
                    "joined_at": ev.ts,
                }
                room["membership"].append(
                    {
                        "ts": ev.ts,
                        "action": "spawned" if is_dyn else "joined",
                        "peer": ev.peer,
                        "actor": ev.actor,
                        "agent": ev.data.get("agent"),
                    }
                )
            elif ev.kind == "peer_removed" and ev.peer:
                room["dynamic"] = True
                pinfo = room["peers"].setdefault(
                    ev.peer, {"name": ev.peer, "dynamic": False, "leader": False}
                )
                pinfo["status"] = "removed"
                pinfo["removed_by"] = ev.actor
                pinfo["remove_reason"] = ev.data.get("reason", "removed")
                room["membership"].append(
                    {
                        "ts": ev.ts,
                        "action": "removed",
                        "peer": ev.peer,
                        "actor": ev.actor,
                        "reason": pinfo["remove_reason"],
                    }
                )
            elif ev.kind == "peer_done" and ev.peer:
                pinfo = room["peers"].setdefault(
                    ev.peer, {"name": ev.peer, "dynamic": False, "leader": False}
                )
                if pinfo.get("status") != "removed":
                    pinfo["status"] = "done"
                pinfo["done_summary"] = ev.data.get("summary", "done")
                room["membership"].append(
                    {
                        "ts": ev.ts,
                        "action": "done",
                        "peer": ev.peer,
                        "reason": pinfo["done_summary"],
                    }
                )
            elif ev.kind == "message":
                room["messages"].append(
                    {
                        "ts": ev.ts,
                        "seq": ev.data.get("seq", len(room["messages"]) + 1),
                        "sender": ev.actor or "system",
                        "to": ev.target or "all",
                        "tag": ev.data.get("tag", "message"),
                        "body": ev.data.get("body", ""),
                    }
                )

    run_status = manifest.status if manifest is not None else "running"
    if manifest is None and nodes_by_name:
        statuses = {n.get("status") for n in nodes_by_name.values()}
        if "running" in statuses:
            run_status = "running"
        elif "failed" in statuses:
            run_status = "failed"
        else:
            run_status = "succeeded"

    model_usage = (
        {k: v.model_dump(mode="json") for k, v in manifest.model_usage.items()}
        if manifest is not None
        else {}
    )
    total_cost = (
        manifest.total_cost_usd
        if manifest is not None
        else round(sum(float(n.get("cost_usd") or 0.0) for n in nodes_by_name.values()), 8)
    )

    return {
        "run_id": manifest.run_id if manifest is not None else rdir.name,
        "name": manifest.name if manifest is not None else rdir.name,
        "run_dir": str(rdir),
        "status": run_status,
        "total_cost_usd": total_cost,
        "model_usage": model_usage,
        "nodes": list(nodes_by_name.values()),
        "handoffs": handoffs,
        "rooms": [
            {
                **r,
                "peers": list(r["peers"].values()),
            }
            for r in rooms.values()
        ],
        "events": [ev.model_dump(mode="json") for ev in events],
    }


def _safe_json_for_script(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


def render_viz_html(
    run_dir: Path | str,
    *,
    live: bool = False,
    state_url: str = "/api/state",
) -> str:
    """Render a self-contained dark-mode interactive HTML visualizer for a Flotilla run."""
    state = load_viz_state(run_dir)
    initial_json = _safe_json_for_script(state)
    live_flag = "true" if live else "false"
    state_url_json = json.dumps(state_url)
    title = f"Flotilla Viz — {state['name']}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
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
    --purple: #a78bfa;
    --pink: #f472b6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 14px; }}
  .logo {{
    width: 24px; height: 24px; border-radius: 6px;
    background: linear-gradient(135deg, #0ea5e9, #8b5cf6);
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 13px; color: #fff;
  }}
  .pill {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
  }}
  .pill.succeeded {{ border-color: rgba(34,197,94,.4); color: #86efac; background: rgba(34,197,94,.12); }}
  .pill.failed {{ border-color: rgba(239,68,68,.4); color: #fca5a5; background: rgba(239,68,68,.12); }}
  .pill.running {{ border-color: rgba(56,189,248,.4); color: #7dd3fc; background: rgba(56,189,248,.12); }}
  .pill.partial {{ border-color: rgba(245,158,11,.4); color: #fcd34d; background: rgba(245,158,11,.12); }}
  .dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--green); animation: pulse 1.4s infinite; }}
  @keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .35; }} }}
  .metrics {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .metric {{ color: var(--muted); font-size: 12px; }}
  .metric strong {{ color: var(--text); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .tabs {{ display: flex; gap: 4px; }}
  button {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px; font-weight: 500;
  }}
  button:hover {{ border-color: var(--accent); }}
  button.active {{ background: rgba(56,189,248,.16); border-color: var(--accent); color: #bae6fd; }}
  .scrubber {{
    display: flex; align-items: center; gap: 10px; padding: 8px 16px;
    background: #0e1420; border-bottom: 1px solid var(--border);
  }}
  .scrubber input[type=range] {{ flex: 1; accent-color: var(--accent); cursor: pointer; }}
  .scrubber .banner {{
    max-width: 420px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px;
  }}
  .main {{
    flex: 1; display: grid; grid-template-columns: 1fr 390px; min-height: 0;
  }}
  .canvas-wrap {{
    position: relative; overflow: hidden;
    background-image: radial-gradient(#1f2b42 1px, transparent 1px);
    background-size: 22px 22px;
  }}
  svg {{ width: 100%; height: 100%; display: block; }}
  .room-bar {{
    position: absolute; top: 12px; left: 12px; display: flex; gap: 6px; z-index: 5; flex-wrap: wrap;
  }}
  .legend {{
    position: absolute; bottom: 12px; left: 12px; display: flex; gap: 12px; flex-wrap: wrap;
    background: rgba(17,24,39,.9); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 10px; font-size: 11px; color: var(--muted);
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .sidebar {{
    background: var(--panel); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; min-height: 0;
  }}
  .inspector {{
    padding: 12px 14px; border-bottom: 1px solid var(--border); max-height: 36%; overflow-y: auto;
  }}
  .inspector h3 {{ margin: 0 0 6px; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }}
  .kv {{ display: grid; grid-template-columns: 92px 1fr; gap: 4px 8px; font-size: 12px; }}
  .kv .k {{ color: var(--muted); }}
  .kv .v {{ color: var(--text); word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }}
  .feed-head {{
    padding: 8px 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }}
  .feed-filters {{ display: flex; gap: 4px; }}
  .feed-filters button {{ padding: 3px 7px; font-size: 11px; }}
  .feed {{ flex: 1; overflow-y: auto; padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; }}
  .ev-card {{
    padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel2); cursor: pointer; transition: border-color .12s;
  }}
  .ev-card:hover {{ border-color: var(--accent); }}
  .ev-card.current {{ border-color: var(--accent); box-shadow: 0 0 0 1px rgba(56,189,248,.35); }}
  .ev-card.future {{ opacity: .35; }}
  .ev-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 4px; }}
  .ev-kind {{ font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; padding: 1px 6px; border-radius: 4px; }}
  .k-message {{ background: rgba(56,189,248,.16); color: #7dd3fc; }}
  .k-peer_joined {{ background: rgba(34,197,94,.16); color: #86efac; }}
  .k-peer_removed {{ background: rgba(239,68,68,.16); color: #fca5a5; }}
  .k-peer_done {{ background: rgba(167,139,250,.18); color: #ddd6fe; }}
  .k-artifact_handoff {{ background: rgba(245,158,11,.16); color: #fcd34d; }}
  .k-user_message {{ background: rgba(244,114,182,.18); color: #f9a8d4; }}
  .k-user_reply {{ background: rgba(34,197,94,.22); color: #86efac; }}
  .k-session_status {{ background: rgba(56,189,248,.14); color: #bae6fd; }}
  .k-node_started, .k-node_finished {{ background: rgba(148,163,184,.16); color: #cbd5e1; }}
  .ev-time {{ font-size: 10px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .ev-body {{ font-size: 12px; color: var(--text); white-space: pre-wrap; word-break: break-word; line-height: 1.4; }}
  .empty {{ padding: 24px; text-align: center; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="logo">F</span>
    <span id="runTitle">Flotilla</span>
    <span id="statusPill" class="pill">running</span>
    <span id="livePill" class="pill" style="display:none"><span class="dot"></span>LIVE</span>
  </div>
  <div class="metrics" id="metrics"></div>
  <div class="tabs">
    <button id="tabSwarm" class="active" onclick="setView('swarm')">Swarm Graph</button>
    <button id="tabDag" onclick="setView('dag')">Workflow DAG</button>
  </div>
</header>

<div class="scrubber">
  <button id="btnPlay" onclick="togglePlay()" title="Play / Pause">▶ Play</button>
  <button onclick="stepBy(-1)" title="Previous event">◀</button>
  <button onclick="stepBy(1)" title="Next event">▶</button>
  <input id="slider" type="range" min="0" max="0" value="0" oninput="onScrub(this.value)" />
  <span id="stepCounter" style="font-family:monospace;font-size:12px;min-width:64px;text-align:right">0 / 0</span>
  <span id="stepBanner" class="banner"></span>
</div>

<div class="main">
  <div class="canvas-wrap">
    <div class="room-bar" id="roomBar"></div>
    <svg id="graph" viewBox="0 0 960 620" preserveAspectRatio="xMidYMid meet"></svg>
    <div class="legend" id="legend"></div>
  </div>
  <aside class="sidebar">
    <div class="inspector" id="inspector">
      <h3>Inspector</h3>
      <div style="color:var(--muted)">Click any peer or node to inspect membership, agent, model, outputs, and messages.</div>
    </div>
    <div class="feed-head">
      <strong style="font-size:12px">Event &amp; Message Stream</strong>
      <div class="feed-filters">
        <button class="active" data-f="all" onclick="setFilter('all', this)">All</button>
        <button data-f="message" onclick="setFilter('message', this)">Chat</button>
        <button data-f="membership" onclick="setFilter('membership', this)">Spawn/Rm</button>
        <button data-f="node" onclick="setFilter('node', this)">DAG</button>
      </div>
    </div>
    <div class="feed" id="feed"></div>
  </aside>
</div>

<script>
const LIVE_MODE = {live_flag};
const STATE_URL = {state_url_json};
let STATE = {initial_json};
let CURRENT_VIEW = (STATE.rooms && STATE.rooms.length > 0) ? 'swarm' : 'dag';
let SELECTED_ROOM = (STATE.rooms && STATE.rooms.length > 0) ? STATE.rooms[0].room_id : null;
let SELECTED_ENTITY = null;
let FEED_FILTER = 'all';
let CURSOR = (STATE.events || []).length;
let PINNED_END = true;
let PLAY_TIMER = null;

const PEER_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#f472b6', '#fb923c', '#60a5fa', '#2dd4bf'];

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function shortTs(ts) {{
  if (!ts) return '';
  const m = String(ts).match(/T(\\d\\d:\\d\\d:\\d\\d)/);
  return m ? m[1] : String(ts).slice(0, 19);
}}

function peerColor(name, idx) {{
  let h = idx || 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0;
  return PEER_COLORS[h % PEER_COLORS.length];
}}

function setView(v) {{
  CURRENT_VIEW = v;
  document.getElementById('tabSwarm').classList.toggle('active', v === 'swarm');
  document.getElementById('tabDag').classList.toggle('active', v === 'dag');
  render();
}}

function setRoom(rid) {{
  SELECTED_ROOM = rid;
  SELECTED_ENTITY = null;
  render();
}}

function setFilter(f, btn) {{
  FEED_FILTER = f;
  document.querySelectorAll('.feed-filters button').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderFeed();
}}

function onScrub(val) {{
  CURSOR = Number(val);
  PINNED_END = CURSOR >= (STATE.events || []).length;
  render(true);
}}

function stepBy(delta) {{
  const max = (STATE.events || []).length;
  CURSOR = Math.max(0, Math.min(max, CURSOR + delta));
  PINNED_END = CURSOR >= max;
  render(true);
}}

function togglePlay() {{
  const btn = document.getElementById('btnPlay');
  if (PLAY_TIMER) {{
    clearInterval(PLAY_TIMER);
    PLAY_TIMER = null;
    btn.textContent = '▶ Play';
    return;
  }}
  const max = (STATE.events || []).length;
  if (CURSOR >= max) CURSOR = 0;
  PINNED_END = false;
  btn.textContent = '⏸ Pause';
  render(true);
  PLAY_TIMER = setInterval(() => {{
    if (CURSOR >= (STATE.events || []).length) {{
      clearInterval(PLAY_TIMER);
      PLAY_TIMER = null;
      btn.textContent = '▶ Play';
      PINNED_END = true;
      return;
    }}
    CURSOR++;
    render(true);
  }}, 650);
}}

function replayAtCursor(events) {{
  const slice = events.slice(0, CURSOR);
  const rooms = {{}};
  const nodes = {{}};
  const handoffs = [];

  for (const n of (STATE.nodes || [])) {{
    nodes[n.name] = {{ ...n, liveStatus: 'pending' }};
  }}

  for (const ev of slice) {{
    if (ev.kind === 'node_started' && ev.node) {{
      nodes[ev.node] = {{ ...(nodes[ev.node] || {{ name: ev.node, kind: ev.data?.kind || 'agent' }}), liveStatus: 'running' }};
    }} else if (ev.kind === 'node_finished' && ev.node) {{
      nodes[ev.node] = {{ ...(nodes[ev.node] || {{ name: ev.node, kind: ev.data?.kind || 'agent' }}), liveStatus: ev.data?.status || 'succeeded' }};
    }} else if (ev.kind === 'artifact_handoff' && ev.actor && ev.target) {{
      handoffs.push({{ from: ev.actor, to: ev.target, artifact: ev.data?.artifact || '*', mount_as: ev.data?.mount_as || '' }});
    }} else if (ev.room_id) {{
      if (!rooms[ev.room_id]) {{
        rooms[ev.room_id] = {{
          room_id: ev.room_id, node: ev.node || ev.room_id,
          peers: {{}}, peerOrder: [],
          msgEdges: {{}}, lifecycleEdges: [], messages: [], latestMsg: null
        }};
      }}
      const r = rooms[ev.room_id];
      if (ev.kind === 'peer_joined' && ev.peer) {{
        const dyn = Boolean(ev.data?.dynamic);
        if (!r.peers[ev.peer]) r.peerOrder.push(ev.peer);
        r.peers[ev.peer] = {{
          name: ev.peer,
          agent: ev.data?.agent || null,
          service: ev.data?.service || null,
          leader: Boolean(ev.data?.leader),
          dynamic: dyn,
          spawnedBy: dyn ? ev.actor : null,
          removedBy: null,
          removeReason: null,
          doneSummary: null,
          status: 'active',
        }};
        if (dyn && ev.actor) {{
          r.lifecycleEdges.push({{ kind: 'spawn', from: ev.actor, to: ev.peer, ts: ev.ts }});
        }}
      }} else if (ev.kind === 'peer_removed' && ev.peer) {{
        if (!r.peers[ev.peer]) {{
          r.peerOrder.push(ev.peer);
          r.peers[ev.peer] = {{ name: ev.peer, dynamic: false, leader: false }};
        }}
        r.peers[ev.peer].status = 'removed';
        r.peers[ev.peer].removedBy = ev.actor || 'system';
        r.peers[ev.peer].removeReason = ev.data?.reason || 'removed';
        if (ev.actor) {{
          r.lifecycleEdges.push({{ kind: 'remove', from: ev.actor, to: ev.peer, ts: ev.ts }});
        }}
      }} else if (ev.kind === 'peer_done' && ev.peer) {{
        if (r.peers[ev.peer] && r.peers[ev.peer].status !== 'removed') {{
          r.peers[ev.peer].status = 'done';
          r.peers[ev.peer].doneSummary = ev.data?.summary || 'done';
        }}
      }} else if (ev.kind === 'message') {{
        const sender = ev.actor || 'system';
        const target = ev.target || 'all';
        const m = {{ seq: ev.data?.seq, sender, to: target, tag: ev.data?.tag || 'message', body: ev.data?.body || '', ts: ev.ts }};
        r.messages.push(m);
        r.latestMsg = m;
        if (sender !== 'system') {{
          const targets = target === 'all'
            ? r.peerOrder.filter(p => p !== sender && r.peers[p]?.status !== 'removed')
            : [target];
          for (const t of targets) {{
            if (!r.peers[t]) continue;
            const k = `${{sender}}->${{t}}`;
            r.msgEdges[k] = (r.msgEdges[k] || 0) + 1;
          }}
        }}
      }}
    }}
  }}
  return {{ rooms, nodes, handoffs, latestEvent: slice[slice.length - 1] || null }};
}}

function renderHeader(snap) {{
  document.getElementById('runTitle').textContent = STATE.name || STATE.run_id || 'Flotilla';
  const sp = document.getElementById('statusPill');
  sp.textContent = STATE.status || 'running';
  sp.className = 'pill ' + (STATE.status || 'running');
  document.getElementById('livePill').style.display = LIVE_MODE ? 'inline-flex' : 'none';

  const rooms = Object.values(snap.rooms);
  const allPeers = rooms.flatMap(r => Object.values(r.peers));
  const spawned = allPeers.filter(p => p.dynamic).length;
  const removed = allPeers.filter(p => p.status === 'removed').length;
  const msgs = rooms.reduce((acc, r) => acc + r.messages.length, 0);

  document.getElementById('metrics').innerHTML = `
    <span class="metric">Nodes <strong>${{(STATE.nodes || []).length}}</strong></span>
    <span class="metric">Peers <strong>${{allPeers.length}}</strong>${{spawned ? ` (<span style="color:#38bdf8">+${{spawned}}</span>` + (removed ? ` / <span style="color:#f87171">-${{removed}}</span>)` : ')') : ''}}</span>
    <span class="metric">Messages <strong>${{msgs}}</strong></span>
    <span class="metric">Cost <strong>$${{Number(STATE.total_cost_usd || 0).toFixed(4)}}</strong></span>
  `;

  const max = (STATE.events || []).length;
  const slider = document.getElementById('slider');
  slider.max = max;
  slider.value = CURSOR;
  document.getElementById('stepCounter').textContent = `${{CURSOR}} / ${{max}}`;
  const le = snap.latestEvent;
  document.getElementById('stepBanner').textContent = le
    ? `[${{shortTs(le.ts)}}] ${{le.kind}} ${{le.peer || le.actor || le.node || ''}}`
    : 'Start of run';
}}

function renderSwarmGraph(snap) {{
  const svg = document.getElementById('graph');
  const roomIds = Array.from(new Set([...(STATE.rooms || []).map(r => r.room_id), ...Object.keys(snap.rooms)]));
  const bar = document.getElementById('roomBar');
  bar.innerHTML = roomIds.map(rid =>
    `<button class="${{rid === SELECTED_ROOM ? 'active' : ''}}" onclick="setRoom('${{esc(rid)}}')">Room: ${{esc(rid)}}</button>`
  ).join('');

  if (!SELECTED_ROOM || !roomIds.includes(SELECTED_ROOM)) SELECTED_ROOM = roomIds[0] || null;
  const room = SELECTED_ROOM ? snap.rooms[SELECTED_ROOM] : null;

  document.getElementById('legend').innerHTML = `
    <span><i class="swatch" style="background:#38bdf8"></i>Active peer</span>
    <span><i class="swatch" style="border:2px dashed #38bdf8;background:transparent"></i>Spawned at runtime</span>
    <span><i class="swatch" style="background:#22c55e"></i>Done / Spawn arrow</span>
    <span><i class="swatch" style="background:#ef4444"></i>Removed / Remove arrow</span>
  `;

  if (!room || room.peerOrder.length === 0) {{
    svg.innerHTML = `<text x="480" y="310" text-anchor="middle" fill="#8b9bb4" font-size="14">No peers active at event #${{CURSOR}}. Scrub forward or switch to Workflow DAG.</text>`;
    return;
  }}

  const cx = 480, cy = 310;
  const n = room.peerOrder.length;
  const radius = n <= 2 ? 175 : Math.min(225, 130 + n * 18);
  const pos = {{}};
  room.peerOrder.forEach((name, idx) => {{
    const angle = (-Math.PI / 2) + (2 * Math.PI * idx / n);
    pos[name] = {{ x: cx + radius * Math.cos(angle), y: cy + radius * Math.sin(angle), color: peerColor(name, idx) }};
  }});

  let out = `
    <defs>
      <marker id="arr-msg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
      </marker>
      <marker id="arr-spawn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#22c55e" />
      </marker>
      <marker id="arr-remove" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444" />
      </marker>
    </defs>
    <circle cx="${{cx}}" cy="${{cy}}" r="${{radius}}" fill="none" stroke="#1e293b" stroke-dasharray="4 6" stroke-width="1.5" />
    <text x="${{cx}}" y="${{cy - 6}}" text-anchor="middle" fill="#64748b" font-size="11" font-weight="700" letter-spacing="1.2">ROOM</text>
    <text x="${{cx}}" y="${{cy + 13}}" text-anchor="middle" fill="#94a3b8" font-size="13" font-family="monospace">${{esc(room.room_id)}}</text>
  `;

  function edgePath(a, b, bend) {{
    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist, uy = dy / dist;
    const sx = a.x + ux * 46, sy = a.y + uy * 46;
    const ex = b.x - ux * 50, ey = b.y - uy * 50;
    const mx = (sx + ex) / 2 - uy * bend;
    const my = (sy + ey) / 2 + ux * bend;
    return {{ d: `M ${{sx}} ${{sy}} Q ${{mx}} ${{my}} ${{ex}} ${{ey}}`, lx: mx, ly: my }};
  }}

  // Message edges
  for (const [k, count] of Object.entries(room.msgEdges)) {{
    const [src, dst] = k.split('->');
    if (!pos[src] || !pos[dst]) continue;
    const isLatest = room.latestMsg && room.latestMsg.sender === src && (room.latestMsg.to === 'all' || room.latestMsg.to === dst);
    const p = edgePath(pos[src], pos[dst], 24);
    const w = Math.min(5, 1.4 + count * 0.7);
    out += `<path d="${{p.d}}" fill="none" stroke="${{isLatest ? '#7dd3fc' : 'rgba(56,189,248,0.45)'}}" stroke-width="${{isLatest ? w + 1.2 : w}}" marker-end="url(#arr-msg)" />`;
    out += `<rect x="${{p.lx - 11}}" y="${{p.ly - 9}}" width="22" height="17" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="1" />`;
    out += `<text x="${{p.lx}}" y="${{p.ly + 3}}" text-anchor="middle" fill="#bae6fd" font-size="10" font-family="monospace">${{count}}</text>`;
  }}

  // Dynamic spawn / remove lifecycle arrows
  for (const le of room.lifecycleEdges) {{
    if (!pos[le.from] || !pos[le.to]) continue;
    const isSpawn = le.kind === 'spawn';
    const p = edgePath(pos[le.from], pos[le.to], isSpawn ? -42 : 48);
    const col = isSpawn ? '#22c55e' : '#ef4444';
    const marker = isSpawn ? 'url(#arr-spawn)' : 'url(#arr-remove)';
    out += `<path d="${{p.d}}" fill="none" stroke="${{col}}" stroke-width="2" stroke-dasharray="${{isSpawn ? '6 4' : '3 3'}}" marker-end="${{marker}}" />`;
    out += `<rect x="${{p.lx - 26}}" y="${{p.ly - 9}}" width="52" height="17" rx="4" fill="#0b0f17" stroke="${{col}}" stroke-width="1" />`;
    out += `<text x="${{p.lx}}" y="${{p.ly + 3}}" text-anchor="middle" fill="${{col}}" font-size="9.5" font-weight="700">${{isSpawn ? '+ SPAWN' : '× REMOVE'}}</text>`;
  }}

  // Peer nodes
  for (const name of room.peerOrder) {{
    const p = room.peers[name];
    const pt = pos[name];
    const removed = p.status === 'removed';
    const done = p.status === 'done';
    const selected = SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer' && SELECTED_ENTITY.name === name;
    const strokeCol = removed ? '#ef4444' : done ? '#22c55e' : pt.color;
    const op = removed ? 0.52 : 1;

    out += `<g transform="translate(${{pt.x}},${{pt.y}})" style="cursor:pointer;opacity:${{op}}" onclick="selectPeer('${{esc(room.room_id)}}','${{esc(name)}}')">`;
    if (p.dynamic) {{
      out += `<circle r="47" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5 4" />`;
    }}
    if (selected) {{
      out += `<circle r="52" fill="none" stroke="#f8fafc" stroke-width="2" opacity="0.7" />`;
    }}
    out += `<circle r="40" fill="#111827" stroke="${{strokeCol}}" stroke-width="2.5" />`;
    if (p.leader) {{
      out += `<rect x="-26" y="-54" width="52" height="16" rx="8" fill="#f59e0b" />`;
      out += `<text x="0" y="-43" text-anchor="middle" fill="#0b0f17" font-size="9" font-weight="800">★ LEADER</text>`;
    }} else if (p.dynamic) {{
      out += `<rect x="-30" y="-54" width="60" height="16" rx="8" fill="#0284c7" />`;
      out += `<text x="0" y="-43" text-anchor="middle" fill="#f8fafc" font-size="9" font-weight="700">SPAWNED</text>`;
    }}
    out += `<text x="0" y="-2" text-anchor="middle" fill="#f8fafc" font-size="13" font-weight="700"${{removed ? ' text-decoration="line-through"' : ''}}>${{esc(name)}}</text>`;
    out += `<text x="0" y="14" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="monospace">${{esc(p.agent || p.service || 'peer')}}</text>`;
    const badgeCol = removed ? '#ef4444' : done ? '#22c55e' : '#38bdf8';
    const badgeTxt = removed ? 'REMOVED' : done ? '✓ DONE' : 'ACTIVE';
    out += `<rect x="-28" y="29" width="56" height="16" rx="8" fill="#0b0f17" stroke="${{badgeCol}}" stroke-width="1" />`;
    out += `<text x="0" y="40" text-anchor="middle" fill="${{badgeCol}}" font-size="9" font-weight="700">${{badgeTxt}}</text>`;
    out += `</g>`;
  }}

  svg.innerHTML = out;
}}

function renderDagGraph(snap) {{
  const svg = document.getElementById('graph');
  document.getElementById('roomBar').innerHTML = '';
  document.getElementById('legend').innerHTML = `
    <span><i class="swatch" style="background:#22c55e"></i>Succeeded</span>
    <span><i class="swatch" style="background:#38bdf8"></i>Running</span>
    <span><i class="swatch" style="background:#ef4444"></i>Failed</span>
    <span><i class="swatch" style="background:#f59e0b"></i>Artifact handoff</span>
  `;

  const nodeList = Object.values(snap.nodes);
  if (nodeList.length === 0) {{
    svg.innerHTML = `<text x="480" y="310" text-anchor="middle" fill="#8b9bb4" font-size="14">No workflow nodes recorded yet.</text>`;
    return;
  }}

  // Simple layered layout from handoffs
  const depth = {{}};
  nodeList.forEach(n => depth[n.name] = 0);
  for (let pass = 0; pass < nodeList.length; pass++) {{
    for (const h of snap.handoffs) {{
      if (depth[h.from] !== undefined && depth[h.to] !== undefined) {{
        depth[h.to] = Math.max(depth[h.to], depth[h.from] + 1);
      }}
    }}
  }}
  const layers = {{}};
  for (const n of nodeList) {{
    const d = depth[n.name] || 0;
    (layers[d] = layers[d] || []).push(n);
  }}
  const layerKeys = Object.keys(layers).map(Number).sort((a,b) => a - b);
  const colStep = 900 / Math.max(1, layerKeys.length);
  const pos = {{}};
  layerKeys.forEach((lk, ci) => {{
    const arr = layers[lk];
    const rowStep = 540 / Math.max(1, arr.length);
    arr.forEach((n, ri) => {{
      pos[n.name] = {{ x: 80 + ci * colStep + colStep * 0.4, y: 50 + ri * rowStep + rowStep * 0.45 }};
    }});
  }});

  let out = `
    <defs>
      <marker id="arr-ho" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b" />
      </marker>
    </defs>
  `;

  for (const h of snap.handoffs) {{
    const a = pos[h.from], b = pos[h.to];
    if (!a || !b) continue;
    const sx = a.x + 86, sy = a.y, ex = b.x - 90, ey = b.y;
    const mx = (sx + ex) / 2;
    out += `<path d="M ${{sx}} ${{sy}} C ${{mx}} ${{sy}}, ${{mx}} ${{ey}}, ${{ex}} ${{ey}}" fill="none" stroke="#f59e0b" stroke-width="2" marker-end="url(#arr-ho)" />`;
    out += `<text x="${{mx}}" y="${{(sy+ey)/2 - 6}}" text-anchor="middle" fill="#fcd34d" font-size="10" font-family="monospace">${{esc(h.artifact)}}</text>`;
  }}

  for (const n of nodeList) {{
    const pt = pos[n.name];
    const st = n.liveStatus || n.status || 'pending';
    const col = st === 'succeeded' ? '#22c55e' : st === 'failed' ? '#ef4444' : st === 'running' ? '#38bdf8' : '#64748b';
    out += `<g transform="translate(${{pt.x - 84}},${{pt.y - 34}})" style="cursor:pointer" onclick="selectNode('${{esc(n.name)}}')">`;
    out += `<rect width="168" height="68" rx="10" fill="#111827" stroke="${{col}}" stroke-width="2" />`;
    out += `<text x="12" y="22" fill="#f8fafc" font-size="12.5" font-weight="700">${{esc(n.name.slice(0, 20))}}</text>`;
    out += `<text x="12" y="40" fill="#94a3b8" font-size="10.5" font-family="monospace">${{esc(n.kind)}}${{n.dynamic ? ' · dynamic' : ''}}</text>`;
    out += `<text x="12" y="56" fill="${{col}}" font-size="10" font-weight="700">${{esc(st.toUpperCase())}} · $${{Number(n.cost_usd || 0).toFixed(4)}}</text>`;
    out += `</g>`;
  }}

  svg.innerHTML = out;
}}

function selectPeer(roomId, name) {{
  SELECTED_ENTITY = {{ type: 'peer', roomId, name }};
  render();
}}

function selectNode(name) {{
  SELECTED_ENTITY = {{ type: 'node', name }};
  render();
}}

function renderInspector(snap) {{
  const box = document.getElementById('inspector');
  if (!SELECTED_ENTITY) {{
    const usage = STATE.model_usage || {{}};
    const models = Object.entries(usage);
    if (models.length > 0) {{
      box.innerHTML = `<h3>Model Usage</h3><div class="kv">` +
        models.map(([m, u]) => `<div class="k">${{esc(m)}}</div><div class="v">$${{Number(u.cost_usd||0).toFixed(4)}} (${{u.n_input_tokens||0}} in / ${{u.n_output_tokens||0}} out)</div>`).join('') +
        `</div>`;
    }} else {{
      box.innerHTML = `<h3>Inspector</h3><div style="color:var(--muted)">Click any peer or node on the canvas to inspect its details.</div>`;
    }}
    return;
  }}

  if (SELECTED_ENTITY.type === 'peer') {{
    const r = snap.rooms[SELECTED_ENTITY.roomId];
    const p = r && r.peers[SELECTED_ENTITY.name];
    if (!p) {{ box.innerHTML = `<h3>Peer</h3><div style="color:var(--muted)">Not active at event #${{CURSOR}}.</div>`; return; }}
    box.innerHTML = `
      <h3>Peer · ${{esc(p.name)}}</h3>
      <div class="kv">
        <div class="k">Status</div><div class="v">${{esc(p.status)}}</div>
        <div class="k">Agent</div><div class="v">${{esc(p.agent || 'default')}}</div>
        <div class="k">Service</div><div class="v">${{esc(p.service || p.name)}}</div>
        <div class="k">Role</div><div class="v">${{p.leader ? 'leader' : (p.dynamic ? 'spawned peer' : 'initial peer')}}</div>
        ${{p.spawnedBy ? `<div class="k">Spawned By</div><div class="v">${{esc(p.spawnedBy)}}</div>` : ''}}
        ${{p.removedBy ? `<div class="k">Removed By</div><div class="v">${{esc(p.removedBy)}} (${{esc(p.removeReason)}})</div>` : ''}}
        ${{p.doneSummary ? `<div class="k">Done Summary</div><div class="v">${{esc(p.doneSummary)}}</div>` : ''}}
      </div>
    `;
    return;
  }}

  const n = snap.nodes[SELECTED_ENTITY.name];
  if (!n) return;
  box.innerHTML = `
    <h3>Node · ${{esc(n.name)}}</h3>
    <div class="kv">
      <div class="k">Kind</div><div class="v">${{esc(n.kind)}}</div>
      <div class="k">Status</div><div class="v">${{esc(n.liveStatus || n.status)}}</div>
      <div class="k">Agent</div><div class="v">${{esc(n.agent_name || n.harness || 'default')}}</div>
      <div class="k">Model</div><div class="v">${{esc(n.model || '-')}}</div>
      <div class="k">Image</div><div class="v">${{esc(n.image || '-')}}</div>
      <div class="k">Cost</div><div class="v">$${{Number(n.cost_usd || 0).toFixed(4)}}</div>
      <div class="k">Outputs</div><div class="v">${{esc((n.outputs || []).join(', ') || '-')}}</div>
      ${{n.rewards ? `<div class="k">Rewards</div><div class="v">${{esc(JSON.stringify(n.rewards))}}</div>` : ''}}
      ${{n.error ? `<div class="k">Error</div><div class="v" style="color:#fca5a5">${{esc(n.error)}}</div>` : ''}}
    </div>
  `;
}}

function renderFeed(scrollIntoView = false) {{
  const feed = document.getElementById('feed');
  const events = STATE.events || [];
  if (events.length === 0) {{
    feed.innerHTML = `<div class="empty">Waiting for events...</div>`;
    return;
  }}

  const items = [];
  events.forEach((ev, idx) => {{
    if (FEED_FILTER === 'message' && ev.kind !== 'message') return;
    if (FEED_FILTER === 'membership' && !['peer_joined', 'peer_removed', 'peer_done'].includes(ev.kind)) return;
    if (FEED_FILTER === 'node' && !['node_started', 'node_finished', 'artifact_handoff'].includes(ev.kind)) return;

    let body = '';
    if (ev.kind === 'message') {{
      body = `<strong>${{esc(ev.actor)}}</strong> → <em>${{esc(ev.target || 'all')}}</em>: ${{esc(ev.data?.body || '')}}`;
    }} else if (ev.kind === 'peer_joined') {{
      body = ev.data?.dynamic
        ? `<strong>${{esc(ev.actor)}}</strong> spawned <strong>${{esc(ev.peer)}}</strong> (agent: ${{esc(ev.data?.agent || 'default')}}, svc: ${{esc(ev.data?.service || '-')}})`
        : `<strong>${{esc(ev.peer)}}</strong> joined room <code>${{esc(ev.room_id)}}</code>${{ev.data?.leader ? ' (leader)' : ''}}`;
    }} else if (ev.kind === 'peer_removed') {{
      body = `<strong>${{esc(ev.actor)}}</strong> removed <strong>${{esc(ev.peer)}}</strong> (${{esc(ev.data?.reason || 'removed')}})`;
    }} else if (ev.kind === 'peer_done') {{
      body = `<strong>${{esc(ev.peer)}}</strong> finished: ${{esc(ev.data?.summary || 'done')}}`;
    }} else if (ev.kind === 'artifact_handoff') {{
      body = `<strong>${{esc(ev.actor)}}</strong> → <strong>${{esc(ev.target)}}</strong>: <code>${{esc(ev.data?.artifact || '*')}}</code> → <code>${{esc(ev.data?.mount_as || '')}}</code>`;
    }} else if (ev.kind === 'node_started') {{
      body = `Started <strong>${{esc(ev.node)}}</strong> (${{esc(ev.data?.kind || 'agent')}})`;
    }} else if (ev.kind === 'node_finished') {{
      body = `Finished <strong>${{esc(ev.node)}}</strong> → <strong>${{esc(ev.data?.status || '')}}</strong> ($${{Number(ev.data?.cost_usd || 0).toFixed(4)}})`;
    }} else if (ev.kind === 'user_message') {{
      body = `<strong>USER</strong>: ${{esc(ev.data?.body || '')}}`;
    }} else if (ev.kind === 'user_reply') {{
      body = `<strong>APP REPLY</strong> (${{esc(ev.actor || 'app')}}): ${{esc(ev.data?.body || '')}}`;
    }} else if (ev.kind === 'session_status') {{
      body = `Session status → <strong>${{esc(ev.data?.status || '')}}</strong> ${{esc(ev.data?.detail || '')}}`;
    }}

    const stepNum = idx + 1;
    const cls = stepNum === CURSOR ? 'ev-card current' : (stepNum > CURSOR ? 'ev-card future' : 'ev-card');
    items.push(`
      <div class="${{cls}}" data-step="${{stepNum}}" onclick="onScrub(${{stepNum}})">
        <div class="ev-top">
          <span class="ev-kind k-${{esc(ev.kind)}}">${{esc(ev.kind.replace('_', ' '))}}</span>
          <span class="ev-time">#${{stepNum}} · ${{shortTs(ev.ts)}}</span>
        </div>
        <div class="ev-body">${{body}}</div>
      </div>
    `);
  }});
  const prevScroll = feed.scrollTop;
  feed.innerHTML = items.join('') || `<div class="empty">No events match filter.</div>`;
  if (scrollIntoView) {{
    let target = feed.querySelector('.ev-card.current');
    if (!target) {{
      const cards = Array.from(feed.querySelectorAll('.ev-card[data-step]'));
      for (const c of cards) {{
        if (Number(c.getAttribute('data-step')) <= CURSOR) target = c;
      }}
    }}
    if (target) {{
      target.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
    }} else if (CURSOR === 0) {{
      feed.scrollTop = 0;
    }}
  }} else {{
    feed.scrollTop = prevScroll;
  }}
}}

function render(scrollFeed = false) {{
  const snap = replayAtCursor(STATE.events || []);
  renderHeader(snap);
  if (CURRENT_VIEW === 'swarm') renderSwarmGraph(snap);
  else renderDagGraph(snap);
  renderInspector(snap);
  renderFeed(scrollFeed);
}}

document.addEventListener('keydown', (e) => {{
  if (['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
  if (e.key === 'ArrowRight') {{ e.preventDefault(); stepBy(1); }}
  else if (e.key === 'ArrowLeft') {{ e.preventDefault(); stepBy(-1); }}
  else if (e.key === ' ') {{ e.preventDefault(); togglePlay(); }}
}});

render(true);

if (LIVE_MODE) {{
  setInterval(async () => {{
    try {{
      const res = await fetch(STATE_URL, {{ cache: 'no-store' }});
      if (!res.ok) return;
      const next = await res.json();
      const prevLen = (STATE.events || []).length;
      const nextLen = (next.events || []).length;
      const changed = (
        nextLen !== prevLen ||
        next.status !== STATE.status ||
        next.total_cost_usd !== STATE.total_cost_usd
      );
      if (!changed) return;
      STATE = next;
      const followLatest = PINNED_END || CURSOR === prevLen;
      if (followLatest) {{
        CURSOR = nextLen;
      }}
      if (!SELECTED_ROOM && STATE.rooms && STATE.rooms.length > 0) {{
        SELECTED_ROOM = STATE.rooms[0].room_id;
        CURRENT_VIEW = 'swarm';
      }}
      render(followLatest && nextLen > prevLen);
    }} catch (_err) {{}}
  }}, 1000);
}}
</script>
</body>
</html>
"""


def render_viz_terminal(run_dir: Path | str, console: Console) -> None:
    """Render a concise terminal visualization of workflow nodes, handoffs, and dynamic swarms."""
    state = load_viz_state(run_dir)
    header = (
        f"[bold]{state['name']}[/bold]  ({state['run_id']})\n"
        f"Status: [bold]{state['status']}[/bold]  |  "
        f"Nodes: {len(state['nodes'])}  |  "
        f"Rooms: {len(state['rooms'])}  |  "
        f"Events: {len(state['events'])}  |  "
        f"Cost: ${state['total_cost_usd']:.4f}"
    )
    console.print(Panel(header, title="Flotilla Swarm Visualizer", border_style="cyan"))

    if state["nodes"]:
        table = Table(title="Workflow / DAG Nodes")
        table.add_column("Node", style="bold")
        table.add_column("Kind", style="cyan")
        table.add_column("Status")
        table.add_column("Agent / Model")
        table.add_column("Cost")
        for n in state["nodes"]:
            am = "/".join(x for x in (n.get("agent_name"), n.get("model")) if x) or "-"
            table.add_row(
                str(n["name"]),
                f"{n.get('kind', 'agent')}{' (dynamic)' if n.get('dynamic') else ''}",
                str(n.get("status", "-")),
                am,
                f"${float(n.get('cost_usd') or 0.0):.4f}",
            )
        console.print(table)

    if state["handoffs"]:
        htree = Tree("[bold yellow]Artifact Handoffs[/bold yellow]")
        for h in state["handoffs"]:
            htree.add(
                f"[bold]{h['from']}[/bold] ──({h['artifact']} -> {h['mount_as']})──▶ [bold]{h['to']}[/bold]"
            )
        console.print(htree)

    for room in state["rooms"]:
        rtree = Tree(
            f"[bold cyan]Swarm Room: {room['room_id']}[/bold cyan] "
            f"({'dynamic' if room['dynamic'] else 'static'}, {len(room['messages'])} messages)"
        )
        peers_branch = rtree.add("[bold]Peers[/bold]")
        for p in room["peers"]:
            tags: list[str] = []
            if p.get("leader"):
                tags.append("★ leader")
            if p.get("dynamic"):
                tags.append(f"+ spawned by {p.get('spawned_by')}")
            if p.get("status") == "removed":
                tags.append(f"✗ removed by {p.get('removed_by')} ({p.get('remove_reason')})")
            elif p.get("status") == "done":
                tags.append("✓ done")
            else:
                tags.append("active")
            peers_branch.add(
                f"[bold]{p['name']}[/bold] ({p.get('agent') or p.get('service') or 'peer'}) "
                f"— {', '.join(tags)}"
            )

        if room["messages"]:
            msg_branch = rtree.add("[bold]Message Flow[/bold]")
            for m in room["messages"][-25:]:
                preview = str(m["body"]).replace("\n", " ")[:120]
                msg_branch.add(
                    f"[dim]#{m['seq']}[/dim] [cyan]{m['sender']}[/cyan] → "
                    f"[magenta]{m['to']}[/magenta] [{m['tag']}]: {preview}"
                )
        console.print(rtree)
