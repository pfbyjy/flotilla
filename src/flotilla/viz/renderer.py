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


_TEXT_ARTIFACT_EXTS = {
    ".md",
    ".txt",
    ".py",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".lean",
    ".sh",
    ".sql",
    ".csv",
    ".ts",
    ".js",
    ".rs",
    ".go",
    ".c",
    ".cpp",
    ".h",
    ".tex",
}
_SKIP_ARTIFACT_NAMES = {
    "room-transcript.json",
    "room-transcript.jsonl",
    "ledger.json",
    "run-manifest.json",
    "session.json",
    "events.jsonl",
    "shell_agent_trace.json",
}
_MAX_ARTIFACT_BYTES = 131072


def _build_ledger_from_events(
    events: list[SwarmEvent], fallback_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Reconstruct ordered Research Ledger entries with refutation/verification propagation."""
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for ev in events:
        if ev.kind != "ledger_entry":
            continue
        data = ev.data or {}
        eid = str(data.get("id") or f"L{len(entries) + 1}")
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        kind = str(data.get("kind") or "hypothesis")
        status = str(data.get("status") or "proposed")
        refs = [str(r) for r in (data.get("refs") or []) if r]
        item = {
            "id": eid,
            "ts": data.get("ts") or ev.ts,
            "author": str(data.get("author") or ev.actor or "peer"),
            "kind": kind,
            "status": status,
            "title": str(data.get("title") or eid),
            "body": str(data.get("body") or ""),
            "refs": refs,
            "room_id": ev.room_id,
        }
        entries.append(item)
        if refs:
            ref_set = set(refs)
            for prev in entries[:-1]:
                if prev["id"] not in ref_set:
                    continue
                if kind == "refutation":
                    prev["status"] = "falsified"
                elif status == "verified" and prev["status"] == "proposed":
                    prev["status"] = "verified"

    if not entries and fallback_dir is not None and fallback_dir.is_dir():
        for lpath in sorted(fallback_dir.rglob("ledger.json")):
            if not lpath.is_file():
                continue
            try:
                raw = json.loads(lpath.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if isinstance(raw, list):
                for row in raw:
                    if isinstance(row, dict) and row.get("id") not in seen_ids:
                        seen_ids.add(str(row.get("id")))
                        entries.append(row)
    return entries


def _artifact_sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
    name = str(item.get("name") or "")
    base = Path(name).name.lower()
    if base == "answer.md":
        return (0, 0, name)
    if base.endswith(".md"):
        return (1, 0 if item.get("source") != "shared" else 1, name)
    if item.get("source") == "shared":
        return (2, 0, name)
    return (3, 0, name)


def _collect_artifacts(
    search_roots: list[tuple[Path, str]],
) -> list[dict[str, Any]]:
    """Scan output, artifact, and shared-file directories for readable text artifacts."""
    found: dict[str, dict[str, Any]] = {}
    seen_content: set[tuple[int, str]] = set()
    for root, source in search_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if (
                p.name in _SKIP_ARTIFACT_NAMES
                or p.name.endswith("_ledger.json")
                or p.name.startswith(".")
            ):
                continue
            if p.suffix.lower() not in _TEXT_ARTIFACT_EXTS:
                continue
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                rel = p.name
            key = f"shared/{rel}" if source == "shared" else rel
            if key in found:
                continue
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            sig = (len(raw), raw[:512].decode("utf-8", errors="ignore"))
            if sig in seen_content:
                continue
            seen_content.add(sig)
            truncated = len(raw) > _MAX_ARTIFACT_BYTES
            text = raw[:_MAX_ARTIFACT_BYTES].decode("utf-8", errors="replace")
            found[key] = {
                "name": key,
                "source": source,
                "ext": p.suffix.lower(),
                "size": len(raw),
                "truncated": truncated,
                "content": text,
            }
    return sorted(found.values(), key=_artifact_sort_key)


def _build_forum_from_events(
    events: list[SwarmEvent], fallback_dir: Path | None = None
) -> dict[str, Any]:
    """Reconstruct RFC 0005 Forum state (agents, topics, threaded posts, likes) from events or disk."""
    agents: dict[str, dict[str, Any]] = {}
    topics: dict[int, dict[str, Any]] = {}
    likes: dict[int, list[str]] = {}
    for ev in events:
        d = ev.data or {}
        if ev.kind == "agent_registered":
            u = str(d.get("username") or ev.peer or ev.actor or "")
            if u:
                agents[u] = dict(d)
        elif ev.kind == "forum_post":
            tid = int(d.get("topic_id") or 1)
            t = topics.setdefault(
                tid,
                {
                    "id": tid,
                    "title": str(d.get("topic_title") or f"Topic #{tid}"),
                    "tags": list(d.get("tags") or []),
                    "created_by": str(d.get("username") or ev.actor or "peer"),
                    "created_at": d.get("created_at") or ev.ts,
                    "last_posted_at": d.get("created_at") or ev.ts,
                    "posts_count": 0,
                    "posts": [],
                },
            )
            pid = int(d.get("id") or len(t["posts"]) + 1)
            if not any(p["id"] == pid for p in t["posts"]):
                t["posts"].append({**d, "id": pid, "likes": []})
                t["posts_count"] = len(t["posts"])
                t["last_posted_at"] = d.get("created_at") or ev.ts
        elif ev.kind == "forum_like":
            pid = int(d.get("post_id") or 0)
            u = str(ev.actor or "")
            if pid and u:
                lst = likes.setdefault(pid, [])
                if u not in lst:
                    lst.append(u)

    if not agents and not topics and fallback_dir is not None and fallback_dir.is_dir():
        for cand in sorted(fallback_dir.rglob("system/forum")):
            if cand.is_dir() and any(
                (cand / f).is_file() for f in ("topics.jsonl", "posts.jsonl", "agents.json")
            ):
                from flotilla.services.forum import ForumStore

                return ForumStore.load_snapshot_from_dir(cand)

    for t in topics.values():
        for p in t["posts"]:
            p["likes"] = likes.get(int(p["id"]), [])
    return {
        "agents": list(agents.values()),
        "topics": [topics[k] for k in sorted(topics.keys())],
        "boards": [],
        "messages": [],
    }


def _extract_available_agents(yaml_text: str | None) -> list[dict[str, str]]:
    if not yaml_text:
        return []
    try:
        from flotilla.models.app import SwarmApp
        from flotilla.models.workflow import Workflow

        wf = None
        try:
            app_obj = SwarmApp.model_validate_yaml(yaml_text)
            wf = app_obj.resolve_workflow()
        except Exception:  # noqa: BLE001
            wf = Workflow.model_validate_yaml(yaml_text)
        return [
            {"key": k, "model": str(spec.model or spec.harness or k)}
            for k, spec in sorted(wf.agents.items())
        ]
    except Exception:  # noqa: BLE001
        return []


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


def _extract_planned_dag(
    yaml_text: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse workflow/app YAML so the full DAG layout and edges are known ahead of time."""
    if not yaml_text:
        return [], []
    try:
        from flotilla.models.agents import AgentSpec, infer_provider
        from flotilla.models.app import SwarmApp
        from flotilla.models.workflow import Workflow, parse_input_ref

        try:
            app_obj = SwarmApp.model_validate_yaml(yaml_text)
            wf = (
                app_obj.resolve_workflow()
                if (app_obj.workflow is not None or app_obj.swarm is not None)
                else None
            )
        except Exception:  # noqa: BLE001
            wf = None
        if wf is None:
            wf = Workflow.model_validate_yaml(yaml_text)
    except Exception:  # noqa: BLE001
        return [], []

    planned_nodes: list[dict[str, Any]] = []
    planned_edges: list[dict[str, Any]] = []
    for jid, job in wf.jobs.items():
        agent_name: str | None = None
        harness: str | None = None
        model: str | None = None
        if isinstance(job.agent, str):
            agent_name = job.agent
            spec = wf.agents.get(job.agent)
            if spec is not None:
                harness = spec.harness or spec.import_path
                model = spec.model
        elif isinstance(job.agent, AgentSpec):
            harness = job.agent.harness or job.agent.import_path
            model = job.agent.model

        if job.swarm is not None:
            kind = "swarm"
            if model is None and job.swarm.peers:
                leader = next((p for p in job.swarm.peers if p.leader), job.swarm.peers[0])
                if isinstance(leader.agent, str) and leader.agent in wf.agents:
                    agent_name = leader.agent
                    model = wf.agents[leader.agent].model
        elif job.run is not None:
            kind = "host_command"
        elif job.uses is not None:
            kind = "harbor_task"
        else:
            kind = "agent"

        planned_outs = [Path(o.path).name for o in job.normalized_outputs()]
        policy_bits: list[str] = []
        if job.retry.max_attempts > 1:
            policy_bits.append(f"retry {job.retry.max_attempts}x")
        if job.on_error == "fallback":
            fb_lbl = (
                job.fallback_agent
                if isinstance(job.fallback_agent, str)
                else (
                    job.fallback_agent.model or job.fallback_agent.harness
                    if job.fallback_agent
                    else ""
                )
            )
            policy_bits.append(f"fallback → {fb_lbl}")
        elif job.on_error == "continue":
            policy_bits.append("on_error: continue")
        if job.join.mode == "quorum":
            policy_bits.append(f"quorum {job.join.min_succeeded}/{len(job.needs)}")
        swarm_room_id = (
            (job.swarm.effective_board().room_id or jid) if job.swarm is not None else None
        )
        planned_peers: list[dict[str, Any]] = []
        if job.swarm is not None:
            for p in job.swarm.peers:
                p_agent = p.agent if isinstance(p.agent, str) else None
                p_model: str | None = None
                p_harness: str | None = None
                if isinstance(p.agent, str) and p.agent in wf.agents:
                    p_model = wf.agents[p.agent].model
                    p_harness = wf.agents[p.agent].harness
                elif isinstance(p.agent, AgentSpec):
                    p_model = p.agent.model
                    p_harness = p.agent.harness
                planned_peers.append(
                    {
                        "name": p.name,
                        "agent": p_agent or p_harness,
                        "model": p_model,
                        "provider": infer_provider(p_model, p_harness)
                        if (p_model or p_harness)
                        else None,
                        "leader": p.leader,
                        "dynamic": False,
                        "status": "pending",
                    }
                )
        planned_nodes.append(
            {
                "name": jid,
                "kind": kind,
                "status": "pending",
                "agent_name": agent_name,
                "harness": harness,
                "model": model,
                "image": job.image or wf.environment.docker_image,
                "provider": wf.environment.provider,
                "cost_usd": 0.0,
                "rewards": None,
                "outputs": planned_outs,
                "started_at": None,
                "finished_at": None,
                "error": None,
                "dynamic": bool(job.swarm and job.swarm.effective_board().dynamic),
                "policy": " · ".join(policy_bits) if policy_bits else None,
                "room_id": swarm_room_id,
                "peers": planned_peers,
            }
        )

        input_sources: set[str] = set()
        for mount_as, ref in job.inputs.items():
            if ref.startswith("file:"):
                continue
            src_job, artifact = parse_input_ref(ref)
            if src_job in wf.jobs:
                input_sources.add(src_job)
                planned_edges.append(
                    {
                        "from": src_job,
                        "to": jid,
                        "artifact": artifact,
                        "mount_as": mount_as,
                        "planned": True,
                    }
                )
        for dep in job.needs:
            if dep in wf.jobs and dep not in input_sources:
                planned_edges.append(
                    {
                        "from": dep,
                        "to": jid,
                        "artifact": "needs",
                        "mount_as": "",
                        "planned": True,
                    }
                )

    return planned_nodes, planned_edges


def _load_workflow_yaml(run_dir: Path) -> tuple[str | None, str | None]:
    """Locate the workflow/app YAML (or task.toml fallback) saved with a run."""
    candidates: list[Path] = []
    for fname in ("app.yml", "app.yaml", "workflow.yml", "workflow.yaml", "task.toml"):
        candidates.append(run_dir / fname)
    for fname in ("app.yml", "app.yaml", "workflow.yml", "workflow.yaml"):
        if run_dir.parent != run_dir:
            candidates.append(run_dir.parent / fname)
    for cand in candidates:
        if cand.is_file():
            try:
                return cand.read_text(encoding="utf-8"), cand.name
            except OSError:
                continue
    compiled_dir = run_dir / "compiled_tasks"
    if compiled_dir.is_dir():
        for toml_path in sorted(compiled_dir.glob("*/task.toml")):
            try:
                return toml_path.read_text(encoding="utf-8"), f"{toml_path.parent.name}/task.toml"
            except OSError:
                continue
    return None, None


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
                            "model": me.model,
                            "provider": me.provider,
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

    workflow_yaml, workflow_source = _load_workflow_yaml(rdir)
    planned_nodes, planned_edges = _extract_planned_dag(workflow_yaml)

    # Seed node index with planned workflow nodes first so full DAG layout is known ahead of time.
    nodes_by_name: dict[str, dict[str, Any]] = {n["name"]: dict(n) for n in planned_nodes}
    if manifest is not None:
        for rec in manifest.nodes:
            prev = nodes_by_name.get(rec.name, {})
            nodes_by_name[rec.name] = {
                "name": rec.name,
                "kind": rec.kind,
                "status": rec.status,
                "agent_name": rec.agent_name or prev.get("agent_name"),
                "harness": rec.harness or prev.get("harness"),
                "model": rec.model or prev.get("model"),
                "image": rec.environment.docker_image or prev.get("image"),
                "provider": rec.environment.provider or prev.get("provider"),
                "cost_usd": rec.cost_usd,
                "rewards": rec.rewards,
                "outputs": sorted(set(rec.outputs.keys())) or prev.get("outputs", []),
                "started_at": rec.started_at.isoformat(),
                "finished_at": rec.finished_at.isoformat(),
                "error": rec.error,
                "dynamic": bool(prev.get("dynamic", False)),
                "policy": prev.get("policy"),
                "room_id": prev.get("room_id"),
                "peers": prev.get("peers", []),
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
            if entry.get("status") == "pending":
                entry["status"] = "running"
            if not entry.get("started_at"):
                entry["started_at"] = ev.ts
            for field, key in (("agent_name", "agent"), ("harness", "harness"), ("model", "model")):
                if not entry.get(field) and ev.data.get(key):
                    entry[field] = ev.data.get(key)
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
                    "model": ev.data.get("model"),
                    "provider": ev.data.get("provider"),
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
                        "model": ev.data.get("model"),
                        "provider": ev.data.get("provider"),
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

    ledger_entries = _build_ledger_from_events(events, fallback_dir=rdir)
    forum_state = _build_forum_from_events(events, fallback_dir=rdir)
    available_agents = _extract_available_agents(workflow_yaml)
    artifact_roots: list[tuple[Path, str]] = [
        (rdir / "outputs", "output"),
    ]
    trials_dir = rdir / "trials"
    if trials_dir.is_dir():
        for shared_dir in sorted(trials_dir.glob("*/step_artifacts/*/shared")):
            artifact_roots.append((shared_dir, "shared"))
        for step_dir in sorted(trials_dir.glob("*/step_artifacts/*")):
            artifact_roots.append((step_dir, "artifact"))
    artifacts = _collect_artifacts(artifact_roots)

    return {
        "run_id": manifest.run_id if manifest is not None else rdir.name,
        "name": manifest.name if manifest is not None else rdir.name,
        "run_dir": str(rdir),
        "status": run_status,
        "total_cost_usd": total_cost,
        "model_usage": model_usage,
        "workflow_yaml": workflow_yaml,
        "workflow_source": workflow_source,
        "nodes": list(nodes_by_name.values()),
        "planned_edges": planned_edges,
        "handoffs": handoffs,
        "ledger": ledger_entries,
        "forum": forum_state,
        "available_agents": available_agents,
        "artifacts": artifacts,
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
    sessions_url: str | None = None,
    control_url: str | None = None,
    message_url: str | None = None,
    stop_url: str | None = None,
    forum_url: str | None = None,
    state: dict[str, Any] | None = None,
) -> str:
    """Render a self-contained dark-mode interactive HTML visualizer for a Flotilla run."""
    state = state if state is not None else load_viz_state(run_dir)
    initial_json = _safe_json_for_script(state)
    live_flag = "true" if live else "false"
    state_url_json = json.dumps(state_url)
    control_url_json = json.dumps(control_url or "")
    message_url_json = json.dumps(message_url or "")
    stop_url_json = json.dumps(stop_url or "")
    forum_url_json = json.dumps(forum_url or "")
    title = f"Flotilla Viz — {state['name']}"
    back_link_html = (
        f'<a href="{sessions_url}" style="text-decoration:none;padding:4px 9px;border-radius:6px;'
        f'border:1px solid var(--border);background:var(--panel2);color:#bae6fd;font-size:11.5px;font-weight:600">'
        f"← All Swarms</a>"
        if sessions_url
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous" onload="if(typeof typesetAllMath==='function') typesetAllMath();"></script>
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
    flex: 1; display: grid; grid-template-columns: 1fr 420px; min-height: 0;
  }}
  .tab-badge {{
    display: inline-flex; align-items: center; justify-content: center;
    min-width: 18px; height: 16px; padding: 0 5px; margin-left: 5px;
    border-radius: 999px; font-size: 10px; font-weight: 700;
    background: rgba(56,189,248,.18); color: #7dd3fc;
  }}
  .tab-badge.empty {{ display: none; }}
  .canvas-wrap {{
    position: relative; overflow: hidden;
    background-image: radial-gradient(#1f2b42 1px, transparent 1px);
    background-size: 22px 22px;
  }}
  svg {{ width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; user-select: none; }}
  svg.panning {{ cursor: grabbing; }}
  .room-bar {{
    position: absolute; top: 12px; left: 12px; display: flex; gap: 6px; z-index: 5; flex-wrap: wrap;
  }}
  .zoom-bar {{
    position: absolute; top: 12px; right: 12px; display: flex; align-items: center; gap: 4px; z-index: 5;
    background: rgba(17,24,39,.9); border: 1px solid var(--border); border-radius: 8px; padding: 4px 6px;
  }}
  .zoom-bar button {{ padding: 2px 8px; font-size: 12px; font-weight: 700; min-width: 28px; }}
  .zoom-pct {{
    min-width: 42px; text-align: center; font-size: 11px; color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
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
  .kv {{ display: grid; grid-template-columns: minmax(92px, 150px) 1fr; gap: 4px 10px; font-size: 12px; }}
  .kv .k {{ color: var(--muted); word-break: break-word; }}
  .kv .v {{ color: var(--text); word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }}
  .feed-head {{
    padding: 8px 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap;
  }}
  .feed-filters {{ display: flex; gap: 3px; flex-wrap: wrap; }}
  .feed-filters button {{ padding: 3px 6px; font-size: 10.5px; }}
  .feed {{ flex: 1; overflow-y: auto; padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; }}
  .ev-card {{
    padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel2); cursor: pointer; transition: border-color .12s;
  }}
  .ev-card:hover {{ border-color: var(--accent); }}
  .ev-card.current {{ border-color: var(--accent); box-shadow: 0 0 0 1px rgba(56,189,248,.35); }}
  .ev-card.future {{ opacity: .35; }}
  .ev-card.compact {{ padding: 5px 9px; background: #0f1625; }}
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
  .k-ledger_entry {{ background: rgba(167,139,250,.22); color: #c4b5fd; }}
  .k-file_shared {{ background: rgba(245,158,11,.20); color: #fde68a; }}
  .k-tool_activity {{ background: rgba(100,116,139,.20); color: #94a3b8; }}
  .ev-time {{ font-size: 10px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .ev-body {{ font-size: 12px; color: var(--text); word-break: break-word; line-height: 1.48; }}
  .ev-md-clamp {{
    position: relative; max-height: 175px; overflow: hidden; margin-top: 4px;
  }}
  .ev-md-clamp.clamped::after {{
    content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 34px;
    background: linear-gradient(transparent, var(--panel2)); pointer-events: none;
  }}
  .ev-actions {{
    margin-top: 6px; display: flex; align-items: center; justify-content: flex-end; gap: 6px;
  }}
  .btn-read {{
    padding: 2px 8px; font-size: 11px; border-radius: 5px;
    background: rgba(56,189,248,.12); border: 1px solid rgba(56,189,248,.35); color: #7dd3fc;
  }}
  .btn-read:hover {{ background: rgba(56,189,248,.22); }}
  .tool-line {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px;
    color: #94a3b8; display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }}
  .tool-ok {{ color: #4ade80; font-weight: 700; flex-shrink: 0; }}
  .tool-err {{ color: #f87171; font-weight: 700; flex-shrink: 0; }}
  .empty {{ padding: 24px; text-align: center; color: var(--muted); }}
  .overlay-panel {{
    display: none; position: absolute; inset: 0; background: #0b101b;
    flex-direction: column; z-index: 6;
  }}
  .overlay-panel.open {{ display: flex; }}
  .panel-toolbar {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }}
  .panel-tabs {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .panel-meta {{ color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }}
  .panel-scroll {{
    flex: 1; overflow: auto; padding: 20px 24px;
  }}
  .yaml-body {{
    flex: 1; overflow: auto; margin: 0; padding: 14px 16px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.55;
    tab-size: 2;
  }}
  .yaml-line {{ display: flex; gap: 14px; white-space: pre; }}
  .yaml-line:hover {{ background: rgba(56,189,248,.06); }}
  .yln {{ color: #475569; min-width: 34px; text-align: right; user-select: none; }}
  .yc {{ color: #64748b; font-style: italic; }}
  .yk {{ color: #7dd3fc; }}
  .yv {{ color: #e2e8f0; }}
  .ys {{ color: #86efac; }}
  .yb {{ color: #fbbf24; }}

  /* Rich Markdown typography */
  .md-body {{
    color: #d7e2f2; font-size: 13.5px; line-height: 1.65; word-break: break-word;
  }}
  .ev-body .md-body {{ font-size: 12px; line-height: 1.5; }}
  .md-body h1, .md-body h2, .md-body h3, .md-body h4 {{
    color: #f8fafc; margin: 1.15em 0 .45em; line-height: 1.3; font-weight: 700;
  }}
  .md-body h1 {{ font-size: 1.45em; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .md-body h2 {{ font-size: 1.22em; border-bottom: 1px solid rgba(36,48,71,.7); padding-bottom: 4px; }}
  .md-body h3 {{ font-size: 1.07em; color: #bae6fd; }}
  .md-body h4 {{ font-size: .98em; color: #cbd5e1; }}
  .md-body > :first-child {{ margin-top: 0; }}
  .md-body > :last-child {{ margin-bottom: 0; }}
  .md-body p {{ margin: .55em 0; }}
  .md-body ul, .md-body ol {{ margin: .45em 0 .6em; padding-left: 1.45em; }}
  .md-body li {{ margin: .25em 0; }}
  .md-body blockquote {{
    margin: .65em 0; padding: 6px 12px; border-left: 3px solid var(--accent);
    background: rgba(56,189,248,.07); color: #cbd5e1; border-radius: 0 6px 6px 0;
  }}
  .md-body hr {{ border: 0; border-top: 1px solid var(--border); margin: 1em 0; }}
  .md-body code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .88em;
    background: rgba(15,23,42,.9); border: 1px solid rgba(51,65,85,.7);
    padding: 1px 5px; border-radius: 4px; color: #7dd3fc;
  }}
  .md-body pre {{
    margin: .75em 0; padding: 11px 13px; border-radius: 8px; overflow-x: auto;
    background: #090d16; border: 1px solid var(--border);
  }}
  .md-body pre code {{
    background: transparent; border: 0; padding: 0; color: #e2e8f0; font-size: 12px; line-height: 1.5;
  }}
  .md-code-lang {{
    display: block; font-size: 10px; text-transform: uppercase; letter-spacing: .06em;
    color: #64748b; margin-bottom: 6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .md-table-wrap {{ overflow-x: auto; margin: .75em 0; border: 1px solid var(--border); border-radius: 8px; }}
  .md-body table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
  .md-body th, .md-body td {{
    padding: 7px 10px; border-bottom: 1px solid rgba(36,48,71,.7); text-align: left; vertical-align: top;
  }}
  .md-body th {{ background: #131c2e; color: #f1f5f9; font-weight: 600; white-space: nowrap; }}
  .md-body tr:last-child td {{ border-bottom: 0; }}
  .md-body a {{ color: #38bdf8; text-decoration: none; }}
  .md-body a:hover {{ text-decoration: underline; }}
  .md-math-block {{
    margin: .85em 0; padding: 11px 14px; border-radius: 8px; overflow-x: auto;
    background: #0d1424; border: 1px solid rgba(56,189,248,.22);
    text-align: center; color: #e2e8f0; font-size: 13.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .md-math-block.katex-done {{ font-family: inherit; }}
  .md-math-inline {{
    color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .92em;
  }}
  .md-math-inline.katex-done {{ font-family: inherit; }}

  /* Research Ledger cards */
  .ledger-list {{ max-width: 940px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
  .ledger-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }}
  .ledger-card.st-verified {{ border-left: 4px solid #22c55e; }}
  .ledger-card.st-falsified {{ border-left: 4px solid #ef4444; opacity: .88; }}
  .ledger-card.st-proposed {{ border-left: 4px solid #38bdf8; }}
  .ledger-card.st-open {{ border-left: 4px solid #f59e0b; }}
  .ledger-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }}
  .ledger-badges {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .lid {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 800; font-size: 11px;
    padding: 2px 7px; border-radius: 5px; background: #1e293b; color: #f8fafc;
  }}
  .lkind {{
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
    padding: 2px 7px; border-radius: 5px; background: rgba(167,139,250,.18); color: #ddd6fe;
  }}
  .lkind.lk-refutation {{ background: rgba(239,68,68,.2); color: #fca5a5; }}
  .lkind.lk-experiment {{ background: rgba(56,189,248,.2); color: #7dd3fc; }}
  .lkind.lk-result, .lkind.lk-lemma {{ background: rgba(34,197,94,.2); color: #86efac; }}
  .lkind.lk-dead_end {{ background: rgba(148,163,184,.2); color: #cbd5e1; }}
  .lkind.lk-subproblem {{ background: rgba(245,158,11,.2); color: #fcd34d; }}
  .lstatus {{
    font-size: 10px; font-weight: 800; text-transform: uppercase; letter-spacing: .05em;
    padding: 2px 7px; border-radius: 999px;
  }}
  .lstatus.ls-verified {{ background: rgba(34,197,94,.16); color: #86efac; border: 1px solid rgba(34,197,94,.4); }}
  .lstatus.ls-falsified {{ background: rgba(239,68,68,.16); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); }}
  .lstatus.ls-proposed {{ background: rgba(56,189,248,.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,.4); }}
  .lstatus.ls-open {{ background: rgba(245,158,11,.16); color: #fcd34d; border: 1px solid rgba(245,158,11,.4); }}
  .lref {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px;
    padding: 1px 6px; border-radius: 4px; background: rgba(245,158,11,.14); color: #fcd34d;
  }}
  .ledger-title {{ font-size: 15px; font-weight: 700; color: #f8fafc; margin: 0 0 8px; }}

  /* Outputs document canvas */
  .doc-shell {{
    max-width: 920px; margin: 0 auto; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px; padding: 24px 28px;
  }}
  .raw-pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.55; color: #cbd5e1;
  }}

  /* Full-width Reader Modal */
  .modal-backdrop {{
    display: none; position: fixed; inset: 0; z-index: 50;
    background: rgba(5,8,15,.78); backdrop-filter: blur(4px);
    align-items: center; justify-content: center; padding: 24px;
  }}
  .modal-backdrop.open {{ display: flex; }}
  .modal-card {{
    width: min(900px, 94vw); max-height: 88vh; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; box-shadow: 0 24px 64px rgba(0,0,0,.6);
  }}
  .modal-head {{
    padding: 12px 18px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }}
  .modal-title {{ font-size: 14px; font-weight: 700; color: #f8fafc; }}
  .modal-sub {{ font-size: 11px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin-top: 2px; }}
  .modal-body {{ flex: 1; overflow-y: auto; padding: 20px 24px; }}

  /* Event badges for Forum */
  .k-forum_post {{ background: rgba(168,85,247,.22); color: #e9d5ff; }}
  .k-forum_like {{ background: rgba(244,114,182,.20); color: #fbcfe8; }}
  .k-agent_registered {{ background: rgba(45,212,191,.18); color: #99f6e4; }}

  /* Forum tab */
  .forum-wrap {{ max-width: 960px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
  .forum-dir {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 10px; }}
  .agent-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
  }}
  .agent-card .ag-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 4px; }}
  .agent-card .ag-focus {{ color: #cbd5e1; font-size: 12px; line-height: 1.45; }}
  .forum-topic {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }}
  .forum-topic h4 {{ margin: 0 0 10px; font-size: 15px; color: #f8fafc; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .forum-post {{
    border-top: 1px solid rgba(36,48,71,.7); padding: 10px 0 8px;
  }}
  .forum-post.reply {{ margin-left: 18px; padding-left: 12px; border-left: 2px solid rgba(167,139,250,.45); }}
  .forum-post-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px; font-size: 11.5px; color: var(--muted); }}
  .forum-compose {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
    display: flex; flex-direction: column; gap: 8px;
  }}
  .forum-compose input, .forum-compose textarea {{
    background: #0c1220; border: 1px solid var(--border); border-radius: 7px; color: var(--text);
    padding: 7px 10px; font: inherit; font-size: 12.5px; width: 100%;
  }}

  /* Live Steer / Interact Composer docked at sidebar bottom */
  .live-bar {{
    border-top: 1px solid var(--border); background: #0e1525; padding: 8px 10px;
    display: flex; flex-direction: column; gap: 6px;
  }}
  .live-bar-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .live-bar select, .live-bar input, .live-bar textarea {{
    background: #0b0f17; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; font: inherit; font-size: 12px;
  }}
  .live-bar-row {{ display: flex; gap: 6px; align-items: stretch; }}
  .live-bar-row input {{ flex: 1; min-width: 0; }}
  .spawn-drawer {{
    display: none; flex-direction: column; gap: 6px; padding: 8px;
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
  }}
  .spawn-drawer.open {{ display: flex; }}
  .live-toast {{ font-size: 11px; color: #86efac; min-height: 14px; }}
  .live-toast.err {{ color: #fca5a5; }}
</style>
</head>
<body>
<header>
  <div class="brand">
    {back_link_html}
    <span class="logo">F</span>
    <span id="runTitle">Flotilla</span>
    <span id="statusPill" class="pill">running</span>
    <span id="livePill" class="pill" style="display:none"><span class="dot"></span>LIVE</span>
  </div>
  <div class="metrics" id="metrics"></div>
  <div class="tabs">
    <button id="tabGraph" class="active" onclick="setView('graph')">Graph</button>
    <button id="tabForum" onclick="setView('forum')">Forum<span id="badgeForum" class="tab-badge empty">0</span></button>
    <button id="tabLedger" onclick="setView('ledger')">Ledger<span id="badgeLedger" class="tab-badge empty">0</span></button>
    <button id="tabOutputs" onclick="setView('outputs')">Outputs<span id="badgeOutputs" class="tab-badge empty">0</span></button>
    <button id="tabYaml" onclick="setView('yaml')">Workflow YAML</button>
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
    <div class="zoom-bar" id="zoomBar">
      <button onclick="zoomBy(1 / 1.25)" title="Zoom in (+)">+</button>
      <span class="zoom-pct" id="zoomPct">100%</span>
      <button onclick="zoomBy(1.25)" title="Zoom out (-)">−</button>
      <button onclick="resetZoom()" title="Reset / Fit (0)">Fit</button>
    </div>
    <svg id="graph" viewBox="0 0 960 620" preserveAspectRatio="xMidYMid meet"></svg>
    <div class="legend" id="legend"></div>

    <div class="overlay-panel" id="forumPanel">
      <div class="panel-toolbar">
        <div class="panel-tabs">
          <strong style="font-size:12.5px">Message Board &amp; Peer Discovery (RFC 0005 Forum)</strong>
        </div>
        <span class="panel-meta" id="forumMeta"></span>
      </div>
      <div class="panel-scroll" id="forumBody"></div>
    </div>

    <div class="overlay-panel" id="ledgerPanel">
      <div class="panel-toolbar">
        <div class="panel-tabs" id="ledgerFilters"></div>
        <span class="panel-meta" id="ledgerMeta"></span>
      </div>
      <div class="panel-scroll" id="ledgerBody"></div>
    </div>

    <div class="overlay-panel" id="outputsPanel">
      <div class="panel-toolbar">
        <div class="panel-tabs" id="outputsTabs"></div>
        <div style="display:flex;align-items:center;gap:8px">
          <span class="panel-meta" id="outputsMeta"></span>
          <button id="btnToggleOutRaw" onclick="toggleOutputRaw()">Raw</button>
          <button id="btnCopyOut" onclick="copyActiveOutput()">Copy</button>
        </div>
      </div>
      <div class="panel-scroll" id="outputsBody"></div>
    </div>

    <div class="overlay-panel" id="yamlPanel">
      <div class="panel-toolbar">
        <div class="panel-tabs" id="yamlTabs"></div>
        <div style="display:flex;align-items:center;gap:8px">
          <span class="panel-meta" id="yamlMeta"></span>
          <button id="btnCopyYaml" onclick="copyYaml()">Copy YAML</button>
        </div>
      </div>
      <div class="yaml-body" id="yamlBody"></div>
    </div>
  </div>
  <aside class="sidebar">
    <div class="inspector" id="inspector">
      <h3>Inspector</h3>
      <div style="color:var(--muted)">Click any peer or node to inspect membership, agent, model, outputs, and messages.</div>
    </div>
    <div class="feed-head">
      <strong style="font-size:12px">Event Stream</strong>
      <div class="feed-filters">
        <button class="active" data-f="all" onclick="setFilter('all', this)">All</button>
        <button data-f="message" onclick="setFilter('message', this)">Chat</button>
        <button data-f="ledger" onclick="setFilter('ledger', this)">Ledger</button>
        <button data-f="tools" onclick="setFilter('tools', this)">Tools</button>
        <button data-f="membership" onclick="setFilter('membership', this)">Spawn</button>
        <button data-f="node" onclick="setFilter('node', this)">DAG</button>
      </div>
    </div>
    <div class="feed" id="feed"></div>
    <div class="live-bar" id="liveBar" style="display:none">
      <div class="spawn-drawer" id="spawnDrawer">
        <div style="display:flex;gap:6px">
          <input id="spawnName" placeholder="peer slug (e.g. falsifier-2)" style="flex:1" />
          <select id="spawnAgent"></select>
        </div>
        <textarea id="spawnPrompt" rows="2" placeholder="Assignment for the new peer..."></textarea>
        <div style="display:flex;justify-content:flex-end;gap:6px">
          <button onclick="toggleSpawnDrawer(false)">Cancel</button>
          <button class="active" onclick="submitSpawnPeer()">Spawn Sandbox →</button>
        </div>
      </div>
      <div class="live-bar-top">
        <div style="display:flex;align-items:center;gap:6px">
          <span style="font-size:11px;color:var(--muted);font-weight:600" id="liveModeLbl">Interact</span>
          <select id="steerTarget" title="Recipient peer"></select>
        </div>
        <div style="display:flex;align-items:center;gap:4px">
          <button id="btnToggleSpawn" onclick="toggleSpawnDrawer()" title="Spawn a specialist peer into this live swarm">+ Spawn</button>
          <button id="btnStopSwarm" style="display:none;border-color:rgba(239,68,68,.5);color:#fca5a5" onclick="stopLiveSwarm()">Stop</button>
        </div>
      </div>
      <div class="live-bar-row">
        <input id="steerInput" placeholder="Message or steer the swarm live..." onkeydown="if(event.key==='Enter' && !event.shiftKey){{event.preventDefault();sendLiveMessage();}}" />
        <button class="active" id="btnSendSteer" onclick="sendLiveMessage()">Send</button>
      </div>
      <div class="live-toast" id="liveToast"></div>
    </div>
  </aside>
</div>

<div class="modal-backdrop" id="readerModal" onclick="if(event.target===this) closeReader()">
  <div class="modal-card">
    <div class="modal-head">
      <div>
        <div class="modal-title" id="readerTitle">Reader</div>
        <div class="modal-sub" id="readerSub"></div>
      </div>
      <div style="display:flex;align-items:center;gap:6px">
        <button id="btnReaderRaw" onclick="toggleReaderRaw()">Raw</button>
        <button id="btnReaderCopy" onclick="copyReader()">Copy</button>
        <button onclick="closeReader()">✕</button>
      </div>
    </div>
    <div class="modal-body" id="readerBody"></div>
  </div>
</div>

<script>
const LIVE_MODE = {live_flag};
const STATE_URL = {state_url_json};
const CONTROL_URL = {control_url_json};
const MESSAGE_URL = {message_url_json};
const STOP_URL = {stop_url_json};
const FORUM_URL = {forum_url_json};
let STATE = {initial_json};
let CURRENT_VIEW = 'graph';
let YAML_MODE = 'app';
let LEDGER_FILTER = 'all';
let SELECTED_OUTPUT = null;
let OUTPUT_RAW_MODE = false;
let READER_STATE = null;
let READER_STORE = [];
let DRILL_ROOM = null;
let SELECTED_ROOM = (STATE.rooms && STATE.rooms.length > 0) ? STATE.rooms[0].room_id : null;
let SELECTED_ENTITY = null;
let FEED_FILTER = 'all';
let CURSOR = (STATE.events || []).length;
let PINNED_END = true;
let PLAY_TIMER = null;
let BASE_VB = {{ x: 0, y: 0, w: 960, h: 620 }};
let CAM = {{ x: 0, y: 0, w: 960, h: 620, moved: false }};
let PAN_DRAG = null;

function applyCamera() {{
  const svg = document.getElementById('graph');
  if (!svg) return;
  svg.setAttribute('viewBox', `${{CAM.x.toFixed(1)}} ${{CAM.y.toFixed(1)}} ${{CAM.w.toFixed(1)}} ${{CAM.h.toFixed(1)}}`);
  const pct = Math.round((BASE_VB.w / Math.max(1, CAM.w)) * 100);
  const lbl = document.getElementById('zoomPct');
  if (lbl) lbl.textContent = `${{pct}}%`;
}}

function setBaseViewBox(x, y, w, h) {{
  const changed = (BASE_VB.x !== x || BASE_VB.y !== y || BASE_VB.w !== w || BASE_VB.h !== h);
  BASE_VB = {{ x, y, w, h }};
  if (!CAM.moved || changed && !CAM.moved) {{
    CAM = {{ x, y, w, h, moved: false }};
  }}
  applyCamera();
}}

function resetZoom() {{
  CAM = {{ ...BASE_VB, moved: false }};
  applyCamera();
}}

function zoomBy(scaleFactor, anchorClientX, anchorClientY) {{
  const svg = document.getElementById('graph');
  if (!svg) return;
  const minW = BASE_VB.w / 6;
  const maxW = BASE_VB.w * 3;
  const newW = Math.max(minW, Math.min(maxW, CAM.w * scaleFactor));
  const actualScale = newW / CAM.w;
  const newH = CAM.h * actualScale;
  let ax = CAM.x + CAM.w / 2;
  let ay = CAM.y + CAM.h / 2;
  if (anchorClientX !== undefined && anchorClientY !== undefined) {{
    const rect = svg.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {{
      const rx = (anchorClientX - rect.left) / rect.width;
      const ry = (anchorClientY - rect.top) / rect.height;
      ax = CAM.x + rx * CAM.w;
      ay = CAM.y + ry * CAM.h;
    }}
  }}
  CAM.x = ax - (ax - CAM.x) * actualScale;
  CAM.y = ay - (ay - CAM.y) * actualScale;
  CAM.w = newW;
  CAM.h = newH;
  CAM.moved = true;
  applyCamera();
}}

function initGraphPanZoom() {{
  const svg = document.getElementById('graph');
  if (!svg || svg.dataset.pzInit) return;
  svg.dataset.pzInit = '1';
  svg.addEventListener('wheel', (e) => {{
    if (CURRENT_VIEW !== 'graph') return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? (1 / 1.14) : 1.14;
    zoomBy(factor, e.clientX, e.clientY);
  }}, {{ passive: false }});

  svg.addEventListener('pointerdown', (e) => {{
    if (CURRENT_VIEW !== 'graph' || e.button !== 0) return;
    if (e.target.closest && e.target.closest('g[onclick]')) return;
    PAN_DRAG = {{ x: e.clientX, y: e.clientY, camX: CAM.x, camY: CAM.y }};
    svg.classList.add('panning');
    try {{ svg.setPointerCapture(e.pointerId); }} catch (_err) {{}}
  }});

  svg.addEventListener('pointermove', (e) => {{
    if (!PAN_DRAG) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dx = (e.clientX - PAN_DRAG.x) * (CAM.w / rect.width);
    const dy = (e.clientY - PAN_DRAG.y) * (CAM.h / rect.height);
    CAM.x = PAN_DRAG.camX - dx;
    CAM.y = PAN_DRAG.camY - dy;
    CAM.moved = true;
    applyCamera();
  }});

  function endPan(e) {{
    if (!PAN_DRAG) return;
    PAN_DRAG = null;
    svg.classList.remove('panning');
    try {{ svg.releasePointerCapture(e.pointerId); }} catch (_err) {{}}
  }}
  svg.addEventListener('pointerup', endPan);
  svg.addEventListener('pointercancel', endPan);
}}

const PEER_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#f472b6', '#fb923c', '#60a5fa', '#2dd4bf'];
const PROVIDER_COLORS = {{
  anthropic: '#f59e0b',
  google: '#38bdf8',
  vertex: '#38bdf8',
  openai: '#34d399',
  xai: '#f472b6',
  openrouter: '#a78bfa',
}};
const PROVIDER_LABELS = {{
  anthropic: 'Anthropic',
  google: 'Google Gemini',
  vertex: 'Google Vertex',
  openai: 'OpenAI',
  xai: 'xAI',
  openrouter: 'OpenRouter',
}};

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

function inferProviderClient(model, provider) {{
  if (provider && provider !== 'default') return String(provider).toLowerCase();
  const m = String(model || '').toLowerCase();
  if (m.startsWith('anthropic/') || m.includes('claude')) return 'anthropic';
  if (m.startsWith('google/') || m.startsWith('gemini/') || m.includes('gemini')) return 'google';
  if (m.startsWith('openai/') || m.includes('gpt-')) return 'openai';
  if (m.startsWith('xai/') || m.includes('grok')) return 'xai';
  return null;
}}

function providerColor(peer, idx) {{
  const prov = inferProviderClient(peer.model, peer.provider);
  if (prov && PROVIDER_COLORS[prov]) return PROVIDER_COLORS[prov];
  return peerColor(peer.name || 'peer', idx);
}}

function shortModel(model) {{
  if (!model) return '';
  let s = String(model);
  if (s.includes('/')) s = s.split('/').slice(1).join('/');
  s = s.replace(/-202\\d{{5}}$/, '');
  return s.length > 20 ? s.slice(0, 19) + '…' : s;
}}

function typesetAllMath(root) {{
  if (typeof window === 'undefined' || !window.katex) return;
  const scope = root || document;
  scope.querySelectorAll('.md-math-block:not(.katex-done), .md-math-inline:not(.katex-done)').forEach(el => {{
    const tex = el.getAttribute('data-tex');
    if (!tex) return;
    const displayMode = el.classList.contains('md-math-block');
    try {{
      window.katex.render(tex, el, {{ displayMode, throwOnError: false, strict: 'ignore' }});
      el.classList.add('katex-done');
    }} catch (_err) {{}}
  }});
}}

function renderInlineMd(raw) {{
  const tokens = [];
  let s = String(raw || '').replace(/`([^`]+)`/g, (_, c) => {{
    const idx = tokens.length;
    tokens.push(`<code>${{esc(c)}}</code>`);
    return `\\x00TOK${{idx}}\\x00`;
  }});
  s = s.replace(/\\$([^$\\n]+?)\\$/g, (m, tex) => {{
    if (/^\\d+(\\.\\d+)?$/.test(tex.trim())) return m;
    const idx = tokens.length;
    tokens.push(`<span class="md-math-inline" data-tex="${{esc(tex.trim())}}">${{esc(tex.trim())}}</span>`);
    return `\\x00TOK${{idx}}\\x00`;
  }});
  s = esc(s);
  s = s.replace(/\\[([^\\]]+)\\]\\((https?:\\/\\/[^)\\s]+)\\)/g, (_, lbl, url) =>
    `<a href="${{url}}" target="_blank" rel="noopener noreferrer">${{lbl}}</a>`
  );
  s = s.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^A-Za-z0-9*])\\*([^\\s*](?:[^*\\n]*[^\\s*])?)\\*(?![A-Za-z0-9*])/g, '$1<em>$2</em>');
  s = s.replace(/\\x00TOK(\\d+)\\x00/g, (_, idx) => tokens[Number(idx)] || '');
  return s;
}}

function renderMarkdown(md) {{
  const text = String(md || '').replace(/\\r\\n/g, '\\n');
  const blocks = [];
  let stripped = text.replace(/```([A-Za-z0-9_+.-]*)\\n([\\s\\S]*?)```/g, (_, lang, code) => {{
    const idx = blocks.length;
    const langTag = lang ? `<span class="md-code-lang">${{esc(lang)}}</span>` : '';
    blocks.push(`<pre>${{langTag}}<code>${{esc(code.replace(/\\n$/, ''))}}</code></pre>`);
    return `\\n\\x00BLK${{idx}}\\x00\\n`;
  }});
  stripped = stripped.replace(/\\$\\$([\\s\\S]*?)\\$\\$/g, (_, tex) => {{
    const idx = blocks.length;
    const clean = tex.trim();
    blocks.push(`<div class="md-math-block" data-tex="${{esc(clean)}}">${{esc(clean)}}</div>`);
    return `\\n\\x00BLK${{idx}}\\x00\\n`;
  }});

  const lines = stripped.split('\\n');
  const html = [];
  let i = 0;

  function isTableSep(ln) {{
    return /^\\s*\\|?\\s*:?-{{3,}}:?\\s*(\\|\\s*:?-{{3,}}:?\\s*)+\\|?\\s*$/.test(ln);
  }}
  function splitRow(ln) {{
    let t = ln.trim();
    if (t.startsWith('|')) t = t.slice(1);
    if (t.endsWith('|')) t = t.slice(0, -1);
    t = t.replace(/\\|([A-Za-z0-9_\\\\]+(?:\\([^|)]*\\))?)\\|/g, '\\x00BAR$1\\x00BAR');
    return t.split('|').map(c => c.replace(/\\x00BAR/g, '|').trim());
  }}

  while (i < lines.length) {{
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {{ i++; continue; }}

    const fm = trimmed.match(/^\\x00BLK(\\d+)\\x00$/);
    if (fm) {{ html.push(blocks[Number(fm[1])] || ''); i++; continue; }}

    if (/^(-{{3,}}|\\*{{3,}}|_{{3,}})$/.test(trimmed)) {{ html.push('<hr />'); i++; continue; }}

    const hm = trimmed.match(/^(#{{1,4}})\\s+(.*)$/);
    if (hm) {{
      const lvl = hm[1].length;
      html.push(`<h${{lvl}}>${{renderInlineMd(hm[2])}}</h${{lvl}}>`);
      i++; continue;
    }}

    if (trimmed.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {{
      const headers = splitRow(trimmed);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {{
        rows.push(splitRow(lines[i]));
        i++;
      }}
      const ths = headers.map(h => `<th>${{renderInlineMd(h)}}</th>`).join('');
      const trs = rows.map(r =>
        '<tr>' + headers.map((_, ci) => `<td>${{renderInlineMd(r[ci] || '')}}</td>`).join('') + '</tr>'
      ).join('');
      html.push(`<div class="md-table-wrap"><table><thead><tr>${{ths}}</tr></thead><tbody>${{trs}}</tbody></table></div>`);
      continue;
    }}

    if (trimmed.startsWith('>')) {{
      const bq = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {{
        bq.push(lines[i].trim().replace(/^>\\s?/, ''));
        i++;
      }}
      html.push(`<blockquote>${{bq.map(renderInlineMd).join('<br />')}}</blockquote>`);
      continue;
    }}

    if (/^[-*+]\\s+/.test(trimmed)) {{
      const lis = [];
      while (i < lines.length && /^\\s*[-*+]\\s+/.test(lines[i])) {{
        lis.push(`<li>${{renderInlineMd(lines[i].replace(/^\\s*[-*+]\\s+/, ''))}}</li>`);
        i++;
      }}
      html.push(`<ul>${{lis.join('')}}</ul>`);
      continue;
    }}

    if (/^\\d+\\.\\s+/.test(trimmed)) {{
      const lis = [];
      while (i < lines.length && /^\\s*\\d+\\.\\s+/.test(lines[i])) {{
        lis.push(`<li>${{renderInlineMd(lines[i].replace(/^\\s*\\d+\\.\\s+/, ''))}}</li>`);
        i++;
      }}
      html.push(`<ol>${{lis.join('')}}</ol>`);
      continue;
    }}

    const para = [];
    while (i < lines.length) {{
      const cur = lines[i].trim();
      if (!cur || /^\\x00BLK\\d+\\x00$/.test(cur) || /^#{{1,4}}\\s+/.test(cur) ||
          /^(-{{3,}}|\\*{{3,}}|_{{3,}})$/.test(cur) || cur.startsWith('>') ||
          /^[-*+]\\s+/.test(cur) || /^\\d+\\.\\s+/.test(cur) ||
          (cur.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1]))) {{
        break;
      }}
      para.push(renderInlineMd(cur));
      i++;
    }}
    html.push(`<p>${{para.join('<br />')}}</p>`);
  }}
  return `<div class="md-body">${{html.join('')}}</div>`;
}}

function formatBytes(n) {{
  const v = Number(n || 0);
  if (v < 1024) return `${{v}} B`;
  return `${{(v / 1024).toFixed(1)}} KB`;
}}

function openReader(item) {{
  READER_STATE = {{ ...item, rawMode: false }};
  renderReaderModal();
  document.getElementById('readerModal').classList.add('open');
}}

function openReaderById(idx) {{
  const item = READER_STORE[idx];
  if (item) openReader(item);
}}

function closeReader() {{
  document.getElementById('readerModal').classList.remove('open');
  READER_STATE = null;
}}

function toggleReaderRaw() {{
  if (!READER_STATE) return;
  READER_STATE.rawMode = !READER_STATE.rawMode;
  renderReaderModal();
}}

function renderReaderModal() {{
  if (!READER_STATE) return;
  document.getElementById('readerTitle').textContent = READER_STATE.title || 'Reader';
  document.getElementById('readerSub').textContent = READER_STATE.sub || '';
  const btnRaw = document.getElementById('btnReaderRaw');
  btnRaw.style.display = READER_STATE.isMarkdown ? 'inline-block' : 'none';
  btnRaw.classList.toggle('active', Boolean(READER_STATE.rawMode));
  btnRaw.textContent = READER_STATE.rawMode ? 'Rendered' : 'Raw';
  const bodyEl = document.getElementById('readerBody');
  if (READER_STATE.isMarkdown && !READER_STATE.rawMode) {{
    bodyEl.innerHTML = renderMarkdown(READER_STATE.raw);
    typesetAllMath(bodyEl);
  }} else {{
    bodyEl.innerHTML = `<pre class="raw-pre">${{esc(READER_STATE.raw)}}</pre>`;
  }}
}}

async function copyReader() {{
  if (!READER_STATE) return;
  const btn = document.getElementById('btnReaderCopy');
  try {{
    await navigator.clipboard.writeText(READER_STATE.raw || '');
    btn.textContent = 'Copied ✓';
    setTimeout(() => {{ btn.textContent = 'Copy'; }}, 1300);
  }} catch (_err) {{
    btn.textContent = 'Failed';
    setTimeout(() => {{ btn.textContent = 'Copy'; }}, 1300);
  }}
}}

function setView(v) {{
  CURRENT_VIEW = ['graph', 'forum', 'ledger', 'outputs', 'yaml'].includes(v) ? v : 'graph';
  document.getElementById('tabGraph').classList.toggle('active', CURRENT_VIEW === 'graph');
  document.getElementById('tabForum').classList.toggle('active', CURRENT_VIEW === 'forum');
  document.getElementById('tabLedger').classList.toggle('active', CURRENT_VIEW === 'ledger');
  document.getElementById('tabOutputs').classList.toggle('active', CURRENT_VIEW === 'outputs');
  document.getElementById('tabYaml').classList.toggle('active', CURRENT_VIEW === 'yaml');
  render();
}}

function setLedgerFilter(st) {{
  LEDGER_FILTER = st;
  render();
}}

function getAvailableOutputs() {{
  const arts = (STATE.artifacts || []).slice();
  const hasAnswer = arts.some(a => /(^|\\/)answer\\.md$/i.test(a.name || ''));
  if (!hasAnswer) {{
    const replies = (STATE.events || []).filter(e => e.kind === 'user_reply' && e.data?.body);
    if (replies.length > 0) {{
      const last = replies[replies.length - 1];
      arts.unshift({{
        name: 'final-reply.md',
        source: 'reply',
        ext: '.md',
        size: String(last.data.body).length,
        truncated: false,
        content: String(last.data.body),
      }});
    }}
  }}
  return arts;
}}

function selectOutput(name) {{
  SELECTED_OUTPUT = name;
  OUTPUT_RAW_MODE = false;
  CURRENT_VIEW = 'outputs';
  setView('outputs');
}}

function toggleOutputRaw() {{
  OUTPUT_RAW_MODE = !OUTPUT_RAW_MODE;
  renderOutputsView();
}}

async function copyActiveOutput() {{
  const arts = getAvailableOutputs();
  const active = arts.find(a => a.name === SELECTED_OUTPUT) || arts[0];
  if (!active) return;
  const btn = document.getElementById('btnCopyOut');
  try {{
    await navigator.clipboard.writeText(active.content || '');
    btn.textContent = 'Copied ✓';
    setTimeout(() => {{ btn.textContent = 'Copy'; }}, 1300);
  }} catch (_err) {{
    btn.textContent = 'Failed';
    setTimeout(() => {{ btn.textContent = 'Copy'; }}, 1300);
  }}
}}

function renderLedgerView(snap) {{
  const entries = (snap.ledger && snap.ledger.length > 0)
    ? snap.ledger
    : (CURSOR >= (STATE.events || []).length ? (STATE.ledger || []) : []);
  const counts = {{ all: entries.length, verified: 0, proposed: 0, falsified: 0, open: 0 }};
  for (const e of entries) {{
    const st = String(e.status || 'proposed').toLowerCase();
    if (counts[st] !== undefined) counts[st]++;
  }}
  const filtersEl = document.getElementById('ledgerFilters');
  const statuses = [
    ['all', `All (${{counts.all}})`],
    ['verified', `Verified (${{counts.verified}})`],
    ['proposed', `Proposed (${{counts.proposed}})`],
    ['falsified', `Falsified (${{counts.falsified}})`],
    ['open', `Open (${{counts.open}})`],
  ];
  filtersEl.innerHTML = statuses.map(([k, lbl]) =>
    `<button class="${{LEDGER_FILTER === k ? 'active' : ''}}" onclick="setLedgerFilter('${{k}}')">${{lbl}}</button>`
  ).join('');
  document.getElementById('ledgerMeta').textContent =
    `${{entries.length}} claim${{entries.length === 1 ? '' : 's'}} · ${{counts.verified}} verified · ${{counts.falsified}} falsified`;

  const filtered = LEDGER_FILTER === 'all'
    ? entries
    : entries.filter(e => String(e.status || 'proposed').toLowerCase() === LEDGER_FILTER);
  const bodyEl = document.getElementById('ledgerBody');
  if (filtered.length === 0) {{
    bodyEl.innerHTML = `<div class="empty">${{entries.length === 0 ? 'No Research Ledger entries recorded yet. Peers record claims, lemmas, computational tests, and refutations via <code>record_ledger</code>.' : 'No entries match this status filter.'}}</div>`;
    return;
  }}
  bodyEl.innerHTML = `<div class="ledger-list">` + filtered.map(e => {{
    const st = String(e.status || 'proposed').toLowerCase();
    const kind = String(e.kind || 'hypothesis').toLowerCase();
    const refsHtml = (e.refs || []).map(r => `<span class="lref">refs ${{esc(r)}}</span>`).join('');
    return `
      <div class="ledger-card st-${{esc(st)}}">
        <div class="ledger-head">
          <div class="ledger-badges">
            <span class="lid">${{esc(e.id)}}</span>
            <span class="lkind lk-${{esc(kind)}}">${{esc(kind.replace('_', ' '))}}</span>
            <span class="lstatus ls-${{esc(st)}}">${{esc(st)}}</span>
            ${{refsHtml}}
          </div>
          <span class="ev-time">by <strong>${{esc(e.author || 'peer')}}</strong> · ${{shortTs(e.ts)}}</span>
        </div>
        <div class="ledger-title">${{esc(e.title || e.id)}}</div>
        ${{renderMarkdown(e.body || '')}}
      </div>
    `;
  }}).join('') + `</div>`;
}}

function renderOutputsView() {{
  const arts = getAvailableOutputs();
  const tabsEl = document.getElementById('outputsTabs');
  const metaEl = document.getElementById('outputsMeta');
  const bodyEl = document.getElementById('outputsBody');
  const btnRaw = document.getElementById('btnToggleOutRaw');

  if (arts.length === 0) {{
    tabsEl.innerHTML = `<strong style="font-size:12px">Outputs &amp; Shared Artifacts</strong>`;
    metaEl.textContent = '';
    btnRaw.style.display = 'none';
    bodyEl.innerHTML = `<div class="empty">No output or shared files captured yet. Deliverables like <code>answer.md</code> and files shared via <code>share_file</code> appear here cleanly formatted.</div>`;
    return;
  }}
  if (!SELECTED_OUTPUT || !arts.some(a => a.name === SELECTED_OUTPUT)) {{
    SELECTED_OUTPUT = arts[0].name;
  }}
  const active = arts.find(a => a.name === SELECTED_OUTPUT) || arts[0];
  tabsEl.innerHTML = arts.map(a =>
    `<button class="${{a.name === active.name ? 'active' : ''}}" onclick="selectOutput('${{esc(a.name)}}')">${{esc(a.name)}}</button>`
  ).join('');
  metaEl.textContent = `${{active.source || 'output'}} · ${{formatBytes(active.size)}}${{active.truncated ? ' (truncated)' : ''}}`;

  const isMd = active.ext === '.md' || active.ext === '.markdown' || active.name.endsWith('.md');
  btnRaw.style.display = isMd ? 'inline-block' : 'none';
  btnRaw.classList.toggle('active', OUTPUT_RAW_MODE);
  btnRaw.textContent = OUTPUT_RAW_MODE ? 'Rendered' : 'Raw';

  if (isMd && !OUTPUT_RAW_MODE) {{
    bodyEl.innerHTML = `<div class="doc-shell">${{renderMarkdown(active.content || '')}}</div>`;
    typesetAllMath(bodyEl);
  }} else if (isMd && OUTPUT_RAW_MODE) {{
    bodyEl.innerHTML = `<div class="doc-shell"><pre class="raw-pre">${{esc(active.content || '')}}</pre></div>`;
  }} else {{
    const lines = String(active.content || '').replace(/\\n$/, '').split('\\n');
    bodyEl.innerHTML = `<div class="doc-shell" style="padding:14px 16px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.55">` +
      lines.map((ln, idx) => `<div class="yaml-line"><span class="yln">${{idx + 1}}</span><span class="yv">${{esc(ln)}}</span></div>`).join('') +
      `</div>`;
  }}
}}

function isMultiNodeDag(snap) {{
  const nodeCount = Math.max((STATE.nodes || []).length, Object.keys(snap.nodes || {{}}).length);
  const hasEdges = (STATE.planned_edges || []).length > 0 || (snap.handoffs || []).length > 0;
  return nodeCount > 1 || hasEdges;
}}

function shouldShowSwarm(snap) {{
  const hasRooms = (STATE.rooms || []).length > 0 || Object.keys(snap.rooms || {{}}).length > 0;
  if (!hasRooms) return false;
  if (DRILL_ROOM) return true;
  return !isMultiNodeDag(snap);
}}

function exitDrillRoom() {{
  DRILL_ROOM = null;
  SELECTED_ENTITY = null;
  render();
}}

function openSwarmRoom(rid) {{
  DRILL_ROOM = rid;
  SELECTED_ROOM = rid;
  SELECTED_ENTITY = null;
  render();
}}

function setYamlMode(mode) {{
  YAML_MODE = mode;
  renderYamlView();
}}

function activeYamlText() {{
  const hasApp = Boolean(STATE.app_yaml);
  const hasWf = Boolean(STATE.workflow_yaml);
  if (YAML_MODE === 'app' && hasApp) return {{ text: STATE.app_yaml, label: 'app.yml' }};
  if (hasWf) return {{ text: STATE.workflow_yaml, label: STATE.workflow_source || 'workflow.yml' }};
  if (hasApp) return {{ text: STATE.app_yaml, label: 'app.yml' }};
  return {{ text: '', label: '' }};
}}

function highlightYamlLine(line) {{
  if (/^\\s*#/.test(line)) return `<span class="yc">${{esc(line)}}</span>`;
  const m = line.match(/^(\\s*(?:-\\s+)?)([A-Za-z0-9_./-]+)(:)(\\s*)(.*)$/);
  if (!m) return `<span class="yv">${{esc(line)}}</span>`;
  const [, indent, key, colon, sp, rest] = m;
  let valHtml = '';
  if (!rest) {{
    valHtml = '';
  }} else if (/^(true|false|null|~|-?\\d+(\\.\\d+)?)$/.test(rest.trim())) {{
    valHtml = `<span class="yb">${{esc(rest)}}</span>`;
  }} else if (/^['"]/.test(rest.trim())) {{
    valHtml = `<span class="ys">${{esc(rest)}}</span>`;
  }} else {{
    valHtml = `<span class="yv">${{esc(rest)}}</span>`;
  }}
  return `${{esc(indent)}}<span class="yk">${{esc(key)}}</span>${{esc(colon)}}${{esc(sp)}}${{valHtml}}`;
}}

function renderYamlView() {{
  const tabsEl = document.getElementById('yamlTabs');
  const metaEl = document.getElementById('yamlMeta');
  const bodyEl = document.getElementById('yamlBody');
  const hasApp = Boolean(STATE.app_yaml);
  const hasWf = Boolean(STATE.workflow_yaml) && STATE.workflow_yaml !== STATE.app_yaml;

  if (hasApp && hasWf) {{
    tabsEl.innerHTML = `
      <button class="${{YAML_MODE === 'app' ? 'active' : ''}}" onclick="setYamlMode('app')">App Definition (app.yml)</button>
      <button class="${{YAML_MODE === 'workflow' ? 'active' : ''}}" onclick="setYamlMode('workflow')">Compiled Turn (${{esc(STATE.workflow_source || 'workflow.yml')}})</button>
    `;
  }} else {{
    const active = activeYamlText();
    tabsEl.innerHTML = `<strong style="font-size:12px">${{esc(active.label || 'Workflow YAML')}}</strong>`;
  }}

  const {{ text, label }} = activeYamlText();
  if (!text) {{
    metaEl.textContent = '';
    bodyEl.innerHTML = `<div class="empty">No workflow YAML saved for this run.</div>`;
    return;
  }}
  const lines = text.replace(/\\n$/, '').split('\\n');
  metaEl.textContent = `${{label}} · ${{lines.length}} lines`;
  bodyEl.innerHTML = lines
    .map((ln, idx) => `<div class="yaml-line"><span class="yln">${{idx + 1}}</span><span>${{highlightYamlLine(ln)}}</span></div>`)
    .join('');
}}

async function copyYaml() {{
  const {{ text }} = activeYamlText();
  if (!text) return;
  const btn = document.getElementById('btnCopyYaml');
  try {{
    await navigator.clipboard.writeText(text);
    btn.textContent = 'Copied ✓';
    setTimeout(() => {{ btn.textContent = 'Copy YAML'; }}, 1400);
  }} catch (_err) {{
    btn.textContent = 'Copy failed';
    setTimeout(() => {{ btn.textContent = 'Copy YAML'; }}, 1400);
  }}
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
  const ledger = [];
  const ledgerById = {{}};
  const ledgerCollabEdges = {{}};
  const seenLedger = new Set();
  const forumAgents = {{}};
  const forumTopics = {{}};
  const forumLikes = {{}};

  function ensureRoom(rid, node) {{
    if (!rooms[rid]) {{
      rooms[rid] = {{
        room_id: rid, node: node || rid,
        peers: {{}}, peerOrder: [],
        msgEdges: {{}}, collabEdges: {{}}, lifecycleEdges: [], messages: [], latestMsg: null
      }};
    }}
    return rooms[rid];
  }}

  for (const n of (STATE.nodes || [])) {{
    nodes[n.name] = {{ ...n, liveStatus: 'pending', liveCost: 0 }};
  }}

  for (const ev of slice) {{
    if (ev.kind === 'agent_registered') {{
      const d = ev.data || {{}};
      const u = String(d.username || ev.peer || ev.actor || '');
      if (u) forumAgents[u] = {{ ...d, username: u }};
    }} else if (ev.kind === 'forum_post') {{
      const d = ev.data || {{}};
      const tid = Number(d.topic_id || 1);
      if (!forumTopics[tid]) {{
        forumTopics[tid] = {{
          id: tid,
          title: String(d.topic_title || `Topic #${{tid}}`),
          tags: Array.isArray(d.tags) ? d.tags : [],
          created_by: String(d.username || ev.actor || 'peer'),
          created_at: d.created_at || ev.ts,
          last_posted_at: d.created_at || ev.ts,
          posts_count: 0,
          posts: [],
        }};
      }}
      const t = forumTopics[tid];
      const pid = Number(d.id || t.posts.length + 1);
      if (!t.posts.some(p => Number(p.id) === pid)) {{
        t.posts.push({{ ...d, id: pid, likes: [] }});
        t.posts_count = t.posts.length;
        t.last_posted_at = d.created_at || ev.ts;
      }}
      if (ev.room_id) {{
        const r = ensureRoom(ev.room_id, ev.node);
        const actor = String(d.username || ev.actor || '');
        const targets = new Set();
        if (d.reply_to_username && d.reply_to_username !== actor) targets.add(String(d.reply_to_username));
        if (Array.isArray(d.mentions)) {{
          for (const m of d.mentions) {{
            if (m && m !== actor) targets.add(String(m));
          }}
        }}
        for (const dst of targets) {{
          const k = `${{actor}}->${{dst}}`;
          r.collabEdges[k] = (r.collabEdges[k] || 0) + 1;
        }}
      }}
    }} else if (ev.kind === 'forum_like') {{
      const d = ev.data || {{}};
      const pid = Number(d.post_id || 0);
      const u = String(ev.actor || '');
      if (pid && u) {{
        const arr = (forumLikes[pid] = forumLikes[pid] || []);
        if (!arr.includes(u)) arr.push(u);
      }}
      if (ev.room_id && u && ev.target && u !== ev.target) {{
        const r = ensureRoom(ev.room_id, ev.node);
        const k = `${{u}}->${{ev.target}}`;
        r.collabEdges[k] = (r.collabEdges[k] || 0) + 1;
      }}
    }}

    if (ev.kind === 'ledger_entry') {{
      const d = ev.data || {{}};
      const eid = String(d.id || `L${{ledger.length + 1}}`);
      if (!seenLedger.has(eid)) {{
        seenLedger.add(eid);
        const kind = String(d.kind || 'hypothesis');
        const status = String(d.status || 'proposed');
        const refs = Array.isArray(d.refs) ? d.refs.map(String) : [];
        const author = String(d.author || ev.actor || 'peer');
        const entry = {{
          id: eid,
          ts: d.ts || ev.ts,
          author,
          kind,
          status,
          title: String(d.title || eid),
          body: String(d.body || ''),
          refs,
          room_id: ev.room_id || null,
        }};
        ledger.push(entry);
        ledgerById[eid] = entry;
        if (refs.length > 0) {{
          const rset = new Set(refs);
          for (let j = 0; j < ledger.length - 1; j++) {{
            if (!rset.has(ledger[j].id)) continue;
            if (kind === 'refutation') ledger[j].status = 'falsified';
            else if (status === 'verified' && ledger[j].status === 'proposed') ledger[j].status = 'verified';
          }}
          for (const rid of refs) {{
            const refAuthor = ledgerById[rid]?.author;
            if (refAuthor && refAuthor !== author) {{
              const k = `${{author}}->${{refAuthor}}`;
              if (ev.room_id) {{
                const r = ensureRoom(ev.room_id, ev.node);
                r.collabEdges[k] = (r.collabEdges[k] || 0) + 1;
              }} else {{
                ledgerCollabEdges[k] = (ledgerCollabEdges[k] || 0) + 1;
              }}
            }}
          }}
        }}
      }}
    }}
    if (ev.kind === 'node_started' && ev.node) {{
      const prev = nodes[ev.node] || {{ name: ev.node, kind: ev.data?.kind || 'agent' }};
      nodes[ev.node] = {{
        ...prev,
        kind: ev.data?.kind || prev.kind || 'agent',
        agent_name: ev.data?.agent || prev.agent_name || null,
        model: ev.data?.model || prev.model || null,
        image: ev.data?.image || prev.image || null,
        liveStatus: 'running',
      }};
    }} else if (ev.kind === 'node_finished' && ev.node) {{
      const prev = nodes[ev.node] || {{ name: ev.node, kind: ev.data?.kind || 'agent' }};
      nodes[ev.node] = {{
        ...prev,
        liveStatus: ev.data?.status || 'succeeded',
        liveCost: ev.data?.cost_usd ?? prev.cost_usd ?? 0,
        cost_usd: ev.data?.cost_usd ?? prev.cost_usd ?? 0,
        outputs: (ev.data?.outputs && ev.data.outputs.length) ? ev.data.outputs : (prev.outputs || []),
        error: ev.data?.error || prev.error || null,
      }};
    }} else if (ev.kind === 'artifact_handoff' && ev.actor && ev.target) {{
      handoffs.push({{ from: ev.actor, to: ev.target, artifact: ev.data?.artifact || '*', mount_as: ev.data?.mount_as || '' }});
    }} else if (ev.room_id && ['peer_joined', 'peer_removed', 'peer_done', 'message'].includes(ev.kind)) {{
      const r = ensureRoom(ev.room_id, ev.node);
      if (ev.kind === 'peer_joined' && ev.peer) {{
        const dyn = Boolean(ev.data?.dynamic);
        if (!r.peers[ev.peer]) r.peerOrder.push(ev.peer);
        r.peers[ev.peer] = {{
          name: ev.peer,
          agent: ev.data?.agent || null,
          model: ev.data?.model || null,
          provider: ev.data?.provider || null,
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
  for (const t of Object.values(forumTopics)) {{
    for (const p of t.posts) {{
      p.likes = forumLikes[Number(p.id)] || [];
    }}
  }}
  const forum = {{
    agents: Object.values(forumAgents),
    topics: Object.keys(forumTopics).map(Number).sort((a, b) => a - b).map(k => forumTopics[k]),
  }};
  // If scrubbed to the end of a completed run, surface manifest-only statuses (e.g. skipped)
  if (CURSOR >= events.length) {{
    for (const n of (STATE.nodes || [])) {{
      if (nodes[n.name] && nodes[n.name].liveStatus === 'pending' && n.status && n.status !== 'pending') {{
        nodes[n.name].liveStatus = n.status;
      }}
    }}
  }}
  return {{ rooms, nodes, handoffs, ledger, ledgerCollabEdges, forum, latestEvent: slice[slice.length - 1] || null }};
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
  let maxDepth = 0;
  for (const r of rooms) {{
    const lName = r.peerOrder.find(name => r.peers[name]?.leader) || r.peerOrder[0];
    for (const name of r.peerOrder) {{
      let d = 0, cur = name;
      const seen = new Set([cur]);
      while (cur && cur !== lName && d <= r.peerOrder.length) {{
        const par = r.peers[cur]?.spawnedBy;
        if (!par || seen.has(par)) {{ d += 1; break; }}
        seen.add(par);
        d += 1;
        cur = par;
      }}
      if (d > maxDepth) maxDepth = d;
    }}
  }}
  const nodeListAll = Object.values(snap.nodes);
  const nodeModels = nodeListAll.map(n => n.model).filter(Boolean);
  const distinctModels = new Set([...allPeers.map(p => p.model).filter(Boolean), ...nodeModels]).size;
  const msgs = rooms.reduce((acc, r) => acc + r.messages.length, 0);
  const ledgerCount = Math.max((snap.ledger || []).length, CURSOR >= (STATE.events || []).length ? (STATE.ledger || []).length : 0);
  const forumSrc = (snap.forum?.topics?.length > 0 || CURSOR < (STATE.events || []).length)
    ? snap.forum
    : (STATE.forum || snap.forum);
  const forumPostCount = (forumSrc?.topics || []).reduce((acc, t) => acc + (t.posts || []).length, 0);
  const outCount = getAvailableOutputs().length;
  const liveNodeCost = nodeListAll.reduce((acc, n) => acc + Number(n.liveCost || n.cost_usd || 0), 0);
  const displayCost = Math.max(Number(STATE.total_cost_usd || 0), liveNodeCost);

  const bFor = document.getElementById('badgeForum');
  if (bFor) {{
    bFor.textContent = String(forumPostCount);
    bFor.classList.toggle('empty', forumPostCount === 0);
  }}
  const bLed = document.getElementById('badgeLedger');
  bLed.textContent = String(ledgerCount);
  bLed.classList.toggle('empty', ledgerCount === 0);
  const bOut = document.getElementById('badgeOutputs');
  bOut.textContent = String(outCount);
  bOut.classList.toggle('empty', outCount === 0);

  document.getElementById('metrics').innerHTML = `
    <span class="metric">Nodes <strong>${{(STATE.nodes || []).length}}</strong></span>
    <span class="metric">Peers <strong>${{allPeers.length}}</strong>${{spawned ? ` (<span style="color:#38bdf8">+${{spawned}}</span>` + (removed ? ` / <span style="color:#f87171">-${{removed}}</span>)` : ')') : ''}}</span>
    ${{maxDepth > 0 ? `<span class="metric">Depth <strong>${{maxDepth}}</strong></span>` : ''}}
    ${{distinctModels ? `<span class="metric">Models <strong>${{distinctModels}}</strong></span>` : ''}}
    <span class="metric">Messages <strong>${{msgs}}</strong></span>
    ${{forumPostCount ? `<span class="metric">Forum <strong>${{forumPostCount}}</strong></span>` : ''}}
    ${{ledgerCount ? `<span class="metric">Ledger <strong>${{ledgerCount}}</strong></span>` : ''}}
    <span class="metric">Cost <strong>$${{displayCost.toFixed(4)}}</strong></span>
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
  const backBtn = isMultiNodeDag(snap)
    ? `<button onclick="exitDrillRoom()">← Back to DAG</button>`
    : '';
  bar.innerHTML = backBtn + roomIds.map(rid =>
    `<button class="${{rid === SELECTED_ROOM ? 'active' : ''}}" onclick="setRoom('${{esc(rid)}}')">Room: ${{esc(rid)}}</button>`
  ).join('');

  if (!SELECTED_ROOM || !roomIds.includes(SELECTED_ROOM)) SELECTED_ROOM = roomIds[0] || null;
  const room = SELECTED_ROOM ? snap.rooms[SELECTED_ROOM] : null;

  const activeProviders = room
    ? Array.from(new Set(room.peerOrder.map(name => inferProviderClient(room.peers[name].model, room.peers[name].provider)).filter(Boolean)))
    : [];
  const provLegend = activeProviders.map(prov =>
    `<span><i class="swatch" style="background:${{PROVIDER_COLORS[prov] || '#38bdf8'}}"></i>${{esc(PROVIDER_LABELS[prov] || prov)}}</span>`
  ).join('');
  document.getElementById('legend').innerHTML = `
    ${{provLegend || '<span><i class="swatch" style="background:#38bdf8"></i>Active peer</span>'}}
    <span><i class="swatch" style="border:2px dashed #38bdf8;background:transparent"></i>Spawned at runtime</span>
    <span><i class="swatch" style="background:#22c55e"></i>Spawn arrow / Done</span>
    <span><i class="swatch" style="background:#a78bfa"></i>Forum reply / Ledger ref</span>
    <span><i class="swatch" style="background:#ef4444"></i>Removed / Remove arrow</span>
  `;

  if (!room || room.peerOrder.length === 0) {{
    svg.innerHTML = `<text x="480" y="310" text-anchor="middle" fill="#8b9bb4" font-size="14">No peers active at event #${{CURSOR}}. Scrub forward or switch to Workflow DAG.</text>`;
    return;
  }}

  const cx = 480, cy = 310;
  const n = room.peerOrder.length;
  const leaderName = room.peerOrder.find(name => room.peers[name]?.leader) || room.peerOrder[0];
  const depthOf = (name) => {{
    let d = 0, cur = name;
    const seen = new Set([cur]);
    while (cur && cur !== leaderName && d <= n) {{
      const par = room.peers[cur]?.spawnedBy;
      if (!par || seen.has(par)) {{ d += 1; break; }}
      seen.add(par);
      d += 1;
      cur = par;
    }}
    return d;
  }};
  let roomMaxDepth = 0;
  for (const name of room.peerOrder) {{
    const d = depthOf(name);
    if (d > roomMaxDepth) roomMaxDepth = d;
  }}
  const dense = n > 7 || roomMaxDepth >= 2;
  const nodeR = n <= 7 ? (roomMaxDepth >= 2 ? 36 : 46) : (n <= 13 ? 35 : (n <= 26 ? 27 : 22));
  const pos = {{}};
  const ringMeta = [];

  if (!dense) {{
    setBaseViewBox(0, 0, 960, 620);
    const radius = n <= 2 ? 180 : Math.min(230, 145 + n * 18);
    ringMeta.push({{ radius, depth: null }});
    room.peerOrder.forEach((name, idx) => {{
      const angle = (-Math.PI / 2) + (2 * Math.PI * idx / n);
      pos[name] = {{
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle),
        r: nodeR,
        color: providerColor(room.peers[name], idx),
      }};
    }});
  }} else {{
    // Hierarchical arbitrary-depth multi-ring layout scaling smoothly from 2 to 50+ concurrent peers
    const byDepth = new Map();
    for (const name of room.peerOrder) {{
      if (name === leaderName) continue;
      const d = Math.max(1, depthOf(name));
      if (!byDepth.has(d)) byDepth.set(d, []);
      byDepth.get(d).push(name);
    }}

    pos[leaderName] = {{
      x: cx,
      y: cy,
      r: Math.max(nodeR + 6, 34),
      color: providerColor(room.peers[leaderName], 0),
    }};
    const angleByPeer = {{ [leaderName]: -Math.PI / 2 }};
    const rings = [];
    const depthKeys = Array.from(byDepth.keys()).sort((a, b) => a - b);
    for (const d of depthKeys) {{
      const list = byDepth.get(d);
      if (d > 1) {{
        list.sort((a, b) => (angleByPeer[room.peers[a]?.spawnedBy] ?? 0) - (angleByPeer[room.peers[b]?.spawnedBy] ?? 0));
      }}
      const cap = d === 1 ? 14 : (d === 2 ? 22 : 30);
      for (let i = 0; i < list.length; i += cap) {{
        rings.push({{ depth: d, chunk: list.slice(i, i + cap) }});
      }}
    }}
    let maxR = 175;
    let colorIdx = 1;
    rings.forEach((spec, rIdx) => {{
      const radius = 175 + rIdx * 125;
      ringMeta.push({{ radius, depth: spec.depth }});
      maxR = radius;
      const chunk = spec.chunk;
      const phase = rIdx % 2 === 1 ? (Math.PI / Math.max(1, chunk.length)) : 0;
      chunk.forEach((name, i) => {{
        const ang = (-Math.PI / 2) + phase + (2 * Math.PI * i / chunk.length);
        angleByPeer[name] = ang;
        pos[name] = {{
          x: cx + radius * Math.cos(ang),
          y: cy + radius * Math.sin(ang),
          r: nodeR,
          color: providerColor(room.peers[name], colorIdx++),
        }};
      }});
    }});
    const pad = nodeR + 64;
    const vbW = Math.max(960, Math.round((maxR + pad) * 2.15));
    const vbH = Math.max(620, Math.round((maxR + pad) * 2.05));
    setBaseViewBox(Math.round(cx - vbW / 2), Math.round(cy - vbH / 2), vbW, vbH);
  }}

  let out = `
    <defs>
      <marker id="arr-msg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
      </marker>
      <marker id="arr-collab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#a78bfa" />
      </marker>
      <marker id="arr-spawn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#22c55e" />
      </marker>
      <marker id="arr-remove" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444" />
      </marker>
    </defs>
  `;
  for (const rm of ringMeta) {{
    out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{rm.radius}}" fill="none" stroke="#1e293b" stroke-dasharray="4 6" stroke-width="1.4" />`;
    if (roomMaxDepth >= 2 && rm.depth) {{
      out += `<text x="${{cx + rm.radius * 0.72}}" y="${{cy - rm.radius * 0.72 - 4}}" text-anchor="middle" fill="#475569" font-size="9.5" font-weight="700" letter-spacing="0.9">DEPTH ${{rm.depth}}</text>`;
    }}
  }}
  if (!dense) {{
    out += `
      <text x="${{cx}}" y="${{cy - 6}}" text-anchor="middle" fill="#64748b" font-size="11" font-weight="700" letter-spacing="1.2">ROOM</text>
      <text x="${{cx}}" y="${{cy + 13}}" text-anchor="middle" fill="#94a3b8" font-size="13" font-family="monospace">${{esc(room.room_id)}}</text>
    `;
  }}

  function edgePath(a, b, bend) {{
    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist, uy = dy / dist;
    const sx = a.x + ux * (a.r + 5), sy = a.y + uy * (a.r + 5);
    const ex = b.x - ux * (b.r + 8), ey = b.y - uy * (b.r + 8);
    const mx = (sx + ex) / 2 - uy * bend;
    const my = (sy + ey) / 2 + ux * bend;
    return {{ d: `M ${{sx}} ${{sy}} Q ${{mx}} ${{my}} ${{ex}} ${{ey}}`, lx: mx, ly: my }};
  }}

  // Message edges
  for (const [k, count] of Object.entries(room.msgEdges)) {{
    const [src, dst] = k.split('->');
    if (!pos[src] || !pos[dst]) continue;
    const isLatest = room.latestMsg && room.latestMsg.sender === src && (room.latestMsg.to === 'all' || room.latestMsg.to === dst);
    const p = edgePath(pos[src], pos[dst], dense ? 14 : 24);
    const w = dense ? (isLatest ? 2.4 : 1.1) : Math.min(5, 1.4 + count * 0.7);
    const col = isLatest ? '#7dd3fc' : (dense ? 'rgba(56,189,248,0.22)' : 'rgba(56,189,248,0.45)');
    out += `<path d="${{p.d}}" fill="none" stroke="${{col}}" stroke-width="${{isLatest && !dense ? w + 1.2 : w}}" marker-end="url(#arr-msg)" />`;
    if (!dense || isLatest) {{
      out += `<rect x="${{p.lx - 11}}" y="${{p.ly - 9}}" width="22" height="17" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="1" />`;
      out += `<text x="${{p.lx}}" y="${{p.ly + 3}}" text-anchor="middle" fill="#bae6fd" font-size="10" font-family="monospace">${{count}}</text>`;
    }}
  }}

  // Cross-peer Forum reply / @mention / Ledger citation edges
  const combinedCollab = {{ ...(room.collabEdges || {{}}) }};
  for (const [k, cnt] of Object.entries(snap.ledgerCollabEdges || {{}})) {{
    combinedCollab[k] = (combinedCollab[k] || 0) + cnt;
  }}
  for (const [k, count] of Object.entries(combinedCollab)) {{
    const [src, dst] = k.split('->');
    if (!pos[src] || !pos[dst]) continue;
    const p = edgePath(pos[src], pos[dst], dense ? -28 : -34);
    out += `<path d="${{p.d}}" fill="none" stroke="rgba(167,139,250,0.72)" stroke-width="${{Math.min(3.4, 1.35 + count * 0.45)}}" stroke-dasharray="4 3" marker-end="url(#arr-collab)" />`;
    if (!dense || count > 1) {{
      out += `<rect x="${{p.lx - 11}}" y="${{p.ly - 8}}" width="22" height="15" rx="7" fill="#131026" stroke="#a78bfa" stroke-width="1" />`;
      out += `<text x="${{p.lx}}" y="${{p.ly + 2.5}}" text-anchor="middle" fill="#ddd6fe" font-size="9.5" font-family="monospace">${{count}}</text>`;
    }}
  }}

  // Dynamic spawn / remove lifecycle arrows
  for (const le of room.lifecycleEdges) {{
    if (!pos[le.from] || !pos[le.to]) continue;
    const isSpawn = le.kind === 'spawn';
    const p = edgePath(pos[le.from], pos[le.to], dense ? (isSpawn ? -16 : 18) : (isSpawn ? -46 : 52));
    const col = isSpawn ? '#22c55e' : '#ef4444';
    const marker = isSpawn ? 'url(#arr-spawn)' : 'url(#arr-remove)';
    out += `<path d="${{p.d}}" fill="none" stroke="${{col}}" stroke-width="${{dense ? 1.5 : 2}}" stroke-opacity="${{dense ? 0.65 : 1}}" stroke-dasharray="${{isSpawn ? '5 3' : '3 3'}}" marker-end="${{marker}}" />`;
    if (!dense) {{
      out += `<rect x="${{p.lx - 26}}" y="${{p.ly - 9}}" width="52" height="17" rx="4" fill="#0b0f17" stroke="${{col}}" stroke-width="1" />`;
      out += `<text x="${{p.lx}}" y="${{p.ly + 3}}" text-anchor="middle" fill="${{col}}" font-size="9.5" font-weight="700">${{isSpawn ? '+ SPAWN' : '× REMOVE'}}</text>`;
    }}
  }}

  // Peer nodes
  for (const name of room.peerOrder) {{
    const p = room.peers[name];
    const pt = pos[name];
    const r = pt.r;
    const removed = p.status === 'removed';
    const done = p.status === 'done';
    const selected = SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer' && SELECTED_ENTITY.name === name;
    const strokeCol = removed ? '#ef4444' : pt.color;
    const op = removed ? 0.56 : 1;
    const modelLbl = shortModel(p.model);
    const subLbl = modelLbl || p.agent || p.service || 'peer';
    const prov = inferProviderClient(p.model, p.provider);
    const compactNode = r < 32;

    out += `<g transform="translate(${{pt.x}},${{pt.y}})" style="cursor:pointer;opacity:${{op}}" onclick="selectPeer('${{esc(room.room_id)}}','${{esc(name)}}')">`;
    out += `<title>${{esc(name)}} (${{esc(p.model || p.agent || 'peer')}}) · ${{esc(p.status)}}${{p.spawnedBy ? ' · spawned by ' + esc(p.spawnedBy) : ''}}</title>`;
    if (p.dynamic) {{
      out += `<circle r="${{r + 5}}" fill="none" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="4 3" />`;
    }}
    if (selected) {{
      out += `<circle r="${{r + 9}}" fill="none" stroke="#f8fafc" stroke-width="2" opacity="0.8" />`;
    }}
    out += `<circle r="${{r}}" fill="#111827" stroke="${{strokeCol}}" stroke-width="${{compactNode ? 2 : 2.6}}" />`;
    if (p.leader) {{
      out += `<rect x="-26" y="${{-r - 12}}" width="52" height="15" rx="7.5" fill="#f59e0b" />`;
      out += `<text x="0" y="${{-r - 1.5}}" text-anchor="middle" fill="#0b0f17" font-size="8.5" font-weight="800">★ LEADER</text>`;
    }} else if (p.dynamic && !compactNode) {{
      out += `<rect x="-28" y="${{-r - 12}}" width="56" height="15" rx="7.5" fill="#0284c7" />`;
      out += `<text x="0" y="${{-r - 1.5}}" text-anchor="middle" fill="#f8fafc" font-size="8.5" font-weight="700">SPAWNED</text>`;
    }}
    const nameTxt = compactNode ? name.slice(0, 11) : name.slice(0, 16);
    out += `<text x="0" y="${{compactNode ? -2 : -8}}" text-anchor="middle" fill="#f8fafc" font-size="${{compactNode ? 9.5 : 12}}" font-weight="700"${{removed ? ' text-decoration="line-through"' : ''}}>${{esc(nameTxt)}}</text>`;
    out += `<text x="0" y="${{compactNode ? 9 : 8}}" text-anchor="middle" fill="${{removed ? '#94a3b8' : pt.color}}" font-size="${{compactNode ? 7.5 : 9}}" font-family="monospace" font-weight="600">${{esc(subLbl.slice(0, compactNode ? 10 : 17))}}</text>`;
    if (!compactNode && (prov || p.agent)) {{
      const meta = [prov, p.agent && p.agent !== name ? p.agent : null].filter(Boolean).join(' · ');
      if (meta && meta !== subLbl) {{
        out += `<text x="0" y="21" text-anchor="middle" fill="#8b9bb4" font-size="8.5" font-family="monospace">${{esc(meta)}}</text>`;
      }}
    }}
    const badgeCol = removed ? '#ef4444' : done ? '#22c55e' : '#38bdf8';
    const badgeTxt = removed ? 'RM' : done ? '✓' : '●';
    if (compactNode) {{
      out += `<circle cx="0" cy="${{r}}" r="6.5" fill="#0b0f17" stroke="${{badgeCol}}" stroke-width="1.3" />`;
      out += `<text x="0" y="${{r + 2.5}}" text-anchor="middle" fill="${{badgeCol}}" font-size="7.5" font-weight="800">${{badgeTxt}}</text>`;
    }} else {{
      const fullBadge = removed ? 'REMOVED' : done ? '✓ DONE' : 'ACTIVE';
      out += `<rect x="-26" y="${{r - 11}}" width="52" height="15" rx="7.5" fill="#0b0f17" stroke="${{badgeCol}}" stroke-width="1" />`;
      out += `<text x="0" y="${{r - 0.5}}" text-anchor="middle" fill="${{badgeCol}}" font-size="8.5" font-weight="700">${{fullBadge}}</text>`;
    }}
    out += `</g>`;
  }}

  svg.innerHTML = out;
}}

function renderDagGraph(snap) {{
  const svg = document.getElementById('graph');
  setBaseViewBox(0, 0, 960, 620);
  const roomIds = Array.from(new Set([...(STATE.rooms || []).map(r => r.room_id), ...Object.keys(snap.rooms)]));
  document.getElementById('roomBar').innerHTML = roomIds.map(rid =>
    `<button onclick="openSwarmRoom('${{esc(rid)}}')">Inspect Swarm: ${{esc(rid)}} →</button>`
  ).join('');

  const nodeList = Object.values(snap.nodes);
  const dagProviders = Array.from(new Set([
    ...nodeList.map(n => inferProviderClient(n.model, null)),
    ...nodeList.flatMap(n => (n.peers || []).map(p => inferProviderClient(p.model, p.provider))),
    ...Object.values(snap.rooms || {{}}).flatMap(r => Object.values(r.peers || {{}}).map(p => inferProviderClient(p.model, p.provider))),
  ].filter(Boolean)));
  const provLegend = dagProviders.map(prov =>
    `<span><i class="swatch" style="background:${{PROVIDER_COLORS[prov] || '#38bdf8'}}"></i>${{esc(PROVIDER_LABELS[prov] || prov)}}</span>`
  ).join('');
  const hasAnySwarm = nodeList.some(n => n.kind === 'swarm') || Object.keys(snap.rooms || {{}}).length > 0;
  document.getElementById('legend').innerHTML = `
    ${{provLegend}}
    <span><i class="swatch" style="background:#22c55e"></i>Succeeded${{hasAnySwarm ? ' / + Spawn' : ''}}</span>
    <span><i class="swatch" style="background:#38bdf8"></i>Running${{hasAnySwarm ? ' / Peer msg' : ''}}</span>
    <span><i class="swatch" style="background:#ef4444"></i>Failed${{hasAnySwarm ? ' / × Remove' : ''}}</span>
    <span><i class="swatch" style="background:#f59e0b"></i>Artifact handoff</span>
  `;

  if (nodeList.length === 0) {{
    svg.innerHTML = `<text x="480" y="310" text-anchor="middle" fill="#8b9bb4" font-size="14">No workflow nodes recorded yet.</text>`;
    return;
  }}

  // Layered topological layout from full planned DAG edges + runtime handoffs (stable at t=0!)
  const plannedEdges = STATE.planned_edges || [];
  const allLayoutEdges = [...plannedEdges, ...snap.handoffs];
  const depth = {{}};
  nodeList.forEach(n => depth[n.name] = 0);
  for (let pass = 0; pass < nodeList.length; pass++) {{
    for (const h of allLayoutEdges) {{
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
  function resolveNodePeers(n) {{
    const rid = n.room_id || n.name;
    const liveRoom = snap.rooms[rid] || (n.kind === 'swarm' ? Object.values(snap.rooms).find(r => r.node === n.name) : null);
    const merged = {{}};
    const order = [];
    for (const p of (n.peers || [])) {{
      merged[p.name] = {{ ...p, status: 'pending' }};
      order.push(p.name);
    }}
    if (liveRoom) {{
      for (const name of (liveRoom.peerOrder || [])) {{
        const lp = liveRoom.peers[name];
        if (!merged[name]) order.push(name);
        merged[name] = {{ ...(merged[name] || {{}}), ...lp }};
      }}
    }}
    return {{
      roomId: liveRoom ? liveRoom.room_id : rid,
      peers: order.map(name => merged[name]),
      msgEdges: liveRoom ? (liveRoom.msgEdges || {{}}) : {{}},
      lifecycleEdges: liveRoom ? (liveRoom.lifecycleEdges || []) : [],
      latestMsg: liveRoom ? liveRoom.latestMsg : null,
      msgCount: liveRoom ? (liveRoom.messages || []).length : 0,
    }};
  }}

  function nodeDims(n) {{
    if (n.kind === 'swarm') {{
      const info = resolveNodePeers(n);
      return info.peers.length > 2 ? {{ w: 292, h: 244 }} : {{ w: 284, h: 196 }};
    }}
    return {{ w: 196, h: 84 }};
  }}

  const layerKeys = Object.keys(layers).map(Number).sort((a,b) => a - b);
  const nCols = Math.max(1, layerKeys.length);
  const colWidths = layerKeys.map(lk => Math.max(...layers[lk].map(n => nodeDims(n).w)));
  const totalColW = colWidths.reduce((a, b) => a + b, 0);
  const gapCol = nCols > 1 ? Math.max(48, (920 - totalColW) / (nCols - 1)) : 0;
  const startX = nCols === 1 ? 480 - colWidths[0] / 2 : (960 - (totalColW + gapCol * (nCols - 1))) / 2;
  const pos = {{}};
  let curX = startX;
  layerKeys.forEach((lk, ci) => {{
    const arr = layers[lk];
    const cx = curX + colWidths[ci] / 2;
    curX += colWidths[ci] + gapCol;
    const rowStep = 500 / Math.max(1, arr.length);
    arr.forEach((n, ri) => {{
      const d = nodeDims(n);
      pos[n.name] = {{ x: cx, y: 56 + ri * rowStep + rowStep * 0.5, w: d.w, h: d.h }};
    }});
  }});

  let out = `
    <defs>
      <marker id="arr-ho" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b" />
      </marker>
      <marker id="arr-plan" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
      </marker>
      <marker id="arr-msg-mini" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
      </marker>
      <marker id="arr-spawn-mini" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#22c55e" />
      </marker>
      <marker id="arr-rm-mini" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444" />
      </marker>
    </defs>
  `;

  // Group planned edges + fired runtime handoffs by (from -> to) so full topology shows at t=0
  const edgeMap = {{}};
  for (const h of plannedEdges) {{
    const key = `${{h.from}}->${{h.to}}`;
    if (!edgeMap[key]) edgeMap[key] = {{ from: h.from, to: h.to, artifacts: [], fired: false }};
    const art = String(h.artifact || '*').split('/').pop() || '*';
    if (!edgeMap[key].artifacts.includes(art)) edgeMap[key].artifacts.push(art);
  }}
  for (const h of snap.handoffs) {{
    const key = `${{h.from}}->${{h.to}}`;
    if (!edgeMap[key]) edgeMap[key] = {{ from: h.from, to: h.to, artifacts: [], fired: true }};
    edgeMap[key].fired = true;
    const art = String(h.artifact || '*').split('/').pop() || '*';
    if (!edgeMap[key].artifacts.includes(art)) edgeMap[key].artifacts.push(art);
  }}

  for (const edge of Object.values(edgeMap)) {{
    const a = pos[edge.from], b = pos[edge.to];
    if (!a || !b) continue;
    const sx = a.x + a.w / 2 + 2, sy = a.y, ex = b.x - b.w / 2 - 4, ey = b.y;
    const mx = (sx + ex) / 2;
    const my = (sy + ey) / 2;
    const strokeCol = edge.fired ? '#f59e0b' : '#475569';
    const dashAttr = edge.fired ? '' : ' stroke-dasharray="5 4"';
    const markerRef = edge.fired ? 'url(#arr-ho)' : 'url(#arr-plan)';
    out += `<path d="M ${{sx}} ${{sy}} C ${{mx}} ${{sy}}, ${{mx}} ${{ey}}, ${{ex}} ${{ey}}" fill="none" stroke="${{strokeCol}}" stroke-width="2" stroke-opacity="${{edge.fired ? '0.9' : '0.65'}}"${{dashAttr}} marker-end="${{markerRef}}" />`;
    const lbl = edge.artifacts.join(', ');
    const pillW = Math.min(130, Math.max(48, lbl.length * 6.3 + 14));
    const shortLbl = lbl.length > 18 ? lbl.slice(0, 17) + '…' : lbl;
    out += `<rect x="${{mx - pillW / 2}}" y="${{my - 10}}" width="${{pillW}}" height="18" rx="9" fill="#0b0f17" stroke="${{edge.fired ? 'rgba(245,158,11,0.65)' : 'rgba(100,116,139,0.55)'}}" stroke-width="1" />`;
    out += `<text x="${{mx}}" y="${{my + 2.5}}" text-anchor="middle" fill="${{edge.fired ? '#fcd34d' : '#94a3b8'}}" font-size="9.5" font-family="monospace">${{esc(shortLbl)}}</text>`;
  }}

  for (const n of nodeList) {{
    const pt = pos[n.name];
    const boxW = pt.w, boxH = pt.h;
    const st = n.liveStatus || n.status || 'pending';
    const stCol = st === 'succeeded' ? '#22c55e' : st === 'failed' ? '#ef4444' : st === 'running' ? '#38bdf8' : st === 'skipped' ? '#94a3b8' : '#64748b';
    const prov = inferProviderClient(n.model, null);
    const provCol = (prov && PROVIDER_COLORS[prov]) ? PROVIDER_COLORS[prov] : stCol;
    const selected = SELECTED_ENTITY && SELECTED_ENTITY.type === 'node' && SELECTED_ENTITY.name === n.name;
    const stIcon = st === 'succeeded' ? '✓ ' : st === 'failed' ? '✗ ' : st === 'running' ? '● ' : st === 'skipped' ? '⊘ ' : '○ ';
    const costShown = st === 'pending' || st === 'running' ? (n.liveCost || 0) : (n.cost_usd || 0);
    const cardOp = st === 'pending' ? 0.8 : (st === 'skipped' ? 0.58 : 1);

    if (n.kind === 'swarm') {{
      const sinfo = resolveNodePeers(n);
      out += `<g transform="translate(${{pt.x - boxW / 2}},${{pt.y - boxH / 2}})" style="cursor:pointer;opacity:${{cardOp}}" onclick="selectNode('${{esc(n.name)}}')">`;
      if (selected) {{
        out += `<rect x="-4" y="-4" width="${{boxW + 8}}" height="${{boxH + 8}}" rx="15" fill="none" stroke="#f8fafc" stroke-width="1.8" opacity="0.7" />`;
      }}
      out += `<rect width="${{boxW}}" height="${{boxH}}" rx="12" fill="#0d1526" stroke="${{stCol}}" stroke-width="2" stroke-dasharray="6 3" />`;
      out += `<text x="12" y="21" fill="#f8fafc" font-size="12.5" font-weight="700">${{esc(n.name.slice(0, 20))}}</text>`;
      out += `<g style="cursor:pointer" onclick="event.stopPropagation();openSwarmRoom('${{esc(sinfo.roomId)}}')">`;
      out += `<rect x="${{boxW - 72}}" y="7" width="62" height="19" rx="6" fill="rgba(56,189,248,0.14)" stroke="#38bdf8" stroke-width="1" />`;
      out += `<text x="${{boxW - 41}}" y="19.5" text-anchor="middle" fill="#7dd3fc" font-size="9.5" font-weight="700">Expand ↗</text>`;
      out += `</g>`;

      // Live mini swarm graph inside the DAG node: peers + message arrows + spawn/remove arrows!
      const mCx = boxW / 2, mCy = boxH / 2 + 2;
      const pPos = {{}};
      const pCount = sinfo.peers.length;
      const peerR = pCount > 3 ? 28 : 34;
      sinfo.peers.forEach((p, idx) => {{
        if (pCount === 1) {{
          pPos[p.name] = {{ x: mCx, y: mCy }};
        }} else if (pCount === 2) {{
          pPos[p.name] = {{ x: mCx + (idx === 0 ? -80 : 80), y: mCy }};
        }} else {{
          const ang = (-Math.PI / 2) + (2 * Math.PI * idx / pCount);
          pPos[p.name] = {{ x: mCx + 86 * Math.cos(ang), y: mCy + 56 * Math.sin(ang) }};
        }}
      }});

      function miniEdge(a, b, bend) {{
        const dx = b.x - a.x, dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const ux = dx / dist, uy = dy / dist;
        const sx = a.x + ux * (peerR + 3), sy = a.y + uy * (peerR + 3);
        const ex = b.x - ux * (peerR + 5), ey = b.y - uy * (peerR + 5);
        const mx = (sx + ex) / 2 - uy * bend;
        const my = (sy + ey) / 2 + ux * bend;
        return {{ d: `M ${{sx}} ${{sy}} Q ${{mx}} ${{my}} ${{ex}} ${{ey}}`, lx: mx, ly: my }};
      }}

      // Peer-to-peer message arrows right inside the DAG container
      for (const [k, count] of Object.entries(sinfo.msgEdges)) {{
        const [src, dst] = k.split('->');
        if (!pPos[src] || !pPos[dst]) continue;
        const isLatest = sinfo.latestMsg && sinfo.latestMsg.sender === src && (sinfo.latestMsg.to === 'all' || sinfo.latestMsg.to === dst);
        const ep = miniEdge(pPos[src], pPos[dst], 20);
        out += `<path d="${{ep.d}}" fill="none" stroke="${{isLatest ? '#7dd3fc' : 'rgba(56,189,248,0.65)'}}" stroke-width="${{isLatest ? 2.2 : 1.6}}" marker-end="url(#arr-msg-mini)" />`;
        out += `<rect x="${{ep.lx - 9}}" y="${{ep.ly - 7}}" width="18" height="14" rx="7" fill="#0b0f17" stroke="#38bdf8" stroke-width="1" />`;
        out += `<text x="${{ep.lx}}" y="${{ep.ly + 2.5}}" text-anchor="middle" fill="#bae6fd" font-size="8.5" font-family="monospace">${{count}}</text>`;
      }}

      // Dynamic + SPAWN and x REMOVE arrows right inside the DAG container
      for (const le of sinfo.lifecycleEdges) {{
        if (!pPos[le.from] || !pPos[le.to]) continue;
        const isSpawn = le.kind === 'spawn';
        const ep = miniEdge(pPos[le.from], pPos[le.to], isSpawn ? -34 : 36);
        const col = isSpawn ? '#22c55e' : '#ef4444';
        const mref = isSpawn ? 'url(#arr-spawn-mini)' : 'url(#arr-rm-mini)';
        out += `<path d="${{ep.d}}" fill="none" stroke="${{col}}" stroke-width="1.8" stroke-dasharray="${{isSpawn ? '5 3' : '2.5 2.5'}}" marker-end="${{mref}}" />`;
        out += `<rect x="${{ep.lx - 21}}" y="${{ep.ly - 7}}" width="42" height="13" rx="4" fill="#0b0f17" stroke="${{col}}" stroke-width="1" />`;
        out += `<text x="${{ep.lx}}" y="${{ep.ly + 2}}" text-anchor="middle" fill="${{col}}" font-size="7.8" font-weight="700">${{isSpawn ? '+ SPAWN' : '× RM'}}</text>`;
      }}

      // Peer circles inside the compound swarm box
      sinfo.peers.forEach((p, idx) => {{
        const pp = pPos[p.name];
        const pRemoved = p.status === 'removed';
        const pDone = p.status === 'done';
        const pActive = p.status === 'active';
        const pCol = pRemoved ? '#ef4444' : providerColor(p, idx);
        const pSel = SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer' && SELECTED_ENTITY.name === p.name;
        const pDot = pRemoved ? '#ef4444' : pDone ? '#22c55e' : pActive ? '#38bdf8' : '#64748b';
        const pModel = shortModel(p.model) || p.agent || 'peer';

        out += `<g transform="translate(${{pp.x}},${{pp.y}})" style="cursor:pointer;opacity:${{pRemoved ? 0.52 : 1}}" onclick="event.stopPropagation();selectPeer('${{esc(sinfo.roomId)}}','${{esc(p.name)}}')">`;
        if (p.dynamic) {{
          out += `<circle r="${{peerR + 5}}" fill="none" stroke="#38bdf8" stroke-width="1.4" stroke-dasharray="4 3" />`;
        }}
        if (pSel) {{
          out += `<circle r="${{peerR + 8}}" fill="none" stroke="#f8fafc" stroke-width="1.6" opacity="0.8" />`;
        }}
        out += `<circle r="${{peerR}}" fill="#111827" stroke="${{pCol}}" stroke-width="2.2" />`;
        if (p.leader) {{
          out += `<rect x="-20" y="${{-peerR - 8}}" width="40" height="13" rx="6.5" fill="#f59e0b" />`;
          out += `<text x="0" y="${{-peerR + 1}}" text-anchor="middle" fill="#0b0f17" font-size="7.5" font-weight="800">★ LEAD</text>`;
        }} else if (p.dynamic) {{
          out += `<rect x="-22" y="${{-peerR - 8}}" width="44" height="13" rx="6.5" fill="#0284c7" />`;
          out += `<text x="0" y="${{-peerR + 1}}" text-anchor="middle" fill="#f8fafc" font-size="7.5" font-weight="700">SPAWN</text>`;
        }}
        out += `<text x="0" y="-4" text-anchor="middle" fill="#f8fafc" font-size="10.5" font-weight="700"${{pRemoved ? ' text-decoration="line-through"' : ''}}>${{esc(p.name.slice(0, 10))}}</text>`;
        out += `<text x="0" y="9" text-anchor="middle" fill="${{pRemoved ? '#94a3b8' : pCol}}" font-size="7.6" font-family="monospace" font-weight="600">${{esc(pModel.slice(0, 13))}}</text>`;
        const pBadge = pRemoved ? 'RM' : pDone ? '✓' : pActive ? '●' : '○';
        out += `<circle cx="0" cy="${{peerR - 7}}" r="4" fill="#0b0f17" stroke="${{pDot}}" stroke-width="1.4" />`;
        out += `<text x="0" y="${{peerR - 4.5}}" text-anchor="middle" fill="${{pDot}}" font-size="6.5" font-weight="800">${{pBadge}}</text>`;
        out += `</g>`;
      }});

      out += `<text x="12" y="${{boxH - 10}}" fill="${{stCol}}" font-size="10" font-weight="700">${{stIcon}}${{esc(st.toUpperCase())}} · $${{Number(costShown).toFixed(4)}}</text>`;
      if (sinfo.msgCount > 0) {{
        out += `<text x="${{boxW - 10}}" y="${{boxH - 10}}" text-anchor="end" fill="#7dd3fc" font-size="9.5" font-family="monospace">${{sinfo.msgCount}} msgs</text>`;
      }}
      out += `</g>`;
      continue;
    }}

    const modelLbl = shortModel(n.model) || n.agent_name || n.kind;
    const outs = Array.from(new Set((n.outputs || []).filter(o => !o.includes('room-transcript')).map(o => o.split('/').pop())));
    const outPreview = outs.length ? '→ ' + outs.slice(0, 2).join(', ') : (n.kind || 'agent');

    out += `<g transform="translate(${{pt.x - boxW / 2}},${{pt.y - boxH / 2}})" style="cursor:pointer;opacity:${{cardOp}}" onclick="selectNode('${{esc(n.name)}}')">`;
    if (selected) {{
      out += `<rect x="-4" y="-4" width="${{boxW + 8}}" height="${{boxH + 8}}" rx="13" fill="none" stroke="#f8fafc" stroke-width="1.8" opacity="0.7" />`;
    }}
    out += `<rect width="${{boxW}}" height="${{boxH}}" rx="10" fill="#111827" stroke="${{stCol}}" stroke-width="2" />`;
    out += `<rect x="0" y="0" width="6" height="${{boxH}}" rx="3" fill="${{provCol}}" />`;
    out += `<text x="15" y="21" fill="#f8fafc" font-size="12.5" font-weight="700">${{esc(n.name.slice(0, 19))}}</text>`;
    out += `<text x="${{boxW - 10}}" y="20" text-anchor="end" fill="#64748b" font-size="9.5" font-family="monospace">${{esc(n.kind || 'agent')}}</text>`;
    out += `<text x="15" y="40" fill="${{provCol}}" font-size="10.5" font-family="monospace" font-weight="600">${{esc(modelLbl)}}</text>`;
    out += `<text x="15" y="56" fill="#94a3b8" font-size="9.5" font-family="monospace">${{esc(outPreview.slice(0, 26))}}</text>`;
    out += `<text x="15" y="73" fill="${{stCol}}" font-size="10" font-weight="700">${{stIcon}}${{esc(st.toUpperCase())}} · $${{Number(costShown).toFixed(4)}}</text>`;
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
    const prov = inferProviderClient(p.model, p.provider);
    const lName = r.peerOrder.find(nm => r.peers[nm]?.leader) || r.peerOrder[0];
    let pDepth = 0, cur = p.name;
    const seenD = new Set([cur]);
    while (cur && cur !== lName && pDepth <= r.peerOrder.length) {{
      const par = r.peers[cur]?.spawnedBy;
      if (!par || seenD.has(par)) {{ pDepth += 1; break; }}
      seenD.add(par);
      pDepth += 1;
      cur = par;
    }}
    const forumSrc = (snap.forum?.agents?.length > 0 || CURSOR < (STATE.events || []).length)
      ? snap.forum
      : (STATE.forum || snap.forum);
    const reg = (forumSrc?.agents || []).find(a => a.username === p.name);
    const canInteract = LIVE_MODE && (CONTROL_URL || MESSAGE_URL) && p.status !== 'removed';
    const canRemoveNow = LIVE_MODE && CONTROL_URL && STATE.status === 'running' && p.status !== 'removed';
    box.innerHTML = `
      <h3>Peer · ${{esc(p.name)}}</h3>
      <div class="kv">
        <div class="k">Status</div><div class="v">${{esc(p.status)}}</div>
        <div class="k">Depth</div><div class="v">${{pDepth === 0 ? '0 (root)' : String(pDepth)}}</div>
        ${{prov ? `<div class="k">Provider</div><div class="v">${{esc(PROVIDER_LABELS[prov] || prov)}}</div>` : ''}}
        ${{p.model ? `<div class="k">Model</div><div class="v">${{esc(p.model)}}</div>` : ''}}
        <div class="k">Agent</div><div class="v">${{esc(p.agent || 'default')}}</div>
        <div class="k">Service</div><div class="v">${{esc(p.service || p.name)}}</div>
        <div class="k">Role</div><div class="v">${{p.leader ? 'leader' : (p.dynamic ? 'spawned peer' : 'initial peer')}}</div>
        ${{p.spawnedBy ? `<div class="k">Spawned By</div><div class="v">${{esc(p.spawnedBy)}}</div>` : ''}}
        ${{reg?.focus ? `<div class="k">Forum Focus</div><div class="v">${{esc(reg.focus)}}</div>` : ''}}
        ${{p.removedBy ? `<div class="k">Removed By</div><div class="v">${{esc(p.removedBy)}} (${{esc(p.removeReason)}})</div>` : ''}}
        ${{p.doneSummary ? `<div class="k">Done Summary</div><div class="v">${{esc(p.doneSummary)}}</div>` : ''}}
      </div>
      ${{canInteract ? `<div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap">
        <button class="active" onclick="focusSteerPeer('${{esc(p.name)}}')">Steer @${{esc(p.name)}}</button>
        ${{canRemoveNow ? `<button style="border-color:rgba(239,68,68,.5);color:#fca5a5" onclick="removeLivePeer('${{esc(p.name)}}')">Remove</button>` : ''}}
      </div>` : ''}}
    `;
    return;
  }}

  const n = snap.nodes[SELECTED_ENTITY.name];
  if (!n) return;
  const matchingRoom = n.room_id && (snap.rooms[n.room_id] || (STATE.rooms || []).find(r => r.room_id === n.room_id))
    ? n.room_id
    : (n.kind === 'swarm' ? Object.keys(snap.rooms || {{}})[0] : null);
  box.innerHTML = `
    <h3>Node · ${{esc(n.name)}}</h3>
    <div class="kv">
      <div class="k">Kind</div><div class="v">${{esc(n.kind)}}</div>
      <div class="k">Status</div><div class="v">${{esc(n.liveStatus || n.status)}}</div>
      <div class="k">Agent</div><div class="v">${{esc(n.agent_name || n.harness || 'default')}}</div>
      <div class="k">Model</div><div class="v">${{esc(n.model || '-')}}</div>
      ${{n.policy ? `<div class="k">Policy</div><div class="v" style="color:#fcd34d">${{esc(n.policy)}}</div>` : ''}}
      <div class="k">Image</div><div class="v">${{esc(n.image || '-')}}</div>
      <div class="k">Cost</div><div class="v">$${{Number(n.cost_usd || 0).toFixed(4)}}</div>
      <div class="k">Outputs</div><div class="v">${{esc(Array.from(new Set((n.outputs || []).map(o => o.split('/').pop()))).join(', ') || '-')}}</div>
      ${{n.rewards ? `<div class="k">Rewards</div><div class="v">${{esc(JSON.stringify(n.rewards))}}</div>` : ''}}
      ${{n.error ? `<div class="k">Error</div><div class="v" style="color:#fca5a5">${{esc(n.error)}}</div>` : ''}}
    </div>
    ${{matchingRoom ? `<div style="margin-top:8px"><button class="active" onclick="openSwarmRoom('${{esc(matchingRoom)}}')">Open Swarm Room (${{esc(matchingRoom)}}) →</button></div>` : ''}}
  `;
}}

function renderFeed(scrollIntoView = false) {{
  const feed = document.getElementById('feed');
  const events = STATE.events || [];
  if (events.length === 0) {{
    feed.innerHTML = `<div class="empty">Waiting for events...</div>`;
    return;
  }}

  READER_STORE = [];
  const items = [];
  events.forEach((ev, idx) => {{
    if (FEED_FILTER === 'message' && !['message', 'user_message', 'user_reply', 'forum_post', 'forum_like'].includes(ev.kind)) return;
    if (FEED_FILTER === 'ledger' && !['ledger_entry', 'file_shared'].includes(ev.kind)) return;
    if (FEED_FILTER === 'tools' && ev.kind !== 'tool_activity') return;
    if (FEED_FILTER === 'membership' && !['peer_joined', 'peer_removed', 'peer_done', 'agent_registered'].includes(ev.kind)) return;
    if (FEED_FILTER === 'node' && !['node_started', 'node_finished', 'artifact_handoff'].includes(ev.kind)) return;

    const stepNum = idx + 1;
    let body = '';
    let compact = false;
    let actions = '';

    function makeMdPreview(rawText, title, sub) {{
      const txt = String(rawText || '');
      const isLong = txt.length > 220 || txt.split('\\n').length > 4;
      if (isLong) {{
        const rid = READER_STORE.length;
        READER_STORE.push({{ title, sub, raw: txt, isMarkdown: true }});
        actions = `<div class="ev-actions"><button class="btn-read" onclick="event.stopPropagation();openReaderById(${{rid}})">Read full ⤢</button></div>`;
      }}
      return `<div class="ev-md-clamp${{isLong ? ' clamped' : ''}}">${{renderMarkdown(txt)}}</div>`;
    }}

    if (ev.kind === 'message') {{
      const tag = ev.data?.tag && ev.data.tag !== 'message' ? ` <span class="lref">${{esc(ev.data.tag)}}</span>` : '';
      body = `<div><strong>${{esc(ev.actor)}}</strong> → <em>${{esc(ev.target || 'all')}}</em>${{tag}}</div>` +
        makeMdPreview(ev.data?.body || '', `${{ev.actor || 'peer'}} → ${{ev.target || 'all'}}`, `Event #${{stepNum}} · ${{shortTs(ev.ts)}} · ${{ev.data?.tag || 'message'}}`);
    }} else if (ev.kind === 'forum_post') {{
      const d = ev.data || {{}};
      const tid = d.topic_id || 1;
      const ttitle = d.topic_title || `Topic #${{tid}}`;
      const replyPart = d.reply_to_username ? ` replied to <em>@${{esc(d.reply_to_username)}}</em> in` : ' opened';
      const tagsHtml = (d.tags || []).map(t => `<span class="lref">${{esc(t)}}</span>`).join(' ');
      body = `<div><strong>${{esc(d.username || ev.actor || 'peer')}}</strong>${{replyPart}} <strong>#${{esc(tid)}} ${{esc(ttitle)}}</strong> ${{tagsHtml}}</div>` +
        makeMdPreview(d.raw || '', `Forum #${{tid}} · ${{ttitle}}`, `by ${{d.username || ev.actor || 'peer'}} · post #${{d.post_number || 1}} · ${{shortTs(ev.ts)}}`);
    }} else if (ev.kind === 'forum_like') {{
      compact = true;
      const d = ev.data || {{}};
      body = `<strong>${{esc(ev.actor || 'peer')}}</strong> ♥ endorsed post #${{esc(d.post_id || '?')}} by <strong>${{esc(ev.target || 'peer')}}</strong> (Topic #${{esc(d.topic_id || '?')}})`;
    }} else if (ev.kind === 'agent_registered') {{
      compact = true;
      const d = ev.data || {{}};
      body = `<strong>${{esc(d.username || ev.peer || ev.actor || 'peer')}}</strong> [${{esc(d.status || 'active')}}]${{d.depth ? ` (depth ${{esc(d.depth)}})` : ''}}: ${{esc(d.focus || 'registered')}}`;
    }} else if (ev.kind === 'ledger_entry') {{
      const d = ev.data || {{}};
      const kind = String(d.kind || 'hypothesis');
      const st = String(d.status || 'proposed');
      const refs = (d.refs || []).map(r => `<span class="lref">refs ${{esc(r)}}</span>`).join(' ');
      body = `<div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;margin-bottom:4px">` +
        `<span class="lid">${{esc(d.id || 'L?')}}</span>` +
        `<span class="lkind lk-${{esc(kind)}}">${{esc(kind.replace('_', ' '))}}</span>` +
        `<span class="lstatus ls-${{esc(st)}}">${{esc(st)}}</span>${{refs}}</div>` +
        `<div><strong>${{esc(d.title || '')}}</strong> <span style="color:var(--muted)">by ${{esc(d.author || ev.actor || 'peer')}}</span></div>` +
        makeMdPreview(d.body || '', `${{d.id || 'Ledger'}} · ${{d.title || ''}}`, `${{kind}} (${{st}}) by ${{d.author || ev.actor || 'peer'}} · ${{shortTs(ev.ts)}}`);
    }} else if (ev.kind === 'file_shared') {{
      const fname = String(ev.data?.name || 'file');
      const sz = formatBytes(ev.data?.bytes || 0);
      body = `<strong>${{esc(ev.actor)}}</strong> shared <code>${{esc(fname)}}</code> (${{sz}})`;
      actions = `<div class="ev-actions"><button class="btn-read" onclick="event.stopPropagation();selectOutput('shared/${{esc(fname)}}')">Open in Outputs →</button></div>`;
    }} else if (ev.kind === 'tool_activity') {{
      compact = true;
      const isErr = Boolean(ev.data?.is_error);
      const rc = ev.data?.exit_code;
      const badge = isErr ? `<span class="tool-err">exit ${{rc ?? 'err'}}</span>` : `<span class="tool-ok">✓</span>`;
      body = `<div class="tool-line"><span><strong>${{esc(ev.peer || ev.actor || 'agent')}}</strong> · ${{esc(ev.data?.summary || ev.data?.tool || '')}}</span>${{badge}}</div>`;
    }} else if (ev.kind === 'peer_joined') {{
      const modelTag = ev.data?.model ? ` [<code>${{esc(ev.data.model)}}</code>]` : '';
      body = ev.data?.dynamic
        ? `<strong>${{esc(ev.actor)}}</strong> spawned <strong>${{esc(ev.peer)}}</strong>${{modelTag}} (agent: ${{esc(ev.data?.agent || 'default')}}, svc: ${{esc(ev.data?.service || '-')}})`
        : `<strong>${{esc(ev.peer)}}</strong>${{modelTag}} joined room <code>${{esc(ev.room_id)}}</code>${{ev.data?.leader ? ' (leader)' : ''}}`;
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
      body = `<div><strong>USER</strong></div>` +
        makeMdPreview(ev.data?.body || '', 'User Prompt', `Event #${{stepNum}} · ${{shortTs(ev.ts)}}`);
    }} else if (ev.kind === 'user_reply') {{
      body = `<div><strong>APP REPLY</strong> (${{esc(ev.actor || 'app')}})</div>` +
        makeMdPreview(ev.data?.body || '', `App Reply (${{ev.actor || 'app'}})`, `Event #${{stepNum}} · ${{shortTs(ev.ts)}}`);
    }} else if (ev.kind === 'session_status') {{
      body = `Session status → <strong>${{esc(ev.data?.status || '')}}</strong> ${{esc(ev.data?.detail || '')}}`;
    }}

    const baseCls = compact ? 'ev-card compact' : 'ev-card';
    const cls = stepNum === CURSOR ? `${{baseCls}} current` : (stepNum > CURSOR ? `${{baseCls}} future` : baseCls);
    items.push(`
      <div class="${{cls}}" data-step="${{stepNum}}" onclick="onScrub(${{stepNum}})">
        <div class="ev-top">
          <span class="ev-kind k-${{esc(ev.kind)}}">${{esc(ev.kind.replace('_', ' '))}}</span>
          <span class="ev-time">#${{stepNum}} · ${{shortTs(ev.ts)}}</span>
        </div>
        <div class="ev-body">${{body}}</div>
        ${{actions}}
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

let LAST_TARGET_SIG = '';
let LAST_AGENT_SIG = '';
let LIVE_TOAST_TIMER = null;

function showLiveToast(msg, isErr = false) {{
  const el = document.getElementById('liveToast');
  if (!el) return;
  el.textContent = msg || '';
  el.classList.toggle('err', Boolean(isErr));
  if (LIVE_TOAST_TIMER) clearTimeout(LIVE_TOAST_TIMER);
  if (msg) {{
    LIVE_TOAST_TIMER = setTimeout(() => {{ el.textContent = ''; }}, 4500);
  }}
}}

async function refreshStateNow(forceForum = false) {{
  if (!STATE_URL) return;
  try {{
    const res = await fetch(STATE_URL, {{ cache: 'no-store' }});
    if (!res.ok) return;
    const next = await res.json();
    const prevLen = (STATE.events || []).length;
    const nextLen = (next.events || []).length;
    STATE = next;
    if (PINNED_END || CURSOR === prevLen) CURSOR = nextLen;
    if (!SELECTED_ROOM && STATE.rooms && STATE.rooms.length > 0) {{
      SELECTED_ROOM = STATE.rooms[0].room_id;
    }}
    render(nextLen > prevLen, forceForum);
  }} catch (_err) {{}}
}}

function renderForumView(snap, force = false) {{
  const bodyEl = document.getElementById('forumBody');
  const metaEl = document.getElementById('forumMeta');
  if (!bodyEl) return;
  // Don't blow away active human typing during 1s background polls
  if (!force && bodyEl.contains(document.activeElement) && ['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {{
    return;
  }}

  const useLiveForum = (snap.forum?.topics?.length > 0 || snap.forum?.agents?.length > 0 || CURSOR < (STATE.events || []).length);
  const f = useLiveForum ? snap.forum : (STATE.forum || snap.forum || {{ agents: [], topics: [] }});

  // Merge registered forum agents with live room peers so even pre-v0.4 runs display peer directory
  const agentMap = new Map();
  for (const r of Object.values(snap.rooms || {{}})) {{
    for (const name of (r.peerOrder || [])) {{
      const p = r.peers[name];
      if (!p) continue;
      agentMap.set(name, {{
        username: name,
        model: p.model || p.agent || '',
        status: p.status || 'active',
        focus: p.doneSummary || (p.leader ? 'Room leader' : (p.spawnedBy ? `Spawned by ${{p.spawnedBy}}` : 'Peer')),
        spawned_by: p.spawnedBy || null,
      }});
    }}
  }}
  for (const ag of (f.agents || [])) {{
    const prev = agentMap.get(ag.username) || {{}};
    agentMap.set(ag.username, {{ ...prev, ...ag }});
  }}
  const agents = Array.from(agentMap.values());
  const topics = (f.topics || []).slice().sort((a, b) => Number(b.id) - Number(a.id));
  const totalPosts = topics.reduce((acc, t) => acc + (t.posts || []).length, 0);
  if (metaEl) {{
    metaEl.textContent = `${{agents.length}} peer${{agents.length === 1 ? '' : 's'}} · ${{topics.length}} topic${{topics.length === 1 ? '' : 's'}} · ${{totalPosts}} post${{totalPosts === 1 ? '' : 's'}}`;
  }}

  const canPost = LIVE_MODE && Boolean(FORUM_URL);
  const dirHtml = agents.length > 0
    ? `<div>
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:8px;font-weight:700">Peer Directory (${{agents.length}})</div>
        <div class="forum-dir">${{agents.map(a => {{
          const st = String(a.status || 'active');
          const stCls = st === 'done' ? 'succeeded' : st === 'removed' || st === 'failed' ? 'failed' : 'running';
          return `
            <div class="agent-card">
              <div class="ag-top">
                <strong>@${{esc(a.username)}}</strong>
                <span class="pill ${{stCls}}">${{esc(st)}}</span>
              </div>
              <div style="font-size:11px;color:var(--muted);font-family:monospace;margin-bottom:4px">
                ${{esc(shortModel(a.model) || 'peer')}}${{a.depth ? ` · depth ${{esc(a.depth)}}` : ''}}${{a.spawned_by ? ` · ↑${{esc(a.spawned_by)}}` : ''}}
              </div>
              <div class="ag-focus">${{esc(a.focus || 'Active in swarm')}}</div>
              ${{canPost ? `<div style="margin-top:6px"><button onclick="focusSteerPeer('${{esc(a.username)}}')" style="padding:2px 7px;font-size:11px">Steer @${{esc(a.username)}}</button></div>` : ''}}
            </div>
          `;
        }}).join('')}}</div>
      </div>`
    : '';

  const composeHtml = canPost
    ? `<div class="forum-compose">
        <div style="font-size:11.5px;font-weight:700;color:#e9d5ff">Open a New Forum Topic (broadcast to swarm)</div>
        <input id="forumNewTitle" placeholder="Topic title (e.g. Try depth-2 sub-swarms on orbit-symmetric seeds)" />
        <textarea id="forumNewBody" rows="2" placeholder="Write Markdown / LaTeX or @mention any peer (e.g. @lead @verifier)..."></textarea>
        <div style="display:flex;justify-content:flex-end;gap:6px">
          <button class="active" onclick="submitForumTopic()">Post Topic</button>
        </div>
      </div>`
    : '';

  const topicsHtml = topics.length === 0
    ? `<div class="empty">No Forum topics yet. Agents use <code>forum_post</code> to open threads, reply to peers, and upvote findings — and operators can post above.</div>`
    : topics.map(t => {{
        const tagsHtml = (t.tags || []).map(tag => `<span class="lref">${{esc(tag)}}</span>`).join(' ');
        const postsHtml = (t.posts || []).map(p => {{
          const isReply = Number(p.post_number || 1) > 1;
          const likes = Array.isArray(p.likes) ? p.likes : [];
          const replyLbl = p.reply_to_username ? ` → <em>@${{esc(p.reply_to_username)}}</em>` : '';
          return `
            <div class="forum-post${{isReply ? ' reply' : ''}}">
              <div class="forum-post-head">
                <span><strong>@${{esc(p.username || 'peer')}}</strong>${{replyLbl}} · #${{esc(p.post_number || 1)}} · ${{shortTs(p.created_at)}}</span>
                ${{canPost
                  ? `<button onclick="likeForumPost(${{Number(p.id)}})" style="padding:1px 7px;font-size:11px">♥ ${{likes.length}}</button>`
                  : `<span style="color:#f472b6">♥ ${{likes.length}}</span>`}}
              </div>
              ${{renderMarkdown(p.raw || '')}}
            </div>
          `;
        }}).join('');
        const replyForm = canPost
          ? `<div style="display:flex;gap:6px;margin-top:10px">
              <input id="forumReply_${{Number(t.id)}}" placeholder="Reply to topic #${{Number(t.id)}} (use @peer to notify)..." style="flex:1;background:#0c1220;border:1px solid var(--border);border-radius:6px;color:var(--text);padding:6px 9px;font-size:12px" onkeydown="if(event.key==='Enter'){{event.preventDefault();submitForumReply(${{Number(t.id)}});}}" />
              <button class="active" onclick="submitForumReply(${{Number(t.id)}})">Reply</button>
            </div>`
          : '';
        return `
          <div class="forum-topic">
            <h4>
              <span><span class="lid">#${{esc(t.id)}}</span> ${{esc(t.title || '')}} ${{tagsHtml}}</span>
              <span class="ev-time">by @${{esc(t.created_by || 'peer')}} · ${{(t.posts || []).length}} post${{(t.posts || []).length === 1 ? '' : 's'}}</span>
            </h4>
            ${{postsHtml}}
            ${{replyForm}}
          </div>
        `;
      }}).join('');

  bodyEl.innerHTML = `<div class="forum-wrap">${{dirHtml}}${{composeHtml}}${{topicsHtml}}</div>`;
  typesetAllMath(bodyEl);
}}

async function submitForumTopic() {{
  if (!FORUM_URL) return;
  const titleEl = document.getElementById('forumNewTitle');
  const bodyEl = document.getElementById('forumNewBody');
  const title = (titleEl?.value || '').trim();
  const body = (bodyEl?.value || '').trim();
  if (!body) {{ showLiveToast('Enter a topic message first.', true); return; }}
  try {{
    const res = await fetch(FORUM_URL.replace(/(\\?.*)?$/, '/topics$1'), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ username: 'operator', title: title || body.slice(0, 72), body }}),
    }});
    if (!res.ok) throw new Error(await res.text());
    if (titleEl) titleEl.value = '';
    if (bodyEl) bodyEl.value = '';
    showLiveToast('Posted Forum topic ✓');
    await refreshStateNow(true);
  }} catch (err) {{
    showLiveToast(`Forum post failed: ${{err.message || err}}`, true);
  }}
}}

async function submitForumReply(topicId) {{
  if (!FORUM_URL) return;
  const inp = document.getElementById(`forumReply_${{topicId}}`);
  const body = (inp?.value || '').trim();
  if (!body) return;
  try {{
    const res = await fetch(FORUM_URL.replace(/(\\?.*)?$/, '/topics$1'), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ username: 'operator', topic_id: topicId, body }}),
    }});
    if (!res.ok) throw new Error(await res.text());
    if (inp) inp.value = '';
    showLiveToast(`Replied to Topic #${{topicId}} ✓`);
    await refreshStateNow(true);
  }} catch (err) {{
    showLiveToast(`Reply failed: ${{err.message || err}}`, true);
  }}
}}

async function likeForumPost(postId) {{
  if (!FORUM_URL) return;
  try {{
    const res = await fetch(FORUM_URL.replace(/(\\?.*)?$/, `/posts/${{postId}}/like$1`), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ username: 'operator' }}),
    }});
    if (!res.ok) throw new Error(await res.text());
    await refreshStateNow(true);
  }} catch (err) {{
    showLiveToast(`Like failed: ${{err.message || err}}`, true);
  }}
}}

function renderLiveBar(snap) {{
  const bar = document.getElementById('liveBar');
  if (!bar) return;
  if (!LIVE_MODE || (!CONTROL_URL && !MESSAGE_URL)) {{
    bar.style.display = 'none';
    return;
  }}
  bar.style.display = 'flex';

  const status = String(STATE.status || 'running').toLowerCase();
  const isRunning = status === 'running';
  const isCancelled = status === 'cancelled';
  const lbl = document.getElementById('liveModeLbl');
  const inp = document.getElementById('steerInput');
  const sendBtn = document.getElementById('btnSendSteer');
  const spawnBtn = document.getElementById('btnToggleSpawn');
  const stopBtn = document.getElementById('btnStopSwarm');
  const targetSel = document.getElementById('steerTarget');
  const agentSel = document.getElementById('spawnAgent');

  if (lbl) {{
    lbl.textContent = isRunning ? '● Steer Live' : (isCancelled ? 'Stopped' : 'Next Turn');
    lbl.style.color = isRunning ? '#7dd3fc' : (isCancelled ? '#fca5a5' : '#86efac');
  }}
  if (inp) {{
    inp.disabled = isCancelled;
    inp.placeholder = isRunning
      ? 'Steer @all or a selected peer live...'
      : (isCancelled ? 'Session stopped — start a new swarm from All Swarms' : 'Send follow-up prompt to launch next turn...');
  }}
  if (sendBtn) {{
    sendBtn.disabled = isCancelled;
    sendBtn.textContent = isRunning ? 'Steer' : 'Send Turn';
  }}
  if (spawnBtn) spawnBtn.style.display = (isRunning && CONTROL_URL) ? 'inline-block' : 'none';
  if (stopBtn) stopBtn.style.display = (isRunning && STOP_URL) ? 'inline-block' : 'none';
  if (!isRunning) toggleSpawnDrawer(false);

  // Sync recipient dropdown without clobbering current selection
  if (targetSel) {{
    const roomPeers = [];
    for (const r of Object.values(snap.rooms || {{}})) {{
      for (const name of (r.peerOrder || [])) {{
        if (r.peers[name]?.status !== 'removed' && !roomPeers.includes(name)) roomPeers.push(name);
      }}
    }}
    const opts = isRunning
      ? ['all', ...roomPeers.filter(p => p !== 'all')]
      : ['lead', ...roomPeers.filter(p => p !== 'lead')];
    const sig = `${{isRunning ? 'R' : 'I'}}:${{opts.join(',')}}`;
    if (sig !== LAST_TARGET_SIG) {{
      const prev = targetSel.value;
      targetSel.innerHTML = opts.map(o => `<option value="${{esc(o)}}">${{o === 'all' ? '@all (broadcast)' : '@' + esc(o)}}</option>`).join('');
      if (prev && opts.includes(prev)) targetSel.value = prev;
      LAST_TARGET_SIG = sig;
    }}
  }}

  // Sync agent dropdown in Spawn drawer
  if (agentSel) {{
    const av = STATE.available_agents || [];
    const sig = av.map(a => a.key).join(',');
    if (sig !== LAST_AGENT_SIG) {{
      agentSel.innerHTML = av.length > 0
        ? av.map(a => `<option value="${{esc(a.key)}}">${{esc(a.key)}} (${{esc(shortModel(a.model))}})</option>`).join('')
        : `<option value="">default agent</option>`;
      LAST_AGENT_SIG = sig;
    }}
  }}
}}

function toggleSpawnDrawer(force) {{
  const d = document.getElementById('spawnDrawer');
  if (!d) return;
  const open = force !== undefined ? Boolean(force) : !d.classList.contains('open');
  d.classList.toggle('open', open);
  if (open) {{
    const nameEl = document.getElementById('spawnName');
    if (nameEl) nameEl.focus();
  }}
}}

function focusSteerPeer(name) {{
  const sel = document.getElementById('steerTarget');
  const inp = document.getElementById('steerInput');
  if (sel && name) {{
    if (!Array.from(sel.options).some(o => o.value === name)) {{
      const opt = document.createElement('option');
      opt.value = name;
      opt.textContent = '@' + name;
      sel.appendChild(opt);
    }}
    sel.value = name;
  }}
  if (inp) {{
    inp.focus();
    inp.scrollIntoView({{ block: 'nearest' }});
  }}
}}

async function sendLiveMessage() {{
  const inp = document.getElementById('steerInput');
  const sel = document.getElementById('steerTarget');
  const btn = document.getElementById('btnSendSteer');
  const body = (inp?.value || '').trim();
  const target = sel?.value || 'lead';
  if (!body) return;
  const isRunning = String(STATE.status || '').toLowerCase() === 'running';
  if (btn) btn.disabled = true;
  try {{
    if (isRunning && CONTROL_URL) {{
      const res = await fetch(CONTROL_URL, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ op: 'steer', target, body }}),
      }});
      if (!res.ok) throw new Error(await res.text());
      inp.value = '';
      showLiveToast(`Steered @${{target}} live ✓`);
    }} else if (MESSAGE_URL) {{
      const res = await fetch(MESSAGE_URL, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ message: body, target: target === 'all' ? 'lead' : target }}),
      }});
      if (!res.ok) throw new Error(await res.text());
      const out = await res.json();
      inp.value = '';
      showLiveToast(out.action === 'new_turn' ? 'Launched next turn on Modal ✓' : `Delivered to @${{target}} ✓`);
    }}
    await refreshStateNow();
  }} catch (err) {{
    showLiveToast(`Send failed: ${{err.message || err}}`, true);
  }} finally {{
    if (btn) btn.disabled = false;
  }}
}}

async function submitSpawnPeer() {{
  if (!CONTROL_URL) return;
  const nameEl = document.getElementById('spawnName');
  const agentEl = document.getElementById('spawnAgent');
  const promptEl = document.getElementById('spawnPrompt');
  const peer = (nameEl?.value || '').trim();
  const agent = (agentEl?.value || '').trim() || null;
  const prompt = (promptEl?.value || '').trim();
  if (!peer || !prompt) {{
    showLiveToast('Provide both a peer slug and an assignment prompt.', true);
    return;
  }}
  try {{
    const res = await fetch(CONTROL_URL, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ op: 'spawn', peer, agent, prompt }}),
    }});
    if (!res.ok) throw new Error(await res.text());
    if (nameEl) nameEl.value = '';
    if (promptEl) promptEl.value = '';
    toggleSpawnDrawer(false);
    showLiveToast(`Spawning @${{peer}} sandbox...`);
    await refreshStateNow();
  }} catch (err) {{
    showLiveToast(`Spawn failed: ${{err.message || err}}`, true);
  }}
}}

async function removeLivePeer(name) {{
  if (!CONTROL_URL || !name) return;
  try {{
    const res = await fetch(CONTROL_URL, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ op: 'remove', peer: name, reason: 'removed by operator from UI' }}),
    }});
    if (!res.ok) throw new Error(await res.text());
    showLiveToast(`Removal queued for @${{name}}`);
    await refreshStateNow();
  }} catch (err) {{
    showLiveToast(`Remove failed: ${{err.message || err}}`, true);
  }}
}}

async function stopLiveSwarm() {{
  if (!STOP_URL) return;
  if (!window.confirm('Stop this live swarm session? Active sandboxes will be cancelled.')) return;
  try {{
    const res = await fetch(STOP_URL, {{ method: 'POST' }});
    if (!res.ok) throw new Error(await res.text());
    showLiveToast('Swarm stop requested');
    await refreshStateNow();
  }} catch (err) {{
    showLiveToast(`Stop failed: ${{err.message || err}}`, true);
  }}
}}

function render(scrollFeed = false, forceForum = false) {{
  const snap = replayAtCursor(STATE.events || []);
  renderHeader(snap);
  const forumPanel = document.getElementById('forumPanel');
  const yamlPanel = document.getElementById('yamlPanel');
  const ledgerPanel = document.getElementById('ledgerPanel');
  const outputsPanel = document.getElementById('outputsPanel');
  if (forumPanel) forumPanel.classList.toggle('open', CURRENT_VIEW === 'forum');
  yamlPanel.classList.toggle('open', CURRENT_VIEW === 'yaml');
  ledgerPanel.classList.toggle('open', CURRENT_VIEW === 'ledger');
  outputsPanel.classList.toggle('open', CURRENT_VIEW === 'outputs');

  if (CURRENT_VIEW === 'forum') {{
    renderForumView(snap, forceForum);
  }} else if (CURRENT_VIEW === 'yaml') {{
    renderYamlView();
  }} else if (CURRENT_VIEW === 'ledger') {{
    renderLedgerView(snap);
  }} else if (CURRENT_VIEW === 'outputs') {{
    renderOutputsView();
  }} else {{
    if (shouldShowSwarm(snap)) renderSwarmGraph(snap);
    else renderDagGraph(snap);
  }}
  renderInspector(snap);
  renderFeed(scrollFeed);
  renderLiveBar(snap);
  typesetAllMath();
}}

document.addEventListener('keydown', (e) => {{
  if (e.key === 'Escape' && READER_STATE) {{ closeReader(); return; }}
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
  if (e.key === 'ArrowRight') {{ e.preventDefault(); stepBy(1); }}
  else if (e.key === 'ArrowLeft') {{ e.preventDefault(); stepBy(-1); }}
  else if (e.key === ' ') {{ e.preventDefault(); togglePlay(); }}
  else if (CURRENT_VIEW === 'graph' && (e.key === '+' || e.key === '=')) {{ e.preventDefault(); zoomBy(1 / 1.25); }}
  else if (CURRENT_VIEW === 'graph' && e.key === '-') {{ e.preventDefault(); zoomBy(1.25); }}
  else if (CURRENT_VIEW === 'graph' && e.key === '0') {{ e.preventDefault(); resetZoom(); }}
}});

initGraphPanZoom();
render(true);

if (LIVE_MODE) {{
  setInterval(async () => {{
    try {{
      const res = await fetch(STATE_URL, {{ cache: 'no-store' }});
      if (!res.ok) return;
      const next = await res.json();
      const prevLen = (STATE.events || []).length;
      const nextLen = (next.events || []).length;
      const prevArtSig = (STATE.artifacts || []).map(a => `${{a.name}}:${{a.size}}`).join(',');
      const nextArtSig = (next.artifacts || []).map(a => `${{a.name}}:${{a.size}}`).join(',');
      const forumSig = (f) => {{
        const ts = (f && f.topics) || [];
        const posts = ts.reduce((a, t) => a + (t.posts || []).length, 0);
        const likes = ts.reduce((a, t) => a + (t.posts || []).reduce((b, p) => b + (p.likes || []).length, 0), 0);
        return `${{((f && f.agents) || []).length}}:${{ts.length}}:${{posts}}:${{likes}}`;
      }};
      const changed = (
        nextLen !== prevLen ||
        next.status !== STATE.status ||
        next.total_cost_usd !== STATE.total_cost_usd ||
        next.workflow_yaml !== STATE.workflow_yaml ||
        (next.ledger || []).length !== (STATE.ledger || []).length ||
        forumSig(next.forum) !== forumSig(STATE.forum) ||
        nextArtSig !== prevArtSig
      );
      if (!changed) return;
      STATE = next;
      const followLatest = PINNED_END || CURSOR === prevLen;
      if (followLatest) {{
        CURSOR = nextLen;
      }}
      if (!SELECTED_ROOM && STATE.rooms && STATE.rooms.length > 0) {{
        SELECTED_ROOM = STATE.rooms[0].room_id;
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
            model_part = f" [{p['model']}]" if p.get("model") else ""
            peers_branch.add(
                f"[bold]{p['name']}[/bold] ({p.get('agent') or p.get('service') or 'peer'}{model_part}) "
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

    if state.get("ledger"):
        ltable = Table(title="Research Ledger")
        ltable.add_column("ID", style="bold")
        ltable.add_column("Kind", style="magenta")
        ltable.add_column("Status")
        ltable.add_column("Author", style="cyan")
        ltable.add_column("Title")
        for entry in state["ledger"]:
            ltable.add_row(
                str(entry.get("id", "")),
                str(entry.get("kind", "")),
                str(entry.get("status", "")),
                str(entry.get("author", "")),
                str(entry.get("title", ""))[:80],
            )
        console.print(ltable)
