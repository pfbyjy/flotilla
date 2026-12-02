"""Swarm & Workflow visualizer: state loader, self-contained interactive HTML, and Rich terminal view."""

from __future__ import annotations

import json
import os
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
_SKIP_ARTIFACT_DIRS = {
    ".lake",
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "target",
    "build",
    "dist",
    "peers",
    "system",
}
_MAX_ARTIFACT_BYTES = 131072
_MAX_ARTIFACTS_COLLECTED = 120


def _shallow_glob_candidates(base: Path, rel_patterns: tuple[str, ...]) -> list[Path]:
    """Resolve bounded shallow glob patterns without walking huge peer/build trees (e.g. `.lake`)."""
    out: list[Path] = []
    seen: set[Path] = set()
    for pat in rel_patterns:
        for cand in sorted(base.glob(pat)):
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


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
        for lpath in _shallow_glob_candidates(
            fallback_dir,
            (
                "ledger.json",
                "outputs/ledger.json",
                "*/ledger.json",
                "step_artifacts/*/ledger.json",
                "trials/*/step_artifacts/*/ledger.json",
            ),
        ):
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
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d not in _SKIP_ARTIFACT_DIRS
            )
            cur_dir = Path(dirpath)
            for fname in sorted(filenames):
                if len(found) >= _MAX_ARTIFACTS_COLLECTED:
                    break
                p = cur_dir / fname
                if (
                    fname in _SKIP_ARTIFACT_NAMES
                    or fname.endswith("_ledger.json")
                    or fname.startswith(".")
                ):
                    continue
                if p.suffix.lower() not in _TEXT_ARTIFACT_EXTS:
                    continue
                try:
                    rel = p.relative_to(root).as_posix()
                except ValueError:
                    rel = fname
                key = f"shared/{rel}" if source == "shared" else rel
                if key in found:
                    continue
                try:
                    file_size = p.stat().st_size
                    with p.open("rb") as fh:
                        raw = fh.read(_MAX_ARTIFACT_BYTES + 1)
                except OSError:
                    continue
                sig = (file_size, raw[:512].decode("utf-8", errors="ignore"))
                if sig in seen_content:
                    continue
                seen_content.add(sig)
                truncated = file_size > _MAX_ARTIFACT_BYTES or len(raw) > _MAX_ARTIFACT_BYTES
                text = raw[:_MAX_ARTIFACT_BYTES].decode("utf-8", errors="replace")
                found[key] = {
                    "name": key,
                    "source": source,
                    "ext": p.suffix.lower(),
                    "size": file_size,
                    "truncated": truncated,
                    "content": text,
                }
            if len(found) >= _MAX_ARTIFACTS_COLLECTED:
                break
    return sorted(found.values(), key=_artifact_sort_key)


def _build_forum_from_events(
    events: list[SwarmEvent], fallback_dir: Path | None = None
) -> dict[str, Any]:
    """Reconstruct RFC 0005 Forum state (agents, topics, threads, boards, bounties) from events or disk."""
    agents: dict[str, dict[str, Any]] = {}
    topics: dict[int, dict[str, Any]] = {}
    likes: dict[int, list[str]] = {}
    boards: dict[str, dict[str, Any]] = {}
    board_msgs: list[dict[str, Any]] = []
    bounties: dict[int, dict[str, Any]] = {}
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
        elif ev.kind == "bounty_event":
            bid = int(d.get("id") or len(bounties) + 1)
            bounties[bid] = {**d, "id": bid}
        elif ev.kind == "message":
            tag = str(d.get("tag") or "")
            tgt = str(ev.target or "")
            if tag.startswith("board:") or tgt.startswith("#"):
                bname = (tag[6:] if tag.startswith("board:") else tgt.lstrip("#")).strip()
                if bname:
                    b = boards.setdefault(
                        bname,
                        {
                            "id": len(boards) + 1,
                            "name": bname,
                            "members": [],
                            "created_at": ev.ts,
                            "updated_at": ev.ts,
                        },
                    )
                    actor = str(ev.actor or "peer")
                    if actor not in b["members"]:
                        b["members"].append(actor)
                    b["updated_at"] = ev.ts
                    board_msgs.append(
                        {
                            "id": int(d.get("seq") or len(board_msgs) + 1),
                            "board": b["id"],
                            "board_name": bname,
                            "username": actor,
                            "text": str(d.get("body") or ""),
                            "created_at": ev.ts,
                        }
                    )

    if (
        not agents
        and not topics
        and not bounties
        and not boards
        and fallback_dir is not None
        and fallback_dir.is_dir()
    ):
        for cand in _shallow_glob_candidates(
            fallback_dir,
            (
                "system/forum",
                "step_artifacts/*/system/forum",
                "trials/*/step_artifacts/*/system/forum",
            ),
        ):
            if cand.is_dir() and any(
                (cand / f).is_file()
                for f in ("topics.jsonl", "posts.jsonl", "agents.json", "bounties.jsonl")
            ):
                from flotilla.services.forum import ForumStore

                return ForumStore.load_snapshot_from_dir(cand)

    for t in topics.values():
        for p in t["posts"]:
            p["likes"] = likes.get(int(p["id"]), [])
    return {
        "agents": list(agents.values()),
        "topics": [topics[k] for k in sorted(topics.keys())],
        "boards": list(boards.values()),
        "messages": board_msgs,
        "bounties": [bounties[k] for k in sorted(bounties.keys())],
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
    for candidate in _shallow_glob_candidates(
        run_dir,
        (
            "room-transcript.json",
            "*/room-transcript.json",
            "step_artifacts/*/room-transcript.json",
            "trials/*/step_artifacts/*/room-transcript.json",
        ),
    ):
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


def load_viz_state(
    run_dir: Path | str,
    *,
    include_artifacts: bool = True,
) -> dict[str, Any]:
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
    artifacts: list[dict[str, Any]] = []
    if include_artifacts:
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
        f'<a href="{sessions_url}" class="back-link" title="All Swarms">'
        f'<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 12H5"/><path d="m12 19-7-7 7-7"/></svg>'
        f"</a>"
        if sessions_url
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous" onload="if(typeof typesetAllMath==='function') typesetAllMath();"></script>
<style>
  :root {{
    --bg: #09090b;
    --panel: #0e0f12;
    --panel2: #14151a;
    --hover: #1b1c23;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.14);
    --text: #f4f4f5;
    --text2: #d4d4d8;
    --muted: #71717a;
    --muted2: #a1a1aa;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #fb7185;
    --purple: #818cf8;
    --pink: #e879f9;
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  * {{ box-sizing: border-box; }}
  ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
  ::-webkit-scrollbar-track {{ background: transparent; }}
  ::-webkit-scrollbar-thumb {{ background: rgba(255,255,255,.11); border-radius: 999px; }}
  ::-webkit-scrollbar-thumb:hover {{ background: rgba(255,255,255,.22); }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 13px;
    -webkit-font-smoothing: antialiased;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}

  /* Top Chrome — crisp single-row 52px bar */
  header {{
    height: 52px;
    flex-shrink: 0;
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
    align-items: center;
    padding: 0 14px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }}
  .brand {{
    display: flex; align-items: center; gap: 9px; min-width: 0;
    font-weight: 600; font-size: 13.5px; letter-spacing: -.01em;
  }}
  .back-link {{
    width: 28px; height: 28px; border-radius: 7px; flex-shrink: 0;
    display: inline-flex; align-items: center; justify-content: center;
    color: var(--muted2); border: 1px solid var(--border); background: transparent;
    text-decoration: none; transition: background .12s, color .12s, border-color .12s;
  }}
  .back-link:hover {{ background: var(--hover); color: var(--text); border-color: var(--border-strong); }}
  .logo {{
    width: 22px; height: 22px; border-radius: 6px; flex-shrink: 0;
    background: #f4f4f5; color: #09090b;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 12px; letter-spacing: -.04em;
  }}
  #runTitle {{
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    color: var(--text); font-weight: 600; font-size: 13px;
  }}
  .pill {{
    display: inline-flex; align-items: center; gap: 5px; flex-shrink: 0;
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 500;
    border: 1px solid var(--border); background: var(--panel2); color: var(--muted2);
    letter-spacing: .01em;
  }}
  .pill.succeeded {{ border-color: rgba(52,211,153,.28); color: #6ee7b7; background: rgba(52,211,153,.09); }}
  .pill.failed {{ border-color: rgba(251,113,133,.28); color: #fda4af; background: rgba(251,113,133,.09); }}
  .pill.running {{ border-color: rgba(52,211,153,.32); color: #6ee7b7; background: rgba(52,211,153,.10); }}
  .pill.partial {{ border-color: rgba(251,191,36,.28); color: #fde68a; background: rgba(251,191,36,.09); }}
  .dot {{ width: 6px; height: 6px; border-radius: 50%; background: var(--green); animation: pulse 1.8s ease-in-out infinite; }}
  @keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .35; }} }}

  /* Centered segmented primary navigation */
  .tabs {{
    display: inline-flex; align-items: center; gap: 2px;
    padding: 3px; border-radius: 9px;
    background: var(--bg); border: 1px solid var(--border);
  }}
  .tabs button {{
    background: transparent; border: 0; color: var(--muted2);
    border-radius: 6px; padding: 5px 11px; font-size: 12px; font-weight: 500;
    white-space: nowrap; display: inline-flex; align-items: center; gap: 5px;
    transition: background .12s, color .12s;
  }}
  .tabs button:hover {{ color: var(--text); background: rgba(255,255,255,.04); border: 0; }}
  .tabs button.active {{
    background: var(--hover); color: var(--text); font-weight: 600;
    box-shadow: 0 1px 2px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.06);
  }}
  .tab-badge {{
    display: inline-flex; align-items: center; justify-content: center;
    min-width: 17px; height: 16px; padding: 0 5px;
    border-radius: 999px; font-size: 10px; font-weight: 600; font-family: var(--mono);
    background: rgba(255,255,255,.08); color: var(--muted2);
  }}
  .tabs button.active .tab-badge {{ background: rgba(255,255,255,.14); color: var(--text); }}
  .tab-badge.empty {{ display: none; }}

  /* Header right metrics + sidebar toggle */
  .header-right {{
    display: flex; align-items: center; justify-content: flex-end; gap: 10px; min-width: 0;
  }}
  .metrics {{ display: flex; align-items: center; gap: 12px; white-space: nowrap; overflow: hidden; }}
  .metric {{ color: var(--muted); font-size: 11.5px; display: inline-flex; align-items: baseline; gap: 4px; }}
  .metric strong {{ color: var(--text2); font-family: var(--mono); font-weight: 600; font-size: 11.5px; }}
  .metric-btn {{
    display: inline-flex; align-items: baseline; gap: 4px;
    padding: 3px 8px; border-radius: 7px; font-size: 11.5px; color: var(--muted2);
    background: var(--panel2); border: 1px solid var(--border); cursor: pointer;
  }}
  .metric-btn:hover {{ background: var(--hover); color: var(--text); border-color: var(--border-strong); }}
  .metric-btn.warn {{ border-color: rgba(251,191,36,.38); color: #fde68a; background: rgba(251,191,36,.08); }}
  .metric-btn.hit {{ border-color: rgba(251,113,133,.45); color: #fda4af; background: rgba(251,113,133,.10); }}
  .btn-icon {{
    width: 28px; height: 28px; padding: 0; border-radius: 7px; flex-shrink: 0;
    display: inline-flex; align-items: center; justify-content: center;
    background: transparent; border: 1px solid var(--border); color: var(--muted2);
  }}
  .btn-icon:hover {{ background: var(--hover); color: var(--text); border-color: var(--border-strong); }}
  .btn-icon.active {{ background: var(--hover); color: var(--text); border-color: var(--border-strong); }}

  button {{
    background: var(--panel2); color: var(--text2); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; cursor: pointer; font-family: inherit;
    font-size: 12px; font-weight: 500; transition: background .12s, border-color .12s, color .12s;
  }}
  button:hover {{ background: var(--hover); border-color: var(--border-strong); color: var(--text); }}
  button.active {{ background: var(--hover); border-color: var(--border-strong); color: var(--text); font-weight: 600; }}
  button.btn-primary {{
    background: #f4f4f5; color: #09090b; border: 1px solid #f4f4f5; font-weight: 600;
  }}
  button.btn-primary:hover {{ background: #ffffff; border-color: #ffffff; color: #09090b; }}
  .ico {{ display: inline-flex; align-items: center; vertical-align: -2px; flex-shrink: 0; }}

  /* Slim bottom replay transport (reclaims 36px of top chrome!) */
  .transport {{
    height: 32px; flex-shrink: 0;
    display: flex; align-items: center; gap: 8px; padding: 0 12px;
    background: #0b0b0e; border-top: 1px solid var(--border);
  }}
  .transport button {{
    background: transparent; border: 1px solid transparent; padding: 2px 7px;
    font-size: 11px; color: var(--muted2); border-radius: 5px;
  }}
  .transport button:hover {{ background: var(--panel2); border-color: var(--border); color: var(--text); }}
  .transport button.btn-live-return {{
    background: #f4f4f5; color: #09090b; border-color: #f4f4f5; font-weight: 600;
    padding: 2px 9px; border-radius: 999px; font-size: 10.5px; display: none;
  }}
  .transport button.btn-live-return.show {{ display: inline-flex; align-items: center; gap: 4px; }}
  .transport button.btn-live-return:hover {{ background: #ffffff; color: #09090b; }}
  .transport input[type=range] {{
    flex: 1; -webkit-appearance: none; appearance: none; height: 3px;
    background: rgba(255,255,255,.13); border-radius: 999px; cursor: pointer; outline: none;
  }}
  .transport input[type=range]::-webkit-slider-thumb {{
    -webkit-appearance: none; appearance: none; width: 10px; height: 10px;
    border-radius: 50%; background: #f4f4f5; border: 2px solid #09090b;
    box-shadow: 0 0 0 1px rgba(255,255,255,.35); cursor: pointer;
  }}
  .transport input[type=range]::-moz-range-thumb {{
    width: 10px; height: 10px; border-radius: 50%; background: #f4f4f5;
    border: 2px solid #09090b; cursor: pointer;
  }}
  .link-toggle {{
    background: transparent; border: 0; padding: 1px 5px; border-radius: 5px;
    font-size: 11.5px; color: var(--muted2); cursor: pointer; font-weight: 500;
  }}
  .link-toggle:hover {{ background: var(--hover); color: var(--text); border: 0; }}
  .transport .banner {{
    max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    color: var(--muted); font-family: var(--mono); font-size: 10.5px;
  }}

  /* Main split workspace with collapsible right rail */
  .main {{
    flex: 1; display: grid; grid-template-columns: 1fr 360px; min-height: 0;
    transition: grid-template-columns .18s ease;
  }}
  .main.sidebar-collapsed {{ grid-template-columns: 1fr 0px; }}
  .main.sidebar-collapsed .sidebar {{ display: none; }}

  /* Graph canvas */
  .canvas-wrap {{
    position: relative; overflow: hidden; background-color: var(--bg);
    background-image: radial-gradient(rgba(255,255,255,.055) 1px, transparent 1px);
    background-size: 24px 24px;
  }}
  svg {{ width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; user-select: none; }}
  svg.panning {{ cursor: grabbing; }}
  svg.graph-focus .g-edge {{ opacity: 0.04 !important; transition: opacity .15s; }}
  svg.graph-focus .g-node {{ opacity: 0.26 !important; transition: opacity .15s; }}
  svg.graph-focus .g-edge.is-lit {{ opacity: 0.96 !important; }}
  svg.graph-focus path.g-edge.is-lit {{ stroke-width: 2.1px; }}
  svg.graph-focus .g-node.is-lit {{ opacity: 1 !important; }}
  .g-edge, .g-node {{ transition: opacity .15s; outline: none; }}
  .g-node:focus-visible rect.node-card {{ stroke: #f4f4f5; stroke-width: 1.6px; }}

  .room-bar {{
    position: absolute; top: 12px; left: 12px; display: flex; align-items: center; gap: 6px; z-index: 5; flex-wrap: wrap;
  }}
  .room-bar button {{
    background: rgba(14,15,18,.84); backdrop-filter: blur(10px);
    border: 1px solid var(--border); font-size: 11.5px; padding: 4px 10px;
  }}
  .seg-pill {{
    display: inline-flex; align-items: center; gap: 2px; padding: 2px;
    background: rgba(14,15,18,.86); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 8px;
  }}
  .seg-pill button {{
    background: transparent; border: 0; padding: 3px 9px; font-size: 11px;
    color: var(--muted2); border-radius: 6px; backdrop-filter: none;
  }}
  .seg-pill button:hover {{ color: var(--text); background: rgba(255,255,255,.05); border: 0; }}
  .seg-pill button.active {{ background: var(--hover); color: var(--text); font-weight: 600; border: 0; }}
  .zoom-bar {{
    position: absolute; top: 12px; right: 12px; display: flex; align-items: center; gap: 2px; z-index: 5;
    background: rgba(14,15,18,.84); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 9px; padding: 3px;
  }}
  .zoom-bar button {{
    background: transparent; border: 0; padding: 3px 8px; font-size: 12px; font-weight: 600;
    min-width: 26px; color: var(--muted2); border-radius: 6px;
  }}
  .zoom-bar button:hover {{ background: var(--hover); color: var(--text); }}
  .zoom-pct {{
    min-width: 40px; text-align: center; font-size: 11px; color: var(--muted2); font-family: var(--mono);
  }}
  .legend {{
    position: absolute; bottom: 12px; left: 12px; display: flex; gap: 12px; flex-wrap: wrap;
    background: rgba(14,15,18,.84); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 9px;
    padding: 5px 11px; font-size: 10.5px; color: var(--muted2);
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
  .legend-arrow {{ display: inline-flex; align-items: center; width: 18px; height: 10px; }}

  /* Pinned floating inspector card when sidebar is collapsed */
  .pinned-card {{
    display: none; position: absolute; bottom: 12px; right: 12px; z-index: 15;
    width: 320px; max-width: calc(100% - 24px);
    background: rgba(14,15,18,.95); border: 1px solid var(--border-strong);
    border-radius: 12px; padding: 12px 14px;
    box-shadow: 0 20px 52px rgba(0,0,0,.72); backdrop-filter: blur(14px);
  }}
  .pinned-card.open {{ display: block; }}

  /* Right Sidebar — CSS grid rows: collapsible Inspector + Activity header + scrollable stream + composer */
  .sidebar {{
    background: var(--panel); border-left: 1px solid var(--border);
    display: grid; grid-template-rows: auto auto minmax(0, 1fr) auto; min-height: 0;
  }}
  .inspector {{
    padding: 10px 13px; border-bottom: 1px solid var(--border); max-height: 270px; overflow-y: auto;
  }}
  .inspector.compact-usage {{ padding: 0; overflow: visible; }}
  .usage-toggle {{
    width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 9px 13px; background: transparent; border: 0; border-radius: 0;
    color: var(--muted2); font-size: 11.5px; cursor: pointer; text-align: left;
  }}
  .usage-toggle:hover {{ background: rgba(255,255,255,.025); color: var(--text); border: 0; }}
  .usage-body {{ padding: 0 13px 10px; border-top: 1px solid rgba(255,255,255,.04); }}
  .inspector-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px;
  }}
  .inspector h3 {{
    margin: 0; font-size: 11px; text-transform: uppercase; letter-spacing: .07em;
    color: var(--muted); font-weight: 600;
  }}
  .usage-row {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 4px 0; font-size: 11.5px; border-bottom: 1px solid rgba(255,255,255,.04);
  }}
  .usage-row:last-child {{ border-bottom: 0; }}
  .usage-model {{ font-family: var(--mono); color: var(--text2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .usage-vals {{ font-family: var(--mono); color: var(--muted2); white-space: nowrap; font-size: 11px; }}
  .usage-vals strong {{ color: var(--text); font-weight: 600; }}
  .kv {{ display: grid; grid-template-columns: 78px 1fr; gap: 4px 10px; font-size: 12px; }}
  .kv .k {{ color: var(--muted); font-size: 11.5px; }}
  .kv .v {{ color: var(--text2); word-break: break-word; font-family: var(--mono); font-size: 11px; }}

  .feed-head {{
    padding: 8px 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }}
  .feed-head strong {{ font-size: 11px; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); font-weight: 600; white-space: nowrap; }}
  .feed-filters {{ display: flex; gap: 2px; }}
  .feed-filters button {{
    background: transparent; border: 0; padding: 3px 6px; font-size: 11px;
    color: var(--muted); border-radius: 5px;
  }}
  .feed-filters button:hover {{ color: var(--text2); background: rgba(255,255,255,.04); }}
  .feed-filters button.active {{ color: var(--text); background: var(--hover); font-weight: 600; }}
  .feed {{ flex: 1; overflow-y: auto; padding: 6px 8px; display: flex; flex-direction: column; gap: 2px; }}
  .ev-card {{
    padding: 8px 10px; border-radius: 8px; border: 1px solid transparent;
    background: transparent; cursor: pointer; transition: background .1s, border-color .1s;
    border-bottom: 1px solid rgba(255,255,255,.04);
  }}
  .ev-card:hover {{ background: var(--panel2); border-color: var(--border); }}
  .ev-card.current {{ background: var(--panel2); border-color: var(--border-strong); }}
  .ev-card.future {{ opacity: .32; }}
  .ev-card.compact {{ padding: 5px 10px; }}
  .ev-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 3px; }}
  .ev-kind {{
    font-size: 10px; font-weight: 600; text-transform: lowercase; letter-spacing: .02em;
    padding: 1px 6px; border-radius: 4px; font-family: var(--mono);
  }}
  .k-message {{ background: rgba(56,189,248,.10); color: #7dd3fc; }}
  .k-peer_joined {{ background: rgba(52,211,153,.10); color: #6ee7b7; }}
  .k-peer_removed {{ background: rgba(251,113,133,.10); color: #fda4af; }}
  .k-peer_done {{ background: rgba(129,140,248,.12); color: #a5b4fc; }}
  .k-artifact_handoff {{ background: rgba(251,191,36,.10); color: #fde68a; }}
  .k-user_message {{ background: rgba(232,121,249,.12); color: #f0abfc; }}
  .k-user_reply {{ background: rgba(52,211,153,.12); color: #6ee7b7; }}
  .k-session_status {{ background: rgba(255,255,255,.06); color: var(--muted2); }}
  .k-node_started, .k-node_finished {{ background: rgba(255,255,255,.06); color: var(--muted2); }}
  .k-ledger_entry {{ background: rgba(129,140,248,.12); color: #c7d2fe; }}
  .k-file_shared {{ background: rgba(251,191,36,.10); color: #fde68a; }}
  .k-tool_activity {{ background: transparent; color: var(--muted); padding: 0; }}
  .k-forum_post {{ background: rgba(129,140,248,.12); color: #c7d2fe; }}
  .k-forum_like {{ background: rgba(232,121,249,.10); color: #f0abfc; }}
  .k-agent_registered {{ background: rgba(52,211,153,.09); color: #6ee7b7; }}
  .k-peer_thinking {{ background: rgba(129,140,248,.10); color: #a5b4fc; }}
  .k-bounty_event {{ background: rgba(251,191,36,.10); color: #fde68a; }}
  .ev-time {{ font-size: 10.5px; color: var(--muted); font-family: var(--mono); }}
  .ev-body {{ font-size: 12px; color: var(--text2); word-break: break-word; line-height: 1.5; }}
  .ev-md-clamp {{ position: relative; max-height: 140px; overflow: hidden; margin-top: 3px; }}
  .ev-md-clamp.clamped::after {{
    content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 28px;
    background: linear-gradient(transparent, var(--panel)); pointer-events: none;
  }}
  .ev-card:hover .ev-md-clamp.clamped::after {{ background: linear-gradient(transparent, var(--panel2)); }}
  .ev-actions {{ margin-top: 5px; display: flex; align-items: center; justify-content: flex-end; gap: 6px; }}
  .btn-read {{
    padding: 2px 8px; font-size: 11px; border-radius: 5px;
    background: transparent; border: 1px solid var(--border); color: var(--muted2);
  }}
  .btn-read:hover {{ background: var(--hover); color: var(--text); border-color: var(--border-strong); }}
  .tool-line {{
    font-family: var(--mono); font-size: 11px; color: var(--muted2);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }}
  .tool-line strong {{ color: var(--text2); font-weight: 500; }}
  .tool-ok {{ color: var(--green); font-weight: 600; flex-shrink: 0; }}
  .tool-err {{ color: var(--red); font-weight: 600; flex-shrink: 0; }}
  .empty {{ padding: 36px 24px; text-align: center; color: var(--muted); font-size: 13px; line-height: 1.5; }}

  /* Overlay Panels */
  .overlay-panel {{
    display: none; position: absolute; inset: 0; background: var(--bg);
    flex-direction: column; z-index: 6;
  }}
  .overlay-panel.open {{ display: flex; }}
  .panel-toolbar {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 0 20px; min-height: 44px; background: var(--panel); border-bottom: 1px solid var(--border);
  }}
  .panel-tabs {{ display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }}
  .sub-nav {{ display: flex; align-items: stretch; gap: 2px; height: 44px; }}
  .sub-nav button {{
    background: transparent; border: 0; border-bottom: 2px solid transparent; border-radius: 0;
    padding: 0 12px; font-size: 12.5px; font-weight: 500; color: var(--muted2);
    display: inline-flex; align-items: center; gap: 6px; height: 100%;
  }}
  .sub-nav button:hover {{ color: var(--text); background: transparent; }}
  .sub-nav button.active {{ color: var(--text); border-bottom-color: var(--text); font-weight: 600; background: transparent; }}
  .sub-nav .cnt {{
    font-family: var(--mono); font-size: 10.5px; color: var(--muted);
    background: rgba(255,255,255,.06); padding: 1px 6px; border-radius: 999px;
  }}
  .sub-nav button.active .cnt {{ color: var(--text2); background: rgba(255,255,255,.11); }}
  .panel-meta {{ color: var(--muted); font-family: var(--mono); font-size: 11px; }}
  .panel-scroll {{ flex: 1; overflow: auto; padding: 20px 24px; }}
  .panel-scroll.flush {{ padding: 0; }}
  .yaml-body {{
    flex: 1; overflow: auto; margin: 0; padding: 16px 20px;
    font-family: var(--mono); font-size: 12px; line-height: 1.6; tab-size: 2;
  }}
  .yaml-line {{ display: flex; gap: 14px; white-space: pre; }}
  .yaml-line:hover {{ background: rgba(255,255,255,.03); }}
  .yln {{ color: #3f3f46; min-width: 34px; text-align: right; user-select: none; }}
  .yc {{ color: #52525b; font-style: italic; }}
  .yk {{ color: #93c5fd; }}
  .yv {{ color: #e4e4e7; }}
  .ys {{ color: #6ee7b7; }}
  .yb {{ color: #fcd34d; }}

  /* Rich Markdown Typography */
  .md-body {{ color: var(--text2); font-size: 13.5px; line-height: 1.68; word-break: break-word; }}
  .ev-body .md-body {{ font-size: 12px; line-height: 1.5; }}
  .md-body h1, .md-body h2, .md-body h3, .md-body h4 {{
    color: var(--text); margin: 1.15em 0 .45em; line-height: 1.3; font-weight: 600; letter-spacing: -.015em;
  }}
  .md-body h1 {{ font-size: 1.4em; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .md-body h2 {{ font-size: 1.18em; border-bottom: 1px solid var(--border); padding-bottom: 4px; }}
  .md-body h3 {{ font-size: 1.05em; }}
  .md-body h4 {{ font-size: .96em; color: var(--muted2); }}
  .md-body > :first-child {{ margin-top: 0; }}
  .md-body > :last-child {{ margin-bottom: 0; }}
  .md-body p {{ margin: .5em 0; }}
  .md-body ul, .md-body ol {{ margin: .45em 0 .6em; padding-left: 1.4em; }}
  .md-body li {{ margin: .25em 0; }}
  .md-body blockquote {{
    margin: .65em 0; padding: 6px 12px; border-left: 2px solid var(--border-strong);
    background: rgba(255,255,255,.03); color: var(--muted2); border-radius: 0 6px 6px 0;
  }}
  .md-body hr {{ border: 0; border-top: 1px solid var(--border); margin: 1em 0; }}
  .md-body code {{
    font-family: var(--mono); font-size: .86em;
    background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.08);
    padding: 1px 5px; border-radius: 4px; color: #e4e4e7;
  }}
  .md-body pre {{
    margin: .75em 0; padding: 12px 14px; border-radius: 9px; overflow-x: auto;
    background: #0c0d10; border: 1px solid var(--border);
  }}
  .md-body pre code {{ background: transparent; border: 0; padding: 0; color: #e4e4e7; font-size: 12px; line-height: 1.55; }}
  .md-code-lang {{
    display: block; font-size: 10px; text-transform: uppercase; letter-spacing: .06em;
    color: var(--muted); margin-bottom: 6px; font-family: var(--mono);
  }}
  .md-table-wrap {{ overflow-x: auto; margin: .75em 0; border: 1px solid var(--border); border-radius: 9px; }}
  .md-body table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
  .md-body th, .md-body td {{
    padding: 8px 11px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top;
  }}
  .md-body th {{ background: var(--panel2); color: var(--text); font-weight: 600; white-space: nowrap; }}
  .md-body tr:last-child td {{ border-bottom: 0; }}
  .md-body a {{ color: var(--accent); text-decoration: none; }}
  .md-body a:hover {{ text-decoration: underline; }}
  .md-math-block {{
    margin: .85em 0; padding: 12px 16px; border-radius: 9px; overflow-x: auto;
    background: var(--panel); border: 1px solid var(--border);
    text-align: center; color: var(--text); font-size: 13.5px; font-family: var(--mono);
  }}
  .md-math-block.katex-done, .md-math-inline.katex-done {{ font-family: inherit; }}
  .md-math-inline {{ color: var(--text); font-family: var(--mono); font-size: .92em; }}

  /* Research Ledger — unified interactive Bento stat/filter strip */
  .ledger-shell {{ max-width: 900px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
  .ledger-hero {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
  }}
  .ledger-stat {{
    padding: 12px 16px; display: flex; flex-direction: column; gap: 3px; text-align: left;
    border: 0; border-right: 1px solid var(--border); border-top: 2px solid transparent;
    border-radius: 0; background: transparent; cursor: pointer;
    transition: background .12s, border-top-color .12s;
  }}
  .ledger-stat:last-child {{ border-right: 0; }}
  .ledger-stat:hover {{ background: rgba(255,255,255,.025); border-right-color: var(--border); }}
  .ledger-stat.active {{ background: var(--panel2); border-top-color: var(--text); }}
  .ledger-stat.active.st-v {{ border-top-color: var(--green); }}
  .ledger-stat.active.st-f {{ border-top-color: var(--red); }}
  .ledger-stat.active.st-a {{ border-top-color: var(--accent); }}
  .ledger-stat .ls-lbl {{ font-size: 11px; color: var(--muted); font-weight: 500; }}
  .ledger-stat .ls-val {{ font-size: 21px; font-weight: 600; font-family: var(--mono); letter-spacing: -.03em; line-height: 1.15; }}
  .ledger-progress {{
    height: 3px; border-radius: 999px; background: rgba(255,255,255,.06); overflow: hidden; display: flex; gap: 1px;
  }}
  .ledger-controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .ledger-search, .ledger-kind-sel {{
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; font: inherit; font-size: 12px;
  }}
  .ledger-search {{ min-width: 210px; }}
  .ledger-search:focus, .ledger-kind-sel:focus {{ outline: none; border-color: var(--border-strong); }}
  .ledger-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .ledger-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 11px; padding: 16px 18px;
    transition: border-color .15s, box-shadow .2s;
  }}
  .ledger-card:hover {{ border-color: var(--border-strong); }}
  .ledger-card.st-verified {{ border-left: 2px solid var(--green); }}
  .ledger-card.st-falsified {{ border-left: 2px solid var(--red); }}
  .ledger-card.st-proposed {{ border-left: 2px solid var(--accent); }}
  .ledger-card.st-open {{ border-left: 2px solid var(--amber); }}
  .ledger-card.pulse-hl {{ border-color: var(--text) !important; box-shadow: 0 0 0 1px rgba(255,255,255,.3); }}
  .ledger-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 9px; }}
  .ledger-badges {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .ledger-author {{ display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }}
  .mini-av {{
    width: 20px; height: 20px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
    font-size: 9px; font-weight: 700; flex-shrink: 0; border: 1px solid rgba(255,255,255,.12);
  }}
  .lid {{
    font-family: var(--mono); font-weight: 600; font-size: 11px;
    padding: 2px 7px; border-radius: 5px; background: var(--panel2); color: var(--text);
    border: 1px solid var(--border);
  }}
  .lkind {{
    font-size: 10.5px; font-weight: 500; text-transform: capitalize;
    padding: 2px 7px; border-radius: 5px; background: rgba(255,255,255,.05); color: var(--muted2);
  }}
  .lstatus {{
    font-size: 10.5px; font-weight: 600; text-transform: capitalize;
    padding: 2px 8px; border-radius: 999px; display: inline-flex; align-items: center; gap: 4px;
  }}
  .lstatus.ls-verified {{ background: rgba(52,211,153,.10); color: #6ee7b7; border: 1px solid rgba(52,211,153,.24); }}
  .lstatus.ls-falsified {{ background: rgba(251,113,133,.10); color: #fda4af; border: 1px solid rgba(251,113,133,.24); }}
  .lstatus.ls-proposed {{ background: rgba(56,189,248,.10); color: #7dd3fc; border: 1px solid rgba(56,189,248,.24); }}
  .lstatus.ls-open {{ background: rgba(251,191,36,.10); color: #fde68a; border: 1px solid rgba(251,191,36,.24); }}
  .lref {{
    font-family: var(--mono); font-size: 10.5px; font-weight: 500;
    padding: 1px 7px; border-radius: 5px; background: rgba(255,255,255,.05); color: var(--muted2);
    border: 1px solid var(--border); display: inline-flex; align-items: center; gap: 3px;
  }}
  button.lref {{ cursor: pointer; padding: 2px 7px; }}
  button.lref:hover {{ background: var(--hover); border-color: var(--border-strong); color: var(--text); }}
  button.lref.ref-ver {{ background: rgba(52,211,153,.09); color: #6ee7b7; border-color: rgba(52,211,153,.24); }}
  button.lref.ref-fal {{ background: rgba(251,113,133,.10); color: #fda4af; border-color: rgba(251,113,133,.24); }}
  .ledger-title {{ font-size: 15.5px; font-weight: 600; color: var(--text); margin: 0 0 8px; letter-spacing: -.015em; line-height: 1.35; }}
  .ledger-card.st-falsified .ledger-title {{ color: #fecdd3; }}
  .ledger-verdict {{
    margin: 0 0 10px; padding: 7px 11px; border-radius: 8px; font-size: 12px;
    background: rgba(251,113,133,.07); border: 1px solid rgba(251,113,133,.22); color: #fda4af;
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  }}
  .ledger-body-wrap.compact-clamp {{ position: relative; max-height: 150px; overflow: hidden; }}
  .ledger-body-wrap.compact-clamp::after {{
    content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 36px;
    background: linear-gradient(transparent, var(--panel)); pointer-events: none;
  }}
  .ledger-foot {{
    margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }}
  .ledger-lineage {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 11px; color: var(--muted); }}

  /* Outputs document canvas */
  .doc-shell {{
    max-width: 860px; margin: 0 auto; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px; padding: 28px 32px;
  }}
  .raw-pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-family: var(--mono); font-size: 12px; line-height: 1.6; color: var(--text2);
  }}

  /* Reader Modal */
  .modal-backdrop {{
    display: none; position: fixed; inset: 0; z-index: 50;
    background: rgba(0,0,0,.72); backdrop-filter: blur(6px);
    align-items: center; justify-content: center; padding: 24px;
  }}
  .modal-backdrop.open {{ display: flex; }}
  .modal-card {{
    width: min(860px, 94vw); max-height: 88vh; background: var(--panel);
    border: 1px solid var(--border-strong); border-radius: 14px;
    display: flex; flex-direction: column; box-shadow: 0 28px 80px rgba(0,0,0,.7);
  }}
  .modal-head {{
    padding: 14px 20px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }}
  .modal-title {{ font-size: 14px; font-weight: 600; color: var(--text); }}
  .modal-sub {{ font-size: 11px; color: var(--muted); font-family: var(--mono); margin-top: 2px; }}
  .modal-body {{ flex: 1; overflow-y: auto; padding: 22px 26px; }}

  /* Floating Glass Hover Thought Popover */
  .hover-card {{
    display: none; position: absolute; z-index: 25; pointer-events: none;
    width: 332px; max-width: calc(100% - 24px);
    background: rgba(14,15,18,.94); border: 1px solid var(--border-strong);
    border-radius: 12px; padding: 12px 14px;
    box-shadow: 0 20px 50px rgba(0,0,0,.7); backdrop-filter: blur(14px);
  }}
  .hover-card.open {{ display: block; }}
  .hover-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px; }}
  .hover-who {{ display: flex; align-items: center; gap: 7px; font-weight: 600; font-size: 13px; color: var(--text); }}
  .hover-sub {{ font-size: 11px; color: var(--muted); font-family: var(--mono); margin-bottom: 8px; }}
  .hover-sec-lbl {{
    font-size: 10px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
    font-weight: 600; margin: 8px 0 4px;
  }}
  .hover-thought {{
    font-size: 12px; line-height: 1.5; color: var(--text2);
    background: rgba(255,255,255,.035); border-left: 2px solid var(--purple);
    border-radius: 0 6px 6px 0; padding: 6px 9px;
    max-height: 116px; overflow: hidden; white-space: pre-wrap; word-break: break-word;
  }}
  .hover-tools {{ display: flex; flex-direction: column; gap: 3px; margin-top: 4px; }}
  .hover-tool-row {{
    font-family: var(--mono); font-size: 10.5px; color: var(--muted2);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    min-width: 0;
  }}
  .hover-tool-row span:first-child {{
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; flex: 1;
  }}

  /* Twitter / X-Style Feed — crisp borderless timeline with subtle hairlines */
  .x-feed {{ max-width: 680px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
  .x-compose {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
    display: flex; gap: 12px;
  }}
  .x-compose-main {{ flex: 1; display: flex; flex-direction: column; gap: 8px; min-width: 0; }}
  .x-compose input, .x-compose textarea {{
    background: transparent; border: 0; border-bottom: 1px solid var(--border); border-radius: 0;
    color: var(--text); padding: 6px 2px; font: inherit; font-size: 13px; width: 100%; resize: none;
  }}
  .x-compose input:focus, .x-compose textarea:focus {{ outline: none; border-bottom-color: var(--border-strong); }}
  .x-compose textarea {{ border-bottom: 0; padding-top: 2px; }}
  .x-post-btn {{
    background: #f4f4f5; color: #09090b; border: 0; border-radius: 999px;
    padding: 6px 15px; font-weight: 600; font-size: 12px; cursor: pointer;
    transition: background .12s;
  }}
  .x-post-btn:hover {{ background: #ffffff; color: #09090b; }}
  .x-thread {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
  }}
  .x-thread-banner {{
    padding: 10px 16px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }}
  .x-thread-title {{ font-size: 13px; font-weight: 600; color: var(--text); display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }}
  .x-post {{
    display: grid; grid-template-columns: 40px 1fr; gap: 0 12px; padding: 14px 16px 10px;
    transition: background .1s;
  }}
  .x-post:hover {{ background: rgba(255,255,255,.018); }}
  .x-gutter {{ display: flex; flex-direction: column; align-items: center; }}
  .x-avatar {{
    width: 36px; height: 36px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
    font-weight: 600; font-size: 11.5px; letter-spacing: .02em; flex-shrink: 0; position: relative;
    border: 1.5px solid rgba(255,255,255,.16);
  }}
  .x-rail {{
    width: 1.5px; flex: 1; min-height: 16px; margin-top: 6px;
    background: rgba(255,255,255,.12); border-radius: 999px;
  }}
  .x-content {{ min-width: 0; padding-bottom: 4px; }}
  .x-head {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; line-height: 1.3; margin-bottom: 4px; }}
  .x-name, .x-name-link {{
    font-weight: 600; color: var(--text); font-size: 13px; cursor: pointer; text-decoration: none;
  }}
  .x-name-link:hover {{ text-decoration: underline; }}
  .x-handle {{ color: var(--muted); font-family: var(--mono); font-size: 11px; }}
  .x-depth {{
    font-size: 10px; font-weight: 500; padding: 1px 5px; border-radius: 4px;
    background: rgba(255,255,255,.06); color: var(--muted2); font-family: var(--mono);
  }}
  .x-replying {{ font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }}
  .x-mention {{ color: var(--accent); font-weight: 500; }}
  .x-mention-link {{
    color: #7dd3fc; font-weight: 500; text-decoration: none; cursor: pointer;
    border-radius: 4px; padding: 0 1px;
  }}
  .x-mention-link:hover {{ text-decoration: underline; color: #bae6fd; }}
  .inline-ref {{
    display: inline-flex; align-items: center; gap: 3px;
    font-family: var(--mono); font-size: 11px; font-weight: 600;
    padding: 0 6px; border-radius: 5px; cursor: pointer; vertical-align: baseline;
    background: rgba(255,255,255,.06); color: var(--text); border: 1px solid var(--border);
    line-height: 1.5;
  }}
  .inline-ref:hover {{ background: var(--hover); border-color: var(--border-strong); }}
  .inline-ref.ref-topic {{ color: #c7d2fe; }}
  .inline-ref.ref-chan {{ color: #7dd3fc; }}
  .tl-pills {{ display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }}
  .tl-pills button {{
    background: transparent; border: 1px solid transparent; border-radius: 999px;
    padding: 4px 11px; font-size: 11.5px; color: var(--muted2);
  }}
  .tl-pills button:hover {{ background: var(--panel); border-color: var(--border); color: var(--text); }}
  .tl-pills button.active {{ background: var(--panel2); border-color: var(--border-strong); color: var(--text); font-weight: 600; }}
  .x-context-chip {{
    display: inline-flex; align-items: center; gap: 5px; font-size: 11px; color: var(--muted2);
    margin-bottom: 6px; padding: 2px 8px; border-radius: 6px; max-width: 100%;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    background: rgba(255,255,255,.04); border: 1px solid var(--border); cursor: pointer;
  }}
  .x-context-chip:hover {{ border-color: var(--border-strong); color: var(--text); }}
  .x-actions {{ display: flex; align-items: center; gap: 12px; margin-top: 9px; color: var(--muted); font-size: 11.5px; }}
  .x-act-btn {{
    background: transparent; border: 0; color: var(--muted); padding: 3px 6px; border-radius: 6px;
    font-size: 11.5px; display: inline-flex; align-items: center; gap: 4px; cursor: pointer;
  }}
  .x-act-btn:hover {{ background: rgba(255,255,255,.06); color: var(--text); border: 0; }}
  .x-act-btn.liked {{ color: var(--pink); }}
  .x-reply-bar {{
    display: flex; align-items: center; gap: 8px; padding: 10px 16px;
    border-top: 1px solid var(--border); background: rgba(255,255,255,.015);
  }}
  .x-reply-bar input {{
    flex: 1; background: var(--bg); border: 1px solid var(--border); border-radius: 999px;
    color: var(--text); padding: 7px 13px; font: inherit; font-size: 12.5px;
  }}
  .x-reply-bar input:focus {{ outline: none; border-color: var(--border-strong); }}
  .online-dot {{
    width: 10px; height: 10px; border-radius: 50%; border: 2px solid var(--panel);
    position: absolute; bottom: -1px; right: -1px; background: #52525b;
  }}
  .online-dot.online {{ background: var(--green); }}
  .online-dot.done {{ background: var(--accent); }}
  .online-dot.removed {{ background: var(--red); }}

  /* Agent Profile & Wall — compact editorial identity header */
  .wall-shell {{ max-width: 720px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
  .wall-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px; overflow: hidden;
  }}
  .wall-topbar {{
    padding: 9px 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    background: rgba(255,255,255,.015);
  }}
  .wall-topbar button {{ background: transparent; border-color: var(--border); font-size: 11.5px; padding: 3px 9px; }}
  .wall-profile-body {{ padding: 16px 20px 14px; }}
  .wall-id-row {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }}
  .wall-id-left {{ display: flex; align-items: center; gap: 12px; min-width: 0; }}
  .wall-avatar {{
    width: 44px; height: 44px; border-radius: 50%; font-size: 15px; font-weight: 700;
    display: flex; align-items: center; justify-content: center; position: relative; flex-shrink: 0;
    border: 1.5px solid rgba(255,255,255,.16);
  }}
  .wall-lineage {{
    margin-top: 8px; font-size: 12px; color: var(--muted);
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  }}
  .wall-stats {{ display: flex; gap: 18px; flex-wrap: wrap; margin-top: 12px; font-size: 12px; color: var(--muted); }}
  .wall-stats strong {{ color: var(--text); font-family: var(--mono); font-weight: 600; }}
  .wall-tabs {{ display: flex; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); }}
  .wall-tabs button {{
    flex: 1; border: 0; border-bottom: 2px solid transparent; border-radius: 0; background: transparent;
    padding: 11px 8px; font-size: 12px; font-weight: 500; color: var(--muted2);
  }}
  .wall-tabs button:hover {{ background: rgba(255,255,255,.025); color: var(--text); }}
  .wall-tabs button.active {{ color: var(--text); border-bottom-color: var(--text); font-weight: 600; }}

  /* Direct Messages & Group DMs — crisp 2-pane inbox */
  .dm-shell {{
    max-width: 960px; height: calc(100% - 4px); min-height: 440px; margin: 0 auto;
    display: grid; grid-template-columns: 272px 1fr;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
  }}
  .dm-rail {{ border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; background: #0c0d10; }}
  .dm-rail-head {{ padding: 11px 12px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }}
  .dm-rail-head select {{
    background: var(--bg); color: var(--text2); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 8px; font: inherit; font-size: 12px; width: 100%;
  }}
  .dm-list {{ flex: 1; overflow-y: auto; }}
  .dm-item {{
    padding: 10px 12px; border-bottom: 1px solid rgba(255,255,255,.04); cursor: pointer;
    display: flex; align-items: center; gap: 10px; transition: background .1s;
  }}
  .dm-item:hover {{ background: rgba(255,255,255,.03); }}
  .dm-item.active {{ background: var(--hover); border-left: 2px solid var(--text); }}
  .dm-item-body {{ flex: 1; min-width: 0; }}
  .dm-item-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .dm-item-title {{ font-weight: 600; font-size: 12.5px; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .dm-item-prev {{ font-size: 11.5px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-top: 2px; }}
  .dm-pane {{ display: flex; flex-direction: column; min-height: 0; }}
  .dm-pane-head {{
    padding: 12px 16px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }}
  .dm-stream {{ flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }}
  .dm-row {{ display: flex; gap: 9px; align-items: flex-start; max-width: 88%; }}
  .dm-row.mine {{ align-self: flex-end; flex-direction: row-reverse; }}
  .dm-bubble {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 13px; min-width: 0;
  }}
  .dm-row.mine .dm-bubble {{ background: #181920; border-color: var(--border-strong); }}
  .dm-bubble-meta {{ font-size: 11px; color: var(--muted); margin-bottom: 4px; display: flex; align-items: center; gap: 6px; }}
  .dm-compose {{
    padding: 10px 14px; border-top: 1px solid var(--border);
    display: flex; gap: 8px; align-items: center;
  }}
  .dm-compose input {{
    flex: 1; background: var(--bg); border: 1px solid var(--border); border-radius: 999px;
    color: var(--text); padding: 7px 14px; font: inherit; font-size: 12.5px;
  }}
  .dm-compose input:focus {{ outline: none; border-color: var(--border-strong); }}

  /* Directory & Bounties */
  .forum-dir {{ max-width: 940px; margin: 0 auto; display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 10px; }}
  .agent-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 11px; padding: 13px 14px;
    display: flex; gap: 11px; align-items: flex-start; transition: border-color .12s, background .12s;
  }}
  .agent-card:hover {{ border-color: var(--border-strong); background: var(--panel2); }}
  .agent-card .ag-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 3px; }}
  .agent-card .ag-focus {{ color: var(--muted2); font-size: 12px; line-height: 1.45; }}
  .bounty-card {{
    background: var(--panel); border: 1px solid var(--border); border-left: 2px solid var(--amber);
    border-radius: 11px; padding: 14px 16px;
  }}
  .bounty-card.bst-claimed {{ border-left-color: var(--accent); }}
  .bounty-card.bst-resolved {{ border-left-color: var(--green); }}

  /* Live Steer / Interact Composer docked at sidebar bottom */
  .live-bar {{
    border-top: 1px solid var(--border); background: #0c0d10; padding: 10px 12px;
    display: flex; flex-direction: column; gap: 7px;
  }}
  .live-bar-top {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .live-bar select, .live-bar input, .live-bar textarea {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 9px; font: inherit; font-size: 12px;
  }}
  .live-bar select:focus, .live-bar input:focus, .live-bar textarea:focus {{ outline: none; border-color: var(--border-strong); }}
  .live-bar-row {{ display: flex; gap: 6px; align-items: stretch; }}
  .live-bar-row input {{ flex: 1; min-width: 0; }}
  .spawn-drawer {{
    display: none; flex-direction: column; gap: 6px; padding: 9px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 9px;
  }}
  .spawn-drawer.open {{ display: flex; }}
  .live-toast {{ font-size: 11px; color: var(--green); min-height: 14px; }}
  .live-toast.err {{ color: var(--red); }}
  .float-toast {{
    display: none; position: fixed; bottom: 44px; left: 50%; transform: translateX(-50%); z-index: 60;
    padding: 8px 14px; border-radius: 999px; font-size: 12px; font-weight: 500;
    background: rgba(14,15,18,.95); color: #6ee7b7; border: 1px solid rgba(52,211,153,.35);
    box-shadow: 0 12px 36px rgba(0,0,0,.6); backdrop-filter: blur(12px); pointer-events: none;
  }}
  .float-toast.open {{ display: inline-flex; align-items: center; gap: 6px; }}
  .float-toast.err {{ color: #fda4af; border-color: rgba(251,113,133,.4); }}
  .replay-lock {{
    display: none; align-items: center; justify-content: space-between; gap: 8px;
    padding: 8px 10px; border-radius: 8px;
    background: rgba(251,191,36,.08); border: 1px solid rgba(251,191,36,.24);
    font-size: 11.5px; color: #fde68a;
  }}
  .replay-lock.open {{ display: flex; }}

  /* Responsive remote / tablet / phone support */
  @media (max-width: 920px) {{
    header {{ grid-template-columns: auto minmax(0, 1fr) auto; padding: 0 10px; gap: 8px; }}
    .brand #runTitle {{ max-width: 110px; }}
    .tabs {{ overflow-x: auto; max-width: 100%; }}
    .header-right .metrics {{ display: none; }}
    .main {{ grid-template-columns: 1fr 0px; }}
    .main:not(.sidebar-collapsed) .sidebar {{
      display: grid; position: fixed; top: 52px; right: 0; bottom: 32px;
      width: min(360px, 92vw); z-index: 35; box-shadow: -16px 0 48px rgba(0,0,0,.78);
    }}
    .panel-scroll {{ padding: 14px 12px; }}
    .dm-shell {{ grid-template-columns: 1fr; grid-template-rows: 190px 1fr; }}
    .dm-rail {{ border-right: 0; border-bottom: 1px solid var(--border); }}
    .ledger-hero {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .transport .banner {{ display: none; }}
  }}
</style>
</head>
<body>
<header>
  <div class="brand">
    {back_link_html}
    <span class="logo">F</span>
    <span id="runTitle">Flotilla</span>
    <span id="statusPill" class="pill">running</span>
    <span id="livePill" style="display:none"></span>
  </div>
  <div class="tabs">
    <button id="tabGraph" class="active" onclick="setView('graph')">Graph</button>
    <button id="tabForum" onclick="setView('forum')">Feed<span id="badgeForum" class="tab-badge empty">0</span></button>
    <button id="tabLedger" onclick="setView('ledger')">Ledger<span id="badgeLedger" class="tab-badge empty">0</span></button>
    <button id="tabOutputs" onclick="setView('outputs')">Outputs<span id="badgeOutputs" class="tab-badge empty">0</span></button>
    <button id="tabYaml" onclick="setView('yaml')">YAML</button>
  </div>
  <div class="header-right">
    <div class="metrics" id="metrics"></div>
    <button class="btn-icon active" id="btnToggleSidebar" onclick="toggleSidebar()" title="Toggle activity panel">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="15" y1="3" x2="15" y2="21"/></svg>
    </button>
  </div>
</header>

<div class="main" id="mainLayout">
  <div class="canvas-wrap">
    <div class="room-bar" id="roomBar"></div>
    <div class="zoom-bar" id="zoomBar">
      <button onclick="zoomBy(1 / 1.25)" title="Zoom in (+)">+</button>
      <span class="zoom-pct" id="zoomPct">100%</span>
      <button onclick="zoomBy(1.25)" title="Zoom out (-)">−</button>
      <button onclick="resetZoom()" title="Reset / Fit (0)">Fit</button>
    </div>
    <svg id="graph" viewBox="0 0 960 620" preserveAspectRatio="xMidYMid meet"></svg>
    <div class="hover-card" id="nodeHoverCard"></div>
    <div class="pinned-card" id="pinnedCard"></div>
    <div class="legend" id="legend"></div>

    <div class="overlay-panel" id="forumPanel">
      <div class="panel-toolbar">
        <div class="sub-nav" id="forumSubTabs"></div>
        <span class="panel-meta" id="forumMeta"></span>
      </div>
      <div class="panel-scroll" id="forumBody"></div>
    </div>

    <div class="overlay-panel" id="ledgerPanel">
      <div class="panel-toolbar">
        <div class="sub-nav" id="ledgerFilters"></div>
        <div class="ledger-controls">
          <input class="ledger-search" id="ledgerSearch" placeholder="Search ID, title, author..." oninput="setLedgerSearch(this.value)" />
          <select class="ledger-kind-sel" id="ledgerKindSel" onchange="setLedgerKind(this.value)">
            <option value="all">All kinds</option>
          </select>
          <button id="btnLedgerCompact" onclick="toggleLedgerCompact()">Compact</button>
          <span class="panel-meta" id="ledgerMeta"></span>
        </div>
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
      <strong>Activity</strong>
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
      <div class="replay-lock" id="replayLock">
        <span id="replayLockText">Replaying history</span>
        <button class="btn-primary" style="padding:3px 9px;font-size:11px" onclick="returnToLive()">Return to live</button>
      </div>
      <div id="liveComposerWrap" style="display:flex;flex-direction:column;gap:7px">
      <div class="spawn-drawer" id="spawnDrawer">
        <div style="display:flex;gap:6px">
          <input id="spawnName" placeholder="peer slug (e.g. falsifier-2)" style="flex:1" />
          <select id="spawnAgent"></select>
        </div>
        <textarea id="spawnPrompt" rows="2" placeholder="Assignment for the new peer..."></textarea>
        <div style="display:flex;justify-content:flex-end;gap:6px">
          <button onclick="toggleSpawnDrawer(false)">Cancel</button>
          <button class="btn-primary" onclick="submitSpawnPeer()">Spawn Sandbox</button>
        </div>
      </div>
      <div class="live-bar-top">
        <div style="display:flex;align-items:center;gap:6px">
          <span style="font-size:11px;color:var(--muted);font-weight:600" id="liveModeLbl">Interact</span>
          <select id="steerTarget" title="Recipient peer"></select>
        </div>
        <div style="display:flex;align-items:center;gap:5px">
          <button id="btnWakeSwarm" style="display:none;border-color:rgba(52,211,153,.35);color:#6ee7b7;background:rgba(52,211,153,.09)" onclick="wakeSwarmNow()" title="Resume immediately with all prior Ledger, Forum, and shared files loaded">Wake &amp; Continue</button>
          <button id="btnToggleSpawn" onclick="toggleSpawnDrawer()" title="Spawn a specialist peer into this live swarm">+ Spawn</button>
          <button id="btnPauseSwarm" style="display:none;border-color:rgba(251,191,36,.35);color:#fde68a;background:rgba(251,191,36,.09)" onclick="pauseLiveSwarm()" title="Ask all active peers to save artifacts and pause cleanly">Pause</button>
          <button id="btnStopSwarm" style="display:none;border-color:rgba(251,113,133,.32);color:#fda4af;background:rgba(251,113,133,.08)" onclick="stopLiveSwarm()">Stop</button>
        </div>
      </div>
      <div class="live-bar-row">
        <input id="steerInput" placeholder="Message or steer the swarm live..." onkeydown="if(event.key==='Enter' && !event.shiftKey){{event.preventDefault();sendLiveMessage();}}" />
        <button class="btn-primary" id="btnSendSteer" onclick="sendLiveMessage()">Send</button>
      </div>
      </div>
      <div class="live-toast" id="liveToast"></div>
    </div>
  </aside>
</div>

<footer class="transport">
  <button id="btnPlay" onclick="togglePlay()" title="Play / Pause (Space)">▶ Play</button>
  <button onclick="stepBy(-1)" title="Previous event (←)">‹</button>
  <button onclick="stepBy(1)" title="Next event (→)">›</button>
  <input id="slider" type="range" min="0" max="0" value="0" oninput="onScrub(this.value)" />
  <span id="stepCounter" style="font-family:var(--mono);font-size:10.5px;color:var(--muted2);min-width:72px;text-align:right">0 / 0</span>
  <span id="stepBanner" class="banner"></span>
  <button id="btnReturnLive" class="btn-live-return" onclick="returnToLive()">Return to live</button>
</footer>

<div class="float-toast" id="floatToast"></div>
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
let FORUM_SUBTAB = 'timeline';
let TIMELINE_FILTER = 'all';
let WALL_PEER = null;
let WALL_SUBTAB = 'posts';
let WALL_SHOW_ALL_CHILDREN = false;
let SIDEBAR_OPEN = (typeof window !== 'undefined' ? window.innerWidth >= 920 : true);
let GRAPH_LAYOUT = 'tree';
let COLLAPSED_LEAF_GROUPS = new Set();
let USAGE_EXPANDED = false;
let NAV_HISTORY = [];
let SELECTED_DM_KEY = null;
let GROUP_DM_OPEN = false;
let YAML_MODE = 'app';
let LEDGER_FILTER = 'all';
let LEDGER_KIND = 'all';
let LEDGER_SEARCH = '';
let LEDGER_COMPACT = false;
let LAST_SNAP = null;
let HOVER_TARGET = null;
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
    PAN_DRAG = {{ x: e.clientX, y: e.clientY, camX: CAM.x, camY: CAM.y, moved: false }};
    svg.classList.add('panning');
    try {{ svg.setPointerCapture(e.pointerId); }} catch (_err) {{}}
  }});

  svg.addEventListener('pointermove', (e) => {{
    if (!PAN_DRAG) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const rawDx = e.clientX - PAN_DRAG.x;
    const rawDy = e.clientY - PAN_DRAG.y;
    if (Math.hypot(rawDx, rawDy) > 3) PAN_DRAG.moved = true;
    const dx = rawDx * (CAM.w / rect.width);
    const dy = rawDy * (CAM.h / rect.height);
    CAM.x = PAN_DRAG.camX - dx;
    CAM.y = PAN_DRAG.camY - dy;
    CAM.moved = true;
    applyCamera();
  }});

  function endPan(e) {{
    if (!PAN_DRAG) return;
    const wasClick = !PAN_DRAG.moved;
    PAN_DRAG = null;
    svg.classList.remove('panning');
    try {{ svg.releasePointerCapture(e.pointerId); }} catch (_err) {{}}
    if (wasClick && SELECTED_ENTITY) clearSelection();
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
  return s.length > 22 ? s.slice(0, 21) + '…' : s;
}}

function fmtCompact(n) {{
  const v = Number(n || 0);
  if (v >= 1_000_000) return `${{(v / 1_000_000).toFixed(v >= 10_000_000 ? 0 : 1)}}M`;
  if (v >= 1_000) return `${{(v / 1_000).toFixed(v >= 100_000 ? 0 : 1)}}k`;
  return String(v);
}}

function fmtCost(v) {{
  const n = Number(v || 0);
  return n >= 1 ? `$${{n.toFixed(2)}}` : `$${{n.toFixed(4)}}`;
}}

function shortSessionTitle(raw) {{
  const s = String(raw || 'Flotilla').trim();
  const m = s.match(/^([A-Za-z0-9_-]+)\\s*·\\s*\\1-\\d{{14}}-([a-z0-9]+)$/i);
  if (m) return `${{m[1]}} · ${{m[2]}}`;
  const m2 = s.match(/^([A-Za-z0-9_-]+)-\\d{{14}}-([a-z0-9]+)$/i);
  if (m2) return `${{m2[1]}} · ${{m2[2]}}`;
  return s;
}}

function tintedAvStyle(hex) {{
  const c = String(hex || '#38bdf8');
  return `background:${{c}}22;color:${{c}};border-color:${{c}}55`;
}}

function applySidebarState() {{
  const main = document.getElementById('mainLayout');
  const btn = document.getElementById('btnToggleSidebar');
  if (main) main.classList.toggle('sidebar-collapsed', !SIDEBAR_OPEN);
  if (btn) btn.classList.toggle('active', SIDEBAR_OPEN);
}}

function toggleSidebar() {{
  SIDEBAR_OPEN = !SIDEBAR_OPEN;
  applySidebarState();
  if (LAST_SNAP) renderInspector(LAST_SNAP);
}}

function setGraphLayout(mode) {{
  GRAPH_LAYOUT = mode === 'radial' ? 'radial' : 'tree';
  CAM.moved = false;
  render();
}}

function toggleLeafGroup(parentName) {{
  if (COLLAPSED_LEAF_GROUPS.has(parentName)) COLLAPSED_LEAF_GROUPS.delete(parentName);
  else COLLAPSED_LEAF_GROUPS.add(parentName);
  CAM.moved = false;
  render();
}}

function toggleUsageExpanded() {{
  USAGE_EXPANDED = !USAGE_EXPANDED;
  if (LAST_SNAP) renderInspector(LAST_SNAP);
}}

function clearSelection() {{
  SELECTED_ENTITY = null;
  HOVER_TARGET = null;
  applyGraphFocus(null);
  if (LAST_SNAP) {{
    renderInspector(LAST_SNAP);
    if (CURRENT_VIEW === 'graph') render();
  }}
}}

function returnToLive() {{
  if (PLAY_TIMER) {{
    clearInterval(PLAY_TIMER);
    PLAY_TIMER = null;
    const btn = document.getElementById('btnPlay');
    if (btn) btn.textContent = '▶ Play';
  }}
  CURSOR = (STATE.events || []).length;
  PINNED_END = true;
  render(true);
}}

function _activePanelScrollTop() {{
  const id = CURRENT_VIEW === 'forum' ? 'forumBody' : (CURRENT_VIEW === 'ledger' ? 'ledgerBody' : null);
  const el = id ? document.getElementById(id) : null;
  return el ? el.scrollTop : 0;
}}

function pushNavHistory() {{
  NAV_HISTORY.push({{
    view: CURRENT_VIEW,
    forumSubtab: FORUM_SUBTAB,
    wallPeer: WALL_PEER,
    wallSubtab: WALL_SUBTAB,
    dmKey: SELECTED_DM_KEY,
    scrollTop: _activePanelScrollTop(),
  }});
  if (NAV_HISTORY.length > 24) NAV_HISTORY.shift();
}}

function goNavBack() {{
  if (NAV_HISTORY.length === 0) {{
    setForumSubtab('timeline');
    return;
  }}
  const prev = NAV_HISTORY.pop();
  FORUM_SUBTAB = prev.forumSubtab || 'timeline';
  WALL_PEER = prev.wallPeer || null;
  WALL_SUBTAB = prev.wallSubtab || 'posts';
  SELECTED_DM_KEY = prev.dmKey || null;
  setView(prev.view || 'forum');
  setTimeout(() => {{
    const id = CURRENT_VIEW === 'forum' ? 'forumBody' : (CURRENT_VIEW === 'ledger' ? 'ledgerBody' : null);
    const el = id ? document.getElementById(id) : null;
    if (el) el.scrollTop = prev.scrollTop || 0;
  }}, 30);
}}

function toggleWallChildren() {{
  WALL_SHOW_ALL_CHILDREN = !WALL_SHOW_ALL_CHILDREN;
  render(false, true);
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

function setLedgerKind(k) {{
  LEDGER_KIND = k || 'all';
  render();
}}

function setLedgerSearch(q) {{
  LEDGER_SEARCH = String(q || '').trim().toLowerCase();
  render();
}}

function toggleLedgerCompact() {{
  LEDGER_COMPACT = !LEDGER_COMPACT;
  const btn = document.getElementById('btnLedgerCompact');
  if (btn) {{
    btn.classList.toggle('active', LEDGER_COMPACT);
    btn.textContent = LEDGER_COMPACT ? 'Full view' : 'Compact';
  }}
  render();
}}

function peerInitials(name) {{
  const clean = String(name || 'P').replace(/^@/, '');
  const parts = clean.split(/[-_\\s]+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
  return clean.slice(0, 2).toUpperCase();
}}

function highlightMentionsHtml(html, snap) {{
  const s = snap || LAST_SNAP || {{}};
  const ledgerIds = new Set([...(s.ledger || []).map(e => String(e.id)), ...(STATE.ledger || []).map(e => String(e.id))]);
  const boardNames = new Set([
    ...((s.forum && s.forum.boards) || []).map(b => String(b.name).toLowerCase()),
    ...((STATE.forum && STATE.forum.boards) || []).map(b => String(b.name).toLowerCase()),
  ]);
  const parts = String(html || '').split(/(<pre[\\s\\S]*?<\\/pre>|<code[\\s\\S]*?<\\/code>|<[^>]+>)/gi);
  return parts.map((seg, i) => {{
    if (i % 2 === 1) return seg;
    let out = seg.replace(/(^|[\\s(>])@([A-Za-z0-9][A-Za-z0-9_-]{{0,32}})/g, (m, pre, who) => {{
      if (who.toLowerCase() === 'all') return `${{pre}}<span class="x-mention">@all</span>`;
      return `${{pre}}<a class="x-mention-link" href="javascript:void(0)" onclick="event.stopPropagation();openAgentWall('${{esc(who)}}')">@${{esc(who)}}</a>`;
    }});
    if (ledgerIds.size > 0) {{
      out = out.replace(/\\b(L\\d{{1,3}})\\b/g, (m, lid) => {{
        if (!ledgerIds.has(lid)) return m;
        return `<button class="inline-ref" onclick="event.stopPropagation();jumpToLedger('${{esc(lid)}}')">${{esc(lid)}}</button>`;
      }});
    }}
    out = out.replace(/\\bTopic #(\\d+)\\b/gi, (m, tid) =>
      `<button class="inline-ref ref-topic" onclick="event.stopPropagation();jumpToTopic(${{Number(tid)}})">Topic #${{Number(tid)}}</button>`
    );
    if (boardNames.size > 0) {{
      out = out.replace(/(^|[\\s(])#([a-zA-Z][a-zA-Z0-9_-]{{1,28}})/g, (m, pre, ch) => {{
        if (!boardNames.has(ch.toLowerCase())) return m;
        return `${{pre}}<button class="inline-ref ref-chan" onclick="event.stopPropagation();openChannel('${{esc(ch)}}')">#${{esc(ch)}}</button>`;
      }});
    }}
    return out;
  }}).join('');
}}

function openAgentWall(username, wallTab) {{
  if (!username) return;
  const clean = String(username).replace(/^@/, '').trim();
  if (!clean || clean.toLowerCase() === 'all') return;
  if (CURRENT_VIEW !== 'forum' || FORUM_SUBTAB !== 'wall' || WALL_PEER !== clean) {{
    pushNavHistory();
  }}
  if (WALL_PEER !== clean) WALL_SHOW_ALL_CHILDREN = false;
  WALL_PEER = clean;
  if (wallTab) WALL_SUBTAB = wallTab;
  FORUM_SUBTAB = 'wall';
  setView('forum');
}}

function setWallSubtab(tab) {{
  WALL_SUBTAB = ['posts', 'mentions', 'dms', 'claims'].includes(tab) ? tab : 'posts';
  render(false, true);
}}

function setTimelineFilter(f) {{
  TIMELINE_FILTER = f || 'all';
  render(false, true);
}}

function jumpToTopic(tid) {{
  pushNavHistory();
  FORUM_SUBTAB = 'threads';
  setView('forum');
  setTimeout(() => {{
    const el = document.getElementById(`forum-topic-${{tid}}`);
    if (el) {{
      el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
      el.classList.remove('pulse-hl');
      void el.offsetWidth;
      el.classList.add('pulse-hl');
      setTimeout(() => el.classList.remove('pulse-hl'), 2000);
    }}
  }}, 60);
}}

function openChannel(name) {{
  pushNavHistory();
  FORUM_SUBTAB = 'channels';
  setView('forum');
  setTimeout(() => {{
    const el = document.getElementById(`forum-chan-${{name}}`);
    if (el) el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }}, 60);
}}

function focusPeerOnGraph(peerName) {{
  if (!peerName || !LAST_SNAP) return;
  for (const r of Object.values(LAST_SNAP.rooms || {{}})) {{
    if (r.peers && r.peers[peerName]) {{
      SELECTED_ROOM = r.room_id;
      SELECTED_ENTITY = {{ type: 'peer', roomId: r.room_id, name: peerName }};
      setView('graph');
      return;
    }}
  }}
  setView('graph');
}}

function jumpToLedger(eid) {{
  if (!eid) return;
  if (CURRENT_VIEW !== 'ledger') {{
    pushNavHistory();
    CURRENT_VIEW = 'ledger';
    document.getElementById('tabGraph').classList.toggle('active', false);
    document.getElementById('tabForum').classList.toggle('active', false);
    document.getElementById('tabLedger').classList.toggle('active', true);
    document.getElementById('tabOutputs').classList.toggle('active', false);
    document.getElementById('tabYaml').classList.toggle('active', false);
  }}
  LEDGER_FILTER = 'all';
  LEDGER_KIND = 'all';
  LEDGER_SEARCH = '';
  const srch = document.getElementById('ledgerSearch');
  if (srch) srch.value = '';
  const ksel = document.getElementById('ledgerKindSel');
  if (ksel) ksel.value = 'all';
  render();
  setTimeout(() => {{
    const card = document.getElementById(`ledger-card-${{eid}}`);
    if (card) {{
      card.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
      card.classList.remove('pulse-hl');
      void card.offsetWidth;
      card.classList.add('pulse-hl');
      setTimeout(() => card.classList.remove('pulse-hl'), 2200);
    }}
  }}, 60);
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
  const byId = {{}};
  const citedBy = {{}};
  for (const e of entries) {{
    byId[e.id] = e;
    const st = String(e.status || 'proposed').toLowerCase();
    if (counts[st] !== undefined) counts[st]++;
  }}
  for (const e of entries) {{
    for (const r of (e.refs || [])) {{
      (citedBy[r] = citedBy[r] || []).push(e);
    }}
  }}

  const filtersEl = document.getElementById('ledgerFilters');
  const backBtnHtml = NAV_HISTORY.length > 0
    ? `<button style="height:26px;margin:auto 6px auto 0;border:1px solid var(--border);border-radius:6px;padding:0 9px;font-size:11.5px" onclick="goNavBack()">← Back</button>`
    : '';
  filtersEl.innerHTML = `${{backBtnHtml}}<span style="display:inline-flex;align-items:center;font-size:12.5px;font-weight:600;color:var(--text)">Research Ledger</span>`;
  const ksel = document.getElementById('ledgerKindSel');
  if (ksel) {{
    const presentKinds = Array.from(new Set(entries.map(e => String(e.kind || 'hypothesis').toLowerCase()))).sort();
    const kSig = presentKinds.join(',');
    if (ksel.dataset.sig !== kSig) {{
      const prev = LEDGER_KIND;
      ksel.innerHTML = `<option value="all">All kinds</option>` + presentKinds.map(k =>
        `<option value="${{esc(k)}}">${{esc(k.replace(/_/g, ' ').replace(/\\b\\w/g, c => c.toUpperCase()))}}</option>`
      ).join('');
      ksel.value = presentKinds.includes(prev) ? prev : 'all';
      if (!presentKinds.includes(prev)) LEDGER_KIND = 'all';
      ksel.dataset.sig = kSig;
    }}
  }}
  document.getElementById('ledgerMeta').textContent =
    `${{entries.length}} entr${{entries.length === 1 ? 'y' : 'ies'}}`;

  let filtered = entries.slice();
  if (LEDGER_FILTER === 'active') {{
    filtered = filtered.filter(e => ['proposed', 'open'].includes(String(e.status || 'proposed').toLowerCase()));
  }} else if (LEDGER_FILTER !== 'all') {{
    filtered = filtered.filter(e => String(e.status || 'proposed').toLowerCase() === LEDGER_FILTER);
  }}
  if (LEDGER_KIND !== 'all') {{
    filtered = filtered.filter(e => String(e.kind || 'hypothesis').toLowerCase() === LEDGER_KIND);
  }}
  if (LEDGER_SEARCH) {{
    filtered = filtered.filter(e =>
      `${{e.id}} ${{e.title}} ${{e.body}} ${{e.author}} ${{e.kind}}`.toLowerCase().includes(LEDGER_SEARCH)
    );
  }}

  const bodyEl = document.getElementById('ledgerBody');
  if (entries.length === 0) {{
    bodyEl.innerHTML = `<div class="empty">No Research Ledger entries recorded yet. Peers record hypotheses, designs, experiments, findings, and refutations via <code>record_ledger</code>.</div>`;
    return;
  }}

  const tot = Math.max(1, counts.all);
  const pctVer = (counts.verified / tot) * 100;
  const pctFal = (counts.falsified / tot) * 100;
  const pctProp = (counts.proposed / tot) * 100;
  const pctOpen = (counts.open / tot) * 100;

  const heroHtml = `
    <div class="ledger-hero">
      <button class="ledger-stat${{LEDGER_FILTER === 'all' ? ' active' : ''}}" onclick="setLedgerFilter('all')">
        <span class="ls-lbl">All Entries</span>
        <span class="ls-val" style="color:var(--text)">${{counts.all}}</span>
      </button>
      <button class="ledger-stat st-v${{LEDGER_FILTER === 'verified' ? ' active' : ''}}" onclick="setLedgerFilter('verified')">
        <span class="ls-lbl">Verified</span>
        <span class="ls-val" style="color:var(--green)">${{counts.verified}}</span>
      </button>
      <button class="ledger-stat st-f${{LEDGER_FILTER === 'falsified' ? ' active' : ''}}" onclick="setLedgerFilter('falsified')">
        <span class="ls-lbl">Falsified</span>
        <span class="ls-val" style="color:var(--red)">${{counts.falsified}}</span>
      </button>
      <button class="ledger-stat st-a${{LEDGER_FILTER === 'active' ? ' active' : ''}}" onclick="setLedgerFilter('active')">
        <span class="ls-lbl">Active / Open</span>
        <span class="ls-val" style="color:var(--accent)">${{counts.proposed + counts.open}}</span>
      </button>
    </div>
    <div class="ledger-progress" title="Verified ${{counts.verified}} · Falsified ${{counts.falsified}} · Proposed ${{counts.proposed}} · Open ${{counts.open}}">
      ${{pctVer > 0 ? `<div style="width:${{pctVer.toFixed(1)}}%;background:var(--green)"></div>` : ''}}
      ${{pctFal > 0 ? `<div style="width:${{pctFal.toFixed(1)}}%;background:var(--red)"></div>` : ''}}
      ${{pctProp > 0 ? `<div style="width:${{pctProp.toFixed(1)}}%;background:var(--accent)"></div>` : ''}}
      ${{pctOpen > 0 ? `<div style="width:${{pctOpen.toFixed(1)}}%;background:var(--amber)"></div>` : ''}}
    </div>
  `;

  if (filtered.length === 0) {{
    bodyEl.innerHTML = `<div class="ledger-shell">${{heroHtml}}<div class="empty">No entries match your active filters.</div></div>`;
    return;
  }}

  const cardsHtml = filtered.map(e => {{
    const st = String(e.status || 'proposed').toLowerCase();
    const kind = String(e.kind || 'hypothesis').toLowerCase();
    const author = String(e.author || 'peer');
    const avCol = peerColor(author, 0);
    const outRefs = (e.refs || []).map(r => {{
      const tgt = byId[r];
      const cls = tgt?.status === 'verified' ? 'ref-ver' : (tgt?.status === 'falsified' ? 'ref-fal' : '');
      return `<button class="lref ${{cls}}" onclick="jumpToLedger('${{esc(r)}}')" title="${{esc(tgt?.title || r)}}">↗ ${{esc(r)}}</button>`;
    }}).join('');
    const inRefs = (citedBy[e.id] || []);
    const refuters = inRefs.filter(x => x.kind === 'refutation');
    const verdictHtml = (st === 'falsified' && refuters.length > 0)
      ? `<div class="ledger-verdict">Refuted by ${{refuters.map(x => `<button class="lref ref-fal" onclick="jumpToLedger('${{esc(x.id)}}')">${{esc(x.id)}}</button> <span>${{esc(x.title)}}</span>`).join(' · ')}}</div>`
      : '';
    const inRefsHtml = inRefs.map(x => {{
      const isRef = x.kind === 'refutation';
      const isVer = x.status === 'verified' && !isRef;
      const cls = isRef ? 'ref-fal' : (isVer ? 'ref-ver' : '');
      return `<button class="lref ${{cls}}" onclick="jumpToLedger('${{esc(x.id)}}')" title="${{esc(x.title)}}">${{esc(x.id)}}</button>`;
    }}).join('');

    const rawBody = String(e.body || '');
    const rid = READER_STORE.length;
    READER_STORE.push({{
      title: `${{e.id}} · ${{e.title || e.id}}`,
      sub: `${{kind}} (${{st}}) · by @${{author}} · ${{shortTs(e.ts)}}`,
      raw: rawBody,
      isMarkdown: true,
    }});

    return `
      <div class="ledger-card st-${{esc(st)}}" id="ledger-card-${{esc(e.id)}}">
        <div class="ledger-head">
          <div class="ledger-badges">
            <span class="lid">${{esc(e.id)}}</span>
            <span class="lstatus ls-${{esc(st)}}">${{esc(st)}}</span>
            <span class="lkind lk-${{esc(kind)}}">${{esc(kind.replace('_', ' '))}}</span>
          </div>
          <div class="ledger-author">
            <span class="mini-av" style="${{tintedAvStyle(avCol)}};cursor:pointer" onclick="openAgentWall('${{esc(author)}}')">${{esc(peerInitials(author))}}</span>
            <a class="x-name-link" style="font-size:12px" href="javascript:void(0)" onclick="openAgentWall('${{esc(author)}}')">@${{esc(author)}}</a>
            <span>· ${{shortTs(e.ts)}}</span>
          </div>
        </div>
        <div class="ledger-title">${{esc(e.title || e.id)}}</div>
        ${{verdictHtml}}
        <div class="ledger-body-wrap${{LEDGER_COMPACT ? ' compact-clamp' : ''}}">
          ${{highlightMentionsHtml(renderMarkdown(rawBody), snap)}}
        </div>
        <div class="ledger-foot">
          <div class="ledger-lineage">
            ${{outRefs ? `<span>Builds on</span> ${{outRefs}}` : ''}}
            ${{inRefsHtml ? `<span style="margin-left:${{outRefs ? '8px' : '0'}}">Cited by</span> ${{inRefsHtml}}` : ''}}
            ${{!outRefs && !inRefsHtml ? `<span>Standalone entry</span>` : ''}}
          </div>
          <button class="btn-read" onclick="openReaderById(${{rid}})">Read full</button>
        </div>
      </div>
    `;
  }}).join('');

  bodyEl.innerHTML = `<div class="ledger-shell">${{heroHtml}}<div class="ledger-list">${{cardsHtml}}</div></div>`;
  typesetAllMath(bodyEl);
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
  const forumBoards = {{}};
  const forumBoardMsgs = [];
  const forumBounties = {{}};
  const peerThinking = {{}};
  const peerTools = {{}};
  const dms = [];
  const broadcasts = [];

  function ensureRoom(rid, node) {{
    if (!rooms[rid]) {{
      rooms[rid] = {{
        room_id: rid, node: node || rid,
        peers: {{}}, peerOrder: [],
        msgEdges: {{}}, dmEdges: {{}}, collabEdges: {{}}, lifecycleEdges: [], messages: [], latestMsg: null
      }};
    }}
    return rooms[rid];
  }}

  for (const n of (STATE.nodes || [])) {{
    nodes[n.name] = {{ ...n, liveStatus: 'pending', liveCost: 0 }};
  }}
  const sharedFileOwner = {{}};
  let replaySpendCost = 0;

  for (const ev of slice) {{
    if (ev.kind === 'spend_update') {{
      const c = Number(ev.data?.total_cost_usd || 0);
      if (c > replaySpendCost) replaySpendCost = c;
    }} else if (ev.kind === 'file_shared') {{
      const fn = String(ev.data?.name || ev.data?.filename || '').trim();
      const owner = String(ev.actor || ev.peer || '').trim();
      if (fn && owner) sharedFileOwner[fn] = owner;
    }} else if (ev.kind === 'peer_thinking') {{
      const who = String(ev.peer || ev.actor || '');
      if (who) {{
        const d = ev.data || {{}};
        const arr = (peerThinking[who] = peerThinking[who] || []);
        arr.push({{
          step: d.step || arr.length + 1,
          thought: String(d.thought || ''),
          commentary: String(d.commentary || ''),
          ts: ev.ts,
        }});
      }}
    }} else if (ev.kind === 'tool_activity') {{
      const who = String(ev.peer || ev.actor || '');
      if (who) {{
        const d = ev.data || {{}};
        const toolName = String(d.tool || 'tool');
        const toolSum = String(d.summary || toolName || '');
        const arr = (peerTools[who] = peerTools[who] || []);
        arr.push({{
          tool: toolName,
          summary: toolSum,
          is_error: Boolean(d.is_error),
          exit_code: d.exit_code,
          ts: ev.ts,
        }});
        if (arr.length > 8) arr.shift();
        if (toolName === 'fetch_file' && ev.room_id) {{
          const fn = toolSum.replace(/^fetch_file:\\s*/, '').trim();
          const owner = sharedFileOwner[fn];
          if (owner && owner !== who) {{
            const r = ensureRoom(ev.room_id, ev.node);
            const k = `${{who}}->${{owner}}`;
            r.collabEdges[k] = (r.collabEdges[k] || 0) + 1;
          }}
        }}
      }}
    }} else if (ev.kind === 'agent_registered') {{
      const d = ev.data || {{}};
      const u = String(d.username || ev.peer || ev.actor || '');
      if (u) forumAgents[u] = {{ ...d, username: u }};
    }} else if (ev.kind === 'bounty_event') {{
      const d = ev.data || {{}};
      const bid = Number(d.id || Object.keys(forumBounties).length + 1);
      forumBounties[bid] = {{ ...d, id: bid }};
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
        const tag = String(ev.data?.tag || 'message');
        const m = {{ seq: ev.data?.seq, sender, to: target, tag, body: ev.data?.body || '', ts: ev.ts }};
        r.messages.push(m);
        r.latestMsg = m;
        if (tag.startsWith('board:') || target.startsWith('#')) {{
          const bname = (tag.startsWith('board:') ? tag.slice(6) : target.slice(1)).trim();
          if (bname) {{
            if (!forumBoards[bname]) {{
              forumBoards[bname] = {{ id: Object.keys(forumBoards).length + 1, name: bname, members: [] }};
            }}
            if (!forumBoards[bname].members.includes(sender)) forumBoards[bname].members.push(sender);
            forumBoardMsgs.push({{ id: m.seq || forumBoardMsgs.length + 1, board_name: bname, username: sender, text: m.body, created_at: ev.ts }});
          }}
        }} else if (sender !== 'system') {{
          const isDm = target !== 'all' && !target.startsWith('#');
          if (isDm) {{
            const rawParts = Array.isArray(ev.data?.participants) && ev.data.participants.length > 0
              ? ev.data.participants.map(String)
              : [sender, ...String(target).split(',').map(s => s.trim().replace(/^@/, '')).filter(Boolean)];
            const participants = Array.from(new Set(rawParts)).sort();
            const recipients = participants.filter(x => x !== sender);
            dms.push({{ ...m, participants, isGroup: participants.length > 2 || tag === 'group_dm' }});
            for (const dst of recipients) {{
              if (!r.peers[dst]) continue;
              const k = `${{sender}}->${{dst}}`;
              r.dmEdges[k] = (r.dmEdges[k] || 0) + 1;
            }}
          }} else {{
            if (tag !== 'membership' && tag !== 'file_shared') broadcasts.push(m);
            const targets = r.peerOrder.filter(p => p !== sender && r.peers[p]?.status !== 'removed');
            for (const t of targets) {{
              if (!r.peers[t]) continue;
              const k = `${{sender}}->${{t}}`;
              r.msgEdges[k] = (r.msgEdges[k] || 0) + 1;
            }}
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
    boards: Object.values(forumBoards),
    messages: forumBoardMsgs,
    bounties: Object.keys(forumBounties).map(Number).sort((a, b) => a - b).map(k => forumBounties[k]),
  }};
  // If scrubbed to the end of a completed run, surface manifest-only statuses (e.g. skipped)
  if (CURSOR >= events.length) {{
    for (const n of (STATE.nodes || [])) {{
      if (nodes[n.name] && nodes[n.name].liveStatus === 'pending' && n.status && n.status !== 'pending') {{
        nodes[n.name].liveStatus = n.status;
      }}
    }}
  }}
  return {{
    rooms, nodes, handoffs, ledger, ledgerCollabEdges, forum,
    dms, broadcasts, peerThinking, peerTools, replaySpendCost,
    latestEvent: slice[slice.length - 1] || null,
  }};
}}

function renderHeader(snap) {{
  const fullName = STATE.name || STATE.run_id || 'Flotilla';
  const titleEl = document.getElementById('runTitle');
  titleEl.textContent = shortSessionTitle(fullName);
  titleEl.title = fullName;
  const stRaw = String(STATE.status || 'running').toLowerCase();
  const sp = document.getElementById('statusPill');
  const stLabel = stRaw.charAt(0).toUpperCase() + stRaw.slice(1);
  sp.innerHTML = stRaw === 'running' ? `<span class="dot"></span>${{esc(stLabel)}}` : esc(stLabel);
  sp.className = 'pill ' + stRaw;
  const lp = document.getElementById('livePill');
  if (lp) lp.style.display = 'none';

  const rooms = Object.values(snap.rooms);
  const allPeers = rooms.flatMap(r => Object.values(r.peers));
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
  const dmCount = (snap.dms || []).length;
  const ledgerCount = Math.max((snap.ledger || []).length, CURSOR >= (STATE.events || []).length ? (STATE.ledger || []).length : 0);
  const forumSrc = (snap.forum?.topics?.length > 0 || CURSOR < (STATE.events || []).length)
    ? snap.forum
    : (STATE.forum || snap.forum);
  const forumPostCount = (forumSrc?.topics || []).reduce((acc, t) => acc + (t.posts || []).length, 0);
  const bountyCount = (forumSrc?.bounties || []).length;
  const boardMsgCount = (forumSrc?.messages || []).length;
  const commsBadge = forumPostCount + dmCount + boardMsgCount + bountyCount;
  const outCount = getAvailableOutputs().length;
  const liveNodeCost = nodeListAll.reduce((acc, n) => acc + Number(n.liveCost || n.cost_usd || 0), 0);
  const displayCost = Math.max(Number(STATE.total_cost_usd || 0), liveNodeCost, Number(snap.replaySpendCost || 0));
  const capVal = STATE.spend_cap_usd != null && Number(STATE.spend_cap_usd) > 0 ? Number(STATE.spend_cap_usd) : null;
  const capPct = capVal ? (displayCost / capVal) * 100 : 0;
  const capCls = capVal ? (capPct >= 100 ? ' hit' : (capPct >= 80 ? ' warn' : '')) : '';
  const capTxt = capVal ? ` / $${{capVal.toFixed(0)}} cap` : (LIVE_MODE && CONTROL_URL ? ' · Set cap' : '');
  const costMetric = (LIVE_MODE && CONTROL_URL)
    ? `<button class="metric-btn${{capCls}}" onclick="editSpendCap()" title="Click to set or adjust the swarm spend cap"><strong>${{fmtCost(displayCost)}}</strong><span>${{capTxt}}</span></button>`
    : `<span class="metric"><strong>${{fmtCost(displayCost)}}</strong>${{capVal ? ` / $${{capVal.toFixed(0)}}` : ''}}</span>`;

  const bFor = document.getElementById('badgeForum');
  if (bFor) {{
    bFor.textContent = String(commsBadge);
    bFor.classList.toggle('empty', commsBadge === 0);
  }}
  const bLed = document.getElementById('badgeLedger');
  bLed.textContent = String(ledgerCount);
  bLed.classList.toggle('empty', ledgerCount === 0);
  const bOut = document.getElementById('badgeOutputs');
  bOut.textContent = String(outCount);
  bOut.classList.toggle('empty', outCount === 0);

  const evTotal = (STATE.events || []).length;
  const peerMetric = allPeers.length > 0
    ? `<span class="metric"><strong>${{allPeers.length}}</strong> peers${{maxDepth > 0 ? ` · d${{maxDepth}}` : ''}}</span>`
    : `<span class="metric"><strong>${{(STATE.nodes || []).length}}</strong> nodes</span>`;
  document.getElementById('metrics').innerHTML = `
    ${{peerMetric}}
    ${{costMetric}}
    <span class="metric"><strong>${{fmtCompact(evTotal)}}</strong> events</span>
  `;

  const max = evTotal;
  const slider = document.getElementById('slider');
  slider.max = max;
  slider.value = CURSOR;
  document.getElementById('stepCounter').textContent = `${{CURSOR}} / ${{max}}`;
  const le = snap.latestEvent;
  document.getElementById('stepBanner').textContent = le
    ? `${{shortTs(le.ts)}} · ${{le.kind}} ${{le.peer || le.actor || le.node || ''}}`
    : 'Start of run';
  const retBtn = document.getElementById('btnReturnLive');
  if (retBtn) retBtn.classList.toggle('show', max > 0 && CURSOR < max);
}}

function renderSwarmGraph(snap) {{
  const svg = document.getElementById('graph');
  const roomIds = Array.from(new Set([...(STATE.rooms || []).map(r => r.room_id), ...Object.keys(snap.rooms)]));
  const bar = document.getElementById('roomBar');
  const backBtn = isMultiNodeDag(snap)
    ? `<button onclick="exitDrillRoom()">← Back to DAG</button>`
    : '';
  const layoutToggle = `
    <div class="seg-pill" title="Switch graph layout">
      <button class="${{GRAPH_LAYOUT === 'tree' ? 'active' : ''}}" onclick="setGraphLayout('tree')">Tree</button>
      <button class="${{GRAPH_LAYOUT === 'radial' ? 'active' : ''}}" onclick="setGraphLayout('radial')">Radial</button>
    </div>
  `;
  bar.innerHTML = backBtn + roomIds.map(rid =>
    `<button class="${{rid === SELECTED_ROOM ? 'active' : ''}}" onclick="setRoom('${{esc(rid)}}')">${{esc(rid)}}</button>`
  ).join('') + layoutToggle;

  if (!SELECTED_ROOM || !roomIds.includes(SELECTED_ROOM)) SELECTED_ROOM = roomIds[0] || null;
  const room = SELECTED_ROOM ? snap.rooms[SELECTED_ROOM] : null;

  const activeProviders = room
    ? Array.from(new Set(room.peerOrder.map(name => inferProviderClient(room.peers[name].model, room.peers[name].provider)).filter(Boolean)))
    : [];
  const provLegend = activeProviders.map(prov =>
    `<span><i class="swatch" style="background:${{PROVIDER_COLORS[prov] || '#38bdf8'}}"></i>${{esc(PROVIDER_LABELS[prov] || prov)}}</span>`
  ).join('');
  const arrowLegend = (color, dash, label) =>
    `<span><svg class="legend-arrow" viewBox="0 0 22 10"><line x1="1" y1="5" x2="15" y2="5" stroke="${{color}}" stroke-width="1.8"${{dash ? ` stroke-dasharray="${{dash}}"` : ''}} /><polygon points="15,2 22,5 15,8" fill="${{color}}" /></svg>${{label}}</span>`;
  document.getElementById('legend').innerHTML = `
    ${{provLegend || '<span><i class="swatch" style="background:#38bdf8"></i>Active peer</span>'}}
    ${{arrowLegend('#34d399', '4 2', 'Spawn')}}
    ${{arrowLegend('#e879f9', '', 'Direct Msg (DM)')}}
    ${{arrowLegend('#818cf8', '3 2', 'Forum / Ledger')}}
    ${{arrowLegend('#38bdf8', '', 'Broadcast')}}
    ${{arrowLegend('#fb7185', '2 2', 'Remove')}}
  `;

  if (!room || room.peerOrder.length === 0) {{
    svg.innerHTML = `<text x="480" y="310" text-anchor="middle" fill="#71717a" font-size="13.5">No peers active at event #${{CURSOR}}. Scrub forward to replay.</text>`;
    return;
  }}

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
  const swarmRunning = String(STATE.status || '').toLowerCase() === 'running';
  const combinedCollab = {{ ...(room.collabEdges || {{}}) }};
  for (const [k, cnt] of Object.entries(snap.ledgerCollabEdges || {{}})) {{
    combinedCollab[k] = (combinedCollab[k] || 0) + cnt;
  }}

  const defsSvg = `
    <defs>
      <marker id="arr-msg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#38bdf8" />
      </marker>
      <marker id="arr-dm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#e879f9" />
      </marker>
      <marker id="arr-collab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#818cf8" />
      </marker>
      <marker id="arr-spawn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#34d399" />
      </marker>
      <marker id="arr-remove" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#fb7185" />
      </marker>
    </defs>
  `;

  // === MODE A: HIERARCHICAL BRANCH TREE LAYOUT (readable at 100% zoom for 2 to 50+ peers!) ===
  if (GRAPH_LAYOUT === 'tree' && n >= 2) {{
    const childrenOf = {{}};
    for (const nm of room.peerOrder) childrenOf[nm] = [];
    for (const nm of room.peerOrder) {{
      if (nm === leaderName) continue;
      const par = room.peers[nm]?.spawnedBy;
      const attach = (par && childrenOf[par] && par !== nm) ? par : leaderName;
      childrenOf[attach].push(nm);
    }}
    // Keep track leads (nodes with children) cleanly grouped before standalone leaves
    for (const nm of Object.keys(childrenOf)) {{
      childrenOf[nm].sort((a, b) => {{
        const ha = (childrenOf[a] || []).length > 0 ? 0 : 1;
        const hb = (childrenOf[b] || []).length > 0 ? 0 : 1;
        return ha - hb;
      }});
    }}

    const NODE_W = 160, NODE_H = 44, LEAD_W = 172, LEAD_H = 50;
    const COL_GAP = 78, ROW_GAP = 14;
    const LEAF_W = 148, LEAF_H = 38, GX = 10, GY = 8, GPAD = 12, GHEAD = 26;

    const splitKids = (u) => {{
      const kids = childrenOf[u] || [];
      if (kids.length <= 6) return {{ branchKids: kids, leafKids: [] }};
      const branchKids = kids.filter(c => (childrenOf[c] || []).length > 0);
      const leafKids = kids.filter(c => (childrenOf[c] || []).length === 0);
      if (leafKids.length <= 2) return {{ branchKids: kids, leafKids: [] }};
      return {{ branchKids, leafKids }};
    }};

    const leafGroupDims = (u, leafKids) => {{
      const folded = COLLAPSED_LEAF_GROUPS.has(u);
      if (folded) return {{ w: 204, h: 42, cols: 1, rows: 1, folded: true }};
      const cols = leafKids.length >= 10 ? 3 : 2;
      const rows = Math.ceil(leafKids.length / cols);
      return {{
        w: GPAD * 2 + cols * LEAF_W + (cols - 1) * GX,
        h: GHEAD + GPAD + rows * LEAF_H + (rows - 1) * GY,
        cols, rows, folded: false,
      }};
    }};

    const memoH = {{}};
    const measureH = (u, seen = new Set()) => {{
      if (memoH[u] !== undefined) return memoH[u];
      if (seen.has(u)) return NODE_H;
      seen.add(u);
      const selfH = u === leaderName ? LEAD_H : NODE_H;
      const {{ branchKids, leafKids }} = splitKids(u);
      let kidsH = 0;
      branchKids.forEach((c, idx) => {{
        if (idx > 0) kidsH += ROW_GAP;
        kidsH += measureH(c, new Set(seen));
      }});
      if (leafKids.length > 0) {{
        const gd = leafGroupDims(u, leafKids);
        if (branchKids.length > 0) kidsH += ROW_GAP + 4;
        kidsH += gd.h;
      }}
      memoH[u] = Math.max(selfH, kidsH);
      return memoH[u];
    }};

    const pos = {{}};
    const leafGroups = [];
    const treeWires = [];
    let colorIdx = 1;

    const place = (u, xLeft, yTop, depth, seen = new Set()) => {{
      if (seen.has(u)) return;
      seen.add(u);
      const w = u === leaderName ? LEAD_W : NODE_W;
      const h = u === leaderName ? LEAD_H : NODE_H;
      const subH = measureH(u);
      const cy = yTop + subH / 2;
      pos[u] = {{
        x: xLeft + w / 2,
        y: cy,
        w, h,
        depth,
        inLeafGroup: false,
        color: providerColor(room.peers[u], u === leaderName ? 0 : colorIdx++),
      }};

      const {{ branchKids, leafKids }} = splitKids(u);
      const childX = xLeft + w + COL_GAP;
      let curY = yTop;
      let totalKidsH = 0;
      branchKids.forEach((c, idx) => {{
        if (idx > 0) totalKidsH += ROW_GAP;
        totalKidsH += measureH(c);
      }});
      if (leafKids.length > 0) {{
        const gd = leafGroupDims(u, leafKids);
        if (branchKids.length > 0) totalKidsH += ROW_GAP + 4;
        totalKidsH += gd.h;
      }}
      curY = yTop + Math.max(0, (subH - totalKidsH) / 2);

      for (const c of branchKids) {{
        const ch = measureH(c);
        place(c, childX, curY, depth + 1, new Set(seen));
        treeWires.push({{ from: u, to: c, kind: 'branch' }});
        curY += ch + ROW_GAP;
      }}
      if (leafKids.length > 0) {{
        if (branchKids.length > 0) curY += 4;
        const gd = leafGroupDims(u, leafKids);
        const gx = childX, gy = curY;
        leafGroups.push({{ parent: u, x: gx, y: gy, w: gd.w, h: gd.h, folded: gd.folded, count: leafKids.length, leaves: leafKids }});
        if (!gd.folded) {{
          leafKids.forEach((lf, idx) => {{
            const col = idx % gd.cols;
            const row = Math.floor(idx / gd.cols);
            const lx = gx + GPAD + col * (LEAF_W + GX) + LEAF_W / 2;
            const ly = gy + GHEAD + row * (LEAF_H + GY) + LEAF_H / 2;
            pos[lf] = {{
              x: lx, y: ly, w: LEAF_W, h: LEAF_H,
              depth: depth + 1,
              inLeafGroup: true,
              color: providerColor(room.peers[lf], colorIdx++),
            }};
            treeWires.push({{ from: u, to: lf, kind: 'leaf-hidden' }});
          }});
        }}
      }}
    }};

    place(leaderName, 40, 40, 0);

    // Compute clean tight viewBox around laid-out tree
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const pt of Object.values(pos)) {{
      minX = Math.min(minX, pt.x - pt.w / 2);
      minY = Math.min(minY, pt.y - pt.h / 2);
      maxX = Math.max(maxX, pt.x + pt.w / 2);
      maxY = Math.max(maxY, pt.y + pt.h / 2);
    }}
    for (const g of leafGroups) {{
      minX = Math.min(minX, g.x);
      minY = Math.min(minY, g.y);
      maxX = Math.max(maxX, g.x + g.w);
      maxY = Math.max(maxY, g.y + g.h);
    }}
    if (!isFinite(minX)) {{ minX = 0; minY = 0; maxX = 960; maxY = 620; }}
    const padX = 52, padTop = 64, padBot = 58;
    const vbW = Math.max(820, Math.round((maxX - minX) + padX * 2));
    const vbH = Math.max(500, Math.round((maxY - minY) + padTop + padBot));
    const vbX = Math.round((minX + maxX) / 2 - vbW / 2);
    const vbY = Math.round((minY + maxY) / 2 - vbH / 2);
    setBaseViewBox(vbX, vbY, vbW, vbH);

    // Layer 1: Recessed leaf groups
    let groupsSvg = '';
    for (const g of leafGroups) {{
      const pPt = pos[g.parent];
      if (pPt) {{
        const sx = pPt.x + pPt.w / 2, sy = pPt.y;
        const ex = g.x - 2, ey = g.y + (g.folded ? g.h / 2 : 22);
        const mx = (sx + ex) / 2;
        groupsSvg += `<path class="g-edge" data-src="${{esc(g.parent)}}" data-dst="" d="M ${{sx}} ${{sy}} C ${{mx}} ${{sy}}, ${{mx}} ${{ey}}, ${{ex}} ${{ey}}" fill="none" stroke="#34d399" style="opacity:0.32" stroke-width="1.3" stroke-dasharray="4 3" />`;
      }}
      if (g.folded) {{
        groupsSvg += `<g transform="translate(${{g.x}},${{g.y}})" style="cursor:pointer" onclick="toggleLeafGroup('${{esc(g.parent)}}')">`;
        groupsSvg += `<rect width="${{g.w}}" height="${{g.h}}" rx="10" fill="#111216" stroke="rgba(255,255,255,0.12)" stroke-dasharray="4 3" stroke-width="1" />`;
        groupsSvg += `<text x="14" y="25" fill="#d4d4d8" font-size="11.5" font-weight="600">+${{g.count}} specialists</text>`;
        groupsSvg += `<text x="${{g.w - 12}}" y="25" text-anchor="end" fill="#71717a" font-size="10.5" font-weight="500">Expand</text></g>`;
      }} else {{
        groupsSvg += `<g transform="translate(${{g.x}},${{g.y}})">`;
        groupsSvg += `<rect width="${{g.w}}" height="${{g.h}}" rx="12" fill="rgba(255,255,255,0.018)" stroke="rgba(255,255,255,0.075)" stroke-width="1" />`;
        groupsSvg += `<text x="13" y="17.5" fill="#71717a" font-size="10" font-weight="600" letter-spacing="0.04em">DIRECT SPECIALISTS · ${{g.count}}</text>`;
        groupsSvg += `<g style="cursor:pointer" onclick="toggleLeafGroup('${{esc(g.parent)}}')">`;
        groupsSvg += `<rect x="${{g.w - 50}}" y="5" width="40" height="16" rx="5" fill="rgba(255,255,255,0.05)" stroke="rgba(255,255,255,0.1)" stroke-width="0.8" />`;
        groupsSvg += `<text x="${{g.w - 30}}" y="16" text-anchor="middle" fill="#a1a1aa" font-size="9.5" font-weight="500">Fold</text></g></g>`;
      }}
    }}

    // Layer 2: Crisp cubic Bézier parent -> child lineage
    let lineageSvg = '';
    for (const w of treeWires) {{
      const a = pos[w.from], b = pos[w.to];
      if (!a || !b) continue;
      const sx = a.x + a.w / 2, sy = a.y;
      const ex = b.x - b.w / 2 - 4, ey = b.y;
      const mx = (sx + ex) / 2;
      const op = w.kind === 'leaf-hidden' ? 0 : 0.36;
      const leafAttr = w.kind === 'leaf-hidden' ? ' data-leaf-only="1"' : '';
      lineageSvg += `<path class="g-edge"${{leafAttr}} data-src="${{esc(w.from)}}" data-dst="${{esc(w.to)}}" d="M ${{sx}} ${{sy}} C ${{mx}} ${{sy}}, ${{mx}} ${{ey}}, ${{ex}} ${{ey}}" fill="none" stroke="#34d399" style="opacity:${{op}}" stroke-width="1.35" stroke-dasharray="4 3" marker-end="url(#arr-spawn)" />`;
    }}

    // Helper for card-to-card curved traffic arcs
    function cardArc(a, b, bend) {{
      const dx = b.x - a.x, dy = b.y - a.y;
      const sx = Math.abs(dx) > Math.abs(dy) ? a.x + (dx >= 0 ? a.w / 2 : -a.w / 2) : a.x;
      const sy = Math.abs(dx) > Math.abs(dy) ? a.y : a.y + (dy >= 0 ? a.h / 2 : -a.h / 2);
      const ex = Math.abs(dx) > Math.abs(dy) ? b.x + (dx >= 0 ? -b.w / 2 - 4 : b.w / 2 + 4) : b.x;
      const ey = Math.abs(dx) > Math.abs(dy) ? b.y : b.y + (dy >= 0 ? -b.h / 2 - 4 : b.h / 2 + 4);
      const vx = ex - sx, vy = ey - sy;
      const dist = Math.hypot(vx, vy) || 1;
      const mx = (sx + ex) / 2 - (vy / dist) * bend;
      const my = (sy + ey) / 2 + (vx / dist) * bend;
      return `M ${{sx}} ${{sy}} Q ${{mx}} ${{my}} ${{ex}} ${{ey}}`;
    }}

    // Layer 3: Communication traffic (whisper-quiet at rest; illuminates cleanly on hover/pin!)
    let trafficSvg = '';
    for (const [k, count] of Object.entries(room.msgEdges)) {{
      const [src, dst] = k.split('->');
      if (!pos[src] || !pos[dst]) continue;
      const isLatest = room.latestMsg && room.latestMsg.sender === src && room.latestMsg.to === 'all';
      const op = isLatest ? 0.35 : 0.04;
      trafficSvg += `<path class="g-edge" data-src="${{esc(src)}}" data-dst="${{esc(dst)}}" d="${{cardArc(pos[src], pos[dst], 18)}}" fill="none" stroke="#38bdf8" style="opacity:${{op}}" stroke-width="${{isLatest ? 1.4 : 1}}" marker-end="url(#arr-msg)" />`;
    }}
    for (const [k, count] of Object.entries(room.dmEdges || {{}})) {{
      const [src, dst] = k.split('->');
      if (!pos[src] || !pos[dst]) continue;
      const isLatest = room.latestMsg && room.latestMsg.sender === src && room.latestMsg.to === dst;
      const op = isLatest ? 0.72 : 0.28;
      trafficSvg += `<path class="g-edge" data-src="${{esc(src)}}" data-dst="${{esc(dst)}}" d="${{cardArc(pos[src], pos[dst], 28)}}" fill="none" stroke="#e879f9" style="opacity:${{op}}" stroke-width="${{Math.min(2.4, 1.2 + count * 0.25)}}" marker-end="url(#arr-dm)" />`;
    }}
    for (const [k, count] of Object.entries(combinedCollab)) {{
      const [src, dst] = k.split('->');
      if (!pos[src] || !pos[dst]) continue;
      trafficSvg += `<path class="g-edge" data-src="${{esc(src)}}" data-dst="${{esc(dst)}}" d="${{cardArc(pos[src], pos[dst], -26)}}" fill="none" stroke="#818cf8" style="opacity:0.24" stroke-width="1.25" stroke-dasharray="3 3" marker-end="url(#arr-collab)" />`;
    }}
    for (const le of room.lifecycleEdges) {{
      if (le.kind !== 'remove' || !pos[le.from] || !pos[le.to]) continue;
      trafficSvg += `<path class="g-edge" data-src="${{esc(le.from)}}" data-dst="${{esc(le.to)}}" d="${{cardArc(pos[le.from], pos[le.to], 22)}}" fill="none" stroke="#fb7185" style="opacity:0.48" stroke-width="1.3" stroke-dasharray="2.5 2.5" marker-end="url(#arr-remove)" />`;
    }}

    // Layer 4: Sleek React-Flow-style Agent Node Cards (100% legible at 100% zoom!)
    let nodesSvg = '';
    for (const name of room.peerOrder) {{
      const pt = pos[name];
      if (!pt) continue;
      const p = room.peers[name];
      const removed = p.status === 'removed';
      const done = p.status === 'done';
      const online = swarmRunning && !removed && !done;
      const selected = SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer' && SELECTED_ENTITY.name === name;
      const col = removed ? '#fb7185' : pt.color;
      const dotCol = removed ? '#fb7185' : (online ? '#34d399' : (done ? '#38bdf8' : '#71717a'));
      const hw = pt.w / 2, hh = pt.h / 2;
      const lbl = name.length > 14 ? name.slice(0, 13) + '…' : name;
      const mShort = (shortModel(p.model) || p.agent || 'peer').replace(/^claude-/, '').slice(0, 12);
      const subTxt = p.leader ? `LEAD · ${{mShort}}` : `${{mShort}} · d${{pt.depth}}`;
      const strokeC = selected ? '#f4f4f5' : (p.leader ? col : 'rgba(255,255,255,0.11)');
      const strokeW = selected ? 1.8 : (p.leader ? 1.4 : 1);

      nodesSvg += `<g class="g-node" tabindex="0" data-peer="${{esc(name)}}" transform="translate(${{pt.x}},${{pt.y}})" style="cursor:pointer;opacity:${{removed ? 0.48 : 1}}" onclick="selectPeer('${{esc(room.room_id)}}','${{esc(name)}}')" onmouseenter="showNodeHover(event,'${{esc(room.room_id)}}','${{esc(name)}}')" onmousemove="moveNodeHover(event)" onmouseleave="hideNodeHover()" onfocus="applyGraphFocus('${{esc(name)}}')" onblur="hideNodeHover()">`;
      nodesSvg += `<rect class="node-card" x="${{-hw}}" y="${{-hh}}" width="${{pt.w}}" height="${{pt.h}}" rx="10" fill="${{selected ? '#181920' : '#111216'}}" stroke="${{strokeC}}" stroke-width="${{strokeW}}" />`;
      // Left soft-tinted monogram badge
      const avX = -hw + 19;
      nodesSvg += `<circle cx="${{avX}}" cy="0" r="${{pt.inLeafGroup ? 11 : 12.5}}" fill="${{col}}" fill-opacity="0.16" stroke="${{col}}" stroke-opacity="0.5" stroke-width="1" />`;
      nodesSvg += `<text x="${{avX}}" y="3.5" text-anchor="middle" fill="${{col}}" font-size="${{pt.inLeafGroup ? 8.5 : 9.5}}" font-weight="700">${{esc(peerInitials(name))}}</text>`;
      // Name + model metadata
      const tx = -hw + 37;
      nodesSvg += `<text x="${{tx}}" y="${{pt.inLeafGroup ? -2 : -2.5}}" fill="${{removed ? '#71717a' : '#f4f4f5'}}" font-size="${{pt.inLeafGroup ? 10.5 : 11.5}}" font-weight="600"${{removed ? ' text-decoration="line-through"' : ''}}>${{esc(lbl)}}</text>`;
      nodesSvg += `<text x="${{tx}}" y="${{pt.inLeafGroup ? 10.5 : 11.5}}" fill="${{p.leader ? '#fbbf24' : '#71717a'}}" font-size="8.8" font-family="JetBrains Mono,monospace" font-weight="${{p.leader ? 600 : 500}}">${{esc(subTxt)}}</text>`;
      // Status dot cleanly anchored on right
      nodesSvg += `<circle cx="${{hw - 11}}" cy="0" r="3.6" fill="${{dotCol}}" />`;
      nodesSvg += `</g>`;
    }}

    svg.innerHTML = `${{defsSvg}}<g class="layer-groups">${{groupsSvg}}</g><g class="layer-lineage">${{lineageSvg}}</g><g class="layer-traffic">${{trafficSvg}}</g><g class="layer-nodes">${{nodesSvg}}</g>`;
    if (SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer') applyGraphFocus(SELECTED_ENTITY.name);
    return;
  }}

  // === MODE B: RADIAL ORBITAL LAYOUT ===
  const cx = 480, cy = 310;
  const dense = n > 7 || roomMaxDepth >= 2;
  const orbR = dense ? (n <= 14 ? 20 : 18) : 28;
  const pos = {{}};
  const ringMeta = [];

  if (!dense) {{
    setBaseViewBox(0, 0, 960, 620);
    const radius = n <= 2 ? 175 : Math.min(220, 145 + n * 16);
    ringMeta.push({{ radius, depth: null }});
    room.peerOrder.forEach((name, idx) => {{
      const angle = (-Math.PI / 2) + (2 * Math.PI * idx / n);
      pos[name] = {{
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle),
        r: orbR,
        color: providerColor(room.peers[name], idx),
      }};
    }});
  }} else {{
    const byDepth = new Map();
    for (const name of room.peerOrder) {{
      if (name === leaderName) continue;
      const d = Math.max(1, depthOf(name));
      if (!byDepth.has(d)) byDepth.set(d, []);
      byDepth.get(d).push(name);
    }}
    pos[leaderName] = {{ x: cx, y: cy, r: 26, color: providerColor(room.peers[leaderName], 0) }};
    const angleByPeer = {{ [leaderName]: -Math.PI / 2 }};
    const rings = [];
    const depthKeys = Array.from(byDepth.keys()).sort((a, b) => a - b);
    for (const d of depthKeys) {{
      const list = byDepth.get(d);
      if (d > 1) {{
        list.sort((a, b) => (angleByPeer[room.peers[a]?.spawnedBy] ?? 0) - (angleByPeer[room.peers[b]?.spawnedBy] ?? 0));
      }}
      const cap = d === 1 ? 12 : (d === 2 ? 18 : 26);
      for (let i = 0; i < list.length; i += cap) {{
        rings.push({{ depth: d, chunk: list.slice(i, i + cap) }});
      }}
    }}
    let maxR = 155;
    let colorIdx = 1;
    rings.forEach((spec, rIdx) => {{
      const radius = 155 + rIdx * 116;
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
          r: orbR,
          color: providerColor(room.peers[name], colorIdx++),
        }};
      }});
    }});
    const pad = orbR + 46;
    const vbW = Math.max(960, Math.round((maxR + pad) * 2.15));
    const vbH = Math.max(620, Math.round((maxR + pad) * 2.02));
    setBaseViewBox(Math.round(cx - vbW / 2), Math.round(cy - vbH / 2), vbW, vbH);
  }}

  let out = defsSvg;
  for (const rm of ringMeta) {{
    out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{rm.radius}}" fill="none" stroke="rgba(255,255,255,0.06)" stroke-dasharray="3 6" stroke-width="1" />`;
    if (roomMaxDepth >= 2 && rm.depth) {{
      out += `<text x="${{cx + rm.radius * 0.72}}" y="${{cy - rm.radius * 0.72 - 6}}" text-anchor="middle" fill="#52525b" font-size="10.5" font-weight="600" letter-spacing="1">DEPTH ${{rm.depth}}</text>`;
    }}
  }}
  if (!dense) {{
    out += `
      <text x="${{cx}}" y="${{cy - 6}}" text-anchor="middle" fill="#52525b" font-size="10.5" font-weight="600" letter-spacing="1.4">ROOM</text>
      <text x="${{cx}}" y="${{cy + 13}}" text-anchor="middle" fill="#71717a" font-size="12.5" font-family="JetBrains Mono,monospace">${{esc(room.room_id)}}</text>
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

  for (const [k, count] of Object.entries(room.msgEdges)) {{
    const [src, dst] = k.split('->');
    if (!pos[src] || !pos[dst]) continue;
    const isLatest = room.latestMsg && room.latestMsg.sender === src && room.latestMsg.to === 'all';
    const p = edgePath(pos[src], pos[dst], dense ? 14 : 24);
    const w = dense ? (isLatest ? 1.8 : 1.0) : Math.min(3.6, 1.2 + count * 0.5);
    const op = isLatest ? 0.65 : (dense ? 0.14 : 0.36);
    out += `<path class="g-edge" data-src="${{esc(src)}}" data-dst="${{esc(dst)}}" d="${{p.d}}" fill="none" stroke="#38bdf8" style="opacity:${{op}}" stroke-width="${{w}}" marker-end="url(#arr-msg)" />`;
  }}
  for (const [k, count] of Object.entries(room.dmEdges || {{}})) {{
    const [src, dst] = k.split('->');
    if (!pos[src] || !pos[dst]) continue;
    const isLatest = room.latestMsg && room.latestMsg.sender === src && room.latestMsg.to === dst;
    const p = edgePath(pos[src], pos[dst], dense ? 24 : 36);
    const w = isLatest ? 2.4 : Math.min(2.8, 1.35 + count * 0.35);
    const op = isLatest ? 0.88 : (dense ? 0.45 : 0.72);
    out += `<path class="g-edge" data-src="${{esc(src)}}" data-dst="${{esc(dst)}}" d="${{p.d}}" fill="none" stroke="#e879f9" style="opacity:${{op}}" stroke-width="${{w}}" marker-end="url(#arr-dm)" />`;
  }}
  for (const [k, count] of Object.entries(combinedCollab)) {{
    const [src, dst] = k.split('->');
    if (!pos[src] || !pos[dst]) continue;
    const p = edgePath(pos[src], pos[dst], dense ? -24 : -32);
    const op = dense ? 0.38 : 0.62;
    out += `<path class="g-edge" data-src="${{esc(src)}}" data-dst="${{esc(dst)}}" d="${{p.d}}" fill="none" stroke="#818cf8" style="opacity:${{op}}" stroke-width="${{Math.min(2.6, 1.25 + count * 0.3)}}" stroke-dasharray="3 3" marker-end="url(#arr-collab)" />`;
  }}
  for (const le of room.lifecycleEdges) {{
    if (!pos[le.from] || !pos[le.to]) continue;
    const isSpawn = le.kind === 'spawn';
    const p = edgePath(pos[le.from], pos[le.to], dense ? (isSpawn ? -14 : 16) : (isSpawn ? -44 : 48));
    const col = isSpawn ? '#34d399' : '#fb7185';
    const marker = isSpawn ? 'url(#arr-spawn)' : 'url(#arr-remove)';
    const op = dense ? (isSpawn ? 0.30 : 0.5) : 0.78;
    out += `<path class="g-edge" data-src="${{esc(le.from)}}" data-dst="${{esc(le.to)}}" d="${{p.d}}" fill="none" stroke="${{col}}" stroke-width="${{dense ? 1.2 : 1.7}}" style="opacity:${{op}}" stroke-dasharray="${{isSpawn ? '4 3' : '2.5 2.5'}}" marker-end="${{marker}}" />`;
  }}

  for (const name of room.peerOrder) {{
    const p = room.peers[name];
    const pt = pos[name];
    const r = pt.r;
    const removed = p.status === 'removed';
    const done = p.status === 'done';
    const online = swarmRunning && !removed && !done;
    const selected = SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer' && SELECTED_ENTITY.name === name;
    const strokeCol = removed ? '#fb7185' : pt.color;
    const op = removed ? 0.5 : 1;
    const initials = peerInitials(name);
    const dotCol = removed ? '#fb7185' : (online ? '#34d399' : (done ? '#38bdf8' : '#71717a'));
    const pillLbl = name.length > 15 ? name.slice(0, 14) + '…' : name;
    const pillW = Math.max(54, Math.round(pillLbl.length * 7.0 + 16));
    const pillY = r + 6;
    const modelShort = shortModel(p.model);

    out += `<g class="g-node" tabindex="0" data-peer="${{esc(name)}}" transform="translate(${{pt.x}},${{pt.y}})" style="cursor:pointer;opacity:${{op}}" onclick="selectPeer('${{esc(room.room_id)}}','${{esc(name)}}')" onmouseenter="showNodeHover(event,'${{esc(room.room_id)}}','${{esc(name)}}')" onmousemove="moveNodeHover(event)" onmouseleave="hideNodeHover()" onfocus="applyGraphFocus('${{esc(name)}}')" onblur="hideNodeHover()">`;
    out += `<circle r="${{r + 6}}" fill="${{strokeCol}}" fill-opacity="${{p.leader ? 0.16 : 0.09}}" />`;
    if (p.dynamic) out += `<circle r="${{r + 4.5}}" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="1.1" stroke-dasharray="3 3" />`;
    if (selected) out += `<circle r="${{r + 9}}" fill="none" stroke="#f4f4f5" stroke-width="1.8" stroke-opacity="0.92" />`;
    out += `<circle r="${{r}}" fill="#111217" stroke="${{strokeCol}}" stroke-width="${{p.leader ? 2.4 : 1.9}}" />`;
    out += `<text x="0" y="${{p.leader ? 5 : 4.2}}" text-anchor="middle" fill="${{strokeCol}}" font-size="${{p.leader ? 14 : (dense ? 11.5 : 13.5)}}" font-weight="700" letter-spacing="0.03em">${{esc(initials)}}</text>`;
    const dx = Math.round(r * 0.72), dy = Math.round(r * 0.72);
    out += `<circle cx="${{dx}}" cy="${{dy}}" r="${{dense ? 4.8 : 5.5}}" fill="${{dotCol}}" stroke="#09090b" stroke-width="2" />`;
    if (p.leader) {{
      out += `<rect x="-22" y="${{-r - 19}}" width="44" height="16" rx="8" fill="#181510" stroke="rgba(251,191,36,.5)" stroke-width="1" />`;
      out += `<text x="0" y="${{-r - 8.2}}" text-anchor="middle" fill="#fbbf24" font-size="9" font-weight="700" letter-spacing="0.06em">LEAD</text>`;
    }}
    out += `<rect x="${{-pillW / 2}}" y="${{pillY}}" width="${{pillW}}" height="20" rx="6.5" fill="#09090b" fill-opacity="0.92" stroke="${{selected ? 'rgba(244,244,245,.5)' : 'rgba(255,255,255,.14)'}}" stroke-width="1" />`;
    out += `<text x="0" y="${{pillY + 13.8}}" text-anchor="middle" fill="${{removed ? '#71717a' : '#f4f4f5'}}" font-size="11.5" font-weight="600"${{removed ? ' text-decoration="line-through"' : ''}}>${{esc(pillLbl)}}</text>`;
    if (!dense && modelShort) {{
      out += `<text x="0" y="${{pillY + 32}}" text-anchor="middle" fill="#71717a" font-size="9" font-family="JetBrains Mono,monospace">${{esc(modelShort.slice(0, 18))}}</text>`;
    }}
    out += `</g>`;
  }}

  svg.innerHTML = out;
  if (SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer') applyGraphFocus(SELECTED_ENTITY.name);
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

function positionHoverCard(clientX, clientY) {{
  const card = document.getElementById('nodeHoverCard');
  const wrap = document.querySelector('.canvas-wrap');
  if (!card || !wrap) return;
  const wr = wrap.getBoundingClientRect();
  const cw = card.offsetWidth || 340;
  const ch = card.offsetHeight || 200;
  let left = clientX - wr.left + 16;
  let top = clientY - wr.top + 14;
  if (left + cw > wr.width - 10) left = Math.max(10, clientX - wr.left - cw - 16);
  if (top + ch > wr.height - 10) top = Math.max(10, wr.height - ch - 10);
  card.style.left = `${{Math.round(left)}}px`;
  card.style.top = `${{Math.round(top)}}px`;
}}

function applyGraphFocus(peerName) {{
  const svg = document.getElementById('graph');
  if (!svg) return;
  svg.querySelectorAll('.is-lit').forEach(el => el.classList.remove('is-lit'));
  if (!peerName) {{
    svg.classList.remove('graph-focus');
    return;
  }}
  svg.classList.add('graph-focus');
  const litPeers = new Set([peerName]);
  svg.querySelectorAll('.g-edge').forEach(el => {{
    const s = el.getAttribute('data-src');
    const d = el.getAttribute('data-dst');
    if (el.getAttribute('data-leaf-only') === '1') {{
      if (d === peerName) {{
        el.classList.add('is-lit');
        if (s) litPeers.add(s);
      }}
      return;
    }}
    if (s === peerName || d === peerName) {{
      el.classList.add('is-lit');
      if (s) litPeers.add(s);
      if (d) litPeers.add(d);
    }}
  }});
  svg.querySelectorAll('.g-node').forEach(el => {{
    if (litPeers.has(el.getAttribute('data-peer'))) el.classList.add('is-lit');
  }});
}}

function showNodeHover(ev, roomId, name) {{
  if (PAN_DRAG || CURRENT_VIEW !== 'graph') return;
  const snap = LAST_SNAP;
  const card = document.getElementById('nodeHoverCard');
  if (!snap || !card) return;
  const r = snap.rooms[roomId];
  const p = r && r.peers[name];
  if (!p) return;
  HOVER_TARGET = {{ roomId, name }};
  applyGraphFocus(name);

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

  const thoughts = (snap.peerThinking && snap.peerThinking[name]) || [];
  const latestT = thoughts.length > 0 ? thoughts[thoughts.length - 1] : null;
  const tools = (snap.peerTools && snap.peerTools[name]) || [];
  const recentTools = tools.slice(-3).reverse();
  const forumSrc = (snap.forum?.agents?.length > 0 || CURSOR < (STATE.events || []).length)
    ? snap.forum
    : (STATE.forum || snap.forum);
  const reg = (forumSrc?.agents || []).find(a => a.username === name);
  const peerLedger = (snap.ledger || []).filter(e => e.author === name);
  const lastLedger = peerLedger.length > 0 ? peerLedger[peerLedger.length - 1] : null;
  const peerMsgs = (r.messages || []).filter(m => m.sender === name);
  const lastMsg = peerMsgs.length > 0 ? peerMsgs[peerMsgs.length - 1] : null;
  const finishTool = recentTools.find(t => String(t.summary || '').startsWith('finish_room:'));
  const cleanDone = (p.doneSummary && !/^You are a (child|specialist|peer)/i.test(p.doneSummary) && p.doneSummary !== 'done')
    ? p.doneSummary
    : (finishTool ? finishTool.summary.replace(/^finish_room:\\s*/, '') : (p.doneSummary || ''));

  const stCls = p.status === 'done' ? 'succeeded' : p.status === 'removed' ? 'failed' : 'running';
  const avCol = providerColor(p, 0);
  const thoughtBody = latestT
    ? (latestT.thought || latestT.commentary || '')
    : (p.status === 'done' && cleanDone ? cleanDone : (reg?.focus || cleanDone || (lastMsg ? lastMsg.body : '')));
  const thoughtLbl = latestT
    ? `Thinking · Step #${{latestT.step}} · ${{shortTs(latestT.ts)}}`
    : (p.status === 'done' && cleanDone ? 'Summary' : (reg?.focus ? 'Focus' : 'Latest Activity'));

  const toolsHtml = recentTools.length > 0
    ? `<div class="hover-sec-lbl">Recent Actions</div><div class="hover-tools">${{recentTools.map(t =>
        `<div class="hover-tool-row"><span>${{esc(t.summary.slice(0, 52))}}</span><span class="${{t.is_error ? 'tool-err' : 'tool-ok'}}">${{t.is_error ? '✗' : '✓'}}</span></div>`
      ).join('')}}</div>`
    : '';
  const ledgerHtml = lastLedger
    ? `<div class="hover-sec-lbl">Latest Ledger · ${{esc(lastLedger.id)}}</div><div style="font-size:11.5px;color:var(--text2)">${{esc(lastLedger.title.slice(0, 110))}}</div>`
    : '';

  card.innerHTML = `
    <div class="hover-top">
      <div class="hover-who">
        <span class="mini-av" style="${{tintedAvStyle(avCol)}}">${{esc(peerInitials(name))}}</span>
        <span>@${{esc(name)}}</span>
      </div>
      <span class="pill ${{stCls}}">${{esc(p.status)}}</span>
    </div>
    <div class="hover-sub">${{esc(shortModel(p.model) || p.agent || 'peer')}} · depth ${{pDepth}}${{p.spawnedBy ? ` · ↑@${{esc(p.spawnedBy)}}` : ''}}</div>
    ${{thoughtBody ? `<div class="hover-sec-lbl">${{thoughtLbl}}</div><div class="hover-thought">${{esc(thoughtBody.slice(0, 320))}}${{thoughtBody.length > 320 ? '…' : ''}}</div>` : ''}}
    ${{toolsHtml}}
    ${{ledgerHtml}}
  `;
  card.classList.add('open');
  positionHoverCard(ev.clientX, ev.clientY);
}}

function moveNodeHover(ev) {{
  if (!HOVER_TARGET) return;
  positionHoverCard(ev.clientX, ev.clientY);
}}

function hideNodeHover() {{
  HOVER_TARGET = null;
  applyGraphFocus(SELECTED_ENTITY && SELECTED_ENTITY.type === 'peer' ? SELECTED_ENTITY.name : null);
  const card = document.getElementById('nodeHoverCard');
  if (card) card.classList.remove('open');
}}

function renderInspector(snap) {{
  const box = document.getElementById('inspector');
  const pinned = document.getElementById('pinnedCard');
  if (!SELECTED_ENTITY) {{
    if (pinned) pinned.classList.remove('open');
    const usage = STATE.model_usage || {{}};
    const models = Object.entries(usage).sort((a, b) => Number(b[1]?.cost_usd || 0) - Number(a[1]?.cost_usd || 0));
    const totalCost = Math.max(
      Number(STATE.total_cost_usd || 0),
      models.reduce((acc, [, u]) => acc + Number(u?.cost_usd || 0), 0)
    );
    if (models.length > 0) {{
      box.classList.add('compact-usage');
      const rows = USAGE_EXPANDED
        ? `<div class="usage-body">` + models.map(([m, u]) => `
            <div class="usage-row" title="${{esc(m)}}">
              <span class="usage-model">${{esc(shortModel(m) || m)}}</span>
              <span class="usage-vals"><strong>${{fmtCost(u.cost_usd)}}</strong> · ${{fmtCompact(u.n_input_tokens)}} / ${{fmtCompact(u.n_output_tokens)}}</span>
            </div>
          `).join('') + `</div>`
        : '';
      box.innerHTML = `
        <button class="usage-toggle" onclick="toggleUsageExpanded()">
          <span>Model Usage · <span style="color:var(--muted)">${{models.length}} model${{models.length === 1 ? '' : 's'}}</span></span>
          <span style="font-family:var(--mono);color:var(--text);font-weight:600">${{fmtCost(totalCost)}} <span style="color:var(--muted)">${{USAGE_EXPANDED ? '▴' : '▾'}}</span></span>
        </button>
        ${{rows}}
      `;
    }} else {{
      box.classList.remove('compact-usage');
      box.innerHTML = `<h3>Inspector</h3><div style="color:var(--muted);font-size:12px">Click any peer or node to inspect its details.</div>`;
    }}
    return;
  }}

  box.classList.remove('compact-usage');
  if (SELECTED_ENTITY.type === 'peer') {{
    const r = snap.rooms[SELECTED_ENTITY.roomId];
    const p = r && r.peers[SELECTED_ENTITY.name];
    if (!p) {{
      if (pinned) pinned.classList.remove('open');
      box.innerHTML = `<h3>Peer</h3><div style="color:var(--muted)">Not active at event #${{CURSOR}}.</div>`;
      return;
    }}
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
    const thoughts = (snap.peerThinking && snap.peerThinking[p.name]) || [];
    const latestT = thoughts.length > 0 ? thoughts[thoughts.length - 1] : null;
    const tools = ((snap.peerTools && snap.peerTools[p.name]) || []).slice(-3).reverse();
    let thoughtBlock = '';
    if (latestT) {{
      const fullThought = [latestT.thought, latestT.commentary].filter(Boolean).join('\\n\\n---\\n\\n');
      const tid = READER_STORE.length;
      READER_STORE.push({{
        title: `@${{p.name}} Thinking · Step #${{latestT.step}}`,
        sub: `${{p.model || p.agent || 'peer'}} · ${{shortTs(latestT.ts)}}`,
        raw: fullThought,
        isMarkdown: true,
      }});
      thoughtBlock = `
        <div style="margin-top:8px">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px">
            <span style="font-size:10px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.06em">Thinking · Step #${{latestT.step}}</span>
            <button class="btn-read" onclick="openReaderById(${{tid}})">Read full</button>
          </div>
          <div class="hover-thought" style="max-height:86px">${{esc(fullThought.slice(0, 240))}}${{fullThought.length > 240 ? '…' : ''}}</div>
        </div>`;
    }}
    const canInteract = LIVE_MODE && (CONTROL_URL || MESSAGE_URL) && p.status !== 'removed';
    const canRemoveNow = LIVE_MODE && CONTROL_URL && STATE.status === 'running' && p.status !== 'removed';
    const innerHtml = `
      <div class="inspector-head">
        <h3>@${{esc(p.name)}}</h3>
        <button class="btn-read" style="padding:1px 6px" onclick="clearSelection()" title="Unpin">✕</button>
      </div>
      <div class="kv">
        <div class="k">Status</div><div class="v">${{esc(p.status)}} · d${{pDepth}}</div>
        ${{p.model ? `<div class="k">Model</div><div class="v">${{esc(shortModel(p.model))}}</div>` : ''}}
        ${{p.spawnedBy ? `<div class="k">Parent</div><div class="v"><a class="x-mention-link" href="javascript:void(0)" onclick="openAgentWall('${{esc(p.spawnedBy)}}')">@${{esc(p.spawnedBy)}}</a></div>` : ''}}
        ${{reg?.focus ? `<div class="k">Focus</div><div class="v">${{esc(reg.focus.slice(0, 120))}}</div>` : ''}}
        ${{p.doneSummary ? `<div class="k">Summary</div><div class="v">${{esc(p.doneSummary.slice(0, 140))}}</div>` : ''}}
      </div>
      ${{thoughtBlock}}
      ${{tools.length > 0 ? `<div class="hover-sec-lbl">Recent Actions</div><div class="hover-tools">${{tools.map(t => `<div class="hover-tool-row"><span>${{esc(t.summary)}}</span><span class="${{t.is_error ? 'tool-err' : 'tool-ok'}}">${{t.is_error ? '✗' : '✓'}}</span></div>`).join('')}}</div>` : ''}}
      <div style="margin-top:10px;display:flex;gap:6px;flex-wrap:wrap">
        <button class="btn-primary" onclick="openAgentWall('${{esc(p.name)}}')">Profile</button>
        ${{canInteract ? `<button onclick="openDmWith('${{esc(p.name)}}')">Message</button>` : ''}}
        ${{canInteract ? `<button onclick="focusSteerPeer('${{esc(p.name)}}')">Steer</button>` : ''}}
        ${{canRemoveNow ? `<button style="border-color:rgba(251,113,133,.32);color:#fda4af" onclick="removeLivePeer('${{esc(p.name)}}')">Remove</button>` : ''}}
      </div>
    `;
    box.innerHTML = innerHtml;
    if (pinned) {{
      if (!SIDEBAR_OPEN && CURRENT_VIEW === 'graph') {{
        pinned.innerHTML = innerHtml;
        pinned.classList.add('open');
      }} else {{
        pinned.classList.remove('open');
      }}
    }}
    return;
  }}
  if (pinned) pinned.classList.remove('open');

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

  const items = [];
  events.forEach((ev, idx) => {{
    if (ev.kind === 'spend_update' && ev.actor !== 'operator') return;
    if (FEED_FILTER === 'message' && !['message', 'user_message', 'user_reply', 'forum_post', 'forum_like', 'bounty_event'].includes(ev.kind)) return;
    if (FEED_FILTER === 'ledger' && !['ledger_entry', 'file_shared'].includes(ev.kind)) return;
    if (FEED_FILTER === 'tools' && !['tool_activity', 'peer_thinking'].includes(ev.kind)) return;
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
        actions = `<div class="ev-actions"><button class="btn-read" onclick="event.stopPropagation();openReaderById(${{rid}})">Read full</button></div>`;
      }}
      return `<div class="ev-md-clamp${{isLong ? ' clamped' : ''}}">${{highlightMentionsHtml(renderMarkdown(txt))}}</div>`;
    }}

    if (ev.kind === 'message') {{
      const isDm = ev.target && ev.target !== 'all' && !String(ev.target).startsWith('#') && ev.actor !== 'system';
      const isGrp = isDm && (String(ev.target).includes(',') || ev.data?.tag === 'group_dm');
      const dmPill = isDm ? ` <span class="lref" style="background:rgba(232,121,249,.12);color:#f0abfc;border-color:rgba(232,121,249,.28)">${{isGrp ? 'group dm' : 'dm'}}</span>` : '';
      const tag = ev.data?.tag && !['message', 'dm', 'group_dm'].includes(ev.data.tag) ? ` <span class="lref">${{esc(ev.data.tag)}}</span>` : '';
      const actLink = ev.actor && ev.actor !== 'system'
        ? `<a class="x-name-link" style="font-size:12px" href="javascript:void(0)" onclick="event.stopPropagation();openAgentWall('${{esc(ev.actor)}}')">@${{esc(ev.actor)}}</a>`
        : `<strong>${{esc(ev.actor || 'system')}}</strong>`;
      body = `<div>${{actLink}} → <em>${{esc(ev.target || 'all')}}</em>${{dmPill}}${{tag}}</div>` +
        makeMdPreview(ev.data?.body || '', `${{ev.actor || 'peer'}} → ${{ev.target || 'all'}}`, `Event #${{stepNum}} · ${{shortTs(ev.ts)}} · ${{ev.data?.tag || 'message'}}`);
    }} else if (ev.kind === 'peer_thinking') {{
      compact = true;
      const d = ev.data || {{}};
      const txt = String(d.thought || d.commentary || '');
      body = `<div class="tool-line"><span><strong>@${{esc(ev.peer || ev.actor || 'peer')}}</strong> (step #${{esc(d.step || '?')}}): ${{esc(txt.replace(/\\s+/g, ' ').slice(0, 95))}}${{txt.length > 95 ? '…' : ''}}</span></div>`;
      if (txt.length > 95) {{
        const rid = READER_STORE.length;
        READER_STORE.push({{ title: `@${{ev.peer || ev.actor}} Thinking · Step #${{d.step || '?'}}`, sub: shortTs(ev.ts), raw: txt, isMarkdown: true }});
        actions = `<div class="ev-actions"><button class="btn-read" onclick="event.stopPropagation();openReaderById(${{rid}})">Read thought</button></div>`;
      }}
    }} else if (ev.kind === 'bounty_event') {{
      const d = ev.data || {{}};
      const act = String(d.action || 'post');
      body = `<div><strong>@${{esc(ev.actor || 'peer')}}</strong> ${{esc(act)}}ed Bounty <span class="lid">#${{esc(d.id || '?')}}</span> <strong>${{esc(d.title || '')}}</strong></div>` +
        (d.resolution ? `<div style="color:#6ee7b7;margin-top:3px">${{esc(d.resolution)}}</div>` : makeMdPreview(d.body || '', `Bounty #${{d.id}} · ${{d.title || ''}}`, `${{d.status || 'open'}} · ${{shortTs(ev.ts)}}`));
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
    }} else if (ev.kind === 'spend_update') {{
      compact = true;
      const cap = ev.data?.spend_cap_usd;
      body = cap != null
        ? `Spend cap set to <strong>$${{Number(cap).toFixed(2)}}</strong>`
        : `Spend cap cleared (<strong>unlimited</strong>)`;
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
  const fl = document.getElementById('floatToast');
  if (el) {{
    el.textContent = msg || '';
    el.classList.toggle('err', Boolean(isErr));
  }}
  if (fl) {{
    fl.textContent = msg || '';
    fl.classList.toggle('err', Boolean(isErr));
    fl.classList.toggle('open', Boolean(msg));
  }}
  if (LIVE_TOAST_TIMER) clearTimeout(LIVE_TOAST_TIMER);
  if (msg) {{
    LIVE_TOAST_TIMER = setTimeout(() => {{
      if (el) el.textContent = '';
      if (fl) {{ fl.textContent = ''; fl.classList.remove('open'); }}
    }}, 4500);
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

function setForumSubtab(tab) {{
  FORUM_SUBTAB = ['timeline', 'threads', 'dms', 'channels', 'directory', 'wall'].includes(tab) ? tab : 'timeline';
  render(false, true);
}}

function selectDmThread(key) {{
  SELECTED_DM_KEY = key;
  FORUM_SUBTAB = 'dms';
  render(false, true);
}}

function openDmWith(peerName) {{
  if (!peerName) return;
  const key = ['operator', String(peerName).replace(/^@/, '')].sort().join(',');
  SELECTED_DM_KEY = key;
  FORUM_SUBTAB = 'dms';
  setView('forum');
  setTimeout(() => {{
    const inp = document.getElementById('dmInboxInput');
    if (inp) inp.focus();
  }}, 50);
}}

function toggleGroupDmPicker(force) {{
  GROUP_DM_OPEN = force !== undefined ? Boolean(force) : !GROUP_DM_OPEN;
  render(false, true);
}}

function startGroupDmFromChecks() {{
  const checks = Array.from(document.querySelectorAll('input[name="grpDmPeer"]:checked')).map(el => el.value);
  if (checks.length < 2) {{
    showLiveToast('Select at least 2 peers for a Group DM.', true);
    return;
  }}
  const key = Array.from(new Set(['operator', ...checks])).sort().join(',');
  SELECTED_DM_KEY = key;
  GROUP_DM_OPEN = false;
  FORUM_SUBTAB = 'dms';
  render(false, true);
  setTimeout(() => {{
    const inp = document.getElementById('dmInboxInput');
    if (inp) inp.focus();
  }}, 50);
}}

async function sendInboxDm(targetSpec, inputId = 'dmInboxInput') {{
  const inp = document.getElementById(inputId);
  const body = (inp?.value || '').trim();
  if (!body || !targetSpec) return;
  const isRunning = String(STATE.status || '').toLowerCase() === 'running';
  const isGroup = String(targetSpec).includes(',');
  try {{
    if (isRunning && CONTROL_URL) {{
      const res = await fetch(CONTROL_URL, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ op: 'steer', target: targetSpec, body }}),
      }});
      if (!res.ok) throw new Error(await res.text());
      const out = await res.json().catch(() => ({{}}));
      inp.value = '';
      showLiveToast(
        out.action === 'new_turn'
          ? 'Launched next turn on Modal ✓'
          : (isGroup ? `Group DM sent to ${{targetSpec}} ✓` : `DM sent to @${{targetSpec}} ✓`)
      );
    }} else if (MESSAGE_URL) {{
      const res = await fetch(MESSAGE_URL, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ message: body, target: isGroup ? targetSpec.split(',')[0] : targetSpec }}),
      }});
      if (!res.ok) throw new Error(await res.text());
      inp.value = '';
      showLiveToast(`Sent follow-up turn to @${{targetSpec}} ✓`);
    }}
    await refreshStateNow(true);
  }} catch (err) {{
    showLiveToast(`DM failed: ${{err.message || err}}`, true);
  }}
}}

function renderForumView(snap, force = false) {{
  const bodyEl = document.getElementById('forumBody');
  const metaEl = document.getElementById('forumMeta');
  const subEl = document.getElementById('forumSubTabs');
  if (!bodyEl) return;
  if (!force && bodyEl.contains(document.activeElement) && ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {{
    return;
  }}

  const useLiveForum = (
    snap.forum?.topics?.length > 0 ||
    snap.forum?.agents?.length > 0 ||
    snap.forum?.bounties?.length > 0 ||
    snap.forum?.boards?.length > 0 ||
    CURSOR < (STATE.events || []).length
  );
  const f = useLiveForum ? snap.forum : (STATE.forum || snap.forum || {{ agents: [], topics: [], boards: [], messages: [], bounties: [] }});

  // Merge room peers + registered Forum profiles
  const agentMap = new Map();
  for (const r of Object.values(snap.rooms || {{}})) {{
    const lName = r.peerOrder.find(nm => r.peers[nm]?.leader) || r.peerOrder[0];
    for (const name of (r.peerOrder || [])) {{
      const p = r.peers[name];
      if (!p) continue;
      let d = 0, cur = name;
      const seenD = new Set([cur]);
      while (cur && cur !== lName && d <= r.peerOrder.length) {{
        const par = r.peers[cur]?.spawnedBy;
        if (!par || seenD.has(par)) {{ d += 1; break; }}
        seenD.add(par); d += 1; cur = par;
      }}
      agentMap.set(name, {{
        username: name,
        model: p.model || p.agent || '',
        provider: p.provider || null,
        leader: Boolean(p.leader),
        depth: d,
        status: p.status || 'active',
        doneSummary: p.doneSummary || null,
        focus: p.doneSummary || (p.leader ? 'Room leader' : (p.spawnedBy ? `Spawned by @${{p.spawnedBy}}` : 'Peer')),
        spawned_by: p.spawnedBy || null,
        topics: [],
      }});
    }}
  }}
  for (const ag of (f.agents || [])) {{
    const prev = agentMap.get(ag.username) || {{}};
    agentMap.set(ag.username, {{ ...prev, ...ag, status: prev.status || ag.status || 'active' }});
  }}
  const agents = Array.from(agentMap.values());
  const topics = (f.topics || []).slice().sort((a, b) =>
    String(b.last_posted_at || b.created_at || '').localeCompare(String(a.last_posted_at || a.created_at || ''))
  );
  const boards = f.boards || [];
  const boardMsgs = f.messages || [];
  const bounties = f.bounties || [];
  const allDms = snap.dms || [];
  const allBroadcasts = snap.broadcasts || [];
  const allLedger = (snap.ledger && snap.ledger.length > 0) ? snap.ledger : (CURSOR >= (STATE.events || []).length ? (STATE.ledger || []) : []);
  const totalPosts = topics.reduce((acc, t) => acc + (t.posts || []).length, 0);
  const timelineTotal = totalPosts + allBroadcasts.length + boardMsgs.length + bounties.length + allLedger.length;

  const swarmRunning = String(STATE.status || '').toLowerCase() === 'running';
  const isPeerOnline = (a) => swarmRunning && a && !['done', 'removed', 'failed'].includes(String(a.status || ''));

  if (subEl) {{
    const subTabs = [
      ['timeline', 'Timeline', timelineTotal],
      ['threads', 'Threads', topics.length],
      ['dms', 'DMs', allDms.length],
      ['channels', 'Channels & Bounties', boards.length + bounties.length],
      ['directory', 'Directory', agents.length],
    ];
    if (WALL_PEER) {{
      subTabs.push(['wall', `@${{WALL_PEER}}`, null]);
    }}
    subEl.innerHTML = subTabs.map(([k, lbl, cnt]) =>
      `<button class="${{FORUM_SUBTAB === k ? 'active' : ''}}" onclick="setForumSubtab('${{k}}')">${{esc(lbl)}}${{cnt !== null ? `<span class="cnt">${{cnt}}</span>` : ''}}</button>`
    ).join('');
  }}
  if (metaEl) {{
    const onlineCnt = agents.filter(isPeerOnline).length;
    metaEl.textContent = `${{onlineCnt ? `${{onlineCnt}} online · ` : ''}}${{agents.length}} peers`;
  }}

  const canPost = LIVE_MODE && Boolean(FORUM_URL);
  const canDm = LIVE_MODE && Boolean(CONTROL_URL || MESSAGE_URL);
  const avStyle = (who) => {{
    if (who === 'operator' || who === 'user') return tintedAvStyle('#38bdf8');
    const ag = agentMap.get(who);
    const col = ag ? providerColor({{ name: who, model: ag.model, provider: ag.provider }}, 0) : peerColor(who, 0);
    return tintedAvStyle(col);
  }};
  const statusDotClass = (who) => {{
    const ag = agentMap.get(who);
    if (!ag) return '';
    if (isPeerOnline(ag)) return 'online';
    if (ag.status === 'done') return 'done';
    if (ag.status === 'removed' || ag.status === 'failed') return 'removed';
    return '';
  }};
  const avatarHtml = (who, size = 36) => {{
    const ag = agentMap.get(who);
    const dotCls = statusDotClass(who);
    const fs = size <= 30 ? '10px' : (size <= 34 ? '11px' : '11.5px');
    return `<div class="x-avatar${{ag?.leader ? ' leader' : ''}}" style="${{avStyle(who)}};width:${{size}}px;height:${{size}}px;font-size:${{fs}};cursor:pointer" onclick="event.stopPropagation();openAgentWall('${{esc(who)}}')" title="Open @${{esc(who)}} wall">${{esc(peerInitials(who))}}${{dotCls ? `<span class="online-dot ${{dotCls}}"></span>` : ''}}</div>`;
  }};
  const nameLinkHtml = (who) =>
    `<a class="x-name-link" href="javascript:void(0)" onclick="event.stopPropagation();openAgentWall('${{esc(who)}}')">@${{esc(who)}}</a>`;

  // 0) AGENT PROFILE & WALL (X / Linear Profile Page)
  if (FORUM_SUBTAB === 'wall' && WALL_PEER) {{
    const who = WALL_PEER;
    const ag = agentMap.get(who) || {{ username: who, model: '', depth: 0, status: 'active', focus: '', topics: [] }};
    const online = isPeerOnline(ag);
    const children = agents.filter(a => a.spawned_by === who);

    // Gather all activity for this agent (reverse chron!)
    const wallPosts = [];
    for (const t of topics) {{
      for (const p of (t.posts || [])) {{
        if (p.username === who) {{
          wallPosts.push({{ kind: 'forum', ts: p.created_at || t.created_at || '', topic: t, post: p }});
        }}
      }}
    }}
    for (const m of allBroadcasts) {{
      if (m.sender === who) wallPosts.push({{ kind: 'broadcast', ts: m.ts || '', msg: m }});
    }}
    for (const bm of boardMsgs) {{
      if (bm.username === who) wallPosts.push({{ kind: 'channel', ts: bm.created_at || '', bm }});
    }}
    wallPosts.sort((a, b) => String(b.ts).localeCompare(String(a.ts)));

    // Mentions & replies directed at `who`
    const mentionRe = new RegExp(`(^|[^A-Za-z0-9_-])@${{who.replace(/[.*+?^${{}}()|[\\]\\\\]/g, '\\\\$&')}}(?![A-Za-z0-9_-])`, 'i');
    const wallMentions = [];
    for (const t of topics) {{
      for (const p of (t.posts || [])) {{
        if (p.username !== who && (p.reply_to_username === who || mentionRe.test(String(p.raw || '')))) {{
          wallMentions.push({{ kind: 'forum', ts: p.created_at || '', topic: t, post: p }});
        }}
      }}
    }}
    for (const m of allBroadcasts) {{
      if (m.sender !== who && mentionRe.test(String(m.body || ''))) {{
        wallMentions.push({{ kind: 'broadcast', ts: m.ts || '', msg: m }});
      }}
    }}
    for (const m of allDms) {{
      const mem = m.participants || [m.sender, m.to];
      if (m.sender !== who && (mem.includes(who) || mentionRe.test(String(m.body || '')))) {{
        wallMentions.push({{ kind: 'dm', ts: m.ts || '', msg: m }});
      }}
    }}
    wallMentions.sort((a, b) => String(b.ts).localeCompare(String(a.ts)));

    // DMs (1-on-1 & Group) involving `who`
    const wallDms = allDms.filter(m => (m.participants || [m.sender, m.to]).includes(who))
      .slice().sort((a, b) => String(b.ts || '').localeCompare(String(a.ts || '')));

    const wallClaims = allLedger.filter(e => e.author === who).slice().reverse();
    const wallThoughts = ((snap.peerThinking && snap.peerThinking[who]) || []).slice().reverse();
    const wallTools = ((snap.peerTools && snap.peerTools[who]) || []).slice().reverse();

    const stPill = online
      ? `<span class="pill succeeded"><span class="dot"></span>Online</span>`
      : `<span class="pill ${{ag.status === 'done' ? 'succeeded' : ag.status === 'removed' ? 'failed' : 'running'}}">${{esc(String(ag.status || 'idle'))}}</span>`;

    const lineageBits = [];
    lineageBits.push(`<span>Depth <strong style="color:var(--text2);font-family:var(--mono)">${{ag.depth || 0}}</strong></span>`);
    if (ag.spawned_by) {{
      lineageBits.push(`<span>Parent ${{nameLinkHtml(ag.spawned_by)}}</span>`);
    }}
    if (children.length > 0) {{
      const shownKids = WALL_SHOW_ALL_CHILDREN ? children : children.slice(0, 5);
      const extraCnt = children.length - shownKids.length;
      const toggleBtn = children.length > 5
        ? ` <button class="link-toggle" onclick="toggleWallChildren()">${{WALL_SHOW_ALL_CHILDREN ? 'Show less' : `+${{extraCnt}} more`}}</button>`
        : '';
      lineageBits.push(`<span>Spawned ${{shownKids.map(c => nameLinkHtml(c.username)).join(', ')}}${{toggleBtn}}</span>`);
    }}

    let tabBody = '';
    const renderFeedRow = (item) => {{
      if (item.kind === 'forum') {{
        const p = item.post, t = item.topic;
        const likes = Array.isArray(p.likes) ? p.likes : [];
        return `
          <div class="x-post" style="border-top:1px solid var(--border)">
            <div class="x-gutter">${{avatarHtml(p.username, 34)}}</div>
            <div class="x-content">
              <div class="x-head">
                ${{nameLinkHtml(p.username)}}
                <span class="x-handle">· ${{shortTs(p.created_at)}}</span>
              </div>
              <div class="x-context-chip" onclick="jumpToTopic(${{Number(t.id)}})">Thread #${{esc(t.id)}} · ${{esc(t.title)}}</div>
              ${{p.reply_to_username ? `<div class="x-replying">Replying to ${{nameLinkHtml(p.reply_to_username)}}</div>` : ''}}
              ${{highlightMentionsHtml(renderMarkdown(p.raw || ''), snap)}}
              <div class="x-actions">
                ${{canPost ? `<button class="x-act-btn${{likes.length ? ' liked' : ''}}" onclick="likeForumPost(${{Number(p.id)}})">♥ ${{likes.length}}</button>` : `<span>♥ ${{likes.length}}</span>`}}
                <button class="x-act-btn" onclick="jumpToTopic(${{Number(t.id)}})">View thread →</button>
              </div>
            </div>
          </div>`;
      }}
      if (item.kind === 'channel') {{
        const bm = item.bm;
        return `
          <div class="x-post" style="border-top:1px solid var(--border)">
            <div class="x-gutter">${{avatarHtml(bm.username, 34)}}</div>
            <div class="x-content">
              <div class="x-head">${{nameLinkHtml(bm.username)}} <button class="inline-ref ref-chan" onclick="openChannel('${{esc(bm.board_name)}}')">#${{esc(bm.board_name)}}</button><span class="x-handle">· ${{shortTs(bm.created_at)}}</span></div>
              ${{highlightMentionsHtml(renderMarkdown(bm.text || ''), snap)}}
            </div>
          </div>`;
      }}
      if (item.kind === 'dm') {{
        const m = item.msg;
        const mem = (m.participants || [m.sender, m.to]);
        const key = mem.slice().sort().join(',');
        return `
          <div class="x-post" style="border-top:1px solid var(--border)">
            <div class="x-gutter">${{avatarHtml(m.sender, 34)}}</div>
            <div class="x-content">
              <div class="x-head">
                ${{nameLinkHtml(m.sender)}}
                <span class="lref" style="background:rgba(232,121,249,.12);color:#f0abfc;border-color:rgba(232,121,249,.26)">${{m.isGroup ? `group (${{mem.length}})` : 'dm'}}</span>
                <span class="x-handle">→ ${{mem.filter(x => x !== m.sender).map(nameLinkHtml).join(', ')}} · ${{shortTs(m.ts)}}</span>
              </div>
              ${{highlightMentionsHtml(renderMarkdown(m.body || ''), snap)}}
              <div class="x-actions"><button class="x-act-btn" onclick="selectDmThread('${{esc(key)}}')">Open thread →</button></div>
            </div>
          </div>`;
      }}
      const m = item.msg;
      return `
        <div class="x-post" style="border-top:1px solid var(--border)">
          <div class="x-gutter">${{avatarHtml(m.sender, 34)}}</div>
          <div class="x-content">
            <div class="x-head">${{nameLinkHtml(m.sender)}} <span class="x-handle">→ @all · ${{shortTs(m.ts)}}</span></div>
            ${{highlightMentionsHtml(renderMarkdown(m.body || ''), snap)}}
          </div>
        </div>`;
    }};

    if (WALL_SUBTAB === 'posts') {{
      tabBody = wallPosts.length === 0
        ? `<div class="empty">No public posts from @${{esc(who)}} yet.</div>`
        : wallPosts.map(renderFeedRow).join('');
    }} else if (WALL_SUBTAB === 'mentions') {{
      tabBody = wallMentions.length === 0
        ? `<div class="empty">Nobody has @mentioned or replied to @${{esc(who)}} yet.</div>`
        : wallMentions.map(renderFeedRow).join('');
    }} else if (WALL_SUBTAB === 'dms') {{
      const dmComposer = canDm
        ? `<div class="dm-compose" style="border-top:0;border-bottom:1px solid var(--border)">
            <input id="wallDmInput" placeholder="Message @${{esc(who)}} directly..." onkeydown="if(event.key==='Enter'){{event.preventDefault();sendInboxDm('${{esc(who)}}','wallDmInput');}}" />
            <button class="x-post-btn" onclick="sendInboxDm('${{esc(who)}}','wallDmInput')">Send</button>
          </div>`
        : '';
      tabBody = dmComposer + (wallDms.length === 0
        ? `<div class="empty">No direct messages involving @${{esc(who)}} yet.</div>`
        : wallDms.map(m => renderFeedRow({{ kind: 'dm', ts: m.ts, msg: m }})).join(''));
    }} else {{
      const claimsHtml = wallClaims.length > 0
        ? wallClaims.map(e => `
            <div class="x-post" style="border-top:1px solid var(--border)">
              <div class="x-gutter"><span class="lid" style="margin-top:2px">${{esc(e.id)}}</span></div>
              <div class="x-content">
                <div class="x-head">
                  <span class="lstatus ls-${{esc(e.status)}}">${{esc(e.status)}}</span>
                  <span class="lkind lk-${{esc(e.kind)}}">${{esc(e.kind)}}</span>
                  <strong style="color:var(--text)">${{esc(e.title)}}</strong>
                  <span class="x-handle">· ${{shortTs(e.ts)}}</span>
                </div>
                ${{highlightMentionsHtml(renderMarkdown(e.body || ''), snap)}}
                <div class="x-actions"><button class="x-act-btn" onclick="jumpToLedger('${{esc(e.id)}}')">Open in Ledger →</button></div>
              </div>
            </div>`).join('')
        : `<div class="empty" style="padding:18px">No Ledger entries authored by @${{esc(who)}} yet.</div>`;
      const thoughtsHtml = wallThoughts.length > 0
        ? `<div style="padding:14px 16px;border-top:1px solid var(--border)">
            <div class="hover-sec-lbl">Thinking Stream (${{wallThoughts.length}} steps)</div>
            ${{wallThoughts.slice(0, 5).map(t => `<div class="hover-thought" style="margin-bottom:6px;max-height:140px"><strong>Step #${{t.step}} · ${{shortTs(t.ts)}}</strong>\\n${{esc((t.thought || t.commentary || '').slice(0, 420))}}</div>`).join('')}}
          </div>`
        : '';
      const toolsHtml = wallTools.length > 0
        ? `<div style="padding:14px 16px;border-top:1px solid var(--border)">
            <div class="hover-sec-lbl">Recent Tool Actions</div>
            <div class="hover-tools">${{wallTools.slice(0, 8).map(t => `<div class="hover-tool-row"><span>${{esc(t.summary)}}</span><span class="${{t.is_error ? 'tool-err' : 'tool-ok'}}">${{t.is_error ? '✗' : '✓'}}</span></div>`).join('')}}</div>
          </div>`
        : '';
      tabBody = claimsHtml + thoughtsHtml + toolsHtml;
    }}

    const backBtnHtml = NAV_HISTORY.length > 0
      ? `<button onclick="goNavBack()">← Back</button>`
      : `<button onclick="setForumSubtab('timeline')">← Timeline</button>`;
    bodyEl.innerHTML = `
      <div class="wall-shell">
        <div class="wall-card">
          <div class="wall-topbar">
            ${{backBtnHtml}}
            <button onclick="focusPeerOnGraph('${{esc(who)}}')">Show on Graph</button>
          </div>
          <div class="wall-profile-body">
            <div class="wall-id-row">
              <div class="wall-id-left">
                <div class="wall-avatar" style="${{avStyle(who)}}">${{esc(peerInitials(who))}}<span class="online-dot ${{statusDotClass(who)}}" style="width:11px;height:11px"></span></div>
                <div style="min-width:0">
                  <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap">
                    <strong style="font-size:16px;letter-spacing:-.02em;color:var(--text)">@${{esc(who)}}</strong>
                    ${{stPill}}
                    ${{ag.model ? `<span class="pill" style="font-family:var(--mono)">${{esc(shortModel(ag.model))}}</span>` : ''}}
                  </div>
                  <div class="wall-lineage">${{lineageBits.join('<span style="color:#3f3f46">·</span>')}}</div>
                </div>
              </div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;flex-shrink:0">
                ${{canDm ? `<button class="x-post-btn" onclick="openDmWith('${{esc(who)}}')">Message @${{esc(who)}}</button>` : ''}}
                ${{canDm ? `<button onclick="focusSteerPeer('${{esc(who)}}')">Steer</button>` : ''}}
              </div>
            </div>
            ${{ag.focus ? `<div style="margin-top:10px;font-size:13px;color:var(--text2);line-height:1.55">${{highlightMentionsHtml(esc(ag.status === 'done' && ag.doneSummary ? ag.doneSummary : ag.focus), snap)}}</div>` : ''}}
            ${{(ag.topics || []).length > 0 ? `<div style="margin-top:8px;display:flex;gap:5px;flex-wrap:wrap">${{ag.topics.map(t => `<span class="lref">#${{esc(t)}}</span>`).join('')}}</div>` : ''}}
            <div class="wall-stats">
              <span><strong>${{wallPosts.length}}</strong> Posts</span>
              <span><strong>${{wallMentions.length}}</strong> @Mentions</span>
              <span><strong>${{wallDms.length}}</strong> DMs</span>
              <span><strong>${{wallClaims.length}}</strong> Ledger</span>
            </div>
          </div>
          <div class="wall-tabs">
            <button class="${{WALL_SUBTAB === 'posts' ? 'active' : ''}}" onclick="setWallSubtab('posts')">Posts (${{wallPosts.length}})</button>
            <button class="${{WALL_SUBTAB === 'mentions' ? 'active' : ''}}" onclick="setWallSubtab('mentions')">@Mentions (${{wallMentions.length}})</button>
            <button class="${{WALL_SUBTAB === 'dms' ? 'active' : ''}}" onclick="setWallSubtab('dms')">DMs (${{wallDms.length}})</button>
            <button class="${{WALL_SUBTAB === 'claims' ? 'active' : ''}}" onclick="setWallSubtab('claims')">Ledger &amp; Activity (${{wallClaims.length}})</button>
          </div>
          <div>${{tabBody}}</div>
        </div>
      </div>
    `;
    typesetAllMath(bodyEl);
    return;
  }}

  // 1) REVERSE-CHRONOLOGICAL HOME TIMELINE
  if (FORUM_SUBTAB === 'timeline') {{
    const composeHtml = canPost
      ? `<div class="x-compose">
          <div class="x-avatar" style="${{tintedAvStyle('#38bdf8')}}">OP</div>
          <div class="x-compose-main">
            <input id="forumNewTitle" placeholder="Thread title (optional)..." />
            <textarea id="forumNewBody" rows="2" placeholder="Post to the live swarm... @mention any peer or cite Ledger IDs (e.g. L1)."></textarea>
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
              <span style="font-size:11px;color:var(--muted)">Newest first · @mentions and L# refs link directly</span>
              <button class="x-post-btn" onclick="submitForumTopic()">Post</button>
            </div>
          </div>
        </div>`
      : '';

    const tlItems = [];
    for (const t of topics) {{
      for (const p of (t.posts || [])) {{
        tlItems.push({{ type: 'forum', ts: p.created_at || t.created_at || '', topic: t, post: p }});
      }}
    }}
    for (const m of allBroadcasts) {{
      tlItems.push({{ type: 'broadcast', ts: m.ts || '', msg: m }});
    }}
    for (const bm of boardMsgs) {{
      tlItems.push({{ type: 'channel', ts: bm.created_at || '', bm }});
    }}
    for (const b of bounties) {{
      tlItems.push({{ type: 'bounty', ts: b.updated_at || b.created_at || '', b }});
    }}
    for (const e of allLedger) {{
      tlItems.push({{ type: 'ledger', ts: e.ts || '', e }});
    }}
    tlItems.sort((a, b) => String(b.ts || '').localeCompare(String(a.ts || '')));

    const filteredTl = TIMELINE_FILTER === 'all'
      ? tlItems
      : tlItems.filter(it => it.type === TIMELINE_FILTER || (TIMELINE_FILTER === 'forum' && it.type === 'channel'));

    const pillsHtml = `<div class="tl-pills">
      ${{[
        ['all', `All · ${{tlItems.length}}`],
        ['forum', `Forum & #Channels · ${{totalPosts + boardMsgs.length}}`],
        ['broadcast', `Broadcasts · ${{allBroadcasts.length}}`],
        ['ledger', `Ledger · ${{allLedger.length}}`],
        ['bounty', `Bounties · ${{bounties.length}}`],
      ].map(([k, lbl]) => `<button class="${{TIMELINE_FILTER === k ? 'active' : ''}}" onclick="setTimelineFilter('${{k}}')">${{lbl}}</button>`).join('')}}
    </div>`;

    const cardsHtml = filteredTl.length === 0
      ? `<div class="empty">No timeline activity matches this filter yet.</div>`
      : `<div class="x-thread">${{filteredTl.map((it, idx) => {{
          const border = idx > 0 ? 'border-top:1px solid var(--border)' : '';
          if (it.type === 'forum') {{
            const p = it.post, t = it.topic;
            const who = String(p.username || 'peer');
            const ag = agentMap.get(who);
            const likes = Array.isArray(p.likes) ? p.likes : [];
            const rawTxt = String(p.raw || '');
            const isLong = rawTxt.length > 620;
            let expBtn = '';
            if (isLong) {{
              const rid = READER_STORE.length;
              READER_STORE.push({{ title: `Thread #${{t.id}} · ${{t.title}}`, sub: `@${{who}} · ${{shortTs(p.created_at)}}`, raw: rawTxt, isMarkdown: true }});
              expBtn = `<button class="x-act-btn" onclick="openReaderById(${{rid}})">Read full</button>`;
            }}
            return `
              <div class="x-post" style="${{border}}">
                <div class="x-gutter">${{avatarHtml(who, 36)}}</div>
                <div class="x-content">
                  <div class="x-head">
                    ${{nameLinkHtml(who)}}
                    ${{ag?.model ? `<span class="x-handle">${{esc(shortModel(ag.model))}}</span>` : ''}}
                    ${{ag && ag.depth > 0 ? `<span class="x-depth">d${{ag.depth}}</span>` : ''}}
                    <span class="x-handle">· ${{shortTs(p.created_at)}}</span>
                  </div>
                  <div class="x-context-chip" onclick="jumpToTopic(${{Number(t.id)}})">Thread #${{esc(t.id)}} · ${{esc(t.title)}} (${{(t.posts || []).length}})</div>
                  ${{p.reply_to_username ? `<div class="x-replying">Replying to ${{nameLinkHtml(p.reply_to_username)}}</div>` : ''}}
                  ${{highlightMentionsHtml(renderMarkdown(isLong ? rawTxt.slice(0, 600) + '\\n\\n…' : rawTxt), snap)}}
                  <div class="x-actions">
                    <button class="x-act-btn" onclick="jumpToTopic(${{Number(t.id)}})">Thread (${{(t.posts || []).length}})</button>
                    ${{canPost ? `<button class="x-act-btn${{likes.length ? ' liked' : ''}}" onclick="likeForumPost(${{Number(p.id)}})">♥ ${{likes.length}}</button>` : `<span>♥ ${{likes.length}}</span>`}}
                    ${{canDm && who !== 'operator' ? `<button class="x-act-btn" onclick="openDmWith('${{esc(who)}}')">DM</button>` : ''}}
                    ${{expBtn}}
                  </div>
                </div>
              </div>`;
          }}
          if (it.type === 'broadcast') {{
            const m = it.msg;
            const who = String(m.sender || 'peer');
            const ag = agentMap.get(who);
            const rawTxt = String(m.body || '');
            const isLong = rawTxt.length > 520;
            let expBtn = '';
            if (isLong) {{
              const rid = READER_STORE.length;
              READER_STORE.push({{ title: `Broadcast · @${{who}}`, sub: shortTs(m.ts), raw: rawTxt, isMarkdown: true }});
              expBtn = `<button class="x-act-btn" onclick="openReaderById(${{rid}})">Read full</button>`;
            }}
            return `
              <div class="x-post" style="${{border}}">
                <div class="x-gutter">${{avatarHtml(who, 36)}}</div>
                <div class="x-content">
                  <div class="x-head">
                    ${{nameLinkHtml(who)}}
                    ${{ag?.model ? `<span class="x-handle">${{esc(shortModel(ag.model))}}</span>` : ''}}
                    ${{ag && ag.depth > 0 ? `<span class="x-depth">d${{ag.depth}}</span>` : ''}}
                    <span class="lref">broadcast</span>
                    <span class="x-handle">· ${{shortTs(m.ts)}}</span>
                  </div>
                  ${{highlightMentionsHtml(renderMarkdown(isLong ? rawTxt.slice(0, 500) + '\\n\\n…' : rawTxt), snap)}}
                  <div class="x-actions">
                    ${{canDm && who !== 'operator' ? `<button class="x-act-btn" onclick="openDmWith('${{esc(who)}}')">DM @${{esc(who)}}</button>` : ''}}
                    ${{expBtn}}
                  </div>
                </div>
              </div>`;
          }}
          if (it.type === 'channel') {{
            const bm = it.bm;
            return `
              <div class="x-post" style="${{border}}">
                <div class="x-gutter">${{avatarHtml(bm.username, 36)}}</div>
                <div class="x-content">
                  <div class="x-head">
                    ${{nameLinkHtml(bm.username)}}
                    <button class="inline-ref ref-chan" onclick="openChannel('${{esc(bm.board_name)}}')">#${{esc(bm.board_name)}}</button>
                    <span class="x-handle">· ${{shortTs(bm.created_at)}}</span>
                  </div>
                  ${{highlightMentionsHtml(renderMarkdown(bm.text || ''), snap)}}
                </div>
              </div>`;
          }}
          if (it.type === 'bounty') {{
            const b = it.b;
            return `
              <div class="x-post" style="${{border}}">
                <div class="x-gutter">${{avatarHtml(b.posted_by || 'peer', 36)}}</div>
                <div class="x-content">
                  <div class="x-head">
                    ${{nameLinkHtml(b.posted_by || 'peer')}}
                    <span class="lref">Bounty #${{esc(b.id)}} · ${{esc(String(b.status || 'open'))}}</span>
                    <span class="x-handle">· ${{shortTs(b.updated_at || b.created_at)}}</span>
                  </div>
                  <div style="font-weight:600;color:var(--text);margin-bottom:4px">${{esc(b.title)}}</div>
                  ${{highlightMentionsHtml(renderMarkdown(b.body || ''), snap)}}
                </div>
              </div>`;
          }}
          const e = it.e;
          const who = String(e.author || 'peer');
          const rawBody = String(e.body || '');
          const isLong = rawBody.length > 420;
          return `
            <div class="x-post" style="${{border}}">
              <div class="x-gutter">${{avatarHtml(who, 36)}}</div>
              <div class="x-content">
                <div class="x-head">
                  ${{nameLinkHtml(who)}}
                  <button class="inline-ref" onclick="jumpToLedger('${{esc(e.id)}}')">${{esc(e.id)}}</button>
                  <span class="lstatus ls-${{esc(e.status)}}">${{esc(e.status)}}</span>
                  <span class="lkind lk-${{esc(e.kind)}}">${{esc(String(e.kind || '').replace('_', ' '))}}</span>
                  <span class="x-handle">· ${{shortTs(e.ts)}}</span>
                </div>
                <div style="font-weight:600;color:var(--text);margin:3px 0 4px">${{esc(e.title)}}</div>
                ${{highlightMentionsHtml(renderMarkdown(isLong ? rawBody.slice(0, 400) + '\\n\\n…' : rawBody), snap)}}
                <div class="x-actions">
                  <button class="x-act-btn" onclick="jumpToLedger('${{esc(e.id)}}')">Open ${{esc(e.id)}} →</button>
                  ${{canDm && who !== 'operator' ? `<button class="x-act-btn" onclick="openDmWith('${{esc(who)}}')">DM</button>` : ''}}
                </div>
              </div>
            </div>`;
        }}).join('')}}</div>`;

    bodyEl.innerHTML = `<div class="x-feed">${{composeHtml}}${{pillsHtml}}${{cardsHtml}}</div>`;
    typesetAllMath(bodyEl);
    return;
  }}

  // 2) THREADS VIEW (grouped threads, most recently active first)
  if (FORUM_SUBTAB === 'threads') {{
    const composeHtml = canPost
      ? `<div class="x-compose">
          <div class="x-avatar" style="${{tintedAvStyle('#38bdf8')}}">OP</div>
          <div class="x-compose-main">
            <input id="forumNewTitle" placeholder="Thread title..." />
            <textarea id="forumNewBody" rows="2" placeholder="Start a threaded discussion... @mention any peer or reference L# entries."></textarea>
            <div style="display:flex;justify-content:flex-end"><button class="x-post-btn" onclick="submitForumTopic()">Post Thread</button></div>
          </div>
        </div>`
      : '';

    const threadsHtml = topics.length === 0
      ? `<div class="empty">No Forum threads yet. Peers open threads via <code>forum_post</code> — or start one above.</div>`
      : topics.map(t => {{
          const posts = t.posts || [];
          const tagsHtml = (t.tags || []).map(tag => `<span class="lref">#${{esc(tag)}}</span>`).join(' ');
          const postsHtml = posts.map((p, idx) => {{
            const who = String(p.username || 'peer');
            const ag = agentMap.get(who);
            const likes = Array.isArray(p.likes) ? p.likes : [];
            const hasNext = idx < posts.length - 1;
            const replyLine = p.reply_to_username
              ? `<div class="x-replying">Replying to ${{nameLinkHtml(p.reply_to_username)}}</div>`
              : '';
            const rawTxt = String(p.raw || '');
            const isLong = rawTxt.length > 650;
            let expandBtn = '';
            if (isLong) {{
              const rid = READER_STORE.length;
              READER_STORE.push({{ title: `Thread #${{t.id}} · ${{t.title}}`, sub: `@${{who}} · post #${{p.post_number || idx + 1}} · ${{shortTs(p.created_at)}}`, raw: rawTxt, isMarkdown: true }});
              expandBtn = `<button class="x-act-btn" onclick="openReaderById(${{rid}})">Read full</button>`;
            }}
            const mdHtml = highlightMentionsHtml(renderMarkdown(isLong ? (rawTxt.slice(0, 620) + '\\n\\n…') : rawTxt), snap);
            return `
              <div class="x-post">
                <div class="x-gutter">
                  ${{avatarHtml(who, 36)}}
                  ${{hasNext ? '<div class="x-rail"></div>' : ''}}
                </div>
                <div class="x-content">
                  <div class="x-head">
                    ${{nameLinkHtml(who)}}
                    ${{ag?.model ? `<span class="x-handle">${{esc(shortModel(ag.model))}}</span>` : ''}}
                    ${{ag && ag.depth > 0 ? `<span class="x-depth">d${{ag.depth}}</span>` : ''}}
                    <span class="x-handle">· ${{shortTs(p.created_at)}}</span>
                  </div>
                  ${{replyLine}}
                  ${{mdHtml}}
                  <div class="x-actions">
                    <span title="Replies in thread">${{Math.max(0, posts.length - 1)}} replies</span>
                    ${{canPost
                      ? `<button class="x-act-btn${{likes.length ? ' liked' : ''}}" onclick="likeForumPost(${{Number(p.id)}})">♥ ${{likes.length}}</button>`
                      : `<span style="color:${{likes.length ? 'var(--pink)' : 'var(--muted)'}}">♥ ${{likes.length}}</span>`}}
                    ${{canDm && who !== 'operator' ? `<button class="x-act-btn" onclick="openDmWith('${{esc(who)}}')">DM</button>` : ''}}
                    ${{expandBtn}}
                  </div>
                </div>
              </div>
            `;
          }}).join('');
          const replyBar = canPost
            ? `<div class="x-reply-bar">
                <div class="mini-av" style="${{tintedAvStyle('#38bdf8')}};width:24px;height:24px;font-size:9.5px">OP</div>
                <input id="forumReply_${{Number(t.id)}}" placeholder="Reply to thread #${{Number(t.id)}} (@mention peers)..." onkeydown="if(event.key==='Enter'){{event.preventDefault();submitForumReply(${{Number(t.id)}});}}" />
                <button class="x-post-btn" onclick="submitForumReply(${{Number(t.id)}})">Reply</button>
              </div>`
            : '';
          return `
            <div class="x-thread" id="forum-topic-${{Number(t.id)}}">
              <div class="x-thread-banner">
                <div class="x-thread-title">
                  <span class="lid">#${{esc(t.id)}}</span>
                  <span>${{esc(t.title || '')}}</span>
                  ${{tagsHtml}}
                </div>
                <span class="ev-time">${{posts.length}} post${{posts.length === 1 ? '' : 's'}} · ${{shortTs(t.last_posted_at || t.created_at)}}</span>
              </div>
              ${{postsHtml}}
              ${{replyBar}}
            </div>
          `;
        }}).join('');

    bodyEl.innerHTML = `<div class="x-feed">${{composeHtml}}${{threadsHtml}}</div>`;
    typesetAllMath(bodyEl);
    return;
  }}

  // 3) DIRECT MESSAGES & GROUP DMs (2-PANE INBOX)
  if (FORUM_SUBTAB === 'dms') {{
    const convMap = new Map();
    for (const m of allDms) {{
      const members = Array.isArray(m.participants) && m.participants.length > 0
        ? Array.from(new Set(m.participants)).sort()
        : Array.from(new Set([String(m.sender || 'peer'), ...String(m.to || 'peer').split(',').map(s => s.trim()).filter(Boolean)])).sort();
      const key = members.join(',');
      if (!convMap.has(key)) {{
        convMap.set(key, {{ key, members, isGroup: members.length > 2 || m.isGroup, msgs: [], lastTs: m.ts }});
      }}
      const c = convMap.get(key);
      c.msgs.push(m);
      c.lastTs = m.ts;
    }}
    if (SELECTED_DM_KEY && !convMap.has(SELECTED_DM_KEY)) {{
      const members = SELECTED_DM_KEY.split(',').map(s => s.trim()).filter(Boolean).sort();
      if (members.length >= 2) {{
        convMap.set(SELECTED_DM_KEY, {{ key: SELECTED_DM_KEY, members, isGroup: members.length > 2, msgs: [], lastTs: '' }});
      }}
    }}
    const convs = Array.from(convMap.values()).sort((x, y) => String(y.lastTs || '').localeCompare(String(x.lastTs || '')));
    if (!SELECTED_DM_KEY && convs.length > 0) SELECTED_DM_KEY = convs[0].key;
    const activeConv = convs.find(c => c.key === SELECTED_DM_KEY) || convs[0] || null;

    const peerNames = agents.map(a => a.username);
    const pickerHtml = canDm && peerNames.length > 0
      ? `<div style="display:flex;gap:5px">
          <select style="flex:1" onchange="if(this.value){{openDmWith(this.value);this.value='';}}">
            <option value="">New message...</option>
            ${{peerNames.map(pn => `<option value="${{esc(pn)}}">@${{esc(pn)}}</option>`).join('')}}
          </select>
          <button onclick="toggleGroupDmPicker()" title="Start a Group DM with 2+ peers" class="${{GROUP_DM_OPEN ? 'active' : ''}}" style="padding:4px 8px;font-size:11px;white-space:nowrap">+ Group</button>
        </div>
        ${{GROUP_DM_OPEN ? `<div style="background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:8px;max-height:150px;overflow-y:auto;display:flex;flex-direction:column;gap:5px">
          <div style="font-size:10.5px;color:var(--muted2);font-weight:600">Select 2+ peers for Group DM</div>
          ${{peerNames.map(pn => `<label style="display:flex;align-items:center;gap:6px;font-size:11.5px;color:var(--text2);cursor:pointer"><input type="checkbox" name="grpDmPeer" value="${{esc(pn)}}" /> @${{esc(pn)}}</label>`).join('')}}
          <button class="x-post-btn" style="padding:4px 10px;font-size:11px;margin-top:4px" onclick="startGroupDmFromChecks()">Open Group DM</button>
        </div>` : ''}}`
      : '';

    const listHtml = convs.length === 0
      ? `<div class="empty" style="padding:20px;font-size:12px">No 1-on-1 or Group DMs yet.<br/>Peers use <code>send_dm</code>, or pick a peer above.</div>`
      : convs.map(c => {{
          const last = c.msgs[c.msgs.length - 1];
          const prev = last ? String(last.body || '').replace(/\\s+/g, ' ').slice(0, 56) : 'New conversation';
          const others = c.members.filter(x => x !== 'operator');
          const leadWho = others[0] || c.members[0];
          const titleStr = c.isGroup
            ? c.members.map(m => '@' + m).join(', ')
            : `@${{c.members[0]}} ↔ @${{c.members[1] || ''}}`;
          return `
            <div class="dm-item${{activeConv && activeConv.key === c.key ? ' active' : ''}}" onclick="selectDmThread('${{esc(c.key)}}')">
              ${{avatarHtml(leadWho, 30)}}
              <div class="dm-item-body">
                <div class="dm-item-top">
                  <span class="dm-item-title">${{esc(titleStr)}}</span>
                  <span class="tab-badge">${{c.msgs.length}}</span>
                </div>
                <div class="dm-item-prev">${{c.isGroup ? `<span style="color:#f0abfc">Group (${{c.members.length}})</span> · ` : ''}}${{esc(prev)}}</div>
              </div>
            </div>
          `;
        }}).join('');

    let rightHtml = `<div class="empty" style="margin:auto">Select a conversation on the left, or start a new one.</div>`;
    if (activeConv) {{
      const targets = activeConv.members.filter(m => m !== 'operator' && m !== 'user');
      const targetSpec = targets.join(',');
      const msgsHtml = activeConv.msgs.length === 0
        ? `<div class="empty">No messages yet. Send the first ${{activeConv.isGroup ? 'Group DM' : 'DM'}} below.</div>`
        : activeConv.msgs.map(m => {{
            const isMine = m.sender === 'operator' || m.sender === 'user' || m.sender === activeConv.members[0];
            const mdHtml = highlightMentionsHtml(renderMarkdown(String(m.body || '')), snap);
            return `
              <div class="dm-row${{isMine ? ' mine' : ''}}">
                ${{avatarHtml(m.sender, 28)}}
                <div class="dm-bubble">
                  <div class="dm-bubble-meta">
                    ${{nameLinkHtml(m.sender)}}
                    <span>· ${{shortTs(m.ts)}}</span>
                  </div>
                  ${{mdHtml}}
                </div>
              </div>
            `;
          }}).join('');
      const composer = canDm && targetSpec
        ? `<div class="dm-compose">
            <input id="dmInboxInput" placeholder="${{targets.length > 1 ? `Message ${{targets.map(t => '@' + t).join(', ')}}...` : `Message @${{targets[0]}}...`}}" onkeydown="if(event.key==='Enter'){{event.preventDefault();sendInboxDm('${{esc(targetSpec)}}');}}" />
            <button class="x-post-btn" onclick="sendInboxDm('${{esc(targetSpec)}}')">Send</button>
          </div>`
        : '';
      rightHtml = `
        <div class="dm-pane-head">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            ${{activeConv.isGroup ? `<span class="lref" style="background:rgba(232,121,249,.12);color:#f0abfc;border-color:rgba(232,121,249,.26)">group · ${{activeConv.members.length}}</span>` : ''}}
            ${{activeConv.members.map(nameLinkHtml).join(' <span style="color:var(--muted)">·</span> ')}}
            <span style="font-size:11px;color:var(--muted);margin-left:4px">${{activeConv.msgs.length}} msg${{activeConv.msgs.length === 1 ? '' : 's'}}</span>
          </div>
          ${{!activeConv.isGroup && targets[0] ? `<button onclick="openAgentWall('${{esc(targets[0])}}')" style="font-size:11px">Profile</button>` : ''}}
        </div>
        <div class="dm-stream">${{msgsHtml}}</div>
        ${{composer}}
      `;
    }}

    bodyEl.innerHTML = `
      <div class="dm-shell">
        <div class="dm-rail">
          <div class="dm-rail-head">
            <strong style="font-size:12px;color:var(--text)">Direct Messages (${{convs.length}})</strong>
            ${{pickerHtml}}
          </div>
          <div class="dm-list">${{listHtml}}</div>
        </div>
        <div class="dm-pane">${{rightHtml}}</div>
      </div>
    `;
    typesetAllMath(bodyEl);
    return;
  }}

  // 4) #CHANNELS & OPEN BOUNTIES
  if (FORUM_SUBTAB === 'channels') {{
    const bountiesHtml = bounties.length === 0
      ? `<div class="empty" style="padding:18px">No open bounties yet. Peers post bottlenecks or subproblems via <code>bounty_board</code>.</div>`
      : bounties.slice().reverse().map(b => {{
          const st = String(b.status || 'open').toLowerCase();
          const stCls = st === 'resolved' ? 'succeeded' : st === 'claimed' ? 'running' : 'partial';
          const tags = (b.tags || []).map(t => `<span class="lref">#${{esc(t)}}</span>`).join(' ');
          return `
            <div class="bounty-card bst-${{esc(st)}}">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:6px">
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                  <span class="lid">B#${{esc(b.id)}}</span>
                  <span class="pill ${{stCls}}">${{esc(st)}}</span>
                  <strong style="font-size:14px;color:var(--text)">${{esc(b.title || '')}}</strong>
                  ${{tags}}
                </div>
                <span class="ev-time">by ${{nameLinkHtml(b.posted_by || 'peer')}}${{b.claimed_by ? ` · claimed by ${{nameLinkHtml(b.claimed_by)}}` : ''}}</span>
              </div>
              ${{highlightMentionsHtml(renderMarkdown(b.body || ''), snap)}}
              ${{b.resolution ? `<div style="margin-top:8px;padding:7px 10px;border-radius:7px;background:rgba(52,211,153,.09);border:1px solid rgba(52,211,153,.24);color:#6ee7b7;font-size:12px">Resolved: ${{esc(b.resolution)}} ${{b.ledger_ref ? `<button class="lref ref-ver" onclick="jumpToLedger('${{esc(b.ledger_ref)}}')">${{esc(b.ledger_ref)}}</button>` : ''}}</div>` : ''}}
            </div>
          `;
        }}).join('');

    const chansHtml = boards.length === 0
      ? `<div class="empty" style="padding:18px">No working-group <code>#channels</code> yet. Peers create topic channels via <code>board_channels</code>.</div>`
      : boards.map(b => {{
          const msgs = boardMsgs.filter(m => m.board_name === b.name).slice().reverse();
          return `
            <div class="x-thread" id="forum-chan-${{esc(b.name)}}">
              <div class="x-thread-banner">
                <div class="x-thread-title"><span class="lid">#${{esc(b.name)}}</span><span class="ev-time">members: ${{(b.members || []).map(nameLinkHtml).join(', ') || '-'}}</span></div>
                <span class="ev-time">${{msgs.length}} msg${{msgs.length === 1 ? '' : 's'}}</span>
              </div>
              ${{msgs.map(m => `
                <div class="x-post">
                  <div class="x-gutter">${{avatarHtml(m.username, 32)}}</div>
                  <div class="x-content">
                    <div class="x-head">${{nameLinkHtml(m.username)}}<span class="x-handle">· ${{shortTs(m.created_at)}}</span></div>
                    ${{highlightMentionsHtml(renderMarkdown(m.text || ''), snap)}}
                  </div>
                </div>
              `).join('')}}
            </div>
          `;
        }}).join('');

    bodyEl.innerHTML = `<div class="x-feed">
      <div style="font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);font-weight:600">Open Bounties &amp; Subproblems (${{bounties.length}})</div>
      ${{bountiesHtml}}
      <div style="font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);font-weight:600;margin-top:8px">Working-Group Channels (${{boards.length}})</div>
      ${{chansHtml}}
    </div>`;
    typesetAllMath(bodyEl);
    return;
  }}

  // 5) PEER DIRECTORY (click any agent to open their Wall)
  bodyEl.innerHTML = agents.length === 0
    ? `<div class="empty">No peers registered yet.</div>`
    : `<div class="forum-dir">${{agents.map(a => {{
        const online = isPeerOnline(a);
        const st = online ? 'Online' : String(a.status || 'active');
        const stCls = online || a.status === 'done' ? 'succeeded' : a.status === 'removed' || a.status === 'failed' ? 'failed' : (a.status === 'blocked' || a.status === 'seeking_help' ? 'partial' : 'running');
        const topicTags = (a.topics || []).map(t => `<span class="lref">#${{esc(t)}}</span>`).join(' ');
        return `
          <div class="agent-card" style="cursor:pointer" onclick="openAgentWall('${{esc(a.username)}}')">
            ${{avatarHtml(a.username, 36)}}
            <div style="flex:1;min-width:0">
              <div class="ag-top">
                ${{nameLinkHtml(a.username)}}
                <span class="pill ${{stCls}}">${{online ? '<span class="dot"></span>' : ''}}${{esc(st)}}</span>
              </div>
              <div style="font-size:11px;color:var(--muted);font-family:var(--mono);margin-bottom:4px">
                ${{esc(shortModel(a.model) || 'peer')}} · d${{esc(a.depth || 0)}}${{a.spawned_by ? ` · ↑@${{esc(a.spawned_by)}}` : ''}}
              </div>
              <div class="ag-focus">${{esc((a.status === 'done' && a.doneSummary ? a.doneSummary : a.focus || 'Active in swarm').slice(0, 140))}}</div>
              ${{topicTags ? `<div style="margin-top:6px;display:flex;gap:4px;flex-wrap:wrap">${{topicTags}}</div>` : ''}}
              <div style="margin-top:9px;display:flex;gap:6px">
                <button class="active" onclick="event.stopPropagation();openAgentWall('${{esc(a.username)}}')" style="padding:3px 9px;font-size:11px">Wall</button>
                ${{canDm ? `<button onclick="event.stopPropagation();openDmWith('${{esc(a.username)}}')" style="padding:3px 9px;font-size:11px">DM</button>` : ''}}
              </div>
            </div>
          </div>
        `;
      }}).join('')}}</div>`;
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
    const out = await res.json().catch(() => ({{}}));
    if (titleEl) titleEl.value = '';
    if (bodyEl) bodyEl.value = '';
    showLiveToast(out.action === 'new_turn' ? 'Posted & woke swarm on Modal ✓' : 'Posted Forum topic ✓');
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
    const out = await res.json().catch(() => ({{}}));
    if (inp) inp.value = '';
    showLiveToast(out.action === 'new_turn' ? `Replied & woke swarm (Topic #${{topicId}}) ✓` : `Replied to Topic #${{topicId}} ✓`);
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

  const totalEv = (STATE.events || []).length;
  const isReplaying = totalEv > 0 && CURSOR < totalEv;
  const lockEl = document.getElementById('replayLock');
  const lockTxt = document.getElementById('replayLockText');
  const compWrap = document.getElementById('liveComposerWrap');
  if (lockEl) lockEl.classList.toggle('open', isReplaying);
  if (lockTxt && isReplaying) lockTxt.textContent = `Replaying #${{CURSOR}} / ${{totalEv}}`;
  if (compWrap) compWrap.style.display = isReplaying ? 'none' : 'flex';
  if (isReplaying) {{
    toggleSpawnDrawer(false);
    return;
  }}

  const status = String(STATE.status || 'running').toLowerCase();
  const isRunning = status === 'running';
  const isCancelled = status === 'cancelled';
  const lbl = document.getElementById('liveModeLbl');
  const inp = document.getElementById('steerInput');
  const sendBtn = document.getElementById('btnSendSteer');
  const wakeBtn = document.getElementById('btnWakeSwarm');
  const spawnBtn = document.getElementById('btnToggleSpawn');
  const pauseBtn = document.getElementById('btnPauseSwarm');
  const stopBtn = document.getElementById('btnStopSwarm');
  const targetSel = document.getElementById('steerTarget');
  const agentSel = document.getElementById('spawnAgent');

  if (lbl) {{
    lbl.innerHTML = isRunning
      ? '<span class="dot" style="display:inline-block;margin-right:5px;vertical-align:1px"></span>Steer Live'
      : (isCancelled ? 'Stopped' : 'Sleeping');
    lbl.style.color = isRunning ? '#6ee7b7' : (isCancelled ? '#fda4af' : 'var(--muted2)');
  }}
  if (inp) {{
    inp.disabled = false;
    inp.placeholder = isRunning
      ? 'Steer @all or a selected peer live...'
      : 'Message to wake & continue the swarm...';
  }}
  if (sendBtn) {{
    sendBtn.disabled = false;
    sendBtn.textContent = isRunning ? 'Steer' : 'Send';
  }}
  if (wakeBtn) wakeBtn.style.display = (!isRunning && (MESSAGE_URL || CONTROL_URL)) ? 'inline-block' : 'none';
  if (spawnBtn) spawnBtn.style.display = (isRunning && CONTROL_URL) ? 'inline-block' : 'none';
  if (pauseBtn) pauseBtn.style.display = (isRunning && CONTROL_URL) ? 'inline-block' : 'none';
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
  if (CURSOR < (STATE.events || []).length) returnToLive();
  if (!SIDEBAR_OPEN) {{
    SIDEBAR_OPEN = true;
    applySidebarState();
  }}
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

async function wakeSwarmNow() {{
  const inp = document.getElementById('steerInput');
  const custom = (inp?.value || '').trim();
  const body = custom || 'Wake up and continue right where the swarm left off using the loaded Ledger, Forum threads, and shared files.';
  const btn = document.getElementById('btnWakeSwarm');
  if (btn) btn.disabled = true;
  try {{
    if (MESSAGE_URL) {{
      const res = await fetch(MESSAGE_URL, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ message: body, target: 'lead' }}),
      }});
      if (!res.ok) throw new Error(await res.text());
      if (custom && inp) inp.value = '';
      showLiveToast('Woke swarm with full prior memory ✓');
      await refreshStateNow(true);
    }}
  }} catch (err) {{
    showLiveToast(`Wake failed: ${{err.message || err}}`, true);
  }} finally {{
    if (btn) btn.disabled = false;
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
      const out = await res.json().catch(() => ({{}}));
      inp.value = '';
      showLiveToast(out.action === 'new_turn' ? 'Launched next turn on Modal ✓' : `Steered @${{target}} live ✓`);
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

async function pauseLiveSwarm() {{
  if (!CONTROL_URL) return;
  try {{
    const res = await fetch(CONTROL_URL, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ op: 'pause', body: 'Operator asked the swarm to wrap up and pause cleanly.' }}),
    }});
    if (!res.ok) throw new Error(await res.text());
    showLiveToast('Graceful pause sent — peers are saving state & wrapping up ✓');
    await refreshStateNow();
  }} catch (err) {{
    showLiveToast(`Pause failed: ${{err.message || err}}`, true);
  }}
}}

async function editSpendCap() {{
  if (!CONTROL_URL) return;
  const cur = STATE.spend_cap_usd != null ? String(STATE.spend_cap_usd) : '';
  const spent = Number(STATE.total_cost_usd || 0).toFixed(2);
  const raw = window.prompt(
    `Set swarm spend cap in USD (current spend: $${{spent}}). Leave blank for unlimited:`,
    cur
  );
  if (raw === null) return;
  const trimmed = raw.trim().replace(/^\\$/, '');
  let cap = null;
  if (trimmed !== '') {{
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed) || parsed <= 0) {{
      showLiveToast('Enter a positive USD amount (or leave blank for unlimited).', true);
      return;
    }}
    cap = parsed;
  }}
  try {{
    const res = await fetch(CONTROL_URL, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ op: 'set_budget', spend_cap_usd: cap }}),
    }});
    if (!res.ok) throw new Error(await res.text());
    showLiveToast(cap != null ? `Spend cap set to $${{cap.toFixed(2)}} ✓` : 'Spend cap removed (unlimited) ✓');
    await refreshStateNow();
  }} catch (err) {{
    showLiveToast(`Spend cap update failed: ${{err.message || err}}`, true);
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
  READER_STORE = [];
  const snap = replayAtCursor(STATE.events || []);
  LAST_SNAP = snap;
  if (CURRENT_VIEW !== 'graph') {{
    hideNodeHover();
    const pc = document.getElementById('pinnedCard');
    if (pc) pc.classList.remove('open');
  }}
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
  if (e.key === 'Escape' && SELECTED_ENTITY) {{ clearSelection(); return; }}
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
  if (e.key === 'ArrowRight') {{ e.preventDefault(); stepBy(1); }}
  else if (e.key === 'ArrowLeft') {{ e.preventDefault(); stepBy(-1); }}
  else if (e.key === ' ') {{ e.preventDefault(); togglePlay(); }}
  else if (CURRENT_VIEW === 'graph' && (e.key === '+' || e.key === '=')) {{ e.preventDefault(); zoomBy(1 / 1.25); }}
  else if (CURRENT_VIEW === 'graph' && e.key === '-') {{ e.preventDefault(); zoomBy(1.25); }}
  else if (CURRENT_VIEW === 'graph' && e.key === '0') {{ e.preventDefault(); resetZoom(); }}
}});

applySidebarState();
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
        const bs = ((f && f.boards) || []).length;
        const bms = ((f && f.messages) || []).length;
        const bts = ((f && f.bounties) || []).map(b => `${{b.id}}:${{b.status}}`).join(',');
        return `${{((f && f.agents) || []).length}}:${{ts.length}}:${{posts}}:${{likes}}:${{bs}}:${{bms}}:${{bts}}`;
      }};
      const changed = (
        nextLen !== prevLen ||
        next.status !== STATE.status ||
        next.total_cost_usd !== STATE.total_cost_usd ||
        next.spend_cap_usd !== STATE.spend_cap_usd ||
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
