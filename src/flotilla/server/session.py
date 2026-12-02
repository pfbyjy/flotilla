"""Session persistence, multi-turn execution, live steering, and consumer event projection."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from flotilla.control import ControlChannel, ControlMessage, FileControlChannel, SessionMemory
from flotilla.events import EventLog, SwarmEvent
from flotilla.models.app import SwarmApp
from flotilla.models.run import VerifierSpec
from flotilla.run import Flotilla, SandboxBackend
from flotilla.runtime.compiler import slugify
from flotilla.runtime.promote import run_eval_from_run
from flotilla.settings import FlotillaSettings
from flotilla.viz.renderer import load_viz_state

SessionStatus = Literal["queued", "running", "idle", "completed", "failed", "cancelled"]


class ChatMessage(BaseModel):
    """One consumer-facing message in a session conversation."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    role: Literal["user", "assistant", "status"]
    content: str
    turn: int = 1
    artifacts: list[str] = Field(default_factory=list)


class SessionRecord(BaseModel):
    """Persisted state of one consumer App session across turns."""

    session_id: str
    app_name: str
    mode: Literal["session", "task"]
    status: SessionStatus = "queued"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    inputs: dict[str, Any] = Field(default_factory=dict)
    turns: int = 0
    messages: list[ChatMessage] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    latest_run_dir: str | None = None
    active_call_id: str | None = None
    total_cost_usd: float = 0.0
    spend_cap_usd: float | None = None
    error: str | None = None

    def to_consumer_summary(self) -> dict[str, Any]:
        preview = ""
        for m in self.messages:
            if m.role == "user":
                preview = m.content[:120]
                break
        return {
            "session_id": self.session_id,
            "app_name": self.app_name,
            "mode": self.mode,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "turns": self.turns,
            "preview": preview,
            "artifact_count": len(self.artifacts),
        }

    def to_consumer_dict(self) -> dict[str, Any]:
        """Consumer-safe view: zero server paths, zero costs, zero internal agent/container info."""
        return {
            "session_id": self.session_id,
            "app_name": self.app_name,
            "mode": self.mode,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "inputs": dict(self.inputs),
            "turns": self.turns,
            "messages": [m.model_dump(mode="json") for m in self.messages],
            "artifacts": sorted(self.artifacts.keys()),
            "error": self.error,
        }

    def to_builder_dict(self) -> dict[str, Any]:
        """Full builder/operator view including costs, run_dir, and remote call_id."""
        return self.model_dump(mode="json")


class EvalRecord(BaseModel):
    """Persisted record of one 1-step eval run executed directly against a prod session turn."""

    eval_id: str
    session_id: str
    turn: int
    node: str | None = None
    status: Literal["running", "succeeded", "failed"] = "running"
    passed: bool | None = None
    rewards: dict[str, float] = Field(default_factory=dict)
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    cost_delta_usd: float = 0.0
    model: str | None = None
    harness: str | None = None
    outputs: list[str] = Field(default_factory=list)
    error: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None


class TurnDispatcher(Protocol):
    """Pluggable execution dispatcher (in-process asyncio for local serve; Modal Function for cloud)."""

    async def dispatch_turn(self, session_id: str, turn: int, message: str) -> str | None: ...

    async def dispatch_eval(
        self, session_id: str, eval_id: str, spec: dict[str, Any]
    ) -> str | None: ...

    def control_channel_for(self, session_id: str) -> ControlChannel: ...

    async def force_cancel(self, session_id: str, call_id: str | None) -> None: ...

    def check_call_status(
        self, call_id: str
    ) -> tuple[Literal["running", "finished", "failed"], str | None]: ...

    def reload_storage(self) -> None: ...

    def commit_storage(self) -> None: ...


class LocalTurnDispatcher:
    """In-process async turn dispatcher for `flotilla serve` and tests."""

    def __init__(self, manager: SessionManager) -> None:
        self._manager = manager
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._ended_calls: dict[str, tuple[Literal["finished", "failed"], str | None]] = {}

    def control_channel_for(self, session_id: str) -> ControlChannel:
        return FileControlChannel(self._manager.session_dir(session_id) / "control_inbox")

    async def dispatch_turn(self, session_id: str, turn: int, message: str) -> str | None:
        call_id = f"local:{session_id}:t{turn}"
        task = asyncio.create_task(self._manager.execute_turn(session_id, turn, message))
        self._tasks[session_id] = task

        def _cleanup(done_task: asyncio.Task[None]) -> None:
            if self._tasks.get(session_id) is done_task:
                self._tasks.pop(session_id, None)
            if done_task.cancelled():
                self._ended_calls[call_id] = ("failed", "Turn was cancelled.")
            else:
                exc = done_task.exception()
                if exc is not None:
                    self._ended_calls[call_id] = ("failed", f"{type(exc).__name__}: {exc}")
                else:
                    self._ended_calls[call_id] = ("finished", None)

        task.add_done_callback(_cleanup)
        return call_id

    async def dispatch_eval(
        self, session_id: str, eval_id: str, spec: dict[str, Any]
    ) -> str | None:
        await self._manager.execute_eval(session_id, eval_id, spec)
        return f"local:eval:{eval_id}"

    async def force_cancel(self, session_id: str, call_id: str | None) -> None:
        task = self._tasks.get(session_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def check_call_status(
        self, call_id: str
    ) -> tuple[Literal["running", "finished", "failed"], str | None]:
        ended = self._ended_calls.get(call_id)
        if ended is not None:
            return ended
        return ("running", None)

    def reload_storage(self) -> None:
        return

    def commit_storage(self) -> None:
        return


def project_consumer_event(
    ev: SwarmEvent, *, expose_internals: bool = False
) -> dict[str, Any] | None:
    """Project an internal `SwarmEvent` into a consumer-safe event (or `None` to hide internals)."""
    base = {"id": ev.event_id, "ts": ev.ts}
    if ev.kind == "user_message":
        return {**base, "type": "user", "content": ev.data.get("body", "")}
    if ev.kind == "user_reply":
        payload: dict[str, Any] = {
            **base,
            "type": "reply",
            "content": ev.data.get("body", ""),
        }
        if expose_internals and ev.actor:
            payload["from"] = ev.actor
        return payload
    if ev.kind == "session_status":
        return {
            **base,
            "type": "status",
            "status": ev.data.get("status", "running"),
            "detail": ev.data.get("detail", ""),
        }
    if ev.kind == "node_started":
        detail = (
            f"Running {ev.node}..."
            if expose_internals and ev.node
            else "Working on your request..."
        )
        return {**base, "type": "progress", "detail": detail}
    if ev.kind == "peer_joined" and ev.data.get("dynamic"):
        detail = (
            f"Spawned specialist '{ev.peer}'"
            if expose_internals and ev.peer
            else "Recruited a specialist..."
        )
        return {**base, "type": "progress", "detail": detail}
    if ev.kind == "node_finished":
        outputs = sorted(
            {
                Path(o).name
                for o in (ev.data.get("outputs") or [])
                if Path(o).name not in {"room-transcript.json", "room-transcript.jsonl"}
            }
        )
        if outputs:
            return {
                **base,
                "type": "artifact",
                "artifacts": outputs,
            }
        return None
    if expose_internals and ev.kind == "message":
        return {
            **base,
            "type": "internal_message",
            "from": ev.actor,
            "to": ev.target,
            "content": ev.data.get("body", ""),
        }
    return None


class SessionManager:
    """Manages SwarmApp sessions, multi-turn execution, live steering, and artifact storage."""

    def __init__(
        self,
        *,
        swarm_app: SwarmApp,
        data_dir: Path | str,
        base_dir: Path | None = None,
        settings: FlotillaSettings | None = None,
        backend: SandboxBackend | None = None,
        provider_override: str | None = None,
        dispatcher: TurnDispatcher | None = None,
    ) -> None:
        self.swarm_app = swarm_app
        self.data_dir = Path(data_dir).resolve()
        self.base_dir = base_dir
        self.settings = settings or FlotillaSettings()
        self.backend = backend
        self.provider_override = provider_override
        self.sessions_root = self.data_dir / "sessions"
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        self.dispatcher: TurnDispatcher = dispatcher or LocalTurnDispatcher(self)

    def session_dir(self, session_id: str) -> Path:
        safe = slugify(session_id)
        return self.sessions_root / safe

    def _record_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "session.json"

    def _event_log(self, session_id: str) -> EventLog:
        return EventLog(self.session_dir(session_id) / "events.jsonl", run_id=session_id)

    def ensure_session_forum_dir(self, session_id: str) -> Path:
        """Return durable session-level `system/forum`, migrating from prior turns if needed."""
        sdir = self.session_dir(session_id)
        fdir = sdir / "system" / "forum"
        fdir.mkdir(parents=True, exist_ok=True)
        has_state = any(
            (fdir / fn).is_file()
            for fn in ("topics.jsonl", "posts.jsonl", "agents.json", "bounties.jsonl")
        )
        if not has_state:
            turns_dir = sdir / "turns"
            if turns_dir.is_dir():
                for tdir in sorted(turns_dir.iterdir(), reverse=True):
                    if not tdir.is_dir():
                        continue
                    for cand in sorted(tdir.glob("trials/*/step_artifacts/*/system/forum")):
                        if cand.is_dir() and any(
                            (cand / fn).is_file()
                            for fn in (
                                "topics.jsonl",
                                "posts.jsonl",
                                "agents.json",
                                "bounties.jsonl",
                            )
                        ):
                            for item in cand.iterdir():
                                if item.is_file() and not (fdir / item.name).exists():
                                    with contextlib.suppress(OSError):
                                        shutil.copy2(item, fdir / item.name)
                            return fdir
        return fdir

    def save_session(self, record: SessionRecord) -> None:
        record.updated_at = datetime.now(UTC).isoformat()
        path = self._record_path(record.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)
        self.dispatcher.commit_storage()

    def _read_session_raw(self, session_id: str) -> SessionRecord:
        path = self._record_path(session_id)
        if not path.is_file():
            raise KeyError(f"Session '{session_id}' not found.")
        return SessionRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def _reconcile_live_status(self, rec: SessionRecord) -> SessionRecord:
        """Detect a worker that timed out or crashed hard without updating `session.json`."""
        if rec.status != "running" or not rec.active_call_id:
            return rec
        checker = getattr(self.dispatcher, "check_call_status", None)
        if checker is None:
            return rec
        call_id = rec.active_call_id
        try:
            call_state, detail = checker(call_id)
        except Exception:  # noqa: BLE001
            return rec
        if call_state == "running":
            return rec

        # Re-read storage once in case the worker just finished and committed session.json.
        self.dispatcher.reload_storage()
        try:
            fresh = self._read_session_raw(rec.session_id)
        except KeyError:
            return rec
        if fresh.status != "running" or fresh.active_call_id != call_id:
            return fresh

        # Recover any partial turn events & point latest_run_dir to the turn that ran.
        sdir = self.session_dir(fresh.session_id)
        log = self._event_log(fresh.session_id)
        turn_dir = sdir / "turns" / f"turn_{max(1, fresh.turns):03d}"
        if turn_dir.is_dir():
            log.merge_from(turn_dir / "events.jsonl")
            trials_dir = turn_dir / "trials"
            if trials_dir.is_dir():
                for tr_ev in sorted(trials_dir.glob("*/events.jsonl")):
                    log.merge_from(tr_ev)
            fresh.latest_run_dir = str(turn_dir)

        # Drain any unread control messages stranded for the dead worker.
        with contextlib.suppress(Exception):
            self.dispatcher.control_channel_for(fresh.session_id).drain()

        if fresh.mode == "session":
            next_status: SessionStatus = "idle"
        else:
            next_status = "completed" if call_state == "finished" else "failed"
        fresh.status = next_status
        fresh.active_call_id = None
        if detail:
            fresh.error = detail
        log.emit(
            "session_status",
            data={
                "status": next_status,
                "detail": detail or "Previous turn ended; ready for your next message.",
            },
        )
        self.save_session(fresh)
        return fresh

    def load_session(self, session_id: str, *, reconcile: bool = True) -> SessionRecord:
        self.dispatcher.reload_storage()
        rec = self._read_session_raw(session_id)
        return self._reconcile_live_status(rec) if reconcile else rec

    def list_sessions(self) -> list[SessionRecord]:
        self.dispatcher.reload_storage()
        records: list[SessionRecord] = []
        if not self.sessions_root.is_dir():
            return records
        for sub in sorted(self.sessions_root.iterdir(), reverse=True):
            p = sub / "session.json"
            if p.is_file():
                try:
                    rec = SessionRecord.model_validate_json(p.read_text(encoding="utf-8"))
                    records.append(self._reconcile_live_status(rec))
                except Exception:  # noqa: BLE001
                    continue
        records.sort(key=lambda r: r.updated_at, reverse=True)
        return records

    def load_all_events(self, session_id: str, *, reload: bool = True) -> list[SwarmEvent]:
        """Collect session master events + live in-flight turn/trial events, deduplicated."""
        if reload:
            self.dispatcher.reload_storage()
        sdir = self.session_dir(session_id)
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

        _ingest(sdir / "events.jsonl")
        turns_dir = sdir / "turns"
        if turns_dir.is_dir():
            for tdir in sorted(turns_dir.iterdir()):
                _ingest(tdir / "events.jsonl")
                trials_dir = tdir / "trials"
                if trials_dir.is_dir():
                    for tr_ev in sorted(trials_dir.glob("*/events.jsonl")):
                        _ingest(tr_ev)

        events.sort(key=lambda e: e.ts)
        return events

    def load_builder_viz_state(
        self, session_id: str, *, rec: SessionRecord | None = None
    ) -> dict[str, Any]:
        """Return full internal `load_viz_state` enriched with session metadata across all turns."""
        if rec is None:
            rec = self.load_session(session_id)
        sdir = self.session_dir(session_id)
        target_dir = Path(rec.latest_run_dir) if rec.latest_run_dir else sdir
        if not rec.latest_run_dir:
            turns_dir = sdir / "turns"
            if turns_dir.is_dir():
                turn_dirs = sorted(p for p in turns_dir.iterdir() if p.is_dir())
                if turn_dirs:
                    target_dir = turn_dirs[-1]
        state = load_viz_state(
            target_dir if target_dir.is_dir() else sdir,
            include_artifacts=False,
        )
        all_events = self.load_all_events(session_id, reload=False)
        if len(all_events) >= len(state.get("events", [])):
            state["events"] = [ev.model_dump(mode="json") for ev in all_events]
        from flotilla.viz.renderer import (
            _build_forum_from_events,
            _build_ledger_from_events,
            _collect_artifacts,
            _extract_available_agents,
            _extract_planned_dag,
        )

        state["ledger"] = _build_ledger_from_events(
            all_events, fallback_dir=target_dir if target_dir.is_dir() else sdir
        )
        state["forum"] = _build_forum_from_events(
            all_events, fallback_dir=target_dir if target_dir.is_dir() else sdir
        )
        app_yaml = self.swarm_app.model_dump_yaml()
        state["available_agents"] = _extract_available_agents(app_yaml)
        art_roots: list[tuple[Path, str]] = [(sdir / "artifacts", "artifact")]
        if target_dir.is_dir() and target_dir != sdir:
            art_roots.append((target_dir / "outputs", "output"))
            for shared_dir in sorted(target_dir.glob("trials/*/step_artifacts/*/shared")):
                art_roots.append((shared_dir, "shared"))
        turns_dir = sdir / "turns"
        if turns_dir.is_dir():
            for tdir in sorted(turns_dir.iterdir(), reverse=True):
                if tdir.is_dir():
                    art_roots.append((tdir / "outputs", "output"))
                    for shared_dir in sorted(tdir.glob("trials/*/step_artifacts/*/shared")):
                        art_roots.append((shared_dir, "shared"))
        state["artifacts"] = _collect_artifacts(art_roots)
        state["run_id"] = rec.session_id
        state["name"] = f"{self.swarm_app.name} · {rec.session_id}"
        state["status"] = rec.status
        live_cost = float(rec.total_cost_usd or 0.0)
        live_cap = rec.spend_cap_usd
        live_mu: dict[str, Any] | None = None
        for ev in reversed(all_events):
            if ev.kind == "spend_update":
                d = ev.data or {}
                ev_cost = float(d.get("total_cost_usd") or 0.0)
                if ev_cost > live_cost:
                    live_cost = ev_cost
                if isinstance(d.get("model_usage"), dict) and d["model_usage"]:
                    live_mu = d["model_usage"]
                break
        state["total_cost_usd"] = round(live_cost, 6)
        state["spend_cap_usd"] = live_cap
        if live_mu and (rec.status == "running" or not state.get("model_usage")):
            state["model_usage"] = live_mu
        state["app_yaml"] = app_yaml
        if not state.get("workflow_yaml"):
            state["workflow_yaml"] = app_yaml
            state["workflow_source"] = "app.yml"
        if not state.get("planned_edges") or not state.get("nodes"):
            planned_nodes, planned_edges = _extract_planned_dag(app_yaml)
            if planned_edges and not state.get("planned_edges"):
                state["planned_edges"] = planned_edges
            if planned_nodes:
                existing = {n["name"]: n for n in state.get("nodes", [])}
                merged = [existing.get(pn["name"], pn) for pn in planned_nodes]
                for name, n in existing.items():
                    if all(m["name"] != name for m in merged):
                        merged.append(n)
                state["nodes"] = merged
        return state

    async def start_session(
        self,
        *,
        message: str,
        inputs: dict[str, Any] | None = None,
    ) -> SessionRecord:
        validated_inputs = self.swarm_app.validate_consumer_inputs(inputs)
        session_id = (
            f"{slugify(self.swarm_app.name)}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-"
            f"{uuid.uuid4().hex[:6]}"
        )
        sdir = self.session_dir(session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "artifacts").mkdir(exist_ok=True)

        rec = SessionRecord(
            session_id=session_id,
            app_name=self.swarm_app.name,
            mode=self.swarm_app.mode,
            status="running",
            inputs=validated_inputs,
            turns=1,
            spend_cap_usd=self.swarm_app.effective_spend_cap_usd(),
            messages=[ChatMessage(role="user", content=message, turn=1)],
        )
        self._event_log(session_id).emit(
            "user_message",
            actor="user",
            data={"turn": 1, "body": message},
        )
        self._event_log(session_id).emit(
            "session_status",
            data={"status": "running", "detail": "Starting session..."},
        )
        self.save_session(rec)

        call_id = await self.dispatcher.dispatch_turn(session_id, 1, message)
        if call_id:
            rec.active_call_id = call_id
            self.save_session(rec)
        return rec

    async def send_message(
        self,
        session_id: str,
        *,
        message: str,
        target: str = "lead",
    ) -> tuple[SessionRecord, Literal["steered", "new_turn"]]:
        rec = self.load_session(session_id)

        if rec.status == "running":
            rec.messages.append(ChatMessage(role="user", content=message, turn=max(1, rec.turns)))
            self._event_log(session_id).emit(
                "user_message",
                actor="user",
                target=target,
                data={"turn": rec.turns, "body": message, "live": True},
            )
            self.save_session(rec)
            channel = self.dispatcher.control_channel_for(session_id)
            channel.push(
                ControlMessage(
                    op="user_message",
                    actor="user",
                    target=target,
                    body=message,
                )
            )
            self.dispatcher.commit_storage()
            return rec, "steered"

        if rec.mode == "task" and rec.status in ("completed", "failed", "cancelled"):
            raise RuntimeError(
                f"Session '{session_id}' is in task mode and already {rec.status}; "
                "start a new session."
            )

        next_turn = rec.turns + 1
        rec.turns = next_turn
        rec.status = "running"
        rec.error = None
        rec.messages.append(ChatMessage(role="user", content=message, turn=next_turn))
        self._event_log(session_id).emit(
            "user_message",
            actor="user",
            data={"turn": next_turn, "body": message},
        )
        self._event_log(session_id).emit(
            "session_status",
            data={"status": "running", "detail": f"Waking swarm for turn {next_turn}..."},
        )
        self.save_session(rec)

        call_id = await self.dispatcher.dispatch_turn(session_id, next_turn, message)
        if call_id:
            rec.active_call_id = call_id
            self.save_session(rec)
        return rec, "new_turn"

    async def send_builder_control(
        self,
        session_id: str,
        msg: ControlMessage,
    ) -> tuple[SessionRecord, Literal["steered", "new_turn"]]:
        rec = self.load_session(session_id)
        if msg.op == "set_budget":
            eff_cap = (
                round(float(msg.spend_cap_usd), 2)
                if (msg.spend_cap_usd is not None and float(msg.spend_cap_usd) > 0)
                else None
            )
            rec.spend_cap_usd = eff_cap
            self.save_session(rec)
            self._event_log(session_id).emit(
                "spend_update",
                actor=msg.actor,
                data={
                    "total_cost_usd": rec.total_cost_usd,
                    "spend_cap_usd": eff_cap,
                },
            )
            if rec.status == "running":
                channel = self.dispatcher.control_channel_for(session_id)
                channel.push(msg.model_copy(update={"spend_cap_usd": eff_cap}))
            self.dispatcher.commit_storage()
            return rec, "steered"
        if rec.status != "running":
            if msg.op in ("steer", "user_message") and msg.body.strip() and rec.mode == "session":
                return await self.send_message(
                    session_id,
                    message=msg.body.strip(),
                    target=msg.target if msg.target != "all" else "lead",
                )
            if msg.op in ("cancel", "pause"):
                return rec, "steered"
            raise RuntimeError(
                f"Session '{session_id}' is not currently running (status: {rec.status}). "
                "Send a follow-up message to wake the swarm."
            )
        if msg.op == "pause":
            self._event_log(session_id).emit(
                "session_status",
                actor=msg.actor,
                data={
                    "status": "running",
                    "detail": msg.body or msg.reason or "Graceful pause requested by operator...",
                },
            )
        channel = self.dispatcher.control_channel_for(session_id)
        channel.push(msg)
        self.dispatcher.commit_storage()
        return rec, "steered"

    async def stop_session(self, session_id: str, *, force: bool = False) -> SessionRecord:
        rec = self.load_session(session_id)
        channel = self.dispatcher.control_channel_for(session_id)
        channel.push(ControlMessage(op="cancel", actor="user", reason="stopped by caller"))
        if force:
            await self.dispatcher.force_cancel(session_id, rec.active_call_id)
        rec.status = "cancelled"
        rec.active_call_id = None
        self._event_log(session_id).emit(
            "session_status",
            data={"status": "cancelled", "detail": "Stopped by user."},
        )
        self.save_session(rec)
        return rec

    def resolve_artifact_path(self, session_id: str, artifact_name: str) -> Path:
        rec = self.load_session(session_id)
        artifacts_root = (self.session_dir(session_id) / "artifacts").resolve()
        if artifact_name in rec.artifacts:
            cand = Path(rec.artifacts[artifact_name]).resolve()
            if cand.is_file() and cand.is_relative_to(artifacts_root):
                return cand
        cand = (artifacts_root / artifact_name).resolve()
        if not cand.is_relative_to(artifacts_root) or not cand.is_file():
            raise FileNotFoundError(
                f"Artifact '{artifact_name}' not found in session '{session_id}'."
            )
        return cand

    async def execute_turn(self, session_id: str, turn: int, message: str) -> None:
        """Execute one turn of the SwarmApp workflow inside a sandboxed Flotilla `Run`."""
        rec = self.load_session(session_id, reconcile=False)
        sdir = self.session_dir(session_id)
        turn_dir = sdir / "turns" / f"turn_{turn:03d}"
        turn_dir.mkdir(parents=True, exist_ok=True)
        artifacts_root = sdir / "artifacts"
        artifacts_root.mkdir(parents=True, exist_ok=True)

        prior_outputs: Path | None = None
        if turn > 1:
            staged = turn_dir / "_previous_turn"
            staged_any = False

            def _stage_tree(src_root: Path, subprefix: str = "") -> None:
                nonlocal staged_any
                if not src_root.is_dir():
                    return
                for item in sorted(src_root.rglob("*")):
                    if not item.is_file():
                        continue
                    rel = item.relative_to(src_root)
                    dst = (staged / subprefix / rel) if subprefix else (staged / rel)
                    if dst.exists():
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with contextlib.suppress(OSError):
                        shutil.copy2(item, dst)
                        staged_any = True

            # Stage previous turn's outputs and shared files first, then earlier turns' artifacts.
            for prev_t in range(turn - 1, 0, -1):
                pdir = sdir / "turns" / f"turn_{prev_t:03d}"
                _stage_tree(pdir / "outputs")
                for sh_dir in sorted(pdir.glob("trials/*/step_artifacts/*/shared")):
                    _stage_tree(sh_dir, "shared")
            _stage_tree(artifacts_root)
            if staged_any:
                prior_outputs = staged

        prior_history = [
            {"role": m.role, "content": m.content}
            for m in rec.messages[:-1]
            if m.role in ("user", "assistant")
        ]

        # Build durable cross-turn SessionMemory (Forum, Research Ledger, Shared Files, DMs)
        forum_dir = self.ensure_session_forum_dir(session_id)
        initial_ledger: list[dict[str, Any]] = []
        initial_dms: list[dict[str, Any]] = []
        wake_message = message
        if turn > 1:
            from flotilla.viz.renderer import _build_forum_from_events, _build_ledger_from_events

            prior_events = self.load_all_events(session_id)
            initial_ledger = _build_ledger_from_events(prior_events, fallback_dir=sdir)
            prior_forum = _build_forum_from_events(prior_events, fallback_dir=forum_dir)
            for ev in prior_events:
                if ev.kind == "message" and ev.actor and ev.actor != "system":
                    tgt = str(ev.target or "all")
                    if tgt != "all" and not tgt.startswith("#"):
                        initial_dms.append(
                            {
                                "ts": ev.ts,
                                "sender": ev.actor,
                                "to": tgt,
                                "tag": str((ev.data or {}).get("tag") or "dm"),
                                "body": str((ev.data or {}).get("body") or ""),
                            }
                        )
            initial_dms = initial_dms[-60:]

            brief_lines: list[str] = [
                f"## Resuming Persistent Swarm Session (Turn {turn})",
                "This swarm is waking up with its FULL prior memory already loaded into your tools:",
            ]
            if initial_ledger:
                next_lid = f"L{len(initial_ledger) + 1}"
                brief_lines.append(
                    f"- **Research Ledger (`read_ledger`)**: {len(initial_ledger)} prior entries loaded "
                    f"(next new ID is `{next_lid}` — do NOT redo already-verified entries):"
                )
                for row in initial_ledger[-12:]:
                    brief_lines.append(
                        f"  - `{row.get('id')}` [{row.get('status')}/{row.get('kind')}] "
                        f"{str(row.get('title') or '')[:110]}"
                    )
            topics = prior_forum.get("topics") or []
            if topics:
                brief_lines.append(
                    f"- **Public Forum (`forum_topics`)**: {len(topics)} active thread(s) already loaded:"
                )
                for t in topics[-8:]:
                    brief_lines.append(
                        f"  - Topic #{t.get('id')}: {str(t.get('title') or '')[:100]} "
                        f"({len(t.get('posts') or [])} posts)"
                    )
            open_bounties = [
                b for b in (prior_forum.get("bounties") or []) if b.get("status") != "resolved"
            ]
            if open_bounties:
                brief_lines.append(
                    f"- **Open Bounties (`bounty_board`)**: {len(open_bounties)} unresolved"
                )
            if prior_outputs is not None and prior_outputs.is_dir():
                fnames = sorted({p.name for p in prior_outputs.rglob("*") if p.is_file()})
                if fnames:
                    sample = ", ".join(f"`{n}`" for n in fnames[:20])
                    extra = f" (+{len(fnames) - 20} more)" if len(fnames) > 20 else ""
                    brief_lines.append(
                        f"- **Shared Files (`fetch_file` & `/inputs/previous_turn`)**: {sample}{extra}"
                    )
            brief_lines.append(
                "- **Sandboxes**: Previous turn's worker sandboxes have shut down; you have a fresh "
                "full sandbox budget — spawn whatever specialists you need to pick up right where "
                "the swarm left off."
            )
            recent_msgs = [
                ev
                for ev in prior_events
                if ev.kind in ("forum_post", "message", "ledger_entry") and ev.actor != "system"
            ][-6:]
            if recent_msgs:
                brief_lines.append("- **Latest activity right before sleep**:")
                for ev in recent_msgs:
                    d = ev.data or {}
                    snippet = str(d.get("title") or d.get("raw") or d.get("body") or "").replace(
                        "\n", " "
                    )[:140]
                    brief_lines.append(f"  - `{ev.kind}` by `@{ev.actor or 'peer'}`: {snippet}")
            wake_message = "\n".join(brief_lines) + "\n\n" + message

        session_memory = SessionMemory(
            forum_dir=forum_dir,
            initial_ledger=initial_ledger,
            initial_shared_dir=prior_outputs,
            initial_messages=initial_dms,
            spend_cap_usd=rec.spend_cap_usd,
            prior_spend_usd=rec.total_cost_usd,
        )

        channel = self.dispatcher.control_channel_for(session_id)
        log = self._event_log(session_id)

        try:
            wf = self.swarm_app.build_turn_workflow(
                message=wake_message,
                consumer_inputs=rec.inputs,
                history=prior_history,
                context_file=turn_dir / "app_context.json",
                prior_outputs_dir=prior_outputs,
                base_dir=self.base_dir,
                provider_override=self.provider_override,
            )

            async with Flotilla.run(
                f"{self.swarm_app.name}-t{turn}",
                run_dir=turn_dir,
                settings=self.settings,
                backend=self.backend,
                control_channel=channel,
                session_memory=session_memory,
            ) as run:
                await run.workflow(wf, base_dir=self.base_dir)
                manifest = run.save_manifest()

            # Merge turn events into master session events.jsonl
            turn_events_path = turn_dir / "events.jsonl"
            log.merge_from(turn_events_path)
            turn_events = EventLog.load(turn_events_path)

            # Copy all produced artifacts into session's public artifacts directory
            new_artifacts: list[str] = []
            collected_artifacts: dict[str, str] = {}
            for node in manifest.nodes:
                for key, src_str in node.outputs.items():
                    src = Path(src_str)
                    if not src.is_file() or src.name in {
                        "room-transcript.json",
                        "room-transcript.jsonl",
                    }:
                        continue
                    rel_name = key if "/" not in key else f"{slugify(node.name)}_{src.name}"
                    dst = artifacts_root / rel_name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    collected_artifacts[rel_name] = str(dst)
                    if rel_name not in new_artifacts:
                        new_artifacts.append(rel_name)

            # Reload latest record (user might have steered or cancelled mid-turn)
            rec = self.load_session(session_id, reconcile=False)
            rec.artifacts.update(collected_artifacts)
            rec.latest_run_dir = str(turn_dir)
            rec.total_cost_usd = round(rec.total_cost_usd + manifest.total_cost_usd, 8)
            rec.active_call_id = None

            # Collect any explicit `collab reply` / `user_reply` messages from this turn
            replies = [
                str(ev.data.get("body", "")).strip()
                for ev in turn_events
                if ev.kind == "user_reply" and str(ev.data.get("body", "")).strip()
            ]
            if replies:
                for idx, reply_text in enumerate(replies):
                    rec.messages.append(
                        ChatMessage(
                            role="assistant",
                            content=reply_text,
                            turn=turn,
                            artifacts=new_artifacts if idx == len(replies) - 1 else [],
                        )
                    )
            elif manifest.status == "succeeded":
                fallback_text = self._build_fallback_reply(artifacts_root, new_artifacts)
                log.emit(
                    "user_reply",
                    actor=self.swarm_app.name,
                    target="user",
                    data={"body": fallback_text},
                )
                rec.messages.append(
                    ChatMessage(
                        role="assistant",
                        content=fallback_text,
                        turn=turn,
                        artifacts=new_artifacts,
                    )
                )

            if rec.status == "cancelled":
                self.save_session(rec)
                return

            if manifest.status != "succeeded":
                errs = [n.error for n in manifest.nodes if n.error]
                rec.status = "failed"
                rec.error = "; ".join(errs) or f"Turn {turn} ended with status '{manifest.status}'."
                log.emit(
                    "session_status",
                    data={"status": "failed", "detail": rec.error},
                )
            else:
                next_status: SessionStatus = "idle" if rec.mode == "session" else "completed"
                rec.status = next_status
                log.emit(
                    "session_status",
                    data={
                        "status": next_status,
                        "detail": (
                            "Ready for your next message."
                            if next_status == "idle"
                            else "Completed."
                        ),
                    },
                )
            self.save_session(rec)

        except asyncio.CancelledError:
            rec = self.load_session(session_id, reconcile=False)
            rec.status = "cancelled"
            rec.active_call_id = None
            log.emit("session_status", data={"status": "cancelled", "detail": "Cancelled."})
            self.save_session(rec)
            raise
        except Exception as exc:  # noqa: BLE001
            rec = self.load_session(session_id, reconcile=False)
            if rec.status != "cancelled":
                rec.status = "failed"
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.active_call_id = None
                log.emit("session_status", data={"status": "failed", "detail": rec.error})
                self.save_session(rec)

    @staticmethod
    def _build_fallback_reply(artifacts_root: Path, artifact_names: list[str]) -> str:
        """Synthesize a clean consumer reply when a workflow writes artifacts without `collab reply`."""
        preferred = sorted(
            reversed(artifact_names),
            key=lambda n: (
                0
                if Path(n).name.lower() in {"answer.md", "report.md", "summary.md", "output.md"}
                else (1 if Path(n).suffix.lower() == ".md" else 2)
            ),
        )
        for name in preferred:
            p = artifacts_root / name
            if not p.is_file() or p.stat().st_size > 32_000:
                continue
            if p.suffix.lower() in {".md", ".txt", ".json"}:
                text = p.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    return text
        if artifact_names:
            return f"Done. Generated artifacts: {', '.join(artifact_names)}."
        return "Done."

    def _eval_path(self, session_id: str, eval_id: str) -> Path:
        return self.session_dir(session_id) / "evals" / slugify(eval_id) / "eval.json"

    def save_eval(self, record: EvalRecord) -> None:
        path = self._eval_path(record.session_id, record.eval_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)
        self.dispatcher.commit_storage()

    def load_eval(self, session_id: str, eval_id: str) -> EvalRecord:
        self.dispatcher.reload_storage()
        path = self._eval_path(session_id, eval_id)
        if not path.is_file():
            raise KeyError(f"Eval '{eval_id}' not found for session '{session_id}'.")
        return EvalRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def list_evals(self, session_id: str) -> list[EvalRecord]:
        self.dispatcher.reload_storage()
        evals_root = self.session_dir(session_id) / "evals"
        if not evals_root.is_dir():
            return []
        out: list[EvalRecord] = []
        for p in sorted(evals_root.glob("*/eval.json"), reverse=True):
            try:
                out.append(EvalRecord.model_validate_json(p.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                continue
        return out

    async def start_eval(
        self,
        session_id: str,
        *,
        turn: int | None = None,
        node: str | None = None,
        inline_verifier: str | None = None,
        require_artifacts: list[str] | None = None,
        json_schemas: dict[str, dict[str, Any]] | None = None,
        model: str | None = None,
        harness: str | None = None,
        import_path: str | None = None,
    ) -> EvalRecord:
        rec = self.load_session(session_id)
        target_turn = turn or rec.turns
        turn_dir = self.session_dir(session_id) / "turns" / f"turn_{target_turn:03d}"
        if not (turn_dir / "run-manifest.json").is_file():
            raise RuntimeError(
                f"Session '{session_id}' turn {target_turn} has no completed run-manifest.json yet."
            )
        eval_id = f"eval-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        ev_rec = EvalRecord(
            eval_id=eval_id,
            session_id=session_id,
            turn=target_turn,
            node=node,
            status="running",
            model=model,
            harness=harness or import_path,
        )
        self.save_eval(ev_rec)
        spec = {
            "turn": target_turn,
            "node": node,
            "inline_verifier": inline_verifier,
            "require_artifacts": list(require_artifacts or []),
            "json_schemas": dict(json_schemas or {}),
            "model": model,
            "harness": harness,
            "import_path": import_path,
        }
        await self.dispatcher.dispatch_eval(session_id, eval_id, spec)
        return self.load_eval(session_id, eval_id)

    async def execute_eval(
        self,
        session_id: str,
        eval_id: str,
        spec: dict[str, Any],
    ) -> EvalRecord:
        ev_rec = self.load_eval(session_id, eval_id)
        turn_dir = self.session_dir(session_id) / "turns" / f"turn_{int(spec['turn']):03d}"
        eval_run_dir = self.session_dir(session_id) / "evals" / slugify(eval_id) / "run"

        v_spec = VerifierSpec(
            inline_script=spec.get("inline_verifier"),
            required_artifacts=list(spec.get("require_artifacts") or []),
            json_schemas=dict(spec.get("json_schemas") or {}),
            enabled=True,
        )
        try:
            outcome = await run_eval_from_run(
                run_dir=turn_dir,
                verifier=v_spec,
                eval_run_dir=eval_run_dir,
                node_name=spec.get("node"),
                agent_override_model=spec.get("model"),
                agent_override_harness=spec.get("harness"),
                agent_override_import_path=spec.get("import_path"),
                environment_provider=self.provider_override,
                settings=self.settings,
                backend=self.backend,
            )
            ev_rec.node = outcome["node"]
            ev_rec.status = outcome["status"]
            ev_rec.passed = outcome["passed"]
            ev_rec.rewards = outcome["rewards"]
            ev_rec.cost_usd = outcome["cost_usd"]
            ev_rec.baseline_cost_usd = outcome["baseline_cost_usd"]
            ev_rec.cost_delta_usd = outcome["cost_delta_usd"]
            ev_rec.model = outcome["model"]
            ev_rec.harness = outcome["harness"]
            ev_rec.outputs = outcome["outputs"]
            ev_rec.error = outcome["error"]
            ev_rec.finished_at = datetime.now(UTC).isoformat()
        except Exception as exc:  # noqa: BLE001
            ev_rec.status = "failed"
            ev_rec.passed = False
            ev_rec.error = f"{type(exc).__name__}: {exc}"
            ev_rec.finished_at = datetime.now(UTC).isoformat()

        self.save_eval(ev_rec)
        return ev_rec
