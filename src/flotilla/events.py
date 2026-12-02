"""Append-only structured event log (`events.jsonl`) powering live and post-run swarm visualization."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

EventKind = Literal[
    "node_started",
    "node_finished",
    "artifact_handoff",
    "peer_joined",
    "peer_removed",
    "peer_done",
    "message",
    "ledger_entry",
    "file_shared",
    "tool_activity",
    "peer_thinking",
    "forum_post",
    "forum_like",
    "agent_registered",
    "bounty_event",
    "user_message",
    "user_reply",
    "session_status",
    "spend_update",
]


class SwarmEvent(BaseModel):
    """Single timestamped event in a Flotilla run or swarm room."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    kind: EventKind
    run_id: str | None = None
    node: str | None = None
    room_id: str | None = None
    peer: str | None = None
    actor: str | None = None
    target: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class EventLog:
    """Thread-safe append-only JSONL event sink and loader."""

    def __init__(self, path: Path, *, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self._lock = threading.Lock()

    def emit(
        self,
        kind: EventKind,
        *,
        node: str | None = None,
        room_id: str | None = None,
        peer: str | None = None,
        actor: str | None = None,
        target: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> SwarmEvent:
        ev = SwarmEvent(
            kind=kind,
            run_id=self.run_id,
            node=node,
            room_id=room_id,
            peer=peer,
            actor=actor,
            target=target,
            data=dict(data or {}),
        )
        self.append(ev)
        return ev

    def append(self, event: SwarmEvent) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(event.model_dump_json() + "\n")

    def merge_from(self, other_path: Path, *, node: str | None = None) -> int:
        """Append all events from a child trial's `events.jsonl` into this run's master log."""
        if not other_path.is_file():
            return 0
        count = 0
        for ev in self.load(other_path):
            updates: dict[str, Any] = {}
            if self.run_id and not ev.run_id:
                updates["run_id"] = self.run_id
            if node:
                if ev.node and ev.node != node and "step" not in ev.data:
                    updates["data"] = {**ev.data, "step": ev.node}
                updates["node"] = node
            self.append(ev.model_copy(update=updates) if updates else ev)
            count += 1
        return count

    @staticmethod
    def load(path: Path) -> list[SwarmEvent]:
        if not path.is_file():
            return []
        events: list[SwarmEvent] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(SwarmEvent.model_validate(json.loads(line)))
            except Exception:  # noqa: BLE001
                continue
        return events
