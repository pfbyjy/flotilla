"""Live external control channel for interacting with, steering, and cancelling running swarms."""

from __future__ import annotations

import json
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

ControlOp = Literal[
    "user_message",
    "steer",
    "spawn",
    "remove",
    "pause",
    "set_budget",
    "cancel",
]


class ControlMessage(BaseModel):
    """One external command or message sent to a running session/swarm."""

    msg_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    op: ControlOp
    actor: str = Field(
        default="user",
        description="'user' for consumer messages, 'operator' for builder overrides.",
    )
    target: str = Field(
        default="lead",
        description="Recipient peer name (or 'all' / 'lead') for message/steer ops.",
    )
    body: str = ""
    peer: str | None = None
    prompt: str | None = None
    agent: str | None = None
    reason: str | None = None
    spend_cap_usd: float | None = None


class ControlChannel(Protocol):
    """Transport-agnostic inbox connecting API/UI callers to a live running swarm."""

    def push(self, msg: ControlMessage) -> None: ...

    def drain(self) -> list[ControlMessage]: ...


class FileControlChannel:
    """Atomic filesystem drop-box channel (works locally across tasks, threads, and processes)."""

    def __init__(self, inbox_dir: Path | str) -> None:
        self.inbox_dir = Path(inbox_dir)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)

    def push(self, msg: ControlMessage) -> None:
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{int(datetime.now(UTC).timestamp() * 1_000_000)}_{msg.msg_id}.json"
        tmp = self.inbox_dir / f".{fname}.tmp"
        dst = self.inbox_dir / fname
        tmp.write_text(msg.model_dump_json(), encoding="utf-8")
        tmp.replace(dst)

    def drain(self) -> list[ControlMessage]:
        if not self.inbox_dir.is_dir():
            return []
        messages: list[ControlMessage] = []
        for path in sorted(self.inbox_dir.glob("*.json")):
            if path.name.startswith("."):
                continue
            try:
                raw = path.read_text(encoding="utf-8")
                path.unlink(missing_ok=True)
                messages.append(ControlMessage.model_validate(json.loads(raw)))
            except Exception:  # noqa: BLE001
                continue
        return messages


_ACTIVE_CONTROL_CHANNEL: ContextVar[ControlChannel | None] = ContextVar(
    "flotilla_active_control_channel", default=None
)


def get_active_control_channel() -> ControlChannel | None:
    return _ACTIVE_CONTROL_CHANNEL.get()


def set_active_control_channel(channel: ControlChannel | None):
    return _ACTIVE_CONTROL_CHANNEL.set(channel)


def reset_active_control_channel(token) -> None:
    _ACTIVE_CONTROL_CHANNEL.reset(token)


@dataclass
class SessionMemory:
    """Persistent cross-turn swarm memory (Forum, Research Ledger, Shared Files, DMs, Spend Cap)."""

    forum_dir: Path | None = None
    initial_ledger: list[dict[str, Any]] = field(default_factory=list)
    initial_shared_dir: Path | None = None
    initial_messages: list[dict[str, Any]] = field(default_factory=list)
    spend_cap_usd: float | None = None
    prior_spend_usd: float = 0.0


_ACTIVE_SESSION_MEMORY: ContextVar[SessionMemory | None] = ContextVar(
    "flotilla_active_session_memory", default=None
)


def get_active_session_memory() -> SessionMemory | None:
    return _ACTIVE_SESSION_MEMORY.get()


def set_active_session_memory(memory: SessionMemory | None):
    return _ACTIVE_SESSION_MEMORY.set(memory)


def reset_active_session_memory(token) -> None:
    _ACTIVE_SESSION_MEMORY.reset(token)
