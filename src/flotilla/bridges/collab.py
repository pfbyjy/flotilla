"""CollabBridge: pod-scoped peer messaging + dynamic swarm membership (spawn/remove peers).

Injects a polyglot `/usr/local/bin/collab` CLI into every participant container:
- Messaging: `collab post`, `collab read`, `collab history`, `collab done`, `collab status`
- Dynamic swarm control (when `board.dynamic = True`):
  `collab spawn <name> --prompt "..." [--agent <key>]`
  `collab remove <name> [--reason "..."]`
  `collab peers`
- Uses `python3` when present and falls back to pure POSIX `sh` on minimal images (`alpine`, `node`).
- Emits structured events (`peer_joined`, `peer_removed`, `peer_done`, `message`) to `EventLog`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import shlex
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from flotilla.control import ControlChannel
from flotilla.events import EventLog
from flotilla.models.agents import infer_provider
from flotilla.models.dag import BoardConfig, CollabParticipant

if TYPE_CHECKING:
    from flotilla.runtime.service_env import ServiceEnvironment

logger = logging.getLogger(__name__)


class CollabMessage(BaseModel):
    """Canonical message envelope stored in a room's JSONL transcript."""

    seq: int
    ts: str
    room_id: str
    sender: str
    to: str = "all"
    tag: str = "message"
    body: str


class MembershipEvent(BaseModel):
    """Recorded dynamic membership change inside a swarm room."""

    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    action: Literal["joined", "spawned", "removed", "done"]
    peer: str
    actor: str | None = None
    agent: str | None = None
    model: str | None = None
    provider: str | None = None
    service: str | None = None
    reason: str | None = None


class ControlRequest(BaseModel):
    """Runtime swarm control command emitted by a peer via `collab spawn` / `collab remove`."""

    op: Literal["spawn", "remove"]
    requested_by: str
    peer: str
    prompt: str | None = None
    agent: str | None = None
    reason: str | None = None


class LedgerEntry(BaseModel):
    """Structured hypothesis, design, experiment, finding, refutation, or dead end shared across a swarm."""

    id: str
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    author: str
    kind: str = "hypothesis"
    status: Literal["proposed", "verified", "falsified", "open"] = "proposed"
    title: str
    body: str = ""
    refs: list[str] = Field(default_factory=list)


class CollabTranscript(BaseModel):
    """Summary exported after a collab or pure-swarm session completes."""

    room_id: str
    transport: str
    participants: list[str]
    stop_reason: str
    rounds: int = 0
    done_participants: dict[str, str] = Field(default_factory=dict)
    removed_participants: dict[str, str] = Field(default_factory=dict)
    membership_events: list[MembershipEvent] = Field(default_factory=list)
    messages: list[CollabMessage] = Field(default_factory=list)
    ledger_entries: list[LedgerEntry] = Field(default_factory=list)
    shared_files: list[str] = Field(default_factory=list)


# Polyglot shell entrypoint: delegates to embedded Python 3 if available, else pure POSIX sh.
COLLAB_CLI_SCRIPT = r"""#!/bin/sh
set -eu

if command -v python3 >/dev/null 2>&1; then
exec python3 - "$@" <<'PYEOF'
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _room_dir() -> Path:
    base = Path(_env("FLOTILLA_BOARD_PATH", "/run/flotilla/board"))
    room = _env("FLOTILLA_ROOM_ID", "default")
    d = base / room
    d.mkdir(parents=True, exist_ok=True)
    return d


def _peer() -> str:
    return _env("FLOTILLA_PEER_NAME", "peer")


def _transport() -> str:
    return _env("FLOTILLA_BOARD_TRANSPORT", "host_relay")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cursor_path(room_dir: Path, peer: str) -> Path:
    d = room_dir / "cursors"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{peer}.cursor"


def _read_cursor(room_dir: Path, peer: str) -> int:
    p = _cursor_path(room_dir, peer)
    if not p.exists():
        return 0
    try:
        return int(p.read_text(encoding="utf-8").strip() or "0")
    except ValueError:
        return 0


def _write_cursor(room_dir: Path, peer: str, seq: int) -> None:
    p = _cursor_path(room_dir, peer)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(str(seq), encoding="utf-8")
    tmp.replace(p)


def _load_messages(room_dir: Path, peer: str) -> list[dict]:
    msgs: list[dict] = []
    if _transport() == "shared_volume":
        log_path = room_dir / "messages.jsonl"
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    msgs.append(json.loads(line))
    else:
        inbox = room_dir / "inbox"
        if inbox.exists():
            for path in sorted(inbox.glob("*.json")):
                try:
                    msgs.append(json.loads(path.read_text(encoding="utf-8")))
                except Exception:
                    continue
    msgs.sort(key=lambda m: int(m.get("seq", 0)))
    return [m for m in msgs if m.get("to", "all") in ("all", peer) or m.get("sender") == peer]


def _queue_control(room_dir: Path, payload: dict) -> str:
    ctrl = room_dir / "control"
    ctrl.mkdir(parents=True, exist_ok=True)
    req_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.json"
    tmp = ctrl / f".{req_id}.tmp"
    dst = ctrl / req_id
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(dst)
    return req_id


def cmd_post(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    if args.file:
        body = Path(args.file).read_text(encoding="utf-8")
    elif args.message:
        body = " ".join(args.message)
    else:
        body = sys.stdin.read()

    payload = {
        "ts": _now_iso(),
        "room_id": _env("FLOTILLA_ROOM_ID", "default"),
        "sender": peer,
        "to": args.to,
        "tag": args.tag,
        "body": body,
    }

    if _transport() == "shared_volume":
        lock_path = room_dir / ".board.lock"
        log_path = room_dir / "messages.jsonl"
        with open(lock_path, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            seq = 1
            if log_path.exists():
                lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                seq = len(lines) + 1
            payload["seq"] = seq
            with open(log_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(payload) + "\n")
                mf.flush()
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        print(json.dumps({"ok": True, "seq": seq}))
    else:
        outbox = room_dir / "outbox"
        outbox.mkdir(parents=True, exist_ok=True)
        msg_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.json"
        tmp = outbox / f".{msg_id}.tmp"
        dst = outbox / msg_id
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(dst)
        print(json.dumps({"ok": True, "queued": msg_id}))
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    deadline = time.monotonic() + float(args.wait or 0.0)

    while True:
        cursor = 0 if args.all else _read_cursor(room_dir, peer)
        msgs = [
            m for m in _load_messages(room_dir, peer)
            if int(m.get("seq", 0)) > cursor
            and (args.include_self or m.get("sender") != peer)
        ]
        if msgs or time.monotonic() >= deadline:
            if msgs and not args.all:
                _write_cursor(room_dir, peer, max(int(m["seq"]) for m in msgs))
            if args.json:
                print(json.dumps(msgs, indent=2))
            else:
                for m in msgs:
                    print(f"[{m['seq']}] {m['sender']} -> {m.get('to', 'all')} ({m.get('tag', 'message')}): {m['body']}")
            return 0
        time.sleep(0.25)


def cmd_history(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    msgs = _load_messages(room_dir, peer)
    if args.limit:
        msgs = msgs[-args.limit:]
    if args.json:
        print(json.dumps(msgs, indent=2))
    else:
        for m in msgs:
            print(f"[{m['seq']}] {m['sender']} -> {m.get('to', 'all')} ({m.get('tag', 'message')}): {m['body']}")
    return 0


def cmd_done(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    peers_file = room_dir / "peers.json"
    if peers_file.is_file():
        try:
            roster = json.loads(peers_file.read_text(encoding="utf-8"))
        except Exception:
            roster = {}
        if roster.get("leader") == peer:
            min_ledger = int(roster.get("min_ledger_entries") or 0)
            min_spawned = int(roster.get("min_peers_spawned") or 0)
            ledger_count = int(roster.get("ledger_count") or 0)
            lfile = room_dir / "ledger.json"
            if lfile.is_file():
                try:
                    ledger_count = max(ledger_count, len(json.loads(lfile.read_text(encoding="utf-8"))))
                except Exception:
                    pass
            lout = room_dir / "ledger_outbox"
            if lout.is_dir():
                ledger_count += len(list(lout.glob("*.json")))
            spawned_count = int(roster.get("spawned_count") or 0)
            unmet = []
            if min_ledger > 0 and ledger_count < min_ledger:
                unmet.append(f"Research Ledger has {ledger_count}/{min_ledger} entries")
            if min_spawned > 0 and spawned_count < min_spawned:
                unmet.append(f"spawned {spawned_count}/{min_spawned} specialist peers")
            if unmet:
                msg = (
                    "Rejected premature done: "
                    + "; ".join(unmet)
                    + ". Keep exploring, spawn independent specialists/falsifiers, and record "
                    "concrete hypotheses, experiments, or refutations in the Research Ledger before concluding."
                )
                print(json.dumps({"ok": False, "rejected": True, "error": msg}), file=sys.stderr)
                return 1
    done_dir = room_dir / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    summary = " ".join(args.summary) if args.summary else "done"
    marker = {"peer": peer, "ts": _now_iso(), "summary": summary}
    tmp = done_dir / f".{peer}.json.tmp"
    dst = done_dir / f"{peer}.json"
    tmp.write_text(json.dumps(marker), encoding="utf-8")
    tmp.replace(dst)
    print(json.dumps({"ok": True, "done": peer}))
    return 0


def cmd_spawn(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    prompt_text = args.prompt
    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
    payload = {
        "op": "spawn",
        "requested_by": peer,
        "peer": args.name,
        "prompt": prompt_text or f"Assist the swarm as `{args.name}`.",
        "agent": args.agent,
    }
    req_id = _queue_control(room_dir, payload)
    print(json.dumps({"ok": True, "queued": req_id, "op": "spawn", "peer": args.name}))
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    payload = {
        "op": "remove",
        "requested_by": peer,
        "peer": args.name,
        "reason": args.reason or "removed",
    }
    req_id = _queue_control(room_dir, payload)
    print(json.dumps({"ok": True, "queued": req_id, "op": "remove", "peer": args.name}))
    return 0


def cmd_reply(args: argparse.Namespace) -> int:
    args.to = "user"
    args.tag = "reply"
    return cmd_post(args)


def cmd_peers(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peers_file = room_dir / "peers.json"
    if peers_file.exists():
        print(peers_file.read_text(encoding="utf-8"))
    else:
        print(json.dumps({"active": _env("FLOTILLA_PEERS", "").split(","), "removed": {}, "done": {}}))
    return 0


def cmd_ledger_add(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    if args.file:
        body = Path(args.file).read_text(encoding="utf-8")
    elif args.body:
        body = " ".join(args.body)
    else:
        body = sys.stdin.read()
    out = room_dir / "ledger_outbox"
    out.mkdir(parents=True, exist_ok=True)
    eid = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.json"
    payload = {
        "ts": _now_iso(),
        "author": peer,
        "kind": args.kind,
        "status": args.status,
        "title": args.title,
        "body": body,
        "refs": list(args.ref or []),
    }
    tmp = out / f".{eid}.tmp"
    dst = out / eid
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(dst)
    print(json.dumps({"ok": True, "queued": eid, "kind": args.kind, "title": args.title}))
    return 0


def cmd_ledger_list(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    ledger_file = room_dir / "ledger.json"
    if not ledger_file.exists():
        print("[]" if args.json else "(Research ledger is empty)")
        return 0
    raw = ledger_file.read_text(encoding="utf-8")
    if args.json:
        print(raw)
        return 0
    entries = json.loads(raw)
    if not entries:
        print("(Research ledger is empty)")
        return 0
    for e in entries:
        refs = f" refs={','.join(e.get('refs') or [])}" if e.get("refs") else ""
        print(f"[{e['id']}] ({e['kind']} | {e['status']}) by {e['author']}{refs}: {e['title']}\n{e['body']}\n")
    return 0


def cmd_share(args: argparse.Namespace) -> int:
    import base64
    room_dir = _room_dir()
    src = Path(args.path)
    if not src.is_file():
        print(json.dumps({"ok": False, "error": f"File not found: {src}"}), file=sys.stderr)
        return 1
    data = src.read_bytes()
    if len(data) > 512 * 1024:
        print(json.dumps({"ok": False, "error": "Shared file exceeds 512 KB limit."}), file=sys.stderr)
        return 1
    alias = Path(args.name or src.name).name
    out = room_dir / "shared_outbox"
    out.mkdir(parents=True, exist_ok=True)
    fid = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.json"
    payload = {
        "ts": _now_iso(),
        "author": _peer(),
        "name": alias,
        "content_b64": base64.b64encode(data).decode("ascii"),
    }
    tmp = out / f".{fid}.tmp"
    dst = out / fid
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(dst)
    print(json.dumps({"ok": True, "shared": alias, "bytes": len(data)}))
    return 0


def cmd_shared(args: argparse.Namespace) -> int:
    sdir = _room_dir() / "shared"
    files = sorted(p.name for p in sdir.iterdir() if p.is_file()) if sdir.is_dir() else []
    print(json.dumps({"files": files, "dir": str(sdir)}))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    import shutil
    alias = Path(args.name).name
    src = _room_dir() / "shared" / alias
    if not src.is_file():
        print(json.dumps({"ok": False, "error": f"Shared file '{alias}' not found."}), file=sys.stderr)
        return 1
    if args.dest:
        dst = Path(args.dest)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(json.dumps({"ok": True, "path": str(dst)}))
    else:
        print(src.read_text(encoding="utf-8", errors="replace"))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    room_dir = _room_dir()
    peer = _peer()
    msgs = _load_messages(room_dir, peer)
    done_dir = room_dir / "done"
    done_peers = sorted(p.stem for p in done_dir.glob("*.json")) if done_dir.exists() else []
    print(
        json.dumps(
            {
                "room_id": _env("FLOTILLA_ROOM_ID", "default"),
                "peer": peer,
                "transport": _transport(),
                "message_count": len(msgs),
                "done_peers": done_peers,
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="collab", description="Flotilla room messaging & swarm control CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_post = sub.add_parser("post", help="Post a message to the room")
    p_post.add_argument("message", nargs="*")
    p_post.add_argument("--file")
    p_post.add_argument("--to", default="all")
    p_post.add_argument("--tag", default="message")
    p_post.set_defaults(func=cmd_post)

    p_reply = sub.add_parser("reply", help="Send a consumer-facing reply to the user")
    p_reply.add_argument("message", nargs="*")
    p_reply.add_argument("--file")
    p_reply.set_defaults(func=cmd_reply)

    p_read = sub.add_parser("read", help="Read unread messages")
    p_read.add_argument("--wait", type=float, default=0.0)
    p_read.add_argument("--all", action="store_true")
    p_read.add_argument("--include-self", action="store_true")
    p_read.add_argument("--json", action="store_true")
    p_read.set_defaults(func=cmd_read)

    p_hist = sub.add_parser("history", help="Show room transcript")
    p_hist.add_argument("--limit", type=int, default=0)
    p_hist.add_argument("--json", action="store_true")
    p_hist.set_defaults(func=cmd_history)

    p_done = sub.add_parser("done", help="Mark this participant as finished")
    p_done.add_argument("summary", nargs="*")
    p_done.set_defaults(func=cmd_done)

    p_spawn = sub.add_parser("spawn", help="Dynamically add a new peer to this swarm room")
    p_spawn.add_argument("name", help="Unique peer name")
    p_spawn.add_argument("--prompt", default="", help="Assignment prompt for the new peer")
    p_spawn.add_argument("--prompt-file", help="File containing the prompt for the new peer")
    p_spawn.add_argument("--agent", default=None, help="Named agent key from workflow/task `agents`")
    p_spawn.set_defaults(func=cmd_spawn)

    p_rm = sub.add_parser("remove", help="Remove an active peer from this swarm room")
    p_rm.add_argument("name", help="Active peer name to remove")
    p_rm.add_argument("--reason", default="", help="Optional removal reason")
    p_rm.set_defaults(func=cmd_remove)

    p_peers = sub.add_parser("peers", help="List active, done, and removed peers")
    p_peers.set_defaults(func=cmd_peers)

    p_ledger = sub.add_parser("ledger", help="Read or append to the shared Research Ledger")
    lsub = p_ledger.add_subparsers(dest="ledger_cmd", required=True)
    p_ladd = lsub.add_parser("add", help="Add an entry to the Research Ledger")
    p_ladd.add_argument(
        "--kind",
        default="hypothesis",
        help="Entry kind (e.g. hypothesis, design, experiment, benchmark, finding, refutation, dead_end, subproblem, result, lemma).",
    )
    p_ladd.add_argument(
        "--status",
        default="proposed",
        choices=["proposed", "verified", "falsified", "open"],
    )
    p_ladd.add_argument("--title", required=True)
    p_ladd.add_argument("--ref", action="append", default=[])
    p_ladd.add_argument("--file")
    p_ladd.add_argument("body", nargs="*")
    p_ladd.set_defaults(func=cmd_ledger_add)

    p_llist = lsub.add_parser("list", help="List Research Ledger entries")
    p_llist.add_argument("--json", action="store_true")
    p_llist.set_defaults(func=cmd_ledger_list)

    p_share = sub.add_parser("share", help="Share a local file read-only with all peers in this room")
    p_share.add_argument("path")
    p_share.add_argument("--name", default=None)
    p_share.set_defaults(func=cmd_share)

    p_shared = sub.add_parser("shared", help="List files shared across this room")
    p_shared.set_defaults(func=cmd_shared)

    p_fetch = sub.add_parser("fetch", help="Read or copy a shared file from this room")
    p_fetch.add_argument("name")
    p_fetch.add_argument("dest", nargs="?", default=None)
    p_fetch.set_defaults(func=cmd_fetch)

    p_status = sub.add_parser("status", help="Show room status")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF
fi

# Pure POSIX sh fallback for containers without python3 (e.g. node:22-slim, alpine, rust)
ROOM_ID="${FLOTILLA_ROOM_ID:-default}"
BOARD_PATH="${FLOTILLA_BOARD_PATH:-/run/flotilla/board}"
PEER="${FLOTILLA_PEER_NAME:-peer}"
ROOM_DIR="${BOARD_PATH}/${ROOM_ID}"
mkdir -p "${ROOM_DIR}/outbox" "${ROOM_DIR}/inbox" "${ROOM_DIR}/done" "${ROOM_DIR}/cursors" "${ROOM_DIR}/control"

json_escape() {
    printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n' ' '
}

CMD="${1:-}"
[ -n "$CMD" ] || { echo "Usage: collab {post|read|history|done|spawn|remove|peers|status}" >&2; exit 2; }
shift

case "$CMD" in
    post|reply)
        TO="all"
        TAG="message"
        if [ "$CMD" = "reply" ]; then
            TO="user"
            TAG="reply"
        fi
        FILE=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --to) TO="$2"; shift 2 ;;
                --tag) TAG="$2"; shift 2 ;;
                --file) FILE="$2"; shift 2 ;;
                *) break ;;
            esac
        done
        if [ -n "$FILE" ]; then
            BODY="$(cat "$FILE")"
        elif [ $# -gt 0 ]; then
            BODY="$*"
        else
            BODY="$(cat)"
        fi
        TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        MSG_ID="$(date +%s)_$$_$(od -An -N2 -tx1 /dev/urandom 2>/dev/null | tr -d ' \n' || echo 00).json"
        TMP="${ROOM_DIR}/outbox/.${MSG_ID}.tmp"
        DST="${ROOM_DIR}/outbox/${MSG_ID}"
        printf '{"ts":"%s","room_id":"%s","sender":"%s","to":"%s","tag":"%s","body":"%s"}\n' \
            "$TS" "$(json_escape "$ROOM_ID")" "$(json_escape "$PEER")" \
            "$(json_escape "$TO")" "$(json_escape "$TAG")" "$(json_escape "$BODY")" > "$TMP"
        mv "$TMP" "$DST"
        printf '{"ok":true,"queued":"%s"}\n' "$MSG_ID"
        ;;
    spawn)
        TARGET="${1:-}"
        shift
        PROMPT=""
        AGENT=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --prompt) PROMPT="$2"; shift 2 ;;
                --agent) AGENT="$2"; shift 2 ;;
                *) shift ;;
            esac
        done
        REQ_ID="$(date +%s)_$$_$(od -An -N2 -tx1 /dev/urandom 2>/dev/null | tr -d ' \n' || echo 00).json"
        TMP="${ROOM_DIR}/control/.${REQ_ID}.tmp"
        DST="${ROOM_DIR}/control/${REQ_ID}"
        if [ -n "$AGENT" ]; then
            AGENT_JSON="\"$(json_escape "$AGENT")\""
        else
            AGENT_JSON="null"
        fi
        printf '{"op":"spawn","requested_by":"%s","peer":"%s","prompt":"%s","agent":%s}\n' \
            "$(json_escape "$PEER")" "$(json_escape "$TARGET")" "$(json_escape "$PROMPT")" "$AGENT_JSON" > "$TMP"
        mv "$TMP" "$DST"
        printf '{"ok":true,"queued":"%s","op":"spawn","peer":"%s"}\n' "$REQ_ID" "$TARGET"
        ;;
    remove)
        TARGET="${1:-}"
        shift
        REASON="removed"
        while [ $# -gt 0 ]; do
            case "$1" in
                --reason) REASON="$2"; shift 2 ;;
                *) shift ;;
            esac
        done
        REQ_ID="$(date +%s)_$$_$(od -An -N2 -tx1 /dev/urandom 2>/dev/null | tr -d ' \n' || echo 00).json"
        TMP="${ROOM_DIR}/control/.${REQ_ID}.tmp"
        DST="${ROOM_DIR}/control/${REQ_ID}"
        printf '{"op":"remove","requested_by":"%s","peer":"%s","reason":"%s"}\n' \
            "$(json_escape "$PEER")" "$(json_escape "$TARGET")" "$(json_escape "$REASON")" > "$TMP"
        mv "$TMP" "$DST"
        printf '{"ok":true,"queued":"%s","op":"remove","peer":"%s"}\n' "$REQ_ID" "$TARGET"
        ;;
    peers)
        if [ -f "${ROOM_DIR}/peers.json" ]; then
            cat "${ROOM_DIR}/peers.json"
        else
            echo "{\"active\":[],\"removed\":{},\"done\":{}}"
        fi
        ;;
    read|history)
        WAIT=0
        JSON_OUT=0
        ALL=0
        [ "$CMD" = "history" ] && ALL=1
        while [ $# -gt 0 ]; do
            case "$1" in
                --wait) WAIT="$2"; shift 2 ;;
                --json) JSON_OUT=1; shift ;;
                --all|--include-self) ALL=1; shift ;;
                --limit) shift 2 ;;
                *) shift ;;
            esac
        done
        CURSOR_FILE="${ROOM_DIR}/cursors/${PEER}.cursor"
        CURSOR=0
        [ "$ALL" -eq 0 ] && [ -f "$CURSOR_FILE" ] && CURSOR="$(cat "$CURSOR_FILE" 2>/dev/null || echo 0)"
        ELAPSED=0
        while :; do
            FOUND=0
            OUT_LINES=""
            MAX_SEQ="$CURSOR"
            for f in "${ROOM_DIR}/inbox"/*.json; do
                [ -f "$f" ] || continue
                BASE="$(basename "$f" .json)"
                SEQ="$(expr "$BASE" + 0 2>/dev/null || echo 0)"
                if [ "$ALL" -eq 1 ] || [ "$SEQ" -gt "$CURSOR" ]; then
                    FOUND=1
                    [ "$SEQ" -gt "$MAX_SEQ" ] && MAX_SEQ="$SEQ"
                    LINE="$(cat "$f")"
                    if [ -z "$OUT_LINES" ]; then
                        OUT_LINES="$LINE"
                    else
                        OUT_LINES="${OUT_LINES}
${LINE}"
                    fi
                fi
            done
            if [ "$FOUND" -eq 1 ] || [ "$ELAPSED" -ge "${WAIT%.*}" ]; then
                [ "$ALL" -eq 0 ] && [ "$FOUND" -eq 1 ] && printf '%s' "$MAX_SEQ" > "$CURSOR_FILE"
                if [ "$JSON_OUT" -eq 1 ]; then
                    if [ "$FOUND" -eq 1 ]; then
                        printf '[%s]\n' "$(printf '%s\n' "$OUT_LINES" | paste -sd, -)"
                    else
                        echo "[]"
                    fi
                else
                    [ "$FOUND" -eq 1 ] && printf '%s\n' "$OUT_LINES"
                fi
                exit 0
            fi
            sleep 1
            ELAPSED=$((ELAPSED + 1))
        done
        ;;
    done)
        SUMMARY="${*:-done}"
        TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        TMP="${ROOM_DIR}/done/.${PEER}.json.tmp"
        DST="${ROOM_DIR}/done/${PEER}.json"
        printf '{"peer":"%s","ts":"%s","summary":"%s"}\n' \
            "$(json_escape "$PEER")" "$TS" "$(json_escape "$SUMMARY")" > "$TMP"
        mv "$TMP" "$DST"
        printf '{"ok":true,"done":"%s"}\n' "$PEER"
        ;;
    status)
        echo "{\"room_id\":\"${ROOM_ID}\",\"peer\":\"${PEER}\",\"transport\":\"host_relay\"}"
        ;;
    *)
        echo "Unknown collab subcommand: $CMD" >&2
        exit 2
        ;;
esac
"""


ControlHandler = Callable[[ControlRequest], Awaitable[None]]


class CollabBridge:
    """Host-coordinated peer messaging bridge with optional dynamic peer spawn/remove."""

    def __init__(
        self,
        *,
        room_id: str,
        board: BoardConfig,
        participants: list[CollabParticipant],
        service_envs: dict[str, ServiceEnvironment],
        event_log: EventLog | None = None,
        node_name: str | None = None,
        on_spawn: ControlHandler | None = None,
        on_remove: ControlHandler | None = None,
        control_channel: ControlChannel | None = None,
        agent_models: dict[str, str] | None = None,
        default_model: str | None = None,
        initial_ledger: list[dict[str, Any]] | None = None,
        initial_shared_dir: Path | None = None,
        initial_messages: list[dict[str, Any]] | None = None,
        spend_cap_usd: float | None = None,
        prior_spend_usd: float = 0.0,
    ) -> None:
        self.room_id = board.room_id or room_id
        self.board = board
        self.participants: list[CollabParticipant] = list(participants)
        self.service_envs: dict[str, ServiceEnvironment] = dict(service_envs)
        self._event_log = event_log
        self._node_name = node_name or self.room_id
        self._on_spawn = on_spawn
        self._on_remove = on_remove
        self._control_channel = control_channel
        self._agent_models: dict[str, str] = dict(agent_models or {})
        self._default_model = default_model

        self._messages: list[CollabMessage] = []
        if initial_messages:
            for row in initial_messages:
                with contextlib.suppress(Exception):
                    self._messages.append(
                        CollabMessage(
                            seq=len(self._messages) + 1,
                            ts=str(row.get("ts") or datetime.now(UTC).isoformat()),
                            room_id=self.room_id,
                            sender=str(row.get("sender") or "peer"),
                            to=str(row.get("to") or "all"),
                            tag=str(row.get("tag") or "message"),
                            body=str(row.get("body") or ""),
                        )
                    )
        self._done_peers: dict[str, str] = {}
        self._removed_peers: dict[str, str] = {}
        self._membership_events: list[MembershipEvent] = []
        self._ledger: list[LedgerEntry] = []
        if initial_ledger:
            seen_ids: set[str] = set()
            valid_statuses = {"proposed", "verified", "falsified", "open"}
            for row in initial_ledger:
                if not isinstance(row, dict):
                    continue
                eid = str(row.get("id") or f"L{len(self._ledger) + 1}")
                if eid in seen_ids:
                    continue
                st = str(row.get("status") or "proposed").lower()
                if st not in valid_statuses:
                    st = "proposed"
                entry = LedgerEntry(
                    id=eid,
                    ts=str(row.get("ts") or datetime.now(UTC).isoformat()),
                    author=str(row.get("author") or "peer"),
                    kind=str(row.get("kind") or "hypothesis"),
                    status=st,  # type: ignore[arg-type]
                    title=str(row.get("title") or eid),
                    body=str(row.get("body") or ""),
                    refs=[str(r) for r in (row.get("refs") or []) if r],
                )
                seen_ids.add(eid)
                self._ledger.append(entry)
        self._shared_files: dict[str, bytes] = {}
        if initial_shared_dir is not None and Path(initial_shared_dir).is_dir():
            sroot = Path(initial_shared_dir)
            skip_names = {
                "room-transcript.json",
                "room-transcript.jsonl",
                "ledger.json",
                "run-manifest.json",
                "session.json",
                "events.jsonl",
                "shell_agent_trace.json",
            }
            for item in sorted(sroot.rglob("*")):
                if not item.is_file() or item.name in skip_names or item.name.startswith("."):
                    continue
                if item.name in self._shared_files:
                    continue
                try:
                    raw = item.read_bytes()
                except OSError:
                    continue
                if len(raw) <= 2 * 1024 * 1024:
                    self._shared_files[item.name] = raw
        init_seq = len(self._messages)
        self._delivered_shared: dict[str, set[str]] = {p.name: set() for p in participants}
        self._delivered_seq: dict[str, int] = {p.name: init_seq for p in participants}
        self._push_seq: dict[str, int] = {p.name: init_seq for p in participants}
        self._spawned_count: int = 0
        self._last_activity_mono: float = time.monotonic()
        self._stop_reason: str = "running"
        self._relay_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._spend_cap_usd: float | None = (
            float(spend_cap_usd)
            if spend_cap_usd is not None and spend_cap_usd > 0
            else (
                float(board.spend_cap_usd)
                if board.spend_cap_usd is not None and board.spend_cap_usd > 0
                else None
            )
        )
        self._prior_spend_usd: float = max(0.0, float(prior_spend_usd or 0.0))
        self._turn_spend_usd: float = 0.0
        self._peer_spend_usd: dict[str, float] = {}
        self._model_usage_live: dict[str, dict[str, Any]] = {}
        self._last_spend_emit_mono: float = 0.0
        self._last_spend_emit_usd: float = self._prior_spend_usd
        self._peer_last_budget_notice_usd: dict[str, float] = {}
        self._budget_warned_tiers: set[int] = set()
        self._pause_requested: bool = False
        self._pause_reason: str | None = None
        self._budget_cap_hit: bool = False

    @property
    def container_room_dir(self) -> str:
        return f"{self.board.mount_path.rstrip('/')}/{self.room_id}"

    @property
    def active_participants(self) -> list[CollabParticipant]:
        return [p for p in self.participants if p.name not in self._removed_peers]

    @property
    def messages(self) -> list[CollabMessage]:
        return list(self._messages)

    @property
    def done_peers(self) -> dict[str, str]:
        return dict(self._done_peers)

    @property
    def removed_peers(self) -> dict[str, str]:
        return dict(self._removed_peers)

    @property
    def membership_events(self) -> list[MembershipEvent]:
        return list(self._membership_events)

    @property
    def stop_reason(self) -> str:
        return self._stop_reason

    @property
    def total_spend_usd(self) -> float:
        return round(self._prior_spend_usd + self._turn_spend_usd, 6)

    @property
    def turn_spend_usd(self) -> float:
        return round(self._turn_spend_usd, 6)

    @property
    def spend_cap_usd(self) -> float | None:
        return self._spend_cap_usd

    @property
    def pause_requested(self) -> bool:
        return self._pause_requested

    @property
    def pause_reason(self) -> str | None:
        return self._pause_reason

    @property
    def budget_cap_hit(self) -> bool:
        return self._budget_cap_hit

    def budget_snapshot(self, peer_name: str | None = None) -> dict[str, Any]:
        total = self.total_spend_usd
        cap = self._spend_cap_usd
        remaining = round(max(0.0, cap - total), 4) if cap is not None else None
        pct = round((total / cap) * 100.0, 1) if (cap is not None and cap > 0) else None
        snap: dict[str, Any] = {
            "total_spend_usd": round(total, 4),
            "turn_spend_usd": round(self._turn_spend_usd, 4),
            "spend_cap_usd": round(cap, 2) if cap is not None else None,
            "remaining_usd": remaining,
            "pct_used": pct,
            "pause_requested": self._pause_requested,
            "pause_reason": self._pause_reason,
            "budget_cap_hit": self._budget_cap_hit,
        }
        if peer_name:
            snap["peer_spend_usd"] = round(self._peer_spend_usd.get(peer_name, 0.0), 4)
        else:
            snap["per_peer_spend_usd"] = {
                k: round(v, 4) for k, v in sorted(self._peer_spend_usd.items())
            }
        return snap

    def _emit_spend_event(self, *, force: bool = False) -> None:
        if self._event_log is None:
            return
        now = time.monotonic()
        total = self.total_spend_usd
        if (
            not force
            and abs(total - self._last_spend_emit_usd) < 0.25
            and (now - self._last_spend_emit_mono) < 4.0
        ):
            return
        self._last_spend_emit_mono = now
        self._last_spend_emit_usd = total
        self._event_log.emit(
            "spend_update",
            node=self._node_name,
            room_id=self.room_id,
            data={
                "total_cost_usd": round(total, 6),
                "turn_cost_usd": round(self._turn_spend_usd, 6),
                "spend_cap_usd": self._spend_cap_usd,
                "budget_cap_hit": self._budget_cap_hit,
                "pause_requested": self._pause_requested,
                "model_usage": {
                    k: {
                        "n_input_tokens": int(v["n_input_tokens"]),
                        "n_output_tokens": int(v["n_output_tokens"]),
                        "cost_usd": round(float(v["cost_usd"]), 6),
                    }
                    for k, v in self._model_usage_live.items()
                },
            },
        )

    def record_spend(
        self,
        *,
        peer_name: str,
        model: str,
        n_input_tokens: int,
        n_output_tokens: int,
        delta_cost_usd: float,
    ) -> dict[str, Any]:
        """Record live incremental LLM spend and enforce the shared swarm spend cap."""
        delta = max(0.0, float(delta_cost_usd or 0.0))
        self._turn_spend_usd = round(self._turn_spend_usd + delta, 8)
        self._peer_spend_usd[peer_name] = round(self._peer_spend_usd.get(peer_name, 0.0) + delta, 8)
        mu = self._model_usage_live.setdefault(
            model, {"n_input_tokens": 0, "n_output_tokens": 0, "cost_usd": 0.0}
        )
        mu["n_input_tokens"] += max(0, int(n_input_tokens or 0))
        mu["n_output_tokens"] += max(0, int(n_output_tokens or 0))
        mu["cost_usd"] = round(float(mu["cost_usd"]) + delta, 8)

        milestone_hit = False
        cap = self._spend_cap_usd
        total = self.total_spend_usd
        if cap is not None and cap > 0:
            pct = (total / cap) * 100.0
            for tier in (50, 75, 90):
                if pct >= tier and tier not in self._budget_warned_tiers:
                    self._budget_warned_tiers.add(tier)
                    milestone_hit = True
                    rem = max(0.0, cap - total)
                    self._append_system_message(
                        f"Swarm spend reached {tier}% (${total:.2f} / ${cap:.2f}, "
                        f"${rem:.2f} remaining). Factor remaining budget into model choices and spawns.",
                        tag="budget",
                    )
            if total >= cap and not self._budget_cap_hit:
                self._budget_cap_hit = True
                self._pause_requested = True
                self._pause_reason = f"Spend cap reached (${total:.2f} / ${cap:.2f})"
                self._budget_warned_tiers.add(100)
                milestone_hit = True
                self._append_system_message(
                    f"Spend cap reached (${total:.2f} / ${cap:.2f}). Wrap up cleanly: save current "
                    "artifacts to /outputs/ and shared files, record findings in Ledger/Forum, "
                    "and pause. The operator can raise the spend cap anytime to resume.",
                    tag="budget_cap",
                )
        self._emit_spend_event(force=milestone_hit)
        return self.budget_snapshot(peer_name)

    def set_spend_cap(
        self, new_cap_usd: float | None, *, actor: str = "operator"
    ) -> dict[str, Any]:
        """Update or clear the live swarm spend cap mid-run."""
        eff = float(new_cap_usd) if (new_cap_usd is not None and float(new_cap_usd) > 0) else None
        self._spend_cap_usd = eff
        total = self.total_spend_usd
        if eff is None or total < eff:
            self._budget_cap_hit = False
            if self._pause_reason and self._pause_reason.startswith("Spend cap reached"):
                self._pause_requested = False
                self._pause_reason = None
            if eff is not None and eff > 0:
                pct = (total / eff) * 100.0
                self._budget_warned_tiers = {t for t in self._budget_warned_tiers if pct >= t}
            else:
                self._budget_warned_tiers.clear()
        else:
            self._budget_cap_hit = True
            self._pause_requested = True
            self._pause_reason = f"Spend cap reached (${total:.2f} / ${eff:.2f})"
        desc = f"${eff:.2f}" if eff is not None else "unlimited"
        rem_txt = f" (${max(0.0, eff - total):.2f} remaining)" if eff is not None else ""
        self._append_system_message(
            f"Operator ({actor}) updated swarm spend cap to {desc} "
            f"(current spend: ${total:.2f}{rem_txt}).",
            tag="budget",
        )
        self._emit_spend_event(force=True)
        return self.budget_snapshot()

    def request_pause(self, *, reason: str | None = None, actor: str = "operator") -> None:
        """Ask all active peers to save state and pause cleanly without hard-killing sandboxes."""
        self._pause_requested = True
        self._pause_reason = (reason or "").strip() or f"Pause requested by {actor}"
        self._append_system_message(
            f"Operator Pause Request ({actor}): {self._pause_reason}. "
            "Save work-in-progress to /outputs/ and shared files, log current findings to "
            "Ledger/Forum, send a summary via reply_user if you are lead, and call finish_room "
            "to pause cleanly — you can be woken up later with full memory.",
            tag="pause",
        )
        self._emit_spend_event(force=True)

    def format_budget_notice(self, peer_name: str, *, force: bool = False) -> str:
        """Return a concise live spend/pause status banner for piggybacking onto tool results."""
        total = self.total_spend_usd
        cap = self._spend_cap_usd
        mine = self._peer_spend_usd.get(peer_name, 0.0)
        last_seen = self._peer_last_budget_notice_usd.get(peer_name)
        delta_threshold = max(0.75, (cap * 0.05) if cap else 2.0)
        urgent = self._pause_requested or self._budget_cap_hit
        if (
            not urgent
            and not force
            and last_seen is not None
            and (total - last_seen) < delta_threshold
        ):
            return ""
        self._peer_last_budget_notice_usd[peer_name] = total
        if cap is not None and cap > 0:
            pct = (total / cap) * 100.0
            rem = max(0.0, cap - total)
            line = (
                f"[Swarm Spend: ${total:.2f} / ${cap:.2f} ({pct:.0f}% used, "
                f"${rem:.2f} left) · your spend: ${mine:.2f}]"
            )
            if pct >= 85.0 and not urgent:
                line += " Approaching spend cap — favor cheaper models or wrap up cleanly."
        else:
            line = f"[Swarm Spend: ${total:.2f} (no cap set) · your spend: ${mine:.2f}]"
        if urgent:
            line += (
                f"\n[PAUSE ACTIVE: {self._pause_reason or 'Pause requested'}. "
                "Save artifacts/Ledger/Forum now and call finish_room to pause cleanly.]"
            )
        return line

    @staticmethod
    def _recipient_set(to_field: str) -> set[str]:
        return {part.strip().lstrip("@") for part in str(to_field or "").split(",") if part.strip()}

    @classmethod
    def _is_targeted_to(cls, msg: CollabMessage, peer_name: str) -> bool:
        if msg.to == "all":
            return True
        return peer_name in cls._recipient_set(msg.to)

    def consume_unread_for_peer(self, peer_name: str, *, max_items: int = 5) -> list[CollabMessage]:
        """Return new direct, group-DM, broadcast, or human-steering messages since `peer_name`'s last check."""
        last_seq = self._push_seq.get(peer_name, 0)
        unseen = [
            m
            for m in self._messages
            if m.seq > last_seq
            and m.sender != peer_name
            and self._is_targeted_to(m, peer_name)
            and m.tag not in ("membership", "file_shared")
        ]
        if self._messages:
            self._push_seq[peer_name] = self._messages[-1].seq
        return unseen[-max_items:]

    def post_message_direct(
        self,
        *,
        sender: str,
        to: str = "all",
        body: str,
        tag: str = "message",
        recipients: list[str] | None = None,
    ) -> CollabMessage:
        """Append a room broadcast, 1-on-1 DM, or Group DM in-process with zero container exec latency."""
        if recipients:
            clean_recips = sorted(
                {
                    r.strip().lstrip("@")
                    for r in recipients
                    if r and r.strip() and r.strip() != sender
                }
            )
            eff_to = ",".join(clean_recips) if clean_recips else "all"
            eff_tag = (
                "group_dm" if len(clean_recips) > 1 else ("dm" if len(clean_recips) == 1 else tag)
            )
        else:
            raw_parts = [p.strip().lstrip("@") for p in str(to or "all").split(",") if p.strip()]
            if len(raw_parts) > 1:
                eff_to = ",".join(sorted({p for p in raw_parts if p != sender})) or "all"
                eff_tag = "group_dm" if "," in eff_to else "dm"
            else:
                eff_to = raw_parts[0] if raw_parts else "all"
                eff_tag = tag or ("dm" if eff_to != "all" else "message")
        msg = CollabMessage(
            seq=len(self._messages) + 1,
            ts=datetime.now(UTC).isoformat(),
            room_id=self.room_id,
            sender=sender,
            to=eff_to,
            tag=eff_tag,
            body=body,
        )
        self._messages.append(msg)
        self._last_activity_mono = time.monotonic()
        if self._event_log is not None:
            participants = (
                sorted({sender, *self._recipient_set(eff_to)})
                if eff_to != "all" and not eff_to.startswith("#")
                else []
            )
            self._event_log.emit(
                "message",
                node=self._node_name,
                room_id=self.room_id,
                actor=msg.sender,
                target=msg.to,
                data={
                    "seq": msg.seq,
                    "tag": msg.tag,
                    "body": msg.body,
                    **({"participants": participants} if participants else {}),
                },
            )
        return msg

    def read_dms_for_peer(
        self,
        peer_name: str,
        *,
        with_peer: str | None = None,
        limit: int = 30,
    ) -> list[CollabMessage]:
        """Return 1-on-1 and Group DMs involving `peer_name` (optionally filtered to `with_peer`)."""
        out: list[CollabMessage] = []
        for m in self._messages:
            if m.to in ("all", "") or m.to.startswith("#") or m.sender == "system":
                continue
            members = {m.sender, *self._recipient_set(m.to)}
            if peer_name not in members:
                continue
            if with_peer and with_peer not in members:
                continue
            out.append(m)
        return out[-limit:]

    @property
    def ledger_entries(self) -> list[LedgerEntry]:
        return list(self._ledger)

    @property
    def shared_file_names(self) -> list[str]:
        return sorted(self._shared_files.keys())

    @property
    def leader_name(self) -> str | None:
        for p in self.active_participants:
            if p.leader:
                return p.name
        active = self.active_participants
        return active[0].name if active else None

    def env_for_participant(self, participant_name: str) -> dict[str, str]:
        return {
            "FLOTILLA_ROOM_ID": self.room_id,
            "FLOTILLA_BOARD_PATH": self.board.mount_path,
            "FLOTILLA_BOARD_TRANSPORT": self.board.transport,
            "FLOTILLA_PEER_NAME": participant_name,
            "FLOTILLA_PEERS": ",".join(p.name for p in self.active_participants),
            "FLOTILLA_COLLAB_CLI": self.board.cli_path,
            "FLOTILLA_DYNAMIC_SWARM": "1" if self.board.dynamic else "0",
        }

    def prompt_preamble(self, participant: CollabParticipant) -> str:
        peers = ", ".join(p.name for p in self.active_participants if p.name != participant.name)
        cli = Path(self.board.cli_path).name
        role_note = " You are the room leader." if participant.leader else ""
        lines = [
            "\n\n---",
            f"## Collaboration Room (`{self.room_id}`)",
            f"You are `{participant.name}` collaborating with peers: {peers or '(none yet)'}.{role_note}",
            "Note: each peer runs in its own isolated container filesystem — share code/findings inline via `collab post`, not local `/tmp` file paths.",
            f"Use `{cli}` to coordinate:",
            f'- `{cli} post "<message>"` (optional `--to <peer>` or `--tag <tag>`)',
            f'- `{cli} reply "<message>"` (send a direct user-facing response)',
            f"- `{cli} read --wait 15` (read unread peer or user messages)",
            f"- `{cli} history` (view full room transcript)",
            f'- `{cli} ledger add --kind <hypothesis|design|experiment|benchmark|finding|refutation|dead_end|subproblem|result> --title "..." "<details>"` (record structured findings in the shared Research Ledger)',
            f"- `{cli} ledger list` (read all peers' hypotheses, verified results, refutations, and dead ends)",
            f"- `{cli} share <path>` / `{cli} shared` / `{cli} fetch <name> [dest]` (share scripts, proofs, or data across isolated peer sandboxes)",
            f'- `{cli} done "<summary>"` when your work in this room is complete.',
        ]
        if self.board.dynamic:
            can_spawn = self.board.allow_spawn == "any" or (
                self.board.allow_spawn == "leader" and participant.leader
            )
            can_remove = self.board.allow_remove == "any" or (
                self.board.allow_remove == "leader" and participant.leader
            )
            lines.append(f"- `{cli} peers` (list active, done, and removed peers)")
            if can_spawn:
                lines.append(
                    f'- `{cli} spawn <name> --prompt "<assignment>" [--agent <agent_key>]` '
                    f"(dynamically boot a new peer in its own parallel sandbox; max active peers: {self.board.max_peers})"
                )
                if self._agent_models:
                    avail = ", ".join(f"`{k}` ({m})" for k, m in sorted(self._agent_models.items()))
                    lines.append(f"  Available `--agent` keys: {avail}")
            if can_remove:
                lines.append(
                    f'- `{cli} remove <name> [--reason "<why>"]` (remove a peer from the swarm)'
                )
        if participant.leader and (
            self.board.min_ledger_entries > 0 or self.board.min_peers_spawned > 0
        ):
            reqs: list[str] = []
            if self.board.min_peers_spawned > 0:
                reqs.append(f"at least {self.board.min_peers_spawned} spawned specialist peer(s)")
            if self.board.min_ledger_entries > 0:
                reqs.append(f"at least {self.board.min_ledger_entries} Research Ledger entries")
            lines.append(
                f"Room exploration floor before `{cli} done` / `finish_room`: {' and '.join(reqs)}."
            )
        if self._spend_cap_usd is not None:
            rem = max(0.0, self._spend_cap_usd - self.total_spend_usd)
            lines.append(
                f"Swarm Spend Cap: ${self._spend_cap_usd:.2f} "
                f"(spent so far: ${self.total_spend_usd:.2f}, remaining: ${rem:.2f}). "
                "There is no artificial step limit — work freely, collaborate directly with peers, "
                "watch live spend updates, and pause cleanly if the cap is reached or the operator asks."
            )
        else:
            lines.append(
                f"Live Swarm Spend: ${self.total_spend_usd:.2f} (no spend cap set, no artificial step limit). "
                "Work freely, collaborate directly with peers, and pause cleanly if the operator asks."
            )
        return "\n".join(lines) + "\n"

    async def _init_container_room(self, env: ServiceEnvironment) -> None:
        room_dir = self.container_room_dir
        res = await env.exec(
            f"mkdir -p {shlex.quote(room_dir)}/inbox "
            f"{shlex.quote(room_dir)}/outbox "
            f"{shlex.quote(room_dir)}/done "
            f"{shlex.quote(room_dir)}/cursors "
            f"{shlex.quote(room_dir)}/control "
            f"{shlex.quote(room_dir)}/ledger_outbox "
            f"{shlex.quote(room_dir)}/shared_outbox "
            f"{shlex.quote(room_dir)}/shared"
        )
        if res.return_code != 0:
            raise RuntimeError(
                f"Failed initializing collab room dir on '{env.service}': "
                f"{res.stderr or res.stdout}"
            )
        if self.board.inject_cli:
            await env.upload_bytes(
                COLLAB_CLI_SCRIPT.encode("utf-8"),
                self.board.cli_path,
                mode="755",
            )

    def _live_peer_envs(
        self, *, dedup_services: bool = False
    ) -> list[tuple[CollabParticipant, ServiceEnvironment]]:
        """Return active, non-done, non-terminated `(participant, env)` pairs for live sync."""
        out: list[tuple[CollabParticipant, ServiceEnvironment]] = []
        seen_services: set[str] = set()
        for p in self.active_participants:
            if p.name in self._done_peers:
                continue
            env = self.service_envs.get(p.name)
            if env is None or getattr(env, "terminated", False):
                continue
            if dedup_services and env.service in seen_services:
                continue
            seen_services.add(env.service)
            out.append((p, env))
        return out

    async def _sync_ledger(self) -> None:
        payload = json.dumps([e.model_dump(mode="json") for e in self._ledger], indent=2).encode(
            "utf-8"
        )
        ledger_path = f"{self.container_room_dir}/ledger.json"
        targets = self._live_peer_envs(dedup_services=True)
        if not targets:
            return

        async def _push(env: ServiceEnvironment) -> None:
            with contextlib.suppress(Exception):
                await env.upload_bytes(payload, ledger_path)

        await asyncio.gather(*(_push(env) for _, env in targets))

    async def _sync_shared_files(self) -> None:
        if not self._shared_files:
            return
        targets = self._live_peer_envs()
        if not targets:
            return
        snapshot = list(self._shared_files.items())

        async def _push_peer(p: CollabParticipant, env: ServiceEnvironment) -> None:
            delivered = self._delivered_shared.setdefault(p.name, set())
            for fname, content in snapshot:
                if fname in delivered:
                    continue
                target = f"{self.container_room_dir}/shared/{fname}"
                try:
                    await env.upload_bytes(content, target)
                    delivered.add(fname)
                except Exception:  # noqa: BLE001
                    continue

        await asyncio.gather(*(_push_peer(p, env) for p, env in targets))

    def _ingest_ledger_item(self, item: dict[str, Any]) -> bool:
        entry_id = f"L{len(self._ledger) + 1}"
        kind = str(item.get("kind") or "hypothesis")
        status = str(item.get("status") or "proposed")
        if kind == "refutation" and status == "proposed":
            status = "verified"
        elif kind == "dead_end" and status == "proposed":
            status = "falsified"
        elif kind == "subproblem" and status == "proposed":
            status = "open"
        refs = [str(r) for r in (item.get("refs") or []) if r]
        entry = LedgerEntry(
            id=entry_id,
            ts=item.get("ts") or datetime.now(UTC).isoformat(),
            author=str(item.get("author") or "peer"),
            kind=kind,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            title=str(item.get("title") or entry_id),
            body=str(item.get("body") or ""),
            refs=refs,
        )
        self._ledger.append(entry)
        self._last_activity_mono = time.monotonic()

        # Propagate status updates to referenced claims (refutation -> falsified; verified -> verified)
        if refs:
            ref_set = set(refs)
            for prev in self._ledger[:-1]:
                if prev.id not in ref_set:
                    continue
                if entry.kind == "refutation":
                    prev.status = "falsified"
                elif entry.status == "verified" and prev.status == "proposed":
                    prev.status = "verified"

        if self._event_log is not None:
            self._event_log.emit(
                "ledger_entry",
                node=self._node_name,
                room_id=self.room_id,
                actor=entry.author,
                data=entry.model_dump(mode="json"),
            )
        return True

    def _ingest_shared_item(self, item: dict[str, Any]) -> bool:
        try:
            fname = Path(str(item["name"])).name
            raw = base64.b64decode(str(item["content_b64"]))
        except Exception:  # noqa: BLE001
            return False
        self._shared_files[fname] = raw
        for delivered in self._delivered_shared.values():
            delivered.discard(fname)
        self._last_activity_mono = time.monotonic()
        if self._event_log is not None:
            self._event_log.emit(
                "file_shared",
                node=self._node_name,
                room_id=self.room_id,
                actor=str(item.get("author") or "peer"),
                data={"name": fname, "bytes": len(raw)},
            )
        self._append_system_message(
            f"Peer '{item.get('author', 'peer')}' shared file `{fname}` ({len(raw)} bytes). Use `collab fetch {fname}` to inspect.",
            tag="file_shared",
        )
        return True

    async def _drain_ledger_and_shared(self, env: ServiceEnvironment, room_dir: str) -> int:
        added = 0
        q_lout = shlex.quote(f"{room_dir}/ledger_outbox")
        l_res = await env.exec(
            f"for f in {q_lout}/*.json; do "
            f'[ -f "$f" ] || continue; cat "$f"; printf "\\n"; rm -f "$f"; done'
        )
        ledger_changed = False
        if l_res.return_code == 0:
            for line in (l_res.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if self._ingest_ledger_item(item):
                    ledger_changed = True
                    added += 1

        q_sout = shlex.quote(f"{room_dir}/shared_outbox")
        s_res = await env.exec(
            f"for f in {q_sout}/*.json; do "
            f'[ -f "$f" ] || continue; cat "$f"; printf "\\n"; rm -f "$f"; done'
        )
        shared_changed = False
        if s_res.return_code == 0:
            for line in (s_res.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if self._ingest_shared_item(item):
                    shared_changed = True
                    added += 1

        if ledger_changed:
            await self._sync_ledger()
            await self._sync_peers_roster()
        if shared_changed:
            await self._sync_shared_files()
        return added

    async def _sync_peers_roster(self) -> None:
        roster = json.dumps(
            {
                "room_id": self.room_id,
                "leader": self.leader_name,
                "active": [p.name for p in self.active_participants],
                "done": dict(self._done_peers),
                "removed": dict(self._removed_peers),
                "max_peers": self.board.max_peers,
                "min_ledger_entries": self.board.min_ledger_entries,
                "min_peers_spawned": self.board.min_peers_spawned,
                "ledger_count": len(self._ledger),
                "spawned_count": self._spawned_count,
            },
            indent=2,
        ).encode("utf-8")
        roster_path = f"{self.container_room_dir}/peers.json"
        targets = self._live_peer_envs(dedup_services=True)
        if not targets:
            return

        async def _push(env: ServiceEnvironment) -> None:
            with contextlib.suppress(Exception):
                await env.upload_bytes(roster, roster_path)

        await asyncio.gather(*(_push(env) for _, env in targets))

    def _append_system_message(self, body: str, *, to: str = "all", tag: str = "system") -> None:
        msg = CollabMessage(
            seq=len(self._messages) + 1,
            ts=datetime.now(UTC).isoformat(),
            room_id=self.room_id,
            sender="system",
            to=to,
            tag=tag,
            body=body,
        )
        self._messages.append(msg)
        self._last_activity_mono = time.monotonic()
        if self._event_log is not None:
            self._event_log.emit(
                "message",
                node=self._node_name,
                room_id=self.room_id,
                actor="system",
                target=to,
                data={"seq": msg.seq, "tag": tag, "body": body},
            )

    def _resolve_peer_identity(
        self, participant: CollabParticipant
    ) -> tuple[str | None, str | None, str | None]:
        """Return `(agent_label, model_name, provider)` for a participant."""
        harness_hint: str | None = None
        if isinstance(participant.agent, str):
            agent_label: str | None = participant.agent
            model_name = self._agent_models.get(participant.agent) or self._default_model
        elif participant.agent is not None:
            agent_label = participant.agent.harness or participant.agent.import_path
            harness_hint = participant.agent.harness
            model_name = participant.agent.model or self._default_model
        else:
            agent_label = None
            model_name = self._default_model
        if participant.agent_override and participant.agent_override.model:
            model_name = participant.agent_override.model
        provider = (
            infer_provider(model_name, harness_hint) if (model_name or harness_hint) else None
        )
        return agent_label, model_name, provider

    async def setup(self) -> None:
        seen_services: set[str] = set()
        for participant in self.participants:
            env = self.service_envs[participant.name]
            if env.service not in seen_services:
                seen_services.add(env.service)
                await self._init_container_room(env)
            agent_label, model_name, provider = self._resolve_peer_identity(participant)
            self._membership_events.append(
                MembershipEvent(
                    action="joined",
                    peer=participant.name,
                    agent=agent_label,
                    model=model_name,
                    provider=provider,
                    service=env.service,
                )
            )
            if self._event_log is not None:
                self._event_log.emit(
                    "peer_joined",
                    node=self._node_name,
                    room_id=self.room_id,
                    peer=participant.name,
                    data={
                        "leader": participant.leader,
                        "agent": agent_label,
                        "model": model_name,
                        "provider": provider,
                        "service": env.service,
                        "dynamic": False,
                    },
                )
        await self._sync_peers_roster()
        await self._sync_ledger()
        await self._sync_shared_files()
        self._last_activity_mono = time.monotonic()

    async def add_peer(
        self,
        participant: CollabParticipant,
        svc_env: ServiceEnvironment,
        *,
        spawned_by: str,
    ) -> None:
        """Dynamically attach a newly spawned peer container into this live room."""
        await self._init_container_room(svc_env)
        self.participants = [p for p in self.participants if p.name != participant.name]
        self.participants.append(participant)
        self.service_envs[participant.name] = svc_env
        self._delivered_seq[participant.name] = 0
        self._delivered_shared[participant.name] = set()
        self._removed_peers.pop(participant.name, None)
        self._done_peers.pop(participant.name, None)
        self._spawned_count += 1

        agent_label, model_name, provider = self._resolve_peer_identity(participant)
        self._membership_events.append(
            MembershipEvent(
                action="spawned",
                peer=participant.name,
                actor=spawned_by,
                agent=agent_label,
                model=model_name,
                provider=provider,
                service=svc_env.service,
            )
        )
        if self._event_log is not None:
            self._event_log.emit(
                "peer_joined",
                node=self._node_name,
                room_id=self.room_id,
                peer=participant.name,
                actor=spawned_by,
                data={
                    "leader": participant.leader,
                    "agent": agent_label,
                    "model": model_name,
                    "provider": provider,
                    "service": svc_env.service,
                    "dynamic": True,
                },
            )
        self._append_system_message(
            f"Peer '{participant.name}' joined the room (spawned by '{spawned_by}').",
            tag="membership",
        )
        await self._deliver_pending_messages()
        await self._sync_peers_roster()
        await self._sync_ledger()
        await self._sync_shared_files()

    async def remove_peer(
        self,
        peer_name: str,
        *,
        removed_by: str,
        reason: str | None = None,
    ) -> None:
        """Dynamically remove an active peer from this live room."""
        if peer_name in self._removed_peers:
            return
        reason_str = reason or "removed"
        self._removed_peers[peer_name] = reason_str
        self._membership_events.append(
            MembershipEvent(
                action="removed",
                peer=peer_name,
                actor=removed_by,
                reason=reason_str,
            )
        )
        if self._event_log is not None:
            self._event_log.emit(
                "peer_removed",
                node=self._node_name,
                room_id=self.room_id,
                peer=peer_name,
                actor=removed_by,
                data={"reason": reason_str},
            )
        self._append_system_message(
            f"Peer '{peer_name}' removed by '{removed_by}' ({reason_str}).",
            tag="membership",
        )
        await self._deliver_pending_messages()
        await self._sync_peers_roster()
        await self._sync_ledger()
        await self._sync_shared_files()

    async def notify_peer_exited(self, peer_name: str, *, error: str | None = None) -> None:
        """Record when a peer's agent process exits without calling `collab done` so peers never deadlock."""
        env = self.service_envs.get(peer_name)
        if env is not None:
            with contextlib.suppress(Exception):
                await self._poll_done_markers(env, self.container_room_dir)
        if peer_name in self._done_peers or peer_name in self._removed_peers:
            return
        reason = f"exited with error: {error}" if error else "exited"
        self._done_peers[peer_name] = reason
        self._membership_events.append(
            MembershipEvent(action="done", peer=peer_name, reason=reason)
        )
        if self._event_log is not None:
            self._event_log.emit(
                "peer_done",
                node=self._node_name,
                room_id=self.room_id,
                peer=peer_name,
                data={"summary": reason, "auto": True},
            )
        self._append_system_message(
            f"Peer '{peer_name}' {reason}.",
            tag="membership",
        )
        await self._deliver_pending_messages()
        await self._sync_peers_roster()
        await self._sync_ledger()
        await self._sync_shared_files()

    def should_stop(self) -> tuple[bool, str | None]:
        active = self.active_participants
        if not active:
            return True, "empty_room"
        if self.board.stop_when == "max_rounds":
            if len(self._messages) >= self.board.max_rounds * max(1, len(active)):
                return True, "max_rounds"
            return False, None
        if self.board.stop_when == "leader_done":
            leader = self.leader_name
            if leader and leader in self._done_peers:
                return True, "leader_done"
        if self.board.stop_when == "all_done" and all(p.name in self._done_peers for p in active):
            return True, "all_done"
        if self.board.stop_when == "quiescence":
            idle = time.monotonic() - self._last_activity_mono
            if self._messages and idle >= self.board.quiescence_sec:
                return True, "quiescence"
            if all(p.name in self._done_peers for p in active):
                return True, "all_done"
        return False, None

    async def _deliver_pending_messages(self) -> None:
        if self.board.transport != "host_relay":
            return
        room_dir = self.container_room_dir
        targets = self._live_peer_envs()
        if not targets:
            return

        async def _deliver_one(participant: CollabParticipant, env: ServiceEnvironment) -> None:
            last_seq = self._delivered_seq.get(participant.name, 0)
            pending = [
                m
                for m in self._messages
                if m.seq > last_seq
                and (self._is_targeted_to(m, participant.name) or m.sender == participant.name)
            ]
            for msg in pending:
                inbox_file = f"{room_dir}/inbox/{msg.seq:06d}.json"
                try:
                    await env.upload_bytes(msg.model_dump_json().encode("utf-8"), inbox_file)
                    self._delivered_seq[participant.name] = msg.seq
                except Exception:  # noqa: BLE001
                    break

        await asyncio.gather(*(_deliver_one(p, env) for p, env in targets))

    async def _drain_control_requests(
        self, env: ServiceEnvironment, room_dir: str
    ) -> list[ControlRequest]:
        q_ctrl = shlex.quote(f"{room_dir}/control")
        cmd = (
            f"for f in {q_ctrl}/*.json; do "
            f'[ -f "$f" ] || continue; '
            f'cat "$f"; printf "\\n"; rm -f "$f"; '
            f"done"
        )
        res = await env.exec(cmd)
        if res.return_code != 0:
            return []
        reqs: list[ControlRequest] = []
        for line in (res.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                reqs.append(ControlRequest.model_validate_json(line))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ignoring invalid control request on '%s': %s", env.service, exc)
        return reqs

    async def _handle_control_request(self, req: ControlRequest) -> None:
        if not self.board.dynamic:
            self._append_system_message(
                f"Rejected `{req.op}` for '{req.peer}': room is not configured with dynamic=True.",
                to=req.requested_by,
                tag="control_error",
            )
            return

        is_leader = req.requested_by == self.leader_name
        if req.op == "spawn":
            allowed = self.board.allow_spawn == "any" or (
                self.board.allow_spawn == "leader" and is_leader
            )
            if not allowed:
                self._append_system_message(
                    f"Rejected spawn of '{req.peer}': '{req.requested_by}' is not authorized (allow_spawn={self.board.allow_spawn}).",
                    to=req.requested_by,
                    tag="control_error",
                )
                return
            if self._on_spawn is None:
                self._append_system_message(
                    f"Rejected spawn of '{req.peer}': runtime has no spawn handler attached.",
                    to=req.requested_by,
                    tag="control_error",
                )
                return
            try:
                await self._on_spawn(req)
            except Exception as exc:  # noqa: BLE001
                self._append_system_message(
                    f"Failed spawning '{req.peer}': {exc}",
                    to=req.requested_by,
                    tag="control_error",
                )
        elif req.op == "remove":
            allowed = self.board.allow_remove == "any" or (
                self.board.allow_remove == "leader" and is_leader
            )
            if not allowed:
                self._append_system_message(
                    f"Rejected removal of '{req.peer}': '{req.requested_by}' is not authorized (allow_remove={self.board.allow_remove}).",
                    to=req.requested_by,
                    tag="control_error",
                )
                return
            if self._on_remove is None:
                await self.remove_peer(req.peer, removed_by=req.requested_by, reason=req.reason)
                return
            try:
                await self._on_remove(req)
            except Exception as exc:  # noqa: BLE001
                self._append_system_message(
                    f"Failed removing '{req.peer}': {exc}",
                    to=req.requested_by,
                    tag="control_error",
                )

    def _emit_message_events(self, msg: CollabMessage) -> None:
        if self._event_log is None:
            return
        self._event_log.emit(
            "message",
            node=self._node_name,
            room_id=self.room_id,
            actor=msg.sender,
            target=msg.to,
            data={"seq": msg.seq, "tag": msg.tag, "body": msg.body},
        )
        if msg.to == "user" or msg.tag == "reply":
            self._event_log.emit(
                "user_reply",
                node=self._node_name,
                room_id=self.room_id,
                actor=msg.sender,
                target="user",
                data={"seq": msg.seq, "body": msg.body},
            )

    async def _drain_external_control(self, *, process_control: bool) -> int:
        """Drain live user/operator messages, spawn/remove overrides, and cancel signals."""
        if self._control_channel is None:
            return 0
        added = 0
        if hasattr(self._control_channel, "drain_async"):
            drained = await self._control_channel.drain_async()  # type: ignore[attr-defined]
        else:
            drained = self._control_channel.drain()
        for ext in drained:
            if ext.op == "cancel":
                self._stop_reason = "cancelled"
                self._append_system_message(f"Session cancelled by {ext.actor}.", tag="control")
                self._stop_event.set()
                return added
            if ext.op == "pause":
                self.request_pause(reason=ext.body or ext.reason, actor=ext.actor)
                added += 1
                continue
            if ext.op == "set_budget":
                self.set_spend_cap(ext.spend_cap_usd, actor=ext.actor)
                added += 1
                continue
            if ext.op in ("user_message", "steer"):
                target = ext.target
                if target == "lead":
                    target = self.leader_name or "all"
                recips = self._recipient_set(target)
                is_group = len(recips) > 1 and target != "all"
                msg_tag = "group_dm" if is_group else ext.op
                msg = CollabMessage(
                    seq=len(self._messages) + 1,
                    ts=ext.ts,
                    room_id=self.room_id,
                    sender=ext.actor,
                    to=",".join(sorted(recips)) if is_group else target,
                    tag=msg_tag,
                    body=ext.body,
                )
                self._messages.append(msg)
                added += 1
                self._last_activity_mono = time.monotonic()
                if self._event_log is not None:
                    participants = (
                        sorted({msg.sender, *recips})
                        if msg.to != "all" and not msg.to.startswith("#")
                        else []
                    )
                    self._event_log.emit(
                        "message",
                        node=self._node_name,
                        room_id=self.room_id,
                        actor=msg.sender,
                        target=msg.to,
                        data={
                            "seq": msg.seq,
                            "tag": msg.tag,
                            "body": msg.body,
                            **({"participants": participants} if participants else {}),
                        },
                    )
            elif process_control and ext.op == "spawn" and ext.peer:
                req = ControlRequest(
                    op="spawn",
                    requested_by=ext.actor,
                    peer=ext.peer,
                    prompt=ext.prompt or "",
                    agent=ext.agent,
                )
                if self._on_spawn is not None:
                    try:
                        await self._on_spawn(req)
                    except Exception as exc:  # noqa: BLE001
                        self._append_system_message(
                            f"Operator spawn of '{req.peer}' failed: {exc}", tag="control_error"
                        )
            elif process_control and ext.op == "remove" and ext.peer:
                req = ControlRequest(
                    op="remove",
                    requested_by=ext.actor,
                    peer=ext.peer,
                    reason=ext.reason or "removed by operator",
                )
                if self._on_remove is not None:
                    try:
                        await self._on_remove(req)
                    except Exception as exc:  # noqa: BLE001
                        self._append_system_message(
                            f"Operator removal of '{req.peer}' failed: {exc}", tag="control_error"
                        )
                else:
                    await self.remove_peer(req.peer, removed_by=req.requested_by, reason=req.reason)
        return added

    async def sync_once(self, *, process_control: bool = True) -> int:
        """Drain outboxes, done markers, and control requests; fan out messages to inboxes."""
        new_count = await self._drain_external_control(process_control=process_control)
        if self._stop_event.is_set():
            return new_count
        room_dir = self.container_room_dir
        active_snapshot = list(self.active_participants)

        if self.board.transport == "shared_volume":
            if not active_snapshot:
                return new_count
            first_env = self.service_envs[active_snapshot[0].name]
            res = await first_env.exec(
                f"if [ -f {shlex.quote(room_dir)}/messages.jsonl ]; then "
                f"cat {shlex.quote(room_dir)}/messages.jsonl; fi"
            )
            if res.return_code == 0:
                parsed: list[CollabMessage] = []
                for line in (res.stdout or "").splitlines():
                    line = line.strip()
                    if line:
                        parsed.append(CollabMessage.model_validate_json(line))
                if len(parsed) > len(self._messages):
                    new_msgs = parsed[len(self._messages) :]
                    new_count += len(new_msgs)
                    self._messages = parsed
                    self._last_activity_mono = time.monotonic()
                    for m in new_msgs:
                        self._emit_message_events(m)
            new_count += await self._drain_ledger_and_shared(first_env, room_dir)
            await self._poll_done_markers(first_env, room_dir)
            if process_control and self.board.dynamic:
                for req in await self._drain_control_requests(first_env, room_dir):
                    await self._handle_control_request(req)
            return new_count

        # Batched single-exec drain per container run concurrently across all live peers (scales to 50+)
        q_room = shlex.quote(room_dir)
        drain_dirs = "outbox ledger_outbox shared_outbox" + (
            " control" if (process_control and self.board.dynamic) else ""
        )
        batch_cmd = (
            f"for d in {drain_dirs}; do "
            f'for f in {q_room}/"$d"/*.json; do '
            f'[ -f "$f" ] || continue; '
            f'printf "__FL_%s__ " "$d"; tr "\\n" " " < "$f"; printf "\\n"; rm -f "$f"; '
            f"done; done; "
            f"for f in {q_room}/done/*.json; do "
            f'[ -f "$f" ] || continue; '
            f'printf "__FL_done__ "; tr "\\n" " " < "$f"; printf "\\n"; '
            f"done"
        )
        live_targets = self._live_peer_envs()

        async def _poll_one(
            participant: CollabParticipant, env: ServiceEnvironment
        ) -> tuple[CollabParticipant, ServiceEnvironment, str]:
            try:
                res = await env.exec(batch_cmd)
                if res.return_code != 0:
                    logger.warning(
                        "CollabBridge batch drain failed on '%s' (rc=%d): %s",
                        env.service,
                        res.return_code,
                        (res.stderr or res.stdout or "").strip(),
                    )
                    return participant, env, ""
                return participant, env, res.stdout or ""
            except Exception as exc:  # noqa: BLE001
                logger.debug("CollabBridge poll skipped on '%s': %s", env.service, exc)
                return participant, env, ""

        polled = await asyncio.gather(*(_poll_one(p, env) for p, env in live_targets))

        control_queue: list[ControlRequest] = []
        done_candidates: list[tuple[ServiceEnvironment, dict[str, Any]]] = []
        ledger_changed = False
        shared_changed = False

        for participant, env, stdout in polled:
            for raw_line in stdout.splitlines():
                line = raw_line.strip()
                if not line.startswith("__FL_") or "__ " not in line:
                    continue
                tag_part, payload_str = line.split("__ ", 1)
                bucket = tag_part.removeprefix("__FL_")
                payload_str = payload_str.strip()
                if not payload_str:
                    continue
                if bucket == "control":
                    try:
                        control_queue.append(ControlRequest.model_validate_json(payload_str))
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Ignoring invalid control request on '%s': %s", env.service, exc
                        )
                    continue
                try:
                    item = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                if bucket == "outbox":
                    msg = CollabMessage(
                        seq=len(self._messages) + 1,
                        ts=item.get("ts") or datetime.now(UTC).isoformat(),
                        room_id=self.room_id,
                        sender=item.get("sender") or participant.name,
                        to=item.get("to") or "all",
                        tag=item.get("tag") or "message",
                        body=item.get("body") or "",
                    )
                    self._messages.append(msg)
                    new_count += 1
                    self._last_activity_mono = time.monotonic()
                    self._emit_message_events(msg)
                elif bucket == "ledger_outbox":
                    if self._ingest_ledger_item(item):
                        ledger_changed = True
                        new_count += 1
                elif bucket == "shared_outbox":
                    if self._ingest_shared_item(item):
                        shared_changed = True
                        new_count += 1
                elif bucket == "done":
                    done_candidates.append((env, item))

        if done_candidates:
            done_changed = False
            for env, data in done_candidates:
                if await self._process_done_item(env, room_dir, data):
                    done_changed = True
            if done_changed:
                await self._sync_peers_roster()

        if ledger_changed:
            await self._sync_ledger()
            await self._sync_peers_roster()
        if shared_changed:
            await self._sync_shared_files()

        if process_control and control_queue:
            spawn_reqs = [r for r in control_queue if r.op == "spawn"]
            other_reqs = [r for r in control_queue if r.op != "spawn"]
            if spawn_reqs:
                await asyncio.gather(*(self._handle_control_request(req) for req in spawn_reqs))
            for req in other_reqs:
                await self._handle_control_request(req)

        await self._deliver_pending_messages()
        return new_count

    async def _process_done_item(
        self, env: ServiceEnvironment, room_dir: str, data: dict[str, Any]
    ) -> bool:
        peer_name = str(data.get("peer", "")).strip()
        if not peer_name or peer_name in self._done_peers:
            return False
        if peer_name == self.leader_name and not self._pause_requested and not self._budget_cap_hit:
            unmet: list[str] = []
            if (
                self.board.min_ledger_entries > 0
                and len(self._ledger) < self.board.min_ledger_entries
            ):
                unmet.append(
                    f"Research Ledger has {len(self._ledger)}/{self.board.min_ledger_entries} entries"
                )
            if (
                self.board.min_peers_spawned > 0
                and self._spawned_count < self.board.min_peers_spawned
            ):
                unmet.append(
                    f"spawned {self._spawned_count}/{self.board.min_peers_spawned} specialist peers"
                )
            if unmet:
                with contextlib.suppress(Exception):
                    await env.exec(f"rm -f {shlex.quote(f'{room_dir}/done/{peer_name}.json')}")
                self._append_system_message(
                    "Rejected premature `done`: "
                    + "; ".join(unmet)
                    + ". Continue exploring, record concrete hypotheses/experiments/refutations "
                    "in the Research Ledger, and recruit specialists before concluding.",
                    to=peer_name,
                    tag="done_rejected",
                )
                return False
        summary = str(data.get("summary", "done"))
        self._done_peers[peer_name] = summary
        self._membership_events.append(
            MembershipEvent(action="done", peer=peer_name, reason=summary)
        )
        if self._event_log is not None:
            self._event_log.emit(
                "peer_done",
                node=self._node_name,
                room_id=self.room_id,
                peer=peer_name,
                data={"summary": summary},
            )
        self._last_activity_mono = time.monotonic()
        return True

    async def _poll_done_markers(self, env: ServiceEnvironment, room_dir: str) -> None:
        q_done = shlex.quote(f"{room_dir}/done")
        done_cmd = (
            f'for f in {q_done}/*.json; do [ -f "$f" ] || continue; cat "$f"; printf "\\n"; done'
        )
        res = await env.exec(done_cmd)
        if res.return_code != 0:
            return
        changed = False
        for line in (res.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError:
                continue
            if await self._process_done_item(env, room_dir, data):
                changed = True
        if changed:
            await self._sync_peers_roster()

    async def start_relay(self) -> None:
        self._stop_event.clear()

        async def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    await self.sync_once()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("CollabBridge relay error in room '%s': %s", self.room_id, exc)
                stop, reason = self.should_stop()
                if stop:
                    self._stop_reason = reason or "stopped"
                    self._stop_event.set()
                    return
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self.board.poll_interval_sec,
                    )
                except TimeoutError:
                    continue

        self._relay_task = asyncio.create_task(_loop())

    async def wait_until_stopped(self, timeout_sec: float | None = None) -> str:
        if timeout_sec is None:
            await self._stop_event.wait()
            return self._stop_reason
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=timeout_sec)
        except TimeoutError:
            self._stop_reason = "timeout"
            self._stop_event.set()
        return self._stop_reason

    async def stop_relay(self, reason: str | None = None) -> None:
        if reason is not None and self._stop_reason == "running":
            self._stop_reason = reason
        self._stop_event.set()
        if self._relay_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._relay_task
            self._relay_task = None
        try:
            await self.sync_once(process_control=False)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Final CollabBridge drain error in room '%s': %s", self.room_id, exc)

    def export_transcript(self, output_path: Path) -> CollabTranscript:
        rounds = (
            (len(self._messages) + len(self.participants) - 1) // len(self.participants)
            if self.participants
            else 0
        )
        transcript = CollabTranscript(
            room_id=self.room_id,
            transport=self.board.transport,
            participants=[p.name for p in self.participants],
            stop_reason=self._stop_reason if self._stop_reason != "running" else "completed",
            rounds=rounds,
            done_participants=dict(self._done_peers),
            removed_participants=dict(self._removed_peers),
            membership_events=list(self._membership_events),
            messages=list(self._messages),
            ledger_entries=list(self._ledger),
            shared_files=sorted(self._shared_files.keys()),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        if self._ledger:
            (output_path.parent / "ledger.json").write_text(
                json.dumps([e.model_dump(mode="json") for e in self._ledger], indent=2),
                encoding="utf-8",
            )
        if self._shared_files:
            shared_out = output_path.parent / "shared"
            shared_out.mkdir(parents=True, exist_ok=True)
            for fname, content in self._shared_files.items():
                (shared_out / fname).write_bytes(content)
        jsonl_path = output_path.with_suffix(".jsonl")
        jsonl_path.write_text(
            "\n".join(m.model_dump_json() for m in self._messages)
            + ("\n" if self._messages else ""),
            encoding="utf-8",
        )
        return transcript
