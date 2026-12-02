"""Harbor RFC 0005-aligned Forum & Agent Discovery Board (`system/forum/*.jsonl`).

Provides a lightweight, thread-safe shared message board where autonomous agents can:
- Dynamically register and update their live focus, model, status, and topics (`agents.json`)
- Open topics and post threaded replies (`topics.jsonl`, `posts.jsonl`)
- Upvote / endorse posts (`likes.jsonl`)
- Create and post in named boards / sub-team rooms (`boards.jsonl`, `messages.jsonl`)
- Receive automatic unread digests (`unread_digest`) so working peers stay aware of
  breakthroughs, `@mentions`, replies to their threads, and live operator steering.

Export file layout and field names match Harbor RFC 0005's Forum export profile.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from flotilla.events import EventLog

_MENTION_RE = re.compile(r"@([a-zA-Z0-9][a-zA-Z0-9_-]{0,40})")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ForumAgent(BaseModel):
    """Live agent registration entry for dynamic peer discovery."""

    username: str
    model: str | None = None
    focus: str = ""
    status: str = "active"
    spawned_by: str | None = None
    depth: int = 0
    topics: list[str] = Field(default_factory=list)
    registered_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)


class ForumTopic(BaseModel):
    """RFC 0005 Forum topic (`topics.jsonl`)."""

    id: int
    title: str
    posts_count: int = 0
    tags: list[str] = Field(default_factory=list)
    created_by: str = "peer"
    created_at: str = Field(default_factory=_now_iso)
    last_posted_at: str = Field(default_factory=_now_iso)


class ForumPost(BaseModel):
    """RFC 0005 Forum post (`posts.jsonl`)."""

    id: int
    topic_id: int
    post_number: int
    reply_to_post_number: int | None = None
    reply_to_username: str | None = None
    username: str
    raw: str
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
    deleted_at: str | None = None


class ForumLike(BaseModel):
    """RFC 0005 Forum like (`likes.jsonl`)."""

    post_id: int
    username: str
    created_at: str = Field(default_factory=_now_iso)
    deleted_at: str | None = None


class ForumBoard(BaseModel):
    """RFC 0005 named board / channel (`boards.jsonl`)."""

    id: int
    name: str
    members: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)


class ForumBoardMessage(BaseModel):
    """RFC 0005 named board message (`messages.jsonl`)."""

    id: int
    board: int
    board_name: str = ""
    username: str
    text: str
    created_at: str = Field(default_factory=_now_iso)


class ForumBounty(BaseModel):
    """Claimable open subproblem / proof / falsification bounty (`bounties.jsonl`)."""

    id: int
    title: str
    body: str
    tags: list[str] = Field(default_factory=list)
    posted_by: str
    status: str = "open"  # open | claimed | resolved
    claimed_by: str | None = None
    resolution: str | None = None
    ledger_ref: str | None = None
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)


class ForumStore:
    """Thread-safe RFC 0005 Forum & Agent Directory store backed by append-only JSONL files."""

    def __init__(
        self,
        root_dir: Path,
        *,
        event_log: EventLog | None = None,
        node_name: str | None = None,
        room_id: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._event_log = event_log
        self._node_name = node_name or "swarm"
        self._room_id = room_id or "research-room"
        self._lock = threading.Lock()

        self._agents: dict[str, ForumAgent] = {}
        self._topics: dict[int, ForumTopic] = {}
        self._posts: list[ForumPost] = []
        self._likes: list[ForumLike] = []
        self._boards: dict[str, ForumBoard] = {}
        self._board_messages: list[ForumBoardMessage] = []
        self._bounties: dict[int, ForumBounty] = {}
        self._peer_cursors: dict[str, dict[str, int]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        agents_file = self.root_dir / "agents.json"
        if agents_file.is_file():
            try:
                for row in json.loads(agents_file.read_text(encoding="utf-8")):
                    ag = ForumAgent.model_validate(row)
                    self._agents[ag.username] = ag
            except Exception:  # noqa: BLE001
                pass

        for row in self._read_jsonl(self.root_dir / "topics.jsonl"):
            try:
                t = ForumTopic.model_validate(row)
                self._topics[t.id] = t
            except Exception:  # noqa: BLE001
                continue

        for row in self._read_jsonl(self.root_dir / "posts.jsonl"):
            try:
                self._posts.append(ForumPost.model_validate(row))
            except Exception:  # noqa: BLE001
                continue

        for row in self._read_jsonl(self.root_dir / "likes.jsonl"):
            try:
                self._likes.append(ForumLike.model_validate(row))
            except Exception:  # noqa: BLE001
                continue

        for row in self._read_jsonl(self.root_dir / "boards.jsonl"):
            try:
                b = ForumBoard.model_validate(row)
                self._boards[b.name] = b
            except Exception:  # noqa: BLE001
                continue

        for row in self._read_jsonl(self.root_dir / "messages.jsonl"):
            try:
                self._board_messages.append(ForumBoardMessage.model_validate(row))
            except Exception:  # noqa: BLE001
                continue

        for row in self._read_jsonl(self.root_dir / "bounties.jsonl"):
            try:
                bty = ForumBounty.model_validate(row)
                self._bounties[bty.id] = bty
            except Exception:  # noqa: BLE001
                continue

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def _append_jsonl(self, filename: str, model: BaseModel) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        with (self.root_dir / filename).open("a", encoding="utf-8") as f:
            f.write(model.model_dump_json() + "\n")

    def _save_agents(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        data = [a.model_dump(mode="json") for a in self._agents.values()]
        tmp = self.root_dir / ".agents.json.tmp"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.root_dir / "agents.json")

    def mark_prior_agents_paused(self) -> int:
        """Mark previously-active agents from an earlier turn as paused when waking a new turn."""
        changed = 0
        with self._lock:
            for ag in self._agents.values():
                if ag.status in ("active", "seeking_help", "blocked"):
                    ag.status = "paused"
                    ag.updated_at = _now_iso()
                    changed += 1
            if changed:
                self._save_agents()
        return changed

    def register_agent(
        self,
        username: str,
        *,
        model: str | None = None,
        focus: str = "",
        status: str = "active",
        spawned_by: str | None = None,
        depth: int | None = None,
        topics: list[str] | None = None,
    ) -> ForumAgent:
        with self._lock:
            now = _now_iso()
            prev = self._agents.get(username)
            agent = ForumAgent(
                username=username,
                model=model or (prev.model if prev else None),
                focus=focus if focus else (prev.focus if prev else ""),
                status=status or (prev.status if prev else "active"),
                spawned_by=spawned_by
                if spawned_by is not None
                else (prev.spawned_by if prev else None),
                depth=depth if depth is not None else (prev.depth if prev else 0),
                topics=list(topics) if topics is not None else (prev.topics if prev else []),
                registered_at=prev.registered_at if prev else now,
                updated_at=now,
            )
            self._agents[username] = agent
            self._save_agents()
            if self._event_log is not None:
                self._event_log.emit(
                    "agent_registered",
                    node=self._node_name,
                    room_id=self._room_id,
                    peer=username,
                    actor=username,
                    data=agent.model_dump(mode="json"),
                )
            return agent

    def list_agents(
        self, *, query: str | None = None, status: str | None = None
    ) -> list[ForumAgent]:
        with self._lock:
            out = list(self._agents.values())
            if status:
                st_low = status.strip().lower()
                out = [a for a in out if a.status.lower() == st_low]
            if query:
                q = query.strip().lower()
                out = [
                    a
                    for a in out
                    if q in a.username.lower()
                    or q in a.focus.lower()
                    or q in (a.model or "").lower()
                    or any(q in t.lower() for t in a.topics)
                ]
            return out

    def create_topic(
        self,
        username: str,
        *,
        title: str,
        raw: str,
        tags: list[str] | None = None,
    ) -> tuple[ForumTopic, ForumPost]:
        with self._lock:
            now = _now_iso()
            tid = (max(self._topics.keys()) + 1) if self._topics else 1
            topic = ForumTopic(
                id=tid,
                title=title.strip() or f"Topic #{tid}",
                posts_count=1,
                tags=[str(t) for t in (tags or []) if t],
                created_by=username,
                created_at=now,
                last_posted_at=now,
            )
            pid = len(self._posts) + 1
            post = ForumPost(
                id=pid,
                topic_id=tid,
                post_number=1,
                username=username,
                raw=raw,
                created_at=now,
                updated_at=now,
            )
            self._topics[tid] = topic
            self._posts.append(post)
            self._append_jsonl("topics.jsonl", topic)
            self._append_jsonl("posts.jsonl", post)
            self._emit_post_event(topic, post)
            return topic, post

    def reply_topic(
        self,
        username: str,
        *,
        topic_id: int,
        raw: str,
        reply_to_post_number: int | None = None,
    ) -> ForumPost:
        with self._lock:
            topic = self._topics.get(int(topic_id))
            if topic is None:
                raise KeyError(f"Topic #{topic_id} does not exist.")
            now = _now_iso()
            topic_posts = [p for p in self._posts if p.topic_id == topic.id]
            post_num = len(topic_posts) + 1
            reply_to_user: str | None = None
            if reply_to_post_number is not None:
                target_post = next(
                    (p for p in topic_posts if p.post_number == int(reply_to_post_number)), None
                )
                if target_post is not None:
                    reply_to_user = target_post.username
            elif topic_posts:
                # Default conversational target: last distinct author in the thread (or topic starter)
                for prev_p in reversed(topic_posts):
                    if prev_p.username != username:
                        reply_to_user = prev_p.username
                        reply_to_post_number = prev_p.post_number
                        break

            pid = len(self._posts) + 1
            post = ForumPost(
                id=pid,
                topic_id=topic.id,
                post_number=post_num,
                reply_to_post_number=reply_to_post_number,
                reply_to_username=reply_to_user,
                username=username,
                raw=raw,
                created_at=now,
                updated_at=now,
            )
            topic.posts_count = post_num
            topic.last_posted_at = now
            self._posts.append(post)
            self._append_jsonl("topics.jsonl", topic)
            self._append_jsonl("posts.jsonl", post)
            self._emit_post_event(topic, post)
            return post

    def _emit_post_event(self, topic: ForumTopic, post: ForumPost) -> None:
        if self._event_log is None:
            return
        mentions = sorted(set(_MENTION_RE.findall(post.raw)))
        self._event_log.emit(
            "forum_post",
            node=self._node_name,
            room_id=self._room_id,
            actor=post.username,
            target=post.reply_to_username or "forum",
            data={
                **post.model_dump(mode="json"),
                "topic_title": topic.title,
                "tags": topic.tags,
                "mentions": mentions,
            },
        )

    def like_post(self, username: str, *, post_id: int) -> ForumLike:
        with self._lock:
            target_post = next((p for p in self._posts if p.id == int(post_id)), None)
            if target_post is None:
                raise KeyError(f"Post #{post_id} does not exist.")
            existing = next(
                (
                    lk
                    for lk in self._likes
                    if lk.post_id == target_post.id and lk.username == username
                ),
                None,
            )
            if existing is not None:
                return existing
            like = ForumLike(post_id=target_post.id, username=username)
            self._likes.append(like)
            self._append_jsonl("likes.jsonl", like)
            if self._event_log is not None:
                self._event_log.emit(
                    "forum_like",
                    node=self._node_name,
                    room_id=self._room_id,
                    actor=username,
                    target=target_post.username,
                    data={
                        "post_id": target_post.id,
                        "topic_id": target_post.topic_id,
                        "post_number": target_post.post_number,
                    },
                )
            return like

    def list_topics(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for t in sorted(self._topics.values(), key=lambda x: x.last_posted_at, reverse=True):
                out.append(t.model_dump(mode="json"))
            return out

    def get_topic_thread(self, topic_id: int) -> dict[str, Any]:
        with self._lock:
            topic = self._topics.get(int(topic_id))
            if topic is None:
                raise KeyError(f"Topic #{topic_id} does not exist.")
            like_counts: dict[int, list[str]] = {}
            for lk in self._likes:
                like_counts.setdefault(lk.post_id, []).append(lk.username)
            posts = [
                {
                    **p.model_dump(mode="json"),
                    "likes": like_counts.get(p.id, []),
                }
                for p in self._posts
                if p.topic_id == topic.id
            ]
            return {"topic": topic.model_dump(mode="json"), "posts": posts}

    def create_board(self, name: str, members: list[str] | None = None) -> ForumBoard:
        with self._lock:
            key = name.strip()
            if not key:
                raise ValueError("Board name cannot be empty.")
            if key in self._boards:
                return self._boards[key]
            now = _now_iso()
            board = ForumBoard(
                id=len(self._boards) + 1,
                name=key,
                members=sorted(set(members or [])),
                created_at=now,
                updated_at=now,
            )
            self._boards[key] = board
            self._append_jsonl("boards.jsonl", board)
            return board

    def post_board_message(self, board_name: str, username: str, text: str) -> ForumBoardMessage:
        with self._lock:
            board = self._boards.get(board_name)
            if board is None:
                board = ForumBoard(
                    id=len(self._boards) + 1,
                    name=board_name,
                    members=[username],
                )
                self._boards[board_name] = board
                self._append_jsonl("boards.jsonl", board)
            elif board.members and username not in board.members:
                board.members = sorted({*board.members, username})
                board.updated_at = _now_iso()
                self._append_jsonl("boards.jsonl", board)
            msg = ForumBoardMessage(
                id=len(self._board_messages) + 1,
                board=board.id,
                board_name=board.name,
                username=username,
                text=text,
            )
            self._board_messages.append(msg)
            self._append_jsonl("messages.jsonl", msg)
            if self._event_log is not None:
                self._event_log.emit(
                    "message",
                    node=self._node_name,
                    room_id=self._room_id,
                    actor=username,
                    target=f"#{board.name}",
                    data={"seq": msg.id, "tag": f"board:{board.name}", "body": text},
                )
            return msg

    def list_boards(self) -> list[dict[str, Any]]:
        with self._lock:
            msg_counts: dict[str, int] = {}
            for m in self._board_messages:
                msg_counts[m.board_name] = msg_counts.get(m.board_name, 0) + 1
            return [
                {**b.model_dump(mode="json"), "messages_count": msg_counts.get(b.name, 0)}
                for b in sorted(self._boards.values(), key=lambda x: x.id)
            ]

    def read_board(self, board_name: str, *, limit: int = 40) -> dict[str, Any]:
        with self._lock:
            key = board_name.strip().lstrip("#")
            board = self._boards.get(key)
            if board is None:
                raise KeyError(f"Channel '#{key}' does not exist.")
            msgs = [m.model_dump(mode="json") for m in self._board_messages if m.board_name == key]
            return {"board": board.model_dump(mode="json"), "messages": msgs[-limit:]}

    def post_bounty(
        self,
        username: str,
        *,
        title: str,
        body: str,
        tags: list[str] | None = None,
    ) -> ForumBounty:
        with self._lock:
            now = _now_iso()
            bid = (max(self._bounties.keys()) + 1) if self._bounties else 1
            bty = ForumBounty(
                id=bid,
                title=title.strip() or f"Bounty #{bid}",
                body=body.strip(),
                tags=[str(t) for t in (tags or []) if t],
                posted_by=username,
                status="open",
                created_at=now,
                updated_at=now,
            )
            self._bounties[bid] = bty
            self._append_jsonl("bounties.jsonl", bty)
            if self._event_log is not None:
                self._event_log.emit(
                    "bounty_event",
                    node=self._node_name,
                    room_id=self._room_id,
                    actor=username,
                    data={"action": "post", **bty.model_dump(mode="json")},
                )
            return bty

    def list_bounties(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            out = sorted(self._bounties.values(), key=lambda x: x.id)
            if status:
                st = status.strip().lower()
                out = [b for b in out if b.status.lower() == st]
            return [b.model_dump(mode="json") for b in out]

    def claim_bounty(self, username: str, *, bounty_id: int) -> ForumBounty:
        with self._lock:
            bty = self._bounties.get(int(bounty_id))
            if bty is None:
                raise KeyError(f"Bounty #{bounty_id} does not exist.")
            if bty.status == "resolved":
                raise ValueError(f"Bounty #{bounty_id} is already resolved.")
            bty.status = "claimed"
            bty.claimed_by = username
            bty.updated_at = _now_iso()
            self._append_jsonl("bounties.jsonl", bty)
            if self._event_log is not None:
                self._event_log.emit(
                    "bounty_event",
                    node=self._node_name,
                    room_id=self._room_id,
                    actor=username,
                    target=bty.posted_by,
                    data={"action": "claim", **bty.model_dump(mode="json")},
                )
            return bty

    def resolve_bounty(
        self,
        username: str,
        *,
        bounty_id: int,
        resolution: str,
        ledger_ref: str | None = None,
    ) -> ForumBounty:
        with self._lock:
            bty = self._bounties.get(int(bounty_id))
            if bty is None:
                raise KeyError(f"Bounty #{bounty_id} does not exist.")
            bty.status = "resolved"
            bty.claimed_by = bty.claimed_by or username
            bty.resolution = resolution.strip()
            bty.ledger_ref = ledger_ref.strip() if ledger_ref else None
            bty.updated_at = _now_iso()
            self._append_jsonl("bounties.jsonl", bty)
            if self._event_log is not None:
                self._event_log.emit(
                    "bounty_event",
                    node=self._node_name,
                    room_id=self._room_id,
                    actor=username,
                    target=bty.posted_by,
                    data={"action": "resolve", **bty.model_dump(mode="json")},
                )
            return bty

    def search(
        self,
        query: str,
        *,
        ledger_entries: list[dict[str, Any]] | None = None,
        shared_files: list[str] | None = None,
        limit: int = 12,
    ) -> dict[str, Any]:
        """Full-text keyword search across Forum threads, #boards, bounties, Ledger, and shared files."""
        q = query.strip().lower()
        with self._lock:
            forum_hits: list[dict[str, Any]] = []
            for p in self._posts:
                t = self._topics.get(p.topic_id)
                title = t.title if t else f"Topic #{p.topic_id}"
                hay = f"{title} {p.username} {p.raw} {' '.join(t.tags if t else [])}".lower()
                if not q or q in hay:
                    forum_hits.append(
                        {
                            "topic_id": p.topic_id,
                            "topic_title": title,
                            "post_id": p.id,
                            "post_number": p.post_number,
                            "username": p.username,
                            "snippet": p.raw[:240],
                        }
                    )
            board_hits = [
                {
                    "board": m.board_name,
                    "username": m.username,
                    "snippet": m.text[:220],
                }
                for m in self._board_messages
                if not q or q in f"{m.board_name} {m.username} {m.text}".lower()
            ]
            bounty_hits = [
                b.model_dump(mode="json")
                for b in self._bounties.values()
                if not q or q in f"{b.title} {b.body} {' '.join(b.tags)} {b.posted_by}".lower()
            ]
        ledger_hits = [
            {
                "id": e.get("id"),
                "kind": e.get("kind"),
                "status": e.get("status"),
                "author": e.get("author"),
                "title": e.get("title"),
                "snippet": str(e.get("body") or "")[:240],
            }
            for e in (ledger_entries or [])
            if not q
            or q
            in f"{e.get('id', '')} {e.get('title', '')} {e.get('body', '')} {e.get('author', '')}".lower()
        ]
        file_hits = [f for f in (shared_files or []) if not q or q in f.lower()]
        return {
            "query": query,
            "forum_posts": forum_hits[-limit:],
            "board_messages": board_hits[-limit:],
            "bounties": bounty_hits[-limit:],
            "ledger_entries": ledger_hits[-limit:],
            "shared_files": file_hits[:limit],
        }

    def snapshot_dict(self) -> dict[str, Any]:
        """Return full JSON-serializable forum snapshot for `flotilla viz`."""
        with self._lock:
            like_map: dict[int, list[str]] = {}
            for lk in self._likes:
                like_map.setdefault(lk.post_id, []).append(lk.username)
            topics = []
            for t in sorted(self._topics.values(), key=lambda x: x.id):
                t_posts = [
                    {**p.model_dump(mode="json"), "likes": like_map.get(p.id, [])}
                    for p in self._posts
                    if p.topic_id == t.id
                ]
                topics.append({**t.model_dump(mode="json"), "posts": t_posts})
            return {
                "agents": [a.model_dump(mode="json") for a in self._agents.values()],
                "topics": topics,
                "boards": [b.model_dump(mode="json") for b in self._boards.values()],
                "messages": [m.model_dump(mode="json") for m in self._board_messages],
                "bounties": [
                    b.model_dump(mode="json")
                    for b in sorted(self._bounties.values(), key=lambda x: x.id)
                ],
            }

    def unread_digest(self, username: str, *, max_items: int = 6) -> str:
        """Return a concise live digest of new forum activity since `username`'s last turn."""
        with self._lock:
            cur = self._peer_cursors.setdefault(
                username, {"post_id": 0, "msg_id": 0, "bounty_id": 0}
            )
            last_pid = cur["post_id"]
            last_mid = cur["msg_id"]
            last_bid = cur.get("bounty_id", 0)

            new_posts = [p for p in self._posts if p.id > last_pid and p.username != username]
            new_msgs = [
                m for m in self._board_messages if m.id > last_mid and m.username != username
            ]
            new_bounties = [
                b
                for b in sorted(self._bounties.values(), key=lambda x: x.id)
                if b.id > last_bid and b.posted_by != username and b.status == "open"
            ]
            if self._posts:
                cur["post_id"] = self._posts[-1].id
            if self._board_messages:
                cur["msg_id"] = self._board_messages[-1].id
            if self._bounties:
                cur["bounty_id"] = max(self._bounties.keys())

            if not new_posts and not new_msgs and not new_bounties:
                return ""

            lines = ["[Live Forum Updates]"]
            for p in new_posts[-max_items:]:
                topic = self._topics.get(p.topic_id)
                ttitle = topic.title if topic else f"Topic #{p.topic_id}"
                mentioned = f"@{username}" in p.raw or p.reply_to_username == username
                flag = " [DIRECT/MENTION]" if mentioned else ""
                preview = p.raw.replace("\n", " ")[:220]
                lines.append(
                    f"- Topic #{p.topic_id} ({ttitle}) post #{p.post_number} (id={p.id}) "
                    f"by {p.username}{flag}: {preview}"
                )
            for m in new_msgs[-max_items:]:
                preview = m.text.replace("\n", " ")[:220]
                lines.append(f"- Channel #{m.board_name} by {m.username}: {preview}")
            for b in new_bounties[-max_items:]:
                preview = b.body.replace("\n", " ")[:200]
                lines.append(f"- Open Bounty #{b.id} ({b.title}) by {b.posted_by}: {preview}")
            return "\n".join(lines)

    @classmethod
    def load_snapshot_from_dir(cls, forum_dir: Path) -> dict[str, Any]:
        if not forum_dir.is_dir():
            return {"agents": [], "topics": [], "boards": [], "messages": [], "bounties": []}
        store = cls(forum_dir)
        return store.snapshot_dict()
