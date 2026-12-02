"""Lightweight zero-install multi-provider Harbor `BaseAgent` with native bash + swarm tools.

Supports Anthropic (`anthropic/...`), Google Gemini (`google/...` or `gemini/...`),
and OpenAI-compatible APIs (`openai/...`, `xai/...`, `openrouter/...`) over `httpx`
with zero extra dependencies, extended thinking (`reasoning_effort`), live tool-activity
telemetry into `EventLog`, and first-class swarm/Research Ledger/file-sharing tools
(`spawn_peer`, `post_message`, `read_messages`, `record_ledger`, `share_file`, etc.).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import shlex
import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage

from flotilla.events import EventLog

_DEFAULT_MODEL = "anthropic/claude-haiku-4-5-20251001"
_MAX_STEPS: int | None = None
_MAX_TOKENS_ANTHROPIC = 16384
_MAX_TOKENS_ANTHROPIC_THINKING = 24000
_MAX_TOKENS_GEMINI = 16384
_MAX_TOKENS_OPENAI = 16384

# Approximate USD per 1M tokens (input, output) for cost attribution.
_MODEL_PRICING: list[tuple[str, tuple[float, float]]] = [
    ("claude-opus-5", (15.0, 75.0)),
    ("claude-fable-5", (15.0, 75.0)),
    ("claude-sonnet-5", (3.0, 15.0)),
    ("claude-haiku-5", (1.0, 5.0)),
    ("claude-haiku-4-5", (1.0, 5.0)),
    ("claude-sonnet-4-6", (3.0, 15.0)),
    ("claude-sonnet-4-5", (3.0, 15.0)),
    ("claude-sonnet-4", (3.0, 15.0)),
    ("claude-opus-4", (15.0, 75.0)),
    ("gemini-3.5-flash-lite", (0.10, 0.40)),
    ("gemini-3.1-flash-lite", (0.10, 0.40)),
    ("gemini-2.5-flash-lite", (0.10, 0.40)),
    ("gemini-3.5-flash", (0.15, 0.60)),
    ("gemini-3-flash", (0.15, 0.60)),
    ("gemini-2.5-flash", (0.15, 0.60)),
    ("gemini-3.1-pro", (1.25, 10.0)),
    ("gemini-2.5-pro", (1.25, 10.0)),
    ("gpt-4o-mini", (0.15, 0.60)),
    ("gpt-4o", (2.5, 10.0)),
    ("gpt-5", (2.0, 10.0)),
    ("grok-3-mini", (0.30, 0.50)),
    ("grok-4", (3.0, 15.0)),
]

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504, 529}


@dataclass
class AgentRuntimeContext:
    """Ambient per-step/per-peer metadata injected by `FlotillaDagRunner`."""

    event_log: EventLog | None = None
    node_name: str | None = None
    room_id: str | None = None
    peer_name: str | None = None
    is_leader: bool = False
    spawned_by: str | None = None
    depth: int = 0
    dynamic: bool = False
    can_spawn: bool = False
    can_remove: bool = False
    max_peers: int = 6
    agent_models: dict[str, str] = field(default_factory=dict)
    forum: Any | None = None
    bridge: Any | None = None


_ACTIVE_RT_CTX: ContextVar[AgentRuntimeContext | None] = ContextVar(
    "flotilla_agent_rt_ctx", default=None
)


def set_active_agent_context(ctx: AgentRuntimeContext | None) -> Token[AgentRuntimeContext | None]:
    return _ACTIVE_RT_CTX.set(ctx)


def reset_active_agent_context(token: Token[AgentRuntimeContext | None]) -> None:
    _ACTIVE_RT_CTX.reset(token)


def resolve_provider_and_model(model: str | None) -> tuple[str, str]:
    """Return `(provider, bare_model_id)` for a `provider/model` or bare model name."""
    raw = (model or _DEFAULT_MODEL).strip()
    if "/" in raw:
        prefix, bare = raw.split("/", 1)
        p = prefix.lower()
        if p in {"google", "gemini", "vertex", "vertex_ai"}:
            return "google", bare
        if p == "anthropic":
            return "anthropic", bare
        if p in {"openai", "xai", "openrouter"}:
            return p, bare
        return p, bare
    low = raw.lower()
    if low.startswith("gemini"):
        return "google", raw
    if low.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai", raw
    if low.startswith("grok"):
        return "xai", raw
    return "anthropic", raw


def _estimate_cost(model_id: str, in_tokens: int, out_tokens: int) -> float:
    low = model_id.lower()
    for prefix, (in_rate, out_rate) in _MODEL_PRICING:
        if prefix in low:
            return round((in_tokens * in_rate + out_tokens * out_rate) / 1_000_000.0, 8)
    return round((in_tokens * 3.0 + out_tokens * 15.0) / 1_000_000.0, 8)


def _retry_delay_seconds(resp: httpx.Response, attempt: int) -> float:
    """Honor `Retry-After` headers or Gemini `retryDelay` hints on 429s, capped at 65s."""
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return min(65.0, max(1.0, float(ra)))
        except ValueError:
            pass
    if resp.status_code == 429:
        m = re.search(r"retry in (\d+(?:\.\d+)?)s", resp.text, re.IGNORECASE)
        if m:
            return min(65.0, max(1.5, float(m.group(1)) + 1.0))
    return min(30.0, 1.5 * (2**attempt))


async def _post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider_label: str,
    attempts: int = 4,
) -> dict[str, Any]:
    last_err: str | None = None
    for attempt in range(attempts):
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                await asyncio.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"{provider_label} network error: {last_err}") from exc
        if resp.status_code < 400:
            return resp.json()
        last_err = f"{provider_label} API error {resp.status_code}: {resp.text[:500]}"
        if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < attempts:
            await asyncio.sleep(_retry_delay_seconds(resp, attempt))
            continue
        raise RuntimeError(last_err)
    raise RuntimeError(last_err or f"{provider_label} request failed.")


def _system_prompt_for(rt_ctx: AgentRuntimeContext | None) -> str:
    if rt_ctx and rt_ctx.room_id:
        lines = [
            "You are an autonomous researcher and engineer executing inside an isolated Linux "
            "sandbox connected to a multi-agent Flotilla swarm room.",
            "Think deeply, test ideas rigorously with real code, simulations, benchmarks, or "
            "formal proofs (Python, C/C++, and Lean 4 are available in `bash` when helpful), and "
            "never settle for superficial summaries when genuine engineering, analysis, or "
            "verification is possible.",
            "Use the native in-process collaboration and peer-discovery tools directly:",
            "- Public Forum (`forum_post`, `forum_topics`, `forum_like`): open threaded "
            "discussions, debate designs or hypotheses with `@peer` mentions, and upvote key insights.",
            "- Direct Messages & Group DMs (`send_dm`, `read_dms`): send instant 1-on-1 DMs or "
            "multi-peer Group DMs (`recipients=[...]`) for fast coordination, handoffs, or critiques.",
            "- Working-Group Channels (`board_channels`): create or post to `#channels` (e.g. "
            "`#design`, `#simulation`, `#verification`, `#critique`) for cross-branch sub-teams.",
            "- Open Bounties (`bounty_board`): post bottlenecks, open subproblems, or "
            "verification requests for any peer to discover and `claim`, or claim/resolve others' "
            "open bounties to avoid duplicate work.",
            "- Peer Discovery & Search (`forum_register`, `forum_agents`, `search_knowledge`): "
            "keep your live focus/status (`active`/`blocked`/`seeking_help`) and topic tags "
            "registered, discover peers by skill/lineage/remaining sandbox budget, and search "
            "across all Forum threads, `#channels`, bounties, Ledger entries, and shared files.",
            "- Shared Research Ledger (`record_ledger`, `read_ledger`) & Cross-Sandbox Files "
            "(`share_file`, `fetch_file`): log every hypothesis, design, experiment, benchmark, "
            "finding, refutation, and dead end with `refs` linking to prior IDs, and share runnable "
            "code, models, or artifacts.",
            "New Forum posts, `@mentions`, 1-on-1 DMs, `#channel` updates, open bounties, live "
            "swarm spend updates (`[Swarm Spend: ...]`), and operator steering or pause requests "
            "are pushed onto your tool results automatically.",
            "There is no artificial step limit — work freely, talk directly with peers to "
            "compare ideas and cross-check results, keep an eye on live spend relative to any "
            "spend cap when choosing models or spawning branches, and save artifacts + call "
            "`finish_room` cleanly if the spend cap is reached or the operator asks you to pause.",
            "Write requested deliverables under `/outputs/`.",
        ]
        if rt_ctx.dynamic and rt_ctx.can_spawn:
            models_desc = ", ".join(f"`{k}` ({m})" for k, m in sorted(rt_ctx.agent_models.items()))
            lineage_note = (
                f"You are currently at spawn depth {rt_ctx.depth}"
                + (f" (spawned by `{rt_ctx.spawned_by}`)" if rt_ctx.spawned_by else " (root)")
                + "."
            )
            lines.append(
                f"{lineage_note} You have access to an elastic cloud cluster budget of up to "
                f"{rt_ctx.max_peers} concurrent independent sandboxes (available agent keys: "
                f"{models_desc or 'default'}; call `forum_agents` anytime to see remaining free "
                "sandboxes and live peer lineage). Spawning is recursive to arbitrary depth "
                "(depth 0 -> 1 -> 2 -> 3 -> ...): whenever your own track splits into distinct "
                "hypotheses, design candidates, parameter sweeps, or needs an independent "
                "verifier/critic, use `spawn_peer` or `spawn_peers` (batch) to launch your own "
                f"depth-{rt_ctx.depth + 1} child sandboxes, coordinate with them via `forum_post` "
                "(`@peer`), wait for/harvest their results, and prune dead branches."
            )
        if not rt_ctx.is_leader:
            lines.append(
                "You are a full autonomous sub-lead, not just a single-script worker: decompose "
                "complex sub-problems recursively by spawning child peers when valuable, cross-check "
                "other peers' threads on the Forum (`forum_topics`/`forum_post`/`forum_like`), "
                "record findings and refutations via `record_ledger`, share code via `share_file`, "
                "(leave `reply_user` to the root leader), and call `finish_room` once your branch "
                "and any child peers you spawned have converged."
            )
        return " ".join(lines)

    return (
        "You are an autonomous engineer executing inside a sandboxed Linux container. "
        "Use `bash` to inspect files, write and verify code, run tests or experiments, and "
        "write requested deliverables under `/outputs/`. Be thorough and verify your outputs."
    )


def _canonical_tools(rt_ctx: AgentRuntimeContext | None) -> list[dict[str, Any]]:
    """Build canonical JSON-schema tool definitions adapted to the current room capabilities."""
    tools: list[dict[str, Any]] = [
        {
            "name": "bash",
            "description": (
                "Execute a shell command inside your isolated Linux sandbox container "
                "(e.g. write/run Python scripts, tests, benchmarks, or inspect files)."
            ),
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
            },
            "required": ["command"],
        }
    ]
    if not rt_ctx or not rt_ctx.room_id:
        return tools

    if rt_ctx.dynamic and rt_ctx.can_spawn:
        avail = ", ".join(f"{k} ({m})" for k, m in sorted(rt_ctx.agent_models.items()))
        tools.append(
            {
                "name": "spawn_peer",
                "description": (
                    "Dynamically boot a new specialist peer into its own parallel sandbox "
                    f"container (up to {rt_ctx.max_peers} concurrent sandboxes). "
                    f"Available agent keys: {avail or 'default'}."
                ),
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Short unique peer slug (letters, digits, hyphens, e.g. 'falsifier', 'sieve-exp').",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Focused assignment and context for the new peer.",
                    },
                    "agent": {
                        "type": "string",
                        "description": f"Optional agent key from: {avail or 'default'}.",
                    },
                },
                "required": ["name", "prompt"],
            }
        )
        tools.append(
            {
                "name": "spawn_peers",
                "description": (
                    "Batch-spawn multiple specialist peers into independent parallel sandboxes "
                    f"simultaneously (up to {rt_ctx.max_peers} concurrent sandboxes). "
                    f"Available agent keys: {avail or 'default'}."
                ),
                "properties": {
                    "peers": {
                        "type": "array",
                        "description": "List of peers to launch concurrently.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "Unique peer slug."},
                                "prompt": {"type": "string", "description": "Focused assignment."},
                                "agent": {
                                    "type": "string",
                                    "description": f"Optional agent key ({avail or 'default'}).",
                                },
                            },
                            "required": ["name", "prompt"],
                        },
                    },
                },
                "required": ["peers"],
            }
        )
    if rt_ctx.dynamic and rt_ctx.can_remove:
        tools.append(
            {
                "name": "remove_peer",
                "description": "Dismiss an active peer from the swarm room and free its sandbox slot.",
                "properties": {
                    "name": {"type": "string", "description": "Peer name to remove."},
                    "reason": {"type": "string", "description": "Brief reason for removal."},
                },
                "required": ["name"],
            }
        )

    tools.extend(
        [
            {
                "name": "post_message",
                "description": "Post a message to all peers (or a specific peer) in the swarm room.",
                "properties": {
                    "body": {
                        "type": "string",
                        "description": "Message content (Markdown allowed).",
                    },
                    "to": {
                        "type": "string",
                        "description": "Recipient peer name or 'all' (default).",
                    },
                    "tag": {
                        "type": "string",
                        "description": "Short tag (e.g. 'proposal', 'critique', 'question').",
                    },
                },
                "required": ["body"],
            },
            {
                "name": "read_messages",
                "description": "Read unread messages from peers or the system (optionally waiting for replies).",
                "properties": {
                    "wait_sec": {
                        "type": "integer",
                        "description": "Seconds to wait for new messages (e.g. 20-45).",
                    },
                    "all": {
                        "type": "boolean",
                        "description": "If true, read full history instead of unread only.",
                    },
                },
                "required": [],
            },
            {
                "name": "list_peers",
                "description": "List currently active, done, and removed peers in the swarm room.",
                "properties": {},
                "required": [],
            },
            {
                "name": "record_ledger",
                "description": (
                    "Record a structured entry in the shared Research Ledger visible to all peers "
                    "and observers. Recording a `refutation` referencing an earlier ID (e.g. 'L1') "
                    "automatically marks that entry as falsified."
                ),
                "properties": {
                    "kind": {
                        "type": "string",
                        "description": (
                            "Entry kind (e.g. hypothesis, design, experiment, benchmark, "
                            "finding, refutation, dead_end, subproblem, result, lemma)."
                        ),
                    },
                    "title": {
                        "type": "string",
                        "description": "Concise title of the hypothesis, design, test, finding, or refutation.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Rigorous details, formulas, code results, or exact counterexample/gap.",
                    },
                    "status": {
                        "type": "string",
                        "description": "One of: proposed, verified, falsified, open.",
                    },
                    "refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of referenced ledger IDs (e.g. ['L1']).",
                    },
                },
                "required": ["kind", "title", "body"],
            },
            {
                "name": "read_ledger",
                "description": "Read all entries in the shared Research Ledger (claims, verified results, refutations, dead ends).",
                "properties": {},
                "required": [],
            },
            {
                "name": "share_file",
                "description": "Share a local script, proof, or data file read-only with every peer in the room.",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path inside your container to share.",
                    },
                    "name": {"type": "string", "description": "Optional alias filename for peers."},
                },
                "required": ["path"],
            },
            {
                "name": "fetch_file",
                "description": "List shared files (omit name) or read/copy a file shared by another peer.",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Shared filename to fetch (omit to list all shared files).",
                    },
                    "dest": {
                        "type": "string",
                        "description": "Optional local destination path to copy the shared file to.",
                    },
                },
                "required": [],
            },
            {
                "name": "reply_user",
                "description": "Send a clean final user-facing response (pass `file` such as '/outputs/answer.md' or inline `body`).",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "Path to markdown file to send as the reply (preferred for long replies).",
                    },
                    "body": {
                        "type": "string",
                        "description": "Inline reply text if not using `file`.",
                    },
                },
                "required": [],
            },
            {
                "name": "finish_room",
                "description": "Signal that your work in this room is complete (`collab done`).",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Short summary of what you completed.",
                    },
                },
                "required": ["summary"],
            },
        ]
    )
    if rt_ctx.forum is not None:
        tools.extend(
            [
                {
                    "name": "forum_register",
                    "description": (
                        "Register or update your live focus, status, and research topics in the "
                        "shared Message Board directory so peers can dynamically discover you."
                    ),
                    "properties": {
                        "focus": {
                            "type": "string",
                            "description": "Concise summary of what you are actively working on.",
                        },
                        "status": {
                            "type": "string",
                            "description": "Current status (e.g. 'exploring', 'verifying', 'stuck', 'synthesizing').",
                        },
                        "topics": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Short keywords/tags for your area (e.g. ['psd', 'goethals-seidel']).",
                        },
                    },
                    "required": ["focus"],
                },
                {
                    "name": "forum_agents",
                    "description": (
                        "Discover peers registered on the Message Board (models, focus, status, "
                        "skills/topics, spawn lineage) plus remaining elastic sandbox budget."
                    ),
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Optional keyword/skill filter (e.g. 'lean', 'sat', 'falsifier').",
                        },
                        "status": {
                            "type": "string",
                            "description": "Optional status filter (e.g. 'active', 'seeking_help', 'blocked', 'done').",
                        },
                    },
                    "required": [],
                },
                {
                    "name": "send_dm",
                    "description": (
                        "Send an instant 1-on-1 Direct Message OR multi-peer Group DM. Pass a "
                        "single peer in `to` (e.g. 'verifier') OR multiple peers in `recipients` "
                        "(e.g. ['lean-gs', 'lean-audit', 'lead']) for a private Group DM."
                    ),
                    "properties": {
                        "to": {
                            "type": "string",
                            "description": "Single recipient peer name (or comma-separated peers for a Group DM).",
                        },
                        "recipients": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of 2+ peer names for a private Group DM.",
                        },
                        "body": {
                            "type": "string",
                            "description": "Direct message text (Markdown + LaTeX supported).",
                        },
                    },
                    "required": ["body"],
                },
                {
                    "name": "read_dms",
                    "description": "Read your 1-on-1 Direct Message history (all DMs or with a specific peer).",
                    "properties": {
                        "with_peer": {
                            "type": "string",
                            "description": "Optional peer name to filter to your 1-on-1 conversation with them.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of recent DMs to return (default 25).",
                        },
                    },
                    "required": [],
                },
                {
                    "name": "board_channels",
                    "description": (
                        "Working-group `#channels` (RFC 0005 boards) for cross-branch sub-teams: "
                        "list channels, create a channel, post to a channel, or read channel messages."
                    ),
                    "properties": {
                        "action": {
                            "type": "string",
                            "description": "One of: list, create, post, read.",
                        },
                        "board": {
                            "type": "string",
                            "description": "Channel slug without '#' (e.g. 'design', 'simulation', 'verification').",
                        },
                        "body": {
                            "type": "string",
                            "description": "Message text when action='post'.",
                        },
                        "members": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional initial peer names when action='create'.",
                        },
                    },
                    "required": ["action"],
                },
                {
                    "name": "bounty_board",
                    "description": (
                        "Open subproblem / proof / falsification bounty board so peers can post "
                        "bottlenecks, discover open problems, claim them, and mark them resolved."
                    ),
                    "properties": {
                        "action": {
                            "type": "string",
                            "description": "One of: list, post, claim, resolve.",
                        },
                        "bounty_id": {
                            "type": "integer",
                            "description": "Bounty ID when action is 'claim' or 'resolve'.",
                        },
                        "title": {
                            "type": "string",
                            "description": "Short bounty title when action='post'.",
                        },
                        "body": {
                            "type": "string",
                            "description": "Exact problem statement / acceptance criterion when action='post'.",
                        },
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional skill tags (e.g. ['cfd', 'verification', 'optimization']).",
                        },
                        "resolution": {
                            "type": "string",
                            "description": "Summary of the solution/refutation when action='resolve'.",
                        },
                        "ledger_ref": {
                            "type": "string",
                            "description": "Optional Ledger ID (e.g. 'L7') when action='resolve'.",
                        },
                        "status": {
                            "type": "string",
                            "description": "Optional status filter ('open', 'claimed', 'resolved') when action='list'.",
                        },
                    },
                    "required": ["action"],
                },
                {
                    "name": "search_knowledge",
                    "description": (
                        "Search across ALL public Forum threads, `#channels`, open bounties, "
                        "Research Ledger claims, and shared files by keyword before duplicating work."
                    ),
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search term, design keyword, file name, or peer name.",
                        },
                    },
                    "required": ["query"],
                },
                {
                    "name": "forum_topics",
                    "description": (
                        "Browse open Forum topics (omit `topic_id`) or read all threaded posts and "
                        "likes in a specific topic (pass `topic_id`)."
                    ),
                    "properties": {
                        "topic_id": {
                            "type": "integer",
                            "description": "Optional topic ID to read its full thread.",
                        },
                    },
                    "required": [],
                },
                {
                    "name": "forum_post",
                    "description": (
                        "Open a new Forum topic (provide `title` + `body`) OR reply to an existing "
                        "topic (provide `topic_id` + `body`, optional `reply_to_post_number`). "
                        "Use `@peer` to mention/notify specific peers directly."
                    ),
                    "properties": {
                        "body": {
                            "type": "string",
                            "description": "Post content (Markdown + LaTeX allowed).",
                        },
                        "title": {
                            "type": "string",
                            "description": "Topic title when starting a new thread.",
                        },
                        "topic_id": {
                            "type": "integer",
                            "description": "Existing topic ID when replying.",
                        },
                        "reply_to_post_number": {
                            "type": "integer",
                            "description": "Optional post number within the topic you are replying to.",
                        },
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional tags when creating a new topic.",
                        },
                    },
                    "required": ["body"],
                },
                {
                    "name": "forum_like",
                    "description": "Upvote / endorse a useful post on the Forum by its `post_id`.",
                    "properties": {
                        "post_id": {"type": "integer", "description": "Numeric post ID to like."},
                    },
                    "required": ["post_id"],
                },
            ]
        )
    return tools


def _to_anthropic_tools(canon: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": {
                "type": "object",
                "properties": t["properties"],
                "required": t["required"],
            },
        }
        for t in canon
    ]


def _to_gemini_schema_prop(prop: dict[str, Any]) -> dict[str, Any]:
    tmap = {
        "string": "STRING",
        "integer": "INTEGER",
        "number": "NUMBER",
        "boolean": "BOOLEAN",
        "array": "ARRAY",
        "object": "OBJECT",
    }
    out: dict[str, Any] = {
        "type": tmap.get(str(prop.get("type", "string")).lower(), "STRING"),
    }
    if "description" in prop:
        out["description"] = prop["description"]
    if "items" in prop:
        out["items"] = _to_gemini_schema_prop(prop["items"])
    if "properties" in prop:
        out["properties"] = {k: _to_gemini_schema_prop(v) for k, v in prop["properties"].items()}
    if "required" in prop:
        out["required"] = list(prop["required"])
    return out


def _to_gemini_tools(canon: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decls = []
    for t in canon:
        props = {k: _to_gemini_schema_prop(v) for k, v in t["properties"].items()}
        param_schema: dict[str, Any] = {"type": "OBJECT", "properties": props}
        if t["required"]:
            param_schema["required"] = t["required"]
        decls.append(
            {
                "name": t["name"],
                "description": t["description"],
                "parameters": param_schema,
            }
        )
    return [{"functionDeclarations": decls}]


def _to_openai_tools(canon: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": {
                    "type": "object",
                    "properties": t["properties"],
                    "required": t["required"],
                },
            },
        }
        for t in canon
    ]


async def _run_bash_command(
    environment: BaseEnvironment,
    command: str,
    *,
    truncated: bool = False,
    timeout_sec: int = 90,
) -> tuple[str, bool, int]:
    """Execute `command` in the container and return `(formatted_output, is_error, exit_code)`."""
    if not command.strip():
        msg = (
            "Error: empty bash command (response truncated at max_tokens — keep commands concise "
            "or split large file writes into smaller chunks)."
            if truncated
            else (
                "Error: empty bash command (argument missing or truncated — pass a non-empty "
                "concise `command` string, splitting large files into smaller writes if needed)."
            )
        )
        return msg, True, 2
    res = await environment.exec(command, timeout_sec=timeout_sec)
    out_parts = []
    if res.stdout:
        out_parts.append(res.stdout)
    if res.stderr:
        out_parts.append(f"[stderr]\n{res.stderr}")
    combined = "\n".join(out_parts).strip() or "(no output)"
    if len(combined) > 10000:
        combined = combined[:10000] + "\n...[truncated]"
    return f"exit_code={res.return_code}\n{combined}", res.return_code != 0, res.return_code


def _b64_tmp_cmd(text: str, cmd_template: str) -> str:
    """Safely pass arbitrary multi-line UTF-8 text into a container command via base64 temp file."""
    tmp = f"/tmp/.fl_{uuid.uuid4().hex[:10]}.txt"
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    py = f"import base64, pathlib; pathlib.Path({tmp!r}).write_bytes(base64.b64decode({b64!r}))"
    return (
        f"python3 -c {shlex.quote(py)} "
        f"&& {cmd_template.format(tmp=shlex.quote(tmp))}; rc=$?; rm -f {shlex.quote(tmp)}; exit $rc"
    )


def _summarize_tool_call(name: str, args: dict[str, Any]) -> str:
    if name == "bash":
        first = next(
            (ln.strip() for ln in str(args.get("command") or "").splitlines() if ln.strip()), ""
        )
        return f"bash: {first[:120]}"
    if name == "spawn_peer":
        ag = f" [{args['agent']}]" if args.get("agent") else ""
        return f"spawn_peer: {args.get('name', '?')}{ag}"
    if name == "spawn_peers":
        plist = args.get("peers") or []
        names = ", ".join(str(p.get("name", "?")) for p in plist[:6] if isinstance(p, dict))
        more = f" +{len(plist) - 6}" if len(plist) > 6 else ""
        return f"spawn_peers ({len(plist)}): {names}{more}"
    if name == "remove_peer":
        return f"remove_peer: {args.get('name', '?')}"
    if name == "record_ledger":
        return (
            f"record_ledger [{args.get('kind', 'hypothesis')}]: {str(args.get('title', ''))[:90]}"
        )
    if name == "share_file":
        return f"share_file: {args.get('name') or args.get('path', '')}"
    if name == "fetch_file":
        return f"fetch_file: {args.get('name') or '(list)'}"
    if name == "post_message":
        return f"post_message → {args.get('to', 'all')}: {str(args.get('body', ''))[:80]}"
    if name == "read_messages":
        return f"read_messages (wait={args.get('wait_sec', 0)}s)"
    if name == "reply_user":
        return f"reply_user: {args.get('file') or str(args.get('body', ''))[:60]}"
    if name == "finish_room":
        return f"finish_room: {str(args.get('summary', 'done'))[:80]}"
    if name == "forum_register":
        return f"forum_register [{args.get('status', 'active')}]: {str(args.get('focus', ''))[:80]}"
    if name == "forum_agents":
        return "forum_agents (discover peers)"
    if name == "forum_topics":
        tid = args.get("topic_id")
        return f"forum_topics (topic #{tid})" if tid else "forum_topics (list)"
    if name == "forum_post":
        if args.get("topic_id"):
            return f"forum_post → topic #{args['topic_id']}: {str(args.get('body', ''))[:70]}"
        return f"forum_post [new topic]: {str(args.get('title', ''))[:70]}"
    if name == "forum_like":
        return f"forum_like: post #{args.get('post_id', '?')}"
    if name == "send_dm":
        recips = args.get("recipients")
        if isinstance(recips, list) and recips:
            tgt = ", ".join(f"@{r}" for r in recips[:4])
        else:
            tgt = f"@{args.get('to', '?')}"
        return f"send_dm → {tgt}: {str(args.get('body', ''))[:80]}"
    if name == "read_dms":
        wp = args.get("with_peer")
        return f"read_dms (@{wp})" if wp else "read_dms"
    if name == "board_channels":
        act = args.get("action", "list")
        brd = args.get("board")
        return f"board_channels [{act}]{f' #{brd}' if brd else ''}"
    if name == "bounty_board":
        act = args.get("action", "list")
        bid = args.get("bounty_id")
        return f"bounty_board [{act}]{f' #{bid}' if bid else ''}: {str(args.get('title', ''))[:60]}".rstrip(
            ": "
        )
    if name == "search_knowledge":
        return f"search_knowledge: {str(args.get('query', ''))[:80]}"
    return f"{name}"


def _emit_thinking(
    rt_ctx: AgentRuntimeContext | None,
    step_idx: int,
    *,
    thought: str = "",
    commentary: str = "",
) -> None:
    """Emit a live `peer_thinking` event so hovering a graph node displays its live reasoning."""
    if not rt_ctx or rt_ctx.event_log is None:
        return
    clean_thought = thought.strip()
    clean_comm = commentary.strip()
    if not clean_thought and not clean_comm:
        return
    with contextlib.suppress(Exception):
        rt_ctx.event_log.emit(
            "peer_thinking",
            node=rt_ctx.node_name,
            room_id=rt_ctx.room_id,
            peer=rt_ctx.peer_name,
            actor=rt_ctx.peer_name or rt_ctx.node_name,
            data={
                "step": step_idx + 1,
                "thought": clean_thought[:1400],
                "commentary": clean_comm[:600],
            },
        )


def _collect_live_updates(rt_ctx: AgentRuntimeContext | None) -> str:
    """Gather any unread Forum posts, @mentions, or direct/human steering messages for this peer."""
    if not rt_ctx or not rt_ctx.peer_name:
        return ""
    blocks: list[str] = []
    if rt_ctx.forum is not None:
        with contextlib.suppress(Exception):
            digest = rt_ctx.forum.unread_digest(rt_ctx.peer_name)
            if digest:
                blocks.append(digest)
    if rt_ctx.bridge is not None and hasattr(rt_ctx.bridge, "consume_unread_for_peer"):
        with contextlib.suppress(Exception):
            unread = rt_ctx.bridge.consume_unread_for_peer(rt_ctx.peer_name)
            if unread:
                lines = ["[Live Room / Operator Messages]"]
                for m in unread:
                    tag = f" [{m.tag}]" if m.tag and m.tag != "message" else ""
                    lines.append(
                        f"- #{m.seq} {m.sender} -> {m.to}{tag}: {m.body.replace(chr(10), ' ')[:280]}"
                    )
                blocks.append("\n".join(lines))
    if rt_ctx.bridge is not None and hasattr(rt_ctx.bridge, "format_budget_notice"):
        with contextlib.suppress(Exception):
            b_notice = rt_ctx.bridge.format_budget_notice(rt_ctx.peer_name)
            if b_notice:
                blocks.append(b_notice)
    return ("\n\n" + "\n\n".join(blocks)) if blocks else ""


async def _dispatch_tool(
    name: str,
    args: dict[str, Any],
    environment: BaseEnvironment,
    rt_ctx: AgentRuntimeContext | None,
    *,
    truncated: bool = False,
) -> tuple[str, bool, int]:
    """Execute `bash` or a first-class swarm/ledger/share tool and emit live telemetry."""
    summary = _summarize_tool_call(name, args)

    # First-class in-process Forum, DM, #Channel, Bounty & Search tools (zero container exec latency!)
    _inproc_tools = {
        "forum_register",
        "forum_agents",
        "forum_topics",
        "forum_post",
        "forum_like",
        "send_dm",
        "read_dms",
        "board_channels",
        "bounty_board",
        "search_knowledge",
    }
    if name in _inproc_tools or (
        name == "post_message"
        and rt_ctx is not None
        and rt_ctx.bridge is not None
        and hasattr(rt_ctx.bridge, "post_message_direct")
    ):
        peer_user = (rt_ctx.peer_name or rt_ctx.node_name or "peer") if rt_ctx else "peer"
        try:
            if name in {"send_dm", "post_message"}:
                if (
                    not rt_ctx
                    or rt_ctx.bridge is None
                    or not hasattr(rt_ctx.bridge, "post_message_direct")
                ):
                    raise RuntimeError("Collaboration bridge is not attached to this swarm room.")
                body = str(args.get("body") or "").strip()
                if not body:
                    raise ValueError(f"{name} requires non-empty `body`.")
                raw_recips = args.get("recipients")
                recips_list = (
                    [str(r).strip().lstrip("@") for r in raw_recips if r and str(r).strip()]
                    if isinstance(raw_recips, list)
                    else None
                )
                to = str(args.get("to") or ("all" if name == "post_message" else "")).strip()
                if name == "send_dm" and not recips_list and (not to or to == "all"):
                    raise ValueError(
                        "send_dm requires a recipient peer in `to` or a list of peers in `recipients`."
                    )
                tag = (
                    "group_dm"
                    if (recips_list and len(recips_list) > 1) or "," in to
                    else (
                        "dm"
                        if name == "send_dm"
                        else str(args.get("tag") or ("dm" if to != "all" else "message"))
                    )
                )
                msg = rt_ctx.bridge.post_message_direct(
                    sender=peer_user,
                    to=to or "all",
                    body=body,
                    tag=tag,
                    recipients=recips_list,
                )
                output = json.dumps({"ok": True, "message": msg.model_dump(mode="json")}, indent=2)
            elif name == "read_dms":
                if (
                    not rt_ctx
                    or rt_ctx.bridge is None
                    or not hasattr(rt_ctx.bridge, "read_dms_for_peer")
                ):
                    raise RuntimeError("Collaboration bridge is not attached to this swarm room.")
                wp = str(args.get("with_peer") or "").strip().lstrip("@") or None
                lim = max(1, min(100, int(args.get("limit") or 25)))
                dms = rt_ctx.bridge.read_dms_for_peer(peer_user, with_peer=wp, limit=lim)
                output = json.dumps(
                    {"dms": [m.model_dump(mode="json") for m in dms], "count": len(dms)},
                    indent=2,
                )
            elif not rt_ctx or rt_ctx.forum is None:
                raise RuntimeError("Forum service is not attached to this swarm room.")
            elif name == "forum_register":
                ag = rt_ctx.forum.register_agent(
                    peer_user,
                    focus=str(args.get("focus") or ""),
                    status=str(args.get("status") or "active"),
                    topics=[str(t) for t in (args.get("topics") or []) if t]
                    if args.get("topics") is not None
                    else None,
                )
                output = json.dumps({"ok": True, "agent": ag.model_dump(mode="json")}, indent=2)
            elif name == "forum_agents":
                all_agents = [a.model_dump(mode="json") for a in rt_ctx.forum.list_agents()]
                filtered = [
                    a.model_dump(mode="json")
                    for a in rt_ctx.forum.list_agents(
                        query=str(args.get("query") or "") or None,
                        status=str(args.get("status") or "") or None,
                    )
                ]
                active_count = sum(
                    1 for a in all_agents if a.get("status") not in ("done", "removed", "failed")
                )
                children = [a["username"] for a in all_agents if a.get("spawned_by") == peer_user]
                output = json.dumps(
                    {
                        "agents": filtered,
                        "total_registered": len(all_agents),
                        "cluster_budget": {
                            "max_sandboxes": rt_ctx.max_peers,
                            "active_sandboxes": active_count,
                            "remaining_sandboxes": max(0, rt_ctx.max_peers - active_count),
                        },
                        **(
                            {"spend_budget": rt_ctx.bridge.budget_snapshot(peer_user)}
                            if rt_ctx.bridge is not None
                            and hasattr(rt_ctx.bridge, "budget_snapshot")
                            else {}
                        ),
                        "your_lineage": {
                            "peer": peer_user,
                            "parent": rt_ctx.spawned_by,
                            "depth": rt_ctx.depth,
                            "children": children,
                        },
                    },
                    indent=2,
                )
            elif name == "forum_topics":
                tid = args.get("topic_id")
                if tid is not None:
                    output = json.dumps(rt_ctx.forum.get_topic_thread(int(tid)), indent=2)
                else:
                    output = json.dumps({"topics": rt_ctx.forum.list_topics()}, indent=2)
            elif name == "forum_post":
                body = str(args.get("body") or "").strip()
                if not body:
                    raise ValueError("forum_post requires non-empty `body`.")
                tid = args.get("topic_id")
                if tid is not None:
                    rnum = args.get("reply_to_post_number")
                    post = rt_ctx.forum.reply_topic(
                        peer_user,
                        topic_id=int(tid),
                        raw=body,
                        reply_to_post_number=int(rnum) if rnum is not None else None,
                    )
                    output = json.dumps(
                        {"ok": True, "post": post.model_dump(mode="json")}, indent=2
                    )
                else:
                    title = str(args.get("title") or body.splitlines()[0][:80]).strip()
                    tags = [str(t) for t in (args.get("tags") or []) if t]
                    topic, post = rt_ctx.forum.create_topic(
                        peer_user, title=title, raw=body, tags=tags
                    )
                    output = json.dumps(
                        {
                            "ok": True,
                            "topic": topic.model_dump(mode="json"),
                            "post": post.model_dump(mode="json"),
                        },
                        indent=2,
                    )
            elif name == "forum_like":
                like = rt_ctx.forum.like_post(peer_user, post_id=int(args["post_id"]))
                output = json.dumps({"ok": True, "like": like.model_dump(mode="json")}, indent=2)
            elif name == "board_channels":
                act = str(args.get("action") or "list").strip().lower()
                brd = str(args.get("board") or "").strip().lstrip("#")
                if act == "list":
                    output = json.dumps({"channels": rt_ctx.forum.list_boards()}, indent=2)
                elif act == "create":
                    if not brd:
                        raise ValueError("board_channels(action='create') requires `board`.")
                    members = [str(m).lstrip("@") for m in (args.get("members") or []) if m]
                    if peer_user not in members:
                        members.append(peer_user)
                    b = rt_ctx.forum.create_board(brd, members=members)
                    output = json.dumps(
                        {"ok": True, "channel": b.model_dump(mode="json")}, indent=2
                    )
                elif act == "post":
                    body = str(args.get("body") or "").strip()
                    if not brd or not body:
                        raise ValueError(
                            "board_channels(action='post') requires `board` and `body`."
                        )
                    m = rt_ctx.forum.post_board_message(brd, peer_user, body)
                    output = json.dumps(
                        {"ok": True, "message": m.model_dump(mode="json")}, indent=2
                    )
                elif act == "read":
                    if not brd:
                        raise ValueError("board_channels(action='read') requires `board`.")
                    output = json.dumps(rt_ctx.forum.read_board(brd), indent=2)
                else:
                    raise ValueError("board_channels `action` must be list, create, post, or read.")
            elif name == "bounty_board":
                act = str(args.get("action") or "list").strip().lower()
                if act == "list":
                    st = str(args.get("status") or "").strip() or None
                    output = json.dumps(
                        {"bounties": rt_ctx.forum.list_bounties(status=st)}, indent=2
                    )
                elif act == "post":
                    body = str(args.get("body") or "").strip()
                    if not body:
                        raise ValueError("bounty_board(action='post') requires `body`.")
                    title = str(args.get("title") or body.splitlines()[0][:80]).strip()
                    tags = [str(t) for t in (args.get("tags") or []) if t]
                    bty = rt_ctx.forum.post_bounty(peer_user, title=title, body=body, tags=tags)
                    output = json.dumps(
                        {"ok": True, "bounty": bty.model_dump(mode="json")}, indent=2
                    )
                elif act == "claim":
                    bty = rt_ctx.forum.claim_bounty(peer_user, bounty_id=int(args["bounty_id"]))
                    output = json.dumps(
                        {"ok": True, "bounty": bty.model_dump(mode="json")}, indent=2
                    )
                elif act == "resolve":
                    bty = rt_ctx.forum.resolve_bounty(
                        peer_user,
                        bounty_id=int(args["bounty_id"]),
                        resolution=str(args.get("resolution") or "resolved"),
                        ledger_ref=str(args.get("ledger_ref") or "") or None,
                    )
                    output = json.dumps(
                        {"ok": True, "bounty": bty.model_dump(mode="json")}, indent=2
                    )
                else:
                    raise ValueError("bounty_board `action` must be list, post, claim, or resolve.")
            else:  # search_knowledge
                q = str(args.get("query") or "")
                ledger_rows = (
                    [e.model_dump(mode="json") for e in rt_ctx.bridge.ledger_entries]
                    if (rt_ctx.bridge is not None and hasattr(rt_ctx.bridge, "ledger_entries"))
                    else []
                )
                shared = (
                    list(rt_ctx.bridge.shared_file_names)
                    if (rt_ctx.bridge is not None and hasattr(rt_ctx.bridge, "shared_file_names"))
                    else []
                )
                output = json.dumps(
                    rt_ctx.forum.search(q, ledger_entries=ledger_rows, shared_files=shared),
                    indent=2,
                )
            is_error, rc = False, 0
        except Exception as exc:  # noqa: BLE001
            output, is_error, rc = f"Error: {exc}", True, 1

        if rt_ctx and rt_ctx.event_log is not None:
            with contextlib.suppress(Exception):
                rt_ctx.event_log.emit(
                    "tool_activity",
                    node=rt_ctx.node_name,
                    room_id=rt_ctx.room_id,
                    peer=rt_ctx.peer_name,
                    actor=peer_user,
                    data={"tool": name, "summary": summary, "exit_code": rc, "is_error": is_error},
                )
        output += _collect_live_updates(rt_ctx)
        return output, is_error, rc

    if name == "bash":
        cmd = str(args.get("command") or "")
        timeout = 90
    elif name == "spawn_peer":
        peer = str(args.get("name") or "").strip()
        prompt = str(args.get("prompt") or "")
        agent = args.get("agent")
        if not peer:
            return "Error: spawn_peer requires non-empty `name`.", True, 2
        agent_flag = f" --agent {shlex.quote(str(agent))}" if agent else ""
        cmd = _b64_tmp_cmd(
            prompt,
            f"collab spawn {shlex.quote(peer)} --prompt-file {{tmp}}{agent_flag}",
        )
        timeout = 30
    elif name == "spawn_peers":
        raw_peers = args.get("peers") or []
        if not isinstance(raw_peers, list) or not raw_peers:
            return "Error: spawn_peers requires a non-empty `peers` list.", True, 2
        parts: list[str] = []
        for entry in raw_peers:
            if not isinstance(entry, dict):
                continue
            pname = str(entry.get("name") or "").strip()
            pprompt = str(entry.get("prompt") or "")
            pagent = entry.get("agent")
            if not pname:
                continue
            aflag = f" --agent {shlex.quote(str(pagent))}" if pagent else ""
            parts.append(
                "("
                + _b64_tmp_cmd(
                    pprompt,
                    f"collab spawn {shlex.quote(pname)} --prompt-file {{tmp}}{aflag}",
                )
                + ")"
            )
        if not parts:
            return "Error: spawn_peers contained no valid peers with `name`.", True, 2
        cmd = " && ".join(parts)
        timeout = 45
    elif name == "remove_peer":
        peer = str(args.get("name") or "").strip()
        reason = str(args.get("reason") or "removed")
        cmd = f"collab remove {shlex.quote(peer)} --reason {shlex.quote(reason)}"
        timeout = 30
    elif name == "post_message":
        body = str(args.get("body") or "")
        to = str(args.get("to") or "all")
        tag = str(args.get("tag") or "message")
        cmd = _b64_tmp_cmd(
            body,
            f"collab post --to {shlex.quote(to)} --tag {shlex.quote(tag)} --file {{tmp}}",
        )
        timeout = 30
    elif name == "read_messages":
        wait_s = int(args.get("wait_sec") or 0)
        all_flag = " --all" if args.get("all") else ""
        cmd = f"collab read --wait {max(0, min(90, wait_s))}{all_flag}"
        timeout = max(30, wait_s + 20)
    elif name == "list_peers":
        cmd = "collab peers"
        timeout = 20
    elif name == "record_ledger":
        kind = str(args.get("kind") or "hypothesis")
        status = str(args.get("status") or "proposed")
        title = str(args.get("title") or "Untitled")
        body = str(args.get("body") or "")
        refs = args.get("refs") or []
        ref_flags = "".join(f" --ref {shlex.quote(str(r))}" for r in refs if r)
        cmd = _b64_tmp_cmd(
            body,
            f"collab ledger add --kind {shlex.quote(kind)} --status {shlex.quote(status)} "
            f"--title {shlex.quote(title)}{ref_flags} --file {{tmp}}",
        )
        timeout = 30
    elif name == "read_ledger":
        cmd = "collab ledger list"
        timeout = 20
    elif name == "share_file":
        path = str(args.get("path") or "").strip()
        alias = args.get("name")
        name_flag = f" --name {shlex.quote(str(alias))}" if alias else ""
        cmd = f"collab share {shlex.quote(path)}{name_flag}"
        timeout = 30
    elif name == "fetch_file":
        fname = args.get("name")
        dest = args.get("dest")
        if not fname:
            cmd = "collab shared"
        elif dest:
            cmd = f"collab fetch {shlex.quote(str(fname))} {shlex.quote(str(dest))}"
        else:
            cmd = f"collab fetch {shlex.quote(str(fname))}"
        timeout = 30
    elif name == "reply_user":
        fpath = args.get("file")
        body = str(args.get("body") or "")
        if fpath:
            cmd = f"collab reply --file {shlex.quote(str(fpath))}"
        else:
            cmd = _b64_tmp_cmd(body, "collab reply --file {tmp}")
        timeout = 30
    elif name == "finish_room":
        done_summary = str(args.get("summary") or "complete")
        cmd = (
            f"collab done {shlex.quote(done_summary)} && sleep 1.0 && "
            f'if [ ! -f "${{FLOTILLA_BOARD_PATH:-/run/flotilla/board}}/${{FLOTILLA_ROOM_ID:-default}}/done/${{FLOTILLA_PEER_NAME:-peer}}.json" ]; then '
            f'echo "DONE REJECTED BY ROOM POLICY:" >&2; collab read >&2; exit 1; fi'
        )
        timeout = 25
    else:
        return f"Error: unknown tool '{name}'.", True, 2

    output, is_error, rc = await _run_bash_command(
        environment, cmd, truncated=truncated, timeout_sec=timeout
    )
    if rt_ctx and rt_ctx.event_log is not None:
        with contextlib.suppress(Exception):
            rt_ctx.event_log.emit(
                "tool_activity",
                node=rt_ctx.node_name,
                room_id=rt_ctx.room_id,
                peer=rt_ctx.peer_name,
                actor=rt_ctx.peer_name or rt_ctx.node_name,
                data={
                    "tool": name,
                    "summary": summary,
                    "exit_code": rc,
                    "is_error": is_error,
                },
            )
    if name != "finish_room":
        output += _collect_live_updates(rt_ctx)
    return output, is_error, rc


class ShellToolAgent(BaseAgent):
    """Multi-provider tool-use `BaseAgent` with native bash + swarm/ledger/file-sharing tools."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        max_steps: int | None = _MAX_STEPS,
        reasoning_effort: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._max_steps: int | None = (
            int(max_steps) if (max_steps is not None and int(max_steps) > 0) else None
        )
        self._reasoning_effort = reasoning_effort.lower() if reasoning_effort else None

    @staticmethod
    def _trim_tool_blob(text: str) -> str:
        if len(text) <= 900:
            return text
        return (
            f"{text[:420]}\n... [earlier tool output trimmed for context length] ...\n{text[-240:]}"
        )

    @classmethod
    def _compact_anthropic_messages(
        cls, messages: list[dict[str, Any]], keep_recent: int = 18
    ) -> None:
        cutoff = len(messages) - keep_recent
        if cutoff <= 1:
            return
        for msg in messages[1:cutoff]:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    raw = block.get("content")
                    if isinstance(raw, str) and len(raw) > 900:
                        block["content"] = cls._trim_tool_blob(raw)

    @classmethod
    def _compact_google_contents(
        cls, contents: list[dict[str, Any]], keep_recent: int = 18
    ) -> None:
        cutoff = len(contents) - keep_recent
        if cutoff <= 1:
            return
        for msg in contents[1:cutoff]:
            for part in msg.get("parts") or []:
                fr = part.get("functionResponse") if isinstance(part, dict) else None
                if isinstance(fr, dict) and isinstance(fr.get("response"), dict):
                    out = fr["response"].get("output")
                    if isinstance(out, str) and len(out) > 900:
                        fr["response"]["output"] = cls._trim_tool_blob(out)

    @classmethod
    def _compact_openai_messages(
        cls, messages: list[dict[str, Any]], keep_recent: int = 18
    ) -> None:
        cutoff = len(messages) - keep_recent
        if cutoff <= 2:
            return
        for msg in messages[2:cutoff]:
            if (
                msg.get("role") == "tool"
                and isinstance(msg.get("content"), str)
                and len(msg["content"]) > 900
            ):
                msg["content"] = cls._trim_tool_blob(msg["content"])

    def _record_step_spend(
        self,
        rt_ctx: AgentRuntimeContext | None,
        *,
        provider: str,
        model_id: str,
        step_in: int,
        step_out: int,
    ) -> None:
        if (
            not rt_ctx
            or not rt_ctx.peer_name
            or rt_ctx.bridge is None
            or not hasattr(rt_ctx.bridge, "record_spend")
            or (step_in <= 0 and step_out <= 0)
        ):
            return
        delta = _estimate_cost(model_id, step_in, step_out)
        label = self.model_name or f"{provider}/{model_id}"
        with contextlib.suppress(Exception):
            rt_ctx.bridge.record_spend(
                peer_name=rt_ctx.peer_name,
                model=label,
                n_input_tokens=step_in,
                n_output_tokens=step_out,
                delta_cost_usd=delta,
            )

    def _check_loop_gate(
        self,
        rt_ctx: AgentRuntimeContext | None,
        *,
        step_idx: int,
        grace_used: int,
    ) -> tuple[bool, int]:
        """Decide whether to stop before the next LLM call (optional max_steps, spend cap, or pause)."""
        if self._max_steps is not None and step_idx >= self._max_steps:
            return True, grace_used
        bridge = rt_ctx.bridge if rt_ctx is not None else None
        if bridge is None:
            return False, 0
        if getattr(bridge, "budget_cap_hit", False):
            if rt_ctx is not None and rt_ctx.is_leader and grace_used < 1:
                return False, grace_used + 1
            return True, grace_used
        if getattr(bridge, "pause_requested", False):
            if grace_used < 2:
                return False, grace_used + 1
            return True, grace_used
        return False, 0

    @staticmethod
    def name() -> str:
        return "flotilla-shell-agent"

    def version(self) -> str | None:
        return "0.5.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec("mkdir -p /outputs")

    def _flush_trace(self, trace: list[dict[str, Any]]) -> None:
        with contextlib.suppress(OSError):
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "shell_agent_trace.json").write_text(
                json.dumps(trace, indent=2), encoding="utf-8"
            )

    async def _run_anthropic(
        self,
        *,
        client: httpx.AsyncClient,
        model_id: str,
        instruction: str,
        environment: BaseEnvironment,
        trace: list[dict[str, Any]],
        totals: dict[str, int],
        rt_ctx: AgentRuntimeContext | None,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ShellToolAgent requires ANTHROPIC_API_KEY in the worker environment."
            )
        canon = _canonical_tools(rt_ctx)
        tools = _to_anthropic_tools(canon)
        system_prompt = _system_prompt_for(rt_ctx)
        messages: list[dict[str, Any]] = [{"role": "user", "content": instruction}]

        thinking_cfg: dict[str, Any] | None = None
        output_cfg: dict[str, Any] | None = None
        max_toks = _MAX_TOKENS_ANTHROPIC
        is_claude_5 = any(tag in model_id for tag in ("opus-5", "sonnet-5", "haiku-5", "fable-5"))
        if is_claude_5:
            if self._reasoning_effort in {"low", "medium", "high", "max"}:
                thinking_cfg = {"type": "adaptive"}
                output_cfg = {"effort": self._reasoning_effort}
                max_toks = _MAX_TOKENS_ANTHROPIC_THINKING
        elif self._reasoning_effort in {"medium", "high"} and (
            "sonnet-4" in model_id or "opus-4" in model_id
        ):
            budget = 8192 if self._reasoning_effort == "high" else 4096
            thinking_cfg = {"type": "enabled", "budget_tokens": budget}
            max_toks = _MAX_TOKENS_ANTHROPIC_THINKING

        step_idx = 0
        grace_used = 0
        while True:
            should_stop, grace_used = self._check_loop_gate(
                rt_ctx, step_idx=step_idx, grace_used=grace_used
            )
            if should_stop:
                break
            self._compact_anthropic_messages(messages)
            payload: dict[str, Any] = {
                "model": model_id,
                "max_tokens": max_toks,
                "system": system_prompt,
                "tools": tools,
                "messages": messages,
            }
            if thinking_cfg is not None:
                payload["thinking"] = thinking_cfg
            if output_cfg is not None:
                payload["output_config"] = output_cfg

            data = await _post_with_retry(
                client,
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                payload=payload,
                provider_label="Anthropic",
            )
            usage = data.get("usage") or {}
            step_in = int(usage.get("input_tokens") or 0)
            step_out = int(usage.get("output_tokens") or 0)
            totals["in"] += step_in
            totals["out"] += step_out
            self._record_step_spend(
                rt_ctx, provider="anthropic", model_id=model_id, step_in=step_in, step_out=step_out
            )

            content_blocks = data.get("content") or []
            messages.append({"role": "assistant", "content": content_blocks})
            thought_txt = "\n".join(
                str(b.get("thinking") or "")
                for b in content_blocks
                if b.get("type") == "thinking" and b.get("thinking")
            )
            comm_txt = "\n".join(
                str(b.get("text") or "")
                for b in content_blocks
                if b.get("type") == "text" and b.get("text")
            )
            _emit_thinking(rt_ctx, step_idx, thought=thought_txt, commentary=comm_txt)
            trace.append(
                {
                    "role": "assistant",
                    "content": [
                        {k: v for k, v in b.items() if k != "signature"} for b in content_blocks
                    ],
                }
            )
            self._flush_trace(trace)

            tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
            if not tool_uses:
                break

            stop_reason = data.get("stop_reason")
            finished_cleanly = False
            tool_results: list[dict[str, Any]] = []
            for tu in tool_uses:
                tname = str(tu.get("name") or "bash")
                targs = dict(tu.get("input") or {})
                output, is_error, rc = await _dispatch_tool(
                    tname,
                    targs,
                    environment,
                    rt_ctx,
                    truncated=(stop_reason == "max_tokens"),
                )
                if tname == "finish_room" and not is_error and rc == 0:
                    finished_cleanly = True
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": output,
                        "is_error": is_error,
                    }
                )
                trace.append(
                    {
                        "role": "tool",
                        "tool": tname,
                        "args": str(targs)[:400],
                        "exit_code": rc,
                        "output": output[:1000],
                    }
                )
            if (
                self._max_steps is not None
                and (self._max_steps - 1 - step_idx) == 3
                and tool_results
            ):
                tool_results.append(
                    {
                        "type": "text",
                        "text": (
                            "[Step limit: 3 steps remaining. Save your outputs and call finish_room.]"
                        ),
                    }
                )
            messages.append({"role": "user", "content": tool_results})
            self._flush_trace(trace)
            step_idx += 1
            if finished_cleanly:
                break

    async def _run_google(
        self,
        *,
        client: httpx.AsyncClient,
        model_id: str,
        instruction: str,
        environment: BaseEnvironment,
        trace: list[dict[str, Any]],
        totals: dict[str, int],
        rt_ctx: AgentRuntimeContext | None,
    ) -> None:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ShellToolAgent requires GEMINI_API_KEY (or GOOGLE_API_KEY) for Google Gemini models."
            )
        canon = _canonical_tools(rt_ctx)
        tools = _to_gemini_tools(canon)
        system_prompt = _system_prompt_for(rt_ctx)
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": instruction}]}]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"

        gen_cfg: dict[str, Any] = {"maxOutputTokens": _MAX_TOKENS_GEMINI}
        if "gemini-3" in model_id.lower():
            level_map = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}
            level = level_map.get(self._reasoning_effort or "", "LOW")
            gen_cfg["thinkingConfig"] = {"thinkingLevel": level, "includeThoughts": True}

        step_idx = 0
        grace_used = 0
        while True:
            should_stop, grace_used = self._check_loop_gate(
                rt_ctx, step_idx=step_idx, grace_used=grace_used
            )
            if should_stop:
                break
            self._compact_google_contents(contents)
            data = await _post_with_retry(
                client,
                url,
                headers={"x-goog-api-key": api_key, "content-type": "application/json"},
                payload={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "tools": tools,
                    "contents": contents,
                    "generationConfig": gen_cfg,
                },
                provider_label="Google Gemini",
            )
            usage = data.get("usageMetadata") or {}
            step_in = int(usage.get("promptTokenCount") or 0)
            step_out = int(usage.get("candidatesTokenCount") or 0) + int(
                usage.get("thoughtsTokenCount") or 0
            )
            totals["in"] += step_in
            totals["out"] += step_out
            self._record_step_spend(
                rt_ctx, provider="google", model_id=model_id, step_in=step_in, step_out=step_out
            )

            candidates = data.get("candidates") or []
            if not candidates:
                break
            cand = candidates[0]
            content = cand.get("content") or {"role": "model", "parts": []}
            parts = content.get("parts") or []
            # Preserve exact model content object (including Gemini 3 `thoughtSignature` fields).
            contents.append(content)
            g_thought = "\n".join(
                str(p.get("text") or "") for p in parts if p.get("thought") and p.get("text")
            )
            g_comm = "\n".join(
                str(p.get("text") or "") for p in parts if not p.get("thought") and p.get("text")
            )
            _emit_thinking(rt_ctx, step_idx, thought=g_thought, commentary=g_comm)
            trace.append(
                {
                    "role": "assistant",
                    "parts": [
                        {k: v for k, v in p.items() if k != "thoughtSignature"} for p in parts
                    ],
                }
            )
            self._flush_trace(trace)

            function_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            truncated = cand.get("finishReason") == "MAX_TOKENS"
            if not function_calls:
                if truncated:
                    contents.append(
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "text": (
                                        "Your previous response hit MAX_TOKENS before calling a tool. "
                                        "Invoke the appropriate tool now to continue your work."
                                    )
                                }
                            ],
                        }
                    )
                    step_idx += 1
                    continue
                break

            finished_cleanly = False
            response_parts: list[dict[str, Any]] = []
            for fc in function_calls:
                tname = str(fc.get("name") or "bash")
                targs = dict(fc.get("args") or {})
                output, is_error, rc = await _dispatch_tool(
                    tname, targs, environment, rt_ctx, truncated=truncated
                )
                if tname == "finish_room" and not is_error and rc == 0:
                    finished_cleanly = True
                response_parts.append(
                    {
                        "functionResponse": {
                            "name": tname,
                            "response": {"output": output, "is_error": is_error},
                        }
                    }
                )
                trace.append(
                    {
                        "role": "tool",
                        "tool": tname,
                        "args": str(targs)[:400],
                        "exit_code": rc,
                        "output": output[:1000],
                    }
                )
            contents.append({"role": "user", "parts": response_parts})
            self._flush_trace(trace)
            step_idx += 1
            if finished_cleanly:
                break

    async def _run_openai_compat(
        self,
        *,
        client: httpx.AsyncClient,
        provider: str,
        model_id: str,
        instruction: str,
        environment: BaseEnvironment,
        trace: list[dict[str, Any]],
        totals: dict[str, int],
        rt_ctx: AgentRuntimeContext | None,
    ) -> None:
        if provider == "xai":
            api_key = os.environ.get("XAI_API_KEY")
            url = "https://api.x.ai/v1/chat/completions"
            env_hint = "XAI_API_KEY"
        elif provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY")
            url = "https://openrouter.ai/api/v1/chat/completions"
            env_hint = "OPENROUTER_API_KEY"
        else:
            api_key = os.environ.get("OPENAI_API_KEY")
            url = "https://api.openai.com/v1/chat/completions"
            env_hint = "OPENAI_API_KEY"
        if not api_key:
            raise RuntimeError(
                f"ShellToolAgent requires {env_hint} in the worker environment for '{provider}/{model_id}'."
            )

        canon = _canonical_tools(rt_ctx)
        tools = _to_openai_tools(canon)
        system_prompt = _system_prompt_for(rt_ctx)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ]

        step_idx = 0
        grace_used = 0
        while True:
            should_stop, grace_used = self._check_loop_gate(
                rt_ctx, step_idx=step_idx, grace_used=grace_used
            )
            if should_stop:
                break
            self._compact_openai_messages(messages)
            data = await _post_with_retry(
                client,
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "content-type": "application/json",
                },
                payload={
                    "model": model_id,
                    "max_tokens": _MAX_TOKENS_OPENAI,
                    "tools": tools,
                    "messages": messages,
                },
                provider_label=provider.upper(),
            )
            usage = data.get("usage") or {}
            step_in = int(usage.get("prompt_tokens") or 0)
            step_out = int(usage.get("completion_tokens") or 0)
            totals["in"] += step_in
            totals["out"] += step_out
            self._record_step_spend(
                rt_ctx, provider=provider, model_id=model_id, step_in=step_in, step_out=step_out
            )

            choices = data.get("choices") or []
            if not choices:
                break
            choice = choices[0]
            msg = choice.get("message") or {}
            messages.append(msg)
            _emit_thinking(
                rt_ctx,
                step_idx,
                thought=str(msg.get("reasoning_content") or ""),
                commentary=str(msg.get("content") or ""),
            )
            trace.append(
                {
                    "role": "assistant",
                    "content": msg.get("content"),
                    "tool_calls": msg.get("tool_calls"),
                }
            )
            self._flush_trace(trace)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break

            finished_cleanly = False
            truncated = choice.get("finish_reason") == "length"
            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "bash")
                raw_args = fn.get("arguments") or "{}"
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    targs = {}
                output, is_err, rc = await _dispatch_tool(
                    tname, targs, environment, rt_ctx, truncated=truncated
                )
                if tname == "finish_room" and not is_err and rc == 0:
                    finished_cleanly = True
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": output,
                    }
                )
                trace.append(
                    {
                        "role": "tool",
                        "tool": tname,
                        "args": str(targs)[:400],
                        "exit_code": rc,
                        "output": output[:1000],
                    }
                )
            self._flush_trace(trace)
            step_idx += 1
            if finished_cleanly:
                break

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        provider, model_id = resolve_provider_and_model(self.model_name)
        trace: list[dict[str, Any]] = []
        totals = {"in": 0, "out": 0}
        rt_ctx = _ACTIVE_RT_CTX.get()

        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                if provider == "google":
                    await self._run_google(
                        client=client,
                        model_id=model_id,
                        instruction=instruction,
                        environment=environment,
                        trace=trace,
                        totals=totals,
                        rt_ctx=rt_ctx,
                    )
                elif provider in {"openai", "xai", "openrouter"}:
                    await self._run_openai_compat(
                        client=client,
                        provider=provider,
                        model_id=model_id,
                        instruction=instruction,
                        environment=environment,
                        trace=trace,
                        totals=totals,
                        rt_ctx=rt_ctx,
                    )
                else:
                    await self._run_anthropic(
                        client=client,
                        model_id=model_id,
                        instruction=instruction,
                        environment=environment,
                        trace=trace,
                        totals=totals,
                        rt_ctx=rt_ctx,
                    )
        finally:
            self._flush_trace(trace)
            if totals["in"] or totals["out"]:
                cost = _estimate_cost(model_id, totals["in"], totals["out"])
                label = self.model_name or f"{provider}/{model_id}"
                context.model_usage = {
                    label: ModelUsage(
                        n_input_tokens=totals["in"],
                        n_output_tokens=totals["out"],
                        cost_usd=cost,
                    )
                }
                context.cost_usd = cost
