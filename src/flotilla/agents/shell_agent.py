"""Lightweight zero-install multi-provider Harbor `BaseAgent` with a `bash` tool.

Supports Anthropic (`anthropic/...`), Google Gemini (`google/...` or `gemini/...`),
and OpenAI-compatible APIs (`openai/...`, `xai/...`, `openrouter/...`) over `httpx`
with zero extra dependencies — ideal for fast multi-provider cloud swarms on Modal/Docker.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage

_DEFAULT_MODEL = "anthropic/claude-haiku-4-5-20251001"
_MAX_STEPS = 30
_MAX_TOKENS_ANTHROPIC = 16384
_MAX_TOKENS_GEMINI = 16384
_MAX_TOKENS_OPENAI = 16384

# Approximate USD per 1M tokens (input, output) for cost attribution.
_MODEL_PRICING: list[tuple[str, tuple[float, float]]] = [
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

_SYSTEM_PROMPT = (
    "You are an autonomous agent executing inside a sandboxed Linux container. "
    "Use the `bash` tool to inspect files, run commands, collaborate with swarm peers via "
    '`collab`, reply to the end user via `collab reply "..."`, write requested artifacts '
    'under `/outputs/`, and finish with `collab done "..."` when in a collab room. '
    "Be concise and decisive."
)

_BASH_DESCRIPTION = (
    "Execute a shell command inside your isolated sandbox container. "
    "Use `/usr/local/bin/collab` to communicate with peers or reply to the user, "
    "and write final deliverables to `/outputs/`."
)

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504, 529}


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


async def _run_bash_command(
    environment: BaseEnvironment,
    command: str,
    *,
    truncated: bool = False,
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
    res = await environment.exec(command, timeout_sec=60)
    out_parts = []
    if res.stdout:
        out_parts.append(res.stdout)
    if res.stderr:
        out_parts.append(f"[stderr]\n{res.stderr}")
    combined = "\n".join(out_parts).strip() or "(no output)"
    if len(combined) > 8000:
        combined = combined[:8000] + "\n...[truncated]"
    return f"exit_code={res.return_code}\n{combined}", res.return_code != 0, res.return_code


class ShellToolAgent(BaseAgent):
    """Minimal multi-provider tool-use `BaseAgent` running bash commands inside any Harbor container."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        max_steps: int = _MAX_STEPS,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._max_steps = int(max_steps)

    @staticmethod
    def name() -> str:
        return "flotilla-shell-agent"

    def version(self) -> str | None:
        return "0.3.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec("mkdir -p /outputs")

    async def _run_anthropic(
        self,
        *,
        client: httpx.AsyncClient,
        model_id: str,
        instruction: str,
        environment: BaseEnvironment,
        trace: list[dict[str, Any]],
        totals: dict[str, int],
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ShellToolAgent requires ANTHROPIC_API_KEY in the worker environment."
            )
        tools = [
            {
                "name": "bash",
                "description": _BASH_DESCRIPTION,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to execute."}
                    },
                    "required": ["command"],
                },
            }
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": instruction}]

        for _ in range(self._max_steps):
            data = await _post_with_retry(
                client,
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                payload={
                    "model": model_id,
                    "max_tokens": _MAX_TOKENS_ANTHROPIC,
                    "system": _SYSTEM_PROMPT,
                    "tools": tools,
                    "messages": messages,
                },
                provider_label="Anthropic",
            )
            usage = data.get("usage") or {}
            totals["in"] += int(usage.get("input_tokens") or 0)
            totals["out"] += int(usage.get("output_tokens") or 0)

            content_blocks = data.get("content") or []
            messages.append({"role": "assistant", "content": content_blocks})
            trace.append({"role": "assistant", "content": content_blocks})

            tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
            if not tool_uses:
                break

            stop_reason = data.get("stop_reason")
            tool_results: list[dict[str, Any]] = []
            for tu in tool_uses:
                cmd = str((tu.get("input") or {}).get("command") or "")
                output, is_error, rc = await _run_bash_command(
                    environment, cmd, truncated=(stop_reason == "max_tokens")
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": output,
                        "is_error": is_error,
                    }
                )
                trace.append(
                    {"role": "tool", "command": cmd, "exit_code": rc, "output": output[:1000]}
                )
            messages.append({"role": "user", "content": tool_results})

    async def _run_google(
        self,
        *,
        client: httpx.AsyncClient,
        model_id: str,
        instruction: str,
        environment: BaseEnvironment,
        trace: list[dict[str, Any]],
        totals: dict[str, int],
    ) -> None:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ShellToolAgent requires GEMINI_API_KEY (or GOOGLE_API_KEY) for Google Gemini models."
            )
        tools = [
            {
                "functionDeclarations": [
                    {
                        "name": "bash",
                        "description": _BASH_DESCRIPTION,
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "command": {
                                    "type": "STRING",
                                    "description": "Shell command to execute.",
                                }
                            },
                            "required": ["command"],
                        },
                    }
                ]
            }
        ]
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": instruction}]}]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"

        gen_cfg: dict[str, Any] = {"maxOutputTokens": _MAX_TOKENS_GEMINI}
        if "gemini-3" in model_id.lower():
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}

        for _ in range(self._max_steps):
            data = await _post_with_retry(
                client,
                url,
                headers={"x-goog-api-key": api_key, "content-type": "application/json"},
                payload={
                    "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
                    "tools": tools,
                    "contents": contents,
                    "generationConfig": gen_cfg,
                },
                provider_label="Google Gemini",
            )
            usage = data.get("usageMetadata") or {}
            totals["in"] += int(usage.get("promptTokenCount") or 0)
            totals["out"] += int(usage.get("candidatesTokenCount") or 0) + int(
                usage.get("thoughtsTokenCount") or 0
            )

            candidates = data.get("candidates") or []
            if not candidates:
                break
            cand = candidates[0]
            content = cand.get("content") or {"role": "model", "parts": []}
            parts = content.get("parts") or []
            # Preserve exact model content object (including Gemini 3 `thoughtSignature` fields).
            contents.append(content)
            trace.append(
                {
                    "role": "assistant",
                    "parts": [
                        {k: v for k, v in p.items() if k != "thoughtSignature"} for p in parts
                    ],
                }
            )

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
                                        "Your previous response hit MAX_TOKENS before invoking "
                                        "`bash`. Keep reasoning brief and invoke `bash` now to "
                                        "complete your requested work and outputs."
                                    )
                                }
                            ],
                        }
                    )
                    continue
                break
            response_parts: list[dict[str, Any]] = []
            for fc in function_calls:
                args = fc.get("args") or {}
                cmd = str(args.get("command") or "")
                output, is_error, rc = await _run_bash_command(
                    environment, cmd, truncated=truncated
                )
                response_parts.append(
                    {
                        "functionResponse": {
                            "name": fc.get("name", "bash"),
                            "response": {"output": output, "is_error": is_error},
                        }
                    }
                )
                trace.append(
                    {"role": "tool", "command": cmd, "exit_code": rc, "output": output[:1000]}
                )
            contents.append({"role": "user", "parts": response_parts})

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

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": _BASH_DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Shell command to execute.",
                            }
                        },
                        "required": ["command"],
                    },
                },
            }
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]

        for _ in range(self._max_steps):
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
            totals["in"] += int(usage.get("prompt_tokens") or 0)
            totals["out"] += int(usage.get("completion_tokens") or 0)

            choices = data.get("choices") or []
            if not choices:
                break
            choice = choices[0]
            msg = choice.get("message") or {}
            messages.append(msg)
            trace.append(
                {
                    "role": "assistant",
                    "content": msg.get("content"),
                    "tool_calls": msg.get("tool_calls"),
                }
            )

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break

            truncated = choice.get("finish_reason") == "length"
            for tc in tool_calls:
                raw_args = (tc.get("function") or {}).get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    parsed = {}
                cmd = str(parsed.get("command") or "")
                output, _is_error, rc = await _run_bash_command(
                    environment, cmd, truncated=truncated
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": output,
                    }
                )
                trace.append(
                    {"role": "tool", "command": cmd, "exit_code": rc, "output": output[:1000]}
                )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        provider, model_id = resolve_provider_and_model(self.model_name)
        trace: list[dict[str, Any]] = []
        totals = {"in": 0, "out": 0}

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                if provider == "google":
                    await self._run_google(
                        client=client,
                        model_id=model_id,
                        instruction=instruction,
                        environment=environment,
                        trace=trace,
                        totals=totals,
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
                    )
                else:
                    await self._run_anthropic(
                        client=client,
                        model_id=model_id,
                        instruction=instruction,
                        environment=environment,
                        trace=trace,
                        totals=totals,
                    )
        finally:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "shell_agent_trace.json").write_text(
                json.dumps(trace, indent=2), encoding="utf-8"
            )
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
