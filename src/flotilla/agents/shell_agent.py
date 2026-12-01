"""Lightweight zero-install Harbor `BaseAgent` powered directly by Anthropic Messages API + `bash` tool.

Ideal for fast cloud swarms (Modal / Docker) where you want real LLM peers using `/usr/local/bin/collab`
and container shell tools without a 60s `npm install` cold start on every container.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage

_DEFAULT_MODEL = "claude-haiku-4-5-20251001"
_MAX_STEPS = 30
_MAX_TOKENS = 4096

# Approximate USD per 1M tokens (input, output) for cost attribution
_MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-opus-4": (15.0, 75.0),
}


def _strip_provider_prefix(model: str | None) -> str:
    if not model:
        return _DEFAULT_MODEL
    if "/" in model:
        return model.split("/", 1)[1]
    return model


def _estimate_cost(model: str, in_tokens: int, out_tokens: int) -> float:
    for prefix, (in_rate, out_rate) in _MODEL_PRICING.items():
        if prefix in model:
            return round((in_tokens * in_rate + out_tokens * out_rate) / 1_000_000.0, 8)
    return round((in_tokens * 3.0 + out_tokens * 15.0) / 1_000_000.0, 8)


class ShellToolAgent(BaseAgent):
    """Minimal Anthropic tool-use `BaseAgent` running bash commands inside any Harbor container."""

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
        return "0.2.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec("mkdir -p /outputs")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ShellToolAgent requires ANTHROPIC_API_KEY in the worker environment."
            )

        model_id = _strip_provider_prefix(self.model_name)
        tools = [
            {
                "name": "bash",
                "description": (
                    "Execute a shell command inside your isolated sandbox container. "
                    "Use `/usr/local/bin/collab` to communicate with peers or reply to the user, "
                    "and write final deliverables to `/outputs/`."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute.",
                        }
                    },
                    "required": ["command"],
                },
            }
        ]
        system_prompt = (
            "You are an autonomous agent executing inside a sandboxed Linux container. "
            "Use the `bash` tool to inspect files, run commands, collaborate with swarm peers via "
            '`collab`, reply to the end user via `collab reply "..."`, write requested artifacts '
            'under `/outputs/`, and finish with `collab done "..."` when in a collab room. '
            "Be concise and decisive."
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": instruction}]
        total_in = 0
        total_out = 0
        trace: list[dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=120.0) as client:
            for _step in range(self._max_steps):
                resp = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": model_id,
                        "max_tokens": _MAX_TOKENS,
                        "system": system_prompt,
                        "tools": tools,
                        "messages": messages,
                    },
                )
                if resp.status_code >= 400:
                    raise RuntimeError(f"Anthropic API error {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                usage = data.get("usage") or {}
                total_in += int(usage.get("input_tokens") or 0)
                total_out += int(usage.get("output_tokens") or 0)

                content_blocks = data.get("content") or []
                messages.append({"role": "assistant", "content": content_blocks})
                trace.append({"role": "assistant", "content": content_blocks})

                tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
                if not tool_uses:
                    break

                tool_results: list[dict[str, Any]] = []
                stop_reason = data.get("stop_reason")
                for tu in tool_uses:
                    cmd = str((tu.get("input") or {}).get("command") or "")
                    if not cmd.strip():
                        err_msg = "Error: empty bash command" + (
                            " (response truncated at max_tokens — keep commands concise)."
                            if stop_reason == "max_tokens"
                            else "."
                        )
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tu["id"],
                                "content": err_msg,
                                "is_error": True,
                            }
                        )
                        trace.append(
                            {"role": "tool", "command": "", "exit_code": 2, "output": err_msg}
                        )
                        continue
                    res = await environment.exec(cmd, timeout_sec=60)
                    out_parts = []
                    if res.stdout:
                        out_parts.append(res.stdout)
                    if res.stderr:
                        out_parts.append(f"[stderr]\n{res.stderr}")
                    combined = "\n".join(out_parts).strip() or "(no output)"
                    if len(combined) > 8000:
                        combined = combined[:8000] + "\n...[truncated]"
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tu["id"],
                            "content": f"exit_code={res.return_code}\n{combined}",
                            "is_error": res.return_code != 0,
                        }
                    )
                    trace.append(
                        {
                            "role": "tool",
                            "command": cmd,
                            "exit_code": res.return_code,
                            "output": combined[:1000],
                        }
                    )
                messages.append({"role": "user", "content": tool_results})

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "shell_agent_trace.json").write_text(
            json.dumps(trace, indent=2), encoding="utf-8"
        )

        cost = _estimate_cost(model_id, total_in, total_out)
        label = self.model_name or f"anthropic/{model_id}"
        context.model_usage = {
            label: ModelUsage(
                n_input_tokens=total_in,
                n_output_tokens=total_out,
                cost_usd=cost,
            )
        }
        context.cost_usd = cost
