"""Typed agent configurations separating identity (`name`), runtime (`harness`), and LLM (`model`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig as HarborAgentConfig
from pydantic import BaseModel, ConfigDict, Field, model_validator

from flotilla.models.run import EnvRef

_HARNESS_PROVIDER_HINTS: dict[str, str] = {
    "codex": "openai",
    "claude-code": "anthropic",
    "glm-claude-code": "zai",
    "minimax-claude-code": "minimax",
    "kimi-claude-code": "moonshot",
    "gemini-cli": "google",
    "antigravity-cli": "google",
    "antigravity-sdk": "google",
    "grok-build": "xai",
    "copilot-cli": "github",
}


def infer_provider(model_name: str | None, harness: str | None = None) -> str:
    """Infer a coarse provider bucket for concurrency throttling and telemetry."""
    if model_name:
        normalized = model_name.strip().lower()
        if "/" in normalized:
            prefix = normalized.split("/", 1)[0]
            if prefix in {"vertex_ai", "vertex", "google-vertex"}:
                return "vertex"
            if prefix in {"gemini", "google"}:
                return "google"
            return prefix
        if normalized.startswith(("gpt-", "o1", "o3", "o4", "codex")):
            return "openai"
        if normalized.startswith("claude"):
            return "anthropic"
        if normalized.startswith("gemini"):
            return "google"
    if harness:
        key = harness.strip().lower()
        if key in _HARNESS_PROVIDER_HINTS:
            return _HARNESS_PROVIDER_HINTS[key]
    return "default"


class AgentOverride(BaseModel):
    """Partial per-step or per-peer override layered on top of an AgentSpec."""

    model_config = ConfigDict(extra="forbid")

    harness: str | None = None
    import_path: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    base_url: str | None = None
    model_api_key_name: str | None = None
    timeout_sec: float | None = Field(default=None, gt=0)
    setup_timeout_sec: float | None = Field(default=None, gt=0)
    resume_trajectory: bool | None = None
    load_trajectory: str | None = None
    extra_allowed_hosts: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    kwargs: dict[str, Any] = Field(default_factory=dict)


class AgentSpec(BaseModel):
    """Named agent configuration (`agents.<name>` in workflow.yml or `[agents.<name>]` in task.toml).

    Separates three distinct concepts:
    - `name`: logical identity/key you give this agent (e.g. `sol`, `sonnet`, `lead`)
    - `harness`: the Harbor agent CLI/runtime (e.g. `codex`, `claude-code`, `gemini-cli`)
    - `model`: the underlying LLM (e.g. `openai/gpt-6.2-sol`, `anthropic/claude-sonnet-5-5`)
    """

    model_config = ConfigDict(extra="forbid")

    harness: str | None = Field(
        default=None,
        description="Harbor agent harness/CLI (e.g. 'codex', 'claude-code', 'gemini-cli', 'nop').",
    )
    import_path: str | None = Field(
        default=None,
        description="Custom agent class import path ('module.path:ClassName').",
    )
    model: str | None = Field(
        default=None,
        description="LLM identifier passed to Harbor AgentConfig.model_name.",
    )
    reasoning_effort: str | None = Field(
        default=None,
        description="Optional reasoning effort hint forwarded into agent kwargs.",
    )
    base_url: str | None = None
    model_api_key_name: str | None = None
    n_concurrent: int | None = Field(default=None, ge=1)
    concurrency_group: str | None = None
    timeout_sec: float | None = Field(default=None, gt=0)
    setup_timeout_sec: float | None = Field(default=None, gt=0)
    resume_trajectory: bool = False
    load_trajectory: str | None = None
    skills: list[str] = Field(default_factory=list)
    extra_allowed_hosts: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    kwargs: dict[str, Any] = Field(default_factory=dict)
    environment: EnvRef | None = Field(
        default=None,
        description=(
            "Optional default container environment for this agent (named key in `environments:` "
            "or inline `EnvironmentSpec`, e.g. a pre-baked harness image)."
        ),
    )

    @model_validator(mode="after")
    def _validate_harness_or_import_path(self) -> AgentSpec:
        if not self.harness and not self.import_path:
            raise ValueError("AgentSpec requires either 'harness' or 'import_path'.")
        return self

    @property
    def provider(self) -> str:
        return infer_provider(self.model, self.harness)

    @property
    def harness_key(self) -> str:
        """Stable identifier for deduplicating harness CLI installs per container."""
        return self.import_path or self.harness or "default"

    def with_override(self, override: AgentOverride | None) -> AgentSpec:
        if override is None:
            return self
        merged_env = {**self.env, **override.env}
        merged_kwargs = {**self.kwargs, **override.kwargs}
        merged_hosts = list(
            dict.fromkeys([*self.extra_allowed_hosts, *override.extra_allowed_hosts])
        )
        return AgentSpec(
            harness=override.harness if override.harness is not None else self.harness,
            import_path=(
                override.import_path if override.import_path is not None else self.import_path
            ),
            model=override.model if override.model is not None else self.model,
            reasoning_effort=(
                override.reasoning_effort
                if override.reasoning_effort is not None
                else self.reasoning_effort
            ),
            base_url=override.base_url if override.base_url is not None else self.base_url,
            model_api_key_name=(
                override.model_api_key_name
                if override.model_api_key_name is not None
                else self.model_api_key_name
            ),
            n_concurrent=self.n_concurrent,
            concurrency_group=self.concurrency_group,
            timeout_sec=(
                override.timeout_sec if override.timeout_sec is not None else self.timeout_sec
            ),
            setup_timeout_sec=(
                override.setup_timeout_sec
                if override.setup_timeout_sec is not None
                else self.setup_timeout_sec
            ),
            resume_trajectory=(
                override.resume_trajectory
                if override.resume_trajectory is not None
                else self.resume_trajectory
            ),
            load_trajectory=(
                override.load_trajectory
                if override.load_trajectory is not None
                else self.load_trajectory
            ),
            skills=list(self.skills),
            extra_allowed_hosts=merged_hosts,
            env=merged_env,
            kwargs=merged_kwargs,
            environment=self.environment,
        )

    def to_harbor_agent_config(
        self,
        *,
        override: AgentOverride | None = None,
        fallback: HarborAgentConfig | None = None,
    ) -> HarborAgentConfig:
        """Materialize a Harbor Trial AgentConfig (`name` <- `harness`, `model_name` <- `model`)."""
        effective = self.with_override(override)
        merged_kwargs = dict(effective.kwargs)
        if effective.reasoning_effort is not None:
            merged_kwargs.setdefault("reasoning_effort", effective.reasoning_effort)

        base_env = dict(fallback.env) if fallback is not None else {}
        base_env.update(effective.env)

        base_hosts = list(fallback.extra_allowed_hosts) if fallback is not None else []
        for host in effective.extra_allowed_hosts:
            if host not in base_hosts:
                base_hosts.append(host)

        skills: list[str | Path] = list(effective.skills)
        if not skills and fallback is not None:
            skills = list(fallback.skills)

        return HarborAgentConfig(
            name=effective.harness or (fallback.name if fallback else None),
            import_path=effective.import_path or (fallback.import_path if fallback else None),
            model_name=effective.model or (fallback.model_name if fallback else None),
            base_url=effective.base_url or (fallback.base_url if fallback else None),
            model_api_key_name=(
                effective.model_api_key_name or (fallback.model_api_key_name if fallback else None)
            ),
            n_concurrent=(
                effective.n_concurrent
                if effective.n_concurrent is not None
                else (fallback.n_concurrent if fallback else None)
            ),
            concurrency_group=(
                effective.concurrency_group or (fallback.concurrency_group if fallback else None)
            ),
            skills=skills,
            override_timeout_sec=(
                effective.timeout_sec
                if effective.timeout_sec is not None
                else (fallback.override_timeout_sec if fallback else None)
            ),
            override_setup_timeout_sec=(
                effective.setup_timeout_sec
                if effective.setup_timeout_sec is not None
                else (fallback.override_setup_timeout_sec if fallback else None)
            ),
            resume_trajectory=effective.resume_trajectory,
            load_trajectory=effective.load_trajectory,
            extra_allowed_hosts=base_hosts,
            env=base_env,
            kwargs=merged_kwargs,
        )

    @classmethod
    def from_harbor_agent_config(cls, config: HarborAgentConfig) -> AgentSpec:
        kwargs = dict(config.kwargs)
        reasoning_effort = kwargs.pop("reasoning_effort", None)
        return cls(
            harness=config.name,
            import_path=config.import_path,
            model=config.model_name,
            reasoning_effort=str(reasoning_effort) if reasoning_effort is not None else None,
            base_url=config.base_url,
            model_api_key_name=config.model_api_key_name,
            n_concurrent=config.n_concurrent,
            concurrency_group=config.concurrency_group,
            timeout_sec=config.override_timeout_sec,
            setup_timeout_sec=config.override_setup_timeout_sec,
            resume_trajectory=config.resume_trajectory,
            load_trajectory=config.load_trajectory,
            skills=[str(s) for s in config.skills],
            extra_allowed_hosts=list(config.extra_allowed_hosts),
            env=dict(config.env),
            kwargs=kwargs,
        )


AgentRef = str | AgentSpec
