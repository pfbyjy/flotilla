"""Application settings powered by pydantic-settings (env vars, .env, flotilla.toml)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class ProviderConcurrencySettings(BaseModel):
    """Per-provider concurrency caps to prevent TPM / 429 storms across swarms."""

    openai: int | None = Field(default=None, ge=1)
    anthropic: int | None = Field(default=None, ge=1)
    google: int | None = Field(default=None, ge=1)
    vertex: int | None = Field(default=None, ge=1)
    bedrock: int | None = Field(default=None, ge=1)
    extra: dict[str, int] = Field(default_factory=dict)

    def as_map(self) -> dict[str, int]:
        caps: dict[str, int] = dict(self.extra)
        for key in ("openai", "anthropic", "google", "vertex", "bedrock"):
            val = getattr(self, key)
            if val is not None:
                caps[key] = val
        return caps


class DefaultExecutionSettings(BaseModel):
    """Runtime defaults applied when a task or workflow does not specify overrides."""

    max_parallel_steps: int | None = Field(default=None, ge=1)
    max_parallel_setup: int = Field(default=4, ge=1)
    n_concurrent_trials: int = Field(default=4, ge=1)
    setup_stagger_ms: int = Field(default=0, ge=0)
    step_stagger_ms: int = Field(default=0, ge=0)
    default_retry_attempts: int = Field(default=2, ge=1)
    default_retry_backoff_sec: float = Field(default=5.0, ge=0.0)
    agent_tools_cache_dir: str | None = None


class FlotillaSettings(BaseSettings):
    """Global Flotilla configuration loaded from env vars, .env, and flotilla.toml.

    Precedence (highest to lowest):
    1. Explicit init kwargs
    2. Environment variables (`FLOTILLA_*`, nested via `__`)
    3. `.env` file
    4. `flotilla.toml` (or path in `FLOTILLA_CONFIG`)
    5. Model field defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="FLOTILLA_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    default_image: str = Field(
        default="python:3.12-slim",
        description="Default container image for prompts-only DAGs and swarms without a Dockerfile.",
    )
    default_environment: str = Field(
        default="docker",
        description="Default Harbor environment backend (e.g. docker, modal, daytona, podman).",
    )
    default_harness: str = Field(
        default="codex",
        description="Fallback Harbor agent harness (e.g. codex, claude-code, gemini-cli).",
    )
    default_model: str | None = Field(
        default=None,
        description="Optional default model identifier (e.g. openai/gpt-6.2-sol, anthropic/claude-sonnet-5-5).",
    )
    disable_verifier_by_default: bool = Field(
        default=True,
        description="Skip verification by default so Harbor acts as a general execution environment.",
    )
    jobs_dir: Path = Field(
        default=Path("jobs"),
        description="Root directory where workflow runs, staged artifacts, and manifests are stored.",
    )
    board_transport: Literal["host_relay", "shared_volume"] = Field(
        default="host_relay",
        description="Default transport for CollabBridge rooms.",
    )
    execution: DefaultExecutionSettings = Field(default_factory=DefaultExecutionSettings)
    providers: ProviderConcurrencySettings = Field(default_factory=ProviderConcurrencySettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml_path = Path(os.environ.get("FLOTILLA_CONFIG", "flotilla.toml"))
        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            env_settings,
            dotenv_settings,
        ]
        if toml_path.is_file():
            sources.append(TomlConfigSettingsSource(settings_cls, toml_file=toml_path))
        sources.append(file_secret_settings)
        return tuple(sources)


def load_settings(config_file: Path | None = None, **overrides: object) -> FlotillaSettings:
    """Load FlotillaSettings, optionally pointing at a specific TOML config file."""
    if config_file is None:
        return FlotillaSettings(**overrides)  # type: ignore[arg-type]

    previous = os.environ.get("FLOTILLA_CONFIG")
    os.environ["FLOTILLA_CONFIG"] = str(config_file)
    try:
        return FlotillaSettings(**overrides)  # type: ignore[arg-type]
    finally:
        if previous is None:
            os.environ.pop("FLOTILLA_CONFIG", None)
        else:
            os.environ["FLOTILLA_CONFIG"] = previous
