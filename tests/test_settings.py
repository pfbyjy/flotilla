"""Tests for FlotillaSettings (pydantic-settings env, TOML, and precedence)."""

from __future__ import annotations

from pathlib import Path

from flotilla.settings import FlotillaSettings, load_settings


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("FLOTILLA_CONFIG", raising=False)
    s = FlotillaSettings()
    assert s.default_image == "python:3.12-slim"
    assert s.disable_verifier_by_default is True
    assert s.board_transport == "host_relay"
    assert s.execution.max_parallel_setup == 4


def test_settings_toml_and_env_precedence(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "flotilla.toml"
    cfg_file.write_text(
        """
default_image = "ubuntu:24.04"
default_environment = "modal"
disable_verifier_by_default = false

[execution]
max_parallel_steps = 10
max_parallel_setup = 6

[providers]
openai = 12
anthropic = 8
""",
        encoding="utf-8",
    )

    # Env var must override TOML
    monkeypatch.setenv("FLOTILLA_EXECUTION__MAX_PARALLEL_STEPS", "5")
    monkeypatch.setenv("FLOTILLA_PROVIDERS__GOOGLE", "4")

    s = load_settings(cfg_file)
    assert s.default_image == "ubuntu:24.04"
    assert s.default_environment == "modal"
    assert s.disable_verifier_by_default is False
    assert s.execution.max_parallel_steps == 5
    assert s.execution.max_parallel_setup == 6
    assert s.providers.as_map() == {"openai": 12, "anthropic": 8, "google": 4}
