"""Tests for running installed Harbor harnesses on sidecar services."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig as HarborAgentConfig

from flotilla.models import FlotillaStepConfig, FlotillaTaskConfig
from flotilla.runtime.service_env import ServiceEnvironment
from flotilla.runtime.step_dag import FlotillaDagRunner
from tests.test_collab_bridge import LocalIsolatedMultiServiceEnv
from tests.test_step_dag_runtime import FakeAgent


class RecordingBaseEnv:
    """Fake Harbor environment that records exec calls and answers from a queue."""

    def __init__(self, *, default_user: str | int | None = None, stdout: str = "") -> None:
        self.calls: list[dict[str, Any]] = []
        self.default_user = default_user
        self._stdout = stdout

    def is_main_service(self, service: str | None) -> bool:
        return service in (None, "main")

    async def exec(self, command: str, **kwargs: Any) -> ExecResult:
        self.calls.append({"service": "main", "command": command, **kwargs})
        return ExecResult(stdout=self._stdout, stderr="", return_code=0)

    async def service_exec(self, command: str, *, service: str, **kwargs: Any) -> ExecResult:
        self.calls.append({"service": service, "command": command, **kwargs})
        return ExecResult(stdout=self._stdout, stderr="", return_code=0)


class ExtraEnvAgent(FakeAgent):
    extra_env = {"PROJECTED_KEY": "projected"}


async def test_agent_shell_runs_sidecar_commands_with_bash_and_leaves_helpers_alone():
    base = RecordingBaseEnv()
    sidecar = ServiceEnvironment(base, "worker")  # type: ignore[arg-type]
    main = ServiceEnvironment(base, "main")  # type: ignore[arg-type]

    await sidecar.exec("echo helper")
    with sidecar.agent_shell(), main.agent_shell():
        await sidecar.exec("set -o pipefail; echo agent")
        await main.exec("echo main")
    await sidecar.exec("echo after")

    commands = [c["command"] for c in base.calls]
    assert commands == [
        "echo helper",
        """exec "$(command -v bash || echo sh)" -c 'set -o pipefail; echo agent'""",
        "echo main",
        "echo after",
    ]


def _run_wrapped(command: str, path: str) -> subprocess.CompletedProcess[str]:
    wrapped_calls: list[str] = []

    class Capture(RecordingBaseEnv):
        async def service_exec(self, command: str, *, service: str, **kwargs: Any):
            wrapped_calls.append(command)
            return await super().service_exec(command, service=service, **kwargs)

    env = ServiceEnvironment(Capture(), "worker")  # type: ignore[arg-type]

    async def _wrap() -> None:
        with env.agent_shell():
            await env.exec(command)

    asyncio.run(_wrap())
    return subprocess.run(
        ["/bin/sh", "-c", wrapped_calls[0]],
        capture_output=True,
        text=True,
        env={"PATH": path},
    )


def test_wrapped_command_runs_bash_syntax_under_sh():
    res = _run_wrapped("[[ -n x ]] && set -o pipefail && echo BASH_OK", os.environ["PATH"])
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "BASH_OK"


def test_wrapped_command_falls_back_to_sh_without_bash(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sh").symlink_to("/bin/sh")
    res = _run_wrapped("echo SH_OK", str(bin_dir))
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "SH_OK"


async def test_sidecar_keeps_compose_user_and_reports_resolved_uid():
    base = RecordingBaseEnv(default_user="agent", stdout="1001\n")
    sidecar = ServiceEnvironment(base, "worker")  # type: ignore[arg-type]
    main = ServiceEnvironment(base, "main")  # type: ignore[arg-type]

    assert sidecar.default_user is None
    await sidecar.resolve_service_user()
    assert sidecar.default_user == 1001
    await sidecar.exec("whoami")
    await main.exec("whoami")
    with sidecar.with_default_user("bob"):
        assert sidecar.default_user == "bob"
        await sidecar.exec("whoami")

    resolve, sidecar_call, main_call, scoped_call = base.calls
    assert resolve["command"] == "id -u"
    assert resolve["user"] is None
    assert sidecar_call["user"] is None
    assert main_call["user"] == "agent"
    assert scoped_call["user"] == "bob"


async def test_resolve_service_user_rejects_non_numeric_output():
    base = RecordingBaseEnv(stdout="id: cannot find name\n")
    with pytest.raises(RuntimeError, match="worker"):
        await ServiceEnvironment(base, "worker").resolve_service_user()  # type: ignore[arg-type]


class SlowStartEnv(LocalIsolatedMultiServiceEnv):
    """Local fake whose sidecar rejects the first exec probes, like a container still starting."""

    def __init__(self, root: Path, *, failed_probes: int) -> None:
        super().__init__(root)
        self.failed_probes = failed_probes
        self.probes = 0

    async def service_exec(self, command: str, *, service: str | None = None, **kwargs: Any):
        if service == "worker" and command == "true":
            self.probes += 1
            if self.probes <= self.failed_probes:
                return ExecResult(stdout="", stderr="service is starting", return_code=1)
        return await super().service_exec(command, service=service, **kwargs)


async def test_sidecar_setup_waits_for_readiness_and_gets_bash_logs_dir_uid_and_extra_env(
    tmp_path: Path,
):
    base = SlowStartEnv(tmp_path / "containers", failed_probes=2)
    seen: dict[str, Any] = {}

    async def on_setup(cfg: HarborAgentConfig, env: Any) -> None:
        seen["probes_at_setup"] = base.probes
        seen["logs_dir"] = await env.path_exists("/logs/agent")
        seen["default_user"] = env.default_user
        shell = await env.exec("[[ -n x ]] && echo BASH")
        seen["setup_shell"] = shell.stdout.strip()
        key = await env.exec('printf "%s" "$PROJECTED_KEY"')
        seen["setup_env"] = key.stdout

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        shell = await env.exec("[[ -n x ]] && echo BASH")
        seen["run_shell"] = shell.stdout.strip()
        key = await env.exec('printf "%s" "$PROJECTED_KEY"')
        seen["run_env"] = key.stdout

    cfg = FlotillaTaskConfig(steps=[FlotillaStepConfig(name="s", service="worker", prompt="go")])
    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=tmp_path / "run",
        agent_builder=lambda acfg, ldir: ExtraEnvAgent(  # type: ignore[arg-type,return-value]
            acfg, ldir, on_setup=on_setup, on_run=on_run
        ),
    )
    res = await runner.run()

    assert res.ok, res.failed_steps
    assert seen == {
        "probes_at_setup": 3,
        "logs_dir": (True, True),
        "default_user": os.getuid(),
        "setup_shell": "BASH",
        "setup_env": "projected",
        "run_shell": "BASH",
        "run_env": "projected",
    }
