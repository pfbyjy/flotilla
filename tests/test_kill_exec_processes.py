"""Tests for killing leftover exec processes when agent runs end abnormally or peers stop."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig as HarborAgentConfig

from flotilla.models import (
    BoardConfig,
    CollabParticipant,
    ExecutionConfig,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    StepOutput,
)
from flotilla.runtime.service_env import KILL_EXEC_PROCESSES_SCRIPT, ServiceEnvironment
from flotilla.runtime.step_dag import FlotillaDagRunner
from tests.test_collab_bridge import LocalIsolatedMultiServiceEnv
from tests.test_step_dag_runtime import FakeAgent


class RecordingBaseEnv:
    """Fake Harbor environment that records exec calls and returns a fixed result."""

    def __init__(self, result: ExecResult | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.default_user = None
        self._result = result or ExecResult(stdout="", stderr="", return_code=0)

    def is_main_service(self, service: str | None) -> bool:
        return service in (None, "main")

    async def exec(self, command: str, **kwargs: Any) -> ExecResult:
        self.calls.append({"method": "exec", "command": command, **kwargs})
        return self._result

    async def service_exec(self, command: str, **kwargs: Any) -> ExecResult:
        self.calls.append({"method": "service_exec", "command": command, **kwargs})
        return self._result


class OrderedLocalEnv(LocalIsolatedMultiServiceEnv):
    """Local fake that also records the order of kills and output lookups."""

    def __init__(self, root: Path, *, kill_result: ExecResult | None = None) -> None:
        super().__init__(root)
        self.ops: list[tuple[str, str]] = []
        self._kill_result = kill_result

    async def service_exec(self, command: str, *, service: str | None = None, **kwargs: Any):
        svc = service or "main"
        if command == KILL_EXEC_PROCESSES_SCRIPT:
            self.ops.append(("kill", svc))
            if self._kill_result is not None:
                return self._kill_result
        elif command.startswith("if [ -d /outputs/"):
            self.ops.append(("collect", svc))
        return await super().service_exec(command, service=service, **kwargs)


def _runner(cfg: FlotillaTaskConfig, base: Any, tmp_path: Path, on_run) -> FlotillaDagRunner:
    return FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,
        run_dir=tmp_path / "run",
        agent_builder=lambda acfg, ldir: FakeAgent(acfg, ldir, on_run=on_run),  # type: ignore[arg-type,return-value]
    )


def test_kill_script_is_valid_posix_sh():
    res = subprocess.run(["sh", "-n", "-c", KILL_EXEC_PROCESSES_SCRIPT], capture_output=True)
    assert res.returncode == 0, res.stderr


async def test_kill_exec_processes_runs_script_as_root_on_sidecar_and_main():
    base = RecordingBaseEnv()

    await ServiceEnvironment(base, "worker").kill_exec_processes()  # type: ignore[arg-type]
    await ServiceEnvironment(base, "main").kill_exec_processes()  # type: ignore[arg-type]

    sidecar, main = base.calls
    assert sidecar["method"] == "service_exec"
    assert sidecar["service"] == "worker"
    assert sidecar["command"] == KILL_EXEC_PROCESSES_SCRIPT
    assert sidecar["user"] == "root"
    assert main["method"] == "exec"
    assert main["command"] == KILL_EXEC_PROCESSES_SCRIPT
    assert main["user"] == "root"


async def test_kill_exec_processes_raises_with_script_error():
    base = RecordingBaseEnv(
        ExecResult(stdout="", stderr="Could not read the service's cgroup", return_code=1)
    )
    with pytest.raises(RuntimeError, match="worker.*exit 1.*cgroup"):
        await ServiceEnvironment(base, "worker").kill_exec_processes()  # type: ignore[arg-type]


async def test_agent_step_timeout_kills_service_processes(tmp_path: Path):
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        if instr == "HANG":
            await asyncio.sleep(30)

    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(name="ok", service="worker-a", prompt="FAST"),
            FlotillaStepConfig(name="slow", service="worker-b", prompt="HANG", timeout_sec=0.2),
        ]
    )
    res = await _runner(cfg, base, tmp_path, on_run).run()

    assert set(res.failed_steps) == {"slow"}
    assert base.killed_services == ["worker-b"]


async def test_failed_run_skips_kill_while_another_run_uses_the_service(tmp_path: Path):
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        if instr == "CRASH":
            await asyncio.sleep(0.1)
            raise RuntimeError("harness crashed")
        await asyncio.sleep(0.5)

    cfg = FlotillaTaskConfig(
        execution=ExecutionConfig(max_parallel_steps=2),
        steps=[
            FlotillaStepConfig(name="crash", service="main", prompt="CRASH"),
            FlotillaStepConfig(name="steady", service="main", prompt="STEADY"),
        ],
    )
    res = await _runner(cfg, base, tmp_path, on_run).run()

    assert set(res.failed_steps) == {"crash"}
    assert base.killed_services == []


async def test_kill_failure_is_logged_and_keeps_the_original_error(tmp_path: Path, caplog):
    base = OrderedLocalEnv(
        tmp_path / "containers",
        kill_result=ExecResult(stdout="", stderr="no /proc", return_code=1),
    )

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        raise ValueError("agent failed")

    cfg = FlotillaTaskConfig(steps=[FlotillaStepConfig(name="only", service="w", prompt="X")])
    with caplog.at_level(logging.WARNING, logger="flotilla.runtime.step_dag"):
        res = await _runner(cfg, base, tmp_path, on_run).run()

    assert "ValueError: agent failed" in res.failed_steps["only"]
    assert ("kill", "w") in base.ops
    assert "Could not kill leftover exec processes on service 'w'" in caplog.text


async def test_swarm_stop_kills_cancelled_peers_before_collecting_outputs(tmp_path: Path):
    base = OrderedLocalEnv(tmp_path / "containers")

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        if "PEER_LEAD" in instr:
            await env.upload_bytes(b"{}", "/outputs/out.json")
            await env.exec('/usr/local/bin/collab done "finished"')
        else:
            await asyncio.sleep(30)

    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(
                name="room",
                mode="swarm",
                board=BoardConfig(stop_when="leader_done", poll_interval_sec=0.05),
                participants=[
                    CollabParticipant(
                        name="lead", service="p-lead", leader=True, prompt="PEER_LEAD"
                    ),
                    CollabParticipant(name="helper", service="p-helper", prompt="PEER_HELPER"),
                ],
                outputs=[StepOutput(path="/outputs/out.json", name="out.json")],
            )
        ]
    )
    res = await _runner(cfg, base, tmp_path, on_run).run()

    assert res.ok, res.failed_steps
    kills = [svc for op, svc in base.ops if op == "kill"]
    assert kills == ["p-helper"]
    assert base.ops.index(("kill", "p-helper")) < base.ops.index(("collect", "p-lead"))


async def test_removed_peer_is_killed_before_its_container_is_recycled(tmp_path: Path):
    base = OrderedLocalEnv(tmp_path / "containers")
    killed_before_spec2: list[bool] = []
    cli = "/usr/local/bin/collab"

    async def wait_for(env: Any, *needles: str) -> str:
        for _ in range(60):
            rd = await env.exec(f"{cli} read --wait 0.3 --json")
            for needle in needles:
                if needle in (rd.stdout or ""):
                    return needle
        raise AssertionError(f"never saw any of {needles}")

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        if "LEAD" in instr:
            await env.exec(f'{cli} spawn spec1 --prompt "SPEC1"')
            await wait_for(env, "SPEC1_READY")
            await env.exec(f'{cli} remove spec1 --reason "reclaim"')
            for _ in range(20):
                await env.exec(f'{cli} spawn spec2 --prompt "SPEC2"')
                if await wait_for(env, "SPEC2_DONE", "control_error") == "SPEC2_DONE":
                    break
            else:
                raise AssertionError("spec2 was never spawned")
            await env.exec(f'{cli} done "ok"')
        elif "SPEC1" in instr:
            await env.exec(f'{cli} post "SPEC1_READY"')
            await asyncio.sleep(30)
        elif "SPEC2" in instr:
            killed_before_spec2.append(("kill", env.service) in base.ops)
            await env.exec(f'{cli} post "SPEC2_DONE"')
            await env.exec(f'{cli} done "verified"')

    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(
                name="room",
                mode="swarm",
                participants=[CollabParticipant(name="lead", service="lead", leader=True)],
                prompt="LEAD",
                board=BoardConfig(
                    stop_when="leader_done",
                    poll_interval_sec=0.05,
                    dynamic=True,
                    max_peers=2,
                    standby_services=["standby-0"],
                ),
            )
        ]
    )
    res = await _runner(cfg, base, tmp_path, on_run).run()

    assert res.ok, res.failed_steps
    assert killed_before_spec2 == [True]
    assert [svc for op, svc in base.ops if op == "kill"] == ["standby-0"]


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    res = subprocess.run(["docker", "info"], capture_output=True, check=False)
    return res.returncode == 0


def _container_cmdlines(name: str) -> set[str]:
    res = subprocess.run(
        [
            "docker",
            "exec",
            name,
            "sh",
            "-c",
            'for d in /proc/[0-9]*; do tr "\\0" " " < "$d/cmdline"; echo; done',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}


@pytest.mark.skipif(not _docker_ready(), reason="Docker daemon not available")
def test_kill_script_in_real_container_keeps_entrypoint_and_its_children():
    name = f"flotilla-kill-test-{os.getpid()}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "python:3.12-slim",
            "sh",
            "-c",
            "sleep 1001 & exec sleep 1000",
        ],
        capture_output=True,
        check=True,
    )
    try:
        subprocess.run(
            ["docker", "exec", "-d", name, "sh", "-c", "sleep 2001 & sleep 2000"], check=True
        )
        for _ in range(50):
            if {"sleep 2000", "sleep 2001"} <= _container_cmdlines(name):
                break
            subprocess.run(["sleep", "0.1"], check=True)

        res = subprocess.run(
            ["docker", "exec", "-u", "root", name, "sh", "-c", KILL_EXEC_PROCESSES_SCRIPT],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr

        remaining = _container_cmdlines(name)
        assert {"sleep 1000", "sleep 1001"} <= remaining
        assert not remaining & {"sleep 2000", "sleep 2001"}
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
