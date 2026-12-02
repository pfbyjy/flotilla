"""Tests for live per-step and per-peer trajectory streaming through service environments."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import harbor.trial.sync_trajectory as harbor_sync
import pytest
from harbor.environments.ssh import StreamHandle
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig as HarborAgentConfig

from flotilla.models import FlotillaStepConfig, FlotillaTaskConfig
from flotilla.runtime.modal_sandbox import ElasticModalPeerEnv
from flotilla.runtime.service_env import ServiceEnvironment
from flotilla.runtime.step_dag import FlotillaDagRunner
from tests.test_collab_bridge import LocalIsolatedMultiServiceEnv
from tests.test_step_dag_runtime import FakeAgent

SERVICE_HANDLE = StreamHandle(
    provider="docker", reference={"project": "p", "service": "main"}, workspace="/app"
)
MAIN_ONLY_HANDLE = StreamHandle(
    provider="modal", reference={"sandbox_id": "sb-1"}, workspace="/app"
)


class StreamingBaseEnv:
    def __init__(self, handle: StreamHandle | None, *, enabled: bool = True) -> None:
        self._handle = handle
        self.stream_enabled = enabled
        self.logger = logging.getLogger("streaming-base-env")

    def is_main_service(self, service: str | None) -> bool:
        return service in (None, "main")

    @property
    def stream_handle(self) -> StreamHandle:
        if self._handle is None:
            raise NotImplementedError("no SSH access")
        return self._handle


class StreamingLocalEnv(LocalIsolatedMultiServiceEnv):
    def __init__(self, root: Path, handle: StreamHandle) -> None:
        super().__init__(root)
        self.stream_enabled = True
        self.stream_handle = handle
        self.logger = logging.getLogger("streaming-local-env")


class SessionLogsAgent(FakeAgent):
    remote_session_logs_dir = PurePosixPath("/root/.agent/sessions")

    def convert_trajectory(self, logs_dir: Path) -> None:
        return None


def test_stream_disabled_when_base_does_not_stream():
    assert not ServiceEnvironment(object(), "main").stream_enabled  # type: ignore[arg-type]
    base = StreamingBaseEnv(None, enabled=False)
    assert not ServiceEnvironment(base, "main").stream_enabled  # type: ignore[arg-type]
    assert not ServiceEnvironment(base, "worker").stream_enabled  # type: ignore[arg-type]


def test_main_service_streams_with_the_base_handle():
    env = ServiceEnvironment(StreamingBaseEnv(MAIN_ONLY_HANDLE), "main")  # type: ignore[arg-type]
    assert env.stream_enabled
    assert env.stream_handle is MAIN_ONLY_HANDLE


def test_sidecar_does_not_stream_when_handle_cannot_select_a_service():
    env = ServiceEnvironment(StreamingBaseEnv(MAIN_ONLY_HANDLE), "worker")  # type: ignore[arg-type]
    assert not env.stream_enabled
    with pytest.raises(NotImplementedError, match="modal.*worker"):
        _ = env.stream_handle


def test_sidecar_handle_selects_its_service_and_clears_workspace():
    env = ServiceEnvironment(StreamingBaseEnv(SERVICE_HANDLE), "worker")  # type: ignore[arg-type]
    assert env.stream_enabled
    handle = env.stream_handle
    assert handle.provider == "docker"
    assert handle.reference == {"project": "p", "service": "worker"}
    assert handle.workspace is None
    assert SERVICE_HANDLE.reference["service"] == "main"
    assert SERVICE_HANDLE.workspace == "/app"


def test_elastic_peer_never_streams():
    env = ElasticModalPeerEnv(StreamingBaseEnv(SERVICE_HANDLE), service="elastic-1", sandbox=None)  # type: ignore[arg-type]
    assert not env.stream_enabled


async def test_sidecar_run_streams_trajectory_from_its_own_service(tmp_path: Path, monkeypatch):
    base = StreamingLocalEnv(tmp_path / "containers", SERVICE_HANDLE)
    handles: list[StreamHandle] = []
    commands: list[str] = []
    polled = asyncio.Event()

    empty_tar = io.BytesIO()
    with tarfile.open(fileobj=empty_tar, mode="w:gz"):
        pass

    class FakeAccess:
        async def run(self, command: str) -> bytes:
            commands.append(command)
            polled.set()
            return empty_tar.getvalue()

    @contextlib.asynccontextmanager
    async def fake_connect_ssh(handle: StreamHandle):
        handles.append(handle)
        yield FakeAccess()

    monkeypatch.setattr(harbor_sync, "BaseInstalledAgent", FakeAgent)
    monkeypatch.setattr(harbor_sync.EnvironmentFactory, "connect_ssh", fake_connect_ssh)

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        await asyncio.wait_for(polled.wait(), timeout=5)

    cfg = FlotillaTaskConfig(steps=[FlotillaStepConfig(name="s", service="worker", prompt="go")])
    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=tmp_path / "run",
        agent_builder=lambda acfg, ldir: SessionLogsAgent(acfg, ldir, on_run=on_run),  # type: ignore[arg-type,return-value]
    )
    res = await runner.run()

    assert res.ok, res.failed_steps
    assert handles[0].reference == {"project": "p", "service": "worker"}
    assert handles[0].workspace is None
    assert "/root/.agent/sessions" in commands[0]


async def test_sync_trajectory_wraps_the_agent_run(tmp_path: Path, monkeypatch):
    import flotilla.runtime.step_dag as step_dag

    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    entered: list[tuple[str, Path]] = []
    inside = False

    @contextlib.asynccontextmanager
    async def recording_sync(environment: Any, agent: Any, directory: Path):
        nonlocal inside
        entered.append((environment.service, directory))
        inside = True
        try:
            yield
        finally:
            inside = False

    monkeypatch.setattr(step_dag, "sync_trajectory", recording_sync)
    ran_inside: list[bool] = []

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        ran_inside.append(inside)

    cfg = FlotillaTaskConfig(steps=[FlotillaStepConfig(name="s", service="worker", prompt="go")])
    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=tmp_path / "run",
        agent_builder=lambda acfg, ldir: FakeAgent(acfg, ldir, on_run=on_run),  # type: ignore[arg-type,return-value]
    )
    res = await runner.run()

    assert res.ok, res.failed_steps
    assert ran_inside == [True]
    assert entered == [("worker", tmp_path / "run" / "step_logs" / "s")]
