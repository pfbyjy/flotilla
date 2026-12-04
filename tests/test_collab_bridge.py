"""Tests for CollabBridge (`host_relay` and `shared_volume`) using the real injected CLI."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from collections.abc import Generator
from contextvars import ContextVar
from pathlib import Path

from harbor.environments.base import ExecResult

from flotilla.bridges.collab import CollabBridge
from flotilla.models.dag import BoardConfig, CollabParticipant
from flotilla.runtime.service_env import KILL_EXEC_PROCESSES_SCRIPT, ServiceEnvironment


class LocalIsolatedMultiServiceEnv:
    """Filesystem-backed fake Harbor BaseEnvironment with per-service isolated temp dirs.

    Commands run on the host, so the exec-process killer is recorded in `killed_services`
    instead of being executed.
    """

    def __init__(self, root: Path, *, shared_dir: Path | None = None) -> None:
        self.root = root
        self.shared_dir = shared_dir
        self._env_overlays: ContextVar[tuple[dict[str, str], ...]] = ContextVar(
            f"fake_env_overlays_{id(self)}", default=()
        )
        self.default_user: str | int | None = None
        self.killed_services: list[str] = []

    def is_main_service(self, service: str | None) -> bool:
        return service in (None, "main")

    def service_root(self, service: str) -> Path:
        d = self.root / service
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _map_path(self, service: str, container_path: str) -> Path:
        rel = container_path.lstrip("/")
        if self.shared_dir is not None and rel.startswith("run/flotilla/board"):
            return self.shared_dir / rel
        return self.service_root(service) / rel

    @contextlib.contextmanager
    def scoped_exec_env(self, env: dict[str, str]) -> Generator[None, None, None]:
        token = self._env_overlays.set((*self._env_overlays.get(), dict(env)))
        try:
            yield
        finally:
            self._env_overlays.reset(token)

    def _merged_env(self, service: str, extra: dict[str, str] | None) -> dict[str, str]:
        env = dict(os.environ)
        # Mirror REAL Harbor 0.27.0: base scoped_exec_env applies ONLY to `main`, NOT sidecars!
        if self.is_main_service(service):
            for overlay in self._env_overlays.get():
                env.update(overlay)
        if extra:
            env.update(extra)
        if "FLOTILLA_BOARD_PATH" in env:
            env["FLOTILLA_BOARD_PATH"] = str(self._map_path(service, env["FLOTILLA_BOARD_PATH"]))
        return env

    def _rewrite_cmd(self, service: str, command: str) -> str:
        svc_root = str(self.service_root(service))
        board_root = (
            str(self.shared_dir / "run/flotilla/board")
            if self.shared_dir is not None
            else f"{svc_root}/run/flotilla/board"
        )
        rewritten = command.replace("/run/flotilla/board", board_root)
        for prefix in ("/usr/local/bin", "/outputs", "/inputs", "/workspace", "/tmp/flotilla"):
            rewritten = rewritten.replace(prefix, f"{svc_root}{prefix}")
        return rewritten

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        return await self.service_exec(
            command, service="main", cwd=cwd, env=env, timeout_sec=timeout_sec, user=user
        )

    async def service_exec(
        self,
        command: str,
        *,
        service: str | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        svc = service or "main"
        if command == KILL_EXEC_PROCESSES_SCRIPT:
            self.killed_services.append(svc)
            return ExecResult(stdout="", stderr="", return_code=0)
        cmd = self._rewrite_cmd(svc, command)
        merged = self._merged_env(svc, env)
        work_cwd = str(self._map_path(svc, cwd)) if cwd else str(self.service_root(svc))
        Path(work_cwd).mkdir(parents=True, exist_ok=True)
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=work_cwd,
            env=merged,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_b, err_b = await proc.communicate()
        return ExecResult(
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            return_code=int(proc.returncode or 0),
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        dst = self._map_path("main", target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dst)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        dst = self._map_path("main", target_dir)
        shutil.copytree(source_dir, dst, dirs_exist_ok=True)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self.service_download_file(source_path, target_path, service="main")

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        await self.service_download_dir(source_dir, target_dir, service="main")

    async def service_download_file(
        self, source_path: str, target_path: Path | str, *, service: str | None = None
    ) -> None:
        src = self._map_path(service or "main", source_path)
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    async def service_download_dir(
        self, source_dir: str, target_dir: Path | str, *, service: str | None = None
    ) -> None:
        src = self._map_path(service or "main", source_dir)
        shutil.copytree(src, Path(target_dir), dirs_exist_ok=True)


async def test_collab_bridge_host_relay_zero_shared_volumes(tmp_path: Path):
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    participants = [
        CollabParticipant(name="alice", service="svc-a", leader=True),
        CollabParticipant(name="bob", service="svc-b"),
        CollabParticipant(name="carol", service="svc-c"),
    ]
    envs = {p.name: ServiceEnvironment(base, p.service) for p in participants}  # type: ignore[arg-type]

    board = BoardConfig(transport="host_relay", room_id="pod-1", stop_when="leader_done")
    bridge = CollabBridge(
        room_id="pod-1",
        board=board,
        participants=participants,
        service_envs=envs,
    )
    await bridge.setup()

    # Alice posts a broadcast message and a direct message only to Bob
    with envs["alice"].scoped_exec_env(bridge.env_for_participant("alice")):
        r1 = await envs["alice"].exec('/usr/local/bin/collab post "Found bug in retry loop"')
        assert r1.return_code == 0, r1.stderr
        r2 = await envs["alice"].exec(
            '/usr/local/bin/collab post --to bob --tag private "Check line 42"'
        )
        assert r2.return_code == 0, r2.stderr

    # Before host relay syncs, Bob sees nothing (zero shared volume!)
    with envs["bob"].scoped_exec_env(bridge.env_for_participant("bob")):
        pre = await envs["bob"].exec("/usr/local/bin/collab read --json")
        assert json.loads(pre.stdout or "[]") == []

    # Host relays outboxes -> inboxes
    ingested = await bridge.sync_once()
    assert ingested == 2

    # Bob receives BOTH messages; Carol receives ONLY the broadcast!
    with envs["bob"].scoped_exec_env(bridge.env_for_participant("bob")):
        bob_msgs = json.loads(
            (await envs["bob"].exec("/usr/local/bin/collab read --json")).stdout or "[]"
        )
        assert len(bob_msgs) == 2
        assert bob_msgs[0]["body"] == "Found bug in retry loop"
        assert bob_msgs[1]["to"] == "bob"

    with envs["carol"].scoped_exec_env(bridge.env_for_participant("carol")):
        carol_msgs = json.loads(
            (await envs["carol"].exec("/usr/local/bin/collab read --json")).stdout or "[]"
        )
        assert len(carol_msgs) == 1
        assert carol_msgs[0]["body"] == "Found bug in retry loop"

    # Leader marks done -> stop_when="leader_done" triggers
    assert bridge.should_stop() == (False, None)
    with envs["alice"].scoped_exec_env(bridge.env_for_participant("alice")):
        done_res = await envs["alice"].exec('/usr/local/bin/collab done "Consensus reached"')
        assert done_res.return_code == 0

    await bridge.sync_once()
    assert bridge.should_stop() == (True, "leader_done")

    out_path = tmp_path / "transcript.json"
    transcript = bridge.export_transcript(out_path)
    assert len(transcript.messages) == 2
    assert transcript.done_participants["alice"] == "Consensus reached"
    assert out_path.is_file()
    assert out_path.with_suffix(".jsonl").is_file()


async def test_collab_bridge_shared_volume_transport(tmp_path: Path):
    shared = tmp_path / "shared_vol"
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers", shared_dir=shared)
    participants = [
        CollabParticipant(name="p1", service="svc-1", leader=True),
        CollabParticipant(name="p2", service="svc-2"),
    ]
    envs = {p.name: ServiceEnvironment(base, p.service) for p in participants}  # type: ignore[arg-type]

    board = BoardConfig(transport="shared_volume", room_id="room-sv", stop_when="all_done")
    bridge = CollabBridge(
        room_id="room-sv",
        board=board,
        participants=participants,
        service_envs=envs,
    )
    await bridge.setup()

    with envs["p1"].scoped_exec_env(bridge.env_for_participant("p1")):
        assert (
            await envs["p1"].exec('/usr/local/bin/collab post "Hello from p1"')
        ).return_code == 0
        assert (await envs["p1"].exec('/usr/local/bin/collab done "ok"')).return_code == 0

    with envs["p2"].scoped_exec_env(bridge.env_for_participant("p2")):
        msgs = json.loads(
            (await envs["p2"].exec("/usr/local/bin/collab read --json")).stdout or "[]"
        )
        assert len(msgs) == 1
        assert msgs[0]["body"] == "Hello from p1"
        assert (await envs["p2"].exec('/usr/local/bin/collab done "ok"')).return_code == 0

    assert await bridge.sync_once() == 1
    assert bridge.should_stop() == (True, "all_done")
