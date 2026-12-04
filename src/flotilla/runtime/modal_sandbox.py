"""Elastic on-demand Modal Sandbox environments for dynamic swarm peers (scales to 50+ sandboxes).

Instead of pre-provisioning N Docker-in-Docker standby containers inside one outer VM,
each dynamically spawned peer receives its own independent `modal.Sandbox` booted lazily
on `spawn_peer` and terminated immediately when the peer finishes or is removed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shlex
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment, ExecResult

from flotilla.runtime.service_env import ServiceEnvironment

logger = logging.getLogger(__name__)


def can_spawn_elastic_modal(base_env: BaseEnvironment) -> bool:
    """Return True if `base_env` is a Harbor `ModalEnvironment` supporting elastic sandboxes."""
    if type(base_env).__name__ != "ModalEnvironment":
        return False
    if getattr(base_env, "_app", None) is None:
        return False
    if getattr(base_env, "_image", None) is not None and not getattr(
        base_env, "_compose_mode", False
    ):
        return True
    task_cfg = getattr(base_env, "task_env_config", None)
    return bool(task_cfg is not None and getattr(task_cfg, "docker_image", None))


class ElasticModalPeerEnv(ServiceEnvironment):
    """Independent `modal.Sandbox` implementing the full `ServiceEnvironment` contract."""

    def __init__(
        self,
        base_env: BaseEnvironment,
        *,
        service: str,
        sandbox: Any,
    ) -> None:
        super().__init__(base_env, service)
        self._sandbox = sandbox
        self._terminated = False

    @property
    def is_main(self) -> bool:
        return False

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def stream_enabled(self) -> bool:
        return False

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._terminated:
            return ExecResult(stdout="", stderr="Sandbox already terminated.", return_code=1)

        effective_user = user if user is not None else self.default_user
        if effective_user is not None:
            if isinstance(effective_user, int):
                user_arg = f"$(getent passwd {effective_user} | cut -d: -f1)"
            else:
                user_arg = shlex.quote(str(effective_user))
            command = f"su {user_arg} -s /bin/bash -c {shlex.quote(command)}"

        merged_env = self._merge_scoped_env(env)
        if hasattr(self._base, "_merge_env"):
            merged_env = self._base._merge_env(merged_env)

        secrets: list[Any] = []
        if merged_env:
            try:
                from harbor.environments.modal import _cached_env_secret

                secrets = [_cached_env_secret(merged_env)]
            except Exception:  # noqa: BLE001
                import modal

                secrets = [modal.Secret.from_dict(merged_env)]

        process = await self._sandbox.exec.aio(
            "bash",
            "-c",
            command,
            workdir=cwd,
            secrets=secrets,
            timeout=timeout_sec,
            text=False,
        )
        stdout_task = asyncio.create_task(process.stdout.read.aio())
        stderr_task = asyncio.create_task(process.stderr.read.aio())
        wait_task = asyncio.create_task(process.wait.aio())
        readers = (stdout_task, stderr_task, wait_task)
        try:
            stdout, stderr, return_code = await asyncio.gather(stdout_task, stderr_task, wait_task)
        except BaseException:
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise

        return ExecResult(
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            return_code=return_code,
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await self.upload_bytes(Path(source_path).read_bytes(), target_path)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        await self._sandbox.filesystem.copy_to_local.aio(source_path, dst)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        dst = Path(target_dir)
        dst.mkdir(parents=True, exist_ok=True)
        tmp_remote = f"/tmp/flotilla_dl_{uuid.uuid4().hex[:10]}.tar.gz"
        res = await self.exec(f"tar -czf {shlex.quote(tmp_remote)} -C {shlex.quote(source_dir)} .")
        if res.return_code != 0:
            raise RuntimeError(
                f"Failed archiving {source_dir} on elastic peer '{self._service}': "
                f"{res.stderr or res.stdout}"
            )
        with tempfile.TemporaryDirectory() as td:
            local_tar = Path(td) / "archive.tar.gz"
            try:
                await self.download_file(tmp_remote, local_tar)
                with tarfile.open(local_tar, "r:gz") as tar:
                    tar.extractall(dst, filter="data")
            finally:
                with contextlib.suppress(Exception):
                    await self.exec(f"rm -f {shlex.quote(tmp_remote)}")

    async def terminate(self) -> None:
        if self._terminated:
            return
        self._terminated = True
        with contextlib.suppress(Exception):
            await self._sandbox.terminate.aio()


async def create_elastic_modal_peer_env(
    base_env: BaseEnvironment,
    *,
    service: str,
) -> ElasticModalPeerEnv:
    """Provision a fresh independent `modal.Sandbox` matching `base_env`'s image & resource specs."""
    import modal

    os.environ["MODAL_SANDBOX_V2"] = "1"
    kwargs: dict[str, Any] = {}
    if getattr(base_env, "_vm_runtime_enabled", False):
        kwargs["runtime"] = "vm"
    if hasattr(base_env, "_cpu_config") and (cpu := base_env._cpu_config()) is not None:
        kwargs["cpu"] = cpu
    if hasattr(base_env, "_memory_config") and (memory := base_env._memory_config()) is not None:
        kwargs["memory"] = memory
    if hasattr(base_env, "_gpu_config") and (gpu := base_env._gpu_config()) is not None:
        kwargs["gpu"] = gpu
    if hasattr(base_env, "options") and getattr(base_env.options, "region", None):
        kwargs["region"] = base_env.options.region

    svc_slug = "".join(c if (c.isalnum() or c == "-") else "-" for c in service.lower()).strip("-")
    sess_tail = "".join(
        c if (c.isalnum() or c == "-") else "-"
        for c in str(getattr(base_env, "session_id", "fl")).lower()
    ).strip("-")[-12:]
    safe_name = f"fl-{sess_tail}-{svc_slug[:28]}-{uuid.uuid4().hex[:10]}"[:63].strip("-")

    secrets = base_env._secrets_config() if hasattr(base_env, "_secrets_config") else []
    timeout = int(getattr(base_env, "_sandbox_timeout", 1800) or 1800)
    idle_timeout = getattr(base_env, "_sandbox_idle_timeout", None)
    block_network = bool(getattr(base_env, "_network_disabled", False))
    if (
        not getattr(base_env, "_compose_mode", False)
        and getattr(base_env, "_image", None) is not None
    ):
        peer_image = base_env._image
    else:
        docker_img = (
            getattr(getattr(base_env, "task_env_config", None), "docker_image", None)
            or "python:3.12-slim"
        )
        peer_image = modal.Image.from_registry(docker_img)

    sandbox = await modal.Sandbox.create.aio(
        "sh",
        "-c",
        "sleep infinity",
        app=base_env._app,
        image=peer_image,
        timeout=timeout,
        idle_timeout=idle_timeout,
        name=safe_name,
        block_network=block_network,
        secrets=secrets,
        **kwargs,
    )
    peer_env = ElasticModalPeerEnv(base_env, service=service, sandbox=sandbox)
    await peer_env.exec("mkdir -p /workspace /outputs")
    logger.info("Provisioned elastic Modal Sandbox '%s' for peer '%s'.", safe_name, service)
    return peer_env
