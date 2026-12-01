"""Standalone per-service environment adapter wrapping Harbor's BaseEnvironment.

Provides container-scoped exec, portable upload/download across Compose services
(including remote backends like Modal and Daytona), and ContextVar-isolated
default_user / exec env overlays so concurrent steps never clobber each other.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import shlex
import tarfile
from collections.abc import Generator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment, ExecResult

_MAX_INLINE_B64_BYTES = 48_000


class ServiceEnvironment:
    """Service-scoped proxy around a Harbor `BaseEnvironment`."""

    def __init__(
        self,
        base_env: BaseEnvironment,
        service: str | None = None,
    ) -> None:
        self._base = base_env
        self._service = service or "main"
        self._default_user_var: ContextVar[str | int | None] = ContextVar(
            f"flotilla_default_user_{self._service}_{id(self)}",
            default=None,
        )

    @property
    def base_env(self) -> BaseEnvironment:
        return self._base

    @property
    def service(self) -> str:
        return self._service

    @property
    def is_main(self) -> bool:
        return self._base.is_main_service(self._service)

    @property
    def default_user(self) -> str | int | None:
        user = self._default_user_var.get()
        if user is not None:
            return user
        return getattr(self._base, "default_user", None)

    @contextlib.contextmanager
    def with_default_user(self, user: str | int | None) -> Generator[None, None, None]:
        """Task-safe default user override using ContextVar instead of mutating shared state."""
        token = self._default_user_var.set(user)
        try:
            yield
        finally:
            self._default_user_var.reset(token)

    @contextlib.contextmanager
    def scoped_exec_env(self, env: dict[str, str]) -> Generator[None, None, None]:
        """Delegate per-task env overlay to Harbor's ContextVar-backed scoped_exec_env."""
        if not env:
            yield
            return
        with self._base.scoped_exec_env(env):
            yield

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        effective_user = user if user is not None else self.default_user
        if self.is_main:
            return await self._base.exec(
                command,
                cwd=cwd,
                env=env,
                timeout_sec=timeout_sec,
                user=effective_user,
            )
        return await self._base.service_exec(
            command,
            service=self._service,
            cwd=cwd,
            env=env,
            timeout_sec=timeout_sec,
            user=effective_user,
        )

    async def upload_bytes(
        self,
        data: bytes,
        target_path: str,
        *,
        mode: str | None = None,
    ) -> None:
        """Upload raw bytes to `target_path` inside this service container."""
        parent = str(Path(target_path).parent)
        await self.exec(f"mkdir -p {shlex.quote(parent)}")

        encoded = base64.b64encode(data).decode("ascii")
        quoted_target = shlex.quote(target_path)
        if len(encoded) <= _MAX_INLINE_B64_BYTES:
            cmd = (
                "python3 -c "
                + shlex.quote(
                    "import base64, sys; "
                    "open(sys.argv[1], 'wb').write(base64.b64decode(sys.argv[2]))"
                )
                + f" {quoted_target} {shlex.quote(encoded)}"
            )
            res = await self.exec(cmd)
            if res.return_code != 0:
                raise RuntimeError(
                    f"Failed uploading {target_path} to service '{self._service}': "
                    f"{res.stderr or res.stdout}"
                )
        else:
            # Chunked base64 write so large files never exceed ARG_MAX on any backend.
            tmp_b64 = f"{target_path}.flotilla.b64"
            quoted_tmp = shlex.quote(tmp_b64)
            await self.exec(f": > {quoted_tmp}")
            for i in range(0, len(encoded), _MAX_INLINE_B64_BYTES):
                chunk = encoded[i : i + _MAX_INLINE_B64_BYTES]
                res = await self.exec(f"printf %s {shlex.quote(chunk)} >> {quoted_tmp}")
                if res.return_code != 0:
                    raise RuntimeError(
                        f"Chunked upload failed for {target_path} on '{self._service}': "
                        f"{res.stderr or res.stdout}"
                    )
            decode_cmd = (
                "python3 -c "
                + shlex.quote(
                    "import base64, os, sys; "
                    "raw = open(sys.argv[1], 'rb').read(); "
                    "open(sys.argv[2], 'wb').write(base64.b64decode(raw)); "
                    "os.remove(sys.argv[1])"
                )
                + f" {quoted_tmp} {quoted_target}"
            )
            res = await self.exec(decode_cmd)
            if res.return_code != 0:
                raise RuntimeError(
                    f"Decode failed for {target_path} on '{self._service}': "
                    f"{res.stderr or res.stdout}"
                )

        if mode:
            await self.exec(f"chmod {shlex.quote(mode)} {quoted_target}")

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        src = Path(source_path)
        if self.is_main:
            parent = str(Path(target_path).parent)
            await self.exec(f"mkdir -p {shlex.quote(parent)}")
            await self._base.upload_file(src, target_path)
            return
        await self.upload_bytes(src.read_bytes(), target_path)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        src = Path(source_dir)
        if self.is_main:
            await self.exec(f"mkdir -p {shlex.quote(target_dir)}")
            await self._base.upload_dir(src, target_dir)
            return

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for item in sorted(src.rglob("*")):
                tar.add(item, arcname=str(item.relative_to(src)))
        tmp_tar = f"/tmp/flotilla_upload_{abs(hash((self._service, target_dir)))}.tar.gz"
        await self.upload_bytes(buf.getvalue(), tmp_tar)
        res = await self.exec(
            f"mkdir -p {shlex.quote(target_dir)} && "
            f"tar -xzf {shlex.quote(tmp_tar)} -C {shlex.quote(target_dir)} && "
            f"rm -f {shlex.quote(tmp_tar)}"
        )
        if res.return_code != 0:
            raise RuntimeError(
                f"Failed extracting directory {target_dir} on '{self._service}': "
                f"{res.stderr or res.stdout}"
            )

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if self.is_main:
            await self._base.download_file(source_path, dst)
            return
        await self._base.service_download_file(source_path, dst, service=self._service)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        dst = Path(target_dir)
        dst.mkdir(parents=True, exist_ok=True)
        if self.is_main:
            await self._base.download_dir(source_dir, dst)
            return
        await self._base.service_download_dir(source_dir, dst, service=self._service)

    async def path_exists(self, path: str) -> tuple[bool, bool]:
        """Return `(exists, is_dir)` for `path` inside the container."""
        res = await self.exec(
            f"if [ -d {shlex.quote(path)} ]; then echo DIR; "
            f"elif [ -e {shlex.quote(path)} ]; then echo FILE; "
            f"else echo MISSING; fi"
        )
        out = (res.stdout or "").strip()
        if out == "DIR":
            return True, True
        if out == "FILE":
            return True, False
        return False, False

    async def set_read_only(self, path: str) -> None:
        await self.exec(f"chmod -R a-w {shlex.quote(path)}")

    async def clean_paths(self, paths: list[str]) -> None:
        if not paths:
            return
        quoted = " ".join(shlex.quote(p) for p in paths)
        await self.exec(f"rm -rf {quoted}")

    async def wait_ready(self, *, timeout_sec: float = 30.0, poll_sec: float = 0.5) -> None:
        """Wait until the target service accepts exec commands."""
        deadline = asyncio.get_running_loop().time() + timeout_sec
        last_err: Exception | None = None
        while asyncio.get_running_loop().time() < deadline:
            try:
                res = await self.exec("true", timeout_sec=5)
                if res.return_code == 0:
                    return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            await asyncio.sleep(poll_sec)
        raise TimeoutError(
            f"Service '{self._service}' did not become ready within {timeout_sec}s"
            + (f" ({last_err})" if last_err else "")
        )

    def __getattr__(self, name: str) -> Any:
        """Forward read-only Harbor environment attributes (os, capabilities, etc.)."""
        return getattr(self._base, name)
