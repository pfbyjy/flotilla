"""Standalone per-service environment adapter wrapping Harbor's BaseEnvironment.

Fixes two critical real-Harbor issues:
1. Harbor's `service_exec()` intentionally does NOT apply `BaseEnvironment._exec_env_overlays`
   on non-main containers. `ServiceEnvironment` maintains its own per-task `ContextVar` overlay
   and merges it explicitly into the `env=` dict passed to `service_exec()` so sidecar swarm
   peers reliably receive credentials and `FLOTILLA_*` room identity.
2. Uses pure POSIX `sh` + `base64 -d` (not `python3`) for container uploads so non-Python
   images like `node:22-slim`, `rust:1.85-slim`, and `alpine` work out of the box.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import shlex
import tarfile
import uuid
from collections.abc import Generator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment, ExecResult

_MAX_INLINE_B64_CHARS = 32_000

KILL_EXEC_PROCESSES_SCRIPT = r"""
process() {
  stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  set -- ${stat##*) }
  printf '%s %s %s\n' "$2" "$1" "${20}"
}
container_cgroup() {
  group=$(cat "/proc/$1/cgroup" 2>/dev/null) || return 1
  case "${group##*/}" in harbor-exec-*) group=${group%/*} ;; esac
  printf '%s\n' "${group%/}"
}
if ! group=$(container_cgroup "$$"); then
  echo "Could not read the service's cgroup" >&2
  exit 1
fi
service_pid=
service_start=
for dir in /proc/[0-9]*; do
  pid=${dir#/proc/}
  [ "$(container_cgroup "$pid")" = "$group" ] || continue
  info=$(process "$pid") || continue
  set -- $info
  [ "$1" = 0 ] || continue
  if [ -z "$service_start" ] || [ "$3" -lt "$service_start" ] ||
      { [ "$3" -eq "$service_start" ] && [ "$pid" -lt "$service_pid" ]; }; then
    service_pid=$pid
    service_start=$3
  fi
done
if [ -z "$service_pid" ] || [ "$service_pid" = "$$" ]; then
  echo "Could not identify the service's initial process" >&2
  exit 1
fi
own=" $service_pid "
pid=$$
while [ "$pid" -gt 0 ]; do
  own="$own$pid "
  info=$(process "$pid") || break
  pid=${info%% *}
done
while :; do
  targets=""
  for dir in /proc/[0-9]*; do
    target=${dir#/proc/}
    [ "$(container_cgroup "$target")" = "$group" ] || continue
    info=$(process "$target") || continue
    set -- $info
    case "$2" in Z|X) continue ;; esac
    pid=$target
    while [ "$pid" -gt 1 ]; do
      case "$own" in *" $pid "*) break ;; esac
      parent=${info%% *}
      if [ "$parent" = 0 ]; then targets="$targets $target:$3"; break; fi
      pid=$parent
      info=$(process "$pid") || break
    done
  done
  [ -z "$targets" ] && exit 0
  for entry in $targets; do
    target=${entry%:*}
    started=${entry#*:}
    info=$(process "$target") || continue
    set -- $info
    [ "$3" = "$started" ] || continue
    case "$2" in Z|X) continue ;; esac
    if ! error=$(kill -KILL "$target" 2>&1) && info=$(process "$target"); then
      set -- $info
      [ "$3" = "$started" ] || continue
      case "$2" in Z|X) continue ;; esac
      printf 'PID %s: %s\n' "$target" "$error" >&2
      exit 1
    fi
  done
done
"""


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
        self._env_overlays: ContextVar[tuple[dict[str, str], ...]] = ContextVar(
            f"flotilla_exec_env_{self._service}_{id(self)}",
            default=(),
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
        """Per-task env overlay forwarded explicitly to BOTH `exec()` and `service_exec()`."""
        if not env:
            yield
            return
        token = self._env_overlays.set((*self._env_overlays.get(), dict(env)))
        try:
            yield
        finally:
            self._env_overlays.reset(token)

    def _merge_scoped_env(self, env: dict[str, str] | None) -> dict[str, str] | None:
        overlays = self._env_overlays.get()
        if not overlays and not env:
            return env
        merged: dict[str, str] = {}
        for ov in overlays:
            merged.update(ov)
        if env:
            merged.update(env)
        return merged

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
        merged_env = self._merge_scoped_env(env)
        if self.is_main:
            return await self._base.exec(
                command,
                cwd=cwd,
                env=merged_env,
                timeout_sec=timeout_sec,
                user=effective_user,
            )
        return await self._base.service_exec(
            command,
            service=self._service,
            cwd=cwd,
            env=merged_env,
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
        """Upload raw bytes to `target_path` using pure POSIX `sh` + `base64 -d` (no python3)."""
        parent = str(Path(target_path).parent)
        await self.exec(f"mkdir -p {shlex.quote(parent)}")

        encoded = base64.b64encode(data).decode("ascii")
        quoted_target = shlex.quote(target_path)
        if len(encoded) <= _MAX_INLINE_B64_CHARS:
            cmd = f"printf '%s' {shlex.quote(encoded)} | base64 -d > {quoted_target}"
            res = await self.exec(cmd)
            if res.return_code != 0:
                raise RuntimeError(
                    f"Failed uploading {target_path} to service '{self._service}': "
                    f"{res.stderr or res.stdout}"
                )
        else:
            tmp_b64 = f"{target_path}.flotilla.{uuid.uuid4().hex[:8]}.b64"
            quoted_tmp = shlex.quote(tmp_b64)
            await self.exec(f": > {quoted_tmp}")
            for i in range(0, len(encoded), _MAX_INLINE_B64_CHARS):
                chunk = encoded[i : i + _MAX_INLINE_B64_CHARS]
                res = await self.exec(f"printf '%s' {shlex.quote(chunk)} >> {quoted_tmp}")
                if res.return_code != 0:
                    raise RuntimeError(
                        f"Chunked upload failed for {target_path} on '{self._service}': "
                        f"{res.stderr or res.stdout}"
                    )
            res = await self.exec(
                f"base64 -d < {quoted_tmp} > {quoted_target} && rm -f {quoted_tmp}"
            )
            if res.return_code != 0:
                raise RuntimeError(
                    f"Decode failed for {target_path} on '{self._service}': "
                    f"{res.stderr or res.stdout}"
                )

        if mode:
            res = await self.exec(f"chmod {shlex.quote(mode)} {quoted_target}")
            if res.return_code != 0:
                raise RuntimeError(
                    f"chmod failed for {target_path} on '{self._service}': {res.stderr or res.stdout}"
                )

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
                tar.add(item, arcname=str(item.relative_to(src)), recursive=False)
        tmp_tar = f"/tmp/flotilla_upload_{uuid.uuid4().hex[:12]}.tar.gz"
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

    async def kill_exec_processes(self) -> None:
        """Kill every process started through exec in this service, and their descendants.

        Processes are matched by the container's cgroup (per-exec `harbor-exec-*` child
        cgroups count as the container's). The container's initial process, which is the
        earliest process with parent PID 0 in that cgroup even when another service owns
        PID 1 in a shared PID namespace, keeps running with its descendants, so the service
        stays up and can be reused. A process that detached and was re-parented to the
        container's init counts as one of its descendants and is left running. Requires
        Linux `/proc`; raises `RuntimeError` when the script cannot identify or kill the
        processes.
        """
        res = await self.exec(KILL_EXEC_PROCESSES_SCRIPT, user="root")
        if res.return_code != 0:
            raise RuntimeError(
                f"Could not kill exec processes on service '{self._service}' "
                f"(exit {res.return_code}): {(res.stderr or res.stdout or '').strip()}"
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)
