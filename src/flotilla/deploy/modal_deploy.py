"""Generate and deploy a self-contained Modal app for any Flotilla `SwarmApp` or `Workflow`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from flotilla.models.app import SwarmApp
from flotilla.runtime.compiler import slugify


def render_modal_app_source(swarm_app: SwarmApp) -> str:
    """Render a standalone Modal 1.x deployment module (`modal_app.py`) for `swarm_app`."""
    slug = slugify(swarm_app.name)
    modal_app_name = swarm_app.modal_app_name or f"flotilla-{slug}"
    volume_name = swarm_app.modal_volume_name or f"flotilla-runs-{slug}"
    queue_name = f"flotilla-ctrl-{slug}"
    secret_names = list(swarm_app.modal_secret_names)
    timeout_sec = swarm_app.modal_timeout_sec

    secrets_expr = (
        "[\n" + "".join(f"    modal.Secret.from_name({name!r}),\n" for name in secret_names) + "]"
        if secret_names
        else "[]"
    )

    return f'''"""Auto-generated Modal deployment for Flotilla App `{swarm_app.name}`.

Deploy with:
    modal deploy modal_app.py

Required Modal Secret(s): {", ".join(secret_names) or "(none)"}
Recommended keys inside secret:
    - Provider LLM keys (ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY)
    - MODAL_TOKEN_ID & MODAL_TOKEN_SECRET (so worker functions can boot Harbor Modal sandboxes)
    - Optional FLOTILLA_API_KEY (consumer bearer auth) & FLOTILLA_BUILDER_KEY (builder viz/promote auth)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

import modal

APP_NAME = {modal_app_name!r}
VOLUME_NAME = {volume_name!r}
QUEUE_NAME = {queue_name!r}
DATA_MOUNT = "/data/flotilla"
APP_SPEC_PATH = "/app/app.yml"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi>=0.115.0",
        "harbor>=0.27.0",
        "httpx>=0.27.0",
        "jsonschema>=4.23.0",
        "modal>=0.73.0",
        "pydantic>=2.10.0",
        "pydantic-settings>=2.7.0",
        "pyyaml>=6.0.2",
        "rich>=13.9.0",
        "tomli-w>=1.0.0",
        "typer>=0.15.0",
        "uvicorn>=0.30.0",
    )
    .add_local_python_source("flotilla")
    .add_local_file(str(Path(__file__).resolve().parent / "app.yml"), remote_path=APP_SPEC_PATH)
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
control_queue = modal.Queue.from_name(QUEUE_NAME, create_if_missing=True)
secrets = {secrets_expr}


class ModalQueueControlChannel:
    """Partitioned `modal.Queue` implementing Flotilla's `ControlChannel` protocol."""

    def __init__(self, queue: modal.Queue, session_id: str) -> None:
        self._queue = queue
        self._partition = session_id

    def push(self, msg) -> None:
        self._queue.put(msg.model_dump_json(), partition=self._partition)

    def drain(self) -> list:
        from flotilla.control import ControlMessage

        items = []
        while True:
            try:
                batch = self._queue.get_many(
                    n_values=32, block=False, partition=self._partition
                )
            except Exception:  # noqa: BLE001
                break
            if not batch:
                break
            for raw in batch:
                try:
                    data = json.loads(raw) if isinstance(raw, str) else raw
                    items.append(ControlMessage.model_validate(data))
                except Exception:  # noqa: BLE001
                    continue
        return items


class ModalTurnDispatcher:
    """Dispatches Flotilla session turns onto Modal worker functions with Volume sync."""

    def __init__(self, vol: modal.Volume, queue: modal.Queue, worker_fn) -> None:
        self._vol = vol
        self._queue = queue
        self._worker_fn = worker_fn

    def control_channel_for(self, session_id: str):
        return ModalQueueControlChannel(self._queue, session_id)

    async def dispatch_turn(self, session_id: str, turn: int, message: str) -> str | None:
        self._vol.commit()
        call = self._worker_fn.spawn(session_id, turn, message)
        return str(call.object_id)

    async def force_cancel(self, session_id: str, call_id: str | None) -> None:
        if not call_id:
            return
        with contextlib.suppress(Exception):
            modal.FunctionCall.from_id(call_id).cancel()

    def reload_storage(self) -> None:
        with contextlib.suppress(Exception):
            self._vol.reload()

    def commit_storage(self) -> None:
        with contextlib.suppress(Exception):
            self._vol.commit()


def _load_swarm_app():
    from flotilla.models.app import SwarmApp

    loaded, _ = SwarmApp.from_file(Path(APP_SPEC_PATH))
    return loaded


@app.function(
    image=image,
    volumes={{DATA_MOUNT: volume}},
    secrets=secrets,
    timeout={timeout_sec},
)
async def execute_turn(session_id: str, turn: int, message: str) -> None:
    """Durable Modal worker running one turn of the SwarmApp on Harbor Modal sandboxes."""
    from flotilla.server.session import SessionManager

    volume.reload()
    swarm_app = _load_swarm_app()
    dispatcher = ModalTurnDispatcher(volume, control_queue, execute_turn)
    manager = SessionManager(
        swarm_app=swarm_app,
        data_dir=Path(DATA_MOUNT),
        provider_override="modal",
        dispatcher=dispatcher,
    )

    stop_sync = asyncio.Event()

    async def _periodic_commit() -> None:
        while not stop_sync.is_set():
            await asyncio.sleep(2.0)
            with contextlib.suppress(Exception):
                volume.commit()

    sync_task = asyncio.create_task(_periodic_commit())
    try:
        await manager.execute_turn(session_id, turn, message)
    finally:
        stop_sync.set()
        sync_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sync_task
        volume.commit()


@app.function(
    image=image,
    volumes={{DATA_MOUNT: volume}},
    secrets=secrets,
)
@modal.asgi_app()
def web():
    """Public Consumer App UI/API (`/`, `/sessions/*`) + Builder Debug/Viz (`/builder/*`)."""
    from flotilla.server.app import create_app

    swarm_app = _load_swarm_app()
    dispatcher = ModalTurnDispatcher(volume, control_queue, execute_turn)
    return create_app(
        swarm_app,
        data_dir=Path(DATA_MOUNT),
        provider_override="modal",
        dispatcher=dispatcher,
    )
'''


def generate_modal_bundle(
    app_path: Path | str,
    out_dir: Path | str | None = None,
) -> tuple[SwarmApp, Path]:
    """Bundle an `app.yml` (or `workflow.yml`) into a self-contained Modal deployment directory."""
    swarm_app, base_dir = SwarmApp.from_file(app_path)
    inlined = swarm_app.inlined(base_dir)
    dest_dir = (
        Path(out_dir).resolve()
        if out_dir is not None
        else (Path.cwd() / ".flotilla" / "deploy" / slugify(inlined.name)).resolve()
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "app.yml").write_text(inlined.model_dump_yaml(), encoding="utf-8")
    modal_file = dest_dir / "modal_app.py"
    modal_file.write_text(render_modal_app_source(inlined), encoding="utf-8")
    return inlined, modal_file


def deploy_to_modal(
    app_path: Path | str,
    *,
    out_dir: Path | str | None = None,
    dry_run: bool = False,
    env_name: str | None = None,
) -> tuple[SwarmApp, Path]:
    """Generate the Modal bundle and (unless `dry_run=True`) run `modal deploy`."""
    inlined, modal_file = generate_modal_bundle(app_path, out_dir=out_dir)
    if dry_run:
        return inlined, modal_file

    modal_bin = shutil.which("modal")
    if modal_bin is not None:
        cmd = [modal_bin, "deploy"]
    else:
        try:
            import modal  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "The `modal` CLI/package is not installed. Install it with "
                '`uv pip install "flotilla[modal]"` and authenticate via `modal setup`, '
                f"or inspect the generated bundle at {modal_file} (pass --dry-run)."
            ) from exc
        cmd = [sys.executable, "-m", "modal", "deploy"]

    if env_name:
        cmd.extend(["--env", env_name])
    cmd.append(str(modal_file))

    subprocess.run(cmd, cwd=str(modal_file.parent), check=True)
    return inlined, modal_file
