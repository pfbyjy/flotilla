"""Focused Harbor task materializer for `flotilla compile` and `flotilla promote`.

- Prompts-only single-container tasks emit zero Dockerfile and zero docker-compose.yaml.
- Image-only multi-container swarms/pods KEEP `environment.docker_image` set so Harbor
  selects `docker-compose-prebuilt.yaml` + our `docker-compose.yaml` (never triggers
  `docker compose build` on a nonexistent Dockerfile).
- Sensitive env vars are templatized via Harbor's `templatize_sensitive_env` before
  serializing `task.toml`.
- Auto-generated schema verifiers explicitly FAIL if `jsonschema` is unavailable rather
  than silently passing unvalidated outputs.
"""

from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path
from typing import Any

import yaml
from harbor.models.task.task import Task
from harbor.models.trial.config import templatize_sensitive_env

from flotilla.models.dag import (
    FlotillaTaskConfig,
    TaskEnvironmentSection,
    TaskVerifierSection,
)
from flotilla.models.run import EnvironmentSpec, ServiceSpec, VerifierSpec
from flotilla.settings import FlotillaSettings


def slugify(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in value).strip("-") or "task"


def sanitize_task_config_secrets(config: FlotillaTaskConfig) -> FlotillaTaskConfig:
    """Return a copy of `config` with sensitive env values templatized/redacted for disk."""
    safe_env = templatize_sensitive_env(config.environment.env)
    safe_agents = {
        name: spec.model_copy(update={"env": templatize_sensitive_env(spec.env)})
        for name, spec in config.agents.items()
    }
    safe_steps = []
    for step in config.steps:
        step_upd: dict[str, Any] = {}
        if step.agent_spec is not None:
            step_upd["agent_spec"] = step.agent_spec.model_copy(
                update={"env": templatize_sensitive_env(step.agent_spec.env)}
            )
        if step.agent_override is not None:
            step_upd["agent_override"] = step.agent_override.model_copy(
                update={"env": templatize_sensitive_env(step.agent_override.env)}
            )
        if step.participants:
            safe_peers = []
            for p in step.participants:
                p_upd: dict[str, Any] = {}
                if p.agent_override is not None:
                    p_upd["agent_override"] = p.agent_override.model_copy(
                        update={"env": templatize_sensitive_env(p.agent_override.env)}
                    )
                if hasattr(p.agent, "env"):
                    p_upd["agent"] = p.agent.model_copy(  # type: ignore[union-attr]
                        update={"env": templatize_sensitive_env(p.agent.env)}  # type: ignore[union-attr]
                    )
                safe_peers.append(p.model_copy(update=p_upd) if p_upd else p)
            step_upd["participants"] = safe_peers
        safe_steps.append(step.model_copy(update=step_upd) if step_upd else step)

    return config.model_copy(
        update={
            "environment": config.environment.model_copy(update={"env": safe_env}),
            "agents": safe_agents,
            "steps": safe_steps,
        }
    )


def render_auto_verifier_script(verifier: VerifierSpec) -> str:
    """Generate a Harbor-compliant `tests/test.sh` checking required artifacts and JSON schemas."""
    checks_payload = json.dumps(
        {
            "required_artifacts": verifier.required_artifacts,
            "json_schemas": verifier.json_schemas,
        },
        indent=2,
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier

python3 - <<'PYEOF'
import json
import sys
from pathlib import Path

spec = json.loads({checks_payload!r})
errors = []

for rel in spec.get("required_artifacts", []):
    p = Path(rel)
    if not p.exists():
        errors.append(f"Missing required artifact: {{rel}}")

schemas = spec.get("json_schemas", {{}})
if schemas:
    try:
        import jsonschema
    except ImportError:
        errors.append(
            "Schema verification requires the 'jsonschema' Python package in the container; "
            "refusing to silently pass unvalidated JSON."
        )
        jsonschema = None

    if jsonschema is not None:
        for rel, schema in schemas.items():
            p = Path(rel)
            if not p.exists():
                errors.append(f"Missing schema-checked artifact: {{rel}}")
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Invalid JSON in {{rel}}: {{exc}}")
                continue
            try:
                jsonschema.validate(instance=data, schema=schema)
            except jsonschema.ValidationError as exc:
                errors.append(f"Schema validation failed for {{rel}}: {{exc.message}}")

reward_path = Path("/logs/verifier/reward.txt")
if errors:
    for err in errors:
        print(f"VERIFIER FAIL: {{err}}", file=sys.stderr)
    reward_path.write_text("0\\n", encoding="utf-8")
    sys.exit(0)

print("VERIFIER PASS")
reward_path.write_text("1\\n", encoding="utf-8")
PYEOF
"""


def write_verifier(task_dir: Path, verifier: VerifierSpec) -> Path:
    """Write executable `tests/test.sh` for a Harbor eval task."""
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    test_sh = tests_dir / "test.sh"

    if verifier.script is not None:
        shutil.copy2(verifier.script, test_sh)
    elif verifier.inline_script is not None:
        test_sh.write_text(verifier.inline_script, encoding="utf-8")
    else:
        test_sh.write_text(render_auto_verifier_script(verifier), encoding="utf-8")

    test_sh.chmod(0o755)
    return test_sh


def _generate_compose_dict(
    *,
    env_spec: EnvironmentSpec,
    services: dict[str, ServiceSpec],
    shared_board_rooms: list[tuple[str, str]],
    has_local_dockerfile: bool,
) -> dict[str, Any]:
    compose_services: dict[str, Any] = {}
    volumes: dict[str, Any] = {}

    for svc_name, svc in services.items():
        entry: dict[str, Any] = {}
        if svc.dockerfile is not None:
            entry["build"] = {"context": ".", "dockerfile": svc.dockerfile.name}
        elif has_local_dockerfile and svc.image is None:
            entry["build"] = {"context": "."}
        else:
            entry["image"] = svc.image or env_spec.docker_image or "python:3.12-slim"

        entry["command"] = svc.command or ["sh", "-c", "sleep infinity"]
        entry["working_dir"] = svc.workdir or env_spec.workdir or "/workspace"
        merged_env = templatize_sensitive_env({**env_spec.env, **svc.env})
        if merged_env:
            entry["environment"] = merged_env

        if shared_board_rooms:
            entry["volumes"] = []
            for room_id, mount_path in shared_board_rooms:
                vol_name = f"flotilla_board_{slugify(room_id).replace('-', '_').replace('.', '_')}"
                volumes[vol_name] = {}
                entry["volumes"].append(f"{vol_name}:{mount_path.rstrip('/')}/{room_id}")

        compose_services[svc_name] = entry

    doc: dict[str, Any] = {"services": compose_services}
    if volumes:
        doc["volumes"] = volumes
    return doc


def _materialize_environment(
    *,
    task_dir: Path,
    env_spec: EnvironmentSpec,
    required_services: set[str],
    shared_board_rooms: list[tuple[str, str]],
    extra_staged_dirs: list[tuple[Path, str]] | None = None,
) -> TaskEnvironmentSection:
    extra_staged_dirs = extra_staged_dirs or []
    needs_compose = (
        env_spec.compose_file is not None
        or len(required_services) > 1
        or bool(env_spec.services)
        or (len(required_services) == 1 and "main" not in required_services)
    )
    needs_assets = bool(env_spec.assets) or bool(extra_staged_dirs)
    needs_dockerfile = (
        env_spec.dockerfile is not None or bool(env_spec.inline_dockerfile) or needs_assets
    )
    needs_env_dir = needs_compose or needs_dockerfile or env_spec.context_dir is not None

    # Critical Harbor 0.27.0 invariant: keep `docker_image` populated when there is NO local
    # Dockerfile (even with `docker-compose.yaml`), so Harbor picks `docker-compose-prebuilt.yaml`
    # instead of `docker-compose-build.yaml` (which requires `environment/Dockerfile`).
    env_section = TaskEnvironmentSection(
        docker_image=None if needs_dockerfile else (env_spec.docker_image or "python:3.12-slim"),
        cpus=env_spec.cpus,
        memory_mb=env_spec.memory_mb,
        storage_mb=env_spec.storage_mb,
        gpus=env_spec.gpus,
        network_mode=env_spec.network_mode,
        allowed_hosts=env_spec.allowed_hosts,
        env=templatize_sensitive_env(dict(env_spec.env)),
        workdir=env_spec.workdir,
    )

    if not needs_env_dir:
        return env_section

    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)

    if env_spec.context_dir is not None and env_spec.context_dir.is_dir():
        shutil.copytree(env_spec.context_dir, env_dir, dirs_exist_ok=True)

    copy_lines: list[str] = []
    if needs_assets:
        assets_root = env_dir / "_flotilla_assets"
        assets_root.mkdir(parents=True, exist_ok=True)
        for idx, mount in enumerate(env_spec.assets):
            src = Path(mount.source)
            dst_name = f"{idx:02d}_{src.name}"
            dst = assets_root / dst_name
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
            copy_lines.append(f"COPY _flotilla_assets/{dst_name} {mount.target}")
            if mount.read_only:
                copy_lines.append(f"RUN chmod -R a-w {shlex.quote(mount.target)}")

        for idx, (host_src, target_path) in enumerate(extra_staged_dirs):
            dst_name = f"frozen_{idx:02d}_{host_src.name}"
            dst = assets_root / dst_name
            if host_src.is_dir():
                shutil.copytree(host_src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(host_src, dst)
            copy_lines.append(f"COPY _flotilla_assets/{dst_name} {target_path}")
            copy_lines.append(f"RUN chmod -R a-w {shlex.quote(target_path)}")

    has_dockerfile = False
    if env_spec.dockerfile is not None or env_spec.inline_dockerfile:
        base_df = (
            env_spec.inline_dockerfile
            if env_spec.inline_dockerfile
            else env_spec.dockerfile.read_text(encoding="utf-8")  # type: ignore[union-attr]
        )
        if copy_lines:
            base_df = (
                base_df.rstrip() + "\n\n# Flotilla bundled assets\n" + "\n".join(copy_lines) + "\n"
            )
        (env_dir / "Dockerfile").write_text(base_df, encoding="utf-8")
        has_dockerfile = True
    elif needs_assets:
        base_image = env_spec.docker_image or "python:3.12-slim"
        lines = [
            f"FROM {base_image}",
            f"WORKDIR {env_spec.workdir or '/workspace'}",
            *copy_lines,
        ]
        (env_dir / "Dockerfile").write_text("\n".join(lines) + "\n", encoding="utf-8")
        has_dockerfile = True

    if env_spec.compose_file is not None:
        shutil.copy2(env_spec.compose_file, env_dir / "docker-compose.yaml")
    elif needs_compose:
        services: dict[str, ServiceSpec] = dict(env_spec.services)
        for svc_name in sorted(required_services):
            services.setdefault(svc_name, ServiceSpec())
        if "main" not in services:
            # Harbor's compose overlay always expects a `main` service.
            services = {"main": ServiceSpec(), **services}
        for svc in services.values():
            if svc.dockerfile is not None:
                shutil.copy2(svc.dockerfile, env_dir / svc.dockerfile.name)
        compose_doc = _generate_compose_dict(
            env_spec=env_spec,
            services=services,
            shared_board_rooms=shared_board_rooms,
            has_local_dockerfile=has_dockerfile,
        )
        (env_dir / "docker-compose.yaml").write_text(
            yaml.safe_dump(compose_doc, sort_keys=False),
            encoding="utf-8",
        )

    return env_section


class FlotillaCompiler:
    """Compiles a `FlotillaTaskConfig` into a Harbor-valid task directory."""

    def __init__(self, settings: FlotillaSettings | None = None) -> None:
        self.settings = settings or FlotillaSettings()

    def compile_task_config(
        self,
        config: FlotillaTaskConfig,
        output_dir: Path,
        *,
        env_spec: EnvironmentSpec | None = None,
        verifier: VerifierSpec | None = None,
        extra_staged_dirs: list[tuple[Path, str]] | None = None,
        mark_flotilla_engine: bool = True,
    ) -> Path:
        """Materialize a `FlotillaTaskConfig` into a Harbor-valid task directory."""
        effective_provider = (
            (env_spec.provider if env_spec is not None else None)
            or getattr(config.environment, "provider", None)
            or self.settings.default_environment
        )
        # Auto-provision standby services for dynamic swarms (`collab spawn`) when not explicit.
        # On Modal with host_relay + single seed peer, FlotillaDagRunner boots independent
        # elastic Modal Sandboxes lazily on demand (scaling to 50+ without DinD pre-boot).
        normalized_steps = []
        for step in config.steps:
            use_elastic_modal = (
                effective_provider == "modal"
                and step.board.transport == "host_relay"
                and len(step.participants) == 1
            )
            if use_elastic_modal and step.mode in ("collab", "swarm") and step.board.dynamic:
                # Map the single seed peer to `main` so Harbor uses fast native `_ModalDirect`
                # (no DinD overhead) and FlotillaDagRunner spawns elastic Modal Sandboxes on demand.
                seed = step.participants[0]
                if seed.service != "main":
                    step = step.model_copy(
                        update={"participants": [seed.model_copy(update={"service": "main"})]}
                    )
            elif (
                step.mode in ("collab", "swarm")
                and step.board.dynamic
                and not step.board.standby_services
                and not step.board.standby_pool
            ):
                extra = max(0, step.board.max_peers - len(step.participants))
                standby = [f"standby-{i}" for i in range(extra)]
                step = step.model_copy(
                    update={"board": step.board.model_copy(update={"standby_services": standby})}
                )
            normalized_steps.append(step)
        config = config.model_copy(update={"steps": normalized_steps})

        plan = config.plan()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        effective_env = env_spec or EnvironmentSpec(
            docker_image=config.environment.docker_image or self.settings.default_image,
            cpus=config.environment.cpus,
            memory_mb=config.environment.memory_mb,
            storage_mb=config.environment.storage_mb,
            gpus=config.environment.gpus,
            network_mode=config.environment.network_mode,
            allowed_hosts=config.environment.allowed_hosts,
            env=dict(config.environment.env),
            workdir=config.environment.workdir or "/workspace",
        )

        shared_rooms: list[tuple[str, str]] = []
        for step in config.steps:
            if step.mode in ("collab", "swarm") and step.board.transport == "shared_volume":
                shared_rooms.append((step.board.room_id or step.name, step.board.mount_path))

        env_section = _materialize_environment(
            task_dir=out,
            env_spec=effective_env,
            required_services=plan.all_services,
            shared_board_rooms=shared_rooms,
            extra_staged_dirs=extra_staged_dirs,
        )

        disable_verifier = verifier is None or not verifier.enabled
        meta = dict(config.metadata)
        if mark_flotilla_engine:
            meta["flotilla_engine"] = True

        compiled_cfg = sanitize_task_config_secrets(
            config.model_copy(
                update={
                    "metadata": meta,
                    "environment": env_section,
                    "verifier": TaskVerifierSection(
                        timeout_sec=verifier.timeout_sec
                        if verifier
                        else config.verifier.timeout_sec,
                        disable=disable_verifier,
                    ),
                }
            )
        )

        if compiled_cfg.steps:
            for step in compiled_cfg.steps:
                sdir = out / "steps" / step.name
                sdir.mkdir(parents=True, exist_ok=True)
                instr = step.prompt or (
                    f"Execute command: `{step.command}`"
                    if step.mode == "command"
                    else f"Complete step `{step.name}` ({step.mode})."
                )
                (sdir / "instruction.md").write_text(instr, encoding="utf-8")
                for p in step.participants:
                    if p.prompt is not None:
                        (sdir / f"{p.name}.md").write_text(p.prompt, encoding="utf-8")
        else:
            (out / "instruction.md").write_text(
                compiled_cfg.metadata.get("instruction", "Complete the task."),
                encoding="utf-8",
            )

        (out / "task.toml").write_text(compiled_cfg.model_dump_toml(), encoding="utf-8")

        if verifier is not None and verifier.enabled:
            write_verifier(out, verifier)

        if not Task.is_valid_dir(out, disable_verification=disable_verifier):
            raise RuntimeError(
                f"Compiled task directory '{out}' failed Harbor Task.is_valid_dir("
                f"disable_verification={disable_verifier})."
            )
        return out
