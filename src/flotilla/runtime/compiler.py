"""Compiles Flotilla specs (prompts-only DAGs, pure swarms, multi-stage workflows) to Harbor tasks.

Every compiled task directory is validated against real `harbor.models.task.task.Task.is_valid_dir`:
- Prompts-only DAGs emit zero Dockerfile and zero docker-compose.yaml (uses `docker_image`).
- Multi-container pods & pure swarms emit a minimal `environment/docker-compose.yaml` with
  isolated containers (zero global shared volumes when `transport='host_relay'`).
- Production execution mode (`verifier=None`) emits zero dummy `tests/test.sh`.
- Eval mode (`verifier` provided) writes `tests/test.sh` (custom script or auto-verifier).
"""

from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path
from typing import Any

import yaml
from harbor.models.task.task import Task

from flotilla.models.dag import (
    CollabParticipant,
    ExecutionConfig,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    StepFile,
    StepInput,
    StepOutput,
    TaskEnvironmentSection,
    TaskVerifierSection,
)
from flotilla.models.roles import RoleSpec
from flotilla.models.workflow import (
    CommandStage,
    EnvironmentSpec,
    LoopStage,
    MapStage,
    PodMapStage,
    ServiceSpec,
    ShardItem,
    StageSpec,
    SwarmStage,
    TrialStage,
    VerifierSpec,
    WorkflowSpec,
)
from flotilla.settings import FlotillaSettings


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in value).strip("-") or "task"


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
        jsonschema = None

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
        if jsonschema is not None:
            try:
                jsonschema.validate(instance=data, schema=schema)
            except jsonschema.ValidationError as exc:
                errors.append(f"Schema validation failed for {{rel}}: {{exc.message}}")
        else:
            # Lightweight fallback: check top-level required keys if jsonschema is not installed
            if isinstance(data, dict):
                for req in schema.get("required", []):
                    if req not in data:
                        errors.append(f"Missing required key '{{req}}' in {{rel}}")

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
    """Write `tests/test.sh` for a Harbor eval task."""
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
        merged_env = {**env_spec.env, **svc.env}
        if merged_env:
            entry["environment"] = merged_env

        if shared_board_rooms:
            entry["volumes"] = []
            for room_id, mount_path in shared_board_rooms:
                vol_name = f"flotilla_board_{_slug(room_id).replace('-', '_').replace('.', '_')}"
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
) -> tuple[bool, TaskEnvironmentSection]:
    """Populate `task_dir/environment/` only when needed (Dockerfile, assets, or multi-service).

    Returns `(wrote_env_dir, TaskEnvironmentSection)` for `task.toml`.
    """
    extra_staged_dirs = extra_staged_dirs or []
    needs_compose = (
        env_spec.compose_file is not None
        or len(required_services) > 1
        or bool(env_spec.services)
        or (len(required_services) == 1 and "main" not in required_services)
    )
    needs_assets = bool(env_spec.assets) or bool(extra_staged_dirs)
    needs_dockerfile = env_spec.dockerfile is not None or needs_assets
    needs_env_dir = needs_compose or needs_dockerfile or env_spec.context_dir is not None

    env_section = TaskEnvironmentSection(
        docker_image=None if (needs_dockerfile or needs_compose) else env_spec.docker_image,
        cpus=env_spec.cpus,
        memory_mb=env_spec.memory_mb,
        storage_mb=env_spec.storage_mb,
        gpus=env_spec.gpus,
        network_mode=env_spec.network_mode,
        allowed_hosts=env_spec.allowed_hosts,
        env=dict(env_spec.env),
        workdir=env_spec.workdir,
    )

    if not needs_env_dir:
        return False, env_section

    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy base build context if supplied
    if env_spec.context_dir is not None and env_spec.context_dir.is_dir():
        shutil.copytree(env_spec.context_dir, env_dir, dirs_exist_ok=True)

    # 2. Bundle AssetMounts and any frozen upstream inputs into environment/assets/
    copy_lines: list[str] = []
    if env_spec.assets or extra_staged_dirs:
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
            dst_name = f"staged_{idx:02d}_{host_src.name}"
            dst = assets_root / dst_name
            if host_src.is_dir():
                shutil.copytree(host_src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(host_src, dst)
            copy_lines.append(f"COPY _flotilla_assets/{dst_name} {target_path}")
            copy_lines.append(f"RUN chmod -R a-w {shlex.quote(target_path)}")

    # 3. Materialize Dockerfile when needed
    has_dockerfile = False
    if env_spec.dockerfile is not None:
        base_df = env_spec.dockerfile.read_text(encoding="utf-8")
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

    # 4. Materialize docker-compose.yaml for multi-container pods / pure swarms
    if env_spec.compose_file is not None:
        shutil.copy2(env_spec.compose_file, env_dir / "docker-compose.yaml")
    elif needs_compose:
        services: dict[str, ServiceSpec] = dict(env_spec.services)
        for svc_name in sorted(required_services):
            services.setdefault(svc_name, ServiceSpec())
        if "main" not in services:
            # Harbor expects a `main` service in Compose tasks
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

    return True, env_section


class FlotillaCompiler:
    """Compiles Flotilla tasks, pure swarms, and workflows into valid Harbor task directories."""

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
    ) -> Path:
        """Compile a `FlotillaTaskConfig` into a Harbor-valid task directory."""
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

        _, env_section = _materialize_environment(
            task_dir=out,
            env_spec=effective_env,
            required_services=plan.all_services,
            shared_board_rooms=shared_rooms,
            extra_staged_dirs=extra_staged_dirs,
        )

        disable_verifier = verifier is None or not verifier.enabled
        compiled_cfg = config.model_copy(
            update={
                "environment": env_section,
                "verifier": TaskVerifierSection(
                    timeout_sec=verifier.timeout_sec if verifier else config.verifier.timeout_sec,
                    disable=disable_verifier,
                ),
            }
        )

        # Write step instruction.md files (required by Harbor `Task.is_valid_dir` for multi-step tasks)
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

    def build_pod_task_config(
        self,
        *,
        stage: PodMapStage,
        pod_index: int,
        shards: list[ShardItem],
        roles: dict[str, RoleSpec],
        execution: ExecutionConfig,
        env_spec: EnvironmentSpec,
    ) -> FlotillaTaskConfig:
        """Build the inner `FlotillaTaskConfig` for one warm multi-container debate pod."""
        steps: list[FlotillaStepConfig] = []
        services = [f"peer-{i}" for i in range(len(stage.participant_roles))]
        prev_step_for_peer: dict[str, str | None] = {svc: None for svc in services}

        for shard_idx, shard in enumerate(shards):
            prefix = f"shard_{shard_idx}_{_slug(shard.id)}"
            shard_files = [
                StepFile(content=text, mount_as=dest, read_only=True)
                for dest, text in shard.files.items()
            ]
            shard_prompt = shard.prompt or f"Analyze shard `{shard.id}` thoroughly."

            blind_steps: list[tuple[str, str, str]] = []  # (step_name, service, role_name)
            if stage.blind_wave:
                for p_idx, role_name in enumerate(stage.participant_roles):
                    svc = services[p_idx]
                    step_name = f"{prefix}__blind_{p_idx}"
                    prev = prev_step_for_peer[svc]
                    out_path = f"/outputs/{prefix}_peer_{p_idx}.json"
                    steps.append(
                        FlotillaStepConfig(
                            name=step_name,
                            mode="agent",
                            service=svc,
                            role=role_name,
                            depends_on=[prev] if prev else [],
                            resume_from=prev,
                            prompt=(
                                f"{shard_prompt}\n\n"
                                f"Work independently without coordinating yet. "
                                f"Write your structured findings to `{out_path}`."
                            ),
                            files=shard_files,
                            outputs=[
                                StepOutput(
                                    path=out_path,
                                    name=f"{prefix}_peer_{p_idx}.json",
                                    required=True,
                                )
                            ],
                            retry=stage.retry,
                        )
                    )
                    blind_steps.append((step_name, svc, role_name))

            debate_name = f"{prefix}__debate"
            participants: list[CollabParticipant] = []
            debate_inputs: list[StepInput] = []
            depends_on: list[str] = []

            for p_idx, role_name in enumerate(stage.participant_roles):
                svc = services[p_idx]
                if blind_steps:
                    b_name, _, _ = blind_steps[p_idx]
                    depends_on.append(b_name)
                    resume_src: str | None = b_name
                    debate_inputs.append(
                        StepInput(
                            from_step=b_name,
                            path=f"{prefix}_peer_{p_idx}.json",
                            mount_as=f"/inputs/{prefix}/peer_{p_idx}.json",
                            read_only=True,
                        )
                    )
                else:
                    resume_src = prev_step_for_peer[svc]
                    if resume_src:
                        depends_on.append(resume_src)

                participants.append(
                    CollabParticipant(
                        name=f"peer-{p_idx}",
                        service=svc,
                        role=role_name,
                        resume_from=resume_src,
                        leader=(p_idx == 0),
                        on_error="fail_step" if p_idx == 0 else "degrade_to_leader",
                        prompt=(
                            f"{stage.debate_prompt}\n\n"
                            f"Shard: `{shard.id}`.\n"
                            + (
                                f"Write the agreed final shard output to `/outputs/{prefix}_final.json`."
                                if p_idx == 0
                                else "Challenge weak claims and confirm agreement via `collab`."
                            )
                        ),
                    )
                )

            board = stage.board.model_copy(update={"room_id": f"pod{pod_index}_{prefix}"})
            steps.append(
                FlotillaStepConfig(
                    name=debate_name,
                    mode="collab",
                    depends_on=list(dict.fromkeys(depends_on)),
                    inputs=debate_inputs,
                    files=[] if stage.blind_wave else shard_files,
                    outputs=[
                        StepOutput(
                            path=f"/outputs/{prefix}_final.json",
                            name=f"{_slug(shard.id)}.json",
                            required=True,
                        )
                    ],
                    participants=participants,
                    board=board,
                    retry=stage.retry,
                )
            )
            for svc in services:
                prev_step_for_peer[svc] = debate_name

        used_roles = {r: roles[r] for r in stage.participant_roles if r in roles}
        return FlotillaTaskConfig(
            metadata={
                "flotilla_stage": stage.name,
                "pod_index": pod_index,
                "shards": [s.id for s in shards],
            },
            environment=TaskEnvironmentSection(
                docker_image=env_spec.docker_image or self.settings.default_image,
                cpus=env_spec.cpus,
                memory_mb=env_spec.memory_mb,
                storage_mb=env_spec.storage_mb,
                workdir=env_spec.workdir,
                env=dict(env_spec.env),
            ),
            execution=execution,
            roles=used_roles,
            steps=steps,
        )

    def build_swarm_task_config(
        self,
        *,
        stage: SwarmStage,
        roles: dict[str, RoleSpec],
        execution: ExecutionConfig,
        env_spec: EnvironmentSpec,
    ) -> FlotillaTaskConfig:
        """Build a `FlotillaTaskConfig` for a pure peer swarm (`SwarmStage`)."""
        normalized_participants: list[CollabParticipant] = []
        for idx, p in enumerate(stage.participants):
            prompt = p.prompt
            if stage.shared_prompt:
                prompt = f"{stage.shared_prompt}\n\n{prompt}" if prompt else stage.shared_prompt
            normalized_participants.append(
                p.model_copy(
                    update={
                        "service": p.service or p.name,
                        "prompt": prompt or f"Collaborate as `{p.name}` in swarm `{stage.name}`.",
                        "leader": p.leader
                        or (idx == 0 and not any(x.leader for x in stage.participants)),
                    }
                )
            )

        used_roles = {
            p.role: roles[p.role]
            for p in normalized_participants
            if p.role is not None and p.role in roles
        }
        swarm_step = FlotillaStepConfig(
            name=stage.name,
            mode="swarm",
            prompt=stage.shared_prompt or f"Pure swarm room `{stage.name}`.",
            participants=normalized_participants,
            board=stage.board.model_copy(update={"room_id": stage.board.room_id or stage.name}),
            outputs=list(stage.outputs),
            retry=stage.retry,
        )
        return FlotillaTaskConfig(
            metadata={"flotilla_stage": stage.name, "kind": "pure_swarm"},
            environment=TaskEnvironmentSection(
                docker_image=env_spec.docker_image or self.settings.default_image,
                cpus=env_spec.cpus,
                memory_mb=env_spec.memory_mb,
                storage_mb=env_spec.storage_mb,
                workdir=env_spec.workdir,
                env=dict(env_spec.env),
            ),
            execution=execution,
            roles=used_roles,
            steps=[swarm_step],
        )

    def compile_stage(
        self,
        *,
        workflow: WorkflowSpec,
        stage: StageSpec,
        output_dir: Path,
        verifier: VerifierSpec | None = None,
        extra_staged_dirs: list[tuple[Path, str]] | None = None,
    ) -> list[Path]:
        """Compile one outer workflow stage into one or more Harbor-valid task directories."""
        env_spec = stage.environment or workflow.environment
        out = Path(output_dir)

        if isinstance(stage, TrialStage):
            if stage.inner_steps:
                cfg = FlotillaTaskConfig(
                    metadata={"flotilla_workflow": workflow.name, "flotilla_stage": stage.name},
                    environment=TaskEnvironmentSection(
                        docker_image=env_spec.docker_image or self.settings.default_image,
                        cpus=env_spec.cpus,
                        memory_mb=env_spec.memory_mb,
                        storage_mb=env_spec.storage_mb,
                        workdir=env_spec.workdir,
                        env=dict(env_spec.env),
                    ),
                    execution=workflow.execution,
                    roles=dict(workflow.roles),
                    pools=dict(stage.inner_pools),
                    steps=list(stage.inner_steps),
                )
                return [
                    self.compile_task_config(
                        cfg,
                        out,
                        env_spec=env_spec,
                        verifier=verifier,
                        extra_staged_dirs=extra_staged_dirs,
                    )
                ]

            prompt_text = stage.prompt
            if prompt_text is None and stage.prompt_file is not None:
                prompt_text = stage.prompt_file.read_text(encoding="utf-8")
            step = FlotillaStepConfig(
                name=stage.name,
                mode="agent",
                role=stage.role,
                prompt=prompt_text or f"Complete stage `{stage.name}`.",
                outputs=list(stage.outputs),
                retry=stage.retry,
            )
            used_roles = {stage.role: workflow.roles[stage.role]} if stage.role else {}
            cfg = FlotillaTaskConfig(
                metadata={
                    "flotilla_workflow": workflow.name,
                    "flotilla_stage": stage.name,
                    "instruction": prompt_text or f"Complete stage `{stage.name}`.",
                },
                environment=TaskEnvironmentSection(
                    docker_image=env_spec.docker_image or self.settings.default_image,
                    cpus=env_spec.cpus,
                    memory_mb=env_spec.memory_mb,
                    storage_mb=env_spec.storage_mb,
                    workdir=env_spec.workdir,
                    env=dict(env_spec.env),
                ),
                execution=workflow.execution,
                roles=used_roles,
                steps=[step],
            )
            return [
                self.compile_task_config(
                    cfg,
                    out,
                    env_spec=env_spec,
                    verifier=verifier,
                    extra_staged_dirs=extra_staged_dirs,
                )
            ]

        if isinstance(stage, MapStage):
            dirs: list[Path] = []
            for idx, item in enumerate(stage.items):
                role_name = item.role or stage.default_role
                prompt_text = item.prompt
                if prompt_text is None and item.prompt_file is not None:
                    prompt_text = item.prompt_file.read_text(encoding="utf-8")
                files = [
                    StepFile(content=text, mount_as=dest, read_only=True)
                    for dest, text in item.files.items()
                ]
                step = FlotillaStepConfig(
                    name=_slug(item.id),
                    mode="agent",
                    role=role_name,
                    prompt=prompt_text or f"Process shard `{item.id}`.",
                    files=files,
                    outputs=list(stage.outputs),
                    retry=stage.retry,
                )
                used_roles = {role_name: workflow.roles[role_name]} if role_name else {}
                cfg = FlotillaTaskConfig(
                    metadata={
                        "flotilla_workflow": workflow.name,
                        "flotilla_stage": stage.name,
                        "shard_id": item.id,
                    },
                    environment=TaskEnvironmentSection(
                        docker_image=env_spec.docker_image or self.settings.default_image,
                        cpus=env_spec.cpus,
                        memory_mb=env_spec.memory_mb,
                        storage_mb=env_spec.storage_mb,
                        workdir=env_spec.workdir,
                        env=dict(env_spec.env),
                    ),
                    execution=workflow.execution,
                    roles=used_roles,
                    steps=[step],
                )
                item_dir = out / f"{idx:03d}-{_slug(item.id)}"
                dirs.append(
                    self.compile_task_config(
                        cfg,
                        item_dir,
                        env_spec=env_spec,
                        verifier=None,
                        extra_staged_dirs=extra_staged_dirs,
                    )
                )
            return dirs

        if isinstance(stage, PodMapStage):
            dirs = []
            batch = stage.shards_per_pod
            for pod_idx, start in enumerate(range(0, len(stage.items), batch)):
                shards = stage.items[start : start + batch]
                cfg = self.build_pod_task_config(
                    stage=stage,
                    pod_index=pod_idx,
                    shards=shards,
                    roles=workflow.roles,
                    execution=workflow.execution,
                    env_spec=env_spec,
                )
                pod_dir = out / f"pod-{pod_idx:03d}"
                dirs.append(
                    self.compile_task_config(
                        cfg,
                        pod_dir,
                        env_spec=env_spec,
                        verifier=None,
                        extra_staged_dirs=extra_staged_dirs,
                    )
                )
            return dirs

        if isinstance(stage, SwarmStage):
            cfg = self.build_swarm_task_config(
                stage=stage,
                roles=workflow.roles,
                execution=workflow.execution,
                env_spec=env_spec,
            )
            return [
                self.compile_task_config(
                    cfg,
                    out,
                    env_spec=env_spec,
                    verifier=verifier,
                    extra_staged_dirs=extra_staged_dirs,
                )
            ]

        if isinstance(stage, CommandStage):
            out.mkdir(parents=True, exist_ok=True)
            script = out / "command.sh"
            script.write_text(
                f"#!/usr/bin/env bash\nset -euo pipefail\n{stage.command}\n", encoding="utf-8"
            )
            script.chmod(0o755)
            return [out]

        if isinstance(stage, LoopStage):
            dirs = []
            for sub in stage.stages:
                dirs.extend(
                    self.compile_stage(
                        workflow=workflow,
                        stage=sub,
                        output_dir=out / _slug(sub.name),
                        verifier=None,
                        extra_staged_dirs=extra_staged_dirs,
                    )
                )
            return dirs

        raise TypeError(f"Unsupported stage type: {type(stage).__name__}")

    def compile_workflow(
        self,
        workflow: WorkflowSpec,
        output_dir: Path,
        *,
        include_verifier: bool | None = None,
    ) -> dict[str, list[Path]]:
        """Compile an entire `WorkflowSpec` into a directory of Harbor-valid stage tasks."""
        plan = workflow.validate_workflow()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Save the normalized workflow spec as TOML alongside compiled tasks
        (out / "workflow.toml").write_text(workflow.model_dump_toml(), encoding="utf-8")

        use_verifier = (
            include_verifier
            if include_verifier is not None
            else (workflow.verifier is not None and workflow.verifier.enabled)
        )
        last_stage = plan.order[-1]

        compiled: dict[str, list[Path]] = {}
        for idx, stage_name in enumerate(plan.order):
            stage = plan.stages_by_name[stage_name]
            stage_out = out / f"{idx:02d}-{_slug(stage_name)}"
            stage_verifier = (
                workflow.verifier if (use_verifier and stage_name == last_stage) else None
            )
            compiled[stage_name] = self.compile_stage(
                workflow=workflow,
                stage=stage,
                output_dir=stage_out,
                verifier=stage_verifier,
            )
        return compiled
