"""Prod-to-Eval promotion: freeze any node from a production `RunManifest` into a Harbor eval task.

Safety guarantees:
- Rejects `--out` overlapping with `run_dir` so promotion can never delete the source run.
- Builds and validates in a temporary staging directory before atomically replacing `output_dir`.
- Prefers the run-time task snapshot (`snapshot_task_dir`) over a mutable source checkout.
- Fails loudly if any recorded runtime input snapshot is missing instead of silently skipping.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harbor.models.task.task import Task

from flotilla.models.dag import FlotillaTaskConfig, TaskVerifierSection
from flotilla.models.run import NodeRecord, RunManifest, VerifierSpec
from flotilla.runtime.compiler import FlotillaCompiler, sanitize_task_config_secrets, write_verifier
from flotilla.settings import FlotillaSettings


def _select_node(manifest: RunManifest, node_name: str | None) -> NodeRecord:
    if node_name is not None:
        return manifest.get_node(node_name)
    candidates = [
        n
        for n in manifest.nodes
        if n.status != "skipped" and n.metadata.get("mode") != "host_command"
    ]
    if not candidates:
        raise ValueError(f"Run '{manifest.run_id}' has no promotable nodes.")
    return candidates[-1]


def _ensure_non_overlapping(run_path: Path, out_path: Path) -> None:
    if out_path == run_path or run_path in out_path.parents or out_path in run_path.parents:
        raise ValueError(
            f"Refusing to promote into '{out_path}' because it overlaps with source run "
            f"directory '{run_path}'."
        )


def promote_run_to_eval(
    *,
    run_dir: Path,
    output_dir: Path,
    verifier: VerifierSpec,
    node_name: str | None = None,
    settings: FlotillaSettings | None = None,
) -> Path:
    """Freeze a recorded production node into a self-contained, immutable Harbor eval task."""
    run_path = Path(run_dir).resolve()
    manifest_path = run_path / "run-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot promote '{run_path}': missing run-manifest.json.")

    out = Path(output_dir).resolve()
    _ensure_non_overlapping(run_path, out)

    manifest = RunManifest.load(manifest_path)
    node = _select_node(manifest, node_name)

    enabled_verifier = verifier.model_copy(update={"enabled": True})
    frozen_inputs: list[tuple[Path, str]] = []
    for mount_as, snap_path_str in node.staged_inputs.items():
        snap = Path(snap_path_str)
        if not snap.exists():
            raise FileNotFoundError(
                f"Cannot promote node '{node.name}': recorded input snapshot '{snap}' "
                f"(for '{mount_as}') is missing."
            )
        frozen_inputs.append((snap, mount_as))

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flotilla_promote_", dir=out.parent) as tmp_parent:
        staged = Path(tmp_parent) / "eval_task"
        staged.mkdir(parents=True, exist_ok=True)

        if node.kind == "harbor_task":
            src_dir_str = node.snapshot_task_dir or node.source_task_dir
            if not src_dir_str or not Path(src_dir_str).is_dir():
                raise FileNotFoundError(
                    f"Cannot promote harbor_task node '{node.name}': snapshot directory missing."
                )
            shutil.copytree(Path(src_dir_str), staged, dirs_exist_ok=True)
            write_verifier(staged, enabled_verifier)
            cfg_path = staged / "task.toml"
            cfg = sanitize_task_config_secrets(FlotillaTaskConfig.from_toml_file(cfg_path))
            cfg.verifier = TaskVerifierSection(
                timeout_sec=enabled_verifier.timeout_sec,
                disable=False,
            )
            cfg.metadata.update(
                {
                    "promoted_from_run_id": manifest.run_id,
                    "promoted_node": node.name,
                    "promoted_at": datetime.now(UTC).isoformat(),
                    "baseline_cost_usd": node.cost_usd,
                }
            )
            cfg_path.write_text(cfg.model_dump_toml(), encoding="utf-8")
        else:
            if not node.task_toml:
                raise ValueError(
                    f"Node '{node.name}' (kind={node.kind}) has no recorded task_toml to promote."
                )
            cfg = FlotillaTaskConfig.model_validate_toml(node.task_toml)
            frozen_targets = {mount_as for _, mount_as in frozen_inputs}
            cleaned_steps = [
                step.model_copy(
                    update={"files": [f for f in step.files if f.mount_as not in frozen_targets]}
                )
                for step in cfg.steps
            ]
            cfg = sanitize_task_config_secrets(
                cfg.model_copy(
                    update={
                        "steps": cleaned_steps,
                        "metadata": {
                            **cfg.metadata,
                            "promoted_from_run_id": manifest.run_id,
                            "promoted_from_run": manifest.name,
                            "promoted_node": node.name,
                            "promoted_at": datetime.now(UTC).isoformat(),
                            "baseline_cost_usd": node.cost_usd,
                        },
                    }
                )
            )
            compiler = FlotillaCompiler(settings or FlotillaSettings())
            compiler.compile_task_config(
                cfg,
                staged,
                env_spec=node.environment,
                verifier=enabled_verifier,
                extra_staged_dirs=frozen_inputs,
            )

        if not Task.is_valid_dir(staged, disable_verification=False):
            raise RuntimeError(
                "Promoted eval task failed Harbor Task.is_valid_dir(disable_verification=False)."
            )

        provenance = {
            "promoted_from_run_id": manifest.run_id,
            "source_run_dir": str(run_path),
            "run_name": manifest.name,
            "promoted_node": node.name,
            "node_kind": node.kind,
            "promoted_at": datetime.now(UTC).isoformat(),
            "baseline_status": node.status,
            "baseline_cost_usd": node.cost_usd,
            "baseline_rewards": node.rewards,
            "baseline_model_usage": {k: v.model_dump() for k, v in node.model_usage.items()},
            "reference_trajectories": node.trajectory_paths,
            "reference_transcript": node.transcript_path,
            "frozen_inputs": [mount for _, mount in frozen_inputs],
        }
        (staged / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

        # Atomic replacement only AFTER staging & Harbor validation succeeded!
        if out.exists():
            shutil.rmtree(out)
        shutil.move(str(staged), str(out))

    return out


async def run_eval_from_run(
    *,
    run_dir: Path,
    verifier: VerifierSpec,
    eval_run_dir: Path | None = None,
    node_name: str | None = None,
    agent_override_model: str | None = None,
    agent_override_harness: str | None = None,
    agent_override_import_path: str | None = None,
    environment_provider: str | None = None,
    settings: FlotillaSettings | None = None,
    backend: Any = None,
) -> dict[str, Any]:
    """Run a 1-step Harbor eval directly from a recorded production run (zero manual promote/pull)."""
    from flotilla.models.agents import AgentSpec
    from flotilla.run import Flotilla

    run_path = Path(run_dir).resolve()
    manifest = RunManifest.load(run_path / "run-manifest.json")
    node = _select_node(manifest, node_name)

    with tempfile.TemporaryDirectory(prefix="flotilla_eval_task_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        eval_task_dir = promote_run_to_eval(
            run_dir=run_path,
            output_dir=tmp_path / "task",
            verifier=verifier,
            node_name=node.name,
            settings=settings,
        )

        # Resolve the eval agent: either explicit override or the prod task's recorded primary agent.
        eval_agent: AgentSpec | None = None
        cfg_path = eval_task_dir / "task.toml"
        task_cfg = FlotillaTaskConfig.from_toml_file(cfg_path) if cfg_path.is_file() else None
        if agent_override_model or agent_override_harness or agent_override_import_path:
            eff_harness = agent_override_harness
            eff_import = agent_override_import_path
            if eff_harness is None and eff_import is None:
                if task_cfg and task_cfg.agents:
                    first_spec = next(iter(task_cfg.agents.values()))
                    eff_harness = first_spec.harness
                    eff_import = first_spec.import_path
                else:
                    fallback_h = node.harness or (
                        settings.default_harness if settings is not None else "codex"
                    )
                    if ":" in fallback_h:
                        eff_import = fallback_h
                    else:
                        eff_harness = fallback_h
            eval_agent = AgentSpec(
                harness=eff_harness,
                import_path=eff_import,
                model=agent_override_model or node.model,
            )
            if task_cfg is not None and task_cfg.agents:
                patched_agents = {}
                for k, spec in task_cfg.agents.items():
                    upd: dict[str, Any] = {}
                    if agent_override_model:
                        upd["model"] = agent_override_model
                    if agent_override_import_path:
                        upd["import_path"] = agent_override_import_path
                        upd["harness"] = None
                    elif agent_override_harness:
                        upd["harness"] = agent_override_harness
                        upd["import_path"] = None
                    patched_agents[k] = spec.model_copy(update=upd)
                task_cfg = task_cfg.model_copy(update={"agents": patched_agents})
                cfg_path.write_text(task_cfg.model_dump_toml(), encoding="utf-8")
        elif task_cfg is not None and task_cfg.agents:
            eval_agent = next(iter(task_cfg.agents.values()))

        provider = environment_provider or node.environment.provider
        dest_run_dir = (
            Path(eval_run_dir).resolve() if eval_run_dir is not None else (tmp_path / "run")
        )
        async with Flotilla.run(
            f"eval-{node.name}",
            run_dir=dest_run_dir,
            settings=settings,
            backend=backend,
            verify=True,
        ) as r:
            res = await r.harbor_task(
                eval_task_dir,
                name=node.name,
                agent=eval_agent,
                environment_provider=provider,
                verify=True,
            )

    rewards = res.rewards or {}
    primary_reward = rewards.get("reward")
    if primary_reward is None and rewards:
        primary_reward = next(iter(rewards.values()))
    passed = bool(res.ok and primary_reward is not None and float(primary_reward) > 0.0)
    cost_delta = round(res.cost_usd - node.cost_usd, 8)
    return {
        "source_run_id": manifest.run_id,
        "node": node.name,
        "status": "succeeded" if res.ok else "failed",
        "passed": passed,
        "rewards": rewards,
        "cost_usd": res.cost_usd,
        "baseline_cost_usd": node.cost_usd,
        "cost_delta_usd": cost_delta,
        "model": agent_override_model or node.model,
        "harness": agent_override_harness or agent_override_import_path or node.harness,
        "outputs": sorted(res.record.outputs.keys()),
        "error": res.record.error,
    }
