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
