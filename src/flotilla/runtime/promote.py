"""Prod-to-Eval promotion: freeze any production Harbor run into a reproducible eval task.

Because Flotilla runs production workflows inside Harbor sandboxes with recorded specs,
assets, staged inputs, and ATIF trajectories, promoting a production run to an eval task
simply freezes those exact inputs + environment + prompts and attaches a verifier.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from harbor.models.task.task import Task

from flotilla.models.dag import FlotillaTaskConfig, TaskVerifierSection
from flotilla.models.workflow import (
    CommandStage,
    VerifierSpec,
    WorkflowRunManifest,
)
from flotilla.runtime.compiler import FlotillaCompiler, write_verifier
from flotilla.settings import FlotillaSettings


def promote_run_to_eval(
    *,
    run_dir: Path,
    output_dir: Path,
    verifier: VerifierSpec,
    stage_name: str | None = None,
    settings: FlotillaSettings | None = None,
) -> Path:
    """Turn a completed production Flotilla run into a self-contained Harbor eval task.

    Args:
        run_dir: Directory of a previous production run containing `run-manifest.json`.
        output_dir: Destination directory for the new Harbor eval task.
        verifier: Verifier script, inline script, or required-artifact / JSON Schema spec.
        stage_name: Specific stage to promote. Defaults to the final non-command stage
            (or the only stage in a single-stage workflow).
        settings: Optional FlotillaSettings.

    Returns:
        Path to the newly created eval task directory (validated via `Task.is_valid_dir(..., disable_verification=False)`).
    """
    run_path = Path(run_dir).resolve()
    manifest_path = run_path / "run-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot promote '{run_path}': missing run-manifest.json.")

    manifest = WorkflowRunManifest.load(manifest_path)
    plan = manifest.spec.validate_workflow()

    # Pick target stage (default: final non-command stage in topological order)
    if stage_name is not None:
        if stage_name not in plan.stages_by_name:
            raise ValueError(
                f"Stage '{stage_name}' not found in workflow '{manifest.workflow_name}'. "
                f"Available stages: {plan.order}"
            )
        target_stage = plan.stages_by_name[stage_name]
    else:
        non_cmd = [
            name for name in plan.order if not isinstance(plan.stages_by_name[name], CommandStage)
        ]
        if not non_cmd:
            raise ValueError(
                f"Workflow '{manifest.workflow_name}' has no agent/swarm stages to promote."
            )
        target_stage = plan.stages_by_name[non_cmd[-1]]

    out = Path(output_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # Freeze upstream artifacts that existed during the production run so eval replay is deterministic
    frozen_inputs: list[tuple[Path, str]] = []
    for inp in target_stage.inputs:
        up_rec = manifest.stages.get(inp.from_stage)
        if up_rec and up_rec.artifacts_dir:
            up_dir = Path(up_rec.artifacts_dir)
            if up_dir.exists():
                if inp.artifact == "*":
                    frozen_inputs.append((up_dir, inp.mount_as))
                else:
                    cand = up_dir / inp.artifact
                    if not cand.exists():
                        matches = list(up_dir.rglob(inp.artifact))
                        cand = matches[0] if matches else cand
                    if cand.exists():
                        frozen_inputs.append((cand, inp.mount_as))

    # Re-compile the target stage with frozen inputs and the attached verifier
    compiler = FlotillaCompiler(settings or FlotillaSettings())
    enabled_verifier = verifier.model_copy(update={"enabled": True})
    compiled_dirs = compiler.compile_stage(
        workflow=manifest.spec,
        stage=target_stage,
        output_dir=out,
        verifier=enabled_verifier,
        extra_staged_dirs=frozen_inputs,
    )

    # For fan-out stages that emit subdirectories, promote the first task into out directly
    # or ensure every emitted task gets the verifier attached.
    if len(compiled_dirs) == 1 and compiled_dirs[0] == out:
        target_dirs = [out]
    else:
        target_dirs = compiled_dirs
        for td in target_dirs:
            write_verifier(td, enabled_verifier)

    for td in target_dirs:
        cfg_path = td / "task.toml"
        cfg = FlotillaTaskConfig.from_toml_file(cfg_path)
        cfg.verifier = TaskVerifierSection(
            timeout_sec=enabled_verifier.timeout_sec,
            disable=False,
        )
        cfg.metadata.update(
            {
                "promoted_from_run_id": manifest.run_id,
                "promoted_from_workflow": manifest.workflow_name,
                "promoted_stage": target_stage.name,
                "promoted_at": datetime.now(UTC).isoformat(),
                "baseline_cost_usd": manifest.total_cost_usd,
            }
        )
        cfg_path.write_text(cfg.model_dump_toml(), encoding="utf-8")

        if not Task.is_valid_dir(td, disable_verification=False):
            raise RuntimeError(
                f"Promoted eval task at '{td}' failed Harbor Task.is_valid_dir("
                "disable_verification=False)."
            )

    # Record provenance + reference trajectories for side-by-side comparison against the prod run
    stage_rec = manifest.stages.get(target_stage.name)
    provenance = {
        "promoted_from_run_id": manifest.run_id,
        "source_run_dir": str(run_path),
        "workflow_name": manifest.workflow_name,
        "promoted_stage": target_stage.name,
        "promoted_at": datetime.now(UTC).isoformat(),
        "baseline_status": manifest.status,
        "baseline_cost_usd": manifest.total_cost_usd,
        "baseline_model_usage": {k: v.model_dump() for k, v in manifest.model_usage.items()},
        "reference_trajectories": stage_rec.trajectory_paths if stage_rec else [],
        "frozen_inputs": [mount for _, mount in frozen_inputs],
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )

    return out
