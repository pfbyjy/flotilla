"""Outer-plane multi-sandbox WorkflowExecutor built on Harbor Trial / TrialQueue.

Orchestrates multi-stage workflows across physically isolated Harbor sandboxes:
- Compiles each stage with upstream artifacts staged read-only into downstream tasks
- Executes `TrialStage`, `MapStage`, `PodMapStage`, `SwarmStage`, `CommandStage`, `LoopStage`
- Enforces outer concurrency caps, item-level retries, and quorum joins
- Skips verifier by default (`VerifierConfig(disable=True)`) for prod execution mode
- Writes a frozen `run-manifest.json` (`WorkflowRunManifest`) ready for `flotilla promote`
"""

from __future__ import annotations

import asyncio
import os
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import (
    AgentConfig as HarborAgentConfig,
)
from harbor.models.trial.config import (
    EnvironmentConfig as HarborEnvConfig,
)
from harbor.models.trial.config import (
    TaskConfig as HarborTrialTaskConfig,
)
from harbor.models.trial.config import (
    TrialConfig,
)
from harbor.models.trial.config import (
    VerifierConfig as HarborVerifierConfig,
)
from harbor.trial.trial import Trial

from flotilla.models.workflow import (
    CommandStage,
    LoopStage,
    MapStage,
    ModelUsageRecord,
    PodMapStage,
    StageRunRecord,
    StageSpec,
    SwarmStage,
    TrialStage,
    WorkflowRunManifest,
    WorkflowSpec,
)
from flotilla.runtime.compiler import FlotillaCompiler
from flotilla.runtime.step_dag import install_flotilla_runtime
from flotilla.runtime.usage import merge_model_usage
from flotilla.settings import FlotillaSettings


@dataclass
class TaskExecutionOutcome:
    """Normalized result returned by a TrialRunner for one Harbor task execution."""

    status: str  # "succeeded" | "failed"
    outputs: dict[str, Path] = field(default_factory=dict)
    trajectory_paths: list[Path] = field(default_factory=list)
    model_usage: dict[str, ModelUsageRecord] = field(default_factory=dict)
    cost_usd: float = 0.0
    error: str | None = None
    trial_dir: Path | None = None


class TrialRunner(Protocol):
    """Protocol for executing a single compiled Harbor task directory."""

    async def run_task(
        self,
        *,
        task_dir: Path,
        trial_dir: Path,
        agent_config: HarborAgentConfig,
        environment_provider: str,
        disable_verifier: bool,
        load_trajectory: str | None = None,
    ) -> TaskExecutionOutcome: ...


class HarborTrialRunner:
    """Default `TrialRunner` executing real Harbor `Trial` instances with Flotilla DAG runtime."""

    def __init__(self, settings: FlotillaSettings | None = None) -> None:
        self.settings = settings or FlotillaSettings()

    async def run_task(
        self,
        *,
        task_dir: Path,
        trial_dir: Path,
        agent_config: HarborAgentConfig,
        environment_provider: str,
        disable_verifier: bool,
        load_trajectory: str | None = None,
    ) -> TaskExecutionOutcome:
        install_flotilla_runtime(self.settings)
        effective_agent = agent_config
        if load_trajectory is not None:
            effective_agent = agent_config.model_copy(update={"load_trajectory": load_trajectory})

        env_type = EnvironmentType(environment_provider)
        trial_config = TrialConfig(
            task=HarborTrialTaskConfig(path=task_dir),
            trials_dir=trial_dir.parent,
            trial_name=trial_dir.name,
            agent=effective_agent,
            environment=HarborEnvConfig(type=env_type),
            verifier=HarborVerifierConfig(disable=disable_verifier),
        )
        trial = await Trial.create(trial_config)
        result = await trial.run()

        usage_map: dict[str, ModelUsageRecord] = {}
        total_cost = 0.0
        if result.agent_result is not None:
            if result.agent_result.model_usage:
                for model_name, mu in result.agent_result.model_usage.items():
                    usage_map[model_name] = ModelUsageRecord(
                        n_input_tokens=mu.n_input_tokens,
                        n_cache_tokens=mu.n_cache_tokens,
                        n_output_tokens=mu.n_output_tokens,
                        cost_usd=mu.cost_usd or 0.0,
                    )
                    total_cost += mu.cost_usd or 0.0
            elif result.agent_result.cost_usd is not None:
                model_key = effective_agent.model_name or effective_agent.name or "default"
                usage_map[model_key] = ModelUsageRecord(
                    n_input_tokens=result.agent_result.n_input_tokens or 0,
                    n_cache_tokens=result.agent_result.n_cache_tokens or 0,
                    n_output_tokens=result.agent_result.n_output_tokens or 0,
                    cost_usd=result.agent_result.cost_usd,
                )
                total_cost = result.agent_result.cost_usd

        outputs: dict[str, Path] = {}
        step_artifacts_dir = trial_dir / "step_artifacts"
        if step_artifacts_dir.is_dir():
            for p in sorted(step_artifacts_dir.rglob("*")):
                if p.is_file():
                    rel = str(p.relative_to(step_artifacts_dir))
                    outputs[rel] = p
                    outputs.setdefault(p.name, p)

        trajectories = [p for p in sorted(trial_dir.rglob("*trajectory*.json")) if p.is_file()]
        err: str | None = None
        if result.exception_info is not None:
            err = (
                f"{result.exception_info.exception_type}: {result.exception_info.exception_message}"
            )
        elif result.agent_stop_reason == "error":
            err = "Agent or DAG step reported error."

        return TaskExecutionOutcome(
            status="failed" if err else "succeeded",
            outputs=outputs,
            trajectory_paths=trajectories,
            model_usage=usage_map,
            cost_usd=round(total_cost, 8),
            error=err,
            trial_dir=trial_dir,
        )


class WorkflowExecutor:
    """Executes a multi-stage `WorkflowSpec` across Harbor sandboxes and writes a run manifest."""

    def __init__(
        self,
        *,
        settings: FlotillaSettings | None = None,
        compiler: FlotillaCompiler | None = None,
        trial_runner: TrialRunner | None = None,
    ) -> None:
        self.settings = settings or FlotillaSettings()
        self.compiler = compiler or FlotillaCompiler(self.settings)
        self.trial_runner = trial_runner or HarborTrialRunner(self.settings)

    def _default_agent_for_role(
        self,
        workflow: WorkflowSpec,
        role_name: str | None,
    ) -> HarborAgentConfig:
        if role_name and role_name in workflow.roles:
            return workflow.roles[role_name].to_harbor_agent_config()
        return HarborAgentConfig(
            name=self.settings.default_agent,
            model_name=self.settings.default_model,
        )

    def _resolve_stage_inputs(
        self,
        stage: StageSpec,
        stage_artifact_dirs: dict[str, Path],
    ) -> list[tuple[Path, str]]:
        """Collect host directories/files from upstream stages to bundle read-only into `stage`."""
        staged: list[tuple[Path, str]] = []
        for inp in stage.inputs:
            src_root = stage_artifact_dirs.get(inp.from_stage)
            if src_root is None or not src_root.exists():
                if not inp.required or stage.join.allow_failed_inputs:
                    continue
                raise FileNotFoundError(
                    f"Stage '{stage.name}' expected artifacts from '{inp.from_stage}', "
                    "but none were staged."
                )
            if inp.artifact == "*":
                staged.append((src_root, inp.mount_as))
            else:
                candidate = src_root / inp.artifact
                if not candidate.exists():
                    matches = list(src_root.rglob(inp.artifact))
                    candidate = matches[0] if matches else candidate
                if not candidate.exists():
                    if not inp.required or stage.join.allow_failed_inputs:
                        continue
                    raise FileNotFoundError(
                        f"Stage '{stage.name}' expected artifact '{inp.artifact}' from "
                        f"'{inp.from_stage}'."
                    )
                staged.append((candidate, inp.mount_as))
        return staged

    @staticmethod
    def _copy_outputs_to_stage_dir(
        outputs: dict[str, Path],
        stage_artifacts_dir: Path,
        prefix: str = "",
    ) -> dict[str, str]:
        stage_artifacts_dir.mkdir(parents=True, exist_ok=True)
        copied: dict[str, str] = {}
        seen_src: set[Path] = set()
        for key, src in outputs.items():
            if not src.exists() or src in seen_src:
                continue
            seen_src.add(src)
            rel_name = f"{prefix}/{src.name}" if prefix else src.name
            dst = stage_artifacts_dir / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
            copied[key] = str(dst)
        return copied

    async def _run_command_stage(
        self,
        *,
        stage: CommandStage,
        run_dir: Path,
        stage_artifacts_dir: Path,
        upstream_artifact_dirs: dict[str, Path],
    ) -> StageRunRecord:
        started_at = datetime.now(UTC)
        stage_artifacts_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update(stage.env)
        env["FLOTILLA_RUN_DIR"] = str(run_dir)
        env["FLOTILLA_ARTIFACTS_DIR"] = str(run_dir / "artifacts")
        env["FLOTILLA_STAGE_OUTPUT_DIR"] = str(stage_artifacts_dir)
        for up_name, up_dir in upstream_artifact_dirs.items():
            safe = "".join(c if c.isalnum() else "_" for c in up_name).upper()
            env[f"FLOTILLA_INPUT_{safe}"] = str(up_dir)

        proc = await asyncio.create_subprocess_shell(
            stage.command,
            cwd=str(stage.cwd or run_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=stage.timeout_sec,
            )
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            finished_at = datetime.now(UTC)
            return StageRunRecord(
                stage_name=stage.name,
                kind=stage.kind,
                status="failed",
                started_at=started_at,
                finished_at=finished_at,
                artifacts_dir=str(stage_artifacts_dir),
                error=f"CommandStage '{stage.name}' timed out after {stage.timeout_sec}s.",
            )

        finished_at = datetime.now(UTC)
        stdout_text = stdout_b.decode("utf-8", errors="replace")
        stderr_text = stderr_b.decode("utf-8", errors="replace")
        (stage_artifacts_dir / "command.stdout.log").write_text(stdout_text, encoding="utf-8")
        (stage_artifacts_dir / "command.stderr.log").write_text(stderr_text, encoding="utf-8")

        if proc.returncode != 0:
            return StageRunRecord(
                stage_name=stage.name,
                kind=stage.kind,
                status="failed",
                started_at=started_at,
                finished_at=finished_at,
                artifacts_dir=str(stage_artifacts_dir),
                error=f"Exit code {proc.returncode}: {stderr_text.strip() or stdout_text.strip()}",
            )

        collected = {
            str(p.relative_to(stage_artifacts_dir)): str(p)
            for p in sorted(stage_artifacts_dir.rglob("*"))
            if p.is_file() and not p.name.startswith("command.std")
        }
        return StageRunRecord(
            stage_name=stage.name,
            kind=stage.kind,
            status="succeeded",
            started_at=started_at,
            finished_at=finished_at,
            artifacts_dir=str(stage_artifacts_dir),
            collected_outputs=collected,
        )

    async def _run_single_stage(
        self,
        *,
        workflow: WorkflowSpec,
        stage: StageSpec,
        run_dir: Path,
        compiled_stage_dir: Path,
        stage_artifacts_dir: Path,
        upstream_artifact_dirs: dict[str, Path],
        upstream_trajectories: dict[str, list[Path]],
        disable_verifier: bool,
    ) -> StageRunRecord:
        if isinstance(stage, CommandStage):
            return await self._run_command_stage(
                stage=stage,
                run_dir=run_dir,
                stage_artifacts_dir=stage_artifacts_dir,
                upstream_artifact_dirs=upstream_artifact_dirs,
            )

        started_at = datetime.now(UTC)
        extra_staged = self._resolve_stage_inputs(stage, upstream_artifact_dirs)
        env_provider = (stage.environment or workflow.environment).provider
        stage_verifier = (
            workflow.verifier if (not disable_verifier and workflow.verifier is not None) else None
        )

        if isinstance(stage, (TrialStage, SwarmStage)):
            task_dirs = self.compiler.compile_stage(
                workflow=workflow,
                stage=stage,
                output_dir=compiled_stage_dir,
                verifier=stage_verifier,
                extra_staged_dirs=extra_staged,
            )
            role_name = stage.role if isinstance(stage, TrialStage) else None
            load_traj: str | None = None
            if isinstance(stage, TrialStage) and stage.load_trajectory_from:
                trajs = upstream_trajectories.get(stage.load_trajectory_from, [])
                if trajs:
                    load_traj = str(trajs[0])

            outcome = await self.trial_runner.run_task(
                task_dir=task_dirs[0],
                trial_dir=run_dir / "trials" / stage.name,
                agent_config=self._default_agent_for_role(workflow, role_name),
                environment_provider=env_provider,
                disable_verifier=disable_verifier,
                load_trajectory=load_traj,
            )
            copied = self._copy_outputs_to_stage_dir(outcome.outputs, stage_artifacts_dir)
            finished_at = datetime.now(UTC)
            return StageRunRecord(
                stage_name=stage.name,
                kind=stage.kind,
                status="succeeded" if outcome.status == "succeeded" else "failed",
                started_at=started_at,
                finished_at=finished_at,
                artifacts_dir=str(stage_artifacts_dir),
                collected_outputs=copied,
                trajectory_paths=[str(p) for p in outcome.trajectory_paths],
                model_usage=outcome.model_usage,
                cost_usd=outcome.cost_usd,
                error=outcome.error,
            )

        if isinstance(stage, (MapStage, PodMapStage)):
            task_dirs = self.compiler.compile_stage(
                workflow=workflow,
                stage=stage,
                output_dir=compiled_stage_dir,
                verifier=None,
                extra_staged_dirs=extra_staged,
            )
            conc = stage.n_concurrent or workflow.execution.n_concurrent_trials
            sem = asyncio.Semaphore(conc)

            async def _run_item(idx: int, task_dir: Path) -> tuple[str, TaskExecutionOutcome]:
                slug = task_dir.name
                role_name: str | None = None
                if isinstance(stage, MapStage):
                    role_name = stage.items[idx].role or stage.default_role
                elif isinstance(stage, PodMapStage):
                    role_name = stage.participant_roles[0]

                async with sem:
                    outcome = await self.trial_runner.run_task(
                        task_dir=task_dir,
                        trial_dir=run_dir / "trials" / f"{stage.name}__{slug}",
                        agent_config=self._default_agent_for_role(workflow, role_name),
                        environment_provider=env_provider,
                        disable_verifier=True,
                    )
                    return slug, outcome

            results = await asyncio.gather(*(_run_item(i, td) for i, td in enumerate(task_dirs)))

            all_copied: dict[str, str] = {}
            all_trajs: list[str] = []
            usage_maps: list[dict[str, ModelUsageRecord]] = []
            sub_records: list[dict[str, Any]] = []
            succeeded_count = 0
            errors: list[str] = []

            for slug, outcome in results:
                sub_records.append(
                    {
                        "id": slug,
                        "status": outcome.status,
                        "cost_usd": outcome.cost_usd,
                        "error": outcome.error,
                    }
                )
                usage_maps.append(outcome.model_usage)
                all_trajs.extend(str(p) for p in outcome.trajectory_paths)
                if outcome.status == "succeeded":
                    succeeded_count += 1
                    all_copied.update(
                        self._copy_outputs_to_stage_dir(
                            outcome.outputs,
                            stage_artifacts_dir,
                            prefix=slug,
                        )
                    )
                else:
                    errors.append(f"{slug}: {outcome.error}")

            merged_usage, total_cost = merge_model_usage(*usage_maps)
            min_req = stage.min_succeeded if stage.min_succeeded is not None else len(task_dirs)
            ok = succeeded_count >= min_req
            finished_at = datetime.now(UTC)
            return StageRunRecord(
                stage_name=stage.name,
                kind=stage.kind,
                status="succeeded" if ok else "failed",
                started_at=started_at,
                finished_at=finished_at,
                artifacts_dir=str(stage_artifacts_dir),
                collected_outputs=all_copied,
                trajectory_paths=all_trajs,
                model_usage=merged_usage,
                cost_usd=total_cost,
                error=None
                if ok
                else f"Only {succeeded_count}/{len(task_dirs)} succeeded (need {min_req}): "
                + "; ".join(errors[:3]),
                sub_records=sub_records,
            )

        if isinstance(stage, LoopStage):
            loop_artifacts_dir = stage_artifacts_dir
            loop_artifacts_dir.mkdir(parents=True, exist_ok=True)
            usage_maps = []
            all_trajs = []
            sub_records = []
            local_upstream = dict(upstream_artifact_dirs)
            local_trajs = dict(upstream_trajectories)
            last_error: str | None = None

            for iteration in range(1, stage.max_iterations + 1):
                iter_dir = loop_artifacts_dir / f"iter-{iteration:02d}"
                iter_failed = False
                for sub in stage.stages:
                    sub_rec = await self._run_single_stage(
                        workflow=workflow,
                        stage=sub,
                        run_dir=run_dir,
                        compiled_stage_dir=compiled_stage_dir / f"iter-{iteration:02d}" / sub.name,
                        stage_artifacts_dir=iter_dir / sub.name,
                        upstream_artifact_dirs=local_upstream,
                        upstream_trajectories=local_trajs,
                        disable_verifier=True,
                    )
                    usage_maps.append(sub_rec.model_usage)
                    all_trajs.extend(sub_rec.trajectory_paths)
                    sub_records.append(
                        {
                            "iteration": iteration,
                            "stage": sub.name,
                            "status": sub_rec.status,
                            "error": sub_rec.error,
                        }
                    )
                    if sub_rec.artifacts_dir:
                        local_upstream[sub.name] = Path(sub_rec.artifacts_dir)
                    if sub_rec.trajectory_paths:
                        local_trajs[sub.name] = [Path(p) for p in sub_rec.trajectory_paths]
                    if sub_rec.status != "succeeded":
                        iter_failed = True
                        last_error = sub_rec.error
                        break

                if iter_failed:
                    break

                if stage.stop_command:
                    check_env = {
                        **os.environ,
                        "FLOTILLA_ITERATION": str(iteration),
                        "FLOTILLA_ITER_DIR": str(iter_dir),
                    }
                    proc = await asyncio.create_subprocess_shell(
                        stage.stop_command,
                        cwd=str(run_dir),
                        env=check_env,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    await proc.communicate()
                    if proc.returncode == 0:
                        break

            merged_usage, total_cost = merge_model_usage(*usage_maps)
            collected = {
                str(p.relative_to(loop_artifacts_dir)): str(p)
                for p in sorted(loop_artifacts_dir.rglob("*"))
                if p.is_file()
            }
            finished_at = datetime.now(UTC)
            return StageRunRecord(
                stage_name=stage.name,
                kind=stage.kind,
                status="failed" if last_error else "succeeded",
                started_at=started_at,
                finished_at=finished_at,
                artifacts_dir=str(loop_artifacts_dir),
                collected_outputs=collected,
                trajectory_paths=all_trajs,
                model_usage=merged_usage,
                cost_usd=total_cost,
                error=last_error,
                sub_records=sub_records,
            )

        raise TypeError(f"Unsupported stage type: {type(stage).__name__}")

    async def run(
        self,
        workflow: WorkflowSpec,
        *,
        run_dir: Path | None = None,
        verify: bool | None = None,
    ) -> WorkflowRunManifest:
        """Execute all outer stages of `workflow` and persist `run-manifest.json`."""
        plan = workflow.validate_workflow()
        run_id = (
            f"{workflow.name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
        )
        effective_run_dir = (
            Path(run_dir) if run_dir is not None else (self.settings.jobs_dir / run_id)
        ).resolve()
        compiled_dir = effective_run_dir / "compiled"
        artifacts_root = effective_run_dir / "artifacts"
        effective_run_dir.mkdir(parents=True, exist_ok=True)
        compiled_dir.mkdir(parents=True, exist_ok=True)
        artifacts_root.mkdir(parents=True, exist_ok=True)

        # Save original TOML spec into the run directory for auditability
        (effective_run_dir / "workflow.toml").write_text(
            workflow.model_dump_toml(), encoding="utf-8"
        )

        # Production execution skips verification by default unless explicitly requested
        if verify is not None:
            disable_verifier = not verify
        elif workflow.verifier is not None and workflow.verifier.enabled:
            disable_verifier = False
        else:
            disable_verifier = self.settings.disable_verifier_by_default

        stage_records: dict[str, StageRunRecord] = {}
        stage_artifact_dirs: dict[str, Path] = {}
        stage_trajectories: dict[str, list[Path]] = {}
        succeeded: set[str] = set()
        failed: set[str] = set()

        for wave_idx, wave in enumerate(plan.waves):
            runnable: list[StageSpec] = []
            for stage_name in wave:
                stage = plan.stages_by_name[stage_name]
                deps = stage.depends_on
                if not deps:
                    can_run = True
                elif stage.join.mode == "quorum":
                    min_req = stage.join.min_succeeded or len(deps)
                    can_run = sum(1 for d in deps if d in succeeded) >= min_req
                else:
                    can_run = all(d in succeeded for d in deps)

                if not can_run:
                    now = datetime.now(UTC)
                    stage_records[stage_name] = StageRunRecord(
                        stage_name=stage_name,
                        kind=stage.kind,
                        status="skipped",
                        started_at=now,
                        finished_at=now,
                        error="Skipped because upstream dependencies did not meet join policy.",
                    )
                    failed.add(stage_name)
                else:
                    runnable.append(stage)

            if not runnable:
                continue

            is_last_wave = wave_idx == len(plan.waves) - 1
            wave_results = await asyncio.gather(
                *(
                    self._run_single_stage(
                        workflow=workflow,
                        stage=stage,
                        run_dir=effective_run_dir,
                        compiled_stage_dir=compiled_dir / stage.name,
                        stage_artifacts_dir=artifacts_root / stage.name,
                        upstream_artifact_dirs=dict(stage_artifact_dirs),
                        upstream_trajectories=dict(stage_trajectories),
                        disable_verifier=(disable_verifier or not is_last_wave),
                    )
                    for stage in runnable
                )
            )
            for rec in wave_results:
                stage_records[rec.stage_name] = rec
                if rec.artifacts_dir:
                    stage_artifact_dirs[rec.stage_name] = Path(rec.artifacts_dir)
                if rec.trajectory_paths:
                    stage_trajectories[rec.stage_name] = [Path(p) for p in rec.trajectory_paths]
                if rec.status == "succeeded":
                    succeeded.add(rec.stage_name)
                else:
                    failed.add(rec.stage_name)

        merged_usage, total_cost = merge_model_usage(
            *(rec.model_usage for rec in stage_records.values())
        )
        if not failed:
            overall_status = "succeeded"
        elif succeeded:
            overall_status = "partial"
        else:
            overall_status = "failed"

        manifest = WorkflowRunManifest(
            run_id=run_id,
            workflow_name=workflow.name,
            run_dir=str(effective_run_dir),
            compiled_dir=str(compiled_dir),
            verifier_skipped=disable_verifier,
            spec=workflow,
            stages=stage_records,
            model_usage=merged_usage,
            total_cost_usd=total_cost,
            status=overall_status,  # type: ignore[arg-type]
        )
        manifest.save(effective_run_dir / "run-manifest.json")
        return manifest
