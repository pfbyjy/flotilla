"""Tests for Harbor compilation, all 8 patterns, WorkflowExecutor, and Prod -> Eval promotion."""

from __future__ import annotations

import json
from pathlib import Path

from harbor.models.task.task import Task
from harbor.models.trial.config import AgentConfig as HarborAgentConfig

from flotilla.models import (
    ExecutionConfig,
    FlotillaTaskConfig,
    ModelUsageRecord,
    RoleSpec,
    ShardItem,
    VerifierSpec,
    WorkflowRunManifest,
)
from flotilla.patterns import PATTERN_CATALOG, sample_workflow_for_pattern, sharded_debate
from flotilla.runtime import (
    FlotillaCompiler,
    TaskExecutionOutcome,
    WorkflowExecutor,
    promote_run_to_eval,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_compile_prompts_only_dag_without_dockerfile_or_verifier(tmp_path: Path):
    cfg = FlotillaTaskConfig.from_toml_file(EXAMPLES_DIR / "prompts_dag.toml")
    # Single-container prompts-only variant
    single = cfg.model_copy(
        update={"steps": [s.model_copy(update={"service": "main"}) for s in cfg.steps]}
    )
    compiler = FlotillaCompiler()
    out = compiler.compile_task_config(single, tmp_path / "compiled")

    assert (out / "task.toml").is_file()
    assert not (out / "environment").exists()  # Zero Dockerfile / compose!
    assert not (out / "tests").exists()  # Zero dummy verifier!
    assert Task.is_valid_dir(out, disable_verification=True) is True


def test_compile_all_builtin_patterns_valid_in_harbor(tmp_path: Path):
    compiler = FlotillaCompiler()
    for name in PATTERN_CATALOG:
        wf = sample_workflow_for_pattern(name)
        compiled = compiler.compile_workflow(wf, tmp_path / name)
        assert compiled
        for stage_name, paths in compiled.items():
            for p in paths:
                if (p / "task.toml").is_file():
                    assert Task.is_valid_dir(p, disable_verification=True), (
                        f"Pattern '{name}' stage '{stage_name}' dir '{p}' invalid in Harbor!"
                    )


def test_sharded_debate_batches_into_warm_pods(tmp_path: Path):
    wf = sharded_debate(
        name="swarm8",
        shards=[ShardItem(id=f"sec-{i}", prompt=f"Audit {i}") for i in range(11)],
        roles={
            "sol": RoleSpec(agent="codex", model="openai/gpt-6.2-sol"),
            "sonnet": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
        },
        participant_roles=["sol", "sonnet"],
        editor_role="sol",
        shards_per_pod=3,
        include_scout=True,
    )
    compiler = FlotillaCompiler()
    compiled = compiler.compile_workflow(wf, tmp_path / "swarm8")
    # 11 shards / 3 per pod = 4 warm pods!
    pod_dirs = compiled["specialist_pods"]
    assert len(pod_dirs) == 4
    # First pod has 3 shards x (2 blind + 1 debate) = 9 steps with resume_from links
    pod0_cfg = FlotillaTaskConfig.from_toml_file(pod_dirs[0] / "task.toml")
    assert len(pod0_cfg.steps) == 9
    assert pod0_cfg.steps[2].mode == "collab"
    assert pod0_cfg.steps[3].resume_from == pod0_cfg.steps[2].name
    # host_relay compose file has zero shared board volumes
    compose_text = (pod_dirs[0] / "environment" / "docker-compose.yaml").read_text()
    assert "volumes:" not in compose_text


class FakeTrialRunner:
    """Deterministic TrialRunner simulating Harbor sandboxes for outer WorkflowExecutor tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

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
        trial_dir.mkdir(parents=True, exist_ok=True)
        self.calls.append(
            {
                "task_dir": task_dir,
                "agent": agent_config.name,
                "model": agent_config.model_name,
                "disable_verifier": disable_verifier,
                "load_trajectory": load_trajectory,
            }
        )
        cfg = FlotillaTaskConfig.from_toml_file(task_dir / "task.toml")
        stage = cfg.metadata.get("flotilla_stage", "unknown")

        out_dir = trial_dir / "fake_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, Path] = {}

        if stage == "scout":
            p = out_dir / "task-map.md"
            p.write_text("# Task Map\nKey files: app.py\n", encoding="utf-8")
            outputs["task-map.md"] = p
        elif stage == "specialist_pods":
            pod_idx = cfg.metadata.get("pod_index", 0)
            p = out_dir / f"pod_{pod_idx}.json"
            p.write_text(
                json.dumps({"pod": pod_idx, "findings": [f"bug-{pod_idx}"]}), encoding="utf-8"
            )
            outputs[p.name] = p
        elif stage == "chief_editor":
            # Verify deterministic CommandStage output was bundled into environment/_flotilla_assets!
            assets_dir = task_dir / "environment" / "_flotilla_assets"
            merged_files = list(assets_dir.glob("*merged_shards.json"))
            assert len(merged_files) == 1
            merged_data = json.loads(merged_files[0].read_text(encoding="utf-8"))
            assert len(merged_data) == 2
            p = out_dir / "final_report.json"
            p.write_text(
                json.dumps({"verified_bugs": ["bug-0", "bug-1"], "source_count": len(merged_data)}),
                encoding="utf-8",
            )
            outputs["final_report.json"] = p

        traj = trial_dir / "trajectory.json"
        traj.write_text(json.dumps({"schema_version": "ATIF-v1.7", "steps": []}), encoding="utf-8")

        model_key = agent_config.model_name or "default"
        return TaskExecutionOutcome(
            status="succeeded",
            outputs=outputs,
            trajectory_paths=[traj],
            model_usage={
                model_key: ModelUsageRecord(n_input_tokens=500, n_output_tokens=100, cost_usd=0.4)
            },
            cost_usd=0.4,
            trial_dir=trial_dir,
        )


async def test_executor_end_to_end_and_promote_prod_to_eval(tmp_path: Path):
    wf = sharded_debate(
        name="qa-prod-run",
        shards=[
            ShardItem(id="auth", prompt="Audit auth"),
            ShardItem(id="queue", prompt="Audit queue"),
            ShardItem(id="storage", prompt="Audit storage"),
            ShardItem(id="cli", prompt="Audit cli"),
        ],
        roles={
            "sol": RoleSpec(agent="codex", model="openai/gpt-6.2-sol"),
            "sonnet": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
        },
        participant_roles=["sol", "sonnet"],
        editor_role="sol",
        shards_per_pod=2,
        include_scout=True,
        execution=ExecutionConfig(disable_verifier=True),
    )

    fake_runner = FakeTrialRunner()
    executor = WorkflowExecutor(trial_runner=fake_runner)
    run_dir = tmp_path / "prod_run"
    manifest = await executor.run(wf, run_dir=run_dir)

    assert manifest.status == "succeeded"
    assert manifest.verifier_skipped is True
    assert all(c["disable_verifier"] is True for c in fake_runner.calls)
    assert set(manifest.stages.keys()) == {
        "scout",
        "specialist_pods",
        "merge_shards",
        "chief_editor",
    }
    assert manifest.stages["merge_shards"].kind == "command"
    assert manifest.stages["merge_shards"].cost_usd == 0.0
    assert (run_dir / "run-manifest.json").is_file()
    assert WorkflowRunManifest.load(run_dir / "run-manifest.json").total_cost_usd > 0

    # Now promote this production run to a Harbor eval task!
    eval_dir = promote_run_to_eval(
        run_dir=run_dir,
        output_dir=tmp_path / "promoted_eval",
        verifier=VerifierSpec(
            required_artifacts=["/outputs/final_report.json"],
            json_schemas={
                "/outputs/final_report.json": {
                    "type": "object",
                    "required": ["verified_bugs"],
                }
            },
        ),
    )

    assert Task.is_valid_dir(eval_dir, disable_verification=False) is True
    assert (eval_dir / "tests" / "test.sh").is_file()
    assert (eval_dir / "provenance.json").is_file()
    # Frozen merged_shards.json from the prod run is baked into the eval environment!
    frozen = list((eval_dir / "environment" / "_flotilla_assets").glob("*merged_shards.json"))
    assert len(frozen) == 1
    eval_cfg = FlotillaTaskConfig.from_toml_file(eval_dir / "task.toml")
    assert eval_cfg.verifier.disable is False
    assert eval_cfg.metadata["promoted_from_run_id"] == manifest.run_id
