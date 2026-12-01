"""Tests for task.toml DAG validation, GitHub-Actions-style Workflow validation, and isolation."""

from __future__ import annotations

from pathlib import Path

import pytest
from harbor.models.task.config import TaskConfig as HarborTaskConfig

from flotilla.models import (
    AgentSpec,
    CollabParticipant,
    DagCycleError,
    DagIsolationError,
    DagValidationError,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    JobSpec,
    PoolConfig,
    StepInput,
    StepJoinConfig,
    StepOutput,
    Workflow,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_prompts_dag_toml_compatible_with_stock_harbor():
    raw = (EXAMPLES_DIR / "prompts_dag.toml").read_text(encoding="utf-8")
    harbor_cfg = HarborTaskConfig.model_validate_toml(raw)
    assert harbor_cfg.environment.docker_image == "python:3.12-slim"
    assert len(harbor_cfg.steps or []) == 3

    fcfg = FlotillaTaskConfig.model_validate_toml(raw)
    assert fcfg.has_dag_features() is True
    plan = fcfg.plan()
    assert plan.waves == [["blind_sol", "blind_sonnet"], ["reconcile"]]
    assert plan.service_agents == {
        "worker-a": {"sol"},
        "worker-b": {"sonnet"},
        "main": {"sol"},
    }
    dumped = fcfg.model_dump_toml()
    assert FlotillaTaskConfig.model_validate_toml(dumped).plan().waves == plan.waves


def test_cycle_detection():
    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(name="a", depends_on=["b"]),
            FlotillaStepConfig(name="b", depends_on=["a"]),
        ]
    )
    with pytest.raises(DagCycleError):
        cfg.plan()


def test_blind_sibling_isolation_violation_rejected():
    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(
                name="blind_a",
                service="svc-a",
                outputs=[StepOutput(path="/outputs/a.json", name="a.json")],
            ),
            FlotillaStepConfig(
                name="blind_b",
                service="svc-b",
                inputs=[StepInput(from_step="blind_a", path="a.json", mount_as="/inputs/a.json")],
            ),
        ]
    )
    with pytest.raises(DagIsolationError, match="Blind siblings"):
        cfg.plan()


def test_resume_from_cross_service_rejected_unless_load_trajectory():
    cfg = FlotillaTaskConfig(
        agents={"sol": AgentSpec(harness="codex", model="openai/gpt-6.2-sol")},
        steps=[
            FlotillaStepConfig(name="step1", service="worker-a", agent_name="sol"),
            FlotillaStepConfig(
                name="step2",
                service="worker-b",
                agent_name="sol",
                depends_on=["step1"],
                resume_from="step1",
            ),
        ],
    )
    with pytest.raises(DagValidationError, match="across different services"):
        cfg.plan()

    cfg_ok = FlotillaTaskConfig(
        agents={
            "sol": AgentSpec(
                harness="codex",
                model="openai/gpt-6.2-sol",
                load_trajectory="atif",
            )
        },
        steps=cfg.steps,
    )
    assert cfg_ok.plan().order == ["step1", "step2"]


def test_pool_deadlock_detected():
    cfg = FlotillaTaskConfig(
        pools={"workers": PoolConfig(services=["w1", "w2"])},
        steps=[
            FlotillaStepConfig(
                name="crowded_room",
                mode="swarm",
                participants=[
                    CollabParticipant(name="p1", pool="workers"),
                    CollabParticipant(name="p2", pool="workers"),
                    CollabParticipant(name="p3", pool="workers"),
                ],
            )
        ],
    )
    with pytest.raises(DagValidationError, match="Pool deadlock"):
        cfg.plan()


def test_quorum_exceeds_dependencies_rejected():
    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(name="a"),
            FlotillaStepConfig(name="b"),
            FlotillaStepConfig(
                name="merge",
                depends_on=["a", "b"],
                join=StepJoinConfig(mode="quorum", min_succeeded=3),
            ),
        ]
    )
    with pytest.raises(DagValidationError, match="min_succeeded=3"):
        cfg.plan()


def test_github_actions_workflow_example_and_isolation():
    wf = Workflow.from_file(EXAMPLES_DIR / "workflow.yml")
    assert wf.on == ["manual", "pr"]
    plan = wf.validate_workflow()
    assert plan.waves == [["scout"], ["analyze"], ["reconcile"]]

    # YAML and TOML round-trips preserve schema strictly
    assert Workflow.model_validate_yaml(wf.model_dump_yaml()).name == wf.name
    assert Workflow.model_validate_toml(wf.model_dump_toml()).name == wf.name

    # Non-ancestor input reference must raise DagIsolationError
    leaky = Workflow(
        name="leaky",
        jobs={
            "a": JobSpec(prompt="Do A"),
            "b": JobSpec(prompt="Do B", inputs={"/inputs/a": "a:*"}),
        },
    )
    with pytest.raises(DagIsolationError):
        leaky.validate_workflow()
