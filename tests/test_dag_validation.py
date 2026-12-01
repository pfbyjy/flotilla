"""Tests for DAG validation, blind-wave isolation, roles, pools, and Harbor task.toml compat."""

from __future__ import annotations

from pathlib import Path

import pytest
from harbor.models.task.config import TaskConfig as HarborTaskConfig

from flotilla.models import (
    CollabParticipant,
    DagCycleError,
    DagIsolationError,
    DagValidationError,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    PoolConfig,
    RoleSpec,
    StageInput,
    StepInput,
    StepJoinConfig,
    StepOutput,
    TrialStage,
    WorkflowSpec,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_prompts_dag_toml_compatible_with_stock_harbor():
    raw = (EXAMPLES_DIR / "prompts_dag.toml").read_text(encoding="utf-8")
    # Stock Harbor parses our extended task.toml cleanly
    harbor_cfg = HarborTaskConfig.model_validate_toml(raw)
    assert harbor_cfg.environment.docker_image == "python:3.12-slim"
    assert len(harbor_cfg.steps or []) == 3

    # Flotilla validates DAG, isolation, roles, and per-service installs
    fcfg = FlotillaTaskConfig.model_validate_toml(raw)
    assert fcfg.has_dag_features() is True
    plan = fcfg.plan()
    assert plan.waves == [["blind_proposer", "blind_critic"], ["reconcile"]]
    assert plan.service_roles == {
        "worker-a": {"proposer"},
        "worker-b": {"critic"},
        "main": {"proposer"},
    }
    # Round-trip back to TOML cleanly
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
                # Attempting to read sibling blind_a without depending on it!
                inputs=[StepInput(from_step="blind_a", path="a.json", mount_as="/inputs/a.json")],
            ),
        ]
    )
    with pytest.raises(DagIsolationError, match="Blind siblings"):
        cfg.plan()


def test_resume_from_cross_service_rejected_unless_load_trajectory():
    cfg = FlotillaTaskConfig(
        roles={"sol": RoleSpec(agent="codex", model="openai/gpt-6.2-sol")},
        steps=[
            FlotillaStepConfig(name="step1", service="worker-a", role="sol"),
            FlotillaStepConfig(
                name="step2",
                service="worker-b",
                role="sol",
                depends_on=["step1"],
                resume_from="step1",
            ),
        ],
    )
    with pytest.raises(DagValidationError, match="across different services"):
        cfg.plan()

    # Allowed when load_trajectory is configured on the role
    cfg_ok = FlotillaTaskConfig(
        roles={
            "sol": RoleSpec(
                agent="codex",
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


def test_outer_workflow_isolation_check():
    wf = WorkflowSpec(
        name="leaky-wf",
        stages=[
            TrialStage(name="s1", prompt="Do S1"),
            TrialStage(
                name="s2",
                prompt="Do S2",
                inputs=[StageInput(from_stage="s1", mount_as="/inputs/s1")],
            ),
        ],
    )
    with pytest.raises(DagIsolationError):
        wf.validate_workflow()


def test_example_pure_swarm_toml_valid():
    wf = WorkflowSpec.from_toml_file(EXAMPLES_DIR / "pure_swarm.toml")
    plan = wf.validate_workflow()
    assert plan.order == ["triage_room"]
    assert wf.verifier is None
