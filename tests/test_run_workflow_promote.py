"""Tests for unified Run engine, regular Harbor tasks, GitHub-Actions Workflows, and promote."""

from __future__ import annotations

import json
from pathlib import Path

from harbor.models.task.task import Task
from harbor.models.trial.config import AgentConfig as HarborAgentConfig

from flotilla import (
    AgentSpec,
    Flotilla,
    FlotillaCompiler,
    FlotillaTaskConfig,
    JobSpec,
    ModelUsageRecord,
    Peer,
    RunManifest,
    SandboxOutcome,
    VerifierSpec,
    Workflow,
    loop,
    map_reduce,
    pipeline,
    promote_run_to_eval,
)
from flotilla.patterns import PATTERN_CATALOG, sample_workflow_for_pattern

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _make_standard_harbor_task(task_dir: Path, *, with_verifier: bool = True) -> Path:
    """Create a completely standard single-step Harbor task directory."""
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n\n[environment]\ndocker_image = "python:3.12-slim"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        "Fix the bug in /workspace/app.py and write /outputs/summary.json.\n",
        encoding="utf-8",
    )
    if with_verifier:
        tests_dir = task_dir / "tests"
        tests_dir.mkdir(exist_ok=True)
        test_sh = tests_dir / "test.sh"
        test_sh.write_text(
            "#!/usr/bin/env bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
        )
        test_sh.chmod(0o755)
    assert Task.is_valid_dir(task_dir, disable_verification=not with_verifier)
    return task_dir


class FakeSandboxBackend:
    """Deterministic SandboxBackend verifying runtime StepFile staging (no Dockerfile rebuilds)."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def execute_trial(
        self,
        *,
        task_dir: Path,
        trial_dir: Path,
        trial_name: str,
        agent_config: HarborAgentConfig,
        environment_provider: str,
        disable_verifier: bool,
        load_trajectory: str | None = None,
    ) -> SandboxOutcome:
        trial_dir.mkdir(parents=True, exist_ok=True)
        cfg = FlotillaTaskConfig.from_toml_file(task_dir / "task.toml")
        node_name = cfg.metadata.get("flotilla_node", task_dir.name)
        kind = cfg.metadata.get("kind", "harbor_task")

        if kind == "agent":
            assert not (task_dir / "environment" / "Dockerfile").exists(), (
                f"Live prod agent '{node_name}' should stage inputs at runtime via StepFile, "
                "not rebuild a Dockerfile!"
            )

        self.calls.append(
            {
                "node": node_name,
                "trial_name": trial_name,
                "kind": kind,
                "agent": agent_config.name,
                "model": agent_config.model_name,
                "docker_image": cfg.environment.docker_image,
                "network_mode": cfg.environment.network_mode,
                "allowed_hosts": cfg.environment.allowed_hosts,
                "provider": environment_provider,
                "disable_verifier": disable_verifier,
                "step_files": [f.mount_as for s in cfg.steps for f in s.files],
                "steps_count": len(cfg.steps),
                "has_compose": (task_dir / "environment" / "docker-compose.yaml").is_file(),
                "compose_text": (
                    (task_dir / "environment" / "docker-compose.yaml").read_text(encoding="utf-8")
                    if (task_dir / "environment" / "docker-compose.yaml").is_file()
                    else ""
                ),
            }
        )

        out_dir = trial_dir / "fake_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, Path] = {}

        if node_name == "scout":
            p = out_dir / "map.md"
            p.write_text("# Repo Map\n- auth/\n- billing/\n- queue/\n", encoding="utf-8")
            outputs["map.md"] = p
        elif node_name.startswith("analyze__") or "__map__" in node_name:
            p = out_dir / "findings.json"
            p.write_text(
                json.dumps({"node": node_name, "bugs": [f"bug-in-{node_name}"]}), encoding="utf-8"
            )
            outputs["findings.json"] = p
        elif node_name in ("reconcile", "audit__reduce"):
            p = out_dir / "final.json"
            p.write_text(json.dumps({"verified": True, "count": 3}), encoding="utf-8")
            outputs["final.json"] = p
            outputs["result.json"] = p
        elif node_name.startswith("iter_"):
            idx = int(node_name.split("_")[-1])
            p = out_dir / "feedback.json"
            p.write_text(json.dumps({"iter": idx, "approved": idx >= 2}), encoding="utf-8")
            outputs["feedback.json"] = p
        else:
            p = out_dir / "summary.json"
            p.write_text(json.dumps({"node": node_name, "ok": True}), encoding="utf-8")
            outputs["summary.json"] = p

        traj = trial_dir / "trajectory.json"
        traj.write_text(json.dumps({"schema_version": "ATIF-v1.7", "steps": []}), encoding="utf-8")

        model_key = agent_config.model_name or "default"
        return SandboxOutcome(
            status="succeeded",
            outputs=outputs,
            trajectory_paths=[traj],
            rewards={"reward": 1.0} if not disable_verifier else None,
            model_usage={
                model_key: ModelUsageRecord(n_input_tokens=400, n_output_tokens=100, cost_usd=0.3)
            },
            cost_usd=0.3,
        )


def test_compile_prompts_only_dag_without_dockerfile_or_verifier(tmp_path: Path):
    cfg = FlotillaTaskConfig.from_toml_file(EXAMPLES_DIR / "prompts_dag.toml")
    single = cfg.model_copy(
        update={"steps": [s.model_copy(update={"service": "main"}) for s in cfg.steps]}
    )
    out = FlotillaCompiler().compile_task_config(single, tmp_path / "compiled")

    assert (out / "task.toml").is_file()
    assert not (out / "environment").exists()
    assert not (out / "tests").exists()
    assert Task.is_valid_dir(out, disable_verification=True) is True


def test_all_builtin_pattern_templates_validate():
    assert set(PATTERN_CATALOG.keys()) == {
        "fanout",
        "map-reduce",
        "pipeline",
        "swarm",
        "harbor-task",
    }
    for name in PATTERN_CATALOG:
        wf = sample_workflow_for_pattern(name)
        plan = wf.validate_workflow()
        assert plan.order
        # Round-trip via YAML and TOML cleanly
        assert Workflow.model_validate_yaml(wf.model_dump_yaml()).name == wf.name
        assert Workflow.model_validate_toml(wf.model_dump_toml()).name == wf.name


async def test_regular_single_harbor_task_exec_and_verify(tmp_path: Path):
    task_dir = _make_standard_harbor_task(tmp_path / "my-harbor-task", with_verifier=True)
    backend = FakeSandboxBackend()
    sol = AgentSpec(harness="codex", model="openai/gpt-6.2-sol")

    # 1. Execution mode (default: verify=False)
    async with Flotilla.run("single-exec", run_dir=tmp_path / "run_exec", backend=backend) as r:
        res_exec = await r.harbor_task(task_dir, agent=sol)
    assert res_exec.ok
    assert res_exec.rewards is None
    assert backend.calls[-1]["disable_verifier"] is True

    # 2. Eval mode (verify=True)
    async with Flotilla.run("single-eval", run_dir=tmp_path / "run_eval", backend=backend) as r:
        res_eval = await r.harbor_task(task_dir, agent=sol, verify=True)
    assert res_eval.ok
    assert res_eval.rewards == {"reward": 1.0}
    assert backend.calls[-1]["disable_verifier"] is False


async def test_github_actions_workflow_uses_harbor_task_and_promotes(tmp_path: Path):
    harbor_task = _make_standard_harbor_task(tmp_path / "existing-task", with_verifier=False)
    wf = Workflow.from_file(EXAMPLES_DIR / "workflow.yml")
    # Mix a regular single Harbor task with an inline AgentSpec (harness + model) into the workflow!
    wf = wf.model_copy(
        update={
            "jobs": {
                **wf.jobs,
                "legacy_task": JobSpec(
                    uses=harbor_task,
                    agent=AgentSpec(harness="codex", model="openai/gpt-6.2-sol"),
                    verify=False,
                ),
            }
        }
    )

    backend = FakeSandboxBackend()
    run_dir = tmp_path / "wf_run"
    async with Flotilla.run("audit-run", run_dir=run_dir, backend=backend) as r:
        results = await r.workflow(wf)

    assert set(results.keys()) == {"scout", "analyze", "reconcile", "legacy_task"}
    # Runtime input staging worked without rebuilding Dockerfiles
    analyze_calls = [c for c in backend.calls if c["node"].startswith("analyze__")]
    assert len(analyze_calls) == 3
    assert all("/inputs/map.md" in c["step_files"] for c in analyze_calls)
    # Swarm job compiled isolated compose containers (no shared volumes)
    swarm_call = next(c for c in backend.calls if c["node"] == "reconcile")
    assert swarm_call["has_compose"] is True
    assert "/inputs/analyze" in swarm_call["step_files"]

    manifest = RunManifest.load(run_dir / "run-manifest.json")
    assert manifest.status == "succeeded"
    assert manifest.total_cost_usd > 0

    # Promote the swarm `reconcile` node into a frozen Harbor eval task!
    eval_dir = promote_run_to_eval(
        run_dir=run_dir,
        output_dir=tmp_path / "eval_reconcile",
        node_name="reconcile",
        verifier=VerifierSpec(
            required_artifacts=["/outputs/final.json"],
            json_schemas={"/outputs/final.json": {"type": "object", "required": ["verified"]}},
        ),
    )
    assert Task.is_valid_dir(eval_dir, disable_verification=False) is True
    assert (eval_dir / "tests" / "test.sh").is_file()
    assert (eval_dir / "provenance.json").is_file()
    # Frozen runtime inputs are baked into environment/_flotilla_assets ONLY on promote!
    assert (eval_dir / "environment" / "_flotilla_assets").is_dir()
    eval_cfg = FlotillaTaskConfig.from_toml_file(eval_dir / "task.toml")
    assert eval_cfg.verifier.disable is False
    assert eval_cfg.metadata["promoted_node"] == "reconcile"

    # Also promote the regular `legacy_task` node!
    eval_legacy = promote_run_to_eval(
        run_dir=run_dir,
        output_dir=tmp_path / "eval_legacy",
        node_name="legacy_task",
        verifier=VerifierSpec(required_artifacts=["/outputs/summary.json"]),
    )
    assert Task.is_valid_dir(eval_legacy, disable_verification=False) is True


async def test_python_sdk_map_reduce_pods_pipeline_and_loop(tmp_path: Path):
    backend = FakeSandboxBackend()
    agents = {
        "sol": AgentSpec(harness="codex", model="openai/gpt-6.2-sol"),
        "sonnet": AgentSpec(harness="claude-code", model="anthropic/claude-sonnet-5-5"),
    }

    async with Flotilla.run(
        "py-sdk", run_dir=tmp_path / "py_run", backend=backend, agents=agents
    ) as r:
        # Warm pod map-reduce: 5 shards batched 2-per-pod -> 3 warm 2-container pods
        mapped, reduced = await map_reduce(
            r,
            name="audit",
            items=[{"id": f"s{i}"} for i in range(5)],
            peers=[
                Peer(name="lead", agent="sol", leader=True),
                Peer(name="critic", agent="sonnet"),
            ],
            shards_per_pod=2,
            blind_wave=True,
            map_prompt="Audit ${{ matrix.id }}.",
            reduce_agent="sol",
        )
        assert len(mapped.results) == 3
        assert reduced.ok

        # Sequential pipeline helper
        pipe_res = await pipeline(
            r,
            [
                {"name": "p1", "prompt": "Step 1", "agent": "sonnet"},
                {"name": "p2", "prompt": "Step 2", "agent": "sol"},
            ],
        )
        assert len(pipe_res) == 2

        # Bounded loop stopping early at iteration 2
        history = await loop(
            lambda i, _: r.agent(f"iter_{i}", prompt=f"Iteration {i}", agent="sonnet"),
            max_iterations=5,
            until=lambda res: res.json("feedback.json")["approved"],
        )
        assert len(history) == 2


async def test_per_agent_per_job_and_per_peer_environments(tmp_path: Path):
    import pytest
    import yaml

    from flotilla import DagValidationError

    # Create a custom Dockerfile referenced relative to the workflow file
    env_dir = tmp_path / "envs"
    env_dir.mkdir()
    (env_dir / "frontend.Dockerfile").write_text("FROM node:22-slim\n", encoding="utf-8")

    wf_yaml = """
name: multi-env-workflow
environments:
  py_prebaked:
    docker_image: ghcr.io/acme/codex-python:3.12
    provider: modal
  node_ui:
    dockerfile: ./envs/frontend.Dockerfile
    provider: docker

agents:
  sol:
    harness: codex
    model: openai/gpt-6.2-sol
    environment: py_prebaked
  sonnet:
    harness: claude-code
    model: anthropic/claude-sonnet-5-5

jobs:
  # Inherits agent `sol`'s default environment (`py_prebaked`, provider=modal)
  backend_job:
    agent: sol
    prompt: Audit backend.

  # Explicitly overrides environment inline on the job
  override_job:
    agent: sol
    environment:
      docker_image: rust:1.85-slim
      provider: daytona
    prompt: Audit rust crate.

  # Heterogeneous swarm: peer `be` inherits `sol`'s py_prebaked image, peer `fe` uses node_ui Dockerfile!
  fullstack_swarm:
    swarm:
      prompt: Coordinate API contract between backend and frontend.
      peers:
        - name: be
          agent: sol
          leader: true
        - name: fe
          agent: sonnet
          environment: node_ui
"""
    wf = Workflow.model_validate_yaml(wf_yaml)
    backend = FakeSandboxBackend()

    async with Flotilla.run("multi-env", run_dir=tmp_path / "run", backend=backend) as r:
        await r.workflow(wf, base_dir=tmp_path)

    by_node = {c["node"]: c for c in backend.calls}
    assert by_node["backend_job"]["docker_image"] == "ghcr.io/acme/codex-python:3.12"
    assert by_node["backend_job"]["provider"] == "modal"

    assert by_node["override_job"]["docker_image"] == "rust:1.85-slim"
    assert by_node["override_job"]["provider"] == "daytona"

    compose = yaml.safe_load(by_node["fullstack_swarm"]["compose_text"])
    assert compose["services"]["be"]["image"] == "ghcr.io/acme/codex-python:3.12"
    assert compose["services"]["fe"]["build"]["dockerfile"] == "frontend.Dockerfile"

    # Static validation rejects unknown environment references immediately
    bad_yaml = """
name: bad-env
jobs:
  j1:
    environment: does_not_exist
    prompt: hi
"""
    with pytest.raises(DagValidationError, match="unknown environment"):
        Workflow.model_validate_yaml(bad_yaml).validate_workflow()


async def test_p0_regressions_trial_names_dag_env_secrets_quorum_and_safe_promote(tmp_path: Path):
    import pytest

    # 1. Two separate runs with identical job name produce distinct Harbor trial names
    b1 = FakeSandboxBackend()
    async with Flotilla.run("run-a", run_dir=tmp_path / "r1", backend=b1) as r1:
        await r1.agent("scout", prompt="hi")
    async with Flotilla.run("run-b", run_dir=tmp_path / "r2", backend=b1) as r2:
        await r2.agent("scout", prompt="hi")
    assert b1.calls[0]["trial_name"] != b1.calls[1]["trial_name"]

    # 2. Run.dag() preserves task.toml's own docker_image, network_mode, and allowed_hosts
    dag_file = tmp_path / "restricted.toml"
    dag_file.write_text(
        """
schema_version = "1.4"
[environment]
docker_image = "alpine:3.20"
network_mode = "allowlist"
allowed_hosts = ["api.openai.com"]

[[steps]]
name = "s1"
prompt = "do work"
""",
        encoding="utf-8",
    )
    b2 = FakeSandboxBackend()
    async with Flotilla.run("dag-env", run_dir=tmp_path / "r_dag", backend=b2) as r:
        await r.dag(dag_file)
    assert b2.calls[0]["docker_image"] == "alpine:3.20"
    assert b2.calls[0]["network_mode"] == "allowlist"
    assert b2.calls[0]["allowed_hosts"] == ["api.openai.com"]

    # 3. Secrets in AgentSpec.env are scrubbed in run-manifest.json and never copied across nodes
    secret_val = "sk-super-secret-value-12345"
    agents = {
        "secret_agent": AgentSpec(
            harness="codex",
            model="openai/gpt-6.2-sol",
            env={"OPENAI_API_KEY": secret_val},
        ),
        "clean_agent": AgentSpec(harness="claude-code", model="anthropic/claude-sonnet-5-5"),
    }
    b3 = FakeSandboxBackend()
    sec_run_dir = tmp_path / "r_sec"
    async with Flotilla.run("sec", run_dir=sec_run_dir, backend=b3, agents=agents) as r:
        await r.agent("uses_secret", prompt="hi", agent="secret_agent")
        await r.agent("uses_clean", prompt="hi", agent="clean_agent")
    raw_manifest = (sec_run_dir / "run-manifest.json").read_text(encoding="utf-8")
    assert secret_val not in raw_manifest
    loaded_manifest = RunManifest.load(sec_run_dir / "run-manifest.json")
    clean_toml = loaded_manifest.get_node("uses_clean").task_toml or ""
    assert "secret_agent" not in clean_toml

    # 4. promote_run_to_eval rejects overlapping --out before deleting anything!
    with pytest.raises(ValueError, match="overlaps"):
        promote_run_to_eval(
            run_dir=sec_run_dir,
            output_dir=sec_run_dir,
            verifier=VerifierSpec(required_artifacts=["/outputs/summary.json"]),
        )
    assert (sec_run_dir / "run-manifest.json").is_file()

    # 5. Matrix quorum satisfied (2 of 3) yields manifest.status == "succeeded" (CLI exit 0)
    class FlakyItemBackend(FakeSandboxBackend):
        async def execute_trial(self, **kwargs):
            out = await super().execute_trial(**kwargs)
            if "fail-me" in kwargs["trial_name"]:
                out.status = "failed"
                out.error = "simulated 429"
            return out

    b4 = FlakyItemBackend()
    q_run_dir = tmp_path / "r_quorum"
    async with Flotilla.run("quorum-run", run_dir=q_run_dir, backend=b4) as r:
        mres = await r.map(
            "shards",
            [{"id": "ok-1"}, {"id": "fail-me"}, {"id": "ok-2"}],
            prompt="Run ${{ matrix.id }}",
            min_succeeded=2,
        )
        assert mres.ok
    q_manifest = RunManifest.load(q_run_dir / "run-manifest.json")
    assert q_manifest.status == "succeeded"


async def test_workflow_node_failure_policies_fallback_continue_and_quorum(tmp_path: Path):
    """Verify on_error=fallback, on_error=continue, and join=quorum tolerating failed inputs."""

    class PolicyBackend(FakeSandboxBackend):
        async def execute_trial(self, **kwargs):
            model = kwargs["agent_config"].model_name or ""
            tname = kwargs["trial_name"]
            out = await super().execute_trial(**kwargs)
            # Fail primary gemini call on `branch_fallback` so fallback_agent (`backup_sonnet`) runs
            if "branch_fallback" in tname and "gemini" in model:
                out.status = "failed"
                out.outputs = {}
                out.error = "simulated 429 on primary provider"
                return out
            # Always fail `optional_node` (on_error: continue) and `quorum_bad` (tolerated by quorum)
            if "optional_node" in tname or "quorum_bad" in tname:
                out.status = "failed"
                out.outputs = {}
                out.error = "simulated node failure"
                return out
            # Write requested artifact file so downstream input staging succeeds
            for candidate in ("a.txt", "b.txt", "final.txt"):
                p = kwargs["trial_dir"] / candidate
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f"from {tname} ({model})", encoding="utf-8")
                out.outputs[candidate] = p
            return out

    wf = Workflow.model_validate_yaml(
        """
name: policy-wf
agents:
  primary_gemini:
    harness: gemini-cli
    model: google/gemini-3.1-flash-lite
  backup_sonnet:
    harness: claude-code
    model: anthropic/claude-sonnet-4-6
jobs:
  branch_fallback:
    agent: primary_gemini
    on_error: fallback
    fallback_agent: backup_sonnet
    prompt: "Primary fails, fallback succeeds."
    outputs: [/outputs/a.txt]
  optional_node:
    agent: backup_sonnet
    on_error: continue
    prompt: "Optional node that fails gracefully."
    outputs: [/outputs/b.txt]
  quorum_bad:
    agent: backup_sonnet
    prompt: "Failing sibling tolerated by downstream quorum."
    outputs: [/outputs/b.txt]
  synth:
    needs: [branch_fallback, optional_node, quorum_bad]
    join:
      mode: quorum
      min_succeeded: 2
      allow_failed_inputs: true
    agent: backup_sonnet
    inputs:
      /inputs/a.txt: branch_fallback:a.txt
      /inputs/b.txt: optional_node:b.txt
      /inputs/q.txt: quorum_bad:b.txt
    prompt: "Synthesize surviving inputs."
    outputs: [/outputs/final.txt]
"""
    )
    run_dir = tmp_path / "policy_run"
    backend = PolicyBackend()
    async with Flotilla.run("policy-test", run_dir=run_dir, backend=backend) as r:
        results = await r.workflow(wf)
        manifest = r.save_manifest()

    assert results["branch_fallback"].ok is True
    assert results["optional_node"].ok is False
    assert results["quorum_bad"].ok is False
    assert results["synth"].ok is True
    assert manifest.status == "succeeded"
    # Verify fallback actually invoked backup_sonnet after primary_gemini failed
    fb_models = [c["model"] for c in backend.calls if "branch_fallback" in c["trial_name"]]
    assert fb_models == ["google/gemini-3.1-flash-lite", "anthropic/claude-sonnet-4-6"]
