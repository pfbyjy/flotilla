"""Tests for FlotillaDagRunner: isolation, hetero roles, setup caps, retries, quorum, collab, loops, usage."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.trial.config import AgentConfig as HarborAgentConfig
from harbor.models.trial.result import StepResult

from flotilla.models import (
    AgentSpec,
    BoardConfig,
    CollabParticipant,
    ExecutionConfig,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    StepFile,
    StepInput,
    StepJoinConfig,
    StepOutput,
    StepRetryConfig,
)
from flotilla.runtime.step_dag import FlotillaDagRunner
from flotilla.runtime.usage import aggregate_step_usage
from tests.test_collab_bridge import LocalIsolatedMultiServiceEnv


class ApiRateLimitError(RuntimeError):
    """Simulated provider 429 error matching StepRetryConfig.retry_on."""

    retry_after_seconds = 0.01


class FakeAgent:
    """Minimal Harbor-compatible agent used to test FlotillaDagRunner deterministically."""

    def __init__(
        self,
        config: HarborAgentConfig,
        logs_dir: Path,
        *,
        on_setup=None,
        on_run=None,
    ) -> None:
        self.config = config
        self.logs_dir = logs_dir
        self._on_setup = on_setup
        self._on_run = on_run

    async def setup(self, environment: Any) -> None:
        if self._on_setup:
            await self._on_setup(self.config, environment)

    async def run(self, instruction: str, environment: Any, context: AgentContext) -> None:
        if self._on_run:
            await self._on_run(self.config, instruction, environment, context)


async def test_selective_setup_hetero_roles_and_readonly_inputs(tmp_path: Path):
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    setup_calls: list[tuple[str, str | None]] = []
    active_setups = 0
    peak_setups = 0

    async def on_setup(cfg: HarborAgentConfig, env: Any) -> None:
        nonlocal active_setups, peak_setups
        active_setups += 1
        peak_setups = max(peak_setups, active_setups)
        setup_calls.append((env.service, cfg.name))
        await asyncio.sleep(0.02)
        active_setups -= 1

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        model = cfg.model_name or "unknown"
        ctx.model_usage = {
            model: ModelUsage(
                n_input_tokens=100, n_cache_tokens=20, n_output_tokens=50, cost_usd=0.25
            )
        }
        ctx.cost_usd = 0.25
        if env.service == "worker-a":
            # Verify StepFile rubric was injected read-only
            rubric = await env.exec("cat /workspace/rubric.md")
            assert "CHECKLIST_A" in (rubric.stdout or "")
            await env.upload_bytes(
                json.dumps({"from": "a", "score": 9}).encode(), "/outputs/a.json"
            )
        elif env.service == "worker-b":
            # Verify worker-b does NOT have worker-a's rubric!
            exists, _ = await env.path_exists("/workspace/rubric.md")
            assert not exists
            await env.upload_bytes(
                json.dumps({"from": "b", "score": 8}).encode(), "/outputs/b.json"
            )
        elif env.service == "main":
            # Inputs from blind wave must be readable AND read-only!
            ra = await env.exec("cat /inputs/a.json")
            rb = await env.exec("cat /inputs/b.json")
            assert json.loads(ra.stdout or "{}")["from"] == "a"
            assert json.loads(rb.stdout or "{}")["from"] == "b"
            tamper = await env.exec("echo hack >> /inputs/a.json")
            assert tamper.return_code != 0
            await env.upload_bytes(
                json.dumps({"merged": ["a", "b"]}).encode(), "/outputs/final.json"
            )

    cfg = FlotillaTaskConfig(
        execution=ExecutionConfig(max_parallel_setup=1, max_parallel_steps=2),
        agents={
            "sol": AgentSpec(harness="codex", model="openai/gpt-6.2-sol", env={"AGENT_TAG": "sol"}),
            "sonnet": AgentSpec(harness="claude-code", model="anthropic/claude-sonnet-5-5"),
        },
        steps=[
            FlotillaStepConfig(
                name="blind_a",
                service="worker-a",
                agent_name="sol",
                prompt="Run blind A",
                files=[StepFile(content="CHECKLIST_A", mount_as="/workspace/rubric.md")],
                outputs=[
                    StepOutput(
                        path="/outputs/a.json",
                        name="a.json",
                        json_schema={"type": "object", "required": ["from", "score"]},
                    )
                ],
            ),
            FlotillaStepConfig(
                name="blind_b",
                service="worker-b",
                agent_name="sonnet",
                prompt="Run blind B",
                outputs=[StepOutput(path="/outputs/b.json", name="b.json")],
            ),
            FlotillaStepConfig(
                name="reconcile",
                service="main",
                agent_name="sol",
                depends_on=["blind_a", "blind_b"],
                prompt="Reconcile",
                inputs=[
                    StepInput(from_step="blind_a", path="a.json", mount_as="/inputs/a.json"),
                    StepInput(from_step="blind_b", path="b.json", mount_as="/inputs/b.json"),
                ],
                outputs=[StepOutput(path="/outputs/final.json", name="final.json")],
            ),
        ],
    )

    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=tmp_path / "run",
        agent_builder=lambda ac, ld: FakeAgent(ac, ld, on_setup=on_setup, on_run=on_run),  # type: ignore[return-value]
    )
    res = await runner.run()

    assert res.ok
    assert peak_setups == 1
    # Selective install: worker-a only installed codex, worker-b only installed claude-code!
    assert set(setup_calls) == {
        ("worker-a", "codex"),
        ("worker-b", "claude-code"),
        ("main", "codex"),
    }
    # Per-model cost attribution across heterogeneous roles
    assert res.model_usage["openai/gpt-6.2-sol"].cost_usd == 0.50
    assert res.model_usage["anthropic/claude-sonnet-5-5"].cost_usd == 0.25
    assert res.aggregated_context.cost_usd == 0.75


async def test_step_retry_and_quorum_non_cancellation(tmp_path: Path):
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    attempts: dict[str, int] = {"b1": 0, "b2": 0, "b3": 0, "merge": 0}

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        if "BRANCH_1" in instr:
            attempts["b1"] += 1
            if attempts["b1"] < 3:
                raise ApiRateLimitError("429 TPM limit")
            await env.upload_bytes(b'{"id": 1}', "/outputs/b1.json")
        elif "BRANCH_2" in instr:
            attempts["b2"] += 1
            raise ValueError("Permanent failure on branch 2")
        elif "BRANCH_3" in instr:
            attempts["b3"] += 1
            # Slightly slower than branch 2 failing — must NOT be cancelled!
            await asyncio.sleep(0.05)
            await env.upload_bytes(b'{"id": 3}', "/outputs/b3.json")
        elif "MERGE" in instr:
            attempts["merge"] += 1
            e1, _ = await env.path_exists("/inputs/b1.json")
            e2, _ = await env.path_exists("/inputs/b2.json")
            e3, _ = await env.path_exists("/inputs/b3.json")
            assert e1 and (not e2) and e3
            await env.upload_bytes(b'{"ok": true}', "/outputs/merged.json")

    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(
                name="b1",
                service="s1",
                prompt="BRANCH_1",
                outputs=[StepOutput(path="/outputs/b1.json", name="b1.json")],
                retry=StepRetryConfig(max_attempts=3, backoff_sec=0.01),
            ),
            FlotillaStepConfig(
                name="b2",
                service="s2",
                prompt="BRANCH_2",
                outputs=[StepOutput(path="/outputs/b2.json", name="b2.json")],
                retry=StepRetryConfig(max_attempts=1),
            ),
            FlotillaStepConfig(
                name="b3",
                service="s3",
                prompt="BRANCH_3",
                outputs=[StepOutput(path="/outputs/b3.json", name="b3.json")],
                retry=StepRetryConfig(max_attempts=1),
            ),
            FlotillaStepConfig(
                name="merge",
                service="main",
                depends_on=["b1", "b2", "b3"],
                join=StepJoinConfig(mode="quorum", min_succeeded=2, allow_failed_inputs=True),
                prompt="MERGE",
                inputs=[
                    StepInput(from_step="b1", path="b1.json", mount_as="/inputs/b1.json"),
                    StepInput(from_step="b2", path="b2.json", mount_as="/inputs/b2.json"),
                    StepInput(from_step="b3", path="b3.json", mount_as="/inputs/b3.json"),
                ],
                outputs=[StepOutput(path="/outputs/merged.json", name="merged.json")],
            ),
        ]
    )

    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=tmp_path / "run",
        agent_builder=lambda ac, ld: FakeAgent(ac, ld, on_run=on_run),  # type: ignore[return-value]
    )
    res = await runner.run()

    # b1 retried 3x and succeeded; b2 failed permanently; b3 was NOT cancelled; merge ran!
    assert attempts == {"b1": 3, "b2": 1, "b3": 1, "merge": 1}
    assert "b2" in res.failed_steps
    assert "merge" in res.collected_outputs


async def test_pure_swarm_degrade_to_leader_command_and_loop(tmp_path: Path):
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    loop_counter = 0

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        nonlocal loop_counter
        if "PEER_LEAD" in instr:
            await env.exec('/usr/local/bin/collab post "Starting swarm"')
            await env.upload_bytes(b'{"consensus": true}', "/outputs/swarm.json")
            await env.exec('/usr/local/bin/collab done "finished"')
        elif "PEER_FLAKY" in instr:
            raise RuntimeError("Transient peer crash")
        elif "LOOP_WORK" in instr:
            loop_counter += 1
            await env.upload_bytes(
                json.dumps({"iter": loop_counter, "approved": loop_counter >= 2}).encode(),
                "/outputs/state.json",
            )

    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(
                name="peer_room",
                mode="swarm",
                board=BoardConfig(
                    transport="host_relay", stop_when="leader_done", poll_interval_sec=0.05
                ),
                participants=[
                    CollabParticipant(
                        name="lead", service="p-lead", leader=True, prompt="PEER_LEAD"
                    ),
                    CollabParticipant(
                        name="flaky",
                        service="p-flaky",
                        on_error="degrade_to_leader",
                        prompt="PEER_FLAKY",
                    ),
                ],
                outputs=[StepOutput(path="/outputs/swarm.json", name="swarm.json")],
            ),
            FlotillaStepConfig(
                name="verify_cmd",
                mode="command",
                service="main",
                depends_on=["peer_room"],
                inputs=[
                    StepInput(
                        from_step="peer_room", path="swarm.json", mount_as="/inputs/swarm.json"
                    )
                ],
                command="mkdir -p /outputs && cp /inputs/swarm.json /outputs/copied.json",
                outputs=[StepOutput(path="/outputs/copied.json", name="copied.json")],
            ),
            FlotillaStepConfig(
                name="refine",
                mode="loop",
                service="main",
                depends_on=["verify_cmd"],
                max_iterations=5,
                stop_command=(
                    'python3 -c "import json, sys; '
                    "sys.exit(0 if json.load(open('/outputs/state.json'))['approved'] else 1)\""
                ),
                loop_steps=[FlotillaStepConfig(name="work", mode="agent", prompt="LOOP_WORK")],
                outputs=[StepOutput(path="/outputs/state.json", name="state.json")],
            ),
        ]
    )

    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=tmp_path / "run",
        agent_builder=lambda ac, ld: FakeAgent(ac, ld, on_run=on_run),  # type: ignore[return-value]
    )
    res = await runner.run()

    assert res.ok
    assert "peer_room" in res.transcripts
    assert "copied.json" in res.collected_outputs["verify_cmd"]
    # Loop stopped early on iteration 2 (not 5!)
    assert loop_counter == 2


def test_usage_aggregation_with_resumed_prefix_dedup():
    s1 = StepResult(
        step_name="blind_a",
        agent_result=AgentContext(
            model_usage={
                "openai/gpt-6.2-sol": ModelUsage(
                    n_input_tokens=1000, n_cache_tokens=200, n_output_tokens=300, cost_usd=1.0
                )
            }
        ),
    )
    # Resumed step reports cumulative totals (1500 in, 500 out, $1.60)
    s2 = StepResult(
        step_name="debate",
        agent_result=AgentContext(
            model_usage={
                "openai/gpt-6.2-sol": ModelUsage(
                    n_input_tokens=1500, n_cache_tokens=600, n_output_tokens=500, cost_usd=1.6
                )
            }
        ),
    )
    combined, per_model = aggregate_step_usage(
        [s1, s2],
        resume_parents={"debate": "blind_a"},
        cumulative_resume_steps={"debate"},
    )
    assert per_model["openai/gpt-6.2-sol"].n_input_tokens == 1500
    assert per_model["openai/gpt-6.2-sol"].n_output_tokens == 500
    assert per_model["openai/gpt-6.2-sol"].cost_usd == 1.6
    assert combined.cost_usd == 1.6
