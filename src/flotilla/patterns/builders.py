"""General workflow helpers (async Python helpers + starter GitHub-Actions-style TOML templates).

- Python helpers: `fanout`, `map_reduce`, `pipeline`, `loop` operating directly on `Run`.
- TOML templates: `sample_workflow_for_pattern(...)` returning clean `Workflow` specs for
  `fanout`, `map-reduce`, `pipeline`, `swarm`, and `harbor-task`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flotilla.models.dag import BoardConfig, CollabParticipant, StepOutput, StepRetryConfig
from flotilla.models.roles import RoleSpec
from flotilla.models.run import EnvironmentSpec
from flotilla.models.workflow import JobSpec, JobSwarmConfig, Workflow
from flotilla.run import MapResult, NodeResult, Run


async def fanout(
    run: Run,
    *,
    name: str = "fanout",
    items: list[dict[str, Any] | str],
    prompt: str | Callable[[Any], str] | None = None,
    role: RoleSpec | str | None = None,
    env: EnvironmentSpec | None = None,
    inputs: dict[str, Path | str | NodeResult] | None = None,
    outputs: list[str | StepOutput] | None = None,
    concurrency: int | None = None,
    min_succeeded: int | None = None,
    retry: StepRetryConfig | None = None,
) -> MapResult:
    """Scatter N isolated sandboxes in parallel (no reducer)."""
    return await run.map(
        name,
        items,
        prompt=prompt,
        role=role,
        env=env,
        inputs=inputs,
        outputs=outputs,
        concurrency=concurrency,
        min_succeeded=min_succeeded,
        retry=retry,
    )


async def map_reduce(
    run: Run,
    *,
    name: str = "map-reduce",
    items: list[dict[str, Any] | str],
    map_prompt: str | Callable[[Any], str] | None = None,
    map_role: RoleSpec | str | None = None,
    peers: list[CollabParticipant] | None = None,
    shards_per_pod: int = 1,
    blind_wave: bool = True,
    reduce_prompt: str | None = None,
    reduce_role: RoleSpec | str | None = None,
    reduce_fn: Callable[[MapResult], Awaitable[Any] | Any] | None = None,
    map_outputs: list[str | StepOutput] | None = None,
    reduce_outputs: list[str | StepOutput] | None = None,
    inputs: dict[str, Path | str | NodeResult] | None = None,
    env: EnvironmentSpec | None = None,
    board: BoardConfig | None = None,
    concurrency: int | None = None,
    min_succeeded: int | None = None,
    retry: StepRetryConfig | None = None,
) -> tuple[MapResult, Any]:
    """Parallel isolated map (single sandboxes or warm multi-container pods) -> reduce."""
    if peers:
        dict_items = [
            it if isinstance(it, dict) else {"id": f"{i:03d}", "item": it}
            for i, it in enumerate(items)
        ]
        mapped = await run.pod_map(
            f"{name}__map",
            dict_items,
            peers=peers,
            prompt=map_prompt
            if isinstance(map_prompt, str)
            else "Process item `${{ matrix.id }}`.",
            shards_per_pod=shards_per_pod,
            blind_wave=blind_wave,
            board=board,
            env=env,
            inputs=inputs,
            concurrency=concurrency,
            min_succeeded=min_succeeded,
            retry=retry,
        )
    else:
        mapped = await run.map(
            f"{name}__map",
            items,
            prompt=map_prompt,
            role=map_role,
            env=env,
            inputs=inputs,
            outputs=map_outputs,
            concurrency=concurrency,
            min_succeeded=min_succeeded,
            retry=retry,
        )

    if not mapped.ok:
        raise RuntimeError(
            f"map_reduce('{name}') map phase failed quorum: "
            f"{len(mapped.succeeded)}/{len(mapped.results)} succeeded (need {mapped.min_succeeded})."
        )

    if reduce_fn is not None:
        reduced = reduce_fn(mapped)
        if hasattr(reduced, "__await__"):
            reduced = await reduced
        return mapped, reduced

    reduced_node = await run.agent(
        f"{name}__reduce",
        prompt=reduce_prompt
        or "Read all mapped outputs under `/inputs/map`, reconcile them, and write `/outputs/result.json`.",
        role=reduce_role or map_role,
        env=env,
        inputs={"/inputs/map": mapped.outputs_dir},
        outputs=reduce_outputs or ["/outputs/result.json"],
        retry=retry,
    )
    return mapped, reduced_node


async def pipeline(
    run: Run,
    steps: list[dict[str, Any]],
    *,
    env: EnvironmentSpec | None = None,
) -> list[NodeResult]:
    """Run sequential agent steps, forwarding each step's outputs read-only to the next."""
    results: list[NodeResult] = []
    prev: NodeResult | None = None
    for idx, spec in enumerate(steps):
        step_inputs = dict(spec.get("inputs") or {})
        if prev is not None:
            step_inputs.setdefault(f"/inputs/{prev.name}", prev.outputs_dir)
        res = await run.agent(
            spec.get("name", f"step-{idx}"),
            prompt=spec["prompt"],
            role=spec.get("role"),
            env=spec.get("env", env),
            inputs=step_inputs,
            outputs=spec.get("outputs"),
            retry=spec.get("retry"),
        )
        results.append(res)
        if not res.ok:
            break
        prev = res
    return results


async def loop(
    fn: Callable[[int, Any], Awaitable[Any]],
    *,
    max_iterations: int = 3,
    until: Callable[[Any], bool] | None = None,
) -> list[Any]:
    """Bounded async iteration helper carrying the previous iteration's result forward."""
    history: list[Any] = []
    prev: Any = None
    for iteration in range(1, max_iterations + 1):
        curr = await fn(iteration, prev)
        history.append(curr)
        if until is not None and until(curr):
            break
        prev = curr
    return history


@dataclass(frozen=True)
class PatternInfo:
    name: str
    summary: str


PATTERN_CATALOG: dict[str, PatternInfo] = {
    "fanout": PatternInfo(
        name="fanout",
        summary="Matrix fan-out across N isolated sandboxes (quorum-capable, no reducer).",
    ),
    "map-reduce": PatternInfo(
        name="map-reduce",
        summary="Matrix map across isolated sandboxes (or warm pods) -> downstream reduce job.",
    ),
    "pipeline": PatternInfo(
        name="pipeline",
        summary="Sequential job chain with `needs` and read-only runtime inputs.",
    ),
    "swarm": PatternInfo(
        name="swarm",
        summary="Pure peer swarm: N containers talking freely over a scoped CollabBridge room.",
    ),
    "harbor-task": PatternInfo(
        name="harbor-task",
        summary="Run a regular single Harbor task directory via `uses = './path/to/task'`.",
    ),
}


def sample_workflow_for_pattern(pattern_name: str) -> Workflow:
    """Return a clean starter GitHub-Actions-style `Workflow` for `flotilla patterns <name>`."""
    roles = {
        "sol": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
        "sonnet": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
    }
    if pattern_name == "fanout":
        return Workflow(
            name="fanout-example",
            roles=roles,
            jobs={
                "analyze": JobSpec(
                    role="sol",
                    matrix={"target": ["auth", "billing", "queue"]},
                    max_parallel=3,
                    min_succeeded=2,
                    prompt="Analyze the ${{ matrix.target }} module and write /outputs/report.json.",
                    outputs=["/outputs/report.json"],
                )
            },
        )
    if pattern_name == "map-reduce":
        return Workflow(
            name="map-reduce-example",
            roles=roles,
            jobs={
                "map": JobSpec(
                    role="sonnet",
                    matrix={"shard": ["part-1", "part-2", "part-3"]},
                    max_parallel=3,
                    prompt="Process ${{ matrix.shard }} and write /outputs/out.json.",
                    outputs=["/outputs/out.json"],
                ),
                "reduce": JobSpec(
                    needs=["map"],
                    role="sol",
                    inputs={"/inputs/map": "map:*"},
                    prompt="Reconcile all files under /inputs/map and write /outputs/final.json.",
                    outputs=["/outputs/final.json"],
                ),
            },
        )
    if pattern_name == "pipeline":
        return Workflow(
            name="pipeline-example",
            roles=roles,
            jobs={
                "extract": JobSpec(
                    role="sonnet",
                    prompt="Inspect the workspace and write /outputs/context.md.",
                    outputs=["/outputs/context.md"],
                ),
                "solve": JobSpec(
                    needs=["extract"],
                    role="sol",
                    inputs={"/inputs/context.md": "extract:context.md"},
                    prompt="Read /inputs/context.md and write /outputs/result.json.",
                    outputs=["/outputs/result.json"],
                ),
            },
        )
    if pattern_name == "swarm":
        return Workflow(
            name="swarm-example",
            roles=roles,
            jobs={
                "room": JobSpec(
                    swarm=JobSwarmConfig(
                        prompt="Collaborate freely over `collab` and write /outputs/result.json.",
                        board=BoardConfig(transport="host_relay", stop_when="leader_done"),
                        peers=[
                            CollabParticipant(name="lead", role="sol", leader=True),
                            CollabParticipant(
                                name="peer-a", role="sonnet", on_error="degrade_to_leader"
                            ),
                            CollabParticipant(
                                name="peer-b", role="sonnet", on_error="degrade_to_leader"
                            ),
                        ],
                    ),
                    outputs=["/outputs/result.json"],
                )
            },
        )
    if pattern_name == "harbor-task":
        return Workflow(
            name="single-harbor-task",
            roles=roles,
            jobs={
                "run_task": JobSpec(
                    uses=Path("./tasks/my-harbor-task"),
                    role="sol",
                    verify=False,
                )
            },
        )
    raise ValueError(
        f"Unknown pattern '{pattern_name}'. Available: {', '.join(sorted(PATTERN_CATALOG))}"
    )
