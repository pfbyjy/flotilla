"""General, domain-agnostic workflow pattern builders returning validated `WorkflowSpec`s.

Five composable primitives cover standard multi-agent execution topologies:
- `fanout`: parallel isolated scatter across items or roles (no reducer)
- `map_reduce`: parallel scatter (single sandboxes or multi-container pods) -> reduce
- `pipeline`: sequential chain where each stage reads the previous stage's outputs read-only
- `swarm`: flat peer containers talking freely over a scoped CollabBridge room
- `loop`: bounded iterative cycle with artifact carry-over and optional early-stop command
"""

from __future__ import annotations

from dataclasses import dataclass

from flotilla.models.dag import (
    BoardConfig,
    CollabParticipant,
    ExecutionConfig,
    StepOutput,
    StepRetryConfig,
)
from flotilla.models.roles import RoleSpec
from flotilla.models.workflow import (
    CommandStage,
    EnvironmentSpec,
    LoopStage,
    MapStage,
    PodMapStage,
    ShardItem,
    StageInput,
    StageSpec,
    SwarmStage,
    TrialStage,
    VerifierSpec,
    WorkflowSpec,
)


def fanout(
    *,
    name: str = "fanout",
    items: list[ShardItem],
    roles: dict[str, RoleSpec] | None = None,
    default_role: str | None = None,
    output_path: str = "/outputs/result.json",
    n_concurrent: int | None = None,
    min_succeeded: int | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    retry: StepRetryConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Parallel isolated scatter across N sandboxes (across shards, prompts, or roles)."""
    role_map = roles or {}
    fallback_role = default_role or next(iter(role_map.keys()), None)

    wf = WorkflowSpec(
        name=name,
        description="Parallel isolated fan-out across sandboxes.",
        environment=environment or EnvironmentSpec(),
        roles=role_map,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=[
            MapStage(
                name="fanout",
                items=items,
                default_role=fallback_role,
                outputs=[StepOutput(path=output_path, required=True)],
                n_concurrent=n_concurrent,
                min_succeeded=min_succeeded,
                retry=retry or StepRetryConfig(max_attempts=2),
            )
        ],
    )
    wf.validate_workflow()
    return wf


def map_reduce(
    *,
    name: str = "map-reduce",
    items: list[ShardItem],
    roles: dict[str, RoleSpec] | None = None,
    map_role: str | None = None,
    pod_roles: list[str] | None = None,
    shards_per_pod: int = 1,
    blind_wave: bool = True,
    pod_prompt: str | None = None,
    board: BoardConfig | None = None,
    reduce_role: str | None = None,
    reduce_prompt: str | None = None,
    reduce_command: str | None = None,
    output_path: str = "/outputs/result.json",
    n_concurrent: int | None = None,
    min_succeeded: int | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    retry: StepRetryConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Parallel isolated `map` -> `reduce` (agent or deterministic command).

    By default each item runs in its own isolated sandbox (`MapStage`). Pass `pod_roles`
    (with optional `shards_per_pod > 1`) to run each mapped slice inside a warm
    multi-container pod (`PodMapStage`) instead.
    """
    role_map = roles or {}
    default_role = map_role or next(iter(role_map.keys()), None)
    step_retry = retry or StepRetryConfig(max_attempts=2)

    stages: list[StageSpec] = []
    if pod_roles:
        stages.append(
            PodMapStage(
                name="map",
                items=items,
                shards_per_pod=shards_per_pod,
                participant_roles=pod_roles,
                blind_wave=blind_wave,
                debate_prompt=pod_prompt
                or (
                    "Compare peer outputs, resolve conflicts over `collab`, and write the "
                    "consolidated shard JSON."
                ),
                board=board or BoardConfig(stop_when="leader_done"),
                n_concurrent=n_concurrent,
                min_succeeded=min_succeeded,
                retry=step_retry,
            )
        )
    else:
        stages.append(
            MapStage(
                name="map",
                items=items,
                default_role=default_role,
                outputs=[StepOutput(path=output_path, required=True)],
                n_concurrent=n_concurrent,
                min_succeeded=min_succeeded,
                retry=step_retry,
            )
        )

    if reduce_command is not None:
        stages.append(
            CommandStage(
                name="reduce",
                depends_on=["map"],
                command=reduce_command,
            )
        )
    else:
        stages.append(
            TrialStage(
                name="reduce",
                depends_on=["map"],
                role=reduce_role or (pod_roles[0] if pod_roles else default_role),
                inputs=[
                    StageInput(
                        from_stage="map",
                        artifact="*",
                        mount_as="/inputs/map",
                        read_only=True,
                    )
                ],
                outputs=[StepOutput(path=output_path, required=True)],
                retry=step_retry,
                prompt=reduce_prompt
                or (
                    "Read all mapped outputs mounted read-only under `/inputs/map`, "
                    f"reconcile them, and write the reduced result to `{output_path}`."
                ),
            )
        )

    wf = WorkflowSpec(
        name=name,
        description="Parallel isolated map followed by reduction.",
        environment=environment or EnvironmentSpec(),
        roles=role_map,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=stages,
    )
    wf.validate_workflow()
    return wf


def pipeline(
    *,
    name: str = "pipeline",
    stages: list[StageSpec],
    roles: dict[str, RoleSpec] | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    verifier: VerifierSpec | None = None,
    wire_sequentially: bool = True,
) -> WorkflowSpec:
    """Sequential stage chain (`stage_0 -> stage_1 -> ...`) with automatic read-only handoff."""
    if not stages:
        raise ValueError("pipeline requires at least one stage.")

    wired: list[StageSpec] = []
    for idx, stage in enumerate(stages):
        if wire_sequentially and idx > 0 and not stage.depends_on:
            prev_name = wired[idx - 1].name
            inputs = list(stage.inputs)
            if not isinstance(stage, CommandStage) and not any(
                i.from_stage == prev_name for i in inputs
            ):
                inputs.append(
                    StageInput(
                        from_stage=prev_name,
                        artifact="*",
                        mount_as=f"/inputs/{prev_name}",
                        read_only=True,
                    )
                )
            stage = stage.model_copy(update={"depends_on": [prev_name], "inputs": inputs})
        wired.append(stage)

    wf = WorkflowSpec(
        name=name,
        description="Sequential multi-stage pipeline with read-only artifact handoffs.",
        environment=environment or EnvironmentSpec(),
        roles=roles or {},
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=wired,
    )
    wf.validate_workflow()
    return wf


def swarm(
    *,
    name: str = "swarm",
    shared_prompt: str,
    peers: list[CollabParticipant],
    roles: dict[str, RoleSpec] | None = None,
    board: BoardConfig | None = None,
    outputs: list[StepOutput] | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Pure peer swarm: N containers talking freely over a scoped CollabBridge room."""
    wf = WorkflowSpec(
        name=name,
        description="Pure peer swarm: containers communicating freely over a scoped collab room.",
        environment=environment or EnvironmentSpec(),
        roles=roles or {},
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=[
            SwarmStage(
                name="swarm",
                shared_prompt=shared_prompt,
                participants=peers,
                board=board or BoardConfig(stop_when="all_done"),
                outputs=outputs or [],
            )
        ],
    )
    wf.validate_workflow()
    return wf


def loop(
    *,
    name: str = "loop",
    stages: list[TrialStage | MapStage | SwarmStage | CommandStage],
    max_iterations: int = 3,
    stop_command: str | None = None,
    carry_artifacts: bool = True,
    roles: dict[str, RoleSpec] | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Bounded iterative loop repeating `stages` up to `max_iterations` (or until `stop_command` exits 0)."""
    wf = WorkflowSpec(
        name=name,
        description="Bounded iterative workflow loop with artifact carry-over.",
        environment=environment or EnvironmentSpec(),
        roles=roles or {},
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=[
            LoopStage(
                name="loop",
                stages=stages,
                max_iterations=max_iterations,
                stop_command=stop_command,
                carry_artifacts=carry_artifacts,
            )
        ],
    )
    wf.validate_workflow()
    return wf


@dataclass(frozen=True)
class PatternInfo:
    name: str
    summary: str


PATTERN_CATALOG: dict[str, PatternInfo] = {
    "fanout": PatternInfo(
        name="fanout",
        summary="Parallel isolated scatter across N items or roles (quorum-capable, no reducer).",
    ),
    "map-reduce": PatternInfo(
        name="map-reduce",
        summary="Parallel scatter (single sandboxes or multi-container pods) -> agent or command reduce.",
    ),
    "pipeline": PatternInfo(
        name="pipeline",
        summary="Sequential stage chain with read-only artifact handoffs between sandboxes.",
    ),
    "swarm": PatternInfo(
        name="swarm",
        summary="Pure peer swarm: N containers talking freely over a scoped CollabBridge room.",
    ),
    "loop": PatternInfo(
        name="loop",
        summary="Bounded iterative loop with artifact carry-over and optional early-stop command.",
    ),
}


def sample_workflow_for_pattern(pattern_name: str) -> WorkflowSpec:
    """Return a clean starter `WorkflowSpec` for `flotilla patterns <name>`."""
    roles = {
        "worker_a": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
        "worker_b": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
    }
    if pattern_name == "fanout":
        return fanout(
            items=[
                ShardItem(id="item-1", prompt="Analyze input 1.", role="worker_a"),
                ShardItem(id="item-2", prompt="Analyze input 2.", role="worker_b"),
            ],
            roles=roles,
        )
    if pattern_name == "map-reduce":
        return map_reduce(
            items=[
                ShardItem(id="shard-1", prompt="Process shard 1.", role="worker_a"),
                ShardItem(id="shard-2", prompt="Process shard 2.", role="worker_b"),
            ],
            roles=roles,
            reduce_role="worker_a",
        )
    if pattern_name == "pipeline":
        return pipeline(
            roles=roles,
            stages=[
                TrialStage(
                    name="extract",
                    role="worker_b",
                    prompt="Inspect the workspace and write `/outputs/context.json`.",
                    outputs=[StepOutput(path="/outputs/context.json", required=True)],
                ),
                TrialStage(
                    name="transform",
                    role="worker_a",
                    prompt="Read `/inputs/extract/context.json` and write `/outputs/result.json`.",
                    outputs=[StepOutput(path="/outputs/result.json", required=True)],
                ),
            ],
        )
    if pattern_name == "swarm":
        return swarm(
            shared_prompt="Collaborate freely over `collab` to solve the task.",
            roles=roles,
            peers=[
                CollabParticipant(name="peer-1", role="worker_a", leader=True),
                CollabParticipant(name="peer-2", role="worker_b"),
                CollabParticipant(name="peer-3", role="worker_b"),
            ],
            outputs=[StepOutput(path="/outputs/result.json", required=True)],
        )
    if pattern_name == "loop":
        return loop(
            roles=roles,
            max_iterations=3,
            stages=[
                TrialStage(
                    name="step",
                    role="worker_a",
                    prompt="Draft or refine `/outputs/draft.md`.",
                    outputs=[StepOutput(path="/outputs/draft.md", required=True)],
                ),
                TrialStage(
                    name="review",
                    depends_on=["step"],
                    role="worker_b",
                    inputs=[StageInput(from_stage="step", artifact="*", mount_as="/inputs/step")],
                    prompt="Review `/inputs/step` and write `/outputs/feedback.json`.",
                    outputs=[StepOutput(path="/outputs/feedback.json", required=True)],
                ),
            ],
        )
    raise ValueError(
        f"Unknown pattern '{pattern_name}'. Available: {', '.join(sorted(PATTERN_CATALOG))}"
    )
