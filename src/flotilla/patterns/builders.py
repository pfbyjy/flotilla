"""First-class typed Pydantic builders for canonical multi-agent DAG and swarm topologies.

Every builder returns a validated `WorkflowSpec` that can be run directly, compiled to
standard Harbor task directories, or dumped to TOML via `.model_dump_toml()`.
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


def blind_reconcile(
    *,
    name: str = "blind-reconcile",
    prompt: str,
    roles: dict[str, RoleSpec],
    worker_roles: list[str] | None = None,
    reconciler_role: str | None = None,
    reconciler_prompt: str | None = None,
    output_path: str = "/outputs/result.json",
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    retry: StepRetryConfig | None = None,
    min_succeeded: int | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """N physically isolated blind sandboxes -> 1 skeptical reconciler reading outputs read-only."""
    selected_workers = worker_roles or list(roles.keys())
    if len(selected_workers) < 2:
        raise ValueError("blind_reconcile requires at least 2 worker_roles.")
    rec_role = reconciler_role or selected_workers[0]
    step_retry = retry or StepRetryConfig(max_attempts=2)

    items = [
        ShardItem(
            id=f"blind-{idx}-{role_name}",
            role=role_name,
            prompt=(
                f"{prompt}\n\n"
                f"Work completely independently. Write your final structured output to `{output_path}`."
            ),
        )
        for idx, role_name in enumerate(selected_workers)
    ]

    wf = WorkflowSpec(
        name=name,
        description="Blind parallel fan-out across isolated sandboxes followed by reconciliation.",
        environment=environment or EnvironmentSpec(),
        roles=roles,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=[
            MapStage(
                name="blind_wave",
                items=items,
                outputs=[StepOutput(path=output_path, required=True)],
                retry=step_retry,
                min_succeeded=min_succeeded,
            ),
            TrialStage(
                name="reconcile",
                depends_on=["blind_wave"],
                role=rec_role,
                inputs=[
                    StageInput(
                        from_stage="blind_wave",
                        artifact="*",
                        mount_as="/inputs/blind_wave",
                        read_only=True,
                    )
                ],
                outputs=[StepOutput(path=output_path, required=True)],
                retry=step_retry,
                prompt=reconciler_prompt
                or (
                    "Inspect all independent blind outputs mounted read-only under "
                    "`/inputs/blind_wave`. Verify each claim against primary evidence, "
                    "resolve disagreements skeptically, and write the reconciled output "
                    f"to `{output_path}`."
                ),
            ),
        ],
    )
    wf.validate_workflow()
    return wf


def live_debate(
    *,
    name: str = "live-debate",
    prompt: str,
    roles: dict[str, RoleSpec],
    participant_roles: list[str] | None = None,
    debate_prompt: str | None = None,
    blind_wave: bool = True,
    board: BoardConfig | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    retry: StepRetryConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Single multi-container pod: blind Wave-1 (optional) -> live collab debate resuming sessions."""
    p_roles = participant_roles or list(roles.keys())[:2]
    if len(p_roles) < 2:
        raise ValueError("live_debate requires at least 2 participant_roles.")

    wf = WorkflowSpec(
        name=name,
        description="Isolated blind pass followed by live peer debate inside a multi-container pod.",
        environment=environment or EnvironmentSpec(),
        roles=roles,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=[
            PodMapStage(
                name="debate_pod",
                items=[ShardItem(id="primary", prompt=prompt)],
                shards_per_pod=1,
                participant_roles=p_roles,
                blind_wave=blind_wave,
                debate_prompt=debate_prompt
                or (
                    "Review your partner's read-only independent findings, challenge unsupported "
                    "claims over `collab`, and produce an agreed final JSON report."
                ),
                board=board or BoardConfig(stop_when="leader_done"),
                retry=retry or StepRetryConfig(max_attempts=2),
            )
        ],
    )
    wf.validate_workflow()
    return wf


def live_split(
    *,
    name: str = "live-split",
    prompt: str,
    roles: dict[str, RoleSpec],
    peer_roles: list[str] | None = None,
    output_path: str = "/outputs/merged.json",
    board: BoardConfig | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Direct live-collab split-and-merge room (no blind wave)."""
    selected = peer_roles or list(roles.keys())[:2]
    if len(selected) < 2:
        raise ValueError("live_split requires at least 2 peer_roles.")

    participants = [
        CollabParticipant(
            name=f"worker-{idx}",
            service=f"worker-{idx}",
            role=role_name,
            leader=(idx == 0),
            on_error="fail_step" if idx == 0 else "degrade_to_leader",
            prompt=(
                "Coordinate with your peers on `collab` to partition the work cleanly, "
                "execute your assigned slice, and share results."
                + (
                    f" As leader, merge all verified slices and write `{output_path}` before `collab done`."
                    if idx == 0
                    else " Post your findings clearly before calling `collab done`."
                )
            ),
        )
        for idx, role_name in enumerate(selected)
    ]

    wf = WorkflowSpec(
        name=name,
        description="Direct live split-and-merge collaboration room across isolated containers.",
        environment=environment or EnvironmentSpec(),
        roles=roles,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=[
            SwarmStage(
                name="live_split",
                shared_prompt=prompt,
                participants=participants,
                board=board or BoardConfig(stop_when="leader_done"),
                outputs=[StepOutput(path=output_path, required=True)],
            )
        ],
    )
    wf.validate_workflow()
    return wf


def sharded_debate(
    *,
    name: str = "sharded-debate",
    shards: list[ShardItem],
    roles: dict[str, RoleSpec],
    participant_roles: list[str],
    editor_role: str,
    shards_per_pod: int = 3,
    include_scout: bool = True,
    scout_role: str | None = None,
    scout_prompt: str | None = None,
    debate_prompt: str | None = None,
    merge_command: str | None = None,
    editor_prompt: str | None = None,
    final_output_path: str = "/outputs/final_report.json",
    min_pods_succeeded: int | None = None,
    board: BoardConfig | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    retry: StepRetryConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Generalizes `swarm8` and `swarm22`: optional scout -> warm debate pods -> merge -> chief editor.

    - Wave 0 (optional): `scout` produces a read-only repo/context map shared with all pods to
      avoid N-way redundant codebase scanning.
    - Wave 1: `specialist_pods` (`PodMapStage`) batches `shards_per_pod` shards onto warm
      heterogeneous 2-container pods (blind A || blind B -> live collab debate with `resume_from`).
    - Wave 2: deterministic `merge_shards` (`CommandStage`, 0 LLM tokens) aggregates pod JSON files.
    - Wave 3: skeptical `chief_editor` (`TrialStage`) audits and publishes the final output.
    """
    step_retry = retry or StepRetryConfig(max_attempts=2)
    stages: list[StageSpec] = []
    pod_depends: list[str] = []
    pod_inputs: list[StageInput] = []

    if include_scout:
        s_role = scout_role or participant_roles[0]
        stages.append(
            TrialStage(
                name="scout",
                role=s_role,
                prompt=scout_prompt
                or (
                    "Map the workspace structure, key files, entrypoints, and test setup. "
                    "Write a concise shared reference guide to `/outputs/task-map.md`."
                ),
                outputs=[
                    StepOutput(path="/outputs/task-map.md", name="task-map.md", required=True)
                ],
                retry=step_retry,
            )
        )
        pod_depends.append("scout")
        pod_inputs.append(
            StageInput(
                from_stage="scout",
                artifact="task-map.md",
                mount_as="/inputs/task-map.md",
                read_only=True,
            )
        )

    stages.append(
        PodMapStage(
            name="specialist_pods",
            depends_on=pod_depends,
            inputs=pod_inputs,
            items=shards,
            shards_per_pod=shards_per_pod,
            participant_roles=participant_roles,
            blind_wave=True,
            debate_prompt=debate_prompt
            or (
                "Compare your blind analysis against your partner's read-only output. "
                "Challenge false positives and produce a concise agreed shard JSON."
            ),
            board=board or BoardConfig(stop_when="leader_done"),
            retry=step_retry,
            min_succeeded=min_pods_succeeded,
        )
    )

    default_merge_cmd = (
        "python3 - <<'PYEOF'\n"
        "import glob, json, os\n"
        "src = os.environ['FLOTILLA_INPUT_SPECIALIST_PODS']\n"
        "dst = os.path.join(os.environ['FLOTILLA_STAGE_OUTPUT_DIR'], 'merged_shards.json')\n"
        "merged = {}\n"
        "for p in sorted(glob.glob(os.path.join(src, '**', '*.json'), recursive=True)):\n"
        "    with open(p, encoding='utf-8') as f:\n"
        "        merged[os.path.relpath(p, src)] = json.loads(f.read())\n"
        "with open(dst, 'w', encoding='utf-8') as f:\n"
        "    json.dump(merged, f, indent=2)\n"
        "PYEOF"
    )
    stages.append(
        CommandStage(
            name="merge_shards",
            depends_on=["specialist_pods"],
            command=merge_command or default_merge_cmd,
        )
    )

    stages.append(
        TrialStage(
            name="chief_editor",
            depends_on=["merge_shards"],
            role=editor_role,
            inputs=[
                StageInput(
                    from_stage="merge_shards",
                    artifact="merged_shards.json",
                    mount_as="/inputs/merged_shards.json",
                    read_only=True,
                )
            ],
            outputs=[StepOutput(path=final_output_path, required=True)],
            retry=step_retry,
            prompt=editor_prompt
            or (
                "You are the skeptical chief editor. Audit `/inputs/merged_shards.json` against "
                "the actual workspace, drop unverified or duplicate findings, resolve cross-shard "
                f"conflicts, and write the final report to `{final_output_path}`."
            ),
        )
    )

    wf = WorkflowSpec(
        name=name,
        description="Scout -> sharded warm heterogeneous debate pods -> deterministic merge -> chief editor.",
        environment=environment or EnvironmentSpec(),
        roles=roles,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=stages,
    )
    wf.validate_workflow()
    return wf


def fanout_reduce(
    *,
    name: str = "fanout-reduce",
    items: list[ShardItem],
    roles: dict[str, RoleSpec],
    worker_role: str | None = None,
    reducer_role: str | None = None,
    reducer_prompt: str | None = None,
    reducer_command: str | None = None,
    output_path: str = "/outputs/result.json",
    min_succeeded: int | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    retry: StepRetryConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Independent parallel map across isolated sandboxes -> agent or deterministic reducer."""
    default_role = worker_role or next(iter(roles.keys()), None)
    step_retry = retry or StepRetryConfig(max_attempts=2)

    stages: list[StageSpec] = [
        MapStage(
            name="map",
            items=items,
            default_role=default_role,
            outputs=[StepOutput(path=output_path, required=True)],
            retry=step_retry,
            min_succeeded=min_succeeded,
        )
    ]

    if reducer_command is not None:
        stages.append(
            CommandStage(
                name="reduce",
                depends_on=["map"],
                command=reducer_command,
            )
        )
    else:
        stages.append(
            TrialStage(
                name="reduce",
                depends_on=["map"],
                role=reducer_role or default_role,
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
                prompt=reducer_prompt
                or (
                    "Synthesize all mapped outputs mounted read-only under `/inputs/map` "
                    f"and write the consolidated output to `{output_path}`."
                ),
            )
        )

    wf = WorkflowSpec(
        name=name,
        description="Parallel isolated fan-out map followed by reduction.",
        environment=environment or EnvironmentSpec(),
        roles=roles,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=stages,
    )
    wf.validate_workflow()
    return wf


def critique_revise(
    *,
    name: str = "critique-revise",
    producer_prompt: str,
    critic_prompt: str,
    roles: dict[str, RoleSpec],
    producer_role: str,
    critic_role: str,
    max_iterations: int = 3,
    stop_command: str | None = None,
    draft_path: str = "/outputs/draft.md",
    critique_path: str = "/outputs/critique.json",
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Bounded iterative producer <-> critic (or red-team vs blue-team) refinement loop."""
    wf = WorkflowSpec(
        name=name,
        description="Iterative producer/critic (red-blue) refinement loop with bounded rounds.",
        environment=environment or EnvironmentSpec(),
        roles=roles,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=[
            LoopStage(
                name="refinement_loop",
                max_iterations=max_iterations,
                stop_command=stop_command,
                carry_artifacts=True,
                stages=[
                    TrialStage(
                        name="produce",
                        role=producer_role,
                        inputs=[
                            StageInput(
                                from_stage="critique",
                                artifact="*",
                                mount_as="/inputs/prior_critique",
                                read_only=True,
                                required=False,
                            )
                        ],
                        outputs=[StepOutput(path=draft_path, required=True)],
                        prompt=(
                            f"{producer_prompt}\n\n"
                            "If `/inputs/prior_critique` exists, address every valid issue raised. "
                            f"Write your updated deliverable to `{draft_path}`."
                        ),
                    ),
                    TrialStage(
                        name="critique",
                        depends_on=["produce"],
                        role=critic_role,
                        inputs=[
                            StageInput(
                                from_stage="produce",
                                artifact="*",
                                mount_as="/inputs/draft",
                                read_only=True,
                            )
                        ],
                        outputs=[StepOutput(path=critique_path, required=True)],
                        prompt=(
                            f"{critic_prompt}\n\n"
                            "Audit the draft mounted read-only under `/inputs/draft`. "
                            f"Write structured JSON (`approved: bool`, `issues: [...]`) to `{critique_path}`."
                        ),
                    ),
                ],
            )
        ],
    )
    wf.validate_workflow()
    return wf


def pure_swarm(
    *,
    name: str = "pure-swarm",
    shared_prompt: str,
    peers: list[CollabParticipant],
    roles: dict[str, RoleSpec] | None = None,
    board: BoardConfig | None = None,
    outputs: list[StepOutput] | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Pure peer swarm: N isolated containers talking freely over a CollabBridge room (zero DAG edges)."""
    wf = WorkflowSpec(
        name=name,
        description="Pure peer swarm: containers collaborating freely over a scoped collab room.",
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


def hierarchical_pods(
    *,
    name: str = "hierarchical-pods",
    pods: dict[str, list[CollabParticipant]],
    pod_prompts: dict[str, str],
    roles: dict[str, RoleSpec],
    arbiter_role: str,
    arbiter_prompt: str,
    pod_output_path: str = "/outputs/pod_report.json",
    final_output_path: str = "/outputs/final.json",
    board: BoardConfig | None = None,
    environment: EnvironmentSpec | None = None,
    execution: ExecutionConfig | None = None,
    verifier: VerifierSpec | None = None,
) -> WorkflowSpec:
    """Multiple independent specialist swarm pods running in parallel -> executive arbiter."""
    if not pods:
        raise ValueError("hierarchical_pods requires at least one pod.")

    stages: list[StageSpec] = []
    pod_names: list[str] = []
    arbiter_inputs: list[StageInput] = []

    for pod_name, participants in pods.items():
        pod_names.append(pod_name)
        stages.append(
            SwarmStage(
                name=pod_name,
                shared_prompt=pod_prompts.get(pod_name, f"Specialist pod `{pod_name}`."),
                participants=participants,
                board=(board or BoardConfig(stop_when="leader_done")).model_copy(
                    update={"room_id": pod_name}
                ),
                outputs=[StepOutput(path=pod_output_path, required=True)],
            )
        )
        arbiter_inputs.append(
            StageInput(
                from_stage=pod_name,
                artifact="*",
                mount_as=f"/inputs/{pod_name}",
                read_only=True,
            )
        )

    stages.append(
        TrialStage(
            name="arbiter",
            depends_on=pod_names,
            role=arbiter_role,
            inputs=arbiter_inputs,
            outputs=[StepOutput(path=final_output_path, required=True)],
            prompt=arbiter_prompt,
        )
    )

    wf = WorkflowSpec(
        name=name,
        description="Parallel specialist swarm pods feeding a final arbiter.",
        environment=environment or EnvironmentSpec(),
        roles=roles,
        execution=execution or ExecutionConfig(),
        verifier=verifier,
        stages=stages,
    )
    wf.validate_workflow()
    return wf


@dataclass(frozen=True)
class PatternInfo:
    name: str
    summary: str
    kind: str


PATTERN_CATALOG: dict[str, PatternInfo] = {
    "blind-reconcile": PatternInfo(
        name="blind-reconcile",
        summary="N physically isolated blind sandboxes -> 1 skeptical reconciler.",
        kind="DAG",
    ),
    "live-debate": PatternInfo(
        name="live-debate",
        summary="Optional blind Wave-1 -> live 2-way/N-way collab debate pod with session resume.",
        kind="Pod DAG",
    ),
    "live-split": PatternInfo(
        name="live-split",
        summary="Direct live-collab room where peers split work dynamically and leader merges.",
        kind="Swarm",
    ),
    "sharded-debate": PatternInfo(
        name="sharded-debate",
        summary="Scout -> warm sharded debate pods (swarm8/swarm22) -> deterministic merge -> chief editor.",
        kind="Hierarchical DAG",
    ),
    "fanout-reduce": PatternInfo(
        name="fanout-reduce",
        summary="Parallel isolated map over shards (quorum-capable) -> agent or command reducer.",
        kind="DAG",
    ),
    "critique-revise": PatternInfo(
        name="critique-revise",
        summary="Bounded iterative producer <-> critic (red-team vs blue-team) loop.",
        kind="Loop DAG",
    ),
    "pure-swarm": PatternInfo(
        name="pure-swarm",
        summary="N flat peer containers talking freely over a scoped CollabBridge room (zero DAG edges).",
        kind="Pure Swarm",
    ),
    "hierarchical-pods": PatternInfo(
        name="hierarchical-pods",
        summary="Multiple specialist swarm pods running in parallel -> executive arbiter.",
        kind="Hierarchical Swarm",
    ),
}


def sample_workflow_for_pattern(pattern_name: str) -> WorkflowSpec:
    """Return a clean starter `WorkflowSpec` for `flotilla patterns <name>`."""
    roles = {
        "proposer": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
        "critic": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
        "editor": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
    }
    if pattern_name == "blind-reconcile":
        return blind_reconcile(
            prompt="Audit the repository for correctness bugs and edge cases.",
            roles=roles,
            worker_roles=["proposer", "critic"],
            reconciler_role="editor",
        )
    if pattern_name == "live-debate":
        return live_debate(
            prompt="Analyze the target architecture and identify top 5 failure modes.",
            roles=roles,
            participant_roles=["proposer", "critic"],
        )
    if pattern_name == "live-split":
        return live_split(
            prompt="Partition the audit across backend and frontend, then merge findings.",
            roles=roles,
            peer_roles=["proposer", "critic"],
        )
    if pattern_name == "sharded-debate":
        shards = [
            ShardItem(id=f"section-{i}", prompt=f"Audit section {i} for defects.")
            for i in range(1, 7)
        ]
        return sharded_debate(
            shards=shards,
            roles=roles,
            participant_roles=["proposer", "critic"],
            editor_role="editor",
            shards_per_pod=3,
        )
    if pattern_name == "fanout-reduce":
        items = [
            ShardItem(id="module-a", prompt="Review module A."),
            ShardItem(id="module-b", prompt="Review module B."),
        ]
        return fanout_reduce(
            items=items, roles=roles, worker_role="proposer", reducer_role="editor"
        )
    if pattern_name == "critique-revise":
        return critique_revise(
            producer_prompt="Draft an RFC for zero-downtime schema migration.",
            critic_prompt="Red-team the RFC for rollback hazards, locking bugs, and edge cases.",
            roles=roles,
            producer_role="proposer",
            critic_role="critic",
            max_iterations=3,
        )
    if pattern_name == "pure-swarm":
        return pure_swarm(
            shared_prompt="Collaborate freely to diagnose and fix the failing service.",
            roles=roles,
            peers=[
                CollabParticipant(name="alice", role="proposer", leader=True),
                CollabParticipant(name="bob", role="critic"),
                CollabParticipant(name="carol", role="critic"),
            ],
        )
    if pattern_name == "hierarchical-pods":
        return hierarchical_pods(
            pods={
                "security_pod": [
                    CollabParticipant(name="sec-a", role="proposer", leader=True),
                    CollabParticipant(name="sec-b", role="critic"),
                ],
                "perf_pod": [
                    CollabParticipant(name="perf-a", role="proposer", leader=True),
                    CollabParticipant(name="perf-b", role="critic"),
                ],
            },
            pod_prompts={
                "security_pod": "Audit authentication, authorization, and secret handling.",
                "perf_pod": "Profile hot paths, query latency, and memory leaks.",
            },
            roles=roles,
            arbiter_role="editor",
            arbiter_prompt="Synthesize `/inputs/security_pod` and `/inputs/perf_pod` into a prioritized action plan.",
        )
    raise ValueError(
        f"Unknown pattern '{pattern_name}'. Available: {', '.join(sorted(PATTERN_CATALOG))}"
    )
