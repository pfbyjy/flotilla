"""Heterogeneous warm-pod sharded debate swarm (generalizing swarm8 / swarm22).

Demonstrates:
- Optional Wave-0 `scout` producing a shared read-only `task-map.md`
- 11 audit sections batched 3-per-pod across 4 warm 2-container heterogeneous pods
  (`gpt-6.2-sol` + `claude-sonnet-5-5`) with `resume_from` keeping prompt caches hot
- Quorum tolerance (`min_pods_succeeded=3`) + per-step retries so 1 transient 429
  never kills the entire swarm
- Deterministic `CommandStage` merge (0 LLM tokens) -> skeptical `chief_editor`

Validate:
    flotilla validate examples/sharded_debate.py:workflow

Compile:
    flotilla compile examples/sharded_debate.py:workflow --out /tmp/sharded-debate
"""

from flotilla import (
    BoardConfig,
    EnvironmentSpec,
    ExecutionConfig,
    RoleSpec,
    ShardItem,
    StepRetryConfig,
    sharded_debate,
)

SECTIONS = [
    "auth-and-sessions",
    "billing-and-ledger",
    "queue-and-retries",
    "sandbox-isolation",
    "storage-and-artifacts",
    "api-validation",
    "database-migrations",
    "concurrency-and-locks",
    "cli-compatibility",
    "observability-and-logs",
    "deployment-config",
]

workflow = sharded_debate(
    name="qa-sharded-debate-swarm8",
    shards=[
        ShardItem(
            id=section,
            prompt=(
                f"Audit the `{section}` subsystem for correctness bugs, security holes, "
                "and silent failure modes. Ground every finding in exact file paths and line numbers."
            ),
        )
        for section in SECTIONS
    ],
    roles={
        "sol": RoleSpec(
            agent="codex",
            model="openai/gpt-6.2-sol",
            reasoning_effort="high",
            n_concurrent=8,
        ),
        "sonnet": RoleSpec(
            agent="claude-code",
            model="anthropic/claude-sonnet-5-5",
            n_concurrent=6,
        ),
    },
    participant_roles=["sol", "sonnet"],
    editor_role="sol",
    shards_per_pod=3,  # 11 sections -> 4 warm 2-container pods (8 containers instead of 22!)
    include_scout=True,
    scout_role="sonnet",
    min_pods_succeeded=3,  # Quorum: tolerate 1 pod failure without aborting the run
    board=BoardConfig(transport="host_relay", stop_when="leader_done", max_rounds=10),
    environment=EnvironmentSpec(docker_image="python:3.12-slim"),
    execution=ExecutionConfig(
        max_parallel_steps=4,
        max_parallel_setup=4,
        n_concurrent_trials=4,
        per_provider_concurrency={"openai": 8, "anthropic": 6},
        setup_stagger_ms=500,
    ),
    retry=StepRetryConfig(max_attempts=3, backoff_sec=5.0),
)
