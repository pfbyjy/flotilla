"""Heterogeneous warm-pod map-reduce workflow.

Demonstrates:
- 11 shards batched 3-per-pod across 4 warm 2-container heterogeneous pods
  (`codex` + `claude-code`) with `resume_from` keeping prompt caches hot
- Quorum tolerance (`min_succeeded=3`) + per-step retries so 1 transient 429
  never kills the entire run
- Read-only artifact handoff into the reducer stage

Validate:
    flotilla validate examples/map_reduce.py:workflow

Compile:
    flotilla compile examples/map_reduce.py:workflow --out /tmp/map-reduce
"""

from flotilla import (
    BoardConfig,
    EnvironmentSpec,
    ExecutionConfig,
    RoleSpec,
    ShardItem,
    StepRetryConfig,
    map_reduce,
)

SHARDS = [f"shard-{i:02d}" for i in range(1, 12)]

workflow = map_reduce(
    name="hetero-pod-map-reduce",
    items=[
        ShardItem(
            id=shard,
            prompt=(
                f"Analyze `{shard}` thoroughly for defects and edge cases. "
                "Ground every finding in exact file paths and line numbers."
            ),
        )
        for shard in SHARDS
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
    pod_roles=["sol", "sonnet"],
    shards_per_pod=3,  # 11 shards -> 4 warm 2-container pods
    blind_wave=True,
    reduce_role="sol",
    min_succeeded=3,  # Quorum: tolerate 1 pod failure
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
