# Flotilla

**Multi-agent DAGs, pure peer swarms, and prod-to-eval workflows built on [Harbor](https://github.com/laude-institute/harbor).**

Flotilla turns Harbor into a general multi-agent **execution environment**:

1. **Skip the verifier by default** — run production multi-agent DAGs and pure peer swarms directly in Harbor sandboxes (Docker, Modal, Daytona, Podman, ...) with zero dummy `test.sh` boilerplate.
2. **Trivial prod-to-eval flywheel** — every prod run writes a frozen `run-manifest.json` (inputs, assets, resolved specs, artifacts, ATIF trajectories). Turn any prod run into a reproducible Harbor eval task in one command with `flotilla promote`.
3. **Prompts-only DAGs or full Dockerfiles + assets** — define workflows in typed **Pydantic v2** Python or **TOML** (`task.toml` / `workflow.toml`), configured via **`pydantic-settings`** (`FLOTILLA_*` env vars, `.env`, `flotilla.toml`). Zero YAML DSL.
4. **Structured DAGs + Pure Swarms + Named Patterns** — run strict blind-wave DAGs, flat peer-to-peer container swarms (`CollabBridge`), or composable built-in patterns (`blind-reconcile`, `live-debate`, `live-split`, `sharded-debate`, `fanout-reduce`, `critique-revise`, `pure-swarm`, `hierarchical-pods`).

---

## Install

```bash
uv pip install -e .
# or with dev tools:
uv sync --extra dev
```

Requires Python 3.12+ and `harbor>=0.27.0`.

---

## Quickstart

### 1. Prompts-only DAG in `task.toml` (zero Dockerfile, zero verifier)

```toml
# examples/prompts_dag.toml
schema_version = "1.4"

[environment]
docker_image = "python:3.12-slim"

[verifier]
disable = true

[roles.proposer]
agent = "codex"
model = "openai/gpt-6.2-sol"
reasoning_effort = "high"

[roles.critic]
agent = "claude-code"
model = "anthropic/claude-sonnet-5-5"

[[steps]]
name = "blind_proposer"
service = "worker-a"
role = "proposer"
prompt = "Independently draft the spec and write /outputs/proposer.json."
[[steps.outputs]]
path = "/outputs/proposer.json"
name = "proposer.json"

[[steps]]
name = "blind_critic"
service = "worker-b"
role = "critic"
prompt = "Independently draft the spec and write /outputs/critic.json."
[[steps.outputs]]
path = "/outputs/critic.json"
name = "critic.json"

[[steps]]
name = "reconcile"
service = "main"
role = "proposer"
depends_on = ["blind_proposer", "blind_critic"]
prompt = "Compare /inputs/proposer.json and /inputs/critic.json (read-only) and write /outputs/final.json."
[[steps.inputs]]
from_step = "blind_proposer"
path = "proposer.json"
mount_as = "/inputs/proposer.json"
[[steps.inputs]]
from_step = "blind_critic"
path = "critic.json"
mount_as = "/inputs/critic.json"
[[steps.outputs]]
path = "/outputs/final.json"
```

Validate and compile to a Harbor-valid task directory:

```bash
flotilla validate examples/prompts_dag.toml
flotilla compile examples/prompts_dag.toml --out /tmp/prompts-dag
```

### 2. Pure Peer Swarm (containers talking freely, zero DAG edges)

```python
from flotilla import BoardConfig, CollabParticipant, RoleSpec, pure_swarm

workflow = pure_swarm(
    name="incident-triage",
    shared_prompt="Diagnose the service regression together and write /outputs/rca.json.",
    roles={
        "lead": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
        "analyst": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
    },
    peers=[
        CollabParticipant(name="lead", role="lead", leader=True),
        CollabParticipant(name="logs", role="analyst", on_error="degrade_to_leader"),
        CollabParticipant(name="profiler", role="analyst", on_error="degrade_to_leader"),
    ],
    board=BoardConfig(transport="host_relay", stop_when="leader_done"),
)
```

Flotilla automatically injects `/usr/local/bin/collab` into every container (`collab post`, `collab read --wait`, `collab history`, `collab done`) and relays messages via the host with zero shared volumes.

### 3. Warm Sharded Debate Pods (`swarm8` / `swarm22` pattern)

```python
from flotilla import ExecutionConfig, RoleSpec, ShardItem, StepRetryConfig, sharded_debate

workflow = sharded_debate(
    name="qa-swarm8",
    shards=[ShardItem(id=f"section-{i}", prompt=f"Audit section {i}.") for i in range(1, 12)],
    roles={
        "sol": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
        "sonnet": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
    },
    participant_roles=["sol", "sonnet"],
    editor_role="sol",
    shards_per_pod=3,       # 11 shards -> 4 warm 2-container pods with resume_from
    include_scout=True,     # Wave-0 shared read-only task-map.md
    min_pods_succeeded=3,   # Quorum tolerance
    execution=ExecutionConfig(
        max_parallel_steps=4,
        max_parallel_setup=4,
        per_provider_concurrency={"openai": 8, "anthropic": 6},
    ),
    retry=StepRetryConfig(max_attempts=3, backoff_sec=5.0),
)
```

### 4. Production -> Eval Promotion

Run a workflow in production execution mode (verifier skipped by default), then freeze the run into a reproducible Harbor eval task:

```bash
flotilla run examples/sharded_debate.py:workflow --out jobs/prod-run-01

# Promote with a bash verifier or auto-generated artifact/JSON-schema checks:
flotilla promote jobs/prod-run-01 \
  --require-artifact /outputs/final_report.json \
  --out evals/qa-regression-01
```

The promoted directory includes frozen upstream inputs, environment files, prompts, `task.toml` (`verifier.disable = false`), `tests/test.sh`, and `provenance.json`, validated with `harbor.models.task.task.Task.is_valid_dir(..., disable_verification=False)`.

---

## Built-in Patterns

Run `flotilla patterns` to inspect all patterns or `flotilla patterns <name>` to dump a starter `workflow.toml`:

| Pattern | Kind | Topology |
|---|---|---|
| `blind-reconcile` | DAG | N physically isolated blind sandboxes -> 1 skeptical reconciler |
| `live-debate` | Pod DAG | Optional blind Wave-1 -> live collab debate pod resuming sessions |
| `live-split` | Swarm | Direct live-collab room where peers split work and leader merges |
| `sharded-debate` | Hierarchical DAG | Scout -> warm sharded debate pods -> deterministic merge -> chief editor |
| `fanout-reduce` | DAG | Parallel isolated map over shards (quorum-capable) -> reducer |
| `critique-revise` | Loop DAG | Bounded iterative producer <-> critic (red-team vs blue-team) loop |
| `pure-swarm` | Pure Swarm | N flat peer containers talking freely over `CollabBridge` |
| `hierarchical-pods` | Hierarchical Swarm | Parallel specialist swarm pods -> executive arbiter |

---

## Configuration (`pydantic-settings`)

`FlotillaSettings` loads automatically from environment variables (`FLOTILLA_*`, nested via `__`), `.env`, and `flotilla.toml`:

```toml
# flotilla.toml
default_image = "python:3.12-slim"
default_environment = "docker"
disable_verifier_by_default = true

[execution]
max_parallel_steps = 8
max_parallel_setup = 4
n_concurrent_trials = 4

[providers]
openai = 8
anthropic = 6
google = 6
```

See [docs/architecture.md](docs/architecture.md) for full details on isolation guarantees, heterogeneous roles, and operational resilience.
