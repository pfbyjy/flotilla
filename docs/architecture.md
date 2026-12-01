# Flotilla Architecture

## Core Thesis: Harbor as an Execution Environment -> Trivial Prod-to-Eval

[Harbor](https://github.com/laude-institute/harbor) already provides container/sandbox provisioning (Docker, Modal, Daytona, Podman, GKE, ...), agent runners, artifact collection, retries, concurrency queues, and ATIF trajectories.

When you skip the verifier (`verifier.disable = true`), Harbor stops being "just an eval harness" and becomes a **reproducible multi-agent execution environment**:

1. **Run production workflows in Harbor sandboxes** — no dummy `tests/test.sh` boilerplate.
2. **Every prod run emits `run-manifest.json`** — freezing the exact spec, assets, resolved inputs, staged artifacts, per-model usage, and ATIF trajectories.
3. **Promote any prod run to a Harbor eval in one command** (`flotilla promote <run_dir> --verifier test.sh --out <eval_dir>`) — freezing the prod inputs and attaching a verifier script or JSON Schema contract.

## Two-Plane Architecture

Flotilla splits orchestration cleanly across two composable planes, both configured with **Pydantic v2**, **`pydantic-settings`**, and **TOML** (zero YAML workflow DSL):

### 1. Inner Plane (`task.toml` DAG & Pure Swarm inside one Harbor sandbox)

Extends Harbor's `task.toml` cleanly (stock Harbor `TaskConfig` ignores extra keys while `FlotillaTaskConfig` validates everything strictly):

- `[roles.<name>]`: Heterogeneous agent/model/reasoning-effort/env profiles.
- `[execution]`: `max_parallel_steps`, `max_parallel_setup`, `per_provider_concurrency`, stagger, optional prebaked `agent_tools_cache_dir`, `disable_verifier = true`.
- `[pools.<name>]`: Dynamic service lease pools with sticky `resume_from` affinity and `reset_paths` cleanup.
- `[[steps]]`: Supports 5 modes:
  - `agent`: Single agent execution (supports `resume_from` to keep prompt caches warm across steps).
  - `collab`: Turn-based or free-form debate across peer containers with scoped `CollabBridge`.
  - `swarm`: Pure peer room — N containers talking freely with no DAG edges (`stop_when = "all_done" | "leader_done" | "quiescence" | "max_rounds"`).
  - `command`: Deterministic shell execution (0 LLM tokens).
  - `loop`: Bounded iterative sub-step cycle (keeps the outer DAG strictly acyclic).

### 2. Outer Plane (`WorkflowSpec` across multiple Harbor sandboxes)

Composes physically isolated Harbor sandboxes across 6 typed stage kinds (`StageSpec` discriminated union):

| Stage Kind | Purpose |
|---|---|
| `trial` | Single sandbox (single prompt or inner `FlotillaTaskConfig` DAG), optional `load_trajectory_from` |
| `map` | Fan-out N physically isolated sandboxes with quorum (`min_succeeded`) and per-item retries |
| `pod_map` | Fan-out M small multi-container pods (e.g. 4 warm 2-container debate pods batching 3 shards each with `resume_from`) |
| `swarm` | Pure peer swarm across N containers talking over a scoped `CollabBridge` room |
| `command` | Deterministic host command (merge, filter, gate — 0 LLM tokens) |
| `loop` | Bounded iterative refinement (`critique-revise` / red-team vs blue-team) carrying artifacts across rounds |

## Hard-Won Production Guarantees

Flotilla is designed directly around failure modes observed in large live multi-container swarms:

1. **Zero-Leak Isolation**
   - Static validator (`validate_step_dag`, `validate_workflow`) rejects any `from_step` / `from_stage` not in strict transitive `ancestors` (`DagIsolationError`). Blind siblings cannot read each other's outputs.
   - Host stages `[[steps.inputs]]` read-only (`chmod -R a-w`) and `[[steps.files]]` per-step (never baking rubrics into shared images).
   - `CollabBridge` defaults to `transport = "host_relay"` (zero shared Docker volumes between containers!) and injects `/usr/local/bin/collab` automatically.
2. **Heterogeneous Models & Cost Attribution**
   - Different roles/models per step and per collab participant (e.g. `gpt-6.2-sol` + `claude-sonnet-5-5`).
   - `prepare()` only installs the agent CLIs each container actually uses (`plan.service_roles`), bounded by `max_parallel_setup`.
   - `scoped_exec_env` isolates per-role credentials; `aggregate_step_usage()` aggregates per-model tokens & USD cost with resumed-prefix deduplication.
3. **Blast-Radius & Rate-Limit Resilience**
   - `StepRetryConfig` retries only the failing step/container on transient 429s/timeouts instead of killing the entire swarm.
   - `StepJoinConfig(mode="quorum", min_succeeded=K)` + quorum-aware `_is_step_useful()` prevents sibling cancellation when downstream steps can still reach quorum.
   - `max_parallel_steps` + `per_provider_concurrency` + `setup_stagger_ms` prevent org TPM/429 storms.
   - Optional Wave-0 `scout` + `PodMapStage(shards_per_pod=3)` cuts cold-container prompt-cache blowup.
