# Flotilla Architecture

## Core Thesis: Harbor as an Execution Environment -> Trivial Prod-to-Eval

[Harbor](https://github.com/laude-institute/harbor) provides container/sandbox provisioning (Docker, Modal, Daytona, Podman, GKE, ...), agent runners, artifact collection, concurrency queues, and ATIF trajectories.

When you skip the verifier (`verifier.disable = true`), Harbor becomes a **reproducible multi-agent execution environment**:

1. **Run production workflows in Harbor sandboxes** — no dummy `tests/test.sh` boilerplate.
2. **Every prod run emits `run-manifest.json`** — snapshotting runtime inputs, outputs, room transcripts, per-model costs, and ATIF trajectories for every node.
3. **Promote any prod node to a Harbor eval in one command** (`flotilla promote <run_dir> --node <name> --verifier test.sh --out <eval_dir>`) — freezing the exact inputs into `environment/_flotilla_assets/` and attaching a verifier.

## Unified Mental Model (GitHub Actions + Python SDK on Harbor)

Instead of two competing DAG frameworks, Flotilla has **one async `Run` engine** (`flotilla.run.Run`) with two ergonomic frontends:

1. **GitHub-Actions-style YAML (or TOML) workflows (`Workflow`)**:
   - Strictly Pydantic-validated (`extra="forbid"`), flat `jobs:` map with `needs` (parallel by default).
   - `uses = "./path/to/harbor-task"` runs any regular single-step or multi-step Harbor task directory.
   - `matrix = { ... }` fans out across isolated sandboxes (`max_parallel`, `min_succeeded` quorum).
   - `steps = [...]` runs sequential shell (`run`) and agent (`prompt`, optional `resume = true`) steps inside one container.
   - `[jobs.<id>.swarm]` runs N peer containers talking freely over `CollabBridge` (combine with `matrix` + `shards_per_pod` for warm multi-container pods!).
2. **Imperative Async Python SDK (`async with Flotilla.run(...) as r:`)**:
   - `r.harbor_task(...)`, `r.agent(...)`, `r.map(...)`, `r.pod_map(...)`, `r.swarm(...)`, `r.dag(...)`, plus thin helpers `fanout`, `map_reduce`, `pipeline`, `loop`.
   - Full Python `if/else`, dynamic fan-out, and loops with zero shell-escaping glue.
3. **Self-contained Harbor `task.toml` DAGs (`FlotillaTaskConfig`)**:
   - Stock Harbor-compatible `task.toml` with `[agents.*]` (`harness` + `model`), `[pools.*]`, `[execution]`, and `[[steps]]` (`agent`, `collab`, `swarm`, `command`, `loop`) executed by `FlotillaDagRunner` / `install_flotilla_runtime()`.

## Runtime Guarantees

- **Zero Dockerfile rebuilds during live prod runs:** Inter-job `inputs` are snapshotted to `run_dir/inputs/<node>/` and uploaded read-only into running containers via `ServiceEnvironment.upload_file` + `chmod -R a-w`. Inputs are only baked into `environment/_flotilla_assets/` + `Dockerfile` when freezing an immutable eval via `flotilla promote`.
- **Zero-leak isolation:** Static validators (`validate_workflow`, `validate_step_dag`) reject non-ancestor `inputs` (`DagIsolationError`). `CollabBridge` defaults to `transport = "host_relay"` (zero shared Docker volumes) and auto-injects `/usr/local/bin/collab`.
- **Heterogeneous agents & cost attribution:** `agents.<name>` cleanly separates identity (`name`), runtime CLI (`harness`), and LLM (`model`), scopes credentials via `scoped_exec_env`, selectively installs only the harnesses each container needs (`max_parallel_setup`), and aggregates per-model tokens/USD with resumed-prefix deduplication.
- **Blast-radius & rate-limit resilience:** Per-step retries (`StepRetryConfig`), quorum joins (`StepJoinConfig` + quorum-aware `_is_step_useful`), `degrade_to_leader`, `max_parallel_steps`, and `per_provider_concurrency`.
- **Dynamic swarms (`collab spawn` / `collab remove`):** When `board.dynamic = true`, the compiler auto-provisions `max_peers - len(initial_peers)` standby services (or leases from `board.standby_pool`). Authorized peers (`allow_spawn` / `allow_remove`: `"leader" | "any" | "none"`) queue control requests via `collab spawn` / `collab remove`; the host `FlotillaDagRunner` installs any requested agent harness on demand, attaches the new container into the live `CollabBridge` room, and cancels + recycles containers cleanly on removal.
- **Live & post-run swarm visualization (`flotilla viz`):** `Run` and `CollabBridge` stream structured events (`node_started`, `artifact_handoff`, `peer_joined`, `peer_removed`, `peer_done`, `message`, `node_finished`) to append-only `events.jsonl`. `flotilla viz` renders either a self-contained dark-mode HTML graph with dynamic spawn/remove arrows and time-scrubber playback, a live auto-refreshing HTTP server (`--serve`), or a Rich terminal topology (`--ascii`).

## Running in Production: Swarm Apps (Builder vs Consumer) on Modal

Flotilla separates **App Building** (`SwarmApp` / `workflow.yml` / Harbor sandboxes / `/builder/*`) from **App Consumption** (Web UI / HTTP + SSE API / `flotilla chat` & `flotilla call`):

- **Data Plane (Harbor `0.27.0` Modal Sandboxes):** Harbor's `ModalEnvironment` natively supports both single-container tasks (`_ModalDirect`) and multi-container Compose swarms (`_ModalDinD` with `service_exec`).
- **Control Plane (`flotilla.server` + `flotilla.deploy.modal_deploy`):**
  - `flotilla serve app.yml` serves the FastAPI Consumer + Builder app locally on Docker using `LocalTurnDispatcher` + `FileControlChannel`.
  - `flotilla deploy app.yml` bundles an inlined `app.yml` + `modal_app.py` running the exact same FastAPI app behind `@modal.asgi_app()`, dispatching turns to durable `@app.function()` workers (`provider_override="modal"`), persisting sessions/events/artifacts on `modal.Volume`, and routing live user messages, steering, and graceful cancellation through a session-partitioned `modal.Queue` (`ModalQueueControlChannel`).
  - Consumer SSE (`/sessions/{id}/stream`) projects `events.jsonl` into high-level status, `collab reply` responses, and artifacts while hiding internal peer chatter and container details; Builders inspect full internals, costs, live swarm viz, operator overrides, and 1-step evals (`POST /builder/sessions/{id}/eval` / `flotilla eval`) under `/builder/*` (separately guarded by `FLOTILLA_BUILDER_KEY`).
