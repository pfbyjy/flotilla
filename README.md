# Flotilla

**GitHub-Actions-style multi-agent workflows, pure peer swarms, and prod-to-eval on [Harbor](https://github.com/laude-institute/harbor).**

Flotilla turns Harbor into a general multi-agent **execution environment**:

1. **Skip the verifier by default** — run regular Harbor tasks, multi-job workflows, and pure peer swarms directly in Harbor sandboxes (Docker, Modal, Daytona, Podman, ...) with zero dummy `tests/test.sh`.
2. **GitHub-Actions-style YAML workflows OR normal async Python** — write `jobs:` with `needs`, `matrix`, `uses`, `steps`, and `swarm` in strictly Pydantic-validated YAML (or TOML), or write normal Python (`async with Flotilla.run(...) as r:`) with real `if/else` and loops.
3. **Clear agent separation (`name` ≠ `harness` ≠ `model`)** — define reusable `agents:` with a `harness` (`codex`, `claude-code`, `gemini-cli`, ...) and `model` (`openai/gpt-6.2-sol`, `anthropic/claude-sonnet-5-5`, ...), or pass an inline `{ harness, model }` directly on any job or peer.
4. **Regular single Harbor tasks work natively** — `flotilla run ./tasks/my-task [--verify]`, `uses: ./tasks/my-task` in a workflow, or `await r.harbor_task("./tasks/my-task")` in Python.
5. **Deployable Swarm Apps (Builder vs Consumer separation)** — wrap any workflow or dynamic swarm in an `app.yml`, run locally via `flotilla serve` or ship to Modal via `flotilla deploy`. Consumers talk to the App through a clean Web UI, SSE/HTTP API, or `flotilla chat` / `flotilla call` without ever seeing Harbor, containers, or internal peers; builders get `/builder/*` for live swarm viz, direct overrides, and prod-to-eval promotion.
6. **Runtime artifact staging + trivial prod-to-eval** — in live runs, inter-job inputs are uploaded read-only via `upload_file` (no Docker image rebuilds). Every run saves `run-manifest.json`, and `flotilla promote` freezes any node + its snapshotted inputs + a verifier into a reproducible Harbor eval task.

---

## Install

```bash
uv pip install -e .
# with Modal cloud deployment support:
uv pip install -e ".[modal]"
# or with dev tools:
uv sync --extra dev
```

Requires Python 3.12+ and `harbor>=0.27.0`.

---

## Quickstart

### 1. Run a regular single Harbor task

```bash
# Execution mode (verifier skipped by default):
flotilla run ./tasks/my-harbor-task

# Eval mode (runs Harbor's verifier and records rewards):
flotilla run ./tasks/my-harbor-task --verify
```

### 2. GitHub-Actions-style workflow ([examples/workflow.yml](examples/workflow.yml))

```yaml
name: repo-audit
on: [manual, pr]

agents:
  sol:
    harness: codex
    model: openai/gpt-6.2-sol
    reasoning_effort: high
  sonnet:
    harness: claude-code
    model: anthropic/claude-sonnet-5-5

jobs:
  # Job 1: single container
  scout:
    agent: sonnet
    prompt: Map the repository structure and key entrypoints. Write /outputs/map.md.
    outputs: [/outputs/map.md]

  # Job 2: matrix fan-out across isolated sandboxes (with quorum & retries)
  analyze:
    needs: [scout]
    agent: sol
    matrix:
      section: [auth, billing, queue]
    max_parallel: 3
    min_succeeded: 2
    inputs:
      /inputs/map.md: scout:map.md
    outputs: [/outputs/findings.json]
    prompt: Read /inputs/map.md and audit ${{ matrix.section }}. Write /outputs/findings.json.

  # Job 3: pure peer swarm (isolated containers talking via auto-injected `collab`)
  reconcile:
    needs: [analyze]
    inputs:
      /inputs/analyze: analyze:*
    outputs: [/outputs/final.json]
    swarm:
      prompt: Debate /inputs/analyze over `collab` and agree on /outputs/final.json.
      peers:
        - name: lead
          agent: sol
          leader: true
        - name: critic
          agent: sonnet
          on_error: degrade_to_leader
```

Mix regular Harbor tasks, named `environments:`, or inline agent/environment specs right into any workflow (precedence: `peer.environment` → `job.environment`/`image` → `agent.environment` → `workflow.environment`):

```yaml
environments:
  py_prebaked:
    docker_image: ghcr.io/acme/codex-py:3.12
    provider: modal
  frontend:
    dockerfile: ./environments/frontend.Dockerfile

agents:
  sol:
    harness: codex
    model: openai/gpt-6.2-sol
    environment: py_prebaked   # default container for this agent

jobs:
  existing_task:
    uses: ./tasks/fix-auth-bug
    agent:
      harness: codex
      model: openai/gpt-6.2-sol
    verify: true

  fullstack_room:
    swarm:
      prompt: Coordinate the API contract between backend and frontend.
      peers:
        - name: backend
          agent: sol           # inherits py_prebaked
          leader: true
        - name: web
          agent: sonnet
          environment: frontend # runs in frontend.Dockerfile!
```

```bash
flotilla validate examples/workflow.yml
flotilla run examples/workflow.yml
```

### 3. Or write normal async Python ([examples/python_run.py](examples/python_run.py))

```python
from flotilla import AgentSpec, Flotilla, Peer, map_reduce

sol = AgentSpec(harness="codex", model="openai/gpt-6.2-sol", reasoning_effort="high")
sonnet = AgentSpec(harness="claude-code", model="anthropic/claude-sonnet-5-5")

async with Flotilla.run("audit", agents={"sol": sol, "sonnet": sonnet}) as r:
    # Regular Harbor task
    base = await r.harbor_task("./tasks/my-task", agent="sol")

    # Isolated map-reduce (pass `peers=[...]` + `shards_per_pod=3` for warm multi-container pods)
    mapped, final = await map_reduce(
        r,
        items=[{"id": "auth"}, {"id": "billing"}, {"id": "queue"}],
        map_agent="sonnet",
        map_prompt="Audit ${{ matrix.id }} and write /outputs/out.json.",
        reduce_agent="sol",
        inputs={"/inputs/base": base.outputs_dir},
    )

    # Pure peer swarm (zero DAG edges, zero shared volumes via host_relay)
    if final.json("result.json").get("disputed"):
        await r.swarm(
            "tiebreak",
            peers=[Peer(name="lead", agent="sol", leader=True), Peer(name="critic", agent="sonnet")],
            prompt="Resolve the disputed findings and write /outputs/final.json.",
            inputs={"/inputs/result.json": final.output("result.json")},
            outputs=["/outputs/final.json"],
        )
```

### 4. Dynamic Swarms (`collab spawn` & `collab remove`) ([examples/dynamic_swarm.yml](examples/dynamic_swarm.yml))

Any swarm can be made **dynamic** (`dynamic: true`), letting authorized peers add and remove agents at runtime using the injected `collab` CLI (with automatic standby container provisioning & recycling):

```yaml
jobs:
  triage_and_fix:
    outputs: [/outputs/postmortem.json]
    swarm:
      dynamic: true
      max_peers: 5
      allow_spawn: leader    # "leader" | "any" | "none"
      allow_remove: leader   # "leader" | "any" | "none"
      board:
        stop_when: leader_done
      peers:
        - name: lead
          agent: commander
          leader: true
          prompt: Inspect the repo, spawn specialists as needed, then write /outputs/postmortem.json.
```

Inside the sandbox, agents control the swarm roster directly:

```bash
collab spawn auth-auditor --prompt "Audit JWT validation" --agent debugger
collab reply "Found the bug in auth/middleware.py — preparing fix."
collab peers
collab read --wait 20
collab remove auth-auditor --reason "findings received"
```

### 5. Deploy a Swarm as an App (Builder vs Consumer) ([examples/app.yml](examples/app.yml))

Wrap any workflow or dynamic swarm in an `app.yml` to expose a clean App interface to end users while keeping internal agents, sandboxes, and peer chatter encapsulated:

```yaml
name: incident-desk
description: Multi-agent incident triage & root-cause analysis desk.
mode: session            # "session" (multi-turn + live steering) or "task" (one-shot)
inputs:
  repo_url:
    type: string
    description: Optional Git repository URL to inspect
workflow_file: ./dynamic_swarm.yml
modal_secret_names: [flotilla-secrets]
```

**Builder commands (dev, deploy, inspect, promote):**

```bash
# 1. Validate both consumer interface and internal workflow:
flotilla validate examples/app.yml

# 2. Run locally on Docker (serves Consumer Web UI at http://127.0.0.1:8000/ and Builder Viz at /builder/sessions):
flotilla serve examples/app.yml

# 3. Deploy to Modal (generates & deploys ASGI FastAPI + Modal worker + Modal Sandboxes + Volume + Queue):
flotilla deploy examples/app.yml              # or --dry-run to inspect generated modal_app.py
```

**Consumer commands (zero YAML, Harbor, or container knowledge required):**

```bash
# Interactive multi-turn chat against any deployed App URL:
flotilla chat https://<org>--flotilla-incident-desk-web.modal.run

# One-shot call with live SSE streaming (or continue/steer an existing session with --session):
flotilla call https://<org>--flotilla-incident-desk-web.modal.run "Auth 500s on /login" --input severity=sev1
```

**Clean API separation:**
- **Consumer surface** (optional `FLOTILLA_API_KEY`): `GET /` (Web Chat UI), `GET /info`, `POST /sessions`, `POST /sessions/{id}/messages` (live steering if running, follow-up turn if idle), `GET /sessions/{id}/stream` (consumer-safe SSE — hides internal peer debates), `GET /sessions/{id}/artifacts/{path}`, `POST /sessions/{id}/stop`.
- **Builder surface** (optional `FLOTILLA_BUILDER_KEY`): `GET /builder/sessions`, `GET /builder/sessions/{id}/viz` (live Swarm Visualizer), `GET /builder/sessions/{id}/events` (raw internal stream), `POST /builder/sessions/{id}/control` (operator `steer`/`spawn`/`remove`/`cancel`), `POST /builder/sessions/{id}/promote` (1-click prod → Harbor eval).

### 6. Swarm & Workflow Visualizer (`flotilla viz`)

Every run writes an append-only `events.jsonl` stream (`node_started`, `artifact_handoff`, `peer_joined`, `peer_removed`, `peer_done`, `message`, `user_message`, `user_reply`, `node_finished`). Visualize any completed or in-progress run:

```bash
# Generate a self-contained interactive HTML visualizer (topology graph + spawn/remove arrows + time-scrubber playback):
flotilla viz jobs/repo-audit-20261201... --open

# Live auto-refreshing HTTP server while a swarm is running:
flotilla viz jobs/repo-audit-20261201... --serve --port 8765

# Quick terminal topology view:
flotilla viz jobs/repo-audit-20261201... --ascii
```

### 7. Prompts-only Harbor `task.toml` DAG ([examples/prompts_dag.toml](examples/prompts_dag.toml))

```bash
flotilla validate examples/prompts_dag.toml
flotilla compile examples/prompts_dag.toml --out /tmp/prompts-dag
```

### 8. Production -> Eval Promotion

Every `flotilla run` saves `run-manifest.json` with snapshotted inputs, outputs, transcripts, trajectories, and per-model costs:

```bash
flotilla inspect jobs/repo-audit-20261201...

flotilla promote jobs/repo-audit-20261201... \
  --node reconcile \
  --require-artifact /outputs/final.json \
  --out evals/repo-audit-case-01
```

The promoted directory freezes all runtime inputs into `environment/_flotilla_assets/`, writes `tests/test.sh` + `provenance.json`, sets `verifier.disable = false`, and passes `harbor.models.task.task.Task.is_valid_dir(..., disable_verification=False)`.

---

## Patterns & Configuration

List built-in patterns or print a starter YAML template:

```bash
flotilla patterns
flotilla patterns map-reduce
flotilla patterns swarm
flotilla patterns harbor-task
```

Global settings use `pydantic-settings` (`FLOTILLA_*` env vars with `__` nesting, `.env`, or `flotilla.toml`):

```toml
# flotilla.toml
default_image = "python:3.12-slim"
default_environment = "docker"
default_harness = "codex"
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

See [docs/architecture.md](docs/architecture.md) for isolation, `CollabBridge`, and resilience details.
