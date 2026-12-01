# Flotilla

**Run multi-agent, multi-provider swarms in [Harbor](https://github.com/laude-institute/harbor), observe how they behave, and turn any run into an eval.**

Flotilla is built around three things:

1. **Run multi-agent, multi-provider swarms in Harbor** — combine different harnesses (`claude-code`, `codex`, `gemini-cli`, custom agents), models, and container environments inside isolated Harbor sandboxes. Express them as GitHub-Actions-style YAML workflows, dynamic swarms where agents add/remove peers at runtime (`collab spawn` / `collab remove`), normal async Python, or regular Harbor tasks — locally on Docker or deployed as a live App on Modal (`flotilla deploy`).
2. **Observe everything the swarm does** — every message, artifact handoff, spawn, removal, user reply, and per-model cost streams to `events.jsonl` and renders in an interactive visualizer (`flotilla viz`) with time-scrubber replay.
3. **Turn any run into an eval in one step** — run `flotilla eval` directly against any local run or deployed Modal session (with an optional `--model` or `--harness` override) to grade and benchmark changes against real production behavior.

---

## Install

```bash
uv pip install -e .
# with Modal cloud deployment support:
uv pip install -e ".[modal]"
# with dev tools:
uv sync --extra dev
```

Requires Python 3.12+ and `harbor>=0.27.0`.

---

## 1. Define & Run a Multi-Provider Swarm

Mix agents (`name` ≠ `harness` ≠ `model`), per-agent or per-peer `environments:`, matrix fan-outs, regular Harbor tasks (`uses:`), and peer swarms in strictly validated YAML ([examples/workflow.yml](examples/workflow.yml)):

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
  scout:
    agent: sonnet
    prompt: Map the repository structure and key entrypoints. Write /outputs/map.md.
    outputs: [/outputs/map.md]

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

```bash
flotilla validate examples/workflow.yml
flotilla run examples/workflow.yml

# Regular single Harbor tasks work directly too:
flotilla run ./tasks/my-harbor-task           # execution mode (verifier skipped)
flotilla run ./tasks/my-harbor-task --verify  # eval mode (runs Harbor verifier)
```

### Dynamic Swarms (`collab spawn` & `collab remove`)

Set `dynamic: true` to let authorized peers recruit and dismiss specialists at runtime ([examples/dynamic_swarm.yml](examples/dynamic_swarm.yml)):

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

Inside containers, peers coordinate via the auto-injected `collab` CLI (works in Python and minimal POSIX `sh` images):

```bash
collab post "Found JWT clock-skew issue in auth/middleware.py" --to lead
collab spawn auth-auditor --prompt "Audit token refresh" --agent debugger
collab reply "Root cause identified — preparing verified fix."
collab peers
collab remove auth-auditor --reason "findings received"
collab done "complete"
```

### Per-Job / Per-Agent / Per-Peer Environments

Give different agents or peers different Dockerfiles, images, or cloud providers (`peer.environment` → `job.environment` → `agent.environment` → `workflow.environment`):

```yaml
environments:
  py_backend:
    docker_image: ghcr.io/acme/py:3.12
    provider: modal
  web_frontend:
    dockerfile: ./environments/frontend.Dockerfile

jobs:
  fullstack:
    swarm:
      peers:
        - name: backend
          agent: sol
          environment: py_backend
          leader: true
        - name: web
          agent: sonnet
          environment: web_frontend
```

### Or Write Async Python

For arbitrary branching and loops, use the Python SDK directly ([examples/python_run.py](examples/python_run.py)):

```python
from flotilla import AgentSpec, Flotilla, Peer, map_reduce

sol = AgentSpec(harness="codex", model="openai/gpt-6.2-sol")
sonnet = AgentSpec(harness="claude-code", model="anthropic/claude-sonnet-5-5")

async with Flotilla.run("audit", agents={"sol": sol, "sonnet": sonnet}) as r:
    mapped, final = await map_reduce(
        r,
        items=[{"id": "auth"}, {"id": "billing"}, {"id": "queue"}],
        map_agent="sonnet",
        map_prompt="Audit ${{ matrix.id }} and write /outputs/out.json.",
        reduce_agent="sol",
    )
    if final.json("result.json").get("disputed"):
        await r.swarm(
            "tiebreak",
            peers=[Peer(name="lead", agent="sol", leader=True), Peer(name="critic", agent="sonnet")],
            dynamic=True,
            max_peers=4,
            inputs={"/inputs/result.json": final.output("result.json")},
            outputs=["/outputs/final.json"],
        )
```

---

## 2. Deploy as a Swarm App & Interact Live (Modal or Local)

Wrap any workflow or swarm in an `app.yml` ([examples/modal_demo_app.yml](examples/modal_demo_app.yml), [examples/app.yml](examples/app.yml)) to separate **App Builders** (who define, observe, steer, and eval swarms) from **App Consumers** (who just talk to the App):

```bash
# Run locally on Docker (Consumer UI at http://127.0.0.1:8000/, Builder Viz at /builder/sessions):
flotilla serve examples/modal_demo_app.yml

# Deploy to Modal (ASGI Web UI/API + Modal workers + Harbor Modal Sandboxes):
flotilla deploy examples/modal_demo_app.yml --env testing
```

Consumers talk to the deployed App via the Web UI (`GET /`), HTTP + SSE API, or CLI — without seeing Harbor, containers, or internal peer chatter:

```bash
flotilla chat https://<org>--flotilla-demo-swarm-web.modal.run
flotilla call https://<org>--flotilla-demo-swarm-web.modal.run "Audit auth/middleware.py"
```

- **Consumer surface** (optional `FLOTILLA_API_KEY`): `GET /` (Chat UI), `GET /info`, `POST /sessions`, `POST /sessions/{id}/messages` *(steers live if running, starts next turn if idle)*, `GET /sessions/{id}/stream` *(consumer-safe SSE)*, `GET /sessions/{id}/artifacts/{path}`, `POST /sessions/{id}/stop`.
- **Builder surface** (optional `FLOTILLA_BUILDER_KEY`): `GET /builder/sessions`, `GET /builder/sessions/{id}/viz`, `GET /builder/sessions/{id}/events`, `POST /builder/sessions/{id}/control` *(operator `steer`/`spawn`/`remove`/`cancel`)*, `POST /builder/sessions/{id}/eval`.

---

## 3. Observe Swarm Behavior (`flotilla viz`)

Inspect any local or live run's topology, peer-to-peer messages, dynamic `+ SPAWN` / `× REMOVE` arrows, artifact handoffs, and per-model cost with interactive time-scrubber playback:

```bash
flotilla viz jobs/repo-audit-20261201... --open         # standalone HTML visualizer
flotilla viz jobs/repo-audit-20261201... --serve        # live auto-refreshing server
flotilla viz jobs/repo-audit-20261201... --ascii        # Rich terminal summary
```

For deployed Modal apps, open `/builder/sessions/<session_id>/viz` directly in your browser.

---

## 4. Turn Any Run Into an Eval (`flotilla eval`)

Run a Harbor eval directly against any deployed Modal session or local run directory — no separate export/pull step:

```bash
# Evaluate a live deployed Modal session (optionally testing a different model or harness):
flotilla eval https://<org>--flotilla-demo-swarm-web.modal.run <session_id> \
  --require-artifact /outputs/answer.md \
  --model anthropic/claude-haiku-4-5-20251001

# Evaluate a local production run:
flotilla eval jobs/repo-audit-20261201... --verifier ./checks/test.sh
```

Under the hood, Flotilla freezes the recorded inputs, attaches your verifier, runs inside a fresh Harbor sandbox with `verify=True`, and reports pass/fail, rewards, and cost delta vs the production baseline.

*(Need a standalone Harbor task directory to commit to git or pass to `harbor run` / `oddish run`? `flotilla promote <run_dir> --out ./evals/case-01 --verifier test.sh` writes one directly.)*

---

## Patterns & Configuration

```bash
flotilla patterns              # list starter workflow templates
flotilla patterns swarm        # print starter swarm YAML
flotilla inspect <run_dir>     # inspect nodes, models, costs, and outputs
```

Global defaults live in `flotilla.toml`, `.env`, or `FLOTILLA_*` env vars. See [docs/architecture.md](docs/architecture.md) for isolation, `CollabBridge`, and Modal architecture details.
