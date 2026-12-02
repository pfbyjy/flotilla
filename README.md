# Flotilla

**Run multi-agent, multi-provider swarms and DAGs in [Harbor](https://github.com/laude-institute/harbor), observe how they behave, and turn any run into an eval.**

Flotilla separates **control** from **autonomy** on top of Harbor sandboxes:

- **DAGs — when you want control.** Declare explicit stages (`jobs:`, `needs:`, read-only `inputs:`, `matrix:` fan-outs) with per-node failure policies (`retry:`, `on_error: fallback` + `fallback_agent:`, `on_error: continue`, and `join: quorum`).
- **Swarms — when you want autonomy.** Give one or more agents a sandbox budget (`dynamic: true`, `max_peers`, `allow_spawn: any`), a pool of models/harnesses across providers, and `collab` primitives (`spawn`, `post`, `read`, `remove`, `reply`, `done`) — then stay out of their way and let them self-organize.
- **Hybrid — mix both.** Embed a swarm room inside a DAG stage, or let a Python workflow decide when to spawn a swarm.
- **Observe everything (`flotilla viz`).** One unified live **`Graph`** + **`Workflow YAML`** visualizer with ahead-of-time planned DAG layout, embedded compound swarm rooms showing live peer messages and `+ SPAWN` / `× REMOVE` arrows, provider/model badges, per-model costs, and time-scrubber replay.
- **Turn any run into an eval in one step (`flotilla eval`).** Run a Harbor eval straight against any local run or deployed Modal session (optionally swapping `--model` or `--harness`) to grade and benchmark against real production runs.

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

## 1. Autonomous Swarms (Give Infra, Not a Script)

Start from a single seed agent with a container budget and multi-provider agent pool — no scripted choreography ([examples/modal_autonomous_swarm.yml](examples/modal_autonomous_swarm.yml)):

```yaml
name: autonomous-swarm
agents:
  sonnet:
    harness: claude-code
    model: anthropic/claude-sonnet-4-6
  gemini:
    harness: gemini-cli
    model: google/gemini-3.1-flash-lite
  codex:
    harness: codex
    model: openai/gpt-6.2-sol

jobs:
  swarm:
    outputs: [/outputs/answer.md]
    swarm:
      dynamic: true
      max_peers: 5
      allow_spawn: any     # "leader" | "any" | "none"
      allow_remove: any
      board:
        stop_when: leader_done
      prompt: Solve the user's request thoroughly using the sandbox & model budget as you see fit.
      peers:
        - name: lead
          agent: sonnet
          leader: true
```

Inside containers, Flotilla injects `/usr/local/bin/collab` (works in Python and minimal POSIX `sh` images) and tells peers what models and container budget are available:

```bash
collab spawn stress-tester --agent gemini --prompt "Write torn-write fault-injection tests for this WAL..."
collab post "Found CRC32 framing bug on partial tail frames" --to lead
collab peers
collab remove stress-tester --reason "tests verified"
collab reply --file /outputs/answer.md
collab done "complete"
```

---

## 2. Controlled DAGs & Failure Policies (Mix Providers + Hybrid Swarms)

When you *do* want deterministic stages, read-only artifact handoffs, parallel fan-out, and explicit failure handling, define `jobs:` with `needs:`, `inputs:`, `retry:`, `on_error:`, and `join:` ([examples/modal_flagship_app.yml](examples/modal_flagship_app.yml)):

```yaml
jobs:
  spec:
    agent: haiku
    retry: { max_attempts: 2, backoff_sec: 3.0 }
    prompt: Write a JSON spec to /outputs/spec.json.
    outputs: [/outputs/spec.json]

  impl_claude:
    needs: [spec]
    agent: sonnet
    inputs: { /inputs/spec.json: spec:spec.json }
    outputs: [/outputs/impl_claude.py]
    prompt: Implement /inputs/spec.json in /outputs/impl_claude.py.

  impl_gemini:
    needs: [spec]
    agent: gemini
    retry: { max_attempts: 2 }
    on_error: fallback       # "fail" | "continue" | "fallback"
    fallback_agent: sonnet   # automatic cross-provider failover
    inputs: { /inputs/spec.json: spec:spec.json }
    outputs: [/outputs/impl_gemini.py]
    prompt: Implement /inputs/spec.json in /outputs/impl_gemini.py.

  test_suite:
    needs: [spec]
    agent: haiku
    on_error: continue       # optional node; workflow continues if this fails
    inputs: { /inputs/spec.json: spec:spec.json }
    outputs: [/outputs/test_suite.py]
    prompt: Write a blind unittest suite to /outputs/test_suite.py.

  judge:
    needs: [impl_claude, impl_gemini, test_suite]
    join: { mode: quorum, min_succeeded: 2, allow_failed_inputs: true }
    inputs:
      /inputs/impl_claude.py: impl_claude:impl_claude.py
      /inputs/impl_gemini.py: impl_gemini:impl_gemini.py
      /inputs/test_suite.py: test_suite:test_suite.py
    outputs: [/outputs/verdict.json, /outputs/answer.md]
    agent: opus
    prompt: Test both implementations and write /outputs/answer.md.
```

Run workflows, regular Harbor tasks, or async Python directly:

```bash
flotilla validate examples/workflow.yml
flotilla run examples/workflow.yml
flotilla run ./tasks/my-harbor-task           # execution mode (verifier skipped)
flotilla run ./tasks/my-harbor-task --verify  # eval mode (runs Harbor verifier)
```

For per-peer / per-agent container environments (`environments:`) and the async Python SDK (`async with Flotilla.run(...) as r:`), see [examples/workflow.yml](examples/workflow.yml) and [examples/python_run.py](examples/python_run.py).

---

## 3. Deploy as a Live App on Modal (Builder vs Consumer)

Wrap any swarm or DAG in an `app.yml` so **Consumers** interact with a clean chat/API surface without seeing Harbor or containers, while **Builders** get `/builder/*` for live viz, mid-run steering/spawning, and 1-step evals:

```bash
flotilla serve examples/modal_autonomous_swarm.yml              # local Docker
flotilla deploy examples/modal_autonomous_swarm.yml --env testing  # Modal cloud

flotilla chat https://<org>--flotilla-swarm-web.modal.run
flotilla call https://<org>--flotilla-swarm-web.modal.run "Build and benchmark a crash-safe WAL KV store"
```

- **Consumer surface** (`FLOTILLA_API_KEY`): `GET /`, `GET /info`, `POST /sessions`, `POST /sessions/{id}/messages` *(steers live if running, starts next turn if idle)*, `GET /sessions/{id}/stream` *(SSE)*, `GET /sessions/{id}/artifacts/{path}`, `POST /sessions/{id}/stop`.
- **Builder surface** (`FLOTILLA_BUILDER_KEY`): `GET /builder/sessions`, `GET /builder/sessions/{id}/viz`, `GET /builder/sessions/{id}/events`, `POST /builder/sessions/{id}/control` *(operator `steer`/`spawn`/`remove`/`cancel`)*, `POST /builder/sessions/{id}/eval`.

---

## 4. Observe (`flotilla viz`) & Eval (`flotilla eval`)

```bash
# Visualize any local run (or open /builder/sessions/<id>/viz on Modal):
flotilla viz jobs/<run_dir> --open      # standalone interactive HTML
flotilla viz jobs/<run_dir> --serve     # live auto-refreshing server
flotilla viz jobs/<run_dir> --ascii     # terminal tree view

# 1-step Harbor eval straight from a live Modal session or local run:
flotilla eval https://<org>--flotilla-swarm-web.modal.run <session_id> \
  --require-artifact /outputs/answer.md \
  --model anthropic/claude-haiku-4-5-20251001

flotilla eval jobs/<run_dir> --verifier ./checks/test.sh
```

*(Need a standalone Harbor task folder to commit or run with `harbor run` / `oddish run`? Use `flotilla promote <run_dir> --out ./evals/case-01 --verifier test.sh`.)*

See [docs/architecture.md](docs/architecture.md) for isolation, `CollabBridge`, and Modal runtime internals.
