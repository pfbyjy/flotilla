"""Tests for dynamic swarm membership (`collab spawn` / `collab remove`), EventLog, and `flotilla viz`."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.trial.config import AgentConfig as HarborAgentConfig
from rich.console import Console
from typer.testing import CliRunner

from flotilla import (
    AgentSpec,
    BoardConfig,
    CollabParticipant,
    FlotillaCompiler,
    FlotillaDagRunner,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    StepOutput,
    Workflow,
    create_viz_server,
    load_viz_state,
    render_viz_html,
    render_viz_terminal,
)
from flotilla.cli import app
from flotilla.events import EventLog
from tests.test_collab_bridge import LocalIsolatedMultiServiceEnv
from tests.test_step_dag_runtime import FakeAgent


async def test_dynamic_swarm_spawn_remove_auth_cap_and_recycle(tmp_path: Path):
    """Single-seed dynamic swarm: spawn, auth rejection, max_peers cap, remove, container recycle."""
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    installed: list[tuple[str, str | None]] = []
    ran_peers: list[tuple[str, str, str | None]] = []

    async def on_setup(cfg: HarborAgentConfig, env: Any) -> None:
        installed.append((env.service, cfg.name))

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        id_res = await env.exec('printf "%s" "${FLOTILLA_PEER_NAME:-}"')
        peer_name = (id_res.stdout or "").strip()
        ran_peers.append((peer_name, env.service, cfg.name))
        ctx.model_usage = {
            cfg.model_name or "test/model": ModelUsage(
                n_input_tokens=50, n_output_tokens=20, cost_usd=0.05
            )
        }
        ctx.cost_usd = 0.05

        cli = "/usr/local/bin/collab"
        if peer_name == "lead":
            # 1. Spawn specialist onto standby-0
            sp1 = await env.exec(f'{cli} spawn spec1 --prompt "Audit auth" --agent specialist')
            assert sp1.return_code == 0, sp1.stderr

            # 2. Wait for spec1's report
            for _ in range(40):
                rd = await env.exec(f"{cli} read --wait 0.5 --json")
                msgs = json.loads(rd.stdout or "[]")
                if any(m["body"] == "SPEC1_FINDING" for m in msgs):
                    break
            else:
                raise AssertionError("lead never received SPEC1_FINDING")

            # 3. Try spawning while at max_peers=2 (must be rejected with control_error!)
            sp_over = await env.exec(f'{cli} spawn overflow --prompt "Too many"')
            assert sp_over.return_code == 0
            got_cap_err = False
            for _ in range(25):
                rd = await env.exec(f"{cli} read --wait 0.3 --json")
                msgs = json.loads(rd.stdout or "[]")
                if any(
                    m.get("tag") == "control_error" and "max_peers" in m.get("body", "")
                    for m in msgs
                ):
                    got_cap_err = True
                    break
            assert got_cap_err, "Expected max_peers control_error message"

            # 4. Remove spec1 to reclaim standby-0
            rm = await env.exec(f'{cli} remove spec1 --reason "reclaiming slot"')
            assert rm.return_code == 0, rm.stderr
            for _ in range(25):
                rd = await env.exec(f"{cli} read --wait 0.3 --json")
                msgs = json.loads(rd.stdout or "[]")
                if any(
                    "spec1" in m.get("body", "") and "removed" in m.get("body", "") for m in msgs
                ):
                    break

            # 5. Spawn spec2 onto recycled standby-0 with a DIFFERENT agent (`reviewer`)!
            sp2 = await env.exec(f'{cli} spawn spec2 --prompt "Verify fix" --agent reviewer')
            assert sp2.return_code == 0, sp2.stderr
            for _ in range(40):
                rd = await env.exec(f"{cli} read --wait 0.5 --json")
                msgs = json.loads(rd.stdout or "[]")
                if any(m["body"] == "SPEC2_DONE" for m in msgs):
                    break
            else:
                raise AssertionError("lead never received SPEC2_DONE")

            await env.upload_bytes(
                json.dumps({"ok": True, "spawned": ["spec1", "spec2"]}).encode(),
                "/outputs/summary.json",
            )
            await env.exec(f'{cli} done "dynamic swarm complete"')

        elif peer_name == "spec1":
            # Non-leader attempting spawn must be rejected (allow_spawn="leader")
            bad = await env.exec(f'{cli} spawn rogue --prompt "Unauthorized"')
            assert bad.return_code == 0
            await env.exec(f'{cli} post "SPEC1_FINDING"')
            # Stay alive briefly so lead tests max_peers + explicit removal cancellation
            await asyncio.sleep(10)

        elif peer_name == "spec2":
            # Verify spec2 ran on recycled standby-0 with reviewer harness
            assert env.service == "standby-0"
            assert cfg.name == "gemini-cli"
            # Verify XSS-unsafe payload inside message body gets safely escaped by viz later!
            await env.exec(f'{cli} post "SPEC2_DONE"')
            await env.exec(f'{cli} done "verified"')

    cfg = FlotillaTaskConfig(
        agents={
            "lead_agent": AgentSpec(harness="claude-code", model="anthropic/claude-sonnet-5-5"),
            "specialist": AgentSpec(harness="codex", model="openai/gpt-6.2-sol"),
            "reviewer": AgentSpec(harness="gemini-cli", model="google/gemini-3-pro"),
        },
        steps=[
            FlotillaStepConfig(
                name="dynamic_room",
                mode="swarm",
                prompt="Coordinate dynamically.",
                participants=[
                    CollabParticipant(name="lead", service="lead", agent="lead_agent", leader=True)
                ],
                board=BoardConfig(
                    transport="host_relay",
                    room_id="dyn-room",
                    stop_when="leader_done",
                    poll_interval_sec=0.05,
                    dynamic=True,
                    allow_spawn="leader",
                    allow_remove="leader",
                    max_peers=2,
                    standby_services=["standby-0"],
                ),
                outputs=[StepOutput(path="/outputs/summary.json", name="summary.json")],
            )
        ],
    )

    run_dir = tmp_path / "run_dynamic"
    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=run_dir,
        agent_builder=lambda acfg, ldir: FakeAgent(acfg, ldir, on_setup=on_setup, on_run=on_run),  # type: ignore[arg-type,return-value]
    )
    res = await runner.run()
    assert res.ok, res.failed_steps

    # Verify both spawned peers ran on standby-0 with their distinct harnesses
    peer_map = {name: (svc, harness) for name, svc, harness in ran_peers}
    assert peer_map["lead"] == ("lead", "claude-code")
    assert peer_map["spec1"] == ("standby-0", "codex")
    assert peer_map["spec2"] == ("standby-0", "gemini-cli")
    assert ("standby-0", "codex") in installed
    assert ("standby-0", "gemini-cli") in installed

    # Verify collected output & transcript
    summary = json.loads(res.collected_outputs["dynamic_room"]["summary.json"].read_text())
    assert summary == {"ok": True, "spawned": ["spec1", "spec2"]}

    tr_path = res.transcripts["dynamic_room"]
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    assert tr["removed_participants"] == {"spec1": "reclaiming slot"}
    actions = [(e["action"], e["peer"]) for e in tr["membership_events"]]
    assert ("joined", "lead") in actions
    assert ("spawned", "spec1") in actions
    assert ("removed", "spec1") in actions
    assert ("spawned", "spec2") in actions
    # Unauthorized spawn by spec1 should have produced a control_error message
    assert any(
        m["tag"] == "control_error" and "not authorized" in m["body"] for m in tr["messages"]
    )

    # Verify EventLog + Viz HTML + Viz HTTP Server + Viz CLI on this exact dynamic run!
    events = EventLog.load(run_dir / "events.jsonl")
    kinds = [e.kind for e in events]
    assert "peer_joined" in kinds
    assert "peer_removed" in kinds
    assert "message" in kinds
    assert "peer_done" in kinds

    # Append a script-tag injection test message to ensure HTML embedding escapes `</script>`
    EventLog(run_dir / "events.jsonl").emit(
        "message",
        node="dynamic_room",
        room_id="dyn-room",
        actor="lead",
        target="all",
        data={"seq": 999, "tag": "message", "body": "</script><img onerror=alert(1)>"},
    )

    state = load_viz_state(run_dir)
    assert len(state["rooms"]) == 1
    room = state["rooms"][0]
    assert room["dynamic"] is True
    peer_names = {p["name"] for p in room["peers"]}
    assert peer_names == {"lead", "spec1", "spec2"}

    html = render_viz_html(run_dir, live=False)
    assert "<!DOCTYPE html>" in html
    assert 'id="slider"' in html
    assert "spec1" in html and "spec2" in html
    assert "</script><img" not in html  # Escaped safely as <\/script>
    assert "<\\/script>" in html

    # Verify live HTTP server endpoints
    server = create_viz_server(run_dir, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "const LIVE_MODE = true;" in body
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
            assert resp.status == 200
            api_state = json.loads(resp.read().decode("utf-8"))
            assert api_state["rooms"][0]["room_id"] == "dyn-room"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"ok": True}
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)

    # Verify CLI `flotilla viz` both HTML output and `--ascii`
    cli_runner = CliRunner()
    out_html = tmp_path / "custom_viz.html"
    r_html = cli_runner.invoke(app, ["viz", str(run_dir), "--out", str(out_html)])
    assert r_html.exit_code == 0, r_html.output
    assert out_html.is_file()

    r_ascii = cli_runner.invoke(app, ["viz", str(run_dir), "--ascii"])
    assert r_ascii.exit_code == 0, r_ascii.output
    assert "dyn-room" in r_ascii.output
    assert "spec1" in r_ascii.output

    # Direct terminal renderer smoke check
    buf_console = Console(record=True)
    render_viz_terminal(run_dir, buf_console)
    rendered_text = buf_console.export_text()
    assert "spec2" in rendered_text


def test_dynamic_workflow_yaml_and_standby_auto_provisioning(tmp_path: Path):
    """YAML workflow supports single-seed dynamic swarms and compiler auto-provisions standbys."""
    yaml_text = """
name: elastic-swarm
agents:
  lead:
    harness: claude-code
    model: anthropic/claude-sonnet-5-5
  specialist:
    harness: codex
    model: openai/gpt-6.2-sol
jobs:
  investigate:
    swarm:
      dynamic: true
      max_peers: 4
      allow_spawn: leader
      allow_remove: leader
      board:
        stop_when: leader_done
      peers:
        - name: architect
          agent: lead
          leader: true
          prompt: "Start solo, spawn specialists as needed."
    outputs:
      - /outputs/report.json
"""
    wf = Workflow.model_validate_yaml(yaml_text)
    wf.validate_workflow()
    eff_board = wf.jobs["investigate"].swarm.effective_board()  # type: ignore[union-attr]
    assert eff_board.dynamic is True
    assert eff_board.max_peers == 4

    # Static swarm with only 1 peer must still be rejected!
    bad_yaml = yaml_text.replace("dynamic: true", "dynamic: false")
    with pytest.raises(ValueError, match="at least 2 peer"):
        Workflow.model_validate_yaml(bad_yaml)

    # Compiler auto-provisions standby-0, standby-1, standby-2 in docker-compose.yaml
    cfg = FlotillaTaskConfig(
        agents=wf.agents,
        steps=[
            FlotillaStepConfig(
                name="investigate",
                mode="swarm",
                participants=wf.jobs["investigate"].swarm.peers,  # type: ignore[union-attr]
                board=eff_board,
            )
        ],
    )
    compiled = FlotillaCompiler().compile_task_config(cfg, tmp_path / "compiled_dyn")
    compose = (compiled / "environment" / "docker-compose.yaml").read_text(encoding="utf-8")
    assert "standby-0:" in compose
    assert "standby-1:" in compose
    assert "standby-2:" in compose
    assert "standby-3:" not in compose


def test_viz_workflow_yaml_and_multi_provider_peer_models(tmp_path: Path):
    """Visualizer loads workflow.yml and preserves per-peer model/provider metadata."""
    from flotilla.agents.shell_agent import _estimate_cost, resolve_provider_and_model

    assert resolve_provider_and_model("anthropic/claude-sonnet-4-6") == (
        "anthropic",
        "claude-sonnet-4-6",
    )
    assert resolve_provider_and_model("google/gemini-3.5-flash") == ("google", "gemini-3.5-flash")
    assert resolve_provider_and_model("gemini/gemini-2.5-flash") == ("google", "gemini-2.5-flash")
    assert resolve_provider_and_model("openai/gpt-5") == ("openai", "gpt-5")
    assert resolve_provider_and_model("xai/grok-4") == ("xai", "grok-4")
    assert _estimate_cost("gemini-3.5-flash", 1_000_000, 1_000_000) == 0.75

    run_dir = tmp_path / "run_mp"
    run_dir.mkdir()
    wf_text = "name: mp-swarm\nagents:\n  sonnet:\n    model: anthropic/claude-sonnet-4-6\n"
    (run_dir / "workflow.yml").write_text(wf_text, encoding="utf-8")

    ev_log = EventLog(run_dir / "events.jsonl", run_id="mp-1")
    ev_log.emit(
        "peer_joined",
        node="collab",
        room_id="mp-room",
        peer="architect",
        data={
            "leader": True,
            "agent": "sonnet",
            "model": "anthropic/claude-sonnet-4-6",
            "provider": "anthropic",
            "service": "main",
            "dynamic": False,
        },
    )
    ev_log.emit(
        "peer_joined",
        node="collab",
        room_id="mp-room",
        peer="reviewer",
        data={
            "leader": False,
            "agent": "gemini",
            "model": "google/gemini-3.5-flash",
            "provider": "google",
            "service": "reviewer",
            "dynamic": False,
        },
    )

    state = load_viz_state(run_dir)
    assert state["workflow_yaml"] == wf_text
    assert state["workflow_source"] == "workflow.yml"
    peers = {p["name"]: p for p in state["rooms"][0]["peers"]}
    assert peers["architect"]["model"] == "anthropic/claude-sonnet-4-6"
    assert peers["architect"]["provider"] == "anthropic"
    assert peers["reviewer"]["model"] == "google/gemini-3.5-flash"
    assert peers["reviewer"]["provider"] == "google"

    html = render_viz_html(run_dir)
    assert "tabGraph" in html
    assert "tabYaml" in html
    assert "Workflow YAML" in html
    assert "google/gemini-3.5-flash" in html
    assert "anthropic/claude-sonnet-4-6" in html

    # Full DAG layout & planned edges are extracted ahead of time from workflow YAML (t=0)
    dag_dir = tmp_path / "run_dag_planned"
    dag_dir.mkdir()
    dag_yaml = """
name: planned-dag
agents:
  fast:
    harness: codex
    model: openai/gpt-5
  rev:
    harness: gemini-cli
    model: google/gemini-3.1-flash-lite
jobs:
  spec:
    agent: fast
    prompt: "Spec"
    outputs: [/outputs/spec.json]
  impl:
    needs: [spec]
    agent: rev
    inputs:
      /inputs/spec.json: spec:spec.json
    prompt: "Impl"
    outputs: [/outputs/impl.py]
"""
    (dag_dir / "workflow.yml").write_text(dag_yaml, encoding="utf-8")
    dag_state = load_viz_state(dag_dir)
    assert [n["name"] for n in dag_state["nodes"]] == ["spec", "impl"]
    assert dag_state["nodes"][0]["status"] == "pending"
    assert dag_state["nodes"][1]["model"] == "google/gemini-3.1-flash-lite"
    assert len(dag_state["planned_edges"]) == 1
    assert dag_state["planned_edges"][0]["from"] == "spec"
    assert dag_state["planned_edges"][0]["to"] == "impl"
    assert dag_state["planned_edges"][0]["artifact"] == "spec.json"


async def test_research_ledger_share_files_and_premature_done_gate(tmp_path: Path):
    """Research Ledger propagation, cross-sandbox share/fetch, and premature `done` rejection."""
    from flotilla.bridges.collab import CollabBridge
    from flotilla.runtime.service_env import ServiceEnvironment
    from tests.test_collab_bridge import LocalIsolatedMultiServiceEnv

    base_env = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    lead_env = ServiceEnvironment(base_env, "main")
    spec_env = ServiceEnvironment(base_env, "standby-0")

    lead_p = CollabParticipant(name="lead", service="main", leader=True)
    spec_p = CollabParticipant(name="falsifier", service="standby-0", leader=False)

    ev_log = EventLog(tmp_path / "events.jsonl", run_id="research-1")
    board = BoardConfig(
        transport="host_relay",
        room_id="goldbach-room",
        dynamic=True,
        max_peers=4,
        stop_when="leader_done",
        min_ledger_entries=2,
        min_peers_spawned=1,
    )
    bridge = CollabBridge(
        room_id="goldbach-room",
        board=board,
        participants=[lead_p],
        service_envs={"lead": lead_env},
        event_log=ev_log,
        node_name="swarm",
    )
    await bridge.setup()

    lead_cli_env = bridge.env_for_participant("lead")
    cli = "/usr/local/bin/collab"

    # 1. Premature `collab done` is rejected locally by the CLI before writing a marker.
    res_early = await lead_env.exec(f'{cli} done "just a textbook summary"', env=lead_cli_env)
    assert res_early.return_code == 1
    assert "Rejected premature done" in res_early.stderr

    # 2. Even if someone writes done/lead.json directly, host `_poll_done_markers` rejects it!
    await lead_env.upload_bytes(
        b'{"peer":"lead","summary":"bypass attempt"}',
        "/run/flotilla/board/goldbach-room/done/lead.json",
    )
    await bridge.sync_once()
    assert "lead" not in bridge.done_peers
    assert any(m.tag == "done_rejected" and m.to == "lead" for m in bridge.messages)

    # 3. Lead adds a hypothesis to the Research Ledger and shares a Python script.
    res_l1 = await lead_env.exec(
        f'{cli} ledger add --kind hypothesis --title "Weighted sieve" "Try weight w(n)."',
        env=lead_cli_env,
    )
    assert res_l1.return_code == 0
    await lead_env.upload_bytes(b"print('sieve ok')\n", "/workspace/sieve.py")
    res_share = await lead_env.exec(f"{cli} share /workspace/sieve.py", env=lead_cli_env)
    assert res_share.return_code == 0
    await bridge.sync_once()

    # 4. Spawned specialist peer automatically receives both ledger.json and shared/sieve.py.
    await bridge.add_peer(spec_p, spec_env, spawned_by="lead")
    spec_cli_env = bridge.env_for_participant("falsifier")

    res_shared = await spec_env.exec(f"{cli} shared", env=spec_cli_env)
    assert res_shared.return_code == 0
    assert "sieve.py" in res_shared.stdout

    res_fetch = await spec_env.exec(f"{cli} fetch sieve.py", env=spec_cli_env)
    assert res_fetch.return_code == 0
    assert "sieve ok" in res_fetch.stdout

    # 5. Specialist posts a refutation referencing L1 -> L1 automatically becomes `falsified`.
    res_l2 = await spec_env.exec(
        f'{cli} ledger add --kind refutation --ref L1 --title "Parity obstruction" "Fails at k=3."',
        env=spec_cli_env,
    )
    assert res_l2.return_code == 0
    await bridge.sync_once()

    res_list = await lead_env.exec(f"{cli} ledger list --json", env=lead_cli_env)
    assert res_list.return_code == 0
    ledger_rows = json.loads(res_list.stdout)
    assert len(ledger_rows) == 2
    assert ledger_rows[0]["id"] == "L1"
    assert ledger_rows[0]["status"] == "falsified"
    assert ledger_rows[1]["id"] == "L2"
    assert ledger_rows[1]["kind"] == "refutation"
    assert ledger_rows[1]["status"] == "verified"

    # 6. Now floor (2 ledger entries + 1 spawned peer) is met -> `collab done` succeeds!
    res_ok = await lead_env.exec(f'{cli} done "complete synthesis"', env=lead_cli_env)
    assert res_ok.return_code == 0
    await bridge.sync_once()
    assert "lead" in bridge.done_peers
    stop, reason = bridge.should_stop()
    assert stop is True
    assert reason == "leader_done"

    # 7. Export writes ledger.json + shared/sieve.py, and viz loads them cleanly.
    out_dir = tmp_path / "run_out"
    tr_path = out_dir / "trials" / "t1" / "step_artifacts" / "swarm" / "room-transcript.json"
    tr = bridge.export_transcript(tr_path)
    assert len(tr.ledger_entries) == 2
    assert tr.shared_files == ["sieve.py"]
    assert (tr_path.parent / "ledger.json").is_file()
    assert (tr_path.parent / "shared" / "sieve.py").read_text(
        encoding="utf-8"
    ) == "print('sieve ok')\n"

    (out_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (out_dir / "outputs" / "answer.md").write_text(
        "# Goldbach Report\n\nResult.\n", encoding="utf-8"
    )
    (out_dir / "events.jsonl").write_text(
        (tmp_path / "events.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )

    state = load_viz_state(out_dir)
    assert len(state["ledger"]) == 2
    assert state["ledger"][0]["status"] == "falsified"
    assert state["artifacts"][0]["name"] == "answer.md"
    assert any(a["name"] == "shared/sieve.py" for a in state["artifacts"])

    html = render_viz_html(out_dir)
    assert "tabLedger" in html
    assert "tabOutputs" in html
    assert "readerModal" in html
    assert "renderMarkdown" in html


def test_shell_agent_native_swarm_tool_schemas():
    """ShellToolAgent exposes native swarm/ledger/file-sharing tools across all 3 provider schemas."""
    from flotilla.agents.shell_agent import (
        AgentRuntimeContext,
        _canonical_tools,
        _to_anthropic_tools,
        _to_gemini_tools,
        _to_openai_tools,
    )

    # Standalone node gets bash only.
    solo_tools = _canonical_tools(None)
    assert [t["name"] for t in solo_tools] == ["bash"]

    # Dynamic swarm room gets first-class swarm, ledger, and file-sharing tools.
    ctx = AgentRuntimeContext(
        room_id="research-room",
        peer_name="lead",
        dynamic=True,
        can_spawn=True,
        can_remove=True,
        max_peers=5,
        agent_models={
            "opus": "anthropic/claude-opus-4-6",
            "gemini": "google/gemini-3.1-flash-lite",
        },
    )
    canon = _canonical_tools(ctx)
    names = {t["name"] for t in canon}
    assert {
        "bash",
        "spawn_peer",
        "remove_peer",
        "post_message",
        "read_messages",
        "record_ledger",
        "read_ledger",
        "share_file",
        "fetch_file",
        "reply_user",
        "finish_room",
    }.issubset(names)

    anth = _to_anthropic_tools(canon)
    assert all("input_schema" in t for t in anth)
    gem = _to_gemini_tools(canon)
    decls = gem[0]["functionDeclarations"]
    assert len(decls) == len(canon)
    rec = next(d for d in decls if d["name"] == "record_ledger")
    assert rec["parameters"]["properties"]["refs"]["type"] == "ARRAY"
    assert rec["parameters"]["properties"]["refs"]["items"]["type"] == "STRING"
    oai = _to_openai_tools(canon)
    assert all(t["type"] == "function" and "parameters" in t["function"] for t in oai)
    assert "spawn_peers" in names
    sp_gem = next(d for d in decls if d["name"] == "spawn_peers")
    assert sp_gem["parameters"]["properties"]["peers"]["items"]["type"] == "OBJECT"


def test_top_level_swarm_app_elastic_modal_and_builder_dashboard(tmp_path: Path):
    """Top-level `swarm:` avoids nested swarm-under-swarm, skips DinD pre-boot on Modal, and renders /builder."""
    from fastapi.testclient import TestClient

    from flotilla.models.app import SwarmApp
    from flotilla.runtime.compiler import FlotillaCompiler
    from flotilla.server.app import create_app

    app_yaml = Path("examples/modal_autonomous_swarm.yml").read_text(encoding="utf-8")
    swarm_app = SwarmApp.model_validate_yaml(app_yaml)
    assert swarm_app.swarm is not None
    assert swarm_app.workflow is None
    assert swarm_app.swarm.max_peers == 50
    assert swarm_app.agents["opus"].model == "anthropic/claude-opus-5-5"
    assert swarm_app.agents["fable"].model == "anthropic/claude-fable-5-2"

    # Compiling for Modal single-seed host_relay normalizes seed service to `main` and skips DinD compose!
    wf = swarm_app.resolve_workflow()
    job = wf.jobs["research"]
    assert job.swarm is not None
    seed_with_named_svc = [job.swarm.peers[0].model_copy(update={"service": "lead"})]
    cfg = FlotillaTaskConfig(
        agents=wf.agents,
        steps=[
            FlotillaStepConfig(
                name="research",
                mode="swarm",
                participants=seed_with_named_svc,
                board=job.swarm.effective_board(),
            )
        ],
    )
    compiled = FlotillaCompiler().compile_task_config(
        cfg, tmp_path / "compiled_modal_50", env_spec=wf.environment
    )
    assert not (compiled / "environment" / "docker-compose.yaml").exists()
    assert 'service = "main"' in (compiled / "task.toml").read_text(encoding="utf-8")

    # Verify `_b64_tmp_cmd` safely executes in real bash with quotes, $, LaTeX, and newlines!
    import subprocess

    from flotilla.agents.shell_agent import _b64_tmp_cmd

    tricky = (
        "Test 'single' and \"double\" quotes, $HOME, and $$\\sum_{s=1}^{83} PAF(s)^2$$.\nLine 2!"
    )
    cmd = _b64_tmp_cmd(tricky, "cat {tmp}")
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == tricky

    # Builder dashboard (`GET /builder`) renders cleanly.
    api = create_app(swarm_app, data_dir=tmp_path / "srv_data")
    client = TestClient(api)
    resp = client.get("/builder")
    assert resp.status_code == 200
    assert "Flotilla Builder" in resp.text
    assert "Launch New Autonomous Swarm" in resp.text
    assert "claude-opus-5-5" in resp.text


@pytest.mark.asyncio
async def test_forum_store_rfc0005_arbitrary_depth_and_live_ui(tmp_path: Path):
    """RFC 0005 ForumStore, arbitrary-depth lineage, native Forum tools, HTTP routes, and Viz UI."""
    import re
    import subprocess

    from fastapi.testclient import TestClient

    from flotilla.agents.shell_agent import (
        AgentRuntimeContext,
        _canonical_tools,
        _dispatch_tool,
        _to_anthropic_tools,
        _to_gemini_tools,
        _to_openai_tools,
    )
    from flotilla.models.app import SwarmApp
    from flotilla.server.app import create_app
    from flotilla.server.session import SessionRecord
    from flotilla.services.forum import ForumStore

    ev_log = EventLog(tmp_path / "events.jsonl", run_id="rfc0005-depth")
    forum = ForumStore(
        tmp_path / "system" / "forum",
        event_log=ev_log,
        node_name="research",
        room_id="research-room",
    )

    # Arbitrary depth lineage: depth 0 -> 1 -> 2 -> 3 -> 4
    forum.register_agent(
        "lead", model="anthropic/claude-opus-5-5", focus="Root orchestrator", depth=0
    )
    forum.register_agent(
        "track-a",
        model="anthropic/claude-fable-5-2",
        focus="GS-167 track",
        spawned_by="lead",
        depth=1,
    )
    forum.register_agent(
        "sa-worker",
        model="anthropic/claude-sonnet-5-5",
        focus="SA sweep",
        spawned_by="track-a",
        depth=2,
    )
    forum.register_agent(
        "seed-42",
        model="anthropic/claude-haiku-5-5",
        focus="Seed 42",
        spawned_by="sa-worker",
        depth=3,
    )
    forum.register_agent(
        "micro-check",
        model="anthropic/claude-haiku-5-5",
        focus="Verify E=704",
        spawned_by="seed-42",
        depth=4,
    )

    topic, p1 = forum.create_topic(
        "track-a",
        title="Orbit symmetry reduction for n=167",
        raw="Opening thread for @sa-worker and @lead: check $|\\hat{A}(k)|^2$ bounds.",
        tags=["spectral", "gs-167"],
    )
    p2 = forum.reply_topic(
        "sa-worker",
        topic_id=topic.id,
        raw="Thanks @track-a! Delegated to @seed-42 at depth 3.",
    )
    assert p2.reply_to_username == "track-a"
    assert p2.reply_to_post_number == 1
    like = forum.like_post("lead", post_id=p2.id)
    assert like.post_id == p2.id

    # RFC 0005 export profile files exist and reload cleanly
    for fname in ("agents.json", "topics.jsonl", "posts.jsonl", "likes.jsonl"):
        assert (tmp_path / "system" / "forum" / fname).is_file()
    reloaded = ForumStore.load_snapshot_from_dir(tmp_path / "system" / "forum")
    assert len(reloaded["agents"]) == 5
    assert reloaded["agents"][-1]["depth"] == 4
    assert reloaded["topics"][0]["posts"][1]["likes"] == ["lead"]

    # Unread digest pushes new posts + @mentions automatically
    digest = forum.unread_digest("lead")
    assert "Orbit symmetry reduction" in digest
    assert "[DIRECT/MENTION]" in digest
    assert forum.unread_digest("lead") == ""

    # Native Forum, DM, #Channel, Bounty & Search tool schemas work across Anthropic, Gemini, OpenAI
    from flotilla.bridges.collab import CollabBridge

    bridge = CollabBridge(
        room_id="research-room",
        board=BoardConfig(dynamic=True, allow_spawn="any", allow_remove="any"),
        participants=[CollabParticipant(name="lead", service="main", leader=True)],
        service_envs={},
        event_log=ev_log,
        node_name="research",
    )
    rt_ctx = AgentRuntimeContext(
        event_log=ev_log,
        node_name="research",
        room_id="research-room",
        peer_name="sa-worker",
        spawned_by="track-a",
        depth=2,
        dynamic=True,
        can_spawn=True,
        max_peers=50,
        agent_models={"opus": "anthropic/claude-opus-5-5"},
        forum=forum,
        bridge=bridge,
    )
    canon = _canonical_tools(rt_ctx)
    fnames = {t["name"] for t in canon}
    assert {
        "forum_register",
        "forum_agents",
        "forum_topics",
        "forum_post",
        "forum_like",
        "send_dm",
        "read_dms",
        "board_channels",
        "bounty_board",
        "search_knowledge",
    }.issubset(fnames)
    assert len(_to_anthropic_tools(canon)) == len(canon)
    assert len(_to_gemini_tools(canon)[0]["functionDeclarations"]) == len(canon)
    assert len(_to_openai_tools(canon)) == len(canon)

    # `forum_agents` returns cluster_budget + your_lineage (including depth & children!)
    out, is_err, rc = await _dispatch_tool("forum_agents", {}, None, rt_ctx)  # type: ignore[arg-type]
    assert not is_err and rc == 0
    parsed = json.loads(out.split("\n\n[Live")[0])
    assert parsed["cluster_budget"]["max_sandboxes"] == 50
    assert parsed["cluster_budget"]["remaining_sandboxes"] == 45
    assert parsed["your_lineage"] == {
        "peer": "sa-worker",
        "parent": "track-a",
        "depth": 2,
        "children": ["seed-42"],
    }

    # Instant in-process 1-on-1 & Group DMs (`send_dm` + `read_dms`), `#channels`, `bounty_board`, `search_knowledge`
    dm_out, dm_err, _ = await _dispatch_tool(
        "send_dm",
        {"to": "track-a", "body": "Checking E=704 witness privately"},
        None,
        rt_ctx,  # type: ignore[arg-type]
    )
    assert not dm_err and '"ok": true' in dm_out
    gdm_out, gdm_err, _ = await _dispatch_tool(
        "send_dm",
        {"recipients": ["track-a", "lead"], "body": "Group sync on airfoil drag vs lift"},
        None,
        rt_ctx,  # type: ignore[arg-type]
    )
    assert not gdm_err and '"tag": "group_dm"' in gdm_out
    rdm_out, rdm_err, _ = await _dispatch_tool("read_dms", {"with_peer": "track-a"}, None, rt_ctx)  # type: ignore[arg-type]
    assert not rdm_err and "E=704 witness" in rdm_out and "airfoil drag" in rdm_out

    ch_out, ch_err, _ = await _dispatch_tool(
        "board_channels",
        {"action": "post", "board": "lean4", "body": "Formalizing PAF mod 4 lemma"},
        None,  # type: ignore[arg-type]
        rt_ctx,
    )
    assert not ch_err and '"board_name": "lean4"' in ch_out

    b_out, b_err, _ = await _dispatch_tool(
        "bounty_board",
        {
            "action": "post",
            "title": "Prove PAF(s) mod 4 in Lean 4",
            "body": "Need zero-sorry Lean proof",
        },
        None,  # type: ignore[arg-type]
        rt_ctx,
    )
    assert not b_err
    b_id = json.loads(b_out.split("\n\n[Live")[0])["bounty"]["id"]
    cl_out, cl_err, _ = await _dispatch_tool(
        "bounty_board",
        {"action": "claim", "bounty_id": b_id},
        None,
        rt_ctx,  # type: ignore[arg-type]
    )
    assert not cl_err and '"status": "claimed"' in cl_out

    sr_out, sr_err, _ = await _dispatch_tool(
        "search_knowledge",
        {"query": "Lean"},
        None,
        rt_ctx,  # type: ignore[arg-type]
    )
    assert not sr_err
    sr_data = json.loads(sr_out.split("\n\n[Live")[0])
    assert len(sr_data["bounties"]) == 1
    assert len(sr_data["board_messages"]) == 1

    # FastAPI `/forum/{session_id}` endpoints, Lean 4 inline Dockerfile compilation, and v0.5.0 Viz UI
    app_yaml = Path("examples/modal_autonomous_swarm.yml").read_text(encoding="utf-8")
    swarm_app = SwarmApp.model_validate_yaml(app_yaml)
    assert swarm_app.version == "0.9.0"
    assert swarm_app.effective_spend_cap_usd() == 150.0
    assert swarm_app.modal_timeout_sec == 14400
    assert swarm_app.environment is not None and swarm_app.environment.inline_dockerfile is not None
    assert "lean --version" in swarm_app.environment.inline_dockerfile

    from flotilla.runtime.compiler import FlotillaCompiler

    wf = swarm_app.resolve_workflow()
    job = wf.jobs["research"]
    assert job.swarm is not None
    cfg = FlotillaTaskConfig(
        agents=wf.agents,
        steps=[
            FlotillaStepConfig(
                name="research",
                mode="swarm",
                participants=job.swarm.peers,
                board=job.swarm.effective_board(),
            )
        ],
    )
    compiled_lean = FlotillaCompiler().compile_task_config(
        cfg, tmp_path / "compiled_lean4", env_spec=wf.environment
    )
    assert (compiled_lean / "environment" / "Dockerfile").is_file()
    assert "elan-init.sh" in (compiled_lean / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "docker_image" not in (compiled_lean / "task.toml").read_text(encoding="utf-8")

    api = create_app(swarm_app, data_dir=tmp_path / "srv")
    mgr = api.state.manager
    rec = SessionRecord(
        session_id="sess-rfc0005",
        app_name=swarm_app.name,
        mode="session",
        status="idle",
        turns=1,
    )
    mgr.save_session(rec)

    client = TestClient(api)
    post_resp = client.post(
        "/forum/sess-rfc0005/topics",
        json={
            "username": "operator",
            "title": "Go deeper on orbit seeds",
            "body": "@lead spawn depth-2 sub-leads",
            "wake": False,
        },
    )
    assert post_resp.status_code == 200
    created = post_resp.json()
    tid = created["topic"]["id"]
    pid = created["post"]["id"]

    like_resp = client.post(f"/forum/sess-rfc0005/posts/{pid}/like", json={"username": "operator"})
    assert like_resp.status_code == 200

    snap_resp = client.get("/forum/sess-rfc0005")
    assert snap_resp.status_code == 200
    assert snap_resp.json()["topics"][0]["id"] == tid
    assert snap_resp.json()["topics"][0]["posts"][0]["likes"] == ["operator"]

    viz_resp = client.get("/builder/sessions/sess-rfc0005/viz")
    assert viz_resp.status_code == 200
    html = viz_resp.text
    for marker in (
        "zoomBar",
        "tabForum",
        "forumPanel",
        "forumSubTabs",
        "nodeHoverCard",
        "showNodeHover",
        "ledgerSearch",
        "jumpToLedger",
        "Direct Msg (DM)",
        "arr-dm",
        "openAgentWall",
        "startGroupDmFromChecks",
        "liveBar",
        "sendLiveMessage",
        "renderForumView",
        "setGraphLayout",
        "toggleLeafGroup",
        "toggleUsageExpanded",
        "returnToLive",
        "goNavBack",
        "pinnedCard",
        "replayLock",
        "editSpendCap",
        "pauseLiveSwarm",
        "btnPauseSwarm",
    ):
        assert marker in html
    script_match = re.search(r"<script>\s*(.*?)\s*</script>", html, re.S)
    assert script_match is not None
    js_path = tmp_path / "viz_check.js"
    js_path.write_text(script_match.group(1), encoding="utf-8")
    chk = subprocess.run(
        ["node", "--check", str(js_path)], capture_output=True, text=True, check=False
    )
    assert chk.returncode == 0, chk.stderr


def test_dead_worker_reconciles_to_idle_and_steer_launches_next_turn(tmp_path: Path):
    """If a remote worker hits timeout/crash, status reconciles to idle and steer promotes to new_turn."""
    from fastapi.testclient import TestClient

    from flotilla.control import ControlMessage, FileControlChannel
    from flotilla.models.app import SwarmApp
    from flotilla.server.app import create_app
    from flotilla.server.session import SessionRecord

    class FakeTimedOutDispatcher:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.dispatched: list[tuple[str, int, str]] = []

        def control_channel_for(self, session_id: str) -> FileControlChannel:
            return FileControlChannel(self.root / session_id / "inbox")

        async def dispatch_turn(self, session_id: str, turn: int, message: str) -> str | None:
            self.dispatched.append((session_id, turn, message))
            return f"fc-live-{turn}"

        async def dispatch_eval(self, session_id: str, eval_id: str, spec: dict[str, Any]) -> str:
            return f"fc-eval-{eval_id}"

        async def force_cancel(self, session_id: str, call_id: str | None) -> None:
            return

        def check_call_status(self, call_id: str) -> tuple[str, str | None]:
            if call_id == "fc-dead-timeout":
                return ("failed", "Previous turn hit Modal timeout (1800s).")
            return ("running", None)

        def reload_storage(self) -> None:
            return

        def commit_storage(self) -> None:
            return

    swarm_app = SwarmApp.model_validate_yaml(
        Path("examples/modal_autonomous_swarm.yml").read_text(encoding="utf-8")
    )
    disp = FakeTimedOutDispatcher(tmp_path / "inbox_root")
    api = create_app(swarm_app, data_dir=tmp_path / "srv", dispatcher=disp)  # type: ignore[arg-type]
    mgr = api.state.manager
    rec = SessionRecord(
        session_id="sess-stuck",
        app_name=swarm_app.name,
        mode="session",
        status="running",
        turns=3,
        active_call_id="fc-dead-timeout",
    )
    mgr.save_session(rec)
    disp.control_channel_for("sess-stuck").push(
        ControlMessage(op="steer", actor="operator", target="all", body="stale unread msg")
    )

    client = TestClient(api)
    # 1. Reading session reconciles dead worker to idle & drains stale unread control messages.
    got = client.get("/sessions/sess-stuck")
    assert got.status_code == 200
    assert got.json()["status"] == "idle"
    assert "timeout" in (got.json().get("error") or "").lower()
    assert disp.control_channel_for("sess-stuck").drain() == []

    # 2. Spawning on an idle session returns 409 instead of silently dropping into a dead queue.
    sp = client.post(
        "/builder/sessions/sess-stuck/control",
        json={"op": "spawn", "peer": "w1", "prompt": "hi"},
    )
    assert sp.status_code == 409

    # 3. Steering an idle session cleanly promotes to a new turn (Turn 4)!
    st = client.post(
        "/builder/sessions/sess-stuck/control",
        json={"op": "steer", "target": "all", "body": "can you keep going?"},
    )
    assert st.status_code == 200
    body = st.json()
    assert body["action"] == "new_turn"
    assert body["status"] == "running"
    assert disp.dispatched == [("sess-stuck", 4, "can you keep going?")]

    # 4. Stopping (`cancelled`) a session puts it to sleep — posting in the Forum wakes it right back up!
    stop = client.post("/sessions/sess-stuck/stop")
    assert stop.status_code == 200
    assert stop.json()["status"] == "cancelled"
    wake_forum = client.post(
        "/forum/sess-stuck/topics",
        json={
            "username": "operator",
            "title": "Resume H(668) Lean bridge",
            "body": "@lead pick up right where Turn 3 left off",
        },
    )
    assert wake_forum.status_code == 200
    assert wake_forum.json()["action"] == "new_turn"
    assert disp.dispatched[-1][0:2] == ("sess-stuck", 5)

    # 5. Persistent cross-turn memory: CollabBridge seeds L1..L2 (next is L3), shared files, DMs,
    #    and ForumStore marks prior-turn active agents as paused while retaining full history.
    from flotilla.bridges.collab import CollabBridge
    from flotilla.runtime.service_env import ServiceEnvironment
    from flotilla.services.forum import ForumStore

    shared_seed = tmp_path / "prior_shared"
    shared_seed.mkdir()
    (shared_seed / "GS.lean").write_text("theorem gs_ok : True := trivial\n", encoding="utf-8")

    fdir = tmp_path / "persisted_forum"
    f1 = ForumStore(fdir)
    f1.register_agent("lead", model="anthropic/claude-opus-5-5", focus="Lean track")
    f1.register_agent(
        "lean-gs", model="anthropic/claude-opus-5-5", focus="GS theorem", spawned_by="lead", depth=1
    )
    f1.create_topic("lead", title="Lean bridge", raw="Keep going")

    # Waking up on Turn N+1 reloads Topic #1 and marks prior-turn sandboxes as paused
    f2 = ForumStore(fdir)
    assert f2.mark_prior_agents_paused() == 2
    assert len(f2.list_topics()) == 1
    assert all(a.status == "paused" for a in f2.list_agents())

    base_env = LocalIsolatedMultiServiceEnv(tmp_path / "wake_containers")
    lead_env = ServiceEnvironment(base_env, "main")
    bridge = CollabBridge(
        room_id="research-room",
        board=BoardConfig(dynamic=True, allow_spawn="any"),
        participants=[CollabParticipant(name="lead", service="main", leader=True)],
        service_envs={"lead": lead_env},
        initial_ledger=[
            {
                "id": "L1",
                "author": "lead",
                "kind": "lemma",
                "status": "verified",
                "title": "Parity",
            },
            {"id": "L2", "author": "lean-gs", "kind": "proof", "status": "verified", "title": "GS"},
        ],
        initial_shared_dir=shared_seed,
        initial_messages=[
            {"sender": "lean-gs", "to": "lead", "tag": "dm", "body": "GS.lean compiles clean"}
        ],
    )
    assert [e.id for e in bridge.ledger_entries] == ["L1", "L2"]
    assert bridge.shared_file_names == ["GS.lean"]
    assert len(bridge.read_dms_for_peer("lead")) == 1
    assert bridge.consume_unread_for_peer("lead") == []  # Prior DMs don't spam unread!
    assert bridge._ingest_ledger_item(
        {
            "author": "lead",
            "kind": "result",
            "status": "verified",
            "title": "Bridge",
            "refs": ["L2"],
        }
    )
    assert [e.id for e in bridge.ledger_entries] == ["L1", "L2", "L3"]

    # 6. Visualizer artifact/fallback discovery must skip peer workspaces & `.lake/` build caches.
    lean_run = tmp_path / "lean_run"
    lake_dir = (
        lean_run
        / "trials"
        / "t1"
        / "step_artifacts"
        / "research"
        / "peers"
        / "lean-proof"
        / ".lake"
    )
    lake_dir.mkdir(parents=True)
    (lake_dir / "MathlibBig.lean").write_text("theorem huge : True := trivial\n", encoding="utf-8")
    shared_ok = lean_run / "trials" / "t1" / "step_artifacts" / "research" / "shared"
    shared_ok.mkdir(parents=True)
    (shared_ok / "Proof.lean").write_text("theorem ok : True := trivial\n", encoding="utf-8")
    st_lean = load_viz_state(lean_run)
    art_names = [a["name"] for a in st_lean["artifacts"]]
    assert "shared/Proof.lean" in art_names
    assert not any("MathlibBig.lean" in n or ".lake" in n for n in art_names)

    # 7. Unbounded agents + live spend cap + graceful operator pause
    from flotilla.agents.shell_agent import AgentRuntimeContext, ShellToolAgent

    free_agent = ShellToolAgent(logs_dir=tmp_path / "agent_logs")
    assert free_agent._max_steps is None

    cap_bridge = CollabBridge(
        room_id="budget-room",
        board=BoardConfig(dynamic=True, allow_spawn="any", stop_when="leader_done"),
        participants=[CollabParticipant(name="lead", service="main", leader=True)],
        service_envs={"lead": lead_env},
        spend_cap_usd=10.0,
        prior_spend_usd=2.0,
    )
    snap1 = cap_bridge.record_spend(
        peer_name="worker-a",
        model="anthropic/claude-opus-5-5",
        n_input_tokens=100_000,
        n_output_tokens=20_000,
        delta_cost_usd=6.0,
    )
    assert snap1["total_spend_usd"] == 8.0
    assert not cap_bridge.budget_cap_hit
    assert "80%" in cap_bridge.format_budget_notice("worker-a", force=True)

    snap2 = cap_bridge.record_spend(
        peer_name="worker-a",
        model="anthropic/claude-opus-5-5",
        n_input_tokens=100_000,
        n_output_tokens=10_000,
        delta_cost_usd=2.5,
    )
    assert snap2["budget_cap_hit"] is True
    assert cap_bridge.pause_requested is True

    worker_ctx = AgentRuntimeContext(
        peer_name="worker-a", is_leader=False, room_id="budget-room", bridge=cap_bridge
    )
    lead_ctx = AgentRuntimeContext(
        peer_name="lead", is_leader=True, room_id="budget-room", bridge=cap_bridge
    )
    # Non-leader stops immediately when spend cap hits; leader gets 1 wrap-up step.
    assert free_agent._check_loop_gate(worker_ctx, step_idx=200, grace_used=0)[0] is True
    stop0, g1 = free_agent._check_loop_gate(lead_ctx, step_idx=200, grace_used=0)
    assert stop0 is False and g1 == 1
    assert free_agent._check_loop_gate(lead_ctx, step_idx=201, grace_used=g1)[0] is True

    # Raising spend cap mid-run clears budget_cap_hit and resumes cleanly!
    cap_bridge.set_spend_cap(25.0)
    assert cap_bridge.budget_cap_hit is False
    assert cap_bridge.pause_requested is False
    assert free_agent._check_loop_gate(worker_ctx, step_idx=201, grace_used=0) == (False, 0)

    # API set_budget & pause controls work cleanly on the session endpoint
    b_resp = client.post(
        "/builder/sessions/sess-stuck/control",
        json={"op": "set_budget", "spend_cap_usd": 75.0},
    )
    assert b_resp.status_code == 200
    assert b_resp.json()["spend_cap_usd"] == 75.0
    p_resp = client.post(
        "/builder/sessions/sess-stuck/control",
        json={"op": "pause", "body": "wrap up cleanly"},
    )
    assert p_resp.status_code == 200
