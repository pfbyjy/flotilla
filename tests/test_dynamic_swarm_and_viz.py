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
