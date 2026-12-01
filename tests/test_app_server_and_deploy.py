"""Tests for SwarmApp (Consumer vs Builder separation), FastAPI/SSE server, steering, and Modal deploy."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.task.task import Task
from harbor.models.trial.config import AgentConfig as HarborAgentConfig
from typer.testing import CliRunner

from flotilla import (
    AgentSpec,
    AppInputField,
    BoardConfig,
    CollabParticipant,
    ControlMessage,
    EventLog,
    FileControlChannel,
    FlotillaDagRunner,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    JobSpec,
    JobSwarmConfig,
    ModelUsageRecord,
    SandboxOutcome,
    StepOutput,
    SwarmApp,
    Workflow,
    create_app,
    generate_modal_bundle,
)
from flotilla.cli import app as cli_app
from tests.test_collab_bridge import LocalIsolatedMultiServiceEnv
from tests.test_step_dag_runtime import FakeAgent


class StubAppSandboxBackend:
    """Fast deterministic backend recording turn invocations and emitting internal + reply events."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute_trial(
        self,
        *,
        task_dir: Path,
        trial_dir: Path,
        trial_name: str,
        agent_config: HarborAgentConfig,
        environment_provider: str,
        disable_verifier: bool,
        load_trajectory: str | None = None,
    ) -> SandboxOutcome:
        trial_dir.mkdir(parents=True, exist_ok=True)
        self.calls.append(
            {
                "trial_name": trial_name,
                "provider": environment_provider,
                "task_toml": (task_dir / "task.toml").read_text(encoding="utf-8"),
            }
        )
        turn_num = len(self.calls)
        ev_path = trial_dir / "events.jsonl"
        elog = EventLog(ev_path)
        elog.emit(
            "peer_joined",
            node="triage",
            room_id="triage-room",
            peer="lead",
            data={"leader": True, "agent": "commander", "dynamic": False},
        )
        elog.emit(
            "peer_joined",
            node="triage",
            room_id="triage-room",
            peer="specialist",
            actor="lead",
            data={"leader": False, "agent": "debugger", "dynamic": True},
        )
        # Internal peer chatter (MUST be hidden from consumer stream!)
        elog.emit(
            "message",
            node="triage",
            room_id="triage-room",
            actor="specialist",
            target="lead",
            data={"seq": 1, "tag": "message", "body": "INTERNAL_SECRET_DEBATE"},
        )
        # Explicit user-facing reply (MUST appear in consumer stream & chat history!)
        elog.emit(
            "user_reply",
            node="triage",
            room_id="triage-room",
            actor="lead",
            target="user",
            data={"seq": 2, "body": f"App response for turn {turn_num}"},
        )

        out_dir = trial_dir / "artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"report_t{turn_num}.md"
        out_file.write_text(f"# Turn {turn_num}\nAll checks verified.\n", encoding="utf-8")

        return SandboxOutcome(
            status="succeeded",
            outputs={out_file.name: out_file},
            events_path=ev_path,
            rewards=None if disable_verifier else {"reward": 1.0},
            model_usage={
                "anthropic/claude-sonnet-5-5": ModelUsageRecord(
                    n_input_tokens=100, n_output_tokens=40, cost_usd=0.07
                )
            },
            cost_usd=0.07,
        )


def _sample_swarm_app() -> SwarmApp:
    wf = Workflow(
        name="internal-triage-wf",
        agents={
            "commander": AgentSpec(harness="claude-code", model="anthropic/claude-sonnet-5-5"),
            "debugger": AgentSpec(harness="codex", model="openai/gpt-6.2-sol"),
        },
        jobs={
            "triage": JobSpec(
                swarm=JobSwarmConfig(
                    dynamic=True,
                    max_peers=4,
                    prompt="Investigate ${{ app.message }} (repo=${{ app.inputs.repo }}).",
                    peers=[CollabParticipant(name="lead", agent="commander", leader=True)],
                ),
                outputs=["/outputs/report.md"],
            )
        },
    )
    return SwarmApp(
        name="triage-desk",
        description="Consumer-facing incident triage assistant.",
        version="1.0.0",
        mode="session",
        welcome_message="Tell me what broke.",
        inputs={
            "repo": AppInputField(type="string", description="Target repo", required=True),
            "priority": AppInputField(type="number", default=2),
        },
        workflow=wf,
    )


async def test_consumer_builder_separation_auth_multiturn_sse_and_promote(tmp_path: Path):
    swarm_app = _sample_swarm_app()
    backend = StubAppSandboxBackend()
    api = create_app(
        swarm_app,
        data_dir=tmp_path / "server_data",
        backend=backend,
        api_key="consumer-tok",
        builder_key="builder-tok",
    )

    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Consumer Web UI loads cleanly and leaks ZERO internal agent/model details
        home = await client.get("/")
        assert home.status_code == 200
        assert "triage-desk" in home.text
        assert "claude-sonnet-5-5" not in home.text
        assert "internal-triage-wf" not in home.text

        # 2. Auth isolation: unauthenticated rejected; consumer key rejected on /builder/*
        assert (await client.get("/info")).status_code == 401
        c_headers = {"Authorization": "Bearer consumer-tok"}
        b_headers = {"Authorization": "Bearer builder-tok"}
        assert (await client.get("/builder/sessions", headers=c_headers)).status_code == 401

        info = (await client.get("/info", headers=c_headers)).json()
        assert info["name"] == "triage-desk"
        assert "repo" in info["inputs"]
        assert "workflow" not in info
        assert "agents" not in info

        # 3. Missing required input returns 422
        bad_start = await client.post("/sessions", json={"message": "Help!"}, headers=c_headers)
        assert bad_start.status_code == 422

        # 4. Turn 1: Start session -> stream SSE -> verify internal chatter is hidden!
        start = await client.post(
            "/sessions",
            json={"message": "Auth 500s on login", "inputs": {"repo": "acme/api"}},
            headers=c_headers,
        )
        assert start.status_code == 202
        sid = start.json()["session_id"]

        sse_events: list[dict[str, Any]] = []
        async with client.stream(
            "GET", f"/sessions/{sid}/stream?until_idle=true", headers=c_headers
        ) as sresp:
            assert sresp.status_code == 200
            async for line in sresp.aiter_lines():
                if line.startswith("data:"):
                    sse_events.append(json.loads(line.removeprefix("data:").strip()))

        sse_text = json.dumps(sse_events)
        assert "App response for turn 1" in sse_text
        assert "Recruited a specialist" in sse_text
        assert "INTERNAL_SECRET_DEBATE" not in sse_text  # Consumer separation enforced!

        sess = (await client.get(f"/sessions/{sid}", headers=c_headers)).json()
        assert sess["status"] == "idle"
        assert sess["turns"] == 1
        assert "total_cost_usd" not in sess  # Consumer doesn't see cost/server paths
        assert "latest_run_dir" not in sess
        assert "report_t1.md" in sess["artifacts"]

        # Safe artifact download + path traversal blocked
        art = await client.get(f"/sessions/{sid}/artifacts/report_t1.md", headers=c_headers)
        assert art.status_code == 200
        assert "Turn 1" in art.text
        traversal = await client.get(
            f"/sessions/{sid}/artifacts/..%2Fsession.json", headers=c_headers
        )
        assert traversal.status_code == 404

        # 5. Turn 2: Follow-up message in the same session!
        follow = await client.post(
            f"/sessions/{sid}/messages",
            json={"message": "Now write a fix plan"},
            headers=c_headers,
        )
        assert follow.status_code == 200
        assert follow.json()["action"] == "new_turn"

        async with client.stream(
            "GET", f"/sessions/{sid}/stream?until_idle=true", headers=c_headers
        ) as sresp2:
            async for _ in sresp2.aiter_lines():
                pass

        sess2 = (await client.get(f"/sessions/{sid}", headers=c_headers)).json()
        assert sess2["turns"] == 2
        assert sess2["status"] == "idle"
        assert any("App response for turn 2" in m["content"] for m in sess2["messages"])
        assert "report_t2.md" in sess2["artifacts"]

        # 6. Builder surface sees FULL internals (costs, raw peer messages, live viz, promote)
        b_list = (await client.get("/builder/sessions", headers=b_headers)).json()
        assert len(b_list) == 1
        assert b_list[0]["total_cost_usd"] == 0.14

        b_state = (await client.get(f"/builder/sessions/{sid}/state", headers=b_headers)).json()
        assert "INTERNAL_SECRET_DEBATE" in json.dumps(b_state)

        b_viz = await client.get(f"/builder/sessions/{sid}/viz", headers=b_headers)
        assert b_viz.status_code == 200
        assert f"/builder/sessions/{sid}/state" in b_viz.text

        # Builder 1-click prod-to-eval promotion!
        promo = await client.post(
            f"/builder/sessions/{sid}/promote",
            json={
                "inline_verifier": "#!/usr/bin/env bash\nmkdir -p /logs/verifier\necho 1 > /logs/verifier/reward.txt\n"
            },
            headers=b_headers,
        )
        assert promo.status_code == 200, promo.text
        eval_dir = Path(promo.json()["eval_dir"])
        assert Task.is_valid_dir(eval_dir, disable_verification=False)

        # Builder 1-step semantic eval (no separate promote/pull dance!)
        ev_res = await client.post(
            f"/builder/sessions/{sid}/eval",
            json={
                "inline_verifier": "#!/usr/bin/env bash\nmkdir -p /logs/verifier\necho 1 > /logs/verifier/reward.txt\n",
                "model": "anthropic/claude-haiku-4-5",
            },
            headers=b_headers,
        )
        assert ev_res.status_code == 200, ev_res.text
        ev_data = ev_res.json()
        assert ev_data["status"] == "succeeded"
        assert ev_data["passed"] is True
        assert ev_data["rewards"] == {"reward": 1.0}
        assert ev_data["model"] == "anthropic/claude-haiku-4-5"

        ev_list = (await client.get(f"/builder/sessions/{sid}/evals", headers=b_headers)).json()
        assert len(ev_list) == 1
        assert ev_list[0]["eval_id"] == ev_data["eval_id"]


async def test_live_control_channel_steer_reply_and_cancel(tmp_path: Path):
    """External user messages reach running swarm peers via ControlChannel; `collab reply` emits user_reply."""
    base = LocalIsolatedMultiServiceEnv(tmp_path / "containers")
    channel = FileControlChannel(tmp_path / "ctrl_inbox")
    got_steered = asyncio.Event()

    async def on_run(cfg: HarborAgentConfig, instr: str, env: Any, ctx: AgentContext) -> None:
        id_res = await env.exec('printf "%s" "${FLOTILLA_PEER_NAME:-}"')
        peer_name = (id_res.stdout or "").strip()
        ctx.model_usage = {
            "test/m": ModelUsage(n_input_tokens=10, n_output_tokens=5, cost_usd=0.01)
        }
        ctx.cost_usd = 0.01
        cli = "/usr/local/bin/collab"
        if peer_name == "lead":
            await env.exec(f'{cli} reply "READY_FOR_INPUT"')
            # Wait for external user message injected via FileControlChannel
            for _ in range(40):
                rd = await env.exec(f"{cli} read --wait 0.3 --json")
                msgs = json.loads(rd.stdout or "[]")
                for m in msgs:
                    if m.get("sender") == "user" and "FOCUS_ON_AUTH" in m.get("body", ""):
                        got_steered.set()
                        await env.exec(f'{cli} reply "STEER_ACK: FOCUS_ON_AUTH"')
                        await env.upload_bytes(b"steered_ok", "/outputs/out.txt")
                        await env.exec(f'{cli} done "done"')
                        return
            raise AssertionError("lead never received live user steer message")
        else:
            await asyncio.sleep(10)

    cfg = FlotillaTaskConfig(
        steps=[
            FlotillaStepConfig(
                name="room",
                mode="swarm",
                prompt="Wait for live steering.",
                participants=[
                    CollabParticipant(name="lead", service="lead", leader=True),
                    CollabParticipant(name="helper", service="helper"),
                ],
                board=BoardConfig(
                    transport="host_relay",
                    room_id="live-steer-room",
                    stop_when="leader_done",
                    poll_interval_sec=0.05,
                ),
                outputs=[StepOutput(path="/outputs/out.txt", name="out.txt")],
            )
        ]
    )
    run_dir = tmp_path / "steer_run"
    runner = FlotillaDagRunner(
        config=cfg,
        task_dir=tmp_path,
        base_env=base,  # type: ignore[arg-type]
        run_dir=run_dir,
        agent_builder=lambda acfg, ldir: FakeAgent(acfg, ldir, on_run=on_run),  # type: ignore[arg-type,return-value]
        control_channel=channel,
    )

    async def _send_live_steer() -> None:
        # Wait until lead emits READY_FOR_INPUT, then inject external user message!
        for _ in range(50):
            evs = EventLog.load(run_dir / "events.jsonl")
            if any(
                e.kind == "user_reply" and "READY_FOR_INPUT" in e.data.get("body", "") for e in evs
            ):
                break
            await asyncio.sleep(0.05)
        channel.push(
            ControlMessage(op="user_message", actor="user", target="lead", body="FOCUS_ON_AUTH")
        )

    steer_task = asyncio.create_task(_send_live_steer())
    res = await runner.run()
    await steer_task

    assert res.ok, res.failed_steps
    assert got_steered.is_set()
    events = EventLog.load(run_dir / "events.jsonl")
    replies = [e.data.get("body") for e in events if e.kind == "user_reply"]
    assert "READY_FOR_INPUT" in replies
    assert "STEER_ACK: FOCUS_ON_AUTH" in replies


def test_modal_deploy_bundle_and_cli_validate(tmp_path: Path):
    """`examples/app.yml` validates and generates a syntactically valid Modal deployment bundle."""
    repo_root = Path(__file__).resolve().parent.parent
    app_yml = repo_root / "examples" / "app.yml"

    runner = CliRunner()
    v_res = runner.invoke(cli_app, ["validate", str(app_yml)])
    assert v_res.exit_code == 0, v_res.output
    assert "Valid Swarm App: incident-desk" in v_res.output
    assert "repo_url:string" in v_res.output

    bundle_dir = tmp_path / "modal_bundle"
    d_res = runner.invoke(
        cli_app,
        ["deploy", str(app_yml), "--dry-run", "--out", str(bundle_dir)],
    )
    assert d_res.exit_code == 0, d_res.output

    modal_py = bundle_dir / "modal_app.py"
    inlined_yml = bundle_dir / "app.yml"
    assert modal_py.is_file()
    assert inlined_yml.is_file()

    # Inlined app.yml must have workflow embedded (no dangling relative workflow_file!)
    reloaded, _ = SwarmApp.from_file(inlined_yml)
    assert reloaded.workflow is not None
    assert reloaded.workflow_file is None
    assert reloaded.name == "incident-desk"

    # Generated modal_app.py must be valid Python with Modal primitives wired cleanly
    src = modal_py.read_text(encoding="utf-8")
    compile(src, str(modal_py), "exec")
    assert "@modal.asgi_app()" in src
    assert "ModalQueueControlChannel" in src
    assert 'provider_override="modal"' in src

    # Also verify plain workflow.yml can be deployed directly without writing a separate app.yml
    inlined_wf_app, modal_py2 = generate_modal_bundle(
        repo_root / "examples" / "dynamic_swarm.yml",
        out_dir=tmp_path / "direct_wf_modal",
    )
    assert inlined_wf_app.name == "dynamic-incident-swarm"
    compile(modal_py2.read_text(encoding="utf-8"), str(modal_py2), "exec")
