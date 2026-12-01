"""Real Harbor 0.27.0 + Docker end-to-end integration tests.

Exercises the full live stack without mocks:
1. Standard single Harbor task on Docker (`verify=False` AND `verify=True` with `reward == 1.0`).
2. Image-only 2-peer pure swarm on Docker Compose (`python:3.12-slim`, zero Dockerfile,
   zero shared volumes):
   - Peer `alice` (non-`main` container) posts a message via injected `/usr/local/bin/collab`
     using `FLOTILLA_ROOM_ID` & `FLOTILLA_PEER_NAME` forwarded via `ServiceEnvironment.exec`
   - Host `CollabBridge` relays across isolated containers
   - Peer `bob` (second non-`main` container) reads Alice's exact message, verifies it, and
     writes `/outputs/consensus.json`
   - Alice marks `collab done` -> room stops cleanly -> transcript & outputs collected
   - `promote_run_to_eval()` freezes the real run -> grades it in a fresh Harbor Docker trial
     with `verify=True` and confirms `reward == 1.0`!
"""

from __future__ import annotations

import asyncio
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage

from flotilla import (
    AgentSpec,
    BoardConfig,
    EventLog,
    Flotilla,
    JobSpec,
    JobSwarmConfig,
    Peer,
    RunManifest,
    SwarmApp,
    VerifierSpec,
    Workflow,
    create_app,
    load_viz_state,
    promote_run_to_eval,
    render_viz_html,
)


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        res = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:  # noqa: BLE001
        return False


class RealCollabTestAgent(BaseAgent):
    """Minimal real Harbor `BaseAgent` exercised inside live Docker containers."""

    @staticmethod
    def name() -> str:
        return "flotilla-test-agent"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        res = await environment.exec("mkdir -p /outputs")
        assert res.return_code == 0, res.stderr

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        # Inspect injected peer identity inside the container (verifies P0 #1 on non-main services!)
        id_res = await environment.exec(
            'printf "%s|%s" "${FLOTILLA_ROOM_ID:-}" "${FLOTILLA_PEER_NAME:-}"'
        )
        assert id_res.return_code == 0, id_res.stderr
        room_id, peer_name = (id_res.stdout or "|").split("|", 1)

        if peer_name == "alice":
            assert room_id == "docker-swarm-room", f"Wrong room_id on alice: {room_id!r}"
            post_res = await environment.exec('/usr/local/bin/collab post "HELLO_FROM_ALICE"')
            assert post_res.return_code == 0, post_res.stderr
            # Wait for Bob's reply relayed via host_relay!
            read_res = await environment.exec("/usr/local/bin/collab read --wait 15 --json")
            assert read_res.return_code == 0, read_res.stderr
            msgs = json.loads(read_res.stdout or "[]")
            assert any(m["body"] == "ACK_FROM_BOB" and m["sender"] == "bob" for m in msgs), msgs
            # Write agreed artifact on leader container and signal done
            write_res = await environment.exec(
                """python3 -c 'import json; open("/outputs/consensus.json", "w").write(json.dumps({"agreed": True, "peers": ["alice", "bob"]}))'"""
            )
            assert write_res.return_code == 0, write_res.stderr
            done_res = await environment.exec('/usr/local/bin/collab done "consensus"')
            assert done_res.return_code == 0, done_res.stderr
        elif peer_name == "bob":
            assert room_id == "docker-swarm-room", f"Wrong room_id on bob: {room_id!r}"
            read_res = await environment.exec("/usr/local/bin/collab read --wait 15 --json")
            assert read_res.return_code == 0, read_res.stderr
            msgs = json.loads(read_res.stdout or "[]")
            assert any(m["body"] == "HELLO_FROM_ALICE" and m["sender"] == "alice" for m in msgs), (
                msgs
            )
            reply_res = await environment.exec('/usr/local/bin/collab post "ACK_FROM_BOB"')
            assert reply_res.return_code == 0, reply_res.stderr
            done_res = await environment.exec('/usr/local/bin/collab done "acked"')
            assert done_res.return_code == 0, done_res.stderr
        else:
            # Single-container Harbor task mode
            write_res = await environment.exec(
                """python3 -c 'import json; open("/outputs/result.json", "w").write(json.dumps({"ok": True}))'"""
            )
            assert write_res.return_code == 0, write_res.stderr

        context.model_usage = {
            "test/echo": ModelUsage(n_input_tokens=10, n_output_tokens=5, cost_usd=0.01)
        }
        context.cost_usd = 0.01


AGENT_IMPORT_PATH = "tests.test_docker_e2e:RealCollabTestAgent"


@pytest.mark.skipif(not _docker_ready(), reason="Docker daemon not available")
async def test_real_docker_single_harbor_task_exec_and_eval(tmp_path: Path):
    task_dir = tmp_path / "single-task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n\n[environment]\ndocker_image = "python:3.12-slim"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Write /outputs/result.json.\n", encoding="utf-8")
    tests_dir = task_dir / "tests"
    tests_dir.mkdir()
    test_sh = tests_dir / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "mkdir -p /logs/verifier\n"
        "if [ -f /outputs/result.json ]; then echo 1 > /logs/verifier/reward.txt; "
        "else echo 0 > /logs/verifier/reward.txt; fi\n",
        encoding="utf-8",
    )
    test_sh.chmod(0o755)

    echo_agent = AgentSpec(import_path=AGENT_IMPORT_PATH, model="test/echo")

    # 1. Execution mode (verifier skipped by default)
    async with Flotilla.run("docker-single-exec", run_dir=tmp_path / "run_exec") as r:
        res_exec = await r.harbor_task(task_dir, agent=echo_agent)
    assert res_exec.ok, res_exec.record.error
    assert res_exec.rewards is None

    # 2. Eval mode (verify=True -> real Harbor verifier writes reward=1.0)
    async with Flotilla.run("docker-single-eval", run_dir=tmp_path / "run_eval") as r:
        res_eval = await r.harbor_task(task_dir, agent=echo_agent, verify=True)
    assert res_eval.ok, res_eval.record.error
    assert res_eval.rewards == {"reward": 1.0}


@pytest.mark.skipif(not _docker_ready(), reason="Docker daemon not available")
async def test_real_docker_two_peer_swarm_and_promote_grade(tmp_path: Path):
    echo_agent = AgentSpec(import_path=AGENT_IMPORT_PATH, model="test/echo")
    prod_run_dir = tmp_path / "prod_swarm_run"

    # Run a real image-only 2-peer swarm on Docker Compose (zero Dockerfile, zero shared volumes!)
    async with Flotilla.run(
        "docker-swarm",
        run_dir=prod_run_dir,
        agents={"echo": echo_agent},
    ) as r:
        swarm_res = await r.swarm(
            "docker-swarm-room",
            peers=[
                Peer(name="alice", agent="echo", leader=True),
                Peer(name="bob", agent="echo"),
            ],
            prompt="Exchange handshake messages and write /outputs/consensus.json.",
            board=BoardConfig(
                transport="host_relay",
                room_id="docker-swarm-room",
                stop_when="all_done",
                poll_interval_sec=0.25,
            ),
            outputs=["/outputs/consensus.json"],
        )

    assert swarm_res.ok, swarm_res.record.error
    assert swarm_res.json("consensus.json") == {"agreed": True, "peers": ["alice", "bob"]}
    assert swarm_res.transcript is not None and swarm_res.transcript.is_file()
    transcript_data = json.loads(swarm_res.transcript.read_text(encoding="utf-8"))
    bodies = [m["body"] for m in transcript_data["messages"]]
    assert "HELLO_FROM_ALICE" in bodies
    assert "ACK_FROM_BOB" in bodies

    manifest = RunManifest.load(prod_run_dir / "run-manifest.json")
    assert manifest.status == "succeeded"
    assert manifest.total_cost_usd > 0

    # Promote that real prod swarm run into a Harbor eval task and grade it LIVE on Docker!
    eval_dir = promote_run_to_eval(
        run_dir=prod_run_dir,
        output_dir=tmp_path / "promoted_swarm_eval",
        node_name="docker-swarm-room",
        verifier=VerifierSpec(
            inline_script=(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p /logs/verifier\n"
                "echo 1 > /logs/verifier/reward.txt\n"
            )
        ),
    )

    async with Flotilla.run("grade-promoted", run_dir=tmp_path / "grade_run") as r:
        graded = await r.harbor_task(eval_dir, agent=echo_agent, verify=True)
    assert graded.ok, graded.record.error
    assert graded.rewards == {"reward": 1.0}


class RealDynamicSwarmTestAgent(BaseAgent):
    """Real Harbor `BaseAgent` exercising runtime `collab spawn` and `collab remove` in Docker."""

    @staticmethod
    def name() -> str:
        return "flotilla-dynamic-test-agent"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        res = await environment.exec("mkdir -p /outputs")
        assert res.return_code == 0, res.stderr

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        id_res = await environment.exec('printf "%s" "${FLOTILLA_PEER_NAME:-}"')
        assert id_res.return_code == 0, id_res.stderr
        peer_name = (id_res.stdout or "").strip()

        if peer_name == "lead":
            sp = await environment.exec(
                '/usr/local/bin/collab spawn specialist --prompt "Inspect auth" --agent specialist'
            )
            assert sp.return_code == 0, sp.stderr

            got_report = False
            for _ in range(30):
                rd = await environment.exec("/usr/local/bin/collab read --wait 1 --json")
                assert rd.return_code == 0, rd.stderr
                msgs = json.loads(rd.stdout or "[]")
                if any(
                    m.get("body") == "SPECIALIST_LIVE_REPORT" and m.get("sender") == "specialist"
                    for m in msgs
                ):
                    got_report = True
                    break
            assert got_report, "lead never received SPECIALIST_LIVE_REPORT in Docker"

            rm = await environment.exec(
                '/usr/local/bin/collab remove specialist --reason "task_complete"'
            )
            assert rm.return_code == 0, rm.stderr

            got_removed = False
            for _ in range(20):
                rd = await environment.exec("/usr/local/bin/collab read --wait 1 --json")
                msgs = json.loads(rd.stdout or "[]")
                if any(
                    "specialist" in m.get("body", "") and "removed" in m.get("body", "")
                    for m in msgs
                ):
                    got_removed = True
                    break
            assert got_removed, "lead never saw specialist removal confirmation"

            peers_res = await environment.exec("/usr/local/bin/collab peers")
            assert peers_res.return_code == 0, peers_res.stderr
            roster = json.loads(peers_res.stdout or "{}")
            assert "specialist" in roster.get("removed", {}), roster

            write_res = await environment.exec(
                """python3 -c 'import json; open("/outputs/dynamic_result.json", "w").write(json.dumps({"dynamic": True, "spawned_and_removed": "specialist"}))'"""
            )
            assert write_res.return_code == 0, write_res.stderr
            done_res = await environment.exec('/usr/local/bin/collab done "dynamic_complete"')
            assert done_res.return_code == 0, done_res.stderr
        elif peer_name == "specialist":
            post_res = await environment.exec('/usr/local/bin/collab post "SPECIALIST_LIVE_REPORT"')
            assert post_res.return_code == 0, post_res.stderr
            # Wait briefly so lead's `collab remove specialist` cancels us live
            await environment.exec("sleep 15")

        context.model_usage = {
            "test/dynamic": ModelUsage(n_input_tokens=20, n_output_tokens=10, cost_usd=0.02)
        }
        context.cost_usd = 0.02


DYNAMIC_AGENT_IMPORT_PATH = "tests.test_docker_e2e:RealDynamicSwarmTestAgent"


@pytest.mark.skipif(not _docker_ready(), reason="Docker daemon not available")
async def test_real_docker_dynamic_swarm_spawn_remove_and_viz(tmp_path: Path):
    """Live Docker Compose dynamic swarm: 1 seed leader spawns & removes a specialist, then renders viz."""
    lead_agent = AgentSpec(import_path=DYNAMIC_AGENT_IMPORT_PATH, model="test/lead")
    specialist_agent = AgentSpec(import_path=DYNAMIC_AGENT_IMPORT_PATH, model="test/specialist")
    run_dir = tmp_path / "docker_dynamic_run"

    async with Flotilla.run(
        "docker-dynamic-swarm",
        run_dir=run_dir,
        agents={"lead": lead_agent, "specialist": specialist_agent},
    ) as r:
        res = await r.swarm(
            "elastic-room",
            peers=[Peer(name="lead", agent="lead", leader=True)],
            prompt="Start solo, dynamically spawn a specialist, then remove it when done.",
            dynamic=True,
            max_peers=3,
            allow_spawn="leader",
            allow_remove="leader",
            board=BoardConfig(
                transport="host_relay",
                room_id="elastic-room",
                stop_when="leader_done",
                poll_interval_sec=0.25,
            ),
            outputs=["/outputs/dynamic_result.json"],
        )

    assert res.ok, res.record.error
    assert res.json("dynamic_result.json") == {
        "dynamic": True,
        "spawned_and_removed": "specialist",
    }

    events = EventLog.load(run_dir / "events.jsonl")
    kinds = [e.kind for e in events]
    assert "node_started" in kinds
    assert "peer_joined" in kinds
    assert "peer_removed" in kinds
    assert "message" in kinds
    assert "node_finished" in kinds
    assert any(
        e.kind == "peer_joined" and e.peer == "specialist" and e.data.get("dynamic") for e in events
    )
    assert any(e.kind == "peer_removed" and e.peer == "specialist" for e in events)

    viz_state = load_viz_state(run_dir)
    assert len(viz_state["rooms"]) == 1
    assert viz_state["rooms"][0]["dynamic"] is True
    html = render_viz_html(run_dir)
    assert "elastic-room" in html
    assert "specialist" in html
    assert "SPECIALIST_LIVE_REPORT" in html


class RealInteractiveAppAgent(BaseAgent):
    """Real Docker Harbor agent that communicates with an external App consumer via `collab reply`."""

    @staticmethod
    def name() -> str:
        return "flotilla-interactive-app-agent"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        res = await environment.exec("mkdir -p /outputs")
        assert res.return_code == 0, res.stderr

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        id_res = await environment.exec('printf "%s" "${FLOTILLA_PEER_NAME:-}"')
        peer_name = (id_res.stdout or "").strip()

        if peer_name == "lead":
            # Signal consumer we are ready for live mid-run steering
            r1 = await environment.exec('/usr/local/bin/collab reply "ASKING_CONSUMER_FOR_FOCUS"')
            assert r1.return_code == 0, r1.stderr

            got_msg = ""
            for _ in range(45):
                rd = await environment.exec("/usr/local/bin/collab read --wait 1 --json")
                assert rd.return_code == 0, rd.stderr
                msgs = json.loads(rd.stdout or "[]")
                for m in msgs:
                    if m.get("sender") == "user" and m.get("body"):
                        got_msg = m["body"]
                        break
                if got_msg:
                    break
            assert got_msg, "lead never received live consumer message inside Docker"

            r2 = await environment.exec(f'/usr/local/bin/collab reply "CONFIRMED: {got_msg}"')
            assert r2.return_code == 0, r2.stderr
            w = await environment.exec(
                f"printf 'Handled: %s' {shlex.quote(got_msg)} > /outputs/answer.md"
            )
            assert w.return_code == 0, w.stderr
            d = await environment.exec('/usr/local/bin/collab done "answered"')
            assert d.return_code == 0, d.stderr
        else:
            await environment.exec("sleep 20")

        context.model_usage = {
            "test/app": ModelUsage(n_input_tokens=15, n_output_tokens=8, cost_usd=0.01)
        }
        context.cost_usd = 0.01


INTERACTIVE_APP_AGENT_PATH = "tests.test_docker_e2e:RealInteractiveAppAgent"


@pytest.mark.skipif(not _docker_ready(), reason="Docker daemon not available")
async def test_real_docker_swarm_app_live_steer_and_reply(tmp_path: Path):
    """End-to-end live Docker Swarm App: consumer starts session, steers mid-flight, gets reply & artifact."""
    live_agent = AgentSpec(import_path=INTERACTIVE_APP_AGENT_PATH, model="test/app")
    swarm_app = SwarmApp(
        name="docker-live-desk",
        description="Live Docker interactive swarm app",
        mode="session",
        workflow=Workflow(
            name="docker-live-wf",
            agents={"responder": live_agent},
            jobs={
                "helpdesk": JobSpec(
                    swarm=JobSwarmConfig(
                        prompt="Assist the user.",
                        board=BoardConfig(
                            transport="host_relay",
                            room_id="live-desk-room",
                            stop_when="leader_done",
                            poll_interval_sec=0.25,
                        ),
                        peers=[
                            Peer(name="lead", agent="responder", leader=True),
                            Peer(name="helper", agent="responder"),
                        ],
                    ),
                    outputs=["/outputs/answer.md"],
                )
            },
        ),
    )

    api = create_app(swarm_app, data_dir=tmp_path / "live_server_data")
    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start = await client.post("/sessions", json={"message": "Check auth latency"})
        assert start.status_code == 202
        sid = start.json()["session_id"]

        # Wait until the live Docker container emits `ASKING_CONSUMER_FOR_FOCUS`
        manager = api.state.manager
        for _ in range(120):
            evs = manager.load_all_events(sid)
            if any(
                e.kind == "user_reply" and "ASKING_CONSUMER_FOR_FOCUS" in e.data.get("body", "")
                for e in evs
            ):
                break
            await asyncio.sleep(0.25)
        else:
            raise AssertionError("Docker swarm never emitted ASKING_CONSUMER_FOR_FOCUS")

        # Send live consumer steering message while Docker swarm is running!
        steer = await client.post(
            f"/sessions/{sid}/messages",
            json={"message": "Focus on OAuth refresh"},
        )
        assert steer.status_code == 200
        assert steer.json()["action"] == "steered"

        # Wait for turn to complete cleanly into `idle`
        for _ in range(120):
            cur = (await client.get(f"/sessions/{sid}")).json()
            if cur["status"] in ("idle", "completed", "failed"):
                break
            await asyncio.sleep(0.25)

        final = (await client.get(f"/sessions/{sid}")).json()
        assert final["status"] == "idle", final
        reply_bodies = [m["content"] for m in final["messages"] if m["role"] == "assistant"]
        assert any("CONFIRMED: Focus on OAuth refresh" in b for b in reply_bodies), reply_bodies
        assert "answer.md" in final["artifacts"]
        assert not any("room-transcript" in a for a in final["artifacts"])

        art = await client.get(f"/sessions/{sid}/artifacts/answer.md")
        assert art.status_code == 200
        assert art.text == "Handled: Focus on OAuth refresh"

        viz = await client.get(f"/builder/sessions/{sid}/viz")
        assert viz.status_code == 200
        assert "live-desk-room" in viz.text
