"""Flotilla CLI: run, validate, compile, inspect, promote (prod -> eval), and patterns."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import httpx
import typer
import yaml
from harbor.models.task.task import Task
from rich.console import Console
from rich.table import Table

from flotilla.deploy import deploy_to_modal
from flotilla.models import FlotillaTaskConfig, RunManifest, SwarmApp, VerifierSpec, Workflow
from flotilla.patterns import PATTERN_CATALOG, sample_workflow_for_pattern
from flotilla.run import Flotilla
from flotilla.runtime import FlotillaCompiler, promote_run_to_eval, run_eval_from_run
from flotilla.server import create_app
from flotilla.settings import load_settings
from flotilla.viz import render_viz_html, render_viz_terminal, serve_viz

app = typer.Typer(
    name="flotilla",
    help="GitHub-Actions-style multi-agent workflows, pure swarms, and prod-to-eval on Harbor.",
    no_args_is_help=True,
)
console = Console()


def _load_python_attr(target: str) -> Any:
    file_part, attr = target.rsplit(":", 1)
    py_path = Path(file_part).resolve()
    if not py_path.is_file():
        raise typer.BadParameter(f"Python file not found: {py_path}")
    spec = importlib.util.spec_from_file_location("_flotilla_user_target", py_path)
    if spec is None or spec.loader is None:
        raise typer.BadParameter(f"Could not load module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_flotilla_user_target"] = mod
    spec.loader.exec_module(mod)
    obj = getattr(mod, attr, None)
    if obj is None:
        raise typer.BadParameter(f"Attribute '{attr}' not found in {py_path}")
    return obj


def _load_spec_file(path: Path) -> SwarmApp | Workflow | FlotillaTaskConfig:
    if path.suffix.lower() in {".yml", ".yaml"}:
        raw_text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text) or {}
        if isinstance(data, dict) and ("workflow" in data or "workflow_file" in data):
            return SwarmApp.model_validate_yaml(raw_text)
        return Workflow.model_validate_yaml(raw_text)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if "jobs" in data:
        return Workflow.model_validate(data)
    return FlotillaTaskConfig.model_validate(data)


@app.command()
def validate(
    target: str = typer.Argument(
        ...,
        help="Path to workflow.yml/.toml, task.toml, Harbor task dir, or script.py:workflow",
    ),
) -> None:
    """Validate a workflow.yml/.toml, task.toml DAG, or standard Harbor task directory."""
    base_dir: Path | None = None
    if ":" in target and not Path(target).exists():
        loaded: Any = _load_python_attr(target)
        base_dir = Path(target.rsplit(":", 1)[0]).resolve().parent
        if callable(loaded) and not isinstance(loaded, (Workflow, FlotillaTaskConfig)):
            loaded = loaded()
    else:
        p = Path(target)
        if p.is_dir():
            cfg_path = p / "task.toml"
            if not cfg_path.is_file():
                raise typer.BadParameter(f"Directory '{p}' does not contain task.toml")
            loaded = _load_spec_file(cfg_path)
            base_dir = p.resolve()
            if isinstance(loaded, FlotillaTaskConfig) and not loaded.has_dag_features():
                ok_exec = Task.is_valid_dir(p, disable_verification=True)
                ok_eval = Task.is_valid_dir(p, disable_verification=False)
                if not ok_exec:
                    raise typer.Exit(code=1)
                console.print(
                    f"[bold green]Valid Harbor task directory:[/bold green] {p.name} "
                    f"(exec={ok_exec}, eval={ok_eval})"
                )
                return
        elif p.is_file():
            loaded = _load_spec_file(p)
            base_dir = p.resolve().parent
        else:
            raise typer.BadParameter(f"Target not found: {target}")

    if isinstance(loaded, SwarmApp):
        wf = loaded.resolve_workflow(base_dir)
        console.print(
            f"[bold green]Valid Swarm App:[/bold green] {loaded.name} "
            f"(v{loaded.version}, mode={loaded.mode})"
        )
        if loaded.inputs:
            console.print(
                "Consumer inputs: "
                + ", ".join(
                    f"{k}:{f.type}{'*' if f.required else ''}" for k, f in loaded.inputs.items()
                )
            )
        loaded = wf

    if isinstance(loaded, Workflow):
        plan = loaded.validate_workflow()
        if base_dir is not None:
            for env_name, espec in loaded.environments.items():
                resolved_e = espec.resolve_paths(base_dir)
                if resolved_e.dockerfile and not resolved_e.dockerfile.is_file():
                    raise typer.BadParameter(
                        f"Environment '{env_name}' dockerfile not found: {resolved_e.dockerfile}"
                    )
            for jid, job in loaded.jobs.items():
                if job.uses is not None and "${{" not in str(job.uses):
                    up = job.uses if job.uses.is_absolute() else (base_dir / job.uses).resolve()
                    if not up.exists():
                        raise typer.BadParameter(f"Job '{jid}' uses path not found: {up}")
                if job.prompt_file is not None:
                    pf = (
                        job.prompt_file
                        if job.prompt_file.is_absolute()
                        else (base_dir / job.prompt_file).resolve()
                    )
                    if not pf.is_file():
                        raise typer.BadParameter(f"Job '{jid}' prompt_file not found: {pf}")
        console.print(f"[bold green]Valid Workflow:[/bold green] {loaded.name}")
        table = Table(title="Job Execution Waves")
        table.add_column("Wave", style="cyan")
        table.add_column("Job", style="bold")
        table.add_column("Kind")
        table.add_column("Needs")
        table.add_column("Matrix")
        table.add_column("Inputs")
        for w_idx, wave in enumerate(plan.waves):
            for jid in wave:
                job = loaded.jobs[jid]
                kind = (
                    f"uses:{job.uses}"
                    if job.uses
                    else (
                        f"swarm(dynamic≤{job.swarm.effective_board().max_peers})"
                        if job.swarm.effective_board().dynamic
                        else "swarm"
                    )
                    if job.swarm
                    else "command"
                    if job.run
                    else f"steps({len(job.steps)})"
                    if job.steps
                    else "agent"
                )
                matrix_str = (
                    ", ".join(f"{k}[{len(v)}]" for k, v in job.matrix.items())
                    if job.matrix
                    else "-"
                )
                table.add_row(
                    str(w_idx),
                    jid,
                    kind,
                    ", ".join(job.needs) or "-",
                    matrix_str,
                    ", ".join(f"{ref}->{dst}" for dst, ref in job.inputs.items()) or "-",
                )
        console.print(table)
        if loaded.environments:
            console.print(
                f"Environments: {', '.join(f'{k} ({v.dockerfile.name if v.dockerfile else v.docker_image})' for k, v in loaded.environments.items())}"
            )
        console.print(
            f"Agents: {', '.join(f'{k} ({v.harness}/{v.model})' for k, v in loaded.agents.items()) or 'default'}"
        )
        return

    if isinstance(loaded, FlotillaTaskConfig):
        plan = loaded.plan()
        console.print("[bold green]Valid FlotillaTaskConfig (task.toml)[/bold green]")
        table = Table(title="Step DAG Waves")
        table.add_column("Wave", style="cyan")
        table.add_column("Step", style="bold")
        table.add_column("Mode")
        table.add_column("Service / Pool")
        table.add_column("Agent")
        table.add_column("Depends On")
        for w_idx, wave in enumerate(plan.waves):
            for step_name in wave:
                st = plan.steps_by_name[step_name]
                svc = (
                    f"pool:{st.pool}"
                    if st.pool
                    else (
                        ", ".join(p.service or p.name for p in st.participants)
                        if st.mode in ("collab", "swarm")
                        else (st.service or "main")
                    )
                )
                agent_label = (
                    st.agent_name
                    or (st.agent_spec.harness if st.agent_spec else None)
                    or ("multi" if st.participants else "default")
                )
                table.add_row(
                    str(w_idx),
                    st.name,
                    st.mode,
                    svc,
                    agent_label,
                    ", ".join(st.depends_on) or "-",
                )
        console.print(table)
        return

    raise typer.BadParameter(f"Unsupported target object: {type(loaded).__name__}")


@app.command(name="compile")
def compile_cmd(
    spec: Path = typer.Argument(..., help="Path to a Flotilla task.toml"),
    out: Path = typer.Option(..., "--out", "-o", help="Output Harbor task directory"),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Compile a Flotilla task.toml into a Harbor-valid task directory."""
    settings = load_settings(config)
    cfg = FlotillaTaskConfig.from_toml_file(spec)
    compiled = FlotillaCompiler(settings).compile_task_config(cfg, out)
    console.print(f"[bold green]Compiled Harbor task[/bold green] -> {compiled}")


@app.command()
def run(
    target: str = typer.Argument(
        ...,
        help="Harbor task dir, task.toml, workflow.yml/.toml, or script.py:main",
    ),
    out: Path | None = typer.Option(None, "--out", "-o", help="Explicit run output directory"),
    verify: bool = typer.Option(
        False,
        "--verify",
        help="Run Harbor verifier (skipped by default for execution mode).",
    ),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Run a Harbor task, task.toml DAG, workflow.toml, or Python async workflow."""
    settings = load_settings(config)

    async def _exec() -> RunManifest:
        if ":" in target and not Path(target).exists():
            obj = _load_python_attr(target)
            if isinstance(obj, Workflow):
                async with Flotilla.run(
                    obj.name, run_dir=out, settings=settings, verify=verify
                ) as r:
                    await r.workflow(obj, base_dir=Path(target.rsplit(":", 1)[0]).resolve().parent)
                assert r.manifest is not None
                return r.manifest
            if callable(obj):
                run_name = getattr(obj, "__name__", "python-run")
                async with Flotilla.run(
                    run_name, run_dir=out, settings=settings, verify=verify
                ) as r:
                    res = obj(r)
                    if inspect.isawaitable(res):
                        await res
                assert r.manifest is not None
                return r.manifest
            raise typer.BadParameter(f"Target '{target}' must be a Workflow or callable(run).")

        p = Path(target).resolve()
        if p.is_dir():
            async with Flotilla.run(p.name, run_dir=out, settings=settings, verify=verify) as r:
                await r.harbor_task(p, verify=verify)
            assert r.manifest is not None
            return r.manifest

        if not p.is_file():
            raise typer.BadParameter(f"Target not found: {target}")

        loaded = _load_spec_file(p)
        if isinstance(loaded, SwarmApp):
            loaded = loaded.resolve_workflow(p.parent)
        if isinstance(loaded, Workflow):
            async with Flotilla.run(
                loaded.name, run_dir=out, settings=settings, verify=verify
            ) as r:
                await r.workflow(loaded, base_dir=p.parent)
            assert r.manifest is not None
            return r.manifest

        run_name = str(loaded.metadata.get("name", p.stem))
        async with Flotilla.run(run_name, run_dir=out, settings=settings, verify=verify) as r:
            await r.dag(loaded, verify=verify)
        assert r.manifest is not None
        return r.manifest

    manifest = asyncio.run(_exec())
    color = "green" if manifest.status == "succeeded" else "red"
    console.print(
        f"[bold]{manifest.name}[/bold] -> [bold {color}]{manifest.status}[/bold {color}] "
        f"({len(manifest.nodes)} nodes, ${manifest.total_cost_usd:.4f})"
    )
    console.print(f"Manifest: {Path(manifest.run_dir) / 'run-manifest.json'}")
    if manifest.status != "succeeded":
        raise typer.Exit(code=1)


@app.command(name="inspect")
def inspect_run(
    run_dir: Path = typer.Argument(..., help="Run directory containing run-manifest.json"),
) -> None:
    """Inspect a completed run's nodes, models, costs, rewards, and outputs."""
    manifest = RunManifest.load(run_dir / "run-manifest.json")
    table = Table(title=f"Run: {manifest.run_id} ({manifest.status})")
    table.add_column("Node", style="bold")
    table.add_column("Kind", style="cyan")
    table.add_column("Status")
    table.add_column("Agent")
    table.add_column("Harness / Model")
    table.add_column("Cost")
    table.add_column("Rewards")
    table.add_column("Outputs")
    for n in manifest.nodes:
        hm = "/".join(x for x in (n.harness, n.model) if x) or "-"
        table.add_row(
            n.name,
            n.kind,
            n.status,
            n.agent_name or "-",
            hm,
            f"${n.cost_usd:.4f}",
            json.dumps(n.rewards) if n.rewards else "-",
            ", ".join(sorted(set(n.outputs.keys()))) or "-",
        )
    console.print(table)
    console.print(f"Total cost: ${manifest.total_cost_usd:.4f}")


@app.command(name="eval")
def eval_cmd(
    target: str = typer.Argument(
        ...,
        help="Deployed App URL (with SESSION_ID) OR local prod run dir containing run-manifest.json",
    ),
    session_id: str | None = typer.Argument(
        None,
        help="Session ID when TARGET is a deployed App URL",
    ),
    turn: int | None = typer.Option(
        None, "--turn", help="Turn number to evaluate (defaults to latest)"
    ),
    node: str | None = typer.Option(None, "--node", "-n", help="Specific node name to evaluate"),
    verifier: Path | None = typer.Option(None, "--verifier", "-v", help="Path to verifier test.sh"),
    inline_verifier: str | None = typer.Option(
        None, "--inline-verifier", help="Inline bash verifier script"
    ),
    require_artifact: list[str] = typer.Option(
        [], "--require-artifact", help="Container path(s) required to exist"
    ),
    json_schema: list[str] = typer.Option(
        [], "--json-schema", help="Schema check in '<container_path>=<schema.json>' format"
    ),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Override model for this eval run"
    ),
    harness: str | None = typer.Option(
        None, "--harness", help="Override agent harness for this eval"
    ),
    import_path: str | None = typer.Option(
        None, "--import-path", help="Override custom Harbor agent import_path"
    ),
    builder_key: str | None = typer.Option(
        None,
        "--builder-key",
        envvar="FLOTILLA_BUILDER_KEY",
        help="Optional Builder Bearer key when evaluating a deployed App",
    ),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Run a 1-step Harbor eval straight from a prod session or run dir (no promote/pull dance)."""
    import time

    schemas: dict[str, dict[str, Any]] = {}
    for entry in json_schema:
        if "=" not in entry:
            raise typer.BadParameter("--json-schema must be '<container_path>=<schema.json>'")
        artifact_path, schema_file = entry.split("=", 1)
        schemas[artifact_path] = json.loads(Path(schema_file).read_text(encoding="utf-8"))

    inline_script = inline_verifier
    if verifier is not None:
        inline_script = verifier.read_text(encoding="utf-8")

    if not inline_script and not require_artifact and not schemas:
        raise typer.BadParameter(
            "Provide --verifier, --inline-verifier, --require-artifact, or --json-schema."
        )

    def _print_result(data: dict[str, Any]) -> None:
        passed = bool(data.get("passed"))
        verdict = "[bold green]PASS[/bold green]" if passed else "[bold red]FAIL[/bold red]"
        table = Table(title=f"Flotilla Eval — {data.get('node', 'eval')}")
        table.add_column("Field", style="cyan")
        table.add_column("Value")
        table.add_row("Verdict", verdict)
        table.add_row("Rewards", json.dumps(data.get("rewards") or {}))
        table.add_row("Model", str(data.get("model") or "-"))
        table.add_row("Harness", str(data.get("harness") or "-"))
        cost = float(data.get("cost_usd") or 0.0)
        base_cost = float(data.get("baseline_cost_usd") or 0.0)
        delta = float(data.get("cost_delta_usd") or 0.0)
        table.add_row("Cost (vs prod)", f"${cost:.4f} (baseline ${base_cost:.4f}, Δ {delta:+.4f})")
        if data.get("error"):
            table.add_row("Error", str(data["error"]))
        console.print(table)
        if not passed:
            raise typer.Exit(code=1)

    # Remote deployed App URL -> run eval directly inside Modal / server worker
    if target.startswith(("http://", "https://")):
        if not session_id:
            raise typer.BadParameter("When TARGET is an App URL, also pass SESSION_ID.")
        base = target.rstrip("/")
        headers = {"Authorization": f"Bearer {builder_key}"} if builder_key else {}
        payload = {
            "turn": turn,
            "node": node,
            "inline_verifier": inline_script,
            "require_artifacts": list(require_artifact),
            "json_schemas": schemas,
            "model": model,
            "harness": harness,
            "import_path": import_path,
        }
        with httpx.Client(timeout=300.0) as client:
            resp = client.post(
                f"{base}/builder/sessions/{session_id}/eval",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            ev = resp.json()
            eval_id = ev["eval_id"]
            while ev.get("status") == "running":
                time.sleep(2.0)
                poll = client.get(
                    f"{base}/builder/sessions/{session_id}/evals/{eval_id}",
                    headers=headers,
                )
                poll.raise_for_status()
                ev = poll.json()
        _print_result(ev)
        return

    # Local prod run dir -> run eval directly in one step
    v_spec = VerifierSpec(
        inline_script=inline_script,
        required_artifacts=list(require_artifact),
        json_schemas=schemas,
        enabled=True,
    )
    outcome = asyncio.run(
        run_eval_from_run(
            run_dir=Path(target),
            verifier=v_spec,
            node_name=node,
            agent_override_model=model,
            agent_override_harness=harness,
            agent_override_import_path=import_path,
            settings=load_settings(config),
        )
    )
    _print_result(outcome)


@app.command()
def promote(
    run_dir: Path = typer.Argument(..., help="Completed prod run dir with run-manifest.json"),
    out: Path = typer.Option(..., "--out", "-o", help="Destination Harbor eval task directory"),
    node: str | None = typer.Option(
        None,
        "--node",
        "-n",
        help="Specific node name to promote (defaults to final non-command node).",
    ),
    verifier: Path | None = typer.Option(
        None, "--verifier", "-v", help="Path to verifier test.sh script"
    ),
    inline_verifier: str | None = typer.Option(
        None, "--inline-verifier", help="Inline bash verifier script"
    ),
    require_artifact: list[str] = typer.Option(
        [], "--require-artifact", help="Container path(s) checked by auto-generated verifier"
    ),
    json_schema: list[str] = typer.Option(
        [],
        "--json-schema",
        help="Auto-verifier schema check in '<container_path>=<schema.json>' format",
    ),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Promote any node from a production run into a frozen Harbor eval task."""
    schemas: dict[str, dict] = {}
    for entry in json_schema:
        if "=" not in entry:
            raise typer.BadParameter("--json-schema must be '<container_path>=<schema.json>'")
        artifact_path, schema_file = entry.split("=", 1)
        schemas[artifact_path] = json.loads(Path(schema_file).read_text(encoding="utf-8"))

    if not verifier and not inline_verifier and not require_artifact and not schemas:
        raise typer.BadParameter(
            "Provide --verifier, --inline-verifier, --require-artifact, or --json-schema."
        )

    v_spec = VerifierSpec(
        script=verifier,
        inline_script=inline_verifier,
        required_artifacts=list(require_artifact),
        json_schemas=schemas,
        enabled=True,
    )
    eval_dir = promote_run_to_eval(
        run_dir=run_dir,
        output_dir=out,
        verifier=v_spec,
        node_name=node,
        settings=load_settings(config),
    )
    console.print(f"[bold green]Promoted prod node to Harbor eval task:[/bold green] {eval_dir}")


@app.command()
def viz(
    run_dir: Path = typer.Argument(..., help="Flotilla run directory (live or completed)"),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Write standalone interactive HTML file (defaults to <run_dir>/viz.html).",
    ),
    serve: bool = typer.Option(
        False,
        "--serve",
        help="Serve live auto-refreshing visualizer over HTTP.",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for --serve."),
    port: int = typer.Option(8765, "--port", "-p", help="Bind port for --serve."),
    open_browser: bool = typer.Option(
        False, "--open", help="Open the visualizer URL in the default browser."
    ),
    ascii_mode: bool = typer.Option(
        False,
        "--ascii",
        help="Render a Rich terminal summary instead of HTML.",
    ),
) -> None:
    """Visualize a Flotilla swarm or workflow run (interactive HTML, live --serve, or --ascii)."""
    target = run_dir.resolve()
    if not target.is_dir():
        raise typer.BadParameter(f"Run directory not found: {target}")

    if ascii_mode:
        render_viz_terminal(target, console)
        return

    if serve:
        console.print(
            f"[bold cyan]Serving live Flotilla visualizer[/bold cyan] for [bold]{target.name}[/bold] "
            f"at http://{host}:{port} (Ctrl+C to stop)"
        )
        serve_viz(target, host=host, port=port, open_browser=open_browser)
        return

    dest = out.resolve() if out is not None else (target / "viz.html")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_viz_html(target, live=False), encoding="utf-8")
    console.print(f"[bold green]Wrote swarm visualizer:[/bold green] {dest}")
    if open_browser:
        import webbrowser

        webbrowser.open(dest.as_uri())


def _parse_kv_inputs(entries: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in entries:
        if "=" not in item:
            raise typer.BadParameter(f"Expected --input key=value, got: {item}")
        k, v = item.split("=", 1)
        parsed[k.strip()] = v
    return parsed


def _stream_sse_turn(
    client: httpx.Client,
    base_url: str,
    session_id: str,
    headers: dict[str, str],
) -> None:
    base = base_url.rstrip("/")
    url = f"{base}/sessions/{session_id}/stream?until_idle=true"
    last_event_id: str | None = None
    for _attempt in range(8):
        req_headers = dict(headers)
        if last_event_id:
            req_headers["Last-Event-ID"] = last_event_id
        try:
            with client.stream("GET", url, headers=req_headers, timeout=None) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    if line.startswith("id:"):
                        last_event_id = line.removeprefix("id:").strip() or last_event_id
                        continue
                    if not line.startswith("data:"):
                        continue
                    raw = line.removeprefix("data:").strip()
                    try:
                        ev = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    etype = ev.get("type")
                    if etype == "progress":
                        console.print(f"[dim]… {ev.get('detail', 'Working...')}[/dim]")
                    elif etype == "reply":
                        console.print(f"[bold cyan]app>[/bold cyan] {ev.get('content', '')}")
                    elif etype == "artifact":
                        arts = ", ".join(ev.get("artifacts", []))
                        console.print(f"[green]artifacts:[/green] {arts}")
                    elif etype == "status" and ev.get("status") in ("failed", "cancelled"):
                        console.print(
                            f"[bold red]{ev.get('status')}:[/bold red] {ev.get('detail', '')}"
                        )
            return
        except (httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.ConnectError):
            # Reconnect cleanly if a cloud proxy closes a long-lived SSE stream mid-turn.
            try:
                cur = client.get(f"{base}/sessions/{session_id}", headers=headers, timeout=20.0)
                if cur.status_code == 200 and cur.json().get("status") in {
                    "idle",
                    "completed",
                    "failed",
                    "cancelled",
                }:
                    return
            except httpx.HTTPError:
                pass
            continue


@app.command()
def serve(
    target: Path = typer.Argument(..., help="Path to app.yml or workflow.yml/.toml"),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port"),
    data_dir: Path = typer.Option(
        Path(".flotilla_data"), "--data-dir", help="Session & artifact storage directory"
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="Override Harbor environment provider (e.g. docker, modal)"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="FLOTILLA_API_KEY", help="Optional Consumer Bearer API key"
    ),
    builder_key: str | None = typer.Option(
        None,
        "--builder-key",
        envvar="FLOTILLA_BUILDER_KEY",
        help="Optional Builder Bearer key for /builder/* routes",
    ),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Serve a Flotilla Swarm App locally (Consumer Web UI/API + Builder Viz/Control)."""
    import uvicorn

    swarm_app, base_dir = SwarmApp.from_file(target)
    fastapi_app = create_app(
        swarm_app,
        data_dir=data_dir,
        base_dir=base_dir,
        settings=load_settings(config),
        provider_override=provider,
        api_key=api_key,
        builder_key=builder_key,
    )
    console.print(
        f"[bold green]Serving Swarm App:[/bold green] {swarm_app.name} (mode={swarm_app.mode})"
    )
    console.print(f"  Consumer UI / API: [cyan]http://{host}:{port}/[/cyan]")
    console.print(f"  Builder Sessions:  [magenta]http://{host}:{port}/builder/sessions[/magenta]")
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def deploy(
    target: Path = typer.Argument(..., help="Path to app.yml or workflow.yml/.toml"),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Output directory for generated Modal deployment bundle"
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Generate modal_app.py + inlined app.yml without invoking `modal deploy`.",
    ),
    env: str | None = typer.Option(None, "--env", help="Optional Modal environment name"),
) -> None:
    """Deploy a Flotilla Swarm App to Modal (Consumer UI/API + Modal Sandboxes + Builder Viz)."""
    try:
        inlined, modal_file = deploy_to_modal(target, out_dir=out, dry_run=dry_run, env_name=env)
    except RuntimeError as exc:
        console.print(f"[bold red]Deploy error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if dry_run:
        console.print(
            f"[bold green]Generated Modal bundle for '{inlined.name}':[/bold green] {modal_file}"
        )
        console.print(f"Deploy anytime with: [cyan]modal deploy {modal_file}[/cyan]")
    else:
        console.print(f"[bold green]Deployed '{inlined.name}' to Modal[/bold green] ({modal_file})")


@app.command()
def call(
    url: str = typer.Argument(..., help="Deployed Swarm App base URL (e.g. https://...modal.run)"),
    message: str = typer.Argument(..., help="Message / request to send to the App"),
    inputs: list[str] = typer.Option([], "--input", "-i", help="Optional key=value app inputs"),
    session_id: str | None = typer.Option(
        None, "--session", "-s", help="Existing session_id to continue or steer"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="FLOTILLA_API_KEY", help="Optional Consumer Bearer API key"
    ),
    json_output: bool = typer.Option(False, "--json", help="Print final session JSON"),
) -> None:
    """Consumer CLI: send a request to a deployed Swarm App and stream the response."""
    base = url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(timeout=60.0) as client:
        if session_id:
            resp = client.post(
                f"{base}/sessions/{session_id}/messages",
                json={"message": message},
                headers=headers,
            )
            resp.raise_for_status()
            sid = session_id
        else:
            resp = client.post(
                f"{base}/sessions",
                json={"message": message, "inputs": _parse_kv_inputs(inputs)},
                headers=headers,
            )
            resp.raise_for_status()
            sid = resp.json()["session_id"]
            if not json_output:
                console.print(f"[dim]session: {sid}[/dim]")

        if not json_output:
            _stream_sse_turn(client, base, sid, headers)
            final = client.get(f"{base}/sessions/{sid}", headers=headers)
            final.raise_for_status()
            sdata = final.json()
            if sdata.get("artifacts"):
                console.print(
                    "[bold]Downloads:[/bold] "
                    + ", ".join(f"{base}/sessions/{sid}/artifacts/{a}" for a in sdata["artifacts"])
                )
        else:
            # Wait for stream completion silently then emit final JSON
            with client.stream(
                "GET",
                f"{base}/sessions/{sid}/stream?until_idle=true",
                headers=headers,
                timeout=None,
            ) as sresp:
                sresp.raise_for_status()
                for _ in sresp.iter_lines():
                    pass
            final = client.get(f"{base}/sessions/{sid}", headers=headers)
            final.raise_for_status()
            typer.echo(json.dumps(final.json(), indent=2))


@app.command()
def chat(
    url: str = typer.Argument(..., help="Deployed Swarm App base URL"),
    inputs: list[str] = typer.Option([], "--input", "-i", help="Optional key=value app inputs"),
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="FLOTILLA_API_KEY", help="Optional Consumer Bearer API key"
    ),
) -> None:
    """Consumer CLI: interactive multi-turn chat session with a deployed Swarm App."""
    base = url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    parsed_inputs = _parse_kv_inputs(inputs)
    with httpx.Client(timeout=60.0) as client:
        info = client.get(f"{base}/info", headers=headers)
        info.raise_for_status()
        meta = info.json()
        console.print(
            f"[bold green]Connected to {meta['name']}[/bold green] "
            f"(v{meta.get('version', '0.1.0')}, mode={meta.get('mode', 'session')})"
        )
        if meta.get("description"):
            console.print(f"[dim]{meta['description']}[/dim]")
        console.print("[dim]Type a message, /stop to cancel, or /exit to quit.[/dim]")

        sid: str | None = None
        while True:
            try:
                user_text = console.input("[bold blue]you>[/bold blue] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not user_text:
                continue
            if user_text in {"/exit", "/quit"}:
                break
            if user_text == "/stop" and sid:
                client.post(f"{base}/sessions/{sid}/stop", headers=headers)
                console.print("[yellow]Session stopped.[/yellow]")
                sid = None
                continue

            if sid is None:
                resp = client.post(
                    f"{base}/sessions",
                    json={"message": user_text, "inputs": parsed_inputs},
                    headers=headers,
                )
                resp.raise_for_status()
                sid = resp.json()["session_id"]
            else:
                resp = client.post(
                    f"{base}/sessions/{sid}/messages",
                    json={"message": user_text},
                    headers=headers,
                )
                if resp.status_code == 409:
                    console.print(
                        "[yellow]Previous task completed; starting a new session.[/yellow]"
                    )
                    resp = client.post(
                        f"{base}/sessions",
                        json={"message": user_text, "inputs": parsed_inputs},
                        headers=headers,
                    )
                    resp.raise_for_status()
                    sid = resp.json()["session_id"]
                else:
                    resp.raise_for_status()

            _stream_sse_turn(client, base, sid, headers)


@app.command()
def sessions(
    url: str = typer.Argument(
        ..., help="Deployed Flotilla app base URL (e.g. https://...modal.run)"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="FLOTILLA_BUILDER_KEY", help="Optional builder/API key"
    ),
    status: str | None = typer.Option(
        None, "--status", help="Filter by status (running, idle, completed, failed, cancelled)"
    ),
    limit: int = typer.Option(25, "--limit", "-n", help="Max sessions to display"),
) -> None:
    """List running and past swarm sessions on a deployed Flotilla server."""
    base = url.rstrip("/")
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{base}/builder/sessions", headers=headers)
        resp.raise_for_status()
        rows = resp.json()

    if status:
        rows = [r for r in rows if r.get("status") == status]
    rows = rows[: max(1, limit)]

    table = Table(title=f"Flotilla Swarms · {base}/builder")
    table.add_column("Session ID", style="bold cyan")
    table.add_column("Status")
    table.add_column("Turns", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Prompt")
    table.add_column("Viz URL", style="dim")
    for r in rows:
        sid = str(r.get("session_id", ""))
        st = str(r.get("status", ""))
        st_fmt = (
            f"[green]{st}[/green]" if st in {"running", "idle", "completed"} else f"[red]{st}[/red]"
        )
        msgs = r.get("messages") or []
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        prompt_prev = str(first_user).replace("\n", " ")[:48]
        table.add_row(
            sid,
            st_fmt,
            str(r.get("turns", 1)),
            f"${float(r.get('total_cost_usd') or 0.0):.4f}",
            prompt_prev,
            f"{base}/builder/sessions/{sid}/viz",
        )
    console.print(table)
    console.print(f"[dim]Dashboard: {base}/builder[/dim]")


@app.command()
def stop(
    url: str = typer.Argument(..., help="Deployed Flotilla app base URL"),
    session_id: str = typer.Argument(..., help="Session ID to stop"),
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="FLOTILLA_API_KEY", help="Optional API key"
    ),
    force: bool = typer.Option(False, "--force", help="Force-cancel the underlying Modal worker"),
) -> None:
    """Stop a running swarm session on a deployed Flotilla server."""
    base = url.rstrip("/")
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{base}/sessions/{session_id}/stop",
            params={"force": "true" if force else "false"},
            headers=headers,
        )
        resp.raise_for_status()
        rec = resp.json()
    console.print(f"[yellow]Stopped[/yellow] {rec['session_id']} → status={rec['status']}")


@app.command()
def patterns(
    name: str | None = typer.Argument(
        None,
        help="Optional pattern name to print a starter GitHub-Actions-style workflow.yml.",
    ),
    fmt: str = typer.Option("yaml", "--format", "-f", help="Output format: yaml or toml."),
) -> None:
    """List general workflow patterns or dump a starter workflow.yml (or .toml)."""
    if name is not None:
        wf = sample_workflow_for_pattern(name)
        typer.echo(wf.model_dump_toml() if fmt.lower() == "toml" else wf.model_dump_yaml())
        return

    table = Table(title="Flotilla Patterns")
    table.add_column("Pattern", style="cyan bold")
    table.add_column("Description")
    for info in PATTERN_CATALOG.values():
        table.add_row(info.name, info.summary)
    console.print(table)
    console.print("Run `flotilla patterns <name>` to print a starter workflow.yml.")


if __name__ == "__main__":
    app()
