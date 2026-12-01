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

import typer
from harbor.models.task.task import Task
from rich.console import Console
from rich.table import Table

from flotilla.models import FlotillaTaskConfig, RunManifest, VerifierSpec, Workflow
from flotilla.patterns import PATTERN_CATALOG, sample_workflow_for_pattern
from flotilla.run import Flotilla
from flotilla.runtime import FlotillaCompiler, promote_run_to_eval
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


def _load_spec_file(path: Path) -> Workflow | FlotillaTaskConfig:
    if path.suffix.lower() in {".yml", ".yaml"}:
        return Workflow.from_yaml_file(path)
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
