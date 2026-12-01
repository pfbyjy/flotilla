"""Flotilla CLI: validate, compile, run, promote (prod -> eval), and inspect swarm patterns."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from flotilla.models.dag import FlotillaTaskConfig
from flotilla.models.workflow import VerifierSpec, WorkflowSpec
from flotilla.patterns.builders import PATTERN_CATALOG, sample_workflow_for_pattern
from flotilla.runtime.compiler import FlotillaCompiler
from flotilla.runtime.executor import WorkflowExecutor
from flotilla.runtime.promote import promote_run_to_eval
from flotilla.settings import load_settings

app = typer.Typer(
    name="flotilla",
    help="Multi-agent DAGs, pure peer swarms, and prod-to-eval workflows built on Harbor.",
    no_args_is_help=True,
)
console = Console()


def load_spec(target: str) -> WorkflowSpec | FlotillaTaskConfig:
    """Load a `WorkflowSpec` or `FlotillaTaskConfig` from a TOML file or `path.py:attr`."""
    if ":" in target and not Path(target).exists():
        file_part, attr = target.rsplit(":", 1)
        py_path = Path(file_part).resolve()
        if not py_path.is_file():
            raise typer.BadParameter(f"Python spec file not found: {py_path}")
        spec = importlib.util.spec_from_file_location("_flotilla_user_spec", py_path)
        if spec is None or spec.loader is None:
            raise typer.BadParameter(f"Could not load module from {py_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_flotilla_user_spec"] = mod
        spec.loader.exec_module(mod)
        obj = getattr(mod, attr, None)
        if callable(obj) and not isinstance(obj, (WorkflowSpec, FlotillaTaskConfig)):
            obj = obj()
        if not isinstance(obj, (WorkflowSpec, FlotillaTaskConfig)):
            raise typer.BadParameter(
                f"Attribute '{attr}' in {py_path} must be a WorkflowSpec or FlotillaTaskConfig."
            )
        return obj

    path = Path(target)
    if path.is_dir():
        path = path / "task.toml"
    if not path.is_file():
        raise typer.BadParameter(f"Spec file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    data = tomllib.loads(raw_text)
    if "stages" in data:
        return WorkflowSpec.model_validate(data)
    return FlotillaTaskConfig.model_validate(data)


@app.command()
def validate(
    spec: str = typer.Argument(..., help="Path to task.toml, workflow.toml, or script.py:attr"),
) -> None:
    """Validate DAG acyclicity, blind-wave isolation, roles, pools, and quorum constraints."""
    loaded = load_spec(spec)
    if isinstance(loaded, WorkflowSpec):
        plan = loaded.validate_workflow()
        console.print(f"[bold green]Valid WorkflowSpec:[/bold green] {loaded.name}")
        table = Table(title="Outer Execution Waves")
        table.add_column("Wave", style="cyan")
        table.add_column("Stage", style="bold")
        table.add_column("Kind")
        table.add_column("Depends On")
        table.add_column("Inputs (Read-Only)")
        for w_idx, wave in enumerate(plan.waves):
            for s_name in wave:
                st = plan.stages_by_name[s_name]
                table.add_row(
                    str(w_idx),
                    s_name,
                    st.kind,
                    ", ".join(st.depends_on) or "-",
                    ", ".join(f"{i.from_stage}:{i.artifact}->{i.mount_as}" for i in st.inputs)
                    or "-",
                )
        console.print(table)
        console.print(
            f"Roles: {', '.join(f'{k} ({v.agent}/{v.model})' for k, v in loaded.roles.items()) or 'default'}"
        )
        console.print(
            f"Verifier: {'enabled' if (loaded.verifier and loaded.verifier.enabled) else 'disabled (prod execution mode)'}"
        )
    else:
        plan = loaded.plan()
        console.print("[bold green]Valid FlotillaTaskConfig (task.toml)[/bold green]")
        table = Table(title="Step DAG Waves")
        table.add_column("Wave", style="cyan")
        table.add_column("Step", style="bold")
        table.add_column("Mode")
        table.add_column("Service / Pool")
        table.add_column("Role")
        table.add_column("Depends On")
        for w_idx, wave in enumerate(plan.waves):
            for step_name in wave:
                st = plan.steps_by_name[step_name]
                target = (
                    f"pool:{st.pool}"
                    if st.pool
                    else (
                        ", ".join(p.service or p.name for p in st.participants)
                        if st.mode in ("collab", "swarm")
                        else (st.service or "main")
                    )
                )
                table.add_row(
                    str(w_idx),
                    st.name,
                    st.mode,
                    target,
                    st.role or ("multi" if st.participants else "default"),
                    ", ".join(st.depends_on) or "-",
                )
        console.print(table)
        console.print(f"Services required: {', '.join(sorted(plan.all_services))}")


@app.command(name="compile")
def compile_cmd(
    spec: str = typer.Argument(..., help="Path to task.toml, workflow.toml, or script.py:attr"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory for compiled Harbor tasks"),
    verify: bool = typer.Option(
        False,
        "--verify",
        help="Include verifier tests/test.sh (disabled by default for execution mode).",
    ),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Compile a Flotilla spec into Harbor-valid task directories."""
    settings = load_settings(config)
    compiler = FlotillaCompiler(settings)
    loaded = load_spec(spec)

    if isinstance(loaded, WorkflowSpec):
        result = compiler.compile_workflow(loaded, out, include_verifier=verify)
        total_tasks = sum(len(paths) for paths in result.values())
        console.print(
            f"[bold green]Compiled workflow '{loaded.name}'[/bold green] -> {out} "
            f"({len(result)} stages, {total_tasks} Harbor task dirs)"
        )
    else:
        compiled = compiler.compile_task_config(loaded, out)
        console.print(f"[bold green]Compiled task[/bold green] -> {compiled}")


@app.command()
def run(
    spec: str = typer.Argument(..., help="Path to workflow.toml or script.py:attr"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Explicit run output directory"),
    verify: bool = typer.Option(
        False,
        "--verify",
        help="Run verification after execution (skipped by default in prod execution mode).",
    ),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Run a workflow across Harbor sandboxes and save a frozen run-manifest.json."""
    settings = load_settings(config)
    loaded = load_spec(spec)
    if isinstance(loaded, FlotillaTaskConfig):
        from flotilla.models.workflow import EnvironmentSpec, TrialStage

        loaded = WorkflowSpec(
            name=str(loaded.metadata.get("name", "task-dag")),
            environment=EnvironmentSpec(
                docker_image=loaded.environment.docker_image or settings.default_image,
                cpus=loaded.environment.cpus,
                memory_mb=loaded.environment.memory_mb,
                storage_mb=loaded.environment.storage_mb,
                workdir=loaded.environment.workdir or "/workspace",
                env=dict(loaded.environment.env),
            ),
            roles=loaded.roles,
            execution=loaded.execution,
            stages=[
                TrialStage(
                    name="main",
                    inner_steps=loaded.steps,
                    inner_pools=loaded.pools,
                )
            ],
        )

    executor = WorkflowExecutor(settings=settings)
    manifest = asyncio.run(executor.run(loaded, run_dir=out, verify=verify))

    console.print(
        f"[bold]{manifest.workflow_name}[/bold] finished with status "
        f"[bold {'green' if manifest.status == 'succeeded' else 'red'}]{manifest.status}[/bold] "
        f"(cost: ${manifest.total_cost_usd:.4f})"
    )
    console.print(f"Manifest: {Path(manifest.run_dir) / 'run-manifest.json'}")
    if manifest.status != "succeeded":
        raise typer.Exit(code=1)


@app.command()
def promote(
    run_dir: Path = typer.Argument(..., help="Completed prod run directory with run-manifest.json"),
    out: Path = typer.Option(..., "--out", "-o", help="Destination Harbor eval task directory"),
    verifier: Path | None = typer.Option(
        None, "--verifier", "-v", help="Path to verifier test.sh script"
    ),
    inline_verifier: str | None = typer.Option(
        None, "--inline-verifier", help="Inline bash verifier script"
    ),
    require_artifact: list[str] = typer.Option(
        [], "--require-artifact", help="Container path(s) checked by an auto-generated verifier"
    ),
    json_schema: list[str] = typer.Option(
        [],
        "--json-schema",
        help="Auto-verifier schema check in '<container_path>=<schema.json>' format",
    ),
    stage: str | None = typer.Option(
        None, "--stage", help="Specific stage name to promote (defaults to final agent/swarm stage)"
    ),
    config: Path | None = typer.Option(None, "--config", help="Optional flotilla.toml path"),
) -> None:
    """Promote a completed production run into a reproducible Harbor eval task."""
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
    settings = load_settings(config)
    eval_dir = promote_run_to_eval(
        run_dir=run_dir,
        output_dir=out,
        verifier=v_spec,
        stage_name=stage,
        settings=settings,
    )
    console.print(f"[bold green]Promoted prod run to Harbor eval task:[/bold green] {eval_dir}")


@app.command()
def patterns(
    name: str | None = typer.Argument(
        None,
        help="Optional pattern name to print a ready-to-edit TOML template.",
    ),
) -> None:
    """List built-in swarm & DAG patterns or dump a starter TOML template."""
    if name is not None:
        wf = sample_workflow_for_pattern(name)
        typer.echo(wf.model_dump_toml())
        return

    table = Table(title="Built-in Flotilla Swarm & DAG Patterns")
    table.add_column("Pattern", style="cyan bold")
    table.add_column("Kind", style="magenta")
    table.add_column("Description")
    for info in PATTERN_CATALOG.values():
        table.add_row(info.name, info.kind, info.summary)
    console.print(table)
    console.print("Run `flotilla patterns <name>` to emit a starter workflow.toml.")


if __name__ == "__main__":
    app()
