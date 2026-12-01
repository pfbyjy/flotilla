"""CLI smoke tests for `flotilla patterns`, `validate`, `compile`, and `inspect`."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from flotilla.cli import app
from flotilla.models import RunManifest

runner = CliRunner()
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_cli_patterns_list_and_template():
    res = runner.invoke(app, ["patterns"])
    assert res.exit_code == 0
    for name in ("fanout", "map-reduce", "pipeline", "swarm", "harbor-task"):
        assert name in res.output

    tmpl = runner.invoke(app, ["patterns", "map-reduce"])
    assert tmpl.exit_code == 0
    assert "jobs:" in tmpl.output
    assert "reduce:" in tmpl.output

    tmpl_toml = runner.invoke(app, ["patterns", "map-reduce", "--format", "toml"])
    assert tmpl_toml.exit_code == 0
    assert "[jobs.map]" in tmpl_toml.output


def test_cli_validate_workflow_dag_and_standard_harbor_task(tmp_path: Path):
    # Standard Harbor task directory
    task_dir = tmp_path / "plain-harbor-task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n[environment]\ndocker_image = "python:3.12-slim"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Solve it.\n", encoding="utf-8")

    for target in [
        str(EXAMPLES_DIR / "workflow.yml"),
        str(EXAMPLES_DIR / "prompts_dag.toml"),
        str(task_dir),
    ]:
        res = runner.invoke(app, ["validate", target])
        assert res.exit_code == 0, f"Failed validating {target}: {res.output}"


def test_cli_compile_and_inspect(tmp_path: Path):
    out = tmp_path / "compiled_dag"
    res = runner.invoke(
        app,
        ["compile", str(EXAMPLES_DIR / "prompts_dag.toml"), "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    assert (out / "task.toml").is_file()

    run_dir = tmp_path / "fake_run"
    run_dir.mkdir()
    RunManifest(run_id="test-01", name="demo", run_dir=str(run_dir)).save(
        run_dir / "run-manifest.json"
    )
    insp = runner.invoke(app, ["inspect", str(run_dir)])
    assert insp.exit_code == 0, insp.output
    assert "test-01" in insp.output
