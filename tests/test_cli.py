"""CLI smoke tests for `flotilla validate`, `compile`, `patterns`, and `promote`."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from flotilla.cli import app

runner = CliRunner()
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_cli_patterns_list_and_template():
    res = runner.invoke(app, ["patterns"])
    assert res.exit_code == 0
    for name in ("fanout", "map-reduce", "pipeline", "swarm", "loop"):
        assert name in res.output

    tmpl = runner.invoke(app, ["patterns", "swarm"])
    assert tmpl.exit_code == 0
    assert 'kind = "swarm"' in tmpl.output


def test_cli_validate_toml_and_python_specs():
    for target in [
        str(EXAMPLES_DIR / "prompts_dag.toml"),
        str(EXAMPLES_DIR / "pure_swarm.toml"),
        f"{EXAMPLES_DIR / 'map_reduce.py'}:workflow",
        f"{EXAMPLES_DIR / 'loop.py'}:workflow",
    ]:
        res = runner.invoke(app, ["validate", target])
        assert res.exit_code == 0, f"Failed validating {target}: {res.output}"


def test_cli_compile(tmp_path: Path):
    out = tmp_path / "out_map_reduce"
    res = runner.invoke(
        app,
        ["compile", f"{EXAMPLES_DIR / 'map_reduce.py'}:workflow", "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    assert (out / "workflow.toml").is_file()
