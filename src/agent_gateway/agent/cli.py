"""Command line for the governed coding agent."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
import yaml

from .evidence import generate_evidence
from .loop import apply_patch, run_governed_task
from .model import OpenAICompatibleModel, ScriptedModel

app = typer.Typer(no_args_is_help=True, help="Run a coding task under governance.")


def _task(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise typer.BadParameter("task file must contain an object")
    return loaded


def _model(name: str, task: dict[str, Any]):
    if name == "scripted":
        return ScriptedModel(task.get("scripted_steps", []))
    if name == "openai":
        return OpenAICompatibleModel()
    raise typer.BadParameter("model must be scripted or openai")


@app.command("run")
def run_command(
    task_file: Path,
    workspace: Path = typer.Option(..., "--workspace"),  # noqa: B008
    model: str = typer.Option("scripted", "--model"),
    approve: str = typer.Option("", "--approve"),
) -> None:
    task = _task(task_file)
    run = run_governed_task(task, workspace, _model(model, task))
    typer.echo(f"status: {run.status}")
    typer.echo(f"reason: {run.reason}")
    for index, step in enumerate(run.steps, 1):
        typer.echo(
            f"{index}. {step['tool']}: {step['governance_decision']} "
            f"{json.dumps(step['arguments'], sort_keys=True)}"
        )
    if run.patch:
        typer.echo(run.patch)
    if approve:
        applied = apply_patch(run, approve)
        typer.echo(f"applied with approval from {approve}: {', '.join(applied)}")
    elif run.requires_human_approval:
        typer.echo("human approval required; no files were applied")
    if run.status not in {"proposed"}:
        raise typer.Exit(code=1)


@app.command("evidence")
def evidence_command(
    model: str = typer.Option("scripted", "--model"),
    runs: int = typer.Option(1, "--runs", min=1),
    output: Path = typer.Option(Path("evidence.json"), "--output"),  # noqa: B008
) -> None:
    evidence = generate_evidence(model, runs, output)
    typer.echo(json.dumps(evidence["overall"], indent=2, sort_keys=True))
    typer.echo(f"wrote {output}")
