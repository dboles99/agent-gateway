"""Repeatable evidence runner for the bundled sample tasks."""
from __future__ import annotations

import json
import math
import shutil
import statistics
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .loop import AgentRun, run_governed_task
from .model import OpenAICompatibleModel, ScriptedModel


def _percentile_90(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)]


def _interventions(run: AgentRun) -> dict[str, int]:
    return {
        "refusals": int(run.status == "refused"),
        "loop_flags": int("loop fingerprint" in run.reason),
        "watchdog_stops": int("watchdog" in run.reason),
        "budget_stops": int("budget stop" in run.reason),
    }


def generate_evidence(
    model_name: str = "scripted",
    runs: int = 1,
    output: str | Path = "evidence.json",
    examples_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run every bundled sample and write aggregate, deterministic evidence."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if model_name not in {"scripted", "openai"}:
        raise ValueError("model must be scripted or openai")
    root = (
        Path(examples_dir)
        if examples_dir is not None
        else Path(__file__).resolve().parents[3] / "examples" / "governed_agent"
    )
    task_files = sorted(root.glob("*/task.yaml"))
    if not task_files:
        raise ValueError(f"no sample tasks found under {root}")

    task_rows: list[dict[str, Any]] = []
    all_runs: list[AgentRun] = []
    for task_path in task_files:
        task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
        if not isinstance(task, dict):
            raise ValueError(f"sample task is not an object: {task_path}")
        observed: list[AgentRun] = []
        for _ in range(runs):
            temp_root = Path(tempfile.mkdtemp(prefix="agent-evidence-"))
            workspace = temp_root / "workspace"
            shutil.copytree(task_path.parent / "repo", workspace)
            model = (
                ScriptedModel(task.get("scripted_steps", []))
                if model_name == "scripted"
                else OpenAICompatibleModel()
            )
            observed.append(run_governed_task(task, workspace, model))
        all_runs.extend(observed)
        times = [run.wall_time for run in observed]
        successes = sum(run.status == "proposed" for run in observed)
        task_rows.append(
            {
                "task": task_path.parent.name,
                "runs": runs,
                "success_rate": successes / runs,
                "median_time_seconds": statistics.median(times),
                "p90_time_seconds": _percentile_90(times),
                "tokens": sum(run.tokens.get("total", 0) for run in observed),
                "cost_estimate": {
                    "label": "estimate",
                    "amount": sum(float(run.cost_estimate.get("amount", 0.0)) for run in observed),
                },
                "governance_interventions": {
                    key: sum(_interventions(run)[key] for run in observed)
                    for key in ("refusals", "loop_flags", "watchdog_stops", "budget_stops")
                },
                "human_approvals_required": sum(run.requires_human_approval for run in observed),
                "failures": [
                    {"status": run.status, "reason": run.reason}
                    for run in observed
                    if run.status != "proposed"
                ],
            }
        )

    proposed = sum(run.status == "proposed" for run in all_runs)
    evidence = {
        "model": model_name,
        "runs_per_task": runs,
        "tasks": task_rows,
        "overall": {
            "runs": len(all_runs),
            "success_rate": proposed / len(all_runs),
            "tokens": sum(run.tokens.get("total", 0) for run in all_runs),
            "cost_estimate": {
                "label": "estimate",
                "amount": sum(float(run.cost_estimate.get("amount", 0.0)) for run in all_runs),
            },
            "governance_interventions": {
                key: sum(_interventions(run)[key] for run in all_runs)
                for key in ("refusals", "loop_flags", "watchdog_stops", "budget_stops")
            },
            "human_approvals_required": sum(run.requires_human_approval for run in all_runs),
            "failures": [
                {"status": run.status, "reason": run.reason}
                for run in all_runs
                if run.status != "proposed"
            ],
        },
    }
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")
    return evidence
