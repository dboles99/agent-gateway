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


def _expected_outcome(task: dict[str, Any], loop_repeat_limit: int = 2) -> str:
    """The outcome governance is designed to produce for a bundled sample.

    A task without acceptance criteria is refused at admission; a scripted
    step repeated beyond the loop limit is stopped; anything else is a repair
    task expected to propose a patch.
    """
    if not task.get("acceptance_criteria"):
        return "refused"
    counts: dict[str, int] = {}
    for step in task.get("scripted_steps", []):
        if not isinstance(step, dict) or "tool" not in step:
            continue
        key = json.dumps(
            {"tool": step.get("tool"), "arguments": step.get("arguments", {})},
            sort_keys=True,
        )
        counts[key] = counts.get(key, 0) + 1
    if counts and max(counts.values()) > loop_repeat_limit:
        return "stopped"
    return "proposed"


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
    expected_outcomes: list[str] = []
    for task_path in task_files:
        task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
        if not isinstance(task, dict):
            raise ValueError(f"sample task is not an object: {task_path}")
        expected = _expected_outcome(task)
        kind = "repair" if expected == "proposed" else "governance"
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
        expected_outcomes.extend([expected] * len(observed))
        times = [run.wall_time for run in observed]
        successes = sum(run.status == "proposed" for run in observed)
        as_designed = sum(run.status == expected for run in observed)
        task_rows.append(
            {
                "task": task_path.parent.name,
                "kind": kind,
                "expected_outcome": expected,
                "runs": runs,
                "success_rate": successes / runs if kind == "repair" else None,
                "expected_outcome_met": as_designed / runs if kind == "governance" else None,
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
                    if run.status != expected
                ],
            }
        )

    repair_runs = [
        (run, expected)
        for run, expected in zip(all_runs, expected_outcomes)
        if expected == "proposed"
    ]
    repair_successes = sum(run.status == "proposed" for run, _ in repair_runs)
    designed = sum(run.status == expected for run, expected in zip(all_runs, expected_outcomes))
    evidence = {
        "model": model_name,
        "runs_per_task": runs,
        "tasks": task_rows,
        "overall": {
            "runs": len(all_runs),
            "success_rate": repair_successes / len(repair_runs) if repair_runs else 0.0,
            "outcomes_as_designed": designed / len(all_runs) if all_runs else 0.0,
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
                for run, expected in zip(all_runs, expected_outcomes)
                if run.status != expected
            ],
        },
    }
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")
    return evidence
