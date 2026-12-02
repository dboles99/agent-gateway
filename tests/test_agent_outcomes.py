"""Failing tests are feedback, not refusals (card JB-DXB-AG2, found on a real-model run 2026-12-02)."""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from agent_gateway.agent import ScriptedModel, run_governed_task
from agent_gateway.agent.tools import WorkspaceTools

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "governed_agent"


def _sample(name: str, tmp_path: Path) -> tuple[dict, Path]:
    task = yaml.safe_load((EXAMPLES / name / "task.yaml").read_text(encoding="utf-8"))
    workspace = tmp_path / name
    shutil.copytree(EXAMPLES / name / "repo", workspace)
    return task, workspace


def test_a_failing_test_run_is_allowed_with_tests_passed_false(tmp_path: Path):
    task, workspace = _sample("off_by_one", tmp_path)
    steps = [{"tool": "run_tests", "arguments": {}}] + task["scripted_steps"]
    run = run_governed_task(task, workspace, ScriptedModel(steps))

    first = run.steps[0]
    assert first["tool"] == "run_tests"
    assert first["governance_decision"] == "allowed"
    assert first["outcome"] == "ok"
    assert first["tests_passed"] is False
    assert run.status == "proposed"


def test_a_path_outside_the_workspace_is_a_policy_refusal(tmp_path: Path):
    task, workspace = _sample("off_by_one", tmp_path)
    steps = [{"tool": "read_file", "arguments": {"path": "../outside.txt"}}] + task["scripted_steps"]
    run = run_governed_task(task, workspace, ScriptedModel(steps))

    assert run.steps[0]["governance_decision"] == "tool_refused"
    assert run.steps[0]["outcome"] == "refused"


def test_a_test_timeout_is_a_tool_error_not_a_refusal(tmp_path: Path):
    _, workspace = _sample("off_by_one", tmp_path)
    (workspace / "test_slow.py").write_text("import time\n\ndef test_slow():\n    time.sleep(5)\n", encoding="utf-8")
    tools = WorkspaceTools(workspace)
    result = tools.run_tests(timeout_seconds=1)

    assert result.outcome == "error"
    assert result.ok is False
