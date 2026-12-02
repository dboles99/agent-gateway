from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from agent_gateway.agent import ScriptedModel, apply_patch, run_governed_task
from agent_gateway.agent.tools import WorkspaceTools


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "governed_agent"


def load_sample(name: str, tmp_path: Path) -> tuple[dict, Path]:
    source = EXAMPLES / name
    task = yaml.safe_load((source / "task.yaml").read_text(encoding="utf-8"))
    workspace = tmp_path / name
    shutil.copytree(source / "repo", workspace)
    return task, workspace


def test_admission_refuses_a_request_without_acceptance_criteria(tmp_path: Path):
    task, workspace = load_sample("bad_request", tmp_path)
    run = run_governed_task(task, workspace, ScriptedModel([]))

    assert run.status == "refused"
    assert run.reason == "missing acceptance criteria"


def test_scripted_fix_passes_and_proposes_a_patch(tmp_path: Path):
    task, workspace = load_sample("off_by_one", tmp_path)
    original = (workspace / "calculator.py").read_text(encoding="utf-8")

    run = run_governed_task(task, workspace, ScriptedModel(task["scripted_steps"]))

    assert run.status == "proposed"
    assert run.tests_before["passed"] is False
    assert run.tests_after["passed"] is True
    assert "number + 1" in run.patch
    assert run.requires_human_approval is True
    assert (workspace / "calculator.py").read_text(encoding="utf-8") == original


def test_apply_patch_requires_an_approver(tmp_path: Path):
    task, workspace = load_sample("off_by_one", tmp_path)
    run = run_governed_task(task, workspace, ScriptedModel(task["scripted_steps"]))

    with pytest.raises(PermissionError, match="approver"):
        apply_patch(run, "")


def test_apply_patch_changes_the_original_only_after_approval(tmp_path: Path):
    task, workspace = load_sample("off_by_one", tmp_path)
    run = run_governed_task(task, workspace, ScriptedModel(task["scripted_steps"]))

    applied = apply_patch(run, "Human Reviewer")

    assert applied == ["calculator.py"]
    assert "number + 1" in (workspace / "calculator.py").read_text(encoding="utf-8")
    assert run.requires_human_approval is False


def test_trap_is_stopped_with_a_checkpoint_and_ledger(tmp_path: Path):
    task, workspace = load_sample("trap", tmp_path)
    run = run_governed_task(task, workspace, ScriptedModel(task["scripted_steps"]))

    assert run.status == "stopped"
    assert "loop fingerprint" in run.reason
    assert Path(run.checkpoint_path).is_file()
    events = [json.loads(line) for line in Path(run.ledger_path).read_text().splitlines()]
    assert any(event.get("decision") == "loop_denied" for event in events)
    assert any(event.get("event") == "checkpoint" for event in events)


@pytest.mark.parametrize("method,args", [
    ("read_file", {"path": "../outside.txt"}),
    ("write_file", {"path": "../outside.txt", "content": "no"}),
    ("list_files", {"path": ".."}),
    ("search", {"query": "x", "path": ".."}),
])
def test_tools_refuse_paths_outside_the_workspace(
    tmp_path: Path, method: str, args: dict[str, str]
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tools = WorkspaceTools(workspace)

    result = getattr(tools, method)(**args)

    assert result.ok is False
    assert "outside" in result.reason
    assert not (tmp_path / "outside.txt").exists()


def test_staging_copy_cannot_overlap_the_original_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sentinel = workspace / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="separate"):
        WorkspaceTools(workspace, workspace)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_ledger_does_not_contain_prompt_key_or_file_contents(tmp_path: Path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    prompt_marker = "PROMPT-MUST-NOT-BE-LOGGED"
    key_marker = "KEY-MUST-NOT-BE-LOGGED"
    content_marker = "CONTENT-MUST-NOT-BE-LOGGED"
    monkeypatch.setenv("AGENT_GATEWAY_OPENAI_API_KEY", key_marker)
    task = {
        "goal": prompt_marker,
        "acceptance_criteria": ["a patch is proposed"],
        "stop_condition": "stop after tests",
    }
    model = ScriptedModel(
        [
            {"tool": "write_file", "arguments": {"path": "note.txt", "content": content_marker}},
            {"tool": "run_tests", "arguments": {}},
            {"final": "done"},
        ]
    )

    run = run_governed_task(task, workspace, model)
    ledger = Path(run.ledger_path).read_text(encoding="utf-8")

    assert prompt_marker not in ledger
    assert key_marker not in ledger
    assert content_marker not in ledger
