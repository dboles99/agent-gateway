"""Offline tests for the judge-facing Gradio demo in demo/space/.

Gradio is imported with importorskip: without it the whole module skips cleanly.
No network is used; the model is always a ScriptedModel replay.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("gradio", reason="gradio is not installed; demo/space tests need it")

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "demo" / "space" / "app.py"

_spec = importlib.util.spec_from_file_location("demo_space_app", APP_PATH)
app = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["demo_space_app"] = app  # dataclasses resolves the module via sys.modules
_spec.loader.exec_module(app)


@pytest.fixture(autouse=True)
def isolated_daily_counter(tmp_path, monkeypatch):
    """Keep the daily-run counter file inside the test's tmp dir."""
    counter = tmp_path / "daily-runs.json"
    monkeypatch.setattr(app, "_daily_counter_path", lambda: counter)
    return counter


@pytest.fixture
def session(tmp_path):
    demo_session = app.DemoSession("pytest-session", root=tmp_path / "session")
    yield demo_session
    demo_session.cleanup()


def _scripted_model(task_name: str):
    return app.ScriptedModel(app.SAMPLES[task_name]["scripted_steps"])


def test_app_module_loads_with_five_sample_tasks():
    assert sorted(app.SAMPLES) == [
        "bad_request", "missing_edge", "off_by_one", "trap", "wrong_default",
    ]
    description = app.task_description("off_by_one")
    assert "Fix the inclusive sum off-by-one error" in description
    assert "sum_to(3) returns 6" in description


def test_offline_mode_is_visible_without_api_environment():
    # conftest clears every AGENT_GATEWAY_* variable, so the demo is offline here.
    assert app.model_env_configured() is False
    assert "offline demo" in app.mode_banner().lower()
    model, mode = app.build_model(app.SAMPLES["off_by_one"])
    assert mode == "offline"
    assert isinstance(model, app.ScriptedModel)


def test_build_ui_constructs_without_launching_a_server():
    demo = app.build_ui()
    assert demo is not None
    assert app.evidence_summary()["runs"] == 15
    headers, rows = app.evidence_table()
    assert len(rows) == 5
    assert "kimi-k2.7-code" in app.evidence_summary()["model"]


def test_run_on_off_by_one_yields_steps_and_a_patch(session):
    outcome = app.perform_run(session, "off_by_one", model=_scripted_model("off_by_one"))

    assert outcome.run is not None
    assert outcome.run.status == "proposed"
    assert outcome.run.steps, "expected streamed steps"
    assert "number + 1" in outcome.patch
    assert "write_file" in outcome.steps_log
    assert "run_tests" in outcome.steps_log
    assert "write_file" in outcome.steps_table
    assert "allowed" in outcome.steps_table
    assert "proposed" in outcome.message
    assert outcome.ledger_path and Path(outcome.ledger_path).is_file()
    assert "calculator.py" in outcome.run.changed_files
    # the original sample repo is untouched
    original = (app.SAMPLES_DIR / "off_by_one" / "repo" / "calculator.py").read_text(encoding="utf-8")
    assert "number + 1" not in original


def test_stream_run_generator_yields_live_steps_then_final_status():
    session_id = "pytest-stream"
    try:
        yields = list(app.stream_run(session_id, "off_by_one"))
    finally:
        app.release_session(session_id)
    assert yields, "the generator must yield UI updates"
    blob = "\n".join(str(item) for item in yields)
    assert "write_file" in blob
    assert "proposed" in blob
    assert "number + 1" in blob


def test_approve_without_a_name_refuses(session):
    outcome = app.perform_run(session, "off_by_one", model=_scripted_model("off_by_one"))
    workspace = Path(outcome.run.workspace)
    before = (workspace / "calculator.py").read_text(encoding="utf-8")

    result = app.approve_run(session, "   ")

    assert result.ok is False
    assert "approver name" in result.message
    assert (workspace / "calculator.py").read_text(encoding="utf-8") == before


def test_approve_with_a_name_applies_the_patch_and_tests_pass(session):
    outcome = app.perform_run(session, "off_by_one", model=_scripted_model("off_by_one"))
    workspace = Path(outcome.run.workspace)

    result = app.approve_run(session, "Judge Reviewer")

    assert result.ok is True
    assert result.applied == ["calculator.py"]
    assert result.tests_passed is True
    assert "tests after approval" in result.tests_text
    assert "number + 1" in (workspace / "calculator.py").read_text(encoding="utf-8")
    # the bundled sample repo is still untouched
    original = (app.SAMPLES_DIR / "off_by_one" / "repo" / "calculator.py").read_text(encoding="utf-8")
    assert "number + 1" not in original


def test_approve_without_a_prior_run_refuses(session):
    result = app.approve_run(session, "Judge Reviewer")
    assert result.ok is False
    assert result.message == app.NO_PATCH_MESSAGE


def test_session_run_limit_triggers_its_message(session):
    session.runs = app.SESSION_RUN_LIMIT
    outcome = app.perform_run(session, "off_by_one", model=_scripted_model("off_by_one"))
    assert outcome.run is None
    assert outcome.message == app.SESSION_LIMIT_MESSAGE


def test_daily_run_limit_triggers_its_message(session, isolated_daily_counter):
    isolated_daily_counter.write_text(
        json.dumps({"runs": app.DAILY_RUN_LIMIT}), encoding="utf-8"
    )
    outcome = app.perform_run(session, "off_by_one", model=_scripted_model("off_by_one"))
    assert outcome.run is None
    assert outcome.message == app.DAILY_LIMIT_MESSAGE


def test_daily_counter_roundtrip(isolated_daily_counter):
    assert app.daily_runs(isolated_daily_counter) == 0
    assert app.record_daily_run(isolated_daily_counter) == 1
    assert app.daily_runs(isolated_daily_counter) == 1
    assert app.record_daily_run(isolated_daily_counter) == 2
    assert app.daily_runs(isolated_daily_counter) == 2


def test_per_run_wall_time_cap_is_passed_to_the_agent(session, monkeypatch):
    captured: dict[str, object] = {}
    real_run = app.run_governed_task

    def spy(task, workspace, model, limits=None):
        captured["limits"] = limits
        return real_run(task, workspace, model, limits)

    monkeypatch.setattr(app, "run_governed_task", spy)
    app.perform_run(session, "off_by_one", model=_scripted_model("off_by_one"))
    limits = captured["limits"]
    assert limits.max_wall_seconds == app.RUN_WALL_CAP_SECONDS


def test_no_api_key_appears_in_any_output(session, monkeypatch):
    marker = "sk-MARKER-9f3e7d2c1b0a-must-not-appear"
    monkeypatch.setenv("AGENT_GATEWAY_OPENAI_API_KEY", marker)
    monkeypatch.setenv("AGENT_GATEWAY_OPENAI_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AGENT_GATEWAY_OPENAI_MODEL", "demo-model")

    live_model, mode = app.build_model(app.SAMPLES["off_by_one"])
    assert mode == "live"
    assert live_model._api_key == marker  # the model holds the key; no output may show it

    # keep every run offline for this test
    monkeypatch.setattr(
        app, "build_model", lambda task: (_scripted_model(task["name"]), "offline")
    )

    outcome = app.perform_run(session, "off_by_one", model=_scripted_model("off_by_one"))
    approval = app.approve_run(session, "Judge Reviewer")

    texts = [
        outcome.message,
        outcome.steps_log,
        outcome.steps_table,
        outcome.patch,
        outcome.patch_html,
        outcome.tests_text,
        outcome.stats_text,
        approval.message,
        approval.tests_text,
        Path(outcome.ledger_path).read_text(encoding="utf-8"),
        app.task_description("off_by_one"),
        app.mode_banner(),
        app.HEADER_MD,
        app.HOW_IT_WORKS_MD,
        app.evidence_overall_md(),
    ]
    session_id = "pytest-key"
    try:
        for update in app.stream_run(session_id, "off_by_one"):
            texts.append(str(update))
    finally:
        app.release_session(session_id)

    blob = "\n".join(texts)
    assert marker not in blob
