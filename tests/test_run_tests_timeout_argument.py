"""A bad run_tests timeout_seconds is refused with a plain reason, never raised or called a timeout."""

import pytest

from agent_gateway.agent.tools import _TEST_ENVIRONMENT_ALLOWLIST, WorkspaceTools, _test_environment


@pytest.fixture()
def tools(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    return WorkspaceTools(workspace, tmp_path / "stage")


@pytest.mark.parametrize("bad", ["fast", None, [30], {"s": 1}, "nan", float("nan"), 0, -5, "0", "-1.5"])
def test_unusable_timeout_is_refused_not_raised(tools, bad):
    result = tools.call("run_tests", {"timeout_seconds": bad}, 120.0)
    assert result.outcome == "refused"
    assert result.ok is False
    assert "timeout_seconds" in result.reason
    assert "timed out" not in result.output


def test_usable_timeouts_still_run_the_tests(tools):
    for good in (30, 30.5, "30"):
        result = tools.call("run_tests", {"timeout_seconds": good}, 120.0)
        assert result.outcome == "ok", good
        assert result.tests_passed is True


def test_omitted_timeout_uses_the_default(tools):
    result = tools.call("run_tests", {}, 120.0)
    assert result.outcome == "ok"
    assert result.tests_passed is True


def test_run_tests_does_not_pass_secrets_to_staged_code(tools, monkeypatch):
    monkeypatch.setenv("AGENT_GATEWAY_OPENAI_API_KEY", "secret")
    monkeypatch.setenv("UNRELATED_TOKEN", "unrelated")
    (tools.staging / "test_environment.py").write_text(
        "import os\n\n"
        "def test_environment_is_filtered():\n"
        "    assert 'AGENT_GATEWAY_OPENAI_API_KEY' not in os.environ\n"
        "    assert 'UNRELATED_TOKEN' not in os.environ\n",
        encoding="utf-8",
    )

    result = tools.run_tests()

    assert result.tests_passed is True


def test_run_tests_still_passes_an_ordinary_suite(tools):
    result = tools.run_tests()

    assert result.tests_passed is True


def test_test_environment_uses_only_the_allowlist(monkeypatch):
    monkeypatch.setenv("PATH", "path")
    monkeypatch.setenv("AGENT_GATEWAY_OPENAI_API_KEY", "secret")
    monkeypatch.setenv("UNRELATED_TOKEN", "unrelated")

    environment = _test_environment()

    assert {name.upper() for name in environment} <= {
        name.upper() for name in _TEST_ENVIRONMENT_ALLOWLIST
    }
