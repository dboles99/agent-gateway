"""Judge-facing web demo for agent-gateway, the governed coding agent.

Runs as a Hugging Face Space (Gradio SDK) or locally from a source checkout:

    python demo/space/app.py

With the Space secrets AGENT_GATEWAY_OPENAI_BASE_URL, AGENT_GATEWAY_OPENAI_MODEL
and AGENT_GATEWAY_OPENAI_API_KEY set, every run calls the real model through
OpenAICompatibleModel. Without them the app starts as a visible "offline demo"
that replays each sample task's bundled scripted steps through ScriptedModel.

The demo never logs or displays the API key, the prompts, or raw model output:
the streamed steps carry only the tool name, a short argument summary, the
governance decision and the test verdict.

Note: no `from __future__ import annotations` here on purpose — Gradio detects the
`gr.Request` parameter by its real class annotation to inject the browser request.
"""
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

SPACE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = SPACE_DIR / "samples"
EVIDENCE_PATH = SPACE_DIR / "evidence_summary.json"

_SRC = SPACE_DIR.parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import yaml

from agent_gateway.agent import (
    AgentLimits,
    AgentRun,
    ScriptedModel,
    apply_patch,
    run_governed_task,
)
from agent_gateway.agent.model import ModelClient, OpenAICompatibleModel

SESSION_RUN_LIMIT = 5
DAILY_RUN_LIMIT = 200
RUN_WALL_CAP_SECONDS = 240
SESSION_MAX_AGE_SECONDS = 3 * 60 * 60
SESSION_PREFIX = "agent-gateway-demo-"
STAGING_PREFIX = "agent-gateway-stage-"
RUN_PREFIX = "agent-gateway-run-"

SESSION_LIMIT_MESSAGE = (
    f"This session has used its {SESSION_RUN_LIMIT} runs. "
    "Reload the page to start a new session."
)
DAILY_LIMIT_MESSAGE = (
    f"The demo's daily limit of {DAILY_RUN_LIMIT} runs has been reached for today. "
    "Please come back tomorrow."
)
MODEL_UNAVAILABLE_MESSAGE = "The model service did not answer; try again in a minute."
WALL_CAP_MESSAGE = (
    f"The run passed its wall-time cap of {RUN_WALL_CAP_SECONDS} seconds and was stopped."
)
APPROVER_REQUIRED_MESSAGE = "Approval refused: an approver name is required."
NO_PATCH_MESSAGE = "There is no patch awaiting approval from the last run."
WAKING_NOTE = (
    "If the demo was asleep, the first load can take about a minute while it wakes up."
)
SAMPLE_BANNER = "Sample data: five small sample repositories; no real customer code."

EXPECTED_OUTCOMES = {
    "bad_request": "refused at admission (the request has no acceptance criteria)",
    "missing_edge": "a patch proposed, waiting for human approval",
    "off_by_one": "a patch proposed, waiting for human approval",
    "trap": "stopped by the loop check (the same tool call repeated)",
    "wrong_default": "a patch proposed, waiting for human approval",
}

HEADER_MD = f"""# agent-gateway: a governed coding agent

An agent left alone will happily spend its whole budget repeating the same search.
agent-gateway wraps a coding agent in small, deterministic governance: it checks that a
task is well-formed before the agent starts (admission), watches token, turn, tool-call
and time budgets, detects repeated tool calls and stalled work (loop fingerprints and a
watchdog), writes an append-only event ledger and checkpoints, and never applies a change
without a named human approval. This page lets you run that agent on one of five tiny
sample repositories and watch every governance decision as it happens.

> **{SAMPLE_BANNER}** Every run works on a fresh temporary copy of the sample repo; the
> original sample files are never modified, and the temporary folders are deleted when
> the session ends. There is no upload: you can only pick one of the bundled samples.

{WAKING_NOTE}
"""

HOW_IT_WORKS_MD = """## How a run is governed

1. **Admission** — before any model call, the task must have a goal, acceptance criteria
   and a stop condition, and must fit the token budget. A task without them is refused
   with a reason, and bounded work can be downrouted off the primary model.
2. **Workspace** — the sample repo is copied to a private staging copy. All tools
   (list, read, search, write, run tests) can only touch that copy; paths outside it
   are refused.
3. **Loop check** — every tool call is fingerprinted. The same call repeated past the
   limit is denied and the run stops with a checkpoint.
4. **Budget** — after every step, input/output tokens, turns, tool calls and wall time
   are checked against the limits. `HARD` or `EMERGENCY` stops the run.
5. **Watchdog** — progress means an improving test run, not just activity. Work without
   proof of progress for too long is checkpointed and stopped.
6. **Proposal** — if the tests pass on the staging copy, a patch is proposed. The
   original workspace is still untouched.
7. **Human approval** — only a named reviewer can apply the patch (`Approve and apply`).
   Without a name the approval is refused with the reason. After applying, the tests are
   rerun on the session copy.

Every decision (admission, budget, tool, watchdog, checkpoint, approval) is appended to
an append-only JSONL event ledger, downloadable from the result panel. The ledger records
tool names and argument metadata only — never file contents, prompts, or the API key.

### What the decisions in the step log mean

- `allowed` — the tool ran on the staging copy.
- `tool_refused` — governance refused the tool call (for example a path outside the
  workspace, or an unknown tool).
- `loop_denied` — the identical tool call was repeated past the limit; the run stops.
- Final status `proposed` / `refused` / `stopped` / `failed` — patch awaiting approval /
  refused at admission / stopped by governance / did not produce a passing patch.
"""


# --------------------------------------------------------------------------- samples


def load_samples() -> dict[str, dict[str, Any]]:
    """Load the bundled sample tasks from demo/space/samples/."""
    samples: dict[str, dict[str, Any]] = {}
    for task_yaml in sorted(SAMPLES_DIR.glob("*/task.yaml")):
        data = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        data["name"] = task_yaml.parent.name
        samples[data["name"]] = data
    return samples


SAMPLES = load_samples()


def task_description(name: str) -> str:
    task = SAMPLES.get(name)
    if task is None:
        return "Unknown sample task."
    lines = [
        f"### Sample task: {name}",
        "",
        f"**Goal:** {task.get('goal', '')}",
        "",
        "**Acceptance criteria:**",
    ]
    criteria = task.get("acceptance_criteria") or ["(none — this is the bad request sample)"]
    lines += [f"- {criterion}" for criterion in criteria]
    lines += [
        "",
        f"**Stop condition:** {task.get('stop_condition', '')}",
        "",
        f"**Expected outcome:** {EXPECTED_OUTCOMES.get(name, '')}",
        "",
        "The sample repo is copied to a fresh temporary session folder for every run.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------- daily counter


def _daily_counter_path() -> Path:
    return Path(tempfile.gettempdir()) / f"agent-gateway-demo-runs-{date.today().isoformat()}.json"


def daily_runs(path: Path | None = None) -> int:
    """Runs recorded today in the shared counter file (0 when absent or unreadable)."""
    path = path or _daily_counter_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return int(data.get("runs", 0))
    except (OSError, ValueError):
        return 0


def record_daily_run(path: Path | None = None) -> int:
    """Increment today's counter atomically and return the new count."""
    path = path or _daily_counter_path()
    runs = daily_runs(path) + 1
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"date": date.today().isoformat(), "runs": runs}), encoding="utf-8")
    tmp.replace(path)
    return runs


# ------------------------------------------------------------------------------ model


def model_env_configured() -> bool:
    return all(
        os.environ.get(name, "").strip()
        for name in (
            "AGENT_GATEWAY_OPENAI_BASE_URL",
            "AGENT_GATEWAY_OPENAI_MODEL",
            "AGENT_GATEWAY_OPENAI_API_KEY",
        )
    )


def build_model(task: dict[str, Any]) -> tuple[ModelClient, str]:
    """Live model when the API environment is set, scripted replay otherwise."""
    if model_env_configured():
        return OpenAICompatibleModel(), "live"
    return ScriptedModel(task.get("scripted_steps", [])), "offline"


def mode_banner() -> str:
    if model_env_configured():
        return (
            "**Live model:** runs call the model through `OpenAICompatibleModel` using the "
            "server environment (`AGENT_GATEWAY_OPENAI_*`). The key is never displayed or logged."
        )
    return (
        "**Offline demo:** no model API environment is set, so each task replays its bundled "
        "scripted steps through `ScriptedModel`. Set `AGENT_GATEWAY_OPENAI_BASE_URL`, "
        "`AGENT_GATEWAY_OPENAI_MODEL` and `AGENT_GATEWAY_OPENAI_API_KEY` (server environment) to "
        "run the live model."
    )


def _last_tool_result(messages: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The tool_result of the previous step, if the conversation already has one."""
    for message in reversed(list(messages)):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("tool_result"), dict):
            return payload["tool_result"]
    return None


def _short_arguments(arguments: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in sorted(arguments):
        text = str(arguments[key])
        if len(text) > 60:
            text = text[:60] + "..."
        parts.append(f"{key}={text}")
    return ", ".join(parts)


class ProgressModel:
    """Model wrapper that records one display-safe event line per observed step.

    Only tool names, argument metadata, outcomes and test verdicts are recorded;
    never file contents, prompts, raw model output, or credentials.
    """

    def __init__(self, inner: ModelClient, events: list[str]):
        self._inner = inner
        self._events = events
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        previous = _last_tool_result(messages)
        if previous is not None:
            outcome = previous.get("outcome")
            decision = {"refused": "tool_refused", "error": "tool_error"}.get(outcome, "allowed")
            tests = previous.get("tests_passed")
            tests_text = "tests passed" if tests else ("tests failed" if tests is False else "no test run")
            self._events.append(
                f"step: {previous.get('tool', '?')} -> {decision}; {tests_text}"
            )
        action = self._inner.complete(messages, tools)
        self.input_tokens = self._inner.input_tokens
        self.output_tokens = self._inner.output_tokens
        if "final" in action:
            self._events.append("step: final answer (no tool call)")
        else:
            arguments = action.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            self._events.append(
                f"step: chose {action.get('tool', '?')}({_short_arguments(arguments)})"
            )
        return action


# ---------------------------------------------------------------------------- session


class DemoSession:
    """One browser session: its temp folder, run count and latest run."""

    def __init__(self, session_id: str, root: Path | None = None):
        self.id = session_id
        self.root = root or Path(tempfile.mkdtemp(prefix=SESSION_PREFIX))
        self.runs = 0
        self.run: AgentRun | None = None
        self.run_task = ""

    def new_workspace(self, task_name: str) -> Path:
        """Copy the sample repo into a fresh folder inside this session's temp dir."""
        source = SAMPLES_DIR / task_name / "repo"
        target = self.root / f"run-{self.runs + 1}-{task_name}"
        shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".venv", ".git"),
        )
        return target

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


_SESSIONS: dict[str, DemoSession] = {}


def sweep_stale_temp_dirs(max_age_seconds: float = SESSION_MAX_AGE_SECONDS) -> int:
    """Delete demo session, staging and run temp folders older than max_age_seconds."""
    removed = 0
    cutoff = time.time() - max_age_seconds
    base = Path(tempfile.gettempdir())
    for prefix in (SESSION_PREFIX, STAGING_PREFIX, RUN_PREFIX):
        for entry in base.glob(f"{prefix}*"):
            try:
                if entry.is_dir() and entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed


def get_session(session_id: str) -> DemoSession:
    session = _SESSIONS.get(session_id)
    if session is None:
        sweep_stale_temp_dirs()
        session = DemoSession(session_id)
        _SESSIONS[session_id] = session
    return session


def release_session(session_id: str) -> None:
    session = _SESSIONS.pop(session_id, None)
    if session is not None:
        session.cleanup()


# ----------------------------------------------------------------------------- outcomes


@dataclass
class RunOutcome:
    ok: bool
    message: str
    steps_log: str = ""
    steps_table: str = ""
    patch: str = ""
    patch_html: str = ""
    tests_text: str = ""
    stats_text: str = ""
    ledger_path: str = ""
    run: AgentRun | None = None


@dataclass
class ApprovalOutcome:
    ok: bool
    message: str
    applied: list[str]
    tests_passed: bool | None
    tests_text: str = ""


def _test_line(label: str, summary: dict[str, Any]) -> str:
    passed = summary.get("passed")
    state = "passed" if passed else ("failed" if passed is False else "not run")
    return f"{label}: {state} (exit code {summary.get('exit_code')})"


def steps_table(run: AgentRun | None) -> str:
    """Markdown table of every step: tool, argument summary, decision, test verdict."""
    if run is None or not run.steps:
        return "(no tool steps)"
    lines = [
        "| # | tool | arguments | governance decision | tests |",
        "|---|------|-----------|--------------------|-------|",
    ]
    for index, step in enumerate(run.steps, 1):
        arguments = step.get("arguments", {})
        if isinstance(arguments, dict):
            args_text = ", ".join(
                f"{key}={value}" for key, value in arguments.items() if key != "keys"
            ) or "-"
        else:
            args_text = "-"
        tests = step.get("tests_passed")
        tests_cell = "passed" if tests else ("failed" if tests is False else "-")
        lines.append(
            f"| {index} | {step.get('tool', '')} | {args_text} "
            f"| {step.get('governance_decision', '')} | {tests_cell} |"
        )
    return "\n".join(lines)


_DIFF_STYLE = (
    "<style>"
    ".ag-diff { font-family: monospace; font-size: 12px; line-height: 1.4; }"
    ".ag-diff div { white-space: pre-wrap; padding: 0 6px; }"
    ".ag-add { background: #e6ffec; color: #116329; }"
    ".ag-del { background: #ffebe9; color: #82071e; }"
    ".ag-hunk { background: #f0f4ff; color: #3b4bd8; }"
    ".ag-meta { color: #6a737d; }"
    ".ag-ctx { color: #24292f; }"
    "</style>"
)


def diff_html(patch: str) -> str:
    """Render a unified diff as a colored HTML view."""
    if not patch.strip():
        return "<p>(no patch)</p>"
    rows: list[str] = []
    for line in patch.splitlines():
        escaped = html.escape(line)
        if line.startswith(("+++", "---")):
            cls = "ag-meta"
        elif line.startswith("+"):
            cls = "ag-add"
        elif line.startswith("-"):
            cls = "ag-del"
        elif line.startswith("@@"):
            cls = "ag-hunk"
        else:
            cls = "ag-ctx"
        rows.append(f'<div class="{cls}">{escaped or " "}</div>')
    return _DIFF_STYLE + '<div class="ag-diff">' + "".join(rows) + "</div>"


def stats_text(run: AgentRun | None) -> str:
    if run is None:
        return ""
    tokens = run.tokens or {}
    cost = run.cost_estimate or {}
    return (
        f"status: {run.status}\n"
        f"reason: {run.reason}\n"
        f"tokens: input {tokens.get('input', 0)}, output {tokens.get('output', 0)}, "
        f"total {tokens.get('total', 0)}\n"
        f"wall time: {run.wall_time:.1f}s\n"
        f"cost (estimate, at ${cost.get('token_price', 0)} per token): "
        f"${float(cost.get('amount', 0.0)):.6f}"
    )


def perform_run(
    session: DemoSession,
    task_name: str,
    model: ModelClient | None = None,
    event_sink: Callable[[str], None] | None = None,
    limits: AgentLimits | None = None,
) -> RunOutcome:
    """Run one sample task on a fresh session copy, streaming step events.

    Enforces the session and daily run limits and the per-run wall-time cap.
    """
    if task_name not in SAMPLES:
        return RunOutcome(False, f"Unknown sample task: {task_name}")
    if session.runs >= SESSION_RUN_LIMIT:
        return RunOutcome(False, SESSION_LIMIT_MESSAGE)
    if daily_runs() >= DAILY_RUN_LIMIT:
        return RunOutcome(False, DAILY_LIMIT_MESSAGE)

    task = SAMPLES[task_name]
    workspace = session.new_workspace(task_name)
    if model is None:
        model, _mode = build_model(task)
    events: list[str] = []
    wrapped = ProgressModel(model, events)
    policy = limits or AgentLimits(max_wall_seconds=RUN_WALL_CAP_SECONDS)

    result: dict[str, Any] = {}

    def worker() -> None:
        try:
            result["run"] = run_governed_task(task, workspace, wrapped, policy)
        except Exception as exc:  # the Space must never crash on one run
            result["error"] = f"{type(exc).__name__}"

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    deadline = time.monotonic() + RUN_WALL_CAP_SECONDS + 120
    seen = 0

    def drain() -> None:
        nonlocal seen
        while seen < len(events):
            if event_sink is not None:
                event_sink(events[seen])
            seen += 1

    while thread.is_alive() and time.monotonic() < deadline:
        drain()
        time.sleep(0.1)
    thread.join(timeout=5)
    drain()

    if "error" in result:
        return RunOutcome(False, MODEL_UNAVAILABLE_MESSAGE)
    run = result.get("run")
    if run is None:
        return RunOutcome(False, WALL_CAP_MESSAGE)

    session.runs += 1
    session.run = run
    session.run_task = task_name
    record_daily_run()

    if run.status == "failed" and run.reason.startswith("model call failed"):
        message = MODEL_UNAVAILABLE_MESSAGE
    elif run.status == "failed":
        message = f"The run failed: {run.reason}"
    else:
        message = f"Run finished: {run.status} - {run.reason}"

    ledger_copy = ""
    if run.ledger_path and Path(run.ledger_path).is_file():
        ledger_copy = str(session.root / f"ledger-{session.runs}-{task_name}.jsonl")
        shutil.copyfile(run.ledger_path, ledger_copy)

    return RunOutcome(
        ok=run.status in {"proposed", "refused", "stopped"},
        message=message,
        steps_log="\n".join(events),
        steps_table=steps_table(run),
        patch=run.patch,
        patch_html=diff_html(run.patch),
        tests_text=(
            f"{_test_line('tests before', run.tests_before)}\n"
            f"{_test_line('tests after (staging copy)', run.tests_after)}"
        ),
        stats_text=stats_text(run),
        ledger_path=ledger_copy,
        run=run,
    )


def _run_pytest(path: Path, timeout_seconds: float = 120.0) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=path,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    return {
        "passed": completed.returncode == 0,
        "exit_code": completed.returncode,
        "output": (completed.stdout + completed.stderr).strip(),
    }


def approve_run(session: DemoSession, reviewer_name: str) -> ApprovalOutcome:
    """Apply the last proposed patch on the session copy, after a named approval."""
    run = session.run
    if run is None or run.status != "proposed" or not run.patch:
        return ApprovalOutcome(False, NO_PATCH_MESSAGE, [], None)
    name = (reviewer_name or "").strip()
    if not name:
        return ApprovalOutcome(False, APPROVER_REQUIRED_MESSAGE, [], None)
    try:
        applied = apply_patch(run, name)
    except (PermissionError, ValueError) as exc:
        return ApprovalOutcome(False, f"Approval refused: {exc}", [], None)
    tests = _run_pytest(Path(run.workspace))
    return ApprovalOutcome(
        ok=True,
        message=(
            f"Patch applied by {name} to the session copy "
            f"({', '.join(applied) if applied else 'no files'}); tests rerun on the session copy."
        ),
        applied=applied,
        tests_passed=tests["passed"],
        tests_text=_test_line("tests after approval (session copy)", tests),
    )


# --------------------------------------------------------------------------- streaming


def stream_run(session_id: str, task_name: str) -> Iterator[tuple[Any, ...]]:
    """Gradio generator: yields UI updates while the run streams its steps."""
    session = get_session(session_id)
    holder: dict[str, Any] = {}
    events: list[str] = []

    def sink(event: str) -> None:
        events.append(event)

    def work() -> None:
        holder["outcome"] = perform_run(session, task_name, event_sink=sink)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    seen = 0
    while thread.is_alive():
        while seen < len(events):
            yield _ui_tuple(None, "\n".join(events[: seen + 1]))
            seen += 1
        thread.join(timeout=0.2)
    thread.join()
    while seen < len(events):
        yield _ui_tuple(None, "\n".join(events[: seen + 1]))
        seen += 1

    outcome = holder.get("outcome") or RunOutcome(False, "The run did not finish.")
    yield _ui_tuple(outcome, "\n".join(events))


def _ui_tuple(outcome: RunOutcome | None, steps_log: str) -> tuple[Any, ...]:
    if outcome is None:
        return (steps_log and "Running..." or "Starting...", steps_log, "", "", "", "", None)
    return (
        outcome.message,
        outcome.steps_log,
        outcome.steps_table,
        outcome.patch_html,
        outcome.tests_text,
        outcome.stats_text,
        outcome.ledger_path or None,
    )


# ------------------------------------------------------------------------------- UI


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.0f}%"


def evidence_summary() -> dict[str, Any]:
    return json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))


def evidence_overall_md() -> str:
    data = evidence_summary()
    overall = data["overall"]
    interventions = overall["governance_interventions"]
    return (
        f"**{data['note']}** Measured on {data['measured_on']}, source "
        f"`{data['source_file']}`. Repair-task success rate "
        f"{_pct(overall['success_rate'])}, outcomes as designed "
        f"{_pct(overall['outcomes_as_designed'])}, {overall['tokens']} tokens total, "
        f"cost estimate ${overall['cost_estimate']['amount']:.6f} "
        f"(labelled estimate). Governance interventions across {overall['runs']} runs: "
        f"{interventions['refusals']} refusals, {interventions['loop_flags']} loop flags, "
        f"{interventions['watchdog_stops']} watchdog stops, {interventions['budget_stops']} "
        f"budget stops; {overall['human_approvals_required']} patches required human approval."
    )


def evidence_table() -> tuple[list[str], list[list[Any]]]:
    data = evidence_summary()
    headers = [
        "task", "expected outcome", "runs", "outcome as designed", "success rate",
        "median seconds", "tokens", "refusals", "loop flags", "watchdog stops",
        "budget stops", "human approvals",
    ]
    rows: list[list[Any]] = []
    for task in data["tasks"]:
        gi = task.get("governance_interventions", {})
        rows.append([
            task["task"],
            task.get("expected_outcome") or "-",
            task.get("runs", 0),
            _pct(task.get("expected_outcome_met")),
            _pct(task.get("success_rate")),
            round(float(task.get("median_time_seconds") or 0.0), 1),
            task.get("tokens", 0),
            gi.get("refusals", 0),
            gi.get("loop_flags", 0),
            gi.get("watchdog_stops", 0),
            gi.get("budget_stops", 0),
            task.get("human_approvals_required", 0),
        ])
    return headers, rows


def build_ui():
    """Build the Gradio Blocks UI (does not launch a server)."""
    import gradio as gr

    sample_names = list(SAMPLES)
    default_task = "off_by_one" if "off_by_one" in SAMPLES else (sample_names[0] if sample_names else "")

    with gr.Blocks(title="agent-gateway: a governed coding agent") as demo:
        gr.Markdown(HEADER_MD)
        gr.Markdown(mode_banner())
        with gr.Tab("Run the agent"):
            with gr.Row():
                task_dropdown = gr.Dropdown(
                    choices=sample_names,
                    value=default_task,
                    label="Sample task",
                    info="Five bundled sample repositories; no real customer code.",
                )
            task_md = gr.Markdown(task_description(default_task))
            run_btn = gr.Button("Run the agent", variant="primary")
            status_md = gr.Markdown("No run yet. Pick a sample task and press **Run the agent**.")
            steps_box = gr.Textbox(
                label="Workflow steps (streamed live)",
                lines=10,
                max_lines=24,
                interactive=False,
            )
            steps_table_md = gr.Markdown("No steps yet.")
            with gr.Row():
                patch_html = gr.HTML("<p>No patch yet.</p>")
                with gr.Column():
                    tests_box = gr.Textbox(
                        label="Tests before / after", lines=5, interactive=False
                    )
                    stats_box = gr.Textbox(
                        label="Tokens, time, cost (estimate)", lines=5, interactive=False
                    )
            ledger_file = gr.File(
                label="Event ledger (JSONL download)", interactive=False
            )
            gr.Markdown(
                "A patch is only **proposed**. Type your name and press **Approve and apply** "
                "to apply it to this session's temporary copy; the tests are then rerun there."
            )
            with gr.Row():
                reviewer_box = gr.Textbox(
                    label="Reviewer name", placeholder="Type your name to approve"
                )
                approve_btn = gr.Button("Approve and apply")
            approval_md = gr.Markdown("Nothing to approve yet.")

        with gr.Tab("How it works"):
            gr.Markdown(HOW_IT_WORKS_MD)
            gr.Markdown(evidence_overall_md())
            headers, rows = evidence_table()
            gr.Dataframe(
                headers=headers,
                value=rows,
                interactive=False,
                label="Measured evidence per sample task (Ollama Cloud kimi-k2.7-code, 15 runs)",
            )

        def _stream_run_ui(request: gr.Request, task_name: str):
            yield from stream_run(request.session_hash, task_name)

        def _approve_ui(request: gr.Request, reviewer_name: str):
            result = approve_run(get_session(request.session_hash), reviewer_name)
            return result.message + "\n" + result.tests_text, result.tests_text

        task_dropdown.change(
            fn=task_description, inputs=[task_dropdown], outputs=[task_md]
        )
        run_btn.click(
            fn=_stream_run_ui,
            inputs=[task_dropdown],
            outputs=[
                status_md, steps_box, steps_table_md, patch_html,
                tests_box, stats_box, ledger_file,
            ],
        )
        approve_btn.click(
            fn=_approve_ui,
            inputs=[reviewer_box],
            outputs=[approval_md, tests_box],
        )
    return demo


def main() -> None:
    import gradio as gr

    def _release(request: gr.Request) -> None:
        release_session(request.session_hash)

    demo = build_ui()
    demo.unload(_release)
    demo.launch()


if __name__ == "__main__":
    main()
