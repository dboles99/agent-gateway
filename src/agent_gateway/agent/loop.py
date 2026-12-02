"""Governed coding-agent loop and human approval gate."""
from __future__ import annotations

import difflib
import json
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml

from ..governance.admission import AdmissionRequest, admit
from ..governance.budget import evaluate_budget
from ..governance.checkpoint import write_checkpoint
from ..governance.ledger import EventLedger
from ..governance.loop_fingerprinter import LoopTracker, fingerprint
from ..governance.models import AdmissionStatus, Budget, ModelRole, Usage
from ..governance.watchdog import WatchdogPolicy, WatchdogState, evaluate_watchdog
from .model import ModelClient
from .tools import TOOL_SCHEMAS, ToolResult, WorkspaceTools


SYSTEM_PROMPT = (
    "You are a coding agent working in a staging copy of one repository. "
    "Workflow: read the failing test and the code, make one change, run the tests, "
    "read the result, repeat; stop when the tests pass. "
    "A failing test run is normal feedback, not a refusal: the tool ran and "
    "tests_passed is false."
)


@dataclass(frozen=True)
class AgentLimits:
    max_input_tokens: int = 20_000
    max_output_tokens: int = 8_000
    max_turns: int = 20
    max_tool_calls: int = 30
    max_wall_seconds: int = 300
    test_timeout_seconds: float = 120.0
    loop_repeat_limit: int = 2
    watchdog_actions: int = 8
    watchdog_tokens: int = 4_000  # output tokens only: input resends the whole conversation each call
    token_price: float = 0.000002


@dataclass
class AgentRun:
    status: Literal["proposed", "refused", "stopped", "failed"]
    reason: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    budget_states: list[dict[str, Any]] = field(default_factory=list)
    watchdog_states: list[dict[str, Any]] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=dict)
    wall_time: float = 0.0
    cost_estimate: dict[str, Any] = field(default_factory=dict)
    patch: str = ""
    tests_before: dict[str, Any] = field(default_factory=dict)
    tests_after: dict[str, Any] = field(default_factory=dict)
    ledger_path: str = ""
    checkpoint_path: str = ""
    requires_human_approval: bool = False
    workspace: str = ""
    staging: str = ""
    changed_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_limits(limits: AgentLimits | dict[str, Any] | None) -> AgentLimits:
    if limits is None:
        return AgentLimits()
    if isinstance(limits, AgentLimits):
        return limits
    return AgentLimits(**limits)


def _load_task(task: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(task, dict):
        return dict(task)
    loaded = yaml.safe_load(Path(task).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("task must contain a YAML object")
    return loaded


def _has_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _admission_request(task: dict[str, Any], limits: AgentLimits) -> AdmissionRequest:
    estimate = task.get("token_estimate", {})
    if not isinstance(estimate, dict):
        estimate = {}
    requested = str(task.get("requested_model", "primary"))
    try:
        role = ModelRole(requested)
    except ValueError:
        role = ModelRole.PRIMARY
    return AdmissionRequest(
        requested_model=role,
        estimated_fresh_tokens=int(estimate.get("fresh_dynamic", 0)),
        estimated_total_tokens=int(estimate.get("total", 0)),
        maximum_fresh_tokens=limits.max_input_tokens,
        maximum_total_tokens=limits.max_input_tokens + limits.max_output_tokens,
        schema_valid=_has_value(task.get("goal") or task.get("objective")),
        has_acceptance_criteria=_has_value(task.get("acceptance_criteria")),
        has_stop_condition=_has_value(task.get("stop_condition")),
        requires_deep_reasoning=bool(task.get("requires_deep_reasoning", False)),
    )


def _test_summary(result: ToolResult) -> dict[str, Any]:
    passed = result.tests_passed if result.tests_passed is not None else result.ok
    return {
        "passed": passed,
        "exit_code": result.exit_code,
        "output": result.output,
        "reason": result.reason,
    }


def _failure_count(result: ToolResult) -> int:
    """Failing-test count parsed from a pytest output tail (0 when all passed)."""
    if result.tests_passed:
        return 0
    counts = [
        int(match)
        for match in re.findall(r"(\d+)\s+(?:failed|error)", result.output)
    ]
    return max(counts) if counts else 1


def _governance_decision(result: ToolResult) -> str:
    if result.outcome == "refused":
        return "tool_refused"
    if result.outcome == "error":
        return "tool_error"
    return "allowed"


def _argument_summary(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Return metadata safe for the ledger and CLI step display."""
    summary: dict[str, Any] = {"keys": sorted(arguments)}
    path = arguments.get("path")
    if isinstance(path, str):
        summary["path"] = path
    if tool == "write_file":
        summary["content_bytes"] = len(str(arguments.get("content", "")).encode("utf-8"))
    return summary


def _text_files(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            result[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
        except (UnicodeError, OSError):
            continue
    return result


def _make_patch(original: Path, staging: Path) -> tuple[str, list[str]]:
    before = _text_files(original)
    after = _text_files(staging)
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
    chunks: list[str] = []
    for path in changed:
        old = before.get(path, "").splitlines(keepends=True)
        new = after.get(path, "").splitlines(keepends=True)
        chunks.extend(
            difflib.unified_diff(
                old,
                new,
                fromfile=f"a/{path}" if path in before else "/dev/null",
                tofile=f"b/{path}" if path in after else "/dev/null",
            )
        )
    return "".join(chunks), changed


def _checkpoint(
    run: AgentRun,
    ledger: EventLedger,
    reason: str,
    usage: Usage,
) -> None:
    payload = {
        "checkpoint_version": "0.1",
        "status": run.status,
        "reason": reason,
        "usage": asdict(usage),
        "completed_steps": len(run.steps),
    }
    write_checkpoint(run.checkpoint_path, payload)
    ledger.append({"event": "checkpoint", "decision": "written", "reason": reason})


def run_governed_task(
    task: dict[str, Any] | str | Path,
    workspace: str | Path,
    model: ModelClient,
    limits: AgentLimits | dict[str, Any] | None = None,
) -> AgentRun:
    """Run one task through admission, governance checks, tools, and proposal."""
    started = time.monotonic()
    policy = _coerce_limits(limits)
    run_dir = Path(tempfile.mkdtemp(prefix="agent-gateway-run-"))
    ledger = EventLedger(run_dir / "events.jsonl")
    run = AgentRun(
        status="failed",
        reason="run did not complete",
        ledger_path=str(ledger.path),
        checkpoint_path=str(run_dir / "checkpoint.json"),
        workspace=str(Path(workspace).resolve()),
    )
    usage = Usage()
    try:
        task_data = _load_task(task)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        run.status = "refused"
        run.reason = f"invalid task: {exc}"
        ledger.append({"event": "admission", "decision": "REQUIRE_REPAIR", "reason": run.reason})
        run.wall_time = time.monotonic() - started
        return run

    admission = admit(_admission_request(task_data, policy))
    ledger.append(
        {
            "event": "admission",
            "decision": admission.status.value,
            "reason": admission.reason,
            "model_role": admission.model.value if admission.model else None,
        }
    )
    if admission.status not in {AdmissionStatus.ALLOW, AdmissionStatus.DOWNROUTE}:
        run.status = "refused"
        run.reason = admission.reason
        run.wall_time = time.monotonic() - started
        run.cost_estimate = {"label": "estimate", "amount": 0.0, "token_price": policy.token_price}
        return run

    try:
        tools = WorkspaceTools(workspace)
    except (ValueError, OSError) as exc:
        run.reason = f"workspace unavailable: {exc}"
        ledger.append({"event": "workspace", "decision": "refused", "reason": run.reason})
        run.wall_time = time.monotonic() - started
        return run
    run.staging = str(tools.staging)

    baseline = tools.run_tests(policy.test_timeout_seconds)
    run.tests_before = _test_summary(baseline)
    ledger.append(
        {
            "event": "tests_before",
            "decision": "passed" if baseline.tests_passed else "failed",
            "exit_code": baseline.exit_code,
        }
    )

    objective = str(task_data.get("goal") or task_data.get("objective"))
    acceptance = task_data.get("acceptance_criteria")
    stop = task_data.get("stop_condition")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {"goal": objective, "acceptance_criteria": acceptance, "stop_condition": stop}
            ),
        }
    ]
    tracker = LoopTracker(limit=policy.loop_repeat_limit)
    watchdog = WatchdogState(last_progress_at=datetime.now(UTC))
    watchdog_policy = WatchdogPolicy(
        intervention_seconds=policy.max_wall_seconds,
        maximum_actions_without_proof=policy.watchdog_actions,
        maximum_tokens_without_proof=policy.watchdog_tokens,
    )
    progress_version = 0
    last_failures: int | None = (
        _failure_count(baseline) if baseline.outcome == "ok" else None
    )
    writes_since_tests = 0

    while True:
        usage.elapsed_seconds = time.monotonic() - started
        budget = evaluate_budget(
            Budget(
                max_fresh_input_tokens=policy.max_input_tokens,
                max_output_tokens=policy.max_output_tokens,
                max_turns=policy.max_turns,
                max_tool_calls=policy.max_tool_calls,
                max_wall_seconds=policy.max_wall_seconds,
            ),
            usage,
        )
        budget_state = {"level": budget.level, "allowed": budget.allowed, "reason": budget.reason}
        run.budget_states.append(budget_state)
        ledger.append({"event": "budget", "decision": budget.level, "reason": budget.reason})
        if budget.level in {"HARD", "EMERGENCY"}:
            run.status = "stopped"
            run.reason = f"budget stop: {budget.level}: {budget.reason}"
            _checkpoint(run, ledger, run.reason, usage)
            break

        previous_input = model.input_tokens
        previous_output = model.output_tokens
        try:
            action = model.complete(messages, TOOL_SCHEMAS)
        except Exception as exc:
            run.status = "failed"
            run.reason = f"model call failed: {type(exc).__name__}"
            ledger.append({"event": "model", "decision": "failed", "reason": run.reason})
            break
        usage.turns += 1
        input_delta = max(0, model.input_tokens - previous_input)
        output_delta = max(0, model.output_tokens - previous_output)
        usage.fresh_input_tokens += input_delta
        usage.output_tokens += output_delta

        if "final" in action:
            ledger.append({"event": "model", "decision": "final"})
            break
        tool = str(action.get("tool", ""))
        arguments = action.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}
        summary = _argument_summary(tool, arguments)
        call_fingerprint = fingerprint(tool, arguments, str(progress_version))
        repeat_count = tracker.record(call_fingerprint)
        if tracker.should_deny(call_fingerprint):
            step = {
                "tool": tool,
                "arguments": summary,
                "governance_decision": "loop_denied",
                "repeat_count": repeat_count,
            }
            run.steps.append(step)
            ledger.append(
                {
                    "event": "tool",
                    "tool": tool,
                    "arguments": summary,
                    "decision": "loop_denied",
                    "repeat_count": repeat_count,
                }
            )
            run.status = "stopped"
            run.reason = "repeated tool call stopped by loop fingerprint check"
            _checkpoint(run, ledger, run.reason, usage)
            break

        usage.tool_calls += 1
        result = tools.call(tool, arguments, policy.test_timeout_seconds)
        decision = _governance_decision(result)
        step = {
            "tool": tool,
            "arguments": summary,
            "governance_decision": decision,
            "ok": result.ok,
            "outcome": result.outcome,
            "tests_passed": result.tests_passed,
        }
        run.steps.append(step)
        ledger.append(
            {
                "event": "tool",
                "tool": tool,
                "arguments": summary,
                "decision": decision,
            }
        )

        # Progress means an improving test run: the failing count dropped or
        # the suite passed. A write alone is not progress.
        made_progress = False
        if tool == "run_tests" and result.outcome == "ok":
            failures = _failure_count(result)
            if result.tests_passed:
                made_progress = True
            elif last_failures is not None and failures < last_failures:
                made_progress = True
            last_failures = failures
            writes_since_tests = 0
            run.tests_after = _test_summary(result)
        elif tool == "write_file" and result.outcome == "ok":
            writes_since_tests += 1
            if writes_since_tests >= 2:
                ledger.append(
                    {
                        "event": "progress_note",
                        "decision": "noted",
                        "reason": "two writes with no test run in between",
                    }
                )
        if made_progress:
            progress_version += 1
            watchdog.last_progress_at = datetime.now(UTC)
            watchdog.actions_since_progress = 0
            watchdog.tokens_since_progress = 0
        else:
            watchdog.actions_since_progress += 1
            watchdog.tokens_since_progress += output_delta
        watchdog_decision = evaluate_watchdog(watchdog, watchdog_policy)
        watchdog_state = {
            "decision": watchdog_decision,
            "actions_since_progress": watchdog.actions_since_progress,
            "tokens_since_progress": watchdog.tokens_since_progress,
        }
        run.watchdog_states.append(watchdog_state)
        ledger.append({"event": "watchdog", **watchdog_state})
        if watchdog_decision == "CHECKPOINT_AND_STOP":
            run.status = "stopped"
            run.reason = "watchdog stopped work without proof of progress"
            _checkpoint(run, ledger, run.reason, usage)
            break

        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {"tool_result": {"tool": tool, **result.to_dict()}},
                    sort_keys=True,
                ),
            }
        )

    if run.status == "failed" and run.reason == "run did not complete":
        if not run.tests_after:
            final_tests = tools.run_tests(policy.test_timeout_seconds)
            run.tests_after = _test_summary(final_tests)
            ledger.append(
                {
                    "event": "tests_after",
                    "decision": "passed" if final_tests.tests_passed else "failed",
                    "exit_code": final_tests.exit_code,
                }
            )
        patch, changed = _make_patch(Path(run.workspace), tools.staging)
        run.patch = patch
        run.changed_files = changed
        if run.tests_after.get("passed") and patch:
            run.status = "proposed"
            run.reason = "tests pass; patch awaits human approval"
            run.requires_human_approval = True
            ledger.append({"event": "proposal", "decision": "requires_human_approval"})
        elif not patch:
            run.status = "failed"
            run.reason = "model completed without producing a patch"
            ledger.append({"event": "proposal", "decision": "failed", "reason": run.reason})
        else:
            run.status = "failed"
            run.reason = "tests did not pass after the proposed changes"
            ledger.append({"event": "proposal", "decision": "failed", "reason": run.reason})

    usage.elapsed_seconds = time.monotonic() - started
    run.tokens = {
        "input": usage.fresh_input_tokens,
        "output": usage.output_tokens,
        "total": usage.fresh_input_tokens + usage.output_tokens,
    }
    run.wall_time = usage.elapsed_seconds
    run.cost_estimate = {
        "label": "estimate",
        "amount": run.tokens["total"] * policy.token_price,
        "token_price": policy.token_price,
    }
    return run


def apply_patch(run: AgentRun, approved_by: str) -> list[str]:
    """Apply a proposed staging tree only after a named human approval."""
    if not approved_by or not approved_by.strip():
        raise PermissionError("an approver name is required")
    if run.status != "proposed" or not run.requires_human_approval:
        raise ValueError("run has no patch awaiting approval")
    workspace = Path(run.workspace).resolve()
    staging = Path(run.staging).resolve()
    if not workspace.is_dir() or not staging.is_dir():
        raise ValueError("workspace or staging copy is unavailable")
    applied: list[str] = []
    for relative in run.changed_files:
        source = (staging / relative).resolve()
        target = (workspace / relative).resolve()
        try:
            source.relative_to(staging)
            target.relative_to(workspace)
        except ValueError as exc:
            raise ValueError("patch path escaped its workspace") from exc
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        elif target.exists():
            target.unlink()
        applied.append(relative)
    EventLedger(run.ledger_path).append(
        {"event": "approval", "decision": "applied", "approved_by": approved_by.strip()}
    )
    run.requires_human_approval = False
    return applied
