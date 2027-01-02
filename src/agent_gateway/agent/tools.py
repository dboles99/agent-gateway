"""Workspace-confined tools operating on an isolated staging copy."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


ToolOutcome = Literal["ok", "refused", "error"]

TEST_OUTPUT_TAIL_LINES = 60

_TEST_ENVIRONMENT_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "VIRTUAL_ENV",
    "PYTHONPATH",
)


def _test_environment() -> dict[str, str]:
    """Return only the environment variables needed to run Python and pytest."""
    if os.name == "nt":
        current = {name.upper(): value for name, value in os.environ.items()}
        return {
            name: current[name.upper()]
            for name in _TEST_ENVIRONMENT_ALLOWLIST
            if name.upper() in current
        }
    return {
        name: os.environ[name]
        for name in _TEST_ENVIRONMENT_ALLOWLIST
        if name in os.environ
    }


def _output_tail(output: str, max_lines: int = TEST_OUTPUT_TAIL_LINES) -> str:
    """Last `max_lines` of output with the failure summary lines moved first."""
    lines = output.splitlines()
    tail = lines[-max_lines:]
    failures = [line for line in tail if line.startswith(("FAILED", "ERROR"))]
    rest = [line for line in tail if not line.startswith(("FAILED", "ERROR"))]
    return "\n".join(failures + rest)


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: str
    reason: str = ""
    exit_code: int | None = None
    outcome: ToolOutcome = "ok"
    tests_passed: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "outcome": self.outcome,
            "output": self.output,
            "reason": self.reason,
            "exit_code": self.exit_code,
            "tests_passed": self.tests_passed,
        }


class WorkspaceTools:
    """Read and mutate only a private copy of one workspace."""

    def __init__(self, workspace: str | Path, staging: str | Path | None = None):
        self.workspace = Path(workspace).resolve()
        if not self.workspace.is_dir():
            raise ValueError(f"workspace is not a directory: {self.workspace}")
        if staging is None:
            self.staging = Path(tempfile.mkdtemp(prefix="agent-gateway-stage-")) / "workspace"
        else:
            self.staging = Path(staging).resolve()
        if self.staging == self.workspace:
            raise ValueError("staging copy must be separate from the original workspace")
        if self.staging in self.workspace.parents or self.workspace in self.staging.parents:
            raise ValueError("staging copy must not overlap the original workspace")
        if self.staging.exists():
            shutil.rmtree(self.staging)
        shutil.copytree(
            self.workspace,
            self.staging,
            ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", ".pytest_cache"),
        )

    def _resolve(self, path: str | Path = ".") -> Path:
        raw = Path(path)
        if raw.is_absolute():
            raise ValueError("absolute paths are outside the workspace")
        candidate = (self.staging / raw).resolve()
        try:
            candidate.relative_to(self.staging.resolve())
        except ValueError as exc:
            raise ValueError("path is outside the workspace") from exc
        return candidate

    def list_files(self, path: str = ".") -> ToolResult:
        try:
            root = self._resolve(path)
            if not root.is_dir():
                return ToolResult(False, "", "path is not a directory", outcome="refused")
            files = sorted(
                item.relative_to(self.staging).as_posix()
                for item in root.rglob("*")
                if item.is_file()
            )
            return ToolResult(True, "\n".join(files))
        except ValueError as exc:
            return ToolResult(False, "", str(exc), outcome="refused")

    def read_file(self, path: str) -> ToolResult:
        try:
            target = self._resolve(path)
            if not target.is_file():
                return ToolResult(False, "", "path is not a file", outcome="refused")
            return ToolResult(True, target.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError, OSError) as exc:
            return ToolResult(False, "", str(exc), outcome="refused")

    def search(self, query: str, path: str = ".") -> ToolResult:
        try:
            root = self._resolve(path)
            if not root.exists():
                return ToolResult(False, "", "path does not exist", outcome="refused")
            matches: list[str] = []
            candidates = [root] if root.is_file() else sorted(root.rglob("*"))
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                try:
                    lines = candidate.read_text(encoding="utf-8").splitlines()
                except (UnicodeError, OSError):
                    continue
                for line_number, line in enumerate(lines, 1):
                    if query in line:
                        relative = candidate.relative_to(self.staging).as_posix()
                        matches.append(f"{relative}:{line_number}:{line}")
            return ToolResult(True, "\n".join(matches))
        except ValueError as exc:
            return ToolResult(False, "", str(exc), outcome="refused")

    def write_file(self, path: str, content: str) -> ToolResult:
        try:
            target = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = content.encode("utf-8")
            if target.is_file():
                # An existing file keeps the line endings it had; a new file is written as given.
                existing = target.read_bytes()
                crlf = existing.count(b"\r\n")
                lf = existing.count(b"\n") - crlf
                if crlf or lf:
                    newline = b"\r\n" if crlf > lf else b"\n"
                    data = data.replace(b"\r\n", b"\n").replace(b"\n", newline)
            target.write_bytes(data)
            return ToolResult(True, f"staged {path}")
        except (ValueError, OSError) as exc:
            return ToolResult(False, "", str(exc), outcome="refused")

    def run_tests(self, timeout_seconds: float = 120.0) -> ToolResult:
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                cwd=self.staging,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=_test_environment(),
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                False, "test run timed out", "timeout", None, outcome="error"
            )
        except OSError as exc:
            return ToolResult(False, "", str(exc), None, outcome="error")
        output = (completed.stdout + completed.stderr).strip()
        # A failing suite is a normal result, not a refusal: the tool ran.
        return ToolResult(
            True,
            _output_tail(output),
            "",
            completed.returncode,
            outcome="ok",
            tests_passed=completed.returncode == 0,
        )

    def call(self, name: str, arguments: dict[str, Any], timeout_seconds: float) -> ToolResult:
        problem = argument_problem(name, arguments)
        if problem:
            return ToolResult(False, "", problem, outcome="refused")
        if name == "list_files":
            return self.list_files(str(arguments.get("path", ".")))
        if name == "read_file":
            return self.read_file(str(arguments.get("path", "")))
        if name == "search":
            return self.search(
                str(arguments.get("query", "")),
                str(arguments.get("path", ".")),
            )
        if name == "write_file":
            return self.write_file(
                str(arguments.get("path", "")),
                str(arguments.get("content", "")),
            )
        if name == "run_tests":
            raw = arguments.get("timeout_seconds", timeout_seconds)
            try:
                requested = float(raw)
            except (TypeError, ValueError):
                requested = math.nan
            if math.isnan(requested) or requested <= 0:
                return ToolResult(
                    False, "", "timeout_seconds must be a number greater than 0", outcome="refused"
                )
            return self.run_tests(min(requested, timeout_seconds))
        return ToolResult(False, "", f"unknown tool: {name}", outcome="refused")


_PATH = {"type": "string", "description": "Path relative to the workspace root, e.g. calculator.py"}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List file names under a directory of the staging workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {**_PATH, "description": "Directory relative to the workspace root; default '.'"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read one file from the staging workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": _PATH},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Literal substring search; returns file:line:match lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Literal text to find"},
                    "path": {**_PATH, "description": "File or directory to search; default '.'"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write one file in the staging copy; the original workspace is untouched.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": _PATH,
                    "content": {"type": "string", "description": "The complete new file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run pytest in the staging copy. A failing suite is normal feedback, "
                "not a refusal: the result carries tests_passed and the last ~60 lines "
                "of output with the failure summary first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timeout_seconds": {"type": "number", "description": "Optional cap in seconds"},
                },
                "required": [],
            },
        },
    },
]

# Argument names each tool accepts, and which are required (derived from the schemas).
TOOL_ARGS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    s["function"]["name"]: (
        frozenset(s["function"]["parameters"]["properties"]),
        frozenset(s["function"]["parameters"]["required"]),
    )
    for s in TOOL_SCHEMAS
}


def argument_problem(name: str, arguments: dict[str, Any]) -> str | None:
    """A plain-English refusal reason when ``arguments`` do not fit the tool, else None."""
    if name not in TOOL_ARGS:
        return None
    allowed, required = TOOL_ARGS[name]
    got = set(arguments)
    missing = sorted(required - got)
    unknown = sorted(got - allowed)
    if not missing and not unknown:
        return None
    expected = ", ".join(f"'{a}'" for a in sorted(allowed)) or "no arguments"
    received = ", ".join(f"'{a}'" for a in sorted(got)) or "none"
    parts = []
    if missing:
        parts.append("missing " + ", ".join(f"'{a}'" for a in missing))
    if unknown:
        parts.append("unknown " + ", ".join(f"'{a}'" for a in unknown))
    return f"{name} takes {expected}; got {received} ({'; '.join(parts)})"
