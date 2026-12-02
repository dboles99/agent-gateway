"""Model adapters for the governed coding agent.

The HTTP adapter deliberately has no logging. Callers get a parsed action and
aggregate token counts, but not the key, request messages, or raw response.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol


class ModelClient(Protocol):
    """The minimal interface used by the agent loop."""

    input_tokens: int
    output_tokens: int

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return one tool call or final step."""


class ScriptedModel:
    """Replay deterministic steps for tests and offline demonstrations."""

    def __init__(self, steps: Sequence[dict[str, Any]]):
        self._steps = [dict(step) for step in steps]
        self._index = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        del messages, tools
        if self._index >= len(self._steps):
            return {"final": "Script completed."}
        step = dict(self._steps[self._index])
        self._index += 1
        usage = step.pop("usage", {})
        self.input_tokens += int(usage.get("input_tokens", 0))
        self.output_tokens += int(usage.get("output_tokens", 0))
        return step


class OpenAICompatibleModel:
    """Call an OpenAI-compatible chat-completions endpoint with stdlib only."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
    ):
        self.base_url = (base_url or os.environ.get("AGENT_GATEWAY_OPENAI_BASE_URL", "")).rstrip(
            "/"
        )
        self.model = model or os.environ.get("AGENT_GATEWAY_OPENAI_MODEL", "")
        self._api_key = api_key or os.environ.get("AGENT_GATEWAY_OPENAI_API_KEY", "")
        if not self.base_url or not self.model or not self._api_key:
            raise ValueError(
                "AGENT_GATEWAY_OPENAI_BASE_URL, AGENT_GATEWAY_OPENAI_MODEL and "
                "AGENT_GATEWAY_OPENAI_API_KEY are required"
            )
        self.timeout_seconds = timeout_seconds
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        payload = json.dumps(
            {"model": self.model, "messages": list(messages), "tools": list(tools)}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("model request failed") from exc

        usage = body.get("usage", {})
        self.input_tokens += int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
        self.output_tokens += int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("model response did not contain a choice") from exc

        calls = message.get("tool_calls") or []
        if calls:
            call = calls[0].get("function", {})
            try:
                arguments = json.loads(call.get("arguments", "{}"))
            except json.JSONDecodeError as exc:
                raise RuntimeError("model returned invalid tool arguments") from exc
            return {"tool": call.get("name", ""), "arguments": arguments}
        content = message.get("content", "")
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            parsed = {"final": "Model completed the task."}
        return parsed if isinstance(parsed, dict) else {"final": "Model completed the task."}
