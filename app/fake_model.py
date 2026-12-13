"""A scripted stand-in for :class:`app.sarvam_client.SarvamClient`.

Exists so the agent loop can be tested -- and demonstrated -- without an API key
and without spending credits. It returns whatever tool calls it was handed, in
order, then a fixed answer, and it records every call so a test can assert what
the model actually saw.
"""

from __future__ import annotations

import json
from typing import Any

from .sarvam_client import SarvamError


class FakeSarvamClient:
    """Replays a script of tool calls, then answers.

    ``script`` entries are ``(tool_name, arguments)`` tuples. A plain string is
    treated as raw ``arguments`` JSON, which is how the malformed-JSON path is
    exercised.
    """

    def __init__(
        self,
        script: list[Any] | None = None,
        answer: str = "Here is what the data says.",
    ) -> None:
        self.script = list(script or [])
        self.answer = answer
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})

        # With no tools offered, a real model cannot emit a tool call -- so the
        # fake must answer instead of draining the rest of its script.
        if self.script and tools:
            step = self.script.pop(0)
            if isinstance(step, str):
                # Raw arguments, deliberately malformed.
                name, raw_arguments = "get_period_summary", step
            elif isinstance(step, tuple):
                name, arguments = step
                raw_arguments = json.dumps(arguments)
            else:
                name = step["tool"]
                raw_arguments = json.dumps(step.get("arguments", {}))

            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{len(self.calls)}",
                        "type": "function",
                        "function": {"name": name, "arguments": raw_arguments},
                    }
                ],
                "finish_reason": "tool_calls",
            }

        return {
            "role": "assistant",
            "content": self.answer,
            "tool_calls": [],
            "finish_reason": "stop",
        }

    @property
    def last_messages(self) -> list[dict[str, Any]]:
        return self.calls[-1]["messages"] if self.calls else []


class FailingSarvamClient:
    """Always fails, to prove the agent surfaces the error instead of crashing."""

    def __init__(self, message: str = "Sarvam returned 401: the API key was rejected.") -> None:
        self.message = message

    async def chat(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise SarvamError(self.message, status=401)
