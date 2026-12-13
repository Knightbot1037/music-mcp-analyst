"""The tool-calling loop.

One user question becomes: system prompt + history + question -> Sarvam -> maybe
a tool call -> the MCP server -> a tool result -> back to Sarvam -> answer.

Design notes
------------
**Sequential by necessity.** The API enforces ``parallel_tool_calls: false``, so
a turn carries at most one tool call. The loop still iterates over
``message["tool_calls"]`` rather than assuming one, so a future model that
returns several works without a rewrite.

**Errors go back to the model, not up the stack.** A tool failure is appended as
the tool result with an ``ERROR:`` prefix. The messages the tools raise are
written to be actionable, so the model usually fixes its own arguments and
retries -- which is cheaper and more useful than showing the user a traceback.

**Bounded.** ``MAX_TOOL_ITERATIONS`` caps the loop, and when the cap is hit we
make one final call with tools withheld so the user gets an answer built from
whatever was gathered, rather than a dead end.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from music_mcp import config

from .mcp_client import McpSession, ToolOutcome
from .sarvam_client import SarvamClient, SarvamError, to_sarvam_tools

SYSTEM_PROMPT = """\
You are a music analyst working over a listener's own streaming data, backed by \
tools that query two spreadsheets: a 12-month listening history and a global \
chart catalogue.

How to answer:
- Never guess a number, a month, an artist or a genre. If you don't know the \
date range or what the sheets hold, call get_dataset_overview first.
- One tool call at a time. Prefer the most specific tool: for a mood question \
use get_mood_trends, not get_period_summary plus arithmetic.
- Every tool returns a `summary` you may quote, arrays to reason over, and \
`meta.trace` with the arguments used. Cite concrete figures from the data.
- If a tool returns an error, read it -- it names the valid options. Fix the \
argument and retry once. If it still fails, tell the user what could not be \
answered and why.
- Keep answers short and specific: lead with the finding, then the evidence.
- Mood values: chill, focus, mellow, happy, energetic, workout, party, \
melancholy, sad, late-night, commute.
"""


@dataclass
class ToolTrace:
    """One tool call, as the UI shows it."""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    elapsed_ms: float
    summary: str = ""
    error: str | None = None


@dataclass
class TurnResult:
    """Everything one turn produced."""

    answer: str
    traces: list[ToolTrace] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    @property
    def tool_calls(self) -> int:
        return len(self.traces)


def _parse_call(call: dict[str, Any]) -> tuple[str, dict[str, Any], str | None]:
    """Pull the name and arguments out of a tool call, tolerating bad JSON."""
    function = call.get("function") or {}
    name = str(function.get("name") or "")
    raw = function.get("arguments")

    if isinstance(raw, dict):
        return name, raw, None
    try:
        arguments = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError) as exc:
        return name, {}, (
            f"the arguments for {name} were not valid JSON ({exc}). "
            f"Send a JSON object, e.g. {{\"granularity\": \"month\"}}."
        )
    if not isinstance(arguments, dict):
        return name, {}, f"the arguments for {name} must be a JSON object, got {type(arguments).__name__}."
    return name, arguments, None


async def _run(
    question: str,
    history: list[dict[str, Any]],
    client: Any,
    session: McpSession,
    max_iterations: int,
) -> TurnResult:
    tools = to_sarvam_tools(session.tools)
    messages: list[dict[str, Any]] = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + [dict(message) for message in history]
        + [{"role": "user", "content": question}]
    )
    traces: list[ToolTrace] = []

    for _step in range(max_iterations):
        try:
            reply = await client.chat(messages, tools=tools)
        except SarvamError as exc:
            return TurnResult(answer="", traces=traces, messages=messages, error=str(exc))

        tool_calls = reply.get("tool_calls") or []
        assistant: dict[str, Any] = {"role": "assistant", "content": reply.get("content") or ""}
        if tool_calls:
            assistant["tool_calls"] = tool_calls
        messages.append(assistant)

        if not tool_calls:
            content = (reply.get("content") or "").strip()
            if content:
                return TurnResult(answer=content, traces=traces, messages=messages)

            # An empty message is a failed answer, not a short one. sarvam-105b
            # spends part of max_tokens on reasoning, so a tight budget shows up
            # here as finish_reason="length" with no text.
            finish_reason = reply.get("finish_reason")
            if finish_reason == "length":
                return TurnResult(
                    answer="",
                    traces=traces,
                    messages=messages,
                    error=(
                        "the model ran out of output tokens before writing an answer "
                        "(finish_reason=length). Reasoning tokens count against max_tokens, "
                        "so try a narrower question or raise the budget."
                    ),
                )
            return TurnResult(
                answer="",
                traces=traces,
                messages=messages,
                error=f"the model returned no text (finish_reason={finish_reason}).",
            )

        for call in tool_calls:
            name, arguments, parse_error = _parse_call(call)

            if parse_error:
                outcome = ToolOutcome(tool=name or "unknown", ok=False, error=parse_error)
            else:
                outcome = await session.call(name, arguments)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or "",
                    "content": outcome.as_content(),
                }
            )
            traces.append(
                ToolTrace(
                    tool=outcome.tool,
                    arguments=arguments,
                    ok=outcome.ok,
                    elapsed_ms=outcome.elapsed_ms,
                    summary=outcome.summary[:400],
                    error=outcome.error,
                )
            )

    # Out of iterations: ask for an answer from what we already have.
    try:
        final = await client.chat(
            messages
            + [
                {
                    "role": "user",
                    "content": "Stop calling tools. Answer now using only the results above, "
                    "and say plainly what you could not determine.",
                }
            ],
            tools=None,
        )
        answer = (final.get("content") or "").strip()
    except SarvamError as exc:
        return TurnResult(answer="", traces=traces, messages=messages, error=str(exc))

    if not answer:
        answer = (
            f"I stopped after {len(traces)} tool call(s) without a final answer. "
            f"Try asking something narrower."
        )
    return TurnResult(answer=answer, traces=traces, messages=messages)


async def respond(
    question: str,
    *,
    history: list[dict[str, Any]] | None = None,
    client: Any | None = None,
    session: McpSession | None = None,
    max_iterations: int | None = None,
) -> TurnResult:
    """Answer one question, opening a server session if one wasn't supplied."""
    iterations = max_iterations or config.MAX_TOOL_ITERATIONS
    history = history or []

    if client is None:
        try:
            client = SarvamClient()
        except SarvamError as exc:
            return TurnResult(answer="", error=str(exc))

    if session is not None:
        return await _run(question, history, client, session, iterations)

    try:
        async with McpSession() as opened:
            return await _run(question, history, client, opened, iterations)
    except Exception as exc:  # noqa: BLE001 - server failed to start
        return TurnResult(answer="", error=f"could not reach the MCP server: {exc}")


def respond_sync(
    question: str,
    *,
    history: list[dict[str, Any]] | None = None,
    client: Any | None = None,
    max_iterations: int | None = None,
) -> TurnResult:
    """Blocking wrapper for Streamlit, which calls from a plain script context."""
    return asyncio.run(
        respond(question, history=history, client=client, max_iterations=max_iterations)
    )
