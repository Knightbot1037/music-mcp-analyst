"""Spawn the MCP server as a subprocess and call its tools.

The chat app never imports the analysis code -- it talks to the server over
stdio, exactly as an outside client would. That keeps the boundary honest: if a
question can't be answered through a tool, the app can't quietly work around it.

One trap worth naming
---------------------
``stdio_client`` does **not** pass the parent's environment through. It forwards
a whitelist (``HOME``, ``PATH``, ``USER``, ``SHELL``, ``TERM``, ``LOGNAME``) and
merges ``server.env`` over it. So anything the server needs -- above all
``MUSIC_DATA_DIR``, which is how an uploaded dataset is selected -- has to be
forwarded explicitly in :func:`server_parameters`. Getting this wrong looks like
"the app ignores my upload and uses the sample data".
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from music_mcp import config

#: Environment variables worth passing through to the server, on top of
#: MUSIC_DATA_DIR which is always set explicitly.
_FORWARDED_ENV = (
    "PYTHONUSERBASE",
    "MUSIC_LOG_LEVEL",
    "MUSIC_TRACE_FILE",
    "MUSIC_LISTENING_FILE",
    "MUSIC_TRENDS_FILE",
    "MUSIC_COLUMN_MAP_FILE",
)


class McpServerError(RuntimeError):
    """The server could not be started or stopped cleanly."""


def server_parameters(data_dir: str | Path | None = None) -> StdioServerParameters:
    """How to launch the server, including the environment it will see."""
    pythonpath = [str(config.REPO_ROOT)]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])

    env: dict[str, str] = {"PYTHONPATH": os.pathsep.join(pythonpath)}
    for key in _FORWARDED_ENV:
        if key in os.environ:
            env[key] = os.environ[key]

    # Always explicit: the child would otherwise fall back to the repo default
    # and silently ignore an uploaded dataset.
    env["MUSIC_DATA_DIR"] = str(Path(data_dir).expanduser().resolve() if data_dir else config.data_dir())

    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "music_mcp.server"],
        env=env,
        cwd=str(config.REPO_ROOT),
    )


@dataclass
class ToolOutcome:
    """What one tool call produced, success or failure."""

    tool: str
    ok: bool
    payload: dict[str, Any] | None = None
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def summary(self) -> str:
        if self.payload:
            return str(self.payload.get("summary", ""))
        return self.error or ""

    def as_content(self) -> str:
        """The string that goes back to the model as the tool result."""
        if self.ok and self.payload is not None:
            return json.dumps(self.payload, ensure_ascii=False)
        return f"ERROR: {self.error}"


@dataclass
class McpSession:
    """A live connection to the music MCP server.

    Used as an async context manager::

        async with McpSession() as session:
            outcome = await session.call("get_dataset_overview", {})
    """

    parameters: StdioServerParameters | None = None
    errlog: Any = None
    tools: list[Any] = field(default_factory=list, init=False)

    _stack: contextlib.AsyncExitStack | None = field(default=None, init=False, repr=False)
    _session: ClientSession | None = field(default=None, init=False, repr=False)

    async def __aenter__(self) -> McpSession:
        params = self.parameters or server_parameters()
        stack = contextlib.AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(
                stdio_client(params, errlog=self.errlog or sys.stderr)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listed = await session.list_tools()
        except BaseException as exc:  # noqa: BLE001 - surfaced as one clear error
            await stack.aclose()
            raise McpServerError(
                f"could not start the MCP server ({params.command} {' '.join(params.args)}): {exc}. "
                f"Check that MUSIC_DATA_DIR points at a directory with both CSVs, and that "
                f"`python -m music_mcp.server` runs from {config.REPO_ROOT}."
            ) from exc

        self._stack = stack
        self._session = session
        self.tools = listed.tools
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self.tools]

    async def call(self, name: str, arguments: dict[str, Any] | None = None) -> ToolOutcome:
        """Call one tool and normalise the result.

        Never raises for a tool-level failure: an error comes back as
        ``ToolOutcome(ok=False)`` so the agent can hand it to the model, which is
        usually able to fix its own arguments.
        """
        if self._session is None:
            raise McpServerError("McpSession is not open -- use `async with McpSession()`.")

        started = time.perf_counter()
        try:
            # Every tool is local and returns in milliseconds, so a hang means
            # something is wrong rather than slow -- don't block the UI on it.
            result = await asyncio.wait_for(
                self._session.call_tool(name, arguments or {}),
                timeout=config.TOOL_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            return ToolOutcome(
                tool=name,
                ok=False,
                error=(
                    f"{name} did not respond within {config.TOOL_TIMEOUT_SECONDS:.0f}s and was "
                    f"abandoned. Check the server log for a stuck query."
                ),
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            )
        except Exception as exc:  # noqa: BLE001 - transport or server crash
            return ToolOutcome(
                tool=name,
                ok=False,
                error=f"the MCP server failed while running {name}: {exc}",
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            )

        elapsed = round((time.perf_counter() - started) * 1000, 1)
        text = "".join(
            getattr(block, "text", "") for block in result.content if getattr(block, "type", "") == "text"
        )

        if result.is_error:
            return ToolOutcome(tool=name, ok=False, error=text or "tool failed", elapsed_ms=elapsed)

        try:
            payload = json.loads(text) if text else {}
        except json.JSONDecodeError:
            return ToolOutcome(
                tool=name,
                ok=False,
                error=f"{name} returned a non-JSON payload: {text[:200]}",
                elapsed_ms=elapsed,
            )

        return ToolOutcome(tool=name, ok=True, payload=payload, elapsed_ms=elapsed)
