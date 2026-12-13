"""Register the tools on an MCP server and run it over stdio.

This module is deliberately thin. It owns two things and nothing else:

* **Process wiring** -- logging to stderr, and the ``MUSIC_DATA_DIR`` the loader
  will read (the chat app sets it per uploaded dataset).
* **Registration** -- attaching :data:`music_mcp.tools.TOOLS` to the server.

All behaviour lives in ``tools.py``, so a test can call a tool directly without
starting a server.

A note on stdout
----------------
The stdio transport uses stdout as the JSON-RPC channel. Anything else written
there -- a stray ``print``, a library's banner, a progress bar -- corrupts the
protocol and the client reports "Connection closed" with no clue why. Every log
handler in this module therefore writes to **stderr**.
"""

from __future__ import annotations

import logging
import os
import sys

from mcp.server.mcpserver import MCPServer

from . import __version__, config, tools

LOGGER_NAME = "music_mcp"

INSTRUCTIONS = """\
You answer questions about a listener's music data, backed by two spreadsheets.

How to work:
- Call get_dataset_overview first if you don't already know the date range or what
  the sheets contain. Never guess a month or an artist name.
- Prefer one focused tool call over several; each round trip is slow.
- Every tool returns a `summary` you can quote, plus arrays to reason over, plus
  `meta.trace` recording the arguments used. Cite concrete numbers from the data,
  never from memory.
- If a tool returns an error, read it: the message names the valid options. Fix the
  argument and retry once, then explain the limitation to the user.
- For playlists, say why each track is there -- the `reason` field already does this.
- Mood values are: chill, focus, mellow, happy, energetic, workout, party,
  melancholy, sad, late-night, commute.
"""


def configure_logging() -> None:
    """Send logs to stderr, and optionally to a file for after-the-fact debugging.

    ``MUSIC_LOG_LEVEL`` (default INFO) and ``MUSIC_TRACE_FILE`` are read here.
    """
    level = os.environ.get("MUSIC_LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s", "%H:%M:%S")
    )
    logger.addHandler(stream)

    trace_file = os.environ.get("MUSIC_TRACE_FILE")
    if trace_file:
        file_handler = logging.FileHandler(trace_file, encoding="utf-8")
        # One JSON-ish record per line, so the trail is greppable.
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(file_handler)


def build_server() -> MCPServer:
    """Create the server and register every tool."""
    server = MCPServer(
        name="music-mcp-analyst",
        version=__version__,
        instructions=INSTRUCTIONS,
    )
    for tool_function in tools.TOOLS:
        server.add_tool(tool_function)
    return server


def main() -> None:
    configure_logging()
    logger = logging.getLogger(f"{LOGGER_NAME}.server")
    logger.info(
        "starting music-mcp-analyst %s (data=%s, model-agnostic)",
        __version__,
        config.data_dir(),
    )
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
