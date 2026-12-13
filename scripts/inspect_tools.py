"""Print every tool's real JSON schema and its token cost.

    PYTHONPATH=. python scripts/inspect_tools.py

This is the measured replacement for the estimate: the schema MCP actually
generates (with its ``Literal`` enums and nested filter model), and what it
costs to send on every single request.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from music_mcp.server import build_server  # noqa: E402

#: Divisor calibrated against a real API response: a 3,415-token prompt measured
#: at 11,240 characters, so chars/3.29. 3.3 keeps the estimate slightly
#: conservative rather than flattering.
CHARS_PER_TOKEN = 3.3


def approximate_tokens(text: str) -> int:
    return round(len(text) / CHARS_PER_TOKEN)


async def main() -> None:
    server = build_server()
    tools = await server.list_tools()

    print(f"{'tool':26} {'params':>7} {'tokens':>7}")
    print("-" * 42)
    total = 0
    for tool in tools:
        payload = {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        tokens = approximate_tokens(json.dumps(payload, separators=(",", ":")))
        total += tokens
        params = len((tool.input_schema or {}).get("properties", {}))
        print(f"{tool.name:26} {params:7} {tokens:7}")
    print("-" * 42)
    print(f"{'TOTAL':26} {'':7} {total:7}")
    print(f"{'mean per tool':26} {'':7} {round(total / len(tools)):7}")
    print(f"\n{len(tools)} tools, ~{total} tokens of schema on every request.")


if __name__ == "__main__":
    asyncio.run(main())
