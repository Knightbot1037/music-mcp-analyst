"""Check the whole stack, one layer at a time.

    PYTHONPATH=. python scripts/preflight.py

Five checks, in dependency order. The first failure tells you which layer to
look at instead of leaving you with "it doesn't work":

    1. Sarvam API key present           -> .env
    2. Both spreadsheets found          -> MUSIC_DATA_DIR / data/
    3. MCP server starts and lists tools-> music_mcp/server.py
    4. A real tool call returns data    -> the analysis layer
    5. Sarvam answers a trivial prompt  -> network, key, model name

Exits non-zero if anything fails, so it also works as a smoke test.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:  # optional: the script still works with a plain exported key
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):
        print("[WARN] python-dotenv is not installed, so .env was not read. "
              "pip install -r requirements.txt, or export SARVAM_API_KEY directly.")

from app.mcp_client import McpSession  # noqa: E402
from app.sarvam_client import SarvamClient, SarvamError  # noqa: E402
from music_mcp import config  # noqa: E402

CHECKS = {"passed": 0, "failed": 0, "skipped": 0}


def report(ok: bool, label: str, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}" + (f"  {detail}" if detail else ""))
    CHECKS["passed" if ok else "failed"] += 1
    return ok


def skip(label: str, reason: str) -> None:
    print(f"[SKIP] {label}  {reason}")
    CHECKS["skipped"] += 1


async def main() -> int:
    load_dotenv()
    print("music-mcp-analyst preflight\n")

    # 1. API key
    key = os.environ.get(config.SARVAM_API_KEY_ENV, "").strip()
    key_ok = bool(key) and not key.lower().startswith(("your_", "sk-placeholder"))
    report(
        key_ok,
        "Sarvam API key",
        f"{config.SARVAM_API_KEY_ENV}=" + (f"set ({key[:4]}...{key[-4:]})" if key_ok else "missing or placeholder"),
    )

    # 2. Data files
    plays_path = config.listening_history_path()
    trends_path = config.global_trends_path()
    report(
        plays_path.exists() and trends_path.exists(),
        "Spreadsheets",
        f"{plays_path.name} + {trends_path.name} in {config.data_dir()}",
    )

    # 3 and 4. MCP server
    try:
        async with McpSession() as session:
            names = session.tool_names
            report(len(names) == 11, "MCP server", f"{len(names)} tools registered")

            outcome = await session.call("get_dataset_overview", {})
            report(
                outcome.ok,
                "Tool call",
                (outcome.summary[:120] if outcome.ok else (outcome.error or "failed")[:200]),
            )
    except Exception as exc:  # noqa: BLE001 - the whole point is to report it
        report(False, "MCP server", str(exc)[:200])
        report(False, "Tool call", "not attempted")

    # 5. Sarvam
    if not key_ok:
        skip("Sarvam API", "-- no usable key, so the model cannot be called")
    else:
        try:
            health = await SarvamClient().health()
            answered = bool(health["content"])
            detail = (
                f"{config.SARVAM_MODEL} replied {health['content'][:40]!r}"
                if answered
                else (
                    f"empty reply (finish_reason={health['finish_reason']}, "
                    f"reasoning_tokens={health['reasoning_tokens']}) -- reasoning tokens "
                    f"count against max_tokens"
                )
            )
            report(answered, "Sarvam API", detail)
        except SarvamError as exc:
            report(False, "Sarvam API", str(exc)[:200])

    print(
        f"\n{CHECKS['passed']} passed, {CHECKS['failed']} failed, {CHECKS['skipped']} skipped"
    )
    if CHECKS["failed"]:
        print("Fix the first FAIL above; the layers below it depend on it.")
        return 1
    print("Ready for a dry run:  streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
