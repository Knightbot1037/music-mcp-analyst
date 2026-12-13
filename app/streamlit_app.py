"""The Streamlit UI.

Everything Streamlit-specific lives inside :func:`main` and the render helpers;
the pure bits -- turning a :class:`TurnResult` into a display record, and pulling
playlists out of the tool messages -- sit at module level so they can be tested
without a Streamlit runtime.

The app talks to the MCP server, never to the CSVs. The sidebar's dataset panel
is filled by calling ``get_dataset_overview`` over stdio, which keeps the
boundary honest and means the panel can never disagree with the tools.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

# Streamlit runs this file as a script, so the repo root is not on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from app.agent import TurnResult, respond_sync  # noqa: E402
from app.mcp_client import McpSession  # noqa: E402
from music_mcp import config  # noqa: E402

# Explicit path: the bare call searches parent directories and can pick up a
# stray .env above the repo.
load_dotenv(config.REPO_ROOT / ".env")

#: One per tool, chosen so a demo touches every part of the system and every
#: answer has a number you can check against scripts/preflight or the tools.
EXAMPLES = (
    "How did my mood shift across the year?",
    "Why did I skip so much in February?",
    "What's charting right now?",
    "How does my taste compare to the charts?",
    "Which genre did I drift away from?",
    "Build me a 15-track late-night playlist.",
    "Compare my taste to the charts, then build a 10-track playlist from the genre I over-index on.",
)


# ---------------------------------------------------------------------------
# Pure helpers (tested without Streamlit)
# ---------------------------------------------------------------------------


def playlists_from(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pull any playlist payloads out of the tool messages.

    The agent only keeps a 400-character summary in the trace, but the full
    payload is still in the tool message -- so the UI can render the tracks
    without the agent having to carry a second copy.
    """
    found: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message.get("content") or "")
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and payload.get("tracks"):
            found.append(payload)
    return found


def to_turn(question: str, result: TurnResult) -> dict[str, Any]:
    """Flatten one :class:`TurnResult` into the dict the UI stores and renders."""
    return {
        "question": question,
        "answer": result.answer,
        "error": result.error,
        "traces": [
            {
                "tool": trace.tool,
                "arguments": trace.arguments,
                "ok": trace.ok,
                "elapsed_ms": trace.elapsed_ms,
                "summary": trace.summary,
                "error": trace.error,
            }
            for trace in result.traces
        ],
        "playlists": playlists_from(result.messages),
    }


def history_for_next_turn(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip the system prompt before storing history.

    The agent prepends its own system message on every turn, so passing the old
    one back would stack duplicate instructions in the context.
    """
    return [message for message in messages if message.get("role") != "system"]


def _overview() -> dict[str, Any]:
    """Ask the MCP server to describe the dataset -- no direct file access."""

    async def fetch() -> dict[str, Any]:
        async with McpSession() as session:
            outcome = await session.call("get_dataset_overview", {})
            if outcome.ok and outcome.payload:
                return outcome.payload
            return {"error": outcome.error or "the server returned no overview"}

    try:
        return asyncio.run(fetch())
    except Exception as exc:  # noqa: BLE001 - shown to the user in the sidebar
        return {"error": f"could not reach the MCP server: {exc}"}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_playlist(payload: dict[str, Any]) -> None:
    tracks = payload.get("tracks") or []
    st.subheader(payload.get("name") or "Playlist")
    st.caption(payload.get("summary", ""))
    st.dataframe(
        [
            {
                "#": track.get("position"),
                "Track": track.get("track_name"),
                "Artist": track.get("artist"),
                "Genre": track.get("genre"),
                "Chart": track.get("chart_rank"),
                "Why": track.get("reason"),
            }
            for track in tracks
        ],
        hide_index=True,
        use_container_width=True,
    )


def render_traces(traces: list[dict[str, Any]]) -> None:
    if not traces:
        return
    label = f"{len(traces)} tool call" + ("s" if len(traces) != 1 else "")
    with st.expander(label):
        for trace in traces:
            status = "ok" if trace["ok"] else "FAILED"
            st.markdown(f"**{trace['tool']}** — {status}, {trace['elapsed_ms']:.0f} ms")
            st.code(json.dumps(trace["arguments"], indent=2), language="json")
            if trace["error"]:
                st.warning(trace["error"])
            elif trace["summary"]:
                st.caption(trace["summary"])


def render_turn(turn: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if turn["error"]:
            st.error(turn["error"])
        if turn["answer"]:
            st.markdown(turn["answer"])
        render_traces(turn["traces"])
        for playlist in turn["playlists"]:
            render_playlist(playlist)


def render_sidebar() -> None:
    with st.sidebar:
        st.title("Music analyst")

        if st.button("Reload dataset", use_container_width=True):
            st.session_state.overview = None
        if st.session_state.overview is None:
            with st.spinner("Reading the dataset…"):
                st.session_state.overview = _overview()

        overview = st.session_state.overview
        if overview.get("error"):
            st.error(overview["error"])
        else:
            history = overview.get("listening_history", {})
            trends = overview.get("global_trends", {})
            coverage = overview.get("coverage", {})
            date_range = history.get("date_range", {})

            left, right = st.columns(2)
            left.metric("Plays", f"{history.get('rows', 0):,}")
            right.metric("Tracks", f"{trends.get('rows', 0):,}")
            st.caption(
                f"{date_range.get('first_play', '?')} to {date_range.get('last_play', '?')} · "
                f"{date_range.get('months_covered', 0)} months"
            )
            st.caption(
                f"{coverage.get('share_of_plays_matched', 0):.1%} of plays matched to the catalogue · "
                f"{trends.get('charted_tracks', 0)} tracks currently charting"
            )
            missing = [
                name for name, present in (overview.get("features_available") or {}).items() if not present
            ]
            if missing:
                st.warning(f"No usable {', '.join(missing)} — mood analysis will be limited.")

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.history = []
            st.session_state.turns = []
            st.rerun()

        if not os.environ.get(config.SARVAM_API_KEY_ENV):
            st.warning("No SARVAM_API_KEY found. Add it to .env before asking a question.")

        st.divider()
        st.caption("Try one of these")
        for example in EXAMPLES:
            st.caption(f"— {example}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Music analyst", layout="wide")

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("overview", None)

    render_sidebar()

    st.title("Your listening, analysed")
    st.caption(
        "Questions are answered by Sarvam's model calling tools on an MCP server that reads "
        "your two spreadsheets. Every tool call is shown under the answer."
    )

    for turn in st.session_state.turns:
        render_turn(turn)

    if len(st.session_state.turns) >= config.MAX_SESSION_TURNS:
        st.warning(
            f"This session has used its {config.MAX_SESSION_TURNS} questions. "
            f"Clear the conversation in the sidebar to carry on."
        )
        return

    question = st.chat_input("Ask about your listening history…")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Querying your data…"):
            result = respond_sync(question, history=st.session_state.history)

    st.session_state.turns.append(to_turn(question, result))
    st.session_state.history = history_for_next_turn(result.messages)
    st.rerun()


if __name__ == "__main__":
    main()
