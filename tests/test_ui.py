"""The UI's pure helpers, plus a headless render of the whole app.

The helper tests need no Streamlit runtime. The final test uses Streamlit's own
``AppTest`` harness to execute ``app/streamlit_app.py`` in-process -- which is
the only way to know the page actually renders, its sidebar fills from the MCP
server, and nothing raises on load.
"""

from __future__ import annotations

import json

import pytest

from app.agent import ToolTrace, TurnResult
from app.streamlit_app import history_for_next_turn, playlists_from, to_turn


def _result(**overrides) -> TurnResult:
    defaults = dict(
        answer="Your mood peaked in June.",
        traces=[
            ToolTrace(
                tool="get_mood_trends",
                arguments={"granularity": "month"},
                ok=True,
                elapsed_ms=12.4,
                summary="Brightest mood was 2026-06",
            )
        ],
        messages=[
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "how did my mood shift?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_mood_trends", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": json.dumps({"summary": "ok", "rows": [{"period": "2026-06"}]}),
            },
            {"role": "assistant", "content": "Your mood peaked in June."},
        ],
    )
    defaults.update(overrides)
    return TurnResult(**defaults)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_turn_flattens_the_trace_for_display():
    turn = to_turn("how did my mood shift?", _result())

    assert turn["question"] == "how did my mood shift?"
    assert turn["answer"] == "Your mood peaked in June."
    assert turn["error"] is None
    assert turn["traces"] == [
        {
            "tool": "get_mood_trends",
            "arguments": {"granularity": "month"},
            "ok": True,
            "elapsed_ms": 12.4,
            "summary": "Brightest mood was 2026-06",
            "error": None,
        }
    ]


def test_turn_carries_an_error_through():
    turn = to_turn("q", TurnResult(answer="", error="Sarvam returned 401: the API key was rejected."))
    assert turn["error"].startswith("Sarvam returned 401")
    assert turn["answer"] == ""
    assert turn["traces"] == []


def test_playlists_are_recovered_from_the_tool_messages():
    messages = [
        {"role": "tool", "content": json.dumps({"tracks": [{"track_name": "Paper Letters"}], "name": "Chill mix"})},
        {"role": "tool", "content": json.dumps({"rows": [{"period": "2026-06"}]})},
        {"role": "assistant", "content": "not a tool message"},
    ]
    found = playlists_from(messages)
    assert len(found) == 1
    assert found[0]["name"] == "Chill mix"


def test_playlists_ignores_malformed_tool_content():
    assert playlists_from([{"role": "tool", "content": "ERROR: bad mood"}]) == []
    assert playlists_from([{"role": "tool", "content": None}]) == []


def test_history_drops_the_system_prompt():
    stored = history_for_next_turn(_result().messages)
    assert all(message["role"] != "system" for message in stored)
    assert len(stored) == 4


def test_history_keeps_the_tool_turns_for_continuity():
    stored = history_for_next_turn(_result().messages)
    assert any(message["role"] == "tool" for message in stored)
    assert stored[-1]["content"] == "Your mood peaked in June."


# ---------------------------------------------------------------------------
# The page itself
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_app_renders_headlessly_and_fills_the_sidebar(loaded_dataset):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    # Relative paths resolve against this file, so give it the absolute path.
    script = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(script), default_timeout=60).run()

    assert not app.exception, f"the page raised: {app.exception}"
    assert app.title[0].value == "Your listening, analysed"

    # The sidebar reads its numbers from get_dataset_overview over MCP, so the
    # fixture's 12 plays must show up there.
    metrics = {metric.label: metric.value for metric in app.sidebar.metric}
    assert metrics["Plays"] == "12"
    assert metrics["Tracks"] == "20"

    # The chat box exists and the example prompts are offered.
    assert app.chat_input
    captions = " ".join(caption.value for caption in app.sidebar.caption)
    assert "mood shift" in captions
