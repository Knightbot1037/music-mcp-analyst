"""The tool surface: payload shape, error messages, filters, and the real wire.

Two layers of testing:

* direct calls against the fixture dataset (fast, most of the coverage)
* one genuine stdio roundtrip, marked ``slow``, which proves the registration
  and the transport work -- the only thing a direct call can't prove.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import get_args

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from music_mcp import config, data, tools

# ---------------------------------------------------------------------------
# The registry and the vocabularies
# ---------------------------------------------------------------------------


def test_registry_holds_twelve_unique_callables():
    assert len(tools.TOOLS) == 12
    names = [fn.__name__ for fn in tools.TOOLS]
    assert len(names) == len(set(names))
    assert all(callable(fn) for fn in tools.TOOLS)


def test_mood_literal_matches_the_config_presets():
    # The schema enum and the presets must not drift apart.
    assert set(get_args(tools.MoodName)) == set(config.MOOD_PRESETS)


def test_every_tool_declares_a_docstring_for_the_model():
    for fn in tools.TOOLS:
        assert fn.__doc__ and len(fn.__doc__.strip()) > 40, fn.__name__


def test_filter_model_forbids_unknown_keys():
    with pytest.raises(ValidationError):
        tools.ColumnFilter(column="energy", operator=">", value=0.5, sneaky=1)


def test_filter_model_rejects_an_unknown_operator():
    with pytest.raises(ValidationError):
        tools.ColumnFilter(column="energy", operator="~=", value=0.5)


# ---------------------------------------------------------------------------
# Every tool answers with the same envelope
# ---------------------------------------------------------------------------


def _assert_envelope(payload: dict, tool_name: str) -> None:
    assert isinstance(payload, dict)
    assert isinstance(payload.get("summary"), str) and payload["summary"], tool_name
    trace = payload.get("meta", {}).get("trace", {})
    assert trace.get("tool") == tool_name, f"{tool_name} did not record its trace"
    assert "elapsed_ms" in trace
    json.dumps(payload)  # must be serialisable


def test_all_tools_return_the_shared_envelope(loaded_dataset):
    calls = {
        "get_dataset_overview": lambda: tools.get_dataset_overview(),
        "get_period_summary": lambda: tools.get_period_summary(),
        "get_mood_trends": lambda: tools.get_mood_trends(),
        "get_skip_analysis": lambda: tools.get_skip_analysis(),
        "get_time_of_day_profile": lambda: tools.get_time_of_day_profile(),
        "get_genre_drift": lambda: tools.get_genre_drift(),
        "get_artist_affinity": lambda: tools.get_artist_affinity(days=90),
        "compare_taste_with_charts": lambda: tools.compare_taste_with_charts(days=90),
        "find_trending_matches": lambda: tools.find_trending_matches(exclude_recent_days=0),
        "create_playlist": lambda: tools.create_playlist(length=5, exclude_recent_days=0),
        "get_global_trends": lambda: tools.get_global_trends(),
        "run_aggregate_query": lambda: tools.run_aggregate_query(
            dataset="listening_history", metric="count", group_by="genre"
        ),
    }
    assert set(calls) == {fn.__name__ for fn in tools.TOOLS}
    for name, call in calls.items():
        _assert_envelope(call(), name)


def test_overview_lists_the_vocabularies_the_model_needs(loaded_dataset):
    payload = tools.get_dataset_overview()
    assert payload["listening_history"]["rows"] == 12
    assert payload["global_trends"]["rows"] == 20
    assert "chill" in payload["moods"]
    assert payload["granularities"] == ["week", "month", "quarter", "year"]
    assert "lo-fi" in payload["genres"]
    assert payload["coverage"]["plays"] == 12


# ---------------------------------------------------------------------------
# Compact playlist payload
# ---------------------------------------------------------------------------


def test_playlist_rows_are_compact_but_explain_themselves(loaded_dataset):
    payload = tools.create_playlist(length=6, exclude_recent_days=0, seed=1)
    assert payload["tracks"], "expected some tracks"
    for track in payload["tracks"]:
        assert set(track) == set(tools.COMPACT_TRACK_FIELDS)
        assert track["reason"], "every track must justify itself"
    # The heavy audio features stay out of the payload.
    assert "energy" not in payload["tracks"][0]
    assert "score" not in payload["tracks"][0]


def test_playlist_keeps_its_meta_for_explanation(loaded_dataset):
    payload = tools.create_playlist(length=6, exclude_recent_days=0, seed=1)
    assert payload["meta"]["targets"]["source"] in {"mood", "explicit", "profile"}
    assert "distinct_genres" in payload["meta"]
    assert payload["meta"]["trace"]["rows"] == len(payload["tracks"])


# ---------------------------------------------------------------------------
# Errors the model can act on
# ---------------------------------------------------------------------------


def test_unknown_mood_lists_the_valid_ones(loaded_dataset):
    with pytest.raises(ToolError) as excinfo:
        tools.create_playlist(mood="interpretive-jazz-hands")
    message = str(excinfo.value)
    assert "chill" in message and "late-night" in message


def test_reversed_date_range_is_rejected_with_the_values(loaded_dataset):
    with pytest.raises(ToolError) as excinfo:
        tools.get_period_summary(start="2026-03-01", end="2026-01-01")
    assert "after" in str(excinfo.value)


def test_unparseable_date_says_what_format_to_use(loaded_dataset):
    with pytest.raises(ToolError) as excinfo:
        tools.get_mood_trends(start="last tuesday")
    assert "YYYY-MM-DD" in str(excinfo.value)


def test_missing_dataset_becomes_a_tool_error(dataset_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_DATA_DIR", str(tmp_path / "empty"))
    data.reset_cache()
    with pytest.raises(ToolError) as excinfo:
        tools.get_dataset_overview()
    assert "listening_history.csv" in str(excinfo.value)


def test_aggregate_names_the_available_columns(loaded_dataset):
    with pytest.raises(ToolError) as excinfo:
        tools.run_aggregate_query(
            dataset="listening_history", metric="mean", column="popularity"
        )
    assert "popularity" in str(excinfo.value)
    assert "energy" in str(excinfo.value)  # the suggestion lists real columns


def test_aggregate_requires_a_column_for_non_count_metrics(loaded_dataset):
    with pytest.raises(ToolError) as excinfo:
        tools.run_aggregate_query(dataset="listening_history", metric="mean")
    assert "needs a column" in str(excinfo.value)


# ---------------------------------------------------------------------------
# The declarative fallback
# ---------------------------------------------------------------------------


def test_aggregate_counts_by_genre(loaded_dataset):
    payload = tools.run_aggregate_query(
        dataset="listening_history", metric="count", group_by="genre"
    )
    counts = {row["genre"]: row["rows"] for row in payload["rows"]}
    assert counts == {"house": 4, "lo-fi": 4, "metal": 4}


def test_aggregate_means_a_column_by_genre(loaded_dataset):
    payload = tools.run_aggregate_query(
        dataset="listening_history", metric="mean", column="energy", group_by="genre"
    )
    means = {row["genre"]: row["mean"] for row in payload["rows"]}
    assert means["lo-fi"] == pytest.approx(0.2, abs=1e-3)
    assert means["house"] == pytest.approx(0.6, abs=1e-3)


def test_aggregate_applies_a_numeric_filter(loaded_dataset):
    payload = tools.run_aggregate_query(
        dataset="listening_history",
        metric="count",
        group_by="genre",
        filters=[tools.ColumnFilter(column="energy", operator=">", value=0.5)],
    )
    assert [row["genre"] for row in payload["rows"]] == ["house"]
    assert payload["meta"]["rows_scanned"] == 4


def test_aggregate_applies_an_in_filter(loaded_dataset):
    payload = tools.run_aggregate_query(
        dataset="listening_history",
        metric="count",
        group_by="genre",
        filters=[tools.ColumnFilter(column="genre", operator="in", value=["lo-fi", "metal"])],
    )
    assert {row["genre"] for row in payload["rows"]} == {"lo-fi", "metal"}


def test_aggregate_on_the_catalogue(loaded_dataset):
    payload = tools.run_aggregate_query(
        dataset="global_trends", metric="mean", column="popularity", group_by="genre"
    )
    assert payload["meta"]["rows_scanned"] == 20
    assert payload["rows"]


def test_aggregate_time_grouping_comes_back_chronologically(loaded_dataset):
    payload = tools.run_aggregate_query(
        dataset="listening_history", metric="count", group_by="month"
    )
    assert [row["month"] for row in payload["rows"]] == ["2026-01", "2026-02", "2026-03"]


def test_aggregate_with_filters_that_match_nothing_explains_itself(loaded_dataset):
    payload = tools.run_aggregate_query(
        dataset="listening_history",
        metric="count",
        group_by="genre",
        filters=[tools.ColumnFilter(column="energy", operator=">", value=5)],
    )
    assert payload["rows"] == []
    assert "nothing to aggregate" in payload["summary"]


def test_aggregate_does_not_corrupt_the_cached_frame(loaded_dataset):
    before = data.load_plays()["energy"].dtype
    tools.run_aggregate_query(
        dataset="listening_history", metric="mean", column="energy", group_by="genre"
    )
    assert data.load_plays()["energy"].dtype == before


# ---------------------------------------------------------------------------
# The real wire
# ---------------------------------------------------------------------------


def _server_parameters() -> StdioServerParameters:
    """Spawn the server the way the chat app will.

    ``stdio_client`` passes only a whitelist of environment variables to the
    child (HOME, PATH, USER, ...), so anything the server needs has to be
    forwarded explicitly -- including MUSIC_DATA_DIR for an uploaded dataset.
    """
    pythonpath = [str(config.REPO_ROOT)]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])

    env = {"PYTHONPATH": os.pathsep.join(pythonpath)}
    for key in ("PYTHONUSERBASE", "MUSIC_DATA_DIR", "MUSIC_LOG_LEVEL"):
        if key in os.environ:
            env[key] = os.environ[key]

    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "music_mcp.server"],
        env=env,
        cwd=str(config.REPO_ROOT),
    )


@pytest.mark.slow
def test_stdio_roundtrip_lists_and_calls(loaded_dataset):
    async def scenario():
        params = _server_parameters()
        with open(os.devnull, "w") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    listed = await session.list_tools()
                    names = {tool.name for tool in listed.tools}
                    assert names == {fn.__name__ for fn in tools.TOOLS}

                    # Literal type hints must arrive as JSON-Schema enums.
                    period = next(t for t in listed.tools if t.name == "get_period_summary")
                    granularity = period.input_schema["properties"]["granularity"]
                    assert granularity["enum"] == ["week", "month", "quarter", "year"]

                    result = await session.call_tool("get_dataset_overview", {})
                    assert not result.is_error
                    payload = json.loads(result.content[0].text)
                    assert payload["listening_history"]["rows"] == 12

                    failed = await session.call_tool("create_playlist", {"mood": "nonsense"})
                    assert failed.is_error
                    assert "chill" in failed.content[0].text

                    return payload

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# The catalogue tool
# ---------------------------------------------------------------------------


def test_global_trends_describes_the_snapshot(loaded_dataset):
    payload = tools.get_global_trends()
    assert payload["snapshot_date"] is None or isinstance(payload["snapshot_date"], str)
    assert payload["totals"]["catalogue_tracks"] == 20
    # 3 played tracks carry a rank, plus 6 of the 8 unplayed ones.
    assert payload["totals"]["charted_tracks"] == 9
    assert payload["meta"]["is_snapshot"] is True
    assert "single snapshot" in payload["summary"]


def test_global_trends_reports_movement(loaded_dataset):
    payload = tools.get_global_trends()
    assert payload["totals"]["rising_tracks"] >= 1
    assert payload["totals"]["falling_tracks"] >= 1
    climbers = {row["track_name"] for row in payload["top_climbers"]}
    assert climbers  # trk_102 climbed 20 places


def test_global_trends_caps_the_rows_it_returns(loaded_dataset):
    payload = tools.get_global_trends(top_n=2)
    assert len(payload["genres"]) <= 2
    assert len(payload["top_climbers"]) <= 2


# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------


def test_absurd_exclusion_list_is_rejected_not_truncated(loaded_dataset):
    with pytest.raises(ToolError) as excinfo:
        tools.create_playlist(length=5, exclude_tracks=[f"trk_{i}" for i in range(500)])
    assert "at most" in str(excinfo.value)
