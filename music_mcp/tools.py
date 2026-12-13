"""The MCP tool surface.

Twelve functions, each one a thin translation layer: validate the arguments,
call exactly one library function, shape the payload, and make the call
traceable. No analysis logic lives here -- that is what makes these functions
directly testable without an MCP server or a model in the loop.

Three conventions hold across every tool
----------------------------------------
**One envelope.** ``{"summary": str, ...data, "meta": {...}}``. The summary is a
sentence the model can quote when asked "why"; the arrays are what it reasons
over. Payloads are capped by ``config.MAX_TOOL_ROWS``.

**Errors are actionable.** Expected failures raise ``ToolError``, whose message
MCP forwards verbatim to the client (a plain exception would be flattened to
"Error executing tool X" and lose the detail). Every message says what was
wrong *and* what the valid options are, so the model can retry instead of
apologising.

**Every call is traced.** Each payload carries ``meta.trace`` -- the tool name,
the arguments actually used, how long it took, how many rows came back -- and
the same record goes to the logger, so a reasoning trail can be reconstructed
after the fact. See :func:`_trace`.
"""

from __future__ import annotations

import logging
import time
from enum import StrEnum
from typing import Any, Literal

import pandas as pd
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from . import analytics, config, data, playlist, trends

log = logging.getLogger("music_mcp.tools")


# ---------------------------------------------------------------------------
# Constrained vocabularies
#
# These are Literals rather than plain ``str`` on purpose: MCP turns them into
# JSON-Schema enums, so the model physically cannot pass "fortnight" and get a
# confusing runtime error three layers down.
# ---------------------------------------------------------------------------

Granularity = Literal["week", "month", "quarter", "year"]

MoodName = Literal[
    "chill",
    "focus",
    "mellow",
    "happy",
    "energetic",
    "workout",
    "party",
    "melancholy",
    "sad",
    "late-night",
    "commute",
]

SkipDimension = Literal[
    "month", "week", "quarter", "year", "genre", "artist", "time_of_day", "device", "source", "weekday"
]

DatasetName = Literal["listening_history", "global_trends"]

MetricName = Literal["count", "mean", "sum", "median", "max", "min", "nunique"]

class AggregateColumn(StrEnum):
    """Columns ``run_aggregate_query`` will accept.

    An ``StrEnum`` rather than a ``Literal`` on purpose: the vocabulary appears
    in three places (the filter model, ``column`` and ``group_by``), and a named
    type is emitted once in the schema's ``$defs`` and referenced by ``$ref``.
    Inlining it three times cost ~300 tokens on every request.
    """

    # listening history
    genre = "genre"
    artist = "artist"
    track_id = "track_id"
    track_name = "track_name"
    time_of_day = "time_of_day"
    device = "device"
    source = "source"
    weekday = "weekday"
    month = "month"
    quarter = "quarter"
    year = "year"
    hour = "hour"
    skipped = "skipped"
    completed = "completed"
    energy = "energy"
    valence = "valence"
    bpm = "bpm"
    danceability = "danceability"
    acousticness = "acousticness"
    minutes_played = "minutes_played"
    # catalogue
    popularity = "popularity"
    chart_rank = "chart_rank"
    trend = "trend"
    rank_change = "rank_change"
    weeks_on_chart = "weeks_on_chart"
    primary_market = "primary_market"
    release_year = "release_year"
    instrumentalness = "instrumentalness"

FilterOperator = Literal["==", "!=", ">", ">=", "<", "<=", "in", "not in"]


class ColumnFilter(BaseModel):
    """One filter condition.

    The model chooses the *operator*; the schema fixes everything else, so an
    unknown column, an unknown operator or a stray key is rejected by
    validation before any code runs.
    """

    model_config = ConfigDict(extra="forbid")

    column: AggregateColumn = Field(description="column to test")
    operator: FilterOperator = Field(description="comparison to apply")
    value: str | float | list[str] = Field(
        description="a single value, or a list when the operator is 'in' / 'not in'"
    )


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


def _load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both sheets, turning a data problem into a message the model can act on."""
    try:
        return data.load_plays(), data.load_catalogue()
    except data.DatasetError as exc:
        raise ToolError(str(exc)) from exc


def _trace(tool: str, arguments: dict[str, Any], started: float, **extra: Any) -> dict[str, Any]:
    """Record one tool call and return the copy that goes into the payload.

    Logged at INFO so a run leaves a readable trail:

        tool_call {"tool": "create_playlist", "arguments": {...}, "elapsed_ms": 18.4, "tracks": 20}

    Set ``MUSIC_TRACE_FILE`` to also write these lines to a file for debugging.
    """
    record = {
        "tool": tool,
        "arguments": {k: v for k, v in arguments.items() if v is not None},
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        **extra,
    }
    log.info("tool_call %s", record)
    return record


def _finish(result: dict[str, Any], tool: str, arguments: dict[str, Any], started: float,
            rows: int = 0, **extra: Any) -> dict[str, Any]:
    """Attach the trace to a payload and hand it back."""
    result.setdefault("meta", {})
    result["meta"]["trace"] = _trace(tool, arguments, started, rows=rows, **extra)
    return result


def _rows(result: dict[str, Any], key: str = "rows") -> int:
    return len(result.get(key) or [])


def _check_range(start: str | None, end: str | None) -> None:
    """Reject a reversed or unparseable range before it produces a confusing empty answer."""
    for label, value in (("start", start), ("end", end)):
        if value is None:
            continue
        try:
            data.to_ist(value)
        except (ValueError, TypeError) as exc:
            raise ToolError(
                f"{label}={value!r} is not a date I can parse. Use YYYY-MM-DD, "
                f"e.g. {label}='2026-03-01'."
            ) from exc
    if start and end and data.to_ist(start) > data.to_ist(end):
        raise ToolError(f"start ({start}) is after end ({end}). Swap them or widen the range.")


# ---------------------------------------------------------------------------
# 1. Orientation
# ---------------------------------------------------------------------------


def get_dataset_overview() -> dict[str, Any]:
    """Describe both spreadsheets: row counts, date range, columns, genres, how much of the
    listening history matches the catalogue, and which vocabularies the other tools accept.

    Call this first when you don't know what the data contains.
    """
    started = time.perf_counter()
    plays, catalogue = _load()

    coverage = data.coverage_report(plays, catalogue)
    bounds = data.date_bounds(plays)
    features = data.available_features(plays)

    genres = sorted(set(plays["genre"].dropna()) | set(catalogue["genre"].dropna()))
    missing_features = [name for name, present in features.items() if not present]

    summary = (
        f"Two spreadsheets. Listening history: {len(plays):,} plays from "
        f"{bounds['first_play']} to {bounds['last_play']} ({bounds['months_covered']} months), "
        f"{plays['track_id'].nunique()} distinct tracks by {plays['artist'].nunique()} artists, "
        f"{coverage['share_of_plays_matched']:.1%} of plays matched to the catalogue. "
        f"Global trends: {len(catalogue):,} tracks across {catalogue['genre'].nunique()} genres, "
        f"{int(catalogue['chart_rank'].notna().sum())} currently charted. "
        f"Overall skip rate {plays['skipped'].mean():.1%}."
    )
    if missing_features:
        summary += (
            f" Note: this history has no usable {', '.join(missing_features)} column, so "
            f"mood analysis will be limited."
        )

    payload = {
        "summary": summary,
        "listening_history": {
            "rows": int(len(plays)),
            "date_range": bounds,
            "columns": [c for c in plays.columns],
            "genres": int(plays["genre"].nunique()),
            "artists": int(plays["artist"].nunique()),
        },
        "global_trends": {
            "rows": int(len(catalogue)),
            "columns": [c for c in catalogue.columns],
            "charted_tracks": int(catalogue["chart_rank"].notna().sum()),
            "chart_snapshot": (
                str(catalogue["snapshot_date"].dropna().iloc[0])
                if "snapshot_date" in catalogue.columns and catalogue["snapshot_date"].notna().any()
                else None
            ),
        },
        "coverage": coverage,
        "features_available": features,
        "genres": genres,
        "moods": sorted(config.MOOD_PRESETS),
        "granularities": ["week", "month", "quarter", "year"],
    }
    return _finish(payload, "get_dataset_overview", {}, started)


# ---------------------------------------------------------------------------
# 2-7. Single-sheet analysis
# ---------------------------------------------------------------------------


def get_period_summary(
    granularity: Granularity = "month",
    start: str | None = None,
    end: str | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Plays, hours, unique tracks and artists, skip rate and mean audio features per period.

    Answers "how much did I listen in March", "which week was my heaviest".
    """
    started = time.perf_counter()
    _check_range(start, end)
    plays, _ = _load()
    result = analytics.summarise_periods(plays, granularity, start, end, top_n)
    return _finish(result, "get_period_summary",
                   {"granularity": granularity, "start": start, "end": end}, started,
                   rows=_rows(result))


def get_mood_trends(
    granularity: Granularity = "month",
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """How valence, energy and tempo move over time, with the change against the previous
    period and a flag on notable shifts.

    Answers "did my taste get darker this year", "when was I happiest".
    """
    started = time.perf_counter()
    _check_range(start, end)
    plays, _ = _load()
    result = analytics.mood_trend(plays, granularity, start, end)
    return _finish(result, "get_mood_trends",
                   {"granularity": granularity, "start": start, "end": end}, started,
                   rows=_rows(result), shifts=result.get("meta", {}).get("notable_shifts"))


def get_skip_analysis(
    group_by: SkipDimension = "month",
    granularity: Granularity = "month",
    start: str | None = None,
    end: str | None = None,
    top_n: int = 15,
    min_plays: int = 3,
) -> dict[str, Any]:
    """Skip rate broken down by period, genre, artist, time of day, device or source, with
    spikes flagged where the rate jumps above the baseline.

    Answers "why did I skip so much in February", "which genre do I abandon".
    """
    started = time.perf_counter()
    _check_range(start, end)
    plays, _ = _load()
    result = analytics.skip_rates(plays, group_by, granularity, start, end, top_n, min_plays)
    return _finish(result, "get_skip_analysis",
                   {"group_by": group_by, "start": start, "end": end}, started,
                   rows=_rows(result), flagged=result.get("meta", {}).get("flagged"))


def get_time_of_day_profile(start: str | None = None, end: str | None = None) -> dict[str, Any]:
    """Listening by hour and by part of day, split weekday versus weekend: plays, skip rate,
    energy and the dominant genre per slot.

    Answers "what do I listen to late at night", "are weekends louder".
    """
    started = time.perf_counter()
    _check_range(start, end)
    plays, _ = _load()
    result = analytics.time_of_day_profile(plays, start, end)
    return _finish(result, "get_time_of_day_profile", {"start": start, "end": end}, started,
                   rows=_rows(result))


def get_genre_drift(
    granularity: Granularity = "month",
    start: str | None = None,
    end: str | None = None,
    top_n: int = 8,
) -> dict[str, Any]:
    """Genre share of listening per period, plus which genres gained or lost share between the
    first and second half of the range.

    Answers "is my taste narrowing", "when did I stop listening to metal".
    """
    started = time.perf_counter()
    _check_range(start, end)
    plays, _ = _load()
    result = analytics.genre_drift(plays, granularity, start, end, top_n)
    return _finish(result, "get_genre_drift",
                   {"granularity": granularity, "start": start, "end": end}, started,
                   rows=_rows(result))


def get_artist_affinity(days: int = 90, top_n: int = 10) -> dict[str, Any]:
    """Favourite artists and genres ranked by completion-weighted affinity rather than raw play
    count, so a track you keep skipping doesn't count as a favourite.

    Answers "who do I actually listen to", "what are my top artists this quarter".
    """
    started = time.perf_counter()
    plays, _ = _load()
    result = analytics.artist_affinity(plays, days, top_n)
    return _finish(result, "get_artist_affinity", {"days": days, "top_n": top_n}, started,
                   rows=_rows(result))


# ---------------------------------------------------------------------------
# 8-9. Cross-sheet
# ---------------------------------------------------------------------------


def compare_taste_with_charts(days: int = 90, top_n: int = 10) -> dict[str, Any]:
    """Compare the listener's genre mix and popularity against the global chart snapshot: which
    genres they over- and under-index on, and how chart-driven their taste is.

    Answers "am I a chart follower", "how does my taste differ from what's big".
    """
    started = time.perf_counter()
    plays, catalogue = _load()
    result = trends.compare_taste_with_charts(plays, catalogue, days, top_n)
    return _finish(result, "compare_taste_with_charts", {"days": days, "top_n": top_n}, started,
                   rows=_rows(result))


def find_trending_matches(
    mood: MoodName | None = None,
    genre: str | None = None,
    target_energy: float | None = None,
    target_valence: float | None = None,
    exclude_recent_days: int = config.DEFAULT_EXCLUDE_RECENT_DAYS,
    top_n: int = 20,
) -> dict[str, Any]:
    """Search the global catalogue for tracks matching a mood or audio profile, annotated with
    chart rank, popularity and trend direction. Returns ranked candidates, not a playlist.

    Answers "what's trending that fits my taste", "find me something like what I play at night".
    """
    started = time.perf_counter()
    plays, catalogue = _load()

    if mood is not None:
        try:
            config.mood_preset(mood)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    ranked, search_meta = trends.find_candidates(
        plays,
        catalogue,
        mood=mood,
        genre=genre,
        target_energy=target_energy,
        target_valence=target_valence,
        exclude_recent_days=exclude_recent_days,
        top_n=min(top_n, config.MAX_TOOL_ROWS),
    )

    columns = [c for c in (
        "track_id", "track_name", "artist", "genre", "bpm", "energy", "valence",
        "popularity", "chart_rank", "trend", "weeks_on_chart", "score", "similarity",
    ) if c in ranked.columns]

    payload = {
        "summary": trends.describe_candidates(ranked, search_meta),
        "candidates": data.rows_or_empty(ranked[columns]) if columns else [],
        "meta": {"search": search_meta, "features_available": data.available_features(plays)},
    }
    return _finish(payload, "find_trending_matches",
                   {"mood": mood, "genre": genre, "target_energy": target_energy,
                    "target_valence": target_valence, "exclude_recent_days": exclude_recent_days},
                   started, rows=len(payload["candidates"]))


# ---------------------------------------------------------------------------
# 10. Playlist
# ---------------------------------------------------------------------------

#: What a playlist row carries. Deliberately compact: the reason string is the
#: justification, and per-track audio numbers would cost ~1,200 tokens in every
#: later turn without helping the model explain a pick.
COMPACT_TRACK_FIELDS = ("position", "track_id", "track_name", "artist", "genre", "chart_rank", "reason")


def create_playlist(
    mood: MoodName | None = None,
    length: int = 20,
    name: str | None = None,
    target_energy: float | None = None,
    target_valence: float | None = None,
    exclude_recent_days: int = config.DEFAULT_EXCLUDE_RECENT_DAYS,
    exclude_tracks: list[str] | None = None,
    max_per_artist: int = 1,
    max_per_genre: int = 3,
    min_popularity: float = 0,
    seed: int = 7,
) -> dict[str, Any]:
    """Build a personalised, non-repetitive playlist by matching the listening profile against
    the global catalogue.

    Guarantees: no track appears twice, nothing played within `exclude_recent_days` is
    included, `exclude_tracks` is honoured (use it to chain playlists without repeats), and
    per-artist / per-genre caps are respected. The list is ordered as an energy arc.
    """
    started = time.perf_counter()

    # Fail loudly rather than truncate: silently dropping ids would re-admit a
    # track the caller asked to exclude.
    if exclude_tracks and len(exclude_tracks) > config.MAX_EXCLUDE_TRACKS:
        raise ToolError(
            f"exclude_tracks accepts at most {config.MAX_EXCLUDE_TRACKS} ids, got "
            f"{len(exclude_tracks)}. Pass the previous playlist's ids, not the whole library."
        )

    plays, catalogue = _load()

    if mood is not None:
        try:
            config.mood_preset(mood)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    result = playlist.create_playlist(
        plays,
        catalogue,
        mood=mood,
        length=length,
        name=name,
        target_energy=target_energy,
        target_valence=target_valence,
        exclude_recent_days=exclude_recent_days,
        exclude_tracks=exclude_tracks or (),
        max_per_artist=max_per_artist,
        max_per_genre=max_per_genre,
        min_popularity=min_popularity,
        seed=seed,
    )

    compact = [
        {field: track.get(field) for field in COMPACT_TRACK_FIELDS}
        for track in result.get("tracks", [])
    ]
    payload = {
        "summary": result["summary"],
        "name": result.get("name"),
        "seed": result.get("seed"),
        "tracks": compact,
        "meta": result.get("meta", {}),
    }
    return _finish(payload, "create_playlist",
                   {"mood": mood, "length": length, "exclude_recent_days": exclude_recent_days,
                    "max_per_artist": max_per_artist, "max_per_genre": max_per_genre, "seed": seed},
                   started, rows=len(compact))


# ---------------------------------------------------------------------------
# 11. The catalogue itself
# ---------------------------------------------------------------------------


def get_global_trends(top_n: int = 10) -> dict[str, Any]:
    """Describe the global catalogue: which genres carry the chart weight, how popularity is
    distributed, how many tracks are climbing or falling, and the biggest movers.

    The catalogue is a SINGLE weekly snapshot, so this describes one moment rather than a
    trend over time. Use it for "what's big right now", not "how did the charts change".
    """
    started = time.perf_counter()
    _, catalogue = _load()
    result = trends.global_snapshot(catalogue, top_n=min(top_n, config.MAX_TOOL_ROWS))
    return _finish(
        result,
        "get_global_trends",
        {"top_n": top_n},
        started,
        rows=len(result.get("genres", [])),
        snapshot=result.get("snapshot_date"),
    )


# ---------------------------------------------------------------------------
# 12. Escape hatch
# ---------------------------------------------------------------------------

_NUMERIC_OPERATORS = {">", ">=", "<", "<="}


def _apply_filter(frame: pd.DataFrame, condition: ColumnFilter, dataset: str) -> pd.DataFrame:
    """Apply one validated filter. The operator is the model's choice; the column
    and operator vocabularies are fixed by the schema."""
    column_name = str(condition.column)
    if column_name not in frame.columns:
        available = ", ".join(sorted(frame.columns))
        raise ToolError(
            f"{dataset} has no column {column_name!r}. Available columns: {available}."
        )

    series = frame[column_name]
    operator = condition.operator

    if operator in {"in", "not in"}:
        wanted = condition.value if isinstance(condition.value, list) else [condition.value]
        mask = series.astype(str).isin([str(v) for v in wanted])
        return frame[mask if operator == "in" else ~mask]

    if operator in _NUMERIC_OPERATORS:
        numeric = pd.to_numeric(series, errors="coerce")
        try:
            threshold = float(condition.value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ToolError(
                f"operator {operator!r} needs a numeric value, got {condition.value!r}."
            ) from exc
        comparisons = {
            ">": numeric > threshold,
            ">=": numeric >= threshold,
            "<": numeric < threshold,
            "<=": numeric <= threshold,
        }
        return frame[comparisons[operator].fillna(False)]

    equal = series.astype(str) == str(condition.value)
    return frame[equal if operator == "==" else ~equal]


def run_aggregate_query(
    dataset: DatasetName,
    metric: MetricName,
    column: AggregateColumn | None = None,
    group_by: AggregateColumn | None = None,
    filters: list[ColumnFilter] | None = None,
    top_n: int = 20,
) -> dict[str, Any]:
    """Safe declarative fallback for questions the other ten tools don't cover: one metric
    aggregated by one dimension, with optional filters.

    No SQL and no arbitrary code -- the column and operator vocabularies are fixed by the
    schema, so a bad request is rejected before it runs.
    """
    started = time.perf_counter()
    plays, catalogue = _load()
    frame = plays if str(dataset) == "listening_history" else catalogue

    applied = [f.model_dump() for f in (filters or [])]
    for condition in filters or []:
        frame = _apply_filter(frame, condition, dataset)

    if metric != "count":
        if column is None:
            raise ToolError(f"metric {metric!r} needs a column to aggregate.")
        if str(column) not in frame.columns:
            available = ", ".join(sorted(frame.columns))
            raise ToolError(
                f"{dataset} has no column {str(column)!r}. Available columns: {available}."
            )

    if group_by is not None and str(group_by) not in frame.columns:
        available = ", ".join(sorted(frame.columns))
        raise ToolError(
            f"{dataset} has no column {str(group_by)!r} to group by. "
            f"Available columns: {available}."
        )

    if frame.empty:
        return _finish(
            {
                "summary": f"No rows in {dataset} matched those filters, so there is nothing to "
                           f"aggregate. Loosen the filters or widen the range.",
                "rows": [],
                "meta": {"dataset": dataset, "metric": metric, "filters": applied,
                         "rows_scanned": 0},
            },
            "run_aggregate_query", {"dataset": dataset, "metric": metric}, started,
            rows=0, rows_scanned=0,
        )

    if metric == "count":
        if group_by:
            computed = frame.groupby(group_by, observed=True).size().rename("value")
        else:
            computed = pd.Series({"all_rows": len(frame)}).rename("value")
    else:
        # Never mutate the cached frame: assign returns a new one.
        if metric in {"mean", "sum", "median"}:
            frame = frame.assign(**{column: pd.to_numeric(frame[column], errors="coerce")})
        if group_by:
            computed = frame.groupby(group_by, observed=True)[column].agg(metric).rename("value")
        else:
            computed = pd.Series({column: getattr(frame[column], metric)()}).rename("value")

    computed = computed.dropna().sort_values(ascending=False)
    label = group_by or "total"
    value_label = metric if metric != "count" else "rows"
    table = computed.head(min(top_n, config.MAX_TOOL_ROWS)).reset_index()
    table.columns = [label, value_label]

    # Name the leader before re-ordering chronologically, so "highest is X" means
    # the largest value rather than the earliest month.
    leader_label = table.iloc[0][label] if not table.empty else None
    leader_value = table.iloc[0][value_label] if not table.empty else None
    if group_by in {"month", "quarter", "year", "week"}:
        table = table.sort_values(label)

    rows = data.rows_or_empty(table)
    filters_note = (
        " with " + ", ".join(f"{f['column']} {f['operator']} {f['value']}" for f in applied)
        if applied
        else ""
    )
    summary = (
        f"{metric} of {column or 'rows'} by {group_by or 'the whole dataset'}{filters_note}: "
        f"{len(rows)} group(s) over {len(frame):,} matching rows. "
    )
    if leader_label is not None:
        summary += f"Highest is {leader_label} at {leader_value}."

    payload = {
        "summary": summary,
        "rows": rows,
        "meta": {"dataset": dataset, "metric": metric, "column": column, "group_by": group_by,
                 "filters": applied, "rows_scanned": int(len(frame))},
    }
    return _finish(payload, "run_aggregate_query",
                   {"dataset": dataset, "metric": metric, "column": column, "group_by": group_by},
                   started, rows=len(rows), rows_scanned=int(len(frame)))


#: The registry the server iterates over. Order is the order the model sees.
TOOLS = (
    get_dataset_overview,
    get_period_summary,
    get_mood_trends,
    get_skip_analysis,
    get_time_of_day_profile,
    get_genre_drift,
    get_artist_affinity,
    compare_taste_with_charts,
    find_trending_matches,
    create_playlist,
    get_global_trends,
    run_aggregate_query,
)
