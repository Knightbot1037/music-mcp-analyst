"""Loading, renaming, validating and caching the two spreadsheets.

This is the only module in the project that opens a CSV. Everything above it --
analytics, trends, playlist, tools -- receives a pandas frame with a known shape
and never touches the filesystem.

What the two loaders guarantee
------------------------------
``load_plays()``     one row per play, sorted oldest first, with local-time
                     columns derived (date, year, month, week, quarter, hour,
                     weekday, is_weekend, time_of_day) and behaviour columns
                     normalised (skipped / completed as real booleans).

``load_catalogue()`` one row per track, deduplicated on ``track_id``, with
                     ``rank_change`` and ``trend`` derived from the chart
                     columns rather than trusted from the file.

Failures are loud and specific: a missing sheet or column raises
:class:`DatasetError` naming the file, the path, the missing columns and the
headers that *are* there. The MCP layer hands that message straight back to the
model, which is why it is written for a human to act on.

Frames are cached and safe to share: pandas 3 defaults to copy-on-write, so a
caller doing ``frame["x"] = ...`` cannot corrupt the cache.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config, schema

#: All analysis is bucketed in the listener's local timezone. See
#: DESIGN_DECISIONS.md -- one zone, so month boundaries never move.
ANALYSIS_TZ = "Asia/Kolkata"

#: Values that mean "true" in a hand-edited spreadsheet.
_TRUTHY = {"true", "1", "yes", "y", "t"}


class DatasetError(RuntimeError):
    """A spreadsheet is missing, unreadable, or does not match the contract."""


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

#: path -> (mtime_ns, size, frame). Keyed on the file's signature so a
#: regenerated CSV is picked up without restarting the server.
_CACHE: dict[str, tuple[tuple[int, int], pd.DataFrame]] = {}


def reset_cache() -> None:
    """Drop every cached frame. Used by tests and after an upload."""
    _CACHE.clear()


def _cache_key(path: Path) -> str:
    return str(path.resolve())


def _cached_frame(path: Path, build) -> pd.DataFrame:
    # A missing file must reach the loader so it can raise DatasetError with a
    # useful message, rather than blowing up here as FileNotFoundError.
    if not path.exists():
        return build()
    signature = (path.stat().st_mtime_ns, path.stat().st_size)
    key = _cache_key(path)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    frame = build()
    _CACHE[key] = (signature, frame)
    return frame


# ---------------------------------------------------------------------------
# Reading and reshaping
# ---------------------------------------------------------------------------


def _read_table(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise DatasetError(
            f"{label} not found at {path}. "
            f"Generate the sample data with `python scripts/generate_data.py`, "
            f"or point MUSIC_DATA_DIR at the directory holding your own files."
        )
    if path.stat().st_size == 0:
        raise DatasetError(f"{label} at {path} is empty (0 bytes).")

    try:
        # utf-8-sig transparently strips the BOM Excel adds on export.
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetError(
            f"{label} at {path} is not UTF-8 text: {exc}. "
            f"Re-export it as CSV (UTF-8) from your spreadsheet tool."
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise DatasetError(f"{label} at {path} has no header row.") from exc

    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.empty:
        raise DatasetError(f"{label} at {path} has a header but no rows.")
    return frame


def _read_column_map(path: Path) -> dict[str, str]:
    """Optional ``column_map.json``: canonical name -> header in this file."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise DatasetError(f"{path} must be a JSON object of canonical -> source column.")
    return {str(k): str(v) for k, v in raw.items()}


def _rename_and_validate(
    frame: pd.DataFrame,
    *,
    label: str,
    path: Path,
    required: tuple[str, ...],
    optional: tuple[str, ...],
    explicit_map: dict[str, str],
) -> pd.DataFrame:
    """Map the file's headers onto canonical names, or explain what's missing."""
    resolved, missing = schema.resolve_columns(
        frame.columns, required=required, optional=optional, explicit_map=explicit_map
    )

    if missing:
        raise DatasetError(
            f"{label} at {path} is missing required column(s): {', '.join(missing)}. "
            f"Found: {', '.join(map(str, frame.columns))}. "
            f"Rename them, or add a column_map.json next to the file mapping "
            f'canonical -> your header, e.g. {{"{missing[0]}": "your_column_name"}}.'
        )

    renamed = frame.rename(columns=schema.rename_map(resolved))

    # Keep only columns we understand, in a stable order, so a stray extra
    # column in someone's export can't leak into tool payloads.
    keep = [c for c in (*required, *optional) if c in renamed.columns]
    return renamed.loc[:, keep].copy()


def _to_bool(series: pd.Series) -> pd.Series:
    """Accept true/false, 0/1, yes/no and store real booleans."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0)
    return series.astype(str).str.strip().str.lower().isin(_TRUTHY)


def _numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")


# ---------------------------------------------------------------------------
# Shape: the part the rest of the code depends on
# ---------------------------------------------------------------------------


def prepare_plays(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a renamed plays table into the frame every analysis function expects.

    Public so tests (and, later, the upload preview) can build the same shape
    from a handful of hand-written rows without writing a CSV.
    """
    frame = raw.copy()

    if "played_at" not in frame.columns:
        raise DatasetError("plays table has no played_at column")

    try:
        parsed = pd.to_datetime(frame["played_at"], utc=True, format="ISO8601")
    except (ValueError, TypeError):
        try:
            parsed = pd.to_datetime(frame["played_at"], utc=True)
        except (ValueError, TypeError) as exc:
            raise DatasetError(
                f"could not parse played_at as timestamps: {exc}. "
                f"Expected ISO-8601 such as 2026-03-01T19:42:00+05:30."
            ) from exc

    if parsed.isna().all():
        raise DatasetError("every value in played_at failed to parse as a timestamp")

    frame["played_at"] = parsed
    frame["played_at_local"] = frame["played_at"].dt.tz_convert(ANALYSIS_TZ)

    local = frame["played_at_local"].dt
    frame["date"] = local.strftime("%Y-%m-%d")
    frame["year"] = local.year
    frame["month"] = local.strftime("%Y-%m")
    frame["week"] = local.strftime("%G-W%V")
    frame["quarter"] = local.year.astype(str) + "-Q" + local.quarter.astype(str)
    frame["hour"] = local.hour
    frame["weekday"] = local.strftime("%a")
    frame["is_weekend"] = local.day_of_week >= 5

    if "time_of_day" in frame.columns:
        frame["time_of_day"] = frame["time_of_day"].astype(str).str.strip().str.lower()
    else:
        frame["time_of_day"] = (
            pd.cut(
                frame["hour"],
                bins=[-1, 5, 11, 16, 21, 23],
                labels=["late_night", "morning", "afternoon", "evening", "night"],
            )
            .astype(str)
        )

    frame["skipped"] = _to_bool(frame["skipped"])
    if "completed" in frame.columns:
        frame["completed"] = _to_bool(frame["completed"])

    _numeric(
        frame,
        ("bpm", "energy", "valence", "danceability", "acousticness", "ms_played", "duration_ms"),
    )

    if "ms_played" in frame.columns:
        frame["minutes_played"] = (frame["ms_played"].fillna(0) / 60_000.0).round(3)
    else:
        frame["minutes_played"] = np.nan

    if "play_id" not in frame.columns:
        frame.insert(0, "play_id", [f"pl_{i:06d}" for i in range(1, len(frame) + 1)])

    frame = frame.sort_values("played_at", kind="stable").reset_index(drop=True)
    return frame


def prepare_catalogue(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a renamed catalogue table into the frame the trends tools expect."""
    frame = raw.copy()

    if "track_id" not in frame.columns:
        raise DatasetError("catalogue table has no track_id column")

    _numeric(
        frame,
        (
            "popularity",
            "chart_rank",
            "prev_week_rank",
            "weeks_on_chart",
            "bpm",
            "energy",
            "valence",
            "danceability",
            "acousticness",
            "instrumentalness",
            "release_year",
        ),
    )

    frame["genre"] = frame["genre"].astype(str).str.strip().str.lower()

    rank = frame["chart_rank"] if "chart_rank" in frame.columns else pd.Series(np.nan, index=frame.index)
    previous = (
        frame["prev_week_rank"]
        if "prev_week_rank" in frame.columns
        else pd.Series(np.nan, index=frame.index)
    )

    # Positive rank_change means it climbed. Derived, not read, so a
    # hand-edited sheet still produces consistent answers.
    change = previous - rank
    frame["rank_change"] = change
    frame["trend"] = np.select(
        [rank.isna(), change >= 5, change <= -5],
        ["uncharted", "rising", "falling"],
        default="steady",
    )
    frame["chart_rank"] = rank.astype("Int64")

    if "explicit" in frame.columns:
        frame["explicit"] = _to_bool(frame["explicit"])

    frame = frame.drop_duplicates(subset="track_id", keep="first").reset_index(drop=True)
    return frame


# ---------------------------------------------------------------------------
# The public loaders
# ---------------------------------------------------------------------------


def load_plays() -> pd.DataFrame:
    """Listening history, one row per play, with derived time columns."""
    path = config.listening_history_path()

    def build() -> pd.DataFrame:
        raw = _read_table(path, "Listening history")
        renamed = _rename_and_validate(
            raw,
            label="Listening history",
            path=path,
            required=schema.PLAYS_REQUIRED,
            optional=schema.PLAYS_OPTIONAL,
            explicit_map=_read_column_map(config.column_map_path()),
        )
        return prepare_plays(renamed)

    return _cached_frame(path, build)


def load_catalogue() -> pd.DataFrame:
    """Global catalogue + chart snapshot, one row per track."""
    path = config.global_trends_path()

    def build() -> pd.DataFrame:
        raw = _read_table(path, "Global trends")
        renamed = _rename_and_validate(
            raw,
            label="Global trends",
            path=path,
            required=schema.CATALOGUE_REQUIRED,
            optional=schema.CATALOGUE_OPTIONAL,
            explicit_map=_read_column_map(config.column_map_path()),
        )
        return prepare_catalogue(renamed)

    return _cached_frame(path, build)


# ---------------------------------------------------------------------------
# Describing the loaded data
# ---------------------------------------------------------------------------


def date_bounds(plays: pd.DataFrame | None = None) -> dict[str, str]:
    """First and last play, as local dates."""
    plays = load_plays() if plays is None else plays
    return {
        "first_play": str(plays["played_at_local"].min().date()),
        "last_play": str(plays["played_at_local"].max().date()),
        "months_covered": int(plays["month"].nunique()),
    }


def coverage_report(plays: pd.DataFrame | None = None, catalogue: pd.DataFrame | None = None) -> dict[str, Any]:
    """How much of the listening history can be joined to the catalogue.

    A handful of plays in the sample data point at local files (``loc_*``) that
    were never released, so every join in this project is a left join.
    """
    plays = load_plays() if plays is None else plays
    catalogue = load_catalogue() if catalogue is None else catalogue

    played_ids = set(plays["track_id"].astype(str))
    catalogue_ids = set(catalogue["track_id"].astype(str))
    unmatched = sorted(played_ids - catalogue_ids)

    joined = plays.assign(_matched=plays["track_id"].astype(str).isin(catalogue_ids))
    return {
        "plays": int(len(plays)),
        "distinct_tracks_played": len(played_ids),
        "catalogue_tracks": len(catalogue_ids),
        "played_tracks_in_catalogue": len(played_ids & catalogue_ids),
        "played_tracks_missing_from_catalogue": len(unmatched),
        "plays_missing_from_catalogue": int((~joined["_matched"]).sum()),
        "share_of_plays_matched": round(float(joined["_matched"].mean()), 4),
        "missing_examples": unmatched[:5],
    }


def available_features(plays: pd.DataFrame | None = None) -> dict[str, bool]:
    """Which optional audio features actually carry numbers.

    The tools use this to say "energy isn't in this file" instead of returning a
    column of NaN and letting the model narrate a mood that was never measured.
    """
    plays = load_plays() if plays is None else plays
    features = ("bpm", "energy", "valence", "danceability", "acousticness")
    return {
        feature: bool(feature in plays.columns and plays[feature].notna().any())
        for feature in features
    }


# ---------------------------------------------------------------------------
# Small helpers shared by every analysis module
# ---------------------------------------------------------------------------


def to_ist(value: str | datetime) -> pd.Timestamp:
    """Parse a date/datetime into an IST-aware timestamp.

    Accepts a bare date (treated as midnight IST) or anything carrying an
    offset (converted). Used by every tool that takes ``start`` / ``end``.
    """
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize(ANALYSIS_TZ)
    return stamp.tz_convert(ANALYSIS_TZ)


def apply_date_filter(
    plays: pd.DataFrame, start: str | None = None, end: str | None = None
) -> pd.DataFrame:
    """Filter plays by local date. Both ends are inclusive.

    A bare ``end`` date means "through the end of that day", so
    ``end="2026-03-31"`` includes 31 March.
    """
    out = plays
    if start:
        out = out[out["played_at_local"] >= to_ist(start)]
    if end:
        end_stamp = to_ist(end)
        if len(str(end)) <= 10:
            end_stamp = end_stamp + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        out = out[out["played_at_local"] <= end_stamp]
    return out


def period_key(series: pd.Series, granularity: str) -> pd.Series:
    """Map a datetime series to a sortable period label."""
    granularity = (granularity or "month").strip().lower()
    local = series.dt.tz_convert(ANALYSIS_TZ) if series.dt.tz is not None else series
    if granularity == "week":
        return local.dt.strftime("%G-W%V")
    if granularity == "month":
        return local.dt.strftime("%Y-%m")
    if granularity == "quarter":
        return local.dt.year.astype(str) + "-Q" + local.dt.quarter.astype(str)
    if granularity == "year":
        return local.dt.year.astype(str)
    raise DatasetError(
        f"granularity must be week, month, quarter or year, got {granularity!r}"
    )


def jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas / NaN values into JSON-safe ones."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if obj is None or obj is pd.NaT or obj is pd.NA:
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return None if np.isnan(value) else round(value, 4)
    if isinstance(obj, float):
        return None if np.isnan(obj) else round(obj, 4)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj]
    return obj


def to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-safe list of dicts, with floats rounded to keep payloads small."""
    if frame is None or frame.empty:
        return []
    trimmed = frame.copy()
    for column in trimmed.columns:
        if pd.api.types.is_float_dtype(trimmed[column]):
            trimmed[column] = trimmed[column].round(3)
    return [jsonable(row) for row in trimmed.to_dict(orient="records")]


def rows_or_empty(frame: pd.DataFrame, limit: int = config.MAX_TOOL_ROWS) -> list[dict[str, Any]]:
    """Records for a tool payload, capped so one answer can't flood the context."""
    return to_records(frame.head(limit))
