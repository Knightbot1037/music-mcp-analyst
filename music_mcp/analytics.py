"""Single-sheet analysis of the listening history.

Every function here takes a plays frame (as returned by
:func:`music_mcp.data.load_plays`), never touches the filesystem, and returns a
dict shaped for a tool payload::

    {"summary": "<one paragraph the model can quote>",
     "rows":    [...],          # the numbers, capped by the caller
     "meta":    {...}}          # window, granularity, coverage notes

Pure by design: no globals, no I/O, so a test can hand in twenty hand-written
rows and assert exact numbers.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from . import config, data

#: Audio features we know how to average.
FEATURES = ("energy", "valence", "bpm")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def window_ending(plays: pd.DataFrame, days: int | None = None, as_of: str | None = None) -> pd.DataFrame:
    """The last ``days`` days of plays, ending at the dataset's own last play.

    The reference point is deliberately the data's last play rather than the
    wall clock: the sample data ends on 2026-11-30, so anchoring on "today"
    would silently return an empty window.

    When ``as_of`` is given explicitly the window is capped there as well, so
    "the 90 days before 1 March" can't accidentally include April.
    """
    if days is None:
        return plays
    reference = plays["played_at_local"].max() if as_of is None else data.to_ist(as_of)
    window = plays[plays["played_at_local"] > reference - pd.Timedelta(days=days)]
    if as_of is not None:
        window = window[window["played_at_local"] <= reference]
    return window


def _with_period(plays: pd.DataFrame, granularity: str) -> pd.DataFrame:
    return plays.assign(period=data.period_key(plays["played_at_local"], granularity))


def _feature_aggs(window: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> dict[str, tuple[str, str]]:
    """Named aggregations, but only for features that actually carry numbers."""
    aggs: dict[str, tuple[str, str]] = {}
    for feature in features:
        if feature in window.columns and window[feature].notna().any():
            aggs[f"mean_{feature}"] = (feature, "mean")
    return aggs


def _pct(value: float | None) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def _empty(summary: str, **meta: Any) -> dict[str, Any]:
    return {"summary": summary, "rows": [], "meta": meta}


def _no_data(plays: pd.DataFrame, start: str | None, end: str | None) -> dict[str, Any]:
    bounds = data.date_bounds(plays) if not plays.empty else {}
    return _empty(
        "No plays fall inside that date range. "
        f"The history covers {bounds.get('first_play', '?')} to {bounds.get('last_play', '?')}.",
        start=start,
        end=end,
        available_range=bounds,
    )


def _top_per_period(window: pd.DataFrame, column: str, name: str) -> pd.DataFrame:
    """The single most common value of ``column`` in each period."""
    counts = window.groupby(["period", column], observed=True).size().rename("n").reset_index()
    top = counts.sort_values(["period", "n"], ascending=[True, False]).drop_duplicates("period")
    return top.rename(columns={column: name})[["period", name]]


# ---------------------------------------------------------------------------
# Period summary
# ---------------------------------------------------------------------------


def summarise_periods(
    plays: pd.DataFrame,
    granularity: str = "month",
    start: str | None = None,
    end: str | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Plays, hours, unique tracks/artists and skip rate per period."""
    window = data.apply_date_filter(plays, start, end)
    if window.empty:
        return _no_data(plays, start, end)

    window = _with_period(window, granularity)
    aggs: dict[str, tuple[str, str]] = {
        "plays": ("play_id", "count"),
        "unique_tracks": ("track_id", "nunique"),
        "unique_artists": ("artist", "nunique"),
        "minutes": ("minutes_played", "sum"),
        "skip_rate": ("skipped", "mean"),
    }
    aggs.update(_feature_aggs(window))

    grouped = window.groupby("period", observed=True).agg(**aggs).reset_index()
    grouped["hours"] = (grouped["minutes"].fillna(0) / 60).round(2)
    grouped = grouped.merge(_top_per_period(window, "genre", "top_genre"), on="period", how="left")
    grouped = grouped.sort_values("period").reset_index(drop=True)

    totals = {
        "plays": int(len(window)),
        "hours": round(float(window["minutes_played"].fillna(0).sum()) / 60, 2),
        "unique_tracks": int(window["track_id"].nunique()),
        "unique_artists": int(window["artist"].nunique()),
        "skip_rate": round(float(window["skipped"].mean()), 4),
    }

    busiest = grouped.loc[grouped["plays"].idxmax()]
    quietest = grouped.loc[grouped["plays"].idxmin()]
    summary = (
        f"{totals['plays']:,} plays across {totals['hours']:,} hours in "
        f"{len(grouped)} {granularity} period(s), "
        f"{totals['unique_tracks']} distinct tracks by {totals['unique_artists']} artists, "
        f"overall skip rate {_pct(totals['skip_rate'])}. "
        f"Busiest was {busiest['period']} ({int(busiest['plays'])} plays); "
        f"quietest was {quietest['period']} ({int(quietest['plays'])} plays)."
    )

    return {
        "summary": summary,
        "rows": data.rows_or_empty(grouped),
        "totals": data.jsonable(totals),
        "meta": {
            "granularity": granularity,
            "start": start,
            "end": end,
            "periods": int(len(grouped)),
            "features_available": data.available_features(window),
        },
    }


# ---------------------------------------------------------------------------
# Mood
# ---------------------------------------------------------------------------


def mood_trend(
    plays: pd.DataFrame,
    granularity: str = "month",
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """How valence, energy, tempo and skip rate move over time.

    Each row carries the change against the previous period, and a
    ``notable_shift`` flag when valence or energy moves past
    ``config.NOTABLE_SHIFT_THRESHOLD``.
    """
    window = data.apply_date_filter(plays, start, end)
    if window.empty:
        return _no_data(plays, start, end)

    window = _with_period(window, granularity)
    aggs: dict[str, tuple[str, str]] = {
        "plays": ("play_id", "count"),
        "skip_rate": ("skipped", "mean"),
    }
    aggs.update(_feature_aggs(window))

    grouped = window.groupby("period", observed=True).agg(**aggs).reset_index().sort_values("period")
    grouped = grouped.merge(_top_per_period(window, "genre", "top_genre"), on="period", how="left")

    for feature in ("valence", "energy", "bpm"):
        column = f"mean_{feature}"
        if column in grouped.columns:
            grouped[f"delta_{feature}"] = grouped[column].diff().round(3)

    valence_delta = grouped.get("delta_valence", pd.Series(0.0, index=grouped.index)).fillna(0.0)
    energy_delta = grouped.get("delta_energy", pd.Series(0.0, index=grouped.index)).fillna(0.0)
    grouped["notable_shift"] = (
        valence_delta.abs() >= config.NOTABLE_SHIFT_THRESHOLD
    ) | (energy_delta.abs() >= config.NOTABLE_SHIFT_THRESHOLD)

    shifts = grouped[grouped["notable_shift"]]
    parts = [
        f"Across {len(grouped)} {granularity} period(s) the listener averaged "
        f"valence {_num(grouped['mean_valence'].mean() if 'mean_valence' in grouped else None)} "
        f"and energy {_num(grouped['mean_energy'].mean() if 'mean_energy' in grouped else None)}."
    ]
    if "mean_valence" in grouped.columns and grouped["mean_valence"].notna().any():
        peak = grouped.loc[grouped["mean_valence"].idxmax()]
        trough = grouped.loc[grouped["mean_valence"].idxmin()]
        parts.append(
            f"Brightest mood was {peak['period']} (valence {_num(peak['mean_valence'])}, "
            f"energy {_num(peak.get('mean_energy'))}); "
            f"darkest was {trough['period']} (valence {_num(trough['mean_valence'])}, "
            f"energy {_num(trough.get('mean_energy'))})."
        )
    if not shifts.empty:
        described = ", ".join(
            f"{row['period']} (Δvalence {row.get('delta_valence', 0):+.2f}, "
            f"Δenergy {row.get('delta_energy', 0):+.2f})"
            for _, row in shifts.iterrows()
        )
        parts.append(f"Notable shifts at: {described}.")

    return {
        "summary": " ".join(parts),
        "rows": data.rows_or_empty(grouped),
        "meta": {
            "granularity": granularity,
            "start": start,
            "end": end,
            "shift_threshold": config.NOTABLE_SHIFT_THRESHOLD,
            "notable_shifts": data.jsonable(shifts["period"].tolist()),
            "features_available": data.available_features(window),
        },
    }


# ---------------------------------------------------------------------------
# Skips
# ---------------------------------------------------------------------------

_TIME_GROUPINGS = {"month", "week", "quarter", "year"}
_OTHER_GROUPINGS = {"genre", "artist", "time_of_day", "device", "source", "weekday"}


def skip_rates(
    plays: pd.DataFrame,
    group_by: str = "month",
    granularity: str = "month",
    start: str | None = None,
    end: str | None = None,
    top_n: int = 15,
    min_plays: int = 3,
) -> dict[str, Any]:
    """Skip rate by period or by a dimension, with spikes flagged.

    A period counts as a spike when its skip rate is both
    ``SKIP_SPIKE_RATIO`` times the median *and* at least ``SKIP_SPIKE_ABS``
    above it -- so a quiet month with 2 plays can't look like a crisis.
    """
    window = data.apply_date_filter(plays, start, end)
    if window.empty:
        return _no_data(plays, start, end)

    group_by = (group_by or "month").strip().lower()
    if group_by in _TIME_GROUPINGS:
        window = _with_period(window, group_by)
        dimension = "period"
        is_time = True
    elif group_by in _OTHER_GROUPINGS:
        dimension = group_by
        is_time = False
    else:
        return _empty(
            f"group_by must be one of {', '.join(sorted(_TIME_GROUPINGS | _OTHER_GROUPINGS))}, "
            f"got {group_by!r}.",
            group_by=group_by,
        )

    grouped = (
        window.groupby(dimension, observed=True)
        .agg(plays=("play_id", "count"), skips=("skipped", "sum"), skip_rate=("skipped", "mean"))
        .reset_index()
    )
    grouped["skip_rate"] = grouped["skip_rate"].round(4)
    grouped = grouped[grouped["plays"] >= (1 if is_time else min_plays)]
    if grouped.empty:
        return _empty(
            f"No {group_by} had at least {min_plays} plays in this range, so skip rates "
            f"would be noise. Widen the date range or lower min_plays.",
            group_by=group_by,
            start=start,
            end=end,
        )

    if is_time:
        grouped = grouped.sort_values(dimension).reset_index(drop=True)
        median = float(grouped["skip_rate"].median())
        threshold = max(median * config.SKIP_SPIKE_RATIO, median + config.SKIP_SPIKE_ABS)
        grouped["is_spike"] = grouped["skip_rate"] > threshold
        spikes = grouped[grouped["is_spike"]]
        baseline = median
    else:
        grouped = grouped.sort_values("skip_rate", ascending=False).head(top_n).reset_index(drop=True)
        baseline = float(window["skipped"].mean())
        spikes = grouped.head(3)

    worst = grouped.loc[grouped["skip_rate"].idxmax()]
    best = grouped.loc[grouped["skip_rate"].idxmin()]
    summary = (
        f"Overall skip rate {_pct(float(window['skipped'].mean()))} over "
        f"{len(window):,} plays. "
        f"Highest: {worst[dimension]} at {_pct(worst['skip_rate'])} "
        f"({int(worst['skips'])} of {int(worst['plays'])} plays). "
        f"Lowest: {best[dimension]} at {_pct(best['skip_rate'])}. "
    )
    if is_time and not spikes.empty:
        summary += (
            f"{len(spikes)} spike(s) above the {_pct(baseline)} baseline: "
            + ", ".join(
                f"{row[dimension]} ({_pct(row['skip_rate'])})" for _, row in spikes.iterrows()
            )
            + "."
        )
    elif not is_time:
        summary += f"Baseline across all plays is {_pct(baseline)}."

    return {
        "summary": summary,
        "rows": data.rows_or_empty(grouped),
        "meta": {
            "group_by": group_by,
            "start": start,
            "end": end,
            "baseline_skip_rate": round(baseline, 4),
            "flagged": data.jsonable(spikes[dimension].tolist()),
        },
    }


# ---------------------------------------------------------------------------
# Genre mix
# ---------------------------------------------------------------------------


def genre_drift(
    plays: pd.DataFrame,
    granularity: str = "month",
    start: str | None = None,
    end: str | None = None,
    top_n: int = 8,
) -> dict[str, Any]:
    """Genre share per period, plus which genres gained or lost share.

    "Gained" compares the mean share in the second half of the window against
    the first half, so a single odd month can't dominate.
    """
    window = data.apply_date_filter(plays, start, end)
    if window.empty:
        return _no_data(plays, start, end)

    window = _with_period(window, granularity)
    counts = window.groupby(["period", "genre"], observed=True).size().unstack(fill_value=0)
    if counts.empty:
        return _empty("No genre information in the selected range.", start=start, end=end)

    totals = counts.sum(axis=1)
    shares = counts.div(totals.where(totals > 0, 1), axis=0).fillna(0.0)
    leading = counts.sum(axis=0).nlargest(top_n).index
    shares = shares[leading]

    periods = list(shares.index)
    split = max(1, len(periods) // 2)
    first_half = shares.iloc[:split].mean()
    second_half = shares.iloc[split:].mean() if len(periods) > split else first_half
    delta = (second_half - first_half).sort_values(ascending=False)

    rows = shares.reset_index().rename(columns={"period": "period"})
    for column in rows.columns:
        if column != "period":
            rows[column] = rows[column].round(4)

    gainers = [{"genre": g, "change": round(float(v), 4)} for g, v in delta.head(3).items() if v > 0.01]
    losers = [
        {"genre": g, "change": round(float(v), 4)}
        for g, v in delta.tail(3).items()
        if v < -0.01
    ]

    dominant = shares.mean().idxmax()
    parts = [
        f"Top genre by share of plays is {dominant} "
        f"({_pct(float(shares[dominant].mean()))} of plays on average)."
    ]
    if gainers:
        parts.append(
            "Gaining share: "
            + ", ".join(f"{g['genre']} {g['change']:+.1%}" for g in gainers)
            + "."
        )
    if losers:
        parts.append(
            "Losing share: "
            + ", ".join(f"{g['genre']} {g['change']:+.1%}" for g in losers)
            + "."
        )

    return {
        "summary": " ".join(parts),
        "rows": data.rows_or_empty(rows),
        "gainers": gainers,
        "losers": losers,
        "meta": {
            "granularity": granularity,
            "start": start,
            "end": end,
            "genres_shown": int(len(leading)),
            "split_after_period": periods[split - 1] if periods else None,
        },
    }


# ---------------------------------------------------------------------------
# When they listen
# ---------------------------------------------------------------------------


def time_of_day_profile(
    plays: pd.DataFrame, start: str | None = None, end: str | None = None
) -> dict[str, Any]:
    """Listening by part of day and by hour, split weekday vs weekend."""
    window = data.apply_date_filter(plays, start, end)
    if window.empty:
        return _no_data(plays, start, end)

    aggs: dict[str, tuple[str, str]] = {
        "plays": ("play_id", "count"),
        "skip_rate": ("skipped", "mean"),
    }
    aggs.update(_feature_aggs(window))

    by_slot = window.groupby("time_of_day", observed=True).agg(**aggs).reset_index()
    top_genre = (
        window.groupby(["time_of_day", "genre"], observed=True)
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["time_of_day", "n"], ascending=[True, False])
        .drop_duplicates("time_of_day")
        .rename(columns={"genre": "top_genre"})[["time_of_day", "top_genre"]]
    )
    by_slot = by_slot.merge(top_genre, on="time_of_day", how="left")
    by_slot["share_of_plays"] = (by_slot["plays"] / len(window)).round(4)

    by_hour = window.groupby("hour", observed=True).agg(**aggs).reset_index().sort_values("hour")

    weekend = (
        window.assign(day_type=window["is_weekend"].map({True: "weekend", False: "weekday"}))
        .groupby("day_type", observed=True)
        .agg(**aggs)
        .reset_index()
    )

    loudest = by_slot.loc[by_slot["plays"].idxmax()]
    if "mean_energy" in by_slot.columns and by_slot["mean_energy"].notna().any():
        energised = by_slot.loc[by_slot["mean_energy"].idxmax()]
        calmest = by_slot.loc[by_slot["mean_energy"].idxmin()]
        energy_note = (
            f"Energy peaks in the {energised['time_of_day']} "
            f"({_num(energised['mean_energy'])}) and bottoms out at night in the "
            f"{calmest['time_of_day']} slot ({_num(calmest['mean_energy'])})."
        )
    else:
        energy_note = "Audio features are not available, so energy by slot can't be reported."

    summary = (
        f"Most listening happens in the {loudest['time_of_day']} "
        f"({int(loudest['plays'])} plays, {_pct(loudest['share_of_plays'])} of the total). "
        f"{energy_note}"
    )
    if {"weekday", "weekend"} <= set(weekend["day_type"]):
        wd = weekend.set_index("day_type")
        summary += (
            f" Weekends skip at {_pct(float(wd.loc['weekend', 'skip_rate']))} versus "
            f"{_pct(float(wd.loc['weekday', 'skip_rate']))} on weekdays."
        )

    return {
        "summary": summary,
        "rows": data.rows_or_empty(by_slot),
        "by_hour": data.rows_or_empty(by_hour, limit=24),
        "by_day_type": data.rows_or_empty(weekend),
        "meta": {"start": start, "end": end, "features_available": data.available_features(window)},
    }


# ---------------------------------------------------------------------------
# Who they listen to
# ---------------------------------------------------------------------------


def artist_affinity(
    plays: pd.DataFrame,
    days: int | None = None,
    top_n: int = 10,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Favourites ranked by completion-weighted affinity, not raw play counts.

    A track played 50 times and skipped 40 of them is not a favourite; the
    affinity score is ``plays * (1 - skip_rate)``, normalised against the
    strongest artist so the top one always scores 1.0.
    """
    window = window_ending(plays, days, as_of)
    if window.empty:
        return _empty(
            "No plays in that window.",
            days=days,
            available_range=data.date_bounds(plays),
        )

    def rank(column: str) -> pd.DataFrame:
        frame = (
            window.groupby(column, observed=True)
            .agg(
                plays=("play_id", "count"),
                minutes=("minutes_played", "sum"),
                skip_rate=("skipped", "mean"),
            )
            .reset_index()
        )
        frame["affinity"] = frame["plays"] * (1 - frame["skip_rate"])
        top = frame["affinity"].max()
        frame["affinity_score"] = (frame["affinity"] / top).round(3) if top else 0.0
        frame["minutes"] = frame["minutes"].fillna(0).round(1)
        frame["skip_rate"] = frame["skip_rate"].round(4)
        return frame.sort_values("affinity", ascending=False).head(top_n).drop(columns="affinity")

    artists = rank("artist")
    genres = rank("genre")

    leader = artists.iloc[0]
    summary = (
        f"Top artist is {leader['artist']} with {int(leader['plays'])} plays, "
        f"{_num(leader['minutes'], 1)} minutes and a {_pct(leader['skip_rate'])} skip rate. "
    )
    if len(artists) > 1:
        runner_up = artists.iloc[1]
        summary += (
            f"Next are {runner_up['artist']} ({int(runner_up['plays'])} plays) "
            f"and {artists.iloc[2]['artist']} ({int(artists.iloc[2]['plays'])} plays). "
            if len(artists) > 2
            else f"Next is {runner_up['artist']} ({int(runner_up['plays'])} plays). "
        )
    summary += f"Strongest genre is {genres.iloc[0]['genre']} ({int(genres.iloc[0]['plays'])} plays)."

    return {
        "summary": summary,
        "rows": data.rows_or_empty(artists),
        "genres": data.rows_or_empty(genres),
        "meta": {
            "days": days,
            "window_plays": int(len(window)),
            "window_start": str(window["played_at_local"].min().date()),
            "window_end": str(window["played_at_local"].max().date()),
        },
    }


def listener_baseline(
    plays: pd.DataFrame,
    days: int | None = config.PROFILE_WINDOW_DAYS,
    as_of: str | None = None,
) -> dict[str, Any]:
    """The listener's current centre of gravity, used as a default target.

    Shared by the playlist builder and the candidate search so "match my taste"
    means the same thing in both.
    """
    window = window_ending(plays, days, as_of)
    if window.empty:
        window = plays

    return {
        "plays": int(len(window)),
        "days": days,
        "mean_energy": round(float(window["energy"].mean()), 4) if "energy" in window else None,
        "mean_valence": round(float(window["valence"].mean()), 4) if "valence" in window else None,
        "mean_bpm": round(float(window["bpm"].mean()), 2) if "bpm" in window else None,
        "genre_share": {
            str(k): round(float(v), 4)
            for k, v in window["genre"].value_counts(normalize=True).items()
        },
        "top_genres": [str(g) for g in window["genre"].value_counts().head(5).index],
    }
