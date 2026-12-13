"""Cross-sheet analysis: the listener's history against the global catalogue.

This module is where the personalisation story lives. Two questions:

* **How does their taste line up with what's big?** -- :func:`compare_taste_with_charts`
* **What should they hear next?** -- :func:`find_candidates`

The catalogue is *required* (see DESIGN_DECISIONS.md): a listening history with
nothing to compare it against can be described, but it can't be recommended
from, and the recommendation is the point of this project.

Layer rule: this module may import ``analytics`` and ``data``, and ``playlist``
may import this module -- never the other way round.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import analytics, config, data

#: Weights for the candidate score. Similarity to the target profile dominates,
#: then popularity, then chart momentum, then how much of the listener's own
#: listening that genre already accounts for.
SCORE_WEIGHTS = {"similarity": 0.55, "popularity": 0.20, "momentum": 0.15, "genre_affinity": 0.10}

#: How much each chart trend is worth in the momentum component.
MOMENTUM = {"rising": 1.0, "steady": 0.5, "falling": 0.2, "uncharted": 0.0}

#: Columns worth carrying out of the catalogue when we join to plays.
CHART_COLUMNS = (
    "track_id",
    "popularity",
    "chart_rank",
    "trend",
    "rank_change",
    "weeks_on_chart",
    "primary_market",
)


def attach_chart_context(plays: pd.DataFrame, catalogue: pd.DataFrame) -> pd.DataFrame:
    """Left-join chart context onto plays.

    A left join, not an inner one: the sample history contains a handful of
    ``loc_*`` personal files that were never released, and dropping those rows
    would quietly change every total in the app.
    """
    columns = [c for c in CHART_COLUMNS if c in catalogue.columns]
    left = plays.copy()
    right = catalogue[columns].copy()
    left["track_id"] = left["track_id"].astype(str)
    right["track_id"] = right["track_id"].astype(str)
    return left.merge(right, on="track_id", how="left", suffixes=("", "_chart"))


def genre_baseline(catalogue: pd.DataFrame) -> pd.DataFrame:
    """What the catalogue looks like per genre.

    Two different baselines, because they answer different questions:
    ``catalogue_share`` is how many tracks a genre has (supply), while
    ``chart_share`` weights by popularity (what's actually big). The comparison
    uses ``chart_share``.
    """
    frame = catalogue.copy()
    frame["popularity"] = pd.to_numeric(frame.get("popularity"), errors="coerce").fillna(0.0)
    grouped = frame.groupby("genre", observed=True).agg(
        catalogue_tracks=("track_id", "count"),
        mean_popularity=("popularity", "mean"),
    )
    grouped["catalogue_share"] = grouped["catalogue_tracks"] / grouped["catalogue_tracks"].sum()
    total_popularity = frame["popularity"].sum()
    weighted = frame.groupby("genre", observed=True)["popularity"].sum()
    grouped["chart_share"] = (
        (weighted / total_popularity) if total_popularity else grouped["catalogue_share"]
    )
    return grouped.reset_index()


def compare_taste_with_charts(
    plays: pd.DataFrame,
    catalogue: pd.DataFrame,
    days: int | None = config.PROFILE_WINDOW_DAYS,
    top_n: int = 10,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Over- and under-indexing of the listener's genres against the charts."""
    window = analytics.window_ending(plays, days, as_of)
    if window.empty:
        return {
            "summary": "No plays in that window.",
            "rows": [],
            "meta": {"days": days, "available_range": data.date_bounds(plays)},
        }

    joined = attach_chart_context(window, catalogue)
    user_share = (
        window["genre"].value_counts(normalize=True).rename("your_share").rename_axis("genre").reset_index()
    )
    table = genre_baseline(catalogue).merge(user_share, on="genre", how="outer").fillna(0.0)
    table["over_index"] = (table["your_share"] - table["chart_share"]).round(4)
    table["your_share"] = table["your_share"].round(4)
    table["chart_share"] = table["chart_share"].round(4)
    table["mean_popularity"] = table["mean_popularity"].round(1)
    table = table.sort_values("over_index", ascending=False).reset_index(drop=True)
    # Describe the extremes from the whole table, then trim for the payload --
    # otherwise "under-indexes most on X" can name a genre that isn't the worst.
    best, worst = table.iloc[0], table.iloc[-1]
    table = table.head(top_n)

    matched = joined["popularity"].notna()
    your_popularity = float(joined.loc[matched, "popularity"].mean()) if matched.any() else None
    catalogue_popularity = float(catalogue["popularity"].mean())
    charted_share = float(joined["chart_rank"].notna().mean())
    on_chart_now = joined["chart_rank"].notna()

    parts = [
        f"Over the last {days} days, {charted_share:.0%} of plays were tracks that are "
        f"currently on the chart.",
        f"Your tracks average popularity {analytics._num(your_popularity, 1)} "
        f"against a catalogue average of {analytics._num(catalogue_popularity, 1)}.",
        f"You over-index most on {best['genre']} ({best['your_share']:.1%} of your plays "
        f"vs {best['chart_share']:.1%} of chart weight) "
        f"and under-index most on {worst['genre']} "
        f"({worst['your_share']:.1%} vs {worst['chart_share']:.1%}).",
    ]
    if on_chart_now.any():
        best_rank = int(joined.loc[on_chart_now, "chart_rank"].min())
        parts.append(f"The highest-charting track you played sat at #{best_rank}.")

    return {
        "summary": " ".join(parts),
        "rows": data.rows_or_empty(table),
        "meta": {
            "days": days,
            "window_plays": int(len(window)),
            "share_of_plays_charted": round(charted_share, 4),
            "your_mean_popularity": None if your_popularity is None else round(your_popularity, 1),
            "catalogue_mean_popularity": round(catalogue_popularity, 1),
        },
    }


def global_snapshot(catalogue: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
    """Describe the catalogue itself -- what is charting, and which way it moves.

    The catalogue is a **single weekly snapshot**, so everything here describes
    one moment. There is no time series to average, which is the distinction
    that stops the model hunting for "this year's global trend".
    """
    snapshot_dates = (
        sorted(str(d) for d in catalogue["snapshot_date"].dropna().unique())
        if "snapshot_date" in catalogue.columns
        else []
    )
    snapshot = snapshot_dates[0] if snapshot_dates else None

    charted = catalogue[catalogue["chart_rank"].notna()]
    rising = catalogue[catalogue["trend"] == "rising"]
    falling = catalogue[catalogue["trend"] == "falling"]

    genres = (
        catalogue.groupby("genre", observed=True)
        .agg(
            tracks=("track_id", "count"),
            charted=("chart_rank", lambda values: int(values.notna().sum())),
            mean_popularity=("popularity", "mean"),
        )
        .reset_index()
    )
    total_charted = int(genres["charted"].sum()) or 1
    genres["charted_share"] = (genres["charted"] / total_charted).round(4)
    genres["mean_popularity"] = genres["mean_popularity"].round(1)
    genres = genres.sort_values("charted", ascending=False).head(top_n).reset_index(drop=True)

    movers_columns = [c for c in ("track_name", "artist", "genre", "chart_rank", "rank_change", "popularity") if c in catalogue.columns]
    climbers = (
        catalogue[catalogue["trend"] == "rising"]
        .sort_values("rank_change", ascending=False)
        .head(top_n)[movers_columns]
    )
    fallers = (
        catalogue[catalogue["trend"] == "falling"]
        .sort_values("rank_change")
        .head(top_n)[movers_columns]
    )

    popularity = catalogue["popularity"].dropna()
    leader = genres.iloc[0]
    summary = (
        f"As of the {snapshot or 'latest'} chart week -- a single snapshot, not a time "
        f"series -- {len(charted):,} of {len(catalogue):,} catalogue tracks are charting "
        f"across {catalogue['genre'].nunique()} genres. "
        f"{leader['genre']} carries the most chart weight "
        f"({leader['charted_share']:.1%} of charted tracks). "
        f"{len(rising)} tracks are climbing and {len(falling)} falling. "
        f"Popularity averages {popularity.mean():.1f} (median {popularity.median():.0f})."
    )
    if not climbers.empty:
        top = climbers.iloc[0]
        summary += (
            f" Biggest climber: {top['track_name']} by {top['artist']} "
            f"(+{int(top['rank_change'])} places to #{int(top['chart_rank'])})."
        )

    return {
        "summary": summary,
        "snapshot_date": snapshot,
        "totals": {
            "catalogue_tracks": int(len(catalogue)),
            "charted_tracks": int(len(charted)),
            "rising_tracks": int(len(rising)),
            "falling_tracks": int(len(falling)),
            "genres": int(catalogue["genre"].nunique()),
            "mean_popularity": round(float(popularity.mean()), 1),
            "median_popularity": float(popularity.median()),
        },
        "genres": data.rows_or_empty(genres),
        "top_climbers": data.rows_or_empty(climbers),
        "top_fallers": data.rows_or_empty(fallers),
        "meta": {
            "top_n": top_n,
            "is_snapshot": True,
            "snapshot_dates": snapshot_dates,
            "note": "global_trends is one chart week; it has no time series.",
        },
    }


def resolve_targets(
    mood: str | None = None,
    target_energy: float | None = None,
    target_valence: float | None = None,
    target_bpm: float | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Work out the audio profile to aim for.

    Precedence: an explicit number beats a mood preset, which beats the
    listener's own recent average. ``source`` records which one won so the tool
    can explain itself.
    """
    preset = config.mood_preset(mood) or {}
    base = baseline or {}

    def pick(explicit: float | None, key: str, default: float | None) -> float | None:
        if explicit is not None:
            return float(explicit)
        if key in preset:
            return float(preset[key])
        if default is not None and not pd.isna(default):
            return float(default)
        return None

    energy = pick(target_energy, "energy", base.get("mean_energy"))
    valence = pick(target_valence, "valence", base.get("mean_valence"))
    bpm = pick(target_bpm, "bpm", base.get("mean_bpm"))

    if mood and not (target_energy or target_valence or target_bpm):
        source = "mood"
    elif any(v is not None for v in (target_energy, target_valence, target_bpm)):
        source = "explicit"
    else:
        source = "profile"

    return {
        "energy": 0.5 if energy is None else round(energy, 3),
        "valence": 0.5 if valence is None else round(valence, 3),
        "bpm": 110.0 if bpm is None else round(bpm, 1),
        "mood": mood,
        "source": source,
    }


def _recent_track_ids(plays: pd.DataFrame, days: int, as_of: str | None) -> set[str]:
    window = analytics.window_ending(plays, days, as_of)
    return set(window["track_id"].astype(str))


def find_candidates(
    plays: pd.DataFrame,
    catalogue: pd.DataFrame,
    *,
    mood: str | None = None,
    genre: str | None = None,
    target_energy: float | None = None,
    target_valence: float | None = None,
    target_bpm: float | None = None,
    exclude_recent_days: int = config.DEFAULT_EXCLUDE_RECENT_DAYS,
    exclude_tracks: list[str] | tuple[str, ...] = (),
    min_popularity: float = 0.0,
    top_n: int = config.MAX_TOOL_ROWS,
    as_of: str | None = None,
    baseline: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank catalogue tracks against a target profile.

    Returns ``(ranked_frame, meta)``. The frame is ordered by ``score`` and
    carries the chart context, so both the "what should I play" and the "what's
    trending that fits me" tools can use the same ranking.
    """
    baseline = baseline if baseline is not None else analytics.listener_baseline(plays, as_of=as_of)
    targets = resolve_targets(mood, target_energy, target_valence, target_bpm, baseline)

    pool = catalogue.copy()
    pool["track_id"] = pool["track_id"].astype(str)

    if genre:
        pool = pool[pool["genre"].str.lower() == genre.strip().lower()]
    if min_popularity:
        pool = pool[pool["popularity"].fillna(0) >= float(min_popularity)]

    excluded = set(map(str, exclude_tracks)) | _recent_track_ids(plays, exclude_recent_days, as_of)
    before_exclusion = len(pool)
    pool = pool[~pool["track_id"].isin(excluded)]
    excluded_count = before_exclusion - len(pool)

    meta: dict[str, Any] = {
        "targets": targets,
        "candidates_considered": int(before_exclusion),
        "excluded_recent_or_explicit": int(excluded_count),
        "exclude_recent_days": exclude_recent_days,
        "candidates_remaining": int(len(pool)),
        "genre_filter": genre,
        "min_popularity": min_popularity,
    }

    if pool.empty:
        meta["reason"] = (
            "every candidate was excluded -- either the genre filter is too narrow "
            "or the exclusion window covers the whole catalogue"
        )
        return pool.assign(score=np.nan), meta

    for required in ("energy", "valence"):
        if required not in pool.columns or pool[required].isna().all():
            meta["reason"] = (
                f"the catalogue has no usable {required} column, so tracks cannot be "
                f"matched on mood"
            )
            return pool.assign(score=np.nan), meta

    energy_gap = (pool["energy"] - targets["energy"]).abs()
    valence_gap = (pool["valence"] - targets["valence"]).abs()
    bpm = pool["bpm"] if "bpm" in pool.columns else pd.Series(targets["bpm"], index=pool.index)
    bpm_gap = (bpm.fillna(targets["bpm"]) - targets["bpm"]).abs() / 200.0

    # Distance in [0, 1]-ish space, then inverted into a similarity.
    distance = (energy_gap + valence_gap + bpm_gap) / 3.0
    similarity = (1.0 - distance).clip(0.0, 1.0)

    popularity = (pool["popularity"].fillna(0) / 100.0).clip(0.0, 1.0)
    momentum = pool.get("trend", pd.Series("uncharted", index=pool.index)).map(MOMENTUM).fillna(0.0)

    share = baseline.get("genre_share") or {}
    affinity_raw = pool["genre"].map(lambda g: float(share.get(g, 0.0)))
    top_share = max(share.values()) if share else 0.0
    affinity = (affinity_raw / top_share).clip(0.0, 1.0) if top_share else affinity_raw

    pool = pool.assign(
        similarity=similarity.round(4),
        genre_affinity=affinity.round(4),
        score=(
            SCORE_WEIGHTS["similarity"] * similarity
            + SCORE_WEIGHTS["popularity"] * popularity
            + SCORE_WEIGHTS["momentum"] * momentum
            + SCORE_WEIGHTS["genre_affinity"] * affinity
        ).round(4),
    )

    ranked = pool.sort_values(["score", "track_id"], ascending=[False, True]).head(top_n)
    return ranked.reset_index(drop=True), meta


def describe_candidates(ranked: pd.DataFrame, meta: dict[str, Any]) -> str:
    """A sentence or two about a candidate list, for the tool payload."""
    if ranked.empty:
        return (
            "No candidates matched. "
            + str(meta.get("reason", "Try widening the genre filter or shortening the exclusion window."))
        )
    targets = meta["targets"]
    leader = ranked.iloc[0]
    return (
        f"{len(ranked)} candidate(s) for energy {targets['energy']}, "
        f"valence {targets['valence']}, around {targets['bpm']:.0f} BPM "
        f"(target source: {targets['source']}). "
        f"Best match is {leader['track_name']} by {leader['artist']} "
        f"({leader['genre']}, score {leader['score']}). "
        f"{meta['excluded_recent_or_explicit']} track(s) were excluded as recently "
        f"played or explicitly excluded."
    )
