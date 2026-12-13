"""Building a playlist from the listener's profile and the global catalogue.

The three jobs, in order:

1. :func:`build_profile` -- who is this listener right now? Genre weights, artist
   weights, audio centre of gravity, and what they've played recently.
2. :func:`select_tracks` -- pick tracks under hard constraints: no duplicate
   track, nothing from the exclusion window, caps per artist and per genre.
3. :func:`order_flow` -- sequence the picks into an energy arc instead of
   dumping them in score order.

Non-repetition is enforced in three separate places on purpose, because each
catches a different kind of repeat: duplicates *within* one playlist, tracks
from the *recent past*, and tracks carried over from a *previous* playlist.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import analytics, config, data, trends

#: How many times to loosen the artist/genre caps before giving up on length.
_MAX_RELAXATIONS = 4


def build_profile(
    plays: pd.DataFrame,
    window_days: int = config.PROFILE_WINDOW_DAYS,
    as_of: str | None = None,
) -> dict[str, Any]:
    """The listener's current taste, as numbers a scorer can use."""
    baseline = analytics.listener_baseline(plays, days=window_days, as_of=as_of)
    window = analytics.window_ending(plays, window_days, as_of)

    artist_share = (
        window["artist"].value_counts(normalize=True).head(10).round(4).to_dict()
        if not window.empty
        else {}
    )
    return {
        **baseline,
        "artist_share": {str(k): float(v) for k, v in artist_share.items()},
        "top_artists": list(artist_share)[:5],
        "window_days": window_days,
        "window_plays": int(len(window)),
    }


def select_tracks(
    candidates: pd.DataFrame,
    length: int,
    max_per_artist: int = 1,
    max_per_genre: int = 3,
    seed: int = 7,
) -> tuple[pd.DataFrame, list[dict[str, int]]]:
    """Greedily pick ``length`` tracks under the diversity caps.

    If the caps make the target unreachable, they're loosened one step at a time
    and every loosening is reported, so the tool can say "I relaxed the artist
    cap to 2 to reach 20 tracks" instead of silently returning 14.
    """
    if candidates.empty:
        return candidates, []

    rng = np.random.default_rng(seed)
    # A whisper of jitter, so near-ties are broken reproducibly: the same seed
    # always returns the same playlist, and a different seed may pick
    # differently among candidates whose scores are within a whisker. When the
    # scores are well separated, every seed returns the same list -- which is
    # the right behaviour for a recommendation.
    jitter = rng.normal(0, 0.0015, len(candidates))
    ranked = candidates.assign(_ranked=candidates["score"].to_numpy() + jitter).sort_values(
        "_ranked", ascending=False
    )

    chosen: list[pd.Series] = []
    chosen_ids: set[str] = set()
    relaxations: list[dict[str, int]] = []
    artist_cap, genre_cap = max_per_artist, max_per_genre

    for _attempt in range(_MAX_RELAXATIONS + 1):
        per_artist: dict[str, int] = {}
        per_genre: dict[str, int] = {}
        for row in chosen:
            per_artist[row["artist"]] = per_artist.get(row["artist"], 0) + 1
            per_genre[row["genre"]] = per_genre.get(row["genre"], 0) + 1

        for _, row in ranked.iterrows():
            if len(chosen) >= length:
                break
            track_id = str(row["track_id"])
            if track_id in chosen_ids:
                continue
            if per_artist.get(row["artist"], 0) >= artist_cap:
                continue
            if per_genre.get(row["genre"], 0) >= genre_cap:
                continue
            chosen.append(row)
            chosen_ids.add(track_id)
            per_artist[row["artist"]] = per_artist.get(row["artist"], 0) + 1
            per_genre[row["genre"]] = per_genre.get(row["genre"], 0) + 1

        if len(chosen) >= length:
            break

        artist_cap += 1
        genre_cap += 1
        relaxations.append({"max_per_artist": artist_cap, "max_per_genre": genre_cap})

    if not chosen:
        return candidates.iloc[0:0], relaxations

    selected = pd.DataFrame(chosen).drop(columns=["_ranked"], errors="ignore")
    return selected.reset_index(drop=True), relaxations


def order_flow(tracks: pd.DataFrame) -> pd.DataFrame:
    """Sequence a playlist into an energy arc: warm-up, peak, cool-down.

    Takes the lowest-energy quarter, then the middle, then the highest-energy
    fifth played backwards -- so the list opens gently, builds, and comes down
    rather than ending on its loudest track.
    """
    if tracks.empty:
        return tracks.reset_index(drop=True)
    if "energy" not in tracks.columns or tracks["energy"].isna().all() or len(tracks) < 4:
        return tracks.reset_index(drop=True).assign(position=range(1, len(tracks) + 1))

    by_energy = tracks.sort_values(["energy", "track_id"], kind="stable").reset_index(drop=True)
    total = len(by_energy)
    warm_count = max(1, round(total * 0.25))
    cool_count = max(1, round(total * 0.20))
    peak_count = max(1, total - warm_count - cool_count)

    warm = by_energy.iloc[:warm_count]
    peak = by_energy.iloc[warm_count : warm_count + peak_count]
    cool = by_energy.iloc[warm_count + peak_count :].iloc[::-1]

    ordered = pd.concat([warm, peak, cool], ignore_index=True)
    ordered["position"] = range(1, len(ordered) + 1)
    return ordered


def _reason(row: pd.Series, targets: dict[str, Any], profile: dict[str, Any]) -> str:
    """Why this track is in the list -- short enough to render in a table."""
    notes: list[str] = []
    genre = str(row["genre"])
    if genre in (profile.get("top_genres") or []):
        notes.append(f"matches your {genre} habit")

    trend = str(row.get("trend", "uncharted"))
    if trend == "rising":
        notes.append("climbing the charts")
    elif trend == "falling":
        notes.append("on its way down the charts")

    energy = row.get("energy")
    if pd.notna(energy) and abs(float(energy) - targets["energy"]) <= 0.08:
        notes.append("right in your energy range")

    popularity = row.get("popularity")
    if pd.notna(popularity) and float(popularity) >= 65:
        notes.append("widely popular")

    return "; ".join(notes) if notes else "close match on audio profile"


def create_playlist(
    plays: pd.DataFrame,
    catalogue: pd.DataFrame,
    *,
    mood: str | None = None,
    length: int = 20,
    name: str | None = None,
    target_energy: float | None = None,
    target_valence: float | None = None,
    target_bpm: float | None = None,
    exclude_recent_days: int = config.DEFAULT_EXCLUDE_RECENT_DAYS,
    exclude_tracks: list[str] | tuple[str, ...] = (),
    max_per_artist: int = 1,
    max_per_genre: int = 3,
    min_popularity: float = 0.0,
    seed: int = 7,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Build one playlist and explain every choice in it."""
    length = max(1, min(int(length), 50))
    max_per_artist = max(1, int(max_per_artist))
    max_per_genre = max(1, int(max_per_genre))

    profile = build_profile(plays, as_of=as_of)
    targets = trends.resolve_targets(
        mood=mood,
        target_energy=target_energy,
        target_valence=target_valence,
        target_bpm=target_bpm,
        baseline=profile,
    )

    candidates, search_meta = trends.find_candidates(
        plays,
        catalogue,
        mood=mood,
        target_energy=target_energy,
        target_valence=target_valence,
        target_bpm=target_bpm,
        exclude_recent_days=exclude_recent_days,
        exclude_tracks=exclude_tracks,
        min_popularity=min_popularity,
        top_n=max(config.MAX_TOOL_ROWS, length * 4),
        as_of=as_of,
        baseline=profile,
    )

    if candidates.empty:
        return {
            "summary": "Couldn't build a playlist: "
            + str(search_meta.get("reason", "no candidates survived the filters")),
            "name": name or "Empty playlist",
            "tracks": [],
            "meta": {"targets": targets, "search": search_meta},
        }

    selected, relaxations = select_tracks(
        candidates,
        length=length,
        max_per_artist=max_per_artist,
        max_per_genre=max_per_genre,
        seed=seed,
    )
    ordered = order_flow(selected)

    tracks: list[dict[str, Any]] = []
    for _, row in ordered.iterrows():
        tracks.append(
            {
                "position": int(row["position"]),
                "track_id": str(row["track_id"]),
                "track_name": row["track_name"],
                "artist": row["artist"],
                "genre": row["genre"],
                "bpm": row.get("bpm"),
                "energy": row.get("energy"),
                "valence": row.get("valence"),
                "popularity": row.get("popularity"),
                "chart_rank": row.get("chart_rank"),
                "trend": row.get("trend"),
                "score": row.get("score"),
                "reason": _reason(row, targets, profile),
            }
        )

    distinct_genres = int(ordered["genre"].nunique())
    distinct_artists = int(ordered["artist"].nunique())
    playlist_name = name or (f"{mood.title()} mix" if mood else "Your mix")

    summary = (
        f"Built '{playlist_name}' with {len(tracks)} track(s) across {distinct_genres} "
        f"genre(s) and {distinct_artists} artist(s), targeting energy "
        f"{targets['energy']}, valence {targets['valence']} "
        f"({targets['source']} target). "
        f"Excluded {search_meta['excluded_recent_or_explicit']} track(s) played in the "
        f"last {exclude_recent_days} days or passed in explicitly. "
    )
    if relaxations:
        summary += (
            f"The caps were loosened to {relaxations[-1]['max_per_artist']} per artist and "
            f"{relaxations[-1]['max_per_genre']} per genre to reach {len(tracks)} tracks. "
        )
    if len(tracks) < length:
        summary += f"Only {len(tracks)} of the requested {length} could be filled under these constraints."

    return {
        "summary": summary,
        "name": playlist_name,
        "seed": seed,
        "tracks": data.jsonable(tracks),
        "meta": {
            "requested_length": length,
            "mood": mood,
            "targets": targets,
            "profile": {
                "window_days": profile.get("window_days"),
                "top_genres": profile.get("top_genres"),
                "mean_energy": profile.get("mean_energy"),
                "mean_valence": profile.get("mean_valence"),
            },
            "distinct_genres": distinct_genres,
            "distinct_artists": distinct_artists,
            "caps": {"max_per_artist": max_per_artist, "max_per_genre": max_per_genre},
            "relaxations": relaxations,
            "search": search_meta,
        },
    }
