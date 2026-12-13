"""The column contract, and the alias table that lets other people's exports in.

Two sheets, two contracts:

* ``listening_history.csv`` -- one row per play.
* ``global_trends.csv``     -- one row per track, plus a chart snapshot.

Each contract has *required* columns (the sheet is unusable without them) and
*optional* columns (the sheet loads, but the features that need them are
unavailable and the tools say so rather than guessing).

``COLUMN_ALIASES`` exists so a Spotify or Kaggle export loads without the user
renaming anything: every canonical name lists the spellings seen in the wild,
normalised to lowercase-with-underscores. If a header still doesn't match,
``column_map.json`` next to the CSVs overrides the guess explicitly.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

# --- Listening history -----------------------------------------------------

#: Without these a plays sheet cannot be analysed at all.
PLAYS_REQUIRED: tuple[str, ...] = (
    "played_at",
    "track_id",
    "track_name",
    "artist",
    "genre",
    "skipped",
)

#: Nice to have. Absent columns become NaN, and the tools that depend on them
#: report the feature as unavailable instead of inventing numbers.
PLAYS_OPTIONAL: tuple[str, ...] = (
    "completed",
    "ms_played",
    "duration_ms",
    "bpm",
    "energy",
    "valence",
    "danceability",
    "acousticness",
    "time_of_day",
    "device",
    "source",
)

# --- Global catalogue ------------------------------------------------------


CATALOGUE_REQUIRED: tuple[str, ...] = (
    "track_id",
    "track_name",
    "artist",
    "genre",
    "popularity",
)

CATALOGUE_OPTIONAL: tuple[str, ...] = (
    "chart_rank",
    "prev_week_rank",
    "weeks_on_chart",
    "bpm",
    "energy",
    "valence",
    "danceability",
    "acousticness",
    "instrumentalness",
    "explicit",
    "release_year",
    "primary_market",
    "snapshot_date",
)


# --- Alias table -----------------------------------------------------------

#: canonical column name -> spellings it appears as in real exports.
#: Order matters: the first alias found in the file wins.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    # history
    "played_at": ("played_at", "playedat", "ts", "timestamp", "endtime", "playtime", "datetime"),
    "track_id": ("track_id", "trackid", "spotify_track_uri", "uri", "song_id"),
    "track_name": ("track_name", "trackname", "master_metadata_track_name", "title", "song"),
    "artist": ("artist", "artist_name", "artistname", "master_metadata_album_artist_name", "artists"),
    "genre": ("genre", "track_genre", "genres", "style"),
    "skipped": ("skipped", "skip", "is_skipped", "skip_flag"),
    "completed": ("completed", "is_completed", "finished"),
    "ms_played": ("ms_played", "msplayed", "msplay", "played_ms", "played_ms_total"),
    "duration_ms": ("duration_ms", "durationms", "duration", "track_duration_ms"),
    "bpm": ("bpm", "tempo", "beats_per_minute"),
    "energy": ("energy",),
    "valence": ("valence",),
    "danceability": ("danceability", "dance"),
    "acousticness": ("acousticness", "acoustic"),
    "time_of_day": ("time_of_day", "daypart", "part_of_day"),
    "device": ("device", "platform"),
    "source": ("source", "reason_start", "context"),
    # catalogue
    "instrumentalness": ("instrumentalness", "instrumental"),
    "popularity": ("popularity", "pop", "popularity_score"),
    "chart_rank": ("chart_rank", "chartrank", "rank", "position", "chart_position"),
    "prev_week_rank": ("prev_week_rank", "prevrank", "previous_rank", "last_week_rank"),
    "weeks_on_chart": ("weeks_on_chart", "weeks", "weeks_charting"),
    "release_year": ("release_year", "year", "released"),
    "explicit": ("explicit", "is_explicit"),
    "primary_market": ("primary_market", "market", "region", "country"),
    "snapshot_date": ("snapshot_date", "chart_date", "week_ending"),
}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalise_header(name: str) -> str:
    """'Track Name' / 'track-name' / 'trackName' -> 'trackname'.

    Deliberately aggressive: case, spaces, dashes, dots and BOMs all collapse,
    so `master_metadata_track_name` and `Master Metadata Track Name` both match.
    """
    cleaned = _NON_ALNUM.sub("", str(name).strip().lstrip("\ufeff").lower())
    return cleaned


def _alias_index() -> dict[str, dict[str, str]]:
    """canonical -> {normalised alias -> canonical alias}."""
    return {
        canonical: {normalise_header(alias): alias for alias in aliases}
        for canonical, aliases in COLUMN_ALIASES.items()
    }


def resolve_columns(
    headers: Iterable[str],
    required: Iterable[str],
    optional: Iterable[str] = (),
    explicit_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Work out which source column fills each canonical slot.

    Returns ``(resolved, missing)`` where ``resolved`` maps
    canonical -> actual header in the file, and ``missing`` lists the required
    canonical names that could not be found.

    An ``explicit_map`` entry (canonical -> source header, from
    ``column_map.json``) always wins over the alias table.
    """
    headers = [str(h) for h in headers]
    by_normalised = {normalise_header(h): h for h in headers}
    aliases = _alias_index()
    explicit_map = explicit_map or {}

    resolved: dict[str, str] = {}
    missing: list[str] = []

    for canonical in (*required, *optional):
        source: str | None = None

        # 1. An explicit mapping beats everything else.
        wanted = explicit_map.get(canonical)
        if wanted:
            if wanted in headers:
                source = wanted
            elif normalise_header(wanted) in by_normalised:
                source = by_normalised[normalise_header(wanted)]

        # 2. Otherwise the alias table, in declaration order.
        if source is None:
            for normalised_alias, _original in aliases.get(canonical, {}).items():
                if normalised_alias in by_normalised:
                    source = by_normalised[normalised_alias]
                    break

        if source is None:
            if canonical in set(required):
                missing.append(canonical)
        else:
            resolved[canonical] = source

    return resolved, missing


def rename_map(resolved: Mapping[str, str]) -> dict[str, str]:
    """Invert `resolved` into a pandas ``rename`` mapping, dropping the columns
    whose source header already equals the canonical name."""
    return {source: canonical for canonical, source in resolved.items() if source != canonical}
