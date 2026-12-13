"""The column contract: aliases, explicit overrides, and what counts as missing."""

from __future__ import annotations

from music_mcp import schema


def test_normalise_header_collapses_noise():
    assert schema.normalise_header("Track Name") == "trackname"
    assert schema.normalise_header("track-name") == "trackname"
    assert schema.normalise_header("trackName") == "trackname"
    assert schema.normalise_header("  track_name  ") == "trackname"
    assert schema.normalise_header("\ufeffplayed_at") == "playedat"


def test_canonical_headers_resolve_to_themselves():
    resolved, missing = schema.resolve_columns(
        ["played_at", "track_id", "track_name", "artist", "genre", "skipped"],
        required=schema.PLAYS_REQUIRED,
    )
    assert missing == []
    assert resolved["played_at"] == "played_at"
    # Nothing to rename when the file already uses canonical names.
    assert schema.rename_map(resolved) == {}


def test_spotify_style_headers_resolve_through_aliases():
    headers = [
        "ts",
        "spotify_track_uri",
        "master_metadata_track_name",
        "master_metadata_album_artist_name",
        "track_genre",
        "skipped",
        "ms_played",
    ]
    resolved, missing = schema.resolve_columns(headers, required=schema.PLAYS_REQUIRED)

    assert missing == []
    assert resolved["played_at"] == "ts"
    assert resolved["track_id"] == "spotify_track_uri"
    assert resolved["track_name"] == "master_metadata_track_name"
    assert resolved["artist"] == "master_metadata_album_artist_name"
    assert resolved["genre"] == "track_genre"

    renamed = schema.rename_map(resolved)
    assert renamed["ts"] == "played_at"
    assert renamed["master_metadata_track_name"] == "track_name"


def test_missing_required_columns_are_reported_by_canonical_name():
    resolved, missing = schema.resolve_columns(
        ["played_at", "track_id", "track_name", "artist"],
        required=schema.PLAYS_REQUIRED,
    )
    assert "genre" in missing
    assert "skipped" in missing
    assert resolved["played_at"] == "played_at"


def test_optional_columns_are_not_reported_as_missing():
    resolved, missing = schema.resolve_columns(
        ["played_at", "track_id", "track_name", "artist", "genre", "skipped"],
        required=schema.PLAYS_REQUIRED,
        optional=schema.PLAYS_OPTIONAL,
    )
    assert missing == []
    assert "energy" not in resolved


def test_explicit_map_beats_the_alias_table():
    headers = ["ts", "track_id", "track_name", "artist", "genre", "skipped", "when"]
    resolved, missing = schema.resolve_columns(
        headers,
        required=schema.PLAYS_REQUIRED,
        explicit_map={"played_at": "when"},
    )
    assert missing == []
    assert resolved["played_at"] == "when"


def test_explicit_map_accepts_a_differently_cased_header():
    headers = ["Played At", "track_id", "track_name", "artist", "genre", "skipped"]
    resolved, missing = schema.resolve_columns(
        headers,
        required=schema.PLAYS_REQUIRED,
        explicit_map={"played_at": "PLAYED AT"},
    )
    assert missing == []
    assert resolved["played_at"] == "Played At"


def test_catalogue_contract_requires_popularity():
    resolved, missing = schema.resolve_columns(
        ["track_id", "track_name", "artist", "genre"],
        required=schema.CATALOGUE_REQUIRED,
    )
    assert missing == ["popularity"]
