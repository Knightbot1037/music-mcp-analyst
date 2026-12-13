"""Playlist generation: the guarantees are what matter, not the exact picks.

Every test here is written against a *property* (no duplicates, caps respected,
exclusions honoured, reproducible) rather than a golden list of track ids, so the
suite doesn't break every time a scoring weight is tuned.
"""

from __future__ import annotations

import pandas as pd
import pytest

from music_mcp import playlist

# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


def test_build_profile_summarises_the_listener(plays):
    profile = playlist.build_profile(plays, window_days=90)
    assert profile["window_plays"] == 12
    assert profile["mean_energy"] == pytest.approx(0.40, abs=1e-3)
    assert "house" in profile["top_genres"]
    assert profile["top_artists"][0] in {"Artist A", "Artist B", "Artist C"}


# ---------------------------------------------------------------------------
# The core guarantees
# ---------------------------------------------------------------------------


def test_playlist_hits_the_requested_length(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=10, exclude_recent_days=0, seed=1
    )
    assert len(result["tracks"]) == 10
    assert result["meta"]["requested_length"] == 10


def test_playlist_never_repeats_a_track(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=10, exclude_recent_days=0, seed=1
    )
    ids = [track["track_id"] for track in result["tracks"]]
    assert len(ids) == len(set(ids))


def test_playlist_respects_the_artist_cap(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=10, exclude_recent_days=0, max_per_artist=1, seed=1
    )
    artists = [track["artist"] for track in result["tracks"]]
    assert len(artists) == len(set(artists))


def test_playlist_respects_the_genre_cap(plays, catalogue):
    # 4 genres x 2 = 8, so a length of 8 is reachable without relaxing the cap.
    result = playlist.create_playlist(
        plays, catalogue, length=8, exclude_recent_days=0, max_per_genre=2, seed=1
    )
    counts: dict[str, int] = {}
    for track in result["tracks"]:
        counts[track["genre"]] = counts.get(track["genre"], 0) + 1
    assert max(counts.values()) <= 2


def test_playlist_excludes_the_recent_window(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=6, exclude_recent_days=21, seed=1
    )
    cutoff = plays["played_at_local"].max() - pd.Timedelta(days=21)
    recent_ids = set(plays.loc[plays["played_at_local"] > cutoff, "track_id"])
    chosen = {track["track_id"] for track in result["tracks"]}

    assert not (chosen & recent_ids)
    assert result["meta"]["search"]["excluded_recent_or_explicit"] == len(recent_ids)


def test_playlist_excludes_tracks_passed_in_explicitly(plays, catalogue):
    result = playlist.create_playlist(
        plays,
        catalogue,
        length=6,
        exclude_recent_days=0,
        exclude_tracks=["trk_101", "trk_102"],
        seed=1,
    )
    chosen = {track["track_id"] for track in result["tracks"]}
    assert not (chosen & {"trk_101", "trk_102"})


def test_playlist_is_reproducible_for_a_seed(plays, catalogue):
    first = playlist.create_playlist(plays, catalogue, length=8, exclude_recent_days=0, seed=42)
    second = playlist.create_playlist(plays, catalogue, length=8, exclude_recent_days=0, seed=42)
    assert [t["track_id"] for t in first["tracks"]] == [t["track_id"] for t in second["tracks"]]


def test_different_seeds_still_produce_valid_playlists(plays, catalogue):
    first = playlist.create_playlist(plays, catalogue, length=8, exclude_recent_days=0, seed=1)
    second = playlist.create_playlist(plays, catalogue, length=8, exclude_recent_days=0, seed=2)
    for result in (first, second):
        ids = [t["track_id"] for t in result["tracks"]]
        assert len(ids) == len(set(ids)) == 8


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_order_flow_opens_on_the_calmest_track_and_does_not_end_on_the_loudest(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=10, exclude_recent_days=0, seed=1
    )
    energies = [track["energy"] for track in result["tracks"]]

    assert energies[0] == min(energies)
    assert energies[-1] < max(energies)


def test_order_flow_numbers_positions_from_one(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=5, exclude_recent_days=0, seed=1
    )
    assert [track["position"] for track in result["tracks"]] == [1, 2, 3, 4, 5]


def test_order_flow_is_a_noop_for_very_short_lists():
    frame = pd.DataFrame(
        [
            {"track_id": "a", "energy": 0.2},
            {"track_id": "b", "energy": 0.9},
        ]
    )
    ordered = playlist.order_flow(frame)
    assert list(ordered["track_id"]) == ["a", "b"]


# ---------------------------------------------------------------------------
# Honest reporting
# ---------------------------------------------------------------------------


def test_short_playlist_is_reported_not_hidden(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=50, exclude_recent_days=0, seed=1
    )
    assert len(result["tracks"]) < 50
    assert "Only" in result["summary"]


def test_empty_candidate_pool_explains_itself(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=5, exclude_recent_days=0, min_popularity=99, seed=1
    )
    assert result["tracks"] == []
    assert "Couldn't build a playlist" in result["summary"]


def test_every_track_carries_a_reason(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=8, exclude_recent_days=0, seed=1
    )
    assert all(track["reason"] for track in result["tracks"])


def test_playlist_records_the_target_it_aimed_for(plays, catalogue):
    result = playlist.create_playlist(
        plays, catalogue, length=5, mood="late-night", exclude_recent_days=0, seed=1
    )
    targets = result["meta"]["targets"]
    assert targets["source"] == "mood"
    assert targets["energy"] == pytest.approx(0.30)
    assert result["name"] == "Late-Night mix"


def test_explicit_targets_override_the_mood(plays, catalogue):
    result = playlist.create_playlist(
        plays,
        catalogue,
        length=5,
        mood="chill",
        target_energy=0.9,
        exclude_recent_days=0,
        seed=1,
    )
    assert result["meta"]["targets"]["energy"] == pytest.approx(0.9)
    assert result["meta"]["targets"]["source"] == "explicit"
