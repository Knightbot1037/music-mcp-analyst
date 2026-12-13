"""Shared fixtures.

The analysis tests run against a twenty-row hand-built dataset rather than the
6,500-row sample, so every expected number can be worked out by reading the
fixture instead of trusting whatever the generator happened to produce.

The fixture is shaped to contain the same *kinds* of pattern as the real data:
three months with distinct moods, one month with a skip spike, and three
listening slots with different energy.
"""

from __future__ import annotations

import pandas as pd
import pytest

from music_mcp import data

#: (month, hour, genre, artist, valence, energy, bpm, skips_in_four)
MONTH_PLAN = [
    ("2026-01", 2, "lo-fi", "Artist A", 0.20, 0.20, 70.0, 1),   # late_night, dimmest
    ("2026-02", 18, "house", "Artist B", 0.60, 0.60, 120.0, 0),  # evening, brightest
    ("2026-03", 10, "metal", "Artist C", 0.40, 0.40, 95.0, 3),   # morning, skip spike
]

#: Tracks the listener never played, so the playlist builder has a pool.
CATALOGUE_EXTRA = [
    # track_id, genre, energy, valence, bpm, popularity, chart_rank, prev_week_rank
    ("trk_101", "lo-fi", 0.25, 0.35, 80.0, 40.0, None, None),
    ("trk_102", "lo-fi", 0.30, 0.42, 86.0, 55.0, 120, 140),   # climbed 20 -> rising
    ("trk_103", "house", 0.82, 0.68, 124.0, 70.0, 40, 30),    # fell 10 -> falling
    ("trk_104", "house", 0.75, 0.60, 120.0, 62.0, 41, 40),    # steady
    ("trk_105", "metal", 0.90, 0.30, 150.0, 25.0, None, None),
    ("trk_106", "metal", 0.88, 0.28, 145.0, 30.0, 150, 150),  # steady
    ("trk_107", "indie pop", 0.55, 0.65, 110.0, 78.0, 12, 25),  # climbed 13 -> rising
    ("trk_108", "indie pop", 0.45, 0.55, 100.0, 90.0, 3, 3),  # steady, most popular
]


def build_plays_raw() -> pd.DataFrame:
    """Twelve plays: four per month, all four sharing their month's profile."""
    rows = []
    track_no = 0
    for month, hour, genre, artist, valence, energy, bpm, skips in MONTH_PLAN:
        for index in range(4):
            track_no += 1
            rows.append(
                {
                    "played_at": f"{month}-{index + 1:02d}T{hour:02d}:00:00+05:30",
                    "track_id": f"trk_{track_no:03d}",
                    "track_name": f"Track {track_no}",
                    "artist": artist,
                    "genre": genre,
                    "skipped": index < skips,
                    "completed": index >= skips,
                    "ms_played": 20_000 if index < skips else 190_000,
                    "duration_ms": 200_000,
                    "bpm": bpm,
                    "energy": energy,
                    "valence": valence,
                    "danceability": 0.5,
                    "acousticness": 0.3,
                    "device": "phone",
                    "source": "playlist",
                }
            )
    return pd.DataFrame(rows)


def build_catalogue_raw() -> pd.DataFrame:
    """The twelve played tracks plus eight the listener has never played."""
    rows = []
    track_no = 0
    for _month, _hour, genre, artist, valence, energy, bpm, _skips in MONTH_PLAN:
        for index in range(4):
            track_no += 1
            rows.append(
                {
                    "track_id": f"trk_{track_no:03d}",
                    "track_name": f"Track {track_no}",
                    "artist": artist,
                    "genre": genre,
                    "popularity": 50.0,
                    "chart_rank": 50 if index == 0 else None,
                    "prev_week_rank": 55 if index == 0 else None,
                    "bpm": bpm,
                    "energy": energy,
                    "valence": valence,
                    "danceability": 0.5,
                    "acousticness": 0.3,
                    "instrumentalness": 0.2,
                }
            )

    for track_id, genre, energy, valence, bpm, popularity, rank, previous in CATALOGUE_EXTRA:
        rows.append(
            {
                "track_id": track_id,
                "track_name": f"Track {track_id[-3:]}",
                "artist": f"New Artist {track_id[-1]}",
                "genre": genre,
                "popularity": popularity,
                "chart_rank": rank,
                "prev_week_rank": previous,
                "bpm": bpm,
                "energy": energy,
                "valence": valence,
                "danceability": 0.5,
                "acousticness": 0.3,
                "instrumentalness": 0.2,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def plays_raw() -> pd.DataFrame:
    return build_plays_raw()


@pytest.fixture
def catalogue_raw() -> pd.DataFrame:
    return build_catalogue_raw()


@pytest.fixture
def plays(plays_raw: pd.DataFrame) -> pd.DataFrame:
    """The frame shape every analysis function expects."""
    return data.prepare_plays(plays_raw)


@pytest.fixture
def catalogue(catalogue_raw: pd.DataFrame) -> pd.DataFrame:
    return data.prepare_catalogue(catalogue_raw)


@pytest.fixture
def dataset_dir(tmp_path, monkeypatch):
    """Write a pair of CSVs and point MUSIC_DATA_DIR at them.

    Returns a callable so a test can override either sheet, or deliberately
    write a broken one.
    """

    def write(
        plays_frame: pd.DataFrame | None = None,
        catalogue_frame: pd.DataFrame | None = None,
        *,
        plays_name: str = "listening_history.csv",
        catalogue_name: str = "global_trends.csv",
    ) -> tmp_path:
        if plays_frame is not None:
            plays_frame.to_csv(tmp_path / plays_name, index=False)
        if catalogue_frame is not None:
            catalogue_frame.to_csv(tmp_path / catalogue_name, index=False)
        monkeypatch.setenv("MUSIC_DATA_DIR", str(tmp_path))
        data.reset_cache()
        return tmp_path

    yield write
    data.reset_cache()


@pytest.fixture
def loaded_dataset(dataset_dir, plays_raw, catalogue_raw):
    """The canonical two-sheet dataset, written to disk and loaded."""
    dataset_dir(plays_raw, catalogue_raw)
    return data.load_plays(), data.load_catalogue()


@pytest.fixture
def real_dataset():
    """The committed sample data, skipped when it isn't present."""
    from music_mcp import config

    if not (config.listening_history_path().exists() and config.global_trends_path().exists()):
        pytest.skip("sample data not generated")
    data.reset_cache()
    return data.load_plays(), data.load_catalogue()
