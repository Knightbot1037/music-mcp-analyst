"""Loading, validation, derived columns, caching and the JSON helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from music_mcp import data

# ---------------------------------------------------------------------------
# Failure modes: the messages the model will relay to a user
# ---------------------------------------------------------------------------


def test_missing_file_names_the_file_and_the_path(dataset_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_DATA_DIR", str(tmp_path / "nowhere"))
    data.reset_cache()
    with pytest.raises(data.DatasetError) as excinfo:
        data.load_plays()
    message = str(excinfo.value)
    assert "listening_history.csv" in message
    assert "nowhere" in message


def test_missing_column_names_the_column_and_suggests_a_fix(dataset_dir, plays_raw):
    broken = plays_raw.drop(columns=["skipped"])
    dataset_dir(broken, None)
    with pytest.raises(data.DatasetError) as excinfo:
        data.load_plays()
    message = str(excinfo.value)
    assert "skipped" in message
    assert "column_map.json" in message


def test_empty_file_is_rejected(dataset_dir, tmp_path, monkeypatch):
    (tmp_path / "listening_history.csv").write_text("")
    monkeypatch.setenv("MUSIC_DATA_DIR", str(tmp_path))
    data.reset_cache()
    with pytest.raises(data.DatasetError):
        data.load_plays()


def test_unparseable_timestamp_explains_the_expected_format(dataset_dir, plays_raw):
    broken = plays_raw.copy()
    broken["played_at"] = "not a date"
    dataset_dir(broken, None)
    with pytest.raises(data.DatasetError) as excinfo:
        data.load_plays()
    assert "played_at" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values,expected",
    [
        (["true", "false", "true", "false"], [True, False, True, False]),
        (["1", "0", "1", "0"], [True, False, True, False]),
        (["yes", "no", "yes", "no"], [True, False, True, False]),
        ([1, 0, 1, 0], [True, False, True, False]),
    ],
)
def test_booleans_normalised_from_every_common_spelling(dataset_dir, plays_raw, values, expected):
    frame = plays_raw.head(4).copy()
    frame["skipped"] = values
    dataset_dir(frame, None)
    loaded = data.load_plays()
    assert loaded["skipped"].tolist() == expected
    assert loaded["skipped"].dtype == bool


def test_timestamps_are_parsed_and_localised(loaded_dataset):
    plays, _ = loaded_dataset
    assert str(plays["played_at"].dt.tz) == "UTC"
    assert str(plays["played_at_local"].dt.tz) == "Asia/Kolkata"


def test_derived_period_columns(loaded_dataset):
    plays, _ = loaded_dataset
    row = plays.iloc[0]
    assert row["month"] == "2026-01"
    assert row["quarter"] == "2026-Q1"
    assert row["year"] == 2026
    assert row["date"] == "2026-01-01"
    assert row["week"].startswith("2026-W")
    assert row["hour"] == 2
    assert row["is_weekend"] in (True, False)
    assert row["minutes_played"] == pytest.approx(20_000 / 60_000, abs=1e-3)


def test_time_of_day_is_derived_when_absent(loaded_dataset):
    plays, _ = loaded_dataset
    # hours in the fixture are 2 (late night), 10 (morning), 18 (evening)
    assert set(plays["time_of_day"]) == {"late_night", "morning", "evening"}


def test_plays_are_sorted_oldest_first(loaded_dataset):
    plays, _ = loaded_dataset
    assert plays["played_at"].is_monotonic_increasing
    assert plays["play_id"].is_unique


def test_catalogue_trend_is_derived_not_read(loaded_dataset):
    _, catalogue = loaded_dataset
    trends = catalogue.set_index("track_id")["trend"]

    assert trends["trk_102"] == "rising"   # 140 -> 120
    assert trends["trk_103"] == "falling"  # 30 -> 40
    assert trends["trk_104"] == "steady"   # 40 -> 41
    assert trends["trk_101"] == "uncharted"


def test_catalogue_rank_change_is_signed_so_positive_means_climbing(loaded_dataset):
    _, catalogue = loaded_dataset
    row = catalogue.set_index("track_id").loc["trk_102"]
    assert row["rank_change"] == 20


def test_catalogue_deduplicates_track_ids(dataset_dir, catalogue_raw):
    doubled = pd.concat([catalogue_raw, catalogue_raw.iloc[[0]]], ignore_index=True)
    dataset_dir(None, doubled)
    catalogue = data.load_catalogue()
    assert catalogue["track_id"].is_unique


# ---------------------------------------------------------------------------
# Period keys and date filtering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "granularity,expected",
    [("month", "2026-02"), ("quarter", "2026-Q1"), ("year", "2026"), ("week", "2026-W05")],
)
def test_period_key_granularities(plays, granularity, expected):
    keys = data.period_key(plays["played_at_local"], granularity)
    # 2026-02-01 is in ISO week 5
    assert keys.iloc[4] == expected


def test_period_key_rejects_unknown_granularity(plays):
    with pytest.raises(data.DatasetError):
        data.period_key(plays["played_at_local"], "fortnight")


def test_date_filter_includes_both_ends(plays):
    single_day = data.apply_date_filter(plays, start="2026-02-02", end="2026-02-02")
    assert len(single_day) == 1
    assert single_day.iloc[0]["date"] == "2026-02-02"


def test_date_filter_end_of_day_is_inclusive(plays):
    through_february = data.apply_date_filter(plays, start="2026-02-01", end="2026-02-28")
    assert len(through_february) == 4
    assert set(through_february["month"]) == {"2026-02"}


def test_date_filter_without_bounds_is_a_noop(plays):
    assert len(data.apply_date_filter(plays)) == len(plays)


def test_to_ist_accepts_bare_dates_and_offsets():
    assert str(data.to_ist("2026-03-01").tz) == "Asia/Kolkata"
    converted = data.to_ist("2026-03-01T00:00:00+00:00")
    assert converted.hour == 5  # 00:00 UTC is 05:30 IST


# ---------------------------------------------------------------------------
# JSON safety
# ---------------------------------------------------------------------------


def test_jsonable_converts_everything_a_json_encoder_chokes_on():
    payload = {
        "nan": float("nan"),
        "numpy_int": np.int64(7),
        "numpy_float": np.float64(0.5),
        "numpy_bool": np.bool_(True),
        "timestamp": pd.Timestamp("2026-03-01T10:00:00+05:30"),
        "missing": pd.NA,
        "list": [np.int32(1), float("nan")],
    }
    cleaned = data.jsonable(payload)

    assert cleaned["nan"] is None
    assert cleaned["numpy_int"] == 7 and isinstance(cleaned["numpy_int"], int)
    assert cleaned["numpy_float"] == 0.5
    assert cleaned["numpy_bool"] is True
    assert cleaned["timestamp"].startswith("2026-03-01T10:00:00")
    assert cleaned["missing"] is None
    assert cleaned["list"] == [1, None]

    import json

    json.dumps(cleaned)  # must not raise


def test_to_records_rounds_floats_and_caps_nothing(loaded_dataset):
    plays, _ = loaded_dataset
    records = data.to_records(plays.head(3))
    assert len(records) == 3
    assert isinstance(records[0]["energy"], float)
    assert len(str(records[0]["energy"]).split(".")[-1]) <= 3


def test_rows_or_empty_caps_the_payload(loaded_dataset):
    plays, _ = loaded_dataset
    assert len(data.rows_or_empty(plays, limit=5)) == 5
    assert data.rows_or_empty(plays.iloc[0:0]) == []


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


def test_cache_returns_the_same_object(loaded_dataset):
    first = data.load_plays()
    second = data.load_plays()
    assert first is second


def test_reset_cache_forces_a_reload(loaded_dataset):
    first = data.load_plays()
    data.reset_cache()
    second = data.load_plays()
    assert first is not second
    assert len(first) == len(second)


def test_cache_notices_a_rewritten_file(dataset_dir, plays_raw, catalogue_raw):
    dataset_dir(plays_raw, catalogue_raw)
    assert len(data.load_plays()) == 12

    trimmed = plays_raw.head(6)
    dataset_dir(trimmed, catalogue_raw)
    assert len(data.load_plays()) == 6


# ---------------------------------------------------------------------------
# Describing the dataset
# ---------------------------------------------------------------------------


def test_coverage_report_counts_unmatched_plays(dataset_dir, plays_raw, catalogue_raw):
    with_local = pd.concat(
        [
            plays_raw,
            plays_raw.head(1).assign(track_id="loc_001", track_name="Field Recording"),
        ],
        ignore_index=True,
    )
    dataset_dir(with_local, catalogue_raw)
    report = data.coverage_report()

    assert report["plays"] == 13
    assert report["played_tracks_missing_from_catalogue"] == 1
    assert report["plays_missing_from_catalogue"] == 1
    assert report["missing_examples"] == ["loc_001"]
    assert 0 < report["share_of_plays_matched"] < 1


def test_date_bounds_reports_the_local_range(loaded_dataset):
    plays, _ = loaded_dataset
    bounds = data.date_bounds(plays)
    assert bounds["first_play"] == "2026-01-01"
    assert bounds["last_play"] == "2026-03-04"
    assert bounds["months_covered"] == 3


def test_available_features_reports_what_is_missing(dataset_dir, plays_raw):
    without_features = plays_raw.drop(columns=["energy", "valence"])
    dataset_dir(without_features, None)
    plays = data.load_plays()
    features = data.available_features(plays)

    assert features["bpm"] is True
    assert features["energy"] is False
    assert features["valence"] is False
