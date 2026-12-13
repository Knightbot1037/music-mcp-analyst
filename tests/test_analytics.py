"""Single-sheet analysis against a fixture whose answers can be checked by hand.

The fixture is three months of four plays:

    2026-01  lo-fi  valence 0.20  energy 0.20  1 of 4 skipped  hour 02
    2026-02  house  valence 0.60  energy 0.60  0 of 4 skipped  hour 18
    2026-03  metal  valence 0.40  energy 0.40  3 of 4 skipped  hour 10

So: brightness peaks in February, skips spike in March, late nights are the
calmest slot, and Artist B is the favourite once skips are priced in.
"""

from __future__ import annotations

import pytest

from music_mcp import analytics

# ---------------------------------------------------------------------------
# Period summaries
# ---------------------------------------------------------------------------


def test_period_summary_counts_and_totals(plays):
    result = analytics.summarise_periods(plays, granularity="month")

    assert [row["period"] for row in result["rows"]] == ["2026-01", "2026-02", "2026-03"]
    assert result["totals"]["plays"] == 12
    assert result["totals"]["unique_tracks"] == 12
    assert result["totals"]["unique_artists"] == 3
    assert result["totals"]["skip_rate"] == pytest.approx(4 / 12, abs=1e-4)
    assert result["totals"]["hours"] == pytest.approx(0.44, abs=0.01)


def test_period_summary_reports_the_top_genre_each_period(plays):
    result = analytics.summarise_periods(plays)
    by_period = {row["period"]: row["top_genre"] for row in result["rows"]}
    assert by_period == {"2026-01": "lo-fi", "2026-02": "house", "2026-03": "metal"}


def test_period_summary_respects_the_date_filter(plays):
    result = analytics.summarise_periods(plays, start="2026-02-01", end="2026-02-28")
    assert len(result["rows"]) == 1
    assert result["rows"][0]["period"] == "2026-02"
    assert result["totals"]["plays"] == 4


def test_period_summary_outside_the_data_range_explains_itself(plays):
    result = analytics.summarise_periods(plays, start="2024-01-01", end="2024-12-31")
    assert result["rows"] == []
    assert "No plays" in result["summary"]
    assert result["meta"]["available_range"]["first_play"] == "2026-01-01"


def test_quarterly_granularity_collapses_months(plays):
    result = analytics.summarise_periods(plays, granularity="quarter")
    assert len(result["rows"]) == 1
    assert result["rows"][0]["period"] == "2026-Q1"


# ---------------------------------------------------------------------------
# Mood
# ---------------------------------------------------------------------------


def test_mood_trend_finds_the_brightest_and_darkest_months(plays):
    result = analytics.mood_trend(plays, granularity="month")
    assert "2026-02" in result["summary"]
    assert "2026-01" in result["summary"]

    by_period = {row["period"]: row for row in result["rows"]}
    assert by_period["2026-02"]["mean_valence"] == pytest.approx(0.60, abs=1e-3)
    assert by_period["2026-01"]["mean_valence"] == pytest.approx(0.20, abs=1e-3)


def test_mood_trend_flags_notable_shifts(plays):
    result = analytics.mood_trend(plays)
    # February jumps +0.40 in valence, March falls -0.20.
    assert result["meta"]["notable_shifts"] == ["2026-02", "2026-03"]


def test_mood_trend_deltas_are_signed_against_the_previous_period(plays):
    result = analytics.mood_trend(plays)
    by_period = {row["period"]: row for row in result["rows"]}
    assert by_period["2026-02"]["delta_valence"] == pytest.approx(0.40, abs=1e-3)
    assert by_period["2026-03"]["delta_valence"] == pytest.approx(-0.20, abs=1e-3)


# ---------------------------------------------------------------------------
# Skips
# ---------------------------------------------------------------------------


def test_skip_analysis_flags_the_spike_month(plays):
    result = analytics.skip_rates(plays, group_by="month")
    assert result["meta"]["flagged"] == ["2026-03"]
    by_period = {row["period"]: row for row in result["rows"]}
    assert by_period["2026-03"]["skip_rate"] == pytest.approx(0.75, abs=1e-4)


def test_skip_analysis_by_genre_ranks_the_worst_offender(plays):
    result = analytics.skip_rates(plays, group_by="genre")
    assert result["rows"][0]["genre"] == "metal"
    assert result["rows"][0]["skip_rate"] == pytest.approx(0.75, abs=1e-4)


def test_skip_analysis_rejects_an_unknown_dimension(plays):
    result = analytics.skip_rates(plays, group_by="moon_phase")
    assert result["rows"] == []
    assert "group_by must be one of" in result["summary"]


def test_skip_analysis_min_plays_filters_noise(plays):
    result = analytics.skip_rates(plays, group_by="artist", min_plays=5)
    assert result["rows"] == []
    assert "noise" in result["summary"]


# ---------------------------------------------------------------------------
# Genre mix
# ---------------------------------------------------------------------------


def test_genre_drift_returns_a_share_per_period(plays):
    result = analytics.genre_drift(plays, granularity="month")
    assert len(result["rows"]) == 3
    # One genre per month in the fixture, so each share is 1.0
    for row in result["rows"]:
        shares = [v for k, v in row.items() if k != "period"]
        assert max(shares) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# When they listen
# ---------------------------------------------------------------------------


def test_time_of_day_profile_separates_the_slots(plays):
    result = analytics.time_of_day_profile(plays)
    by_slot = {row["time_of_day"]: row for row in result["rows"]}

    assert set(by_slot) == {"late_night", "morning", "evening"}
    assert by_slot["late_night"]["mean_energy"] == pytest.approx(0.20, abs=1e-3)
    assert by_slot["evening"]["mean_energy"] == pytest.approx(0.60, abs=1e-3)
    assert by_slot["late_night"]["share_of_plays"] == pytest.approx(1 / 3, abs=1e-3)
    assert by_slot["late_night"]["top_genre"] == "lo-fi"


def test_time_of_day_profile_includes_an_hourly_breakdown(plays):
    result = analytics.time_of_day_profile(plays)
    assert [row["hour"] for row in result["by_hour"]] == [2, 10, 18]


def test_time_of_day_profile_splits_weekday_from_weekend(plays):
    result = analytics.time_of_day_profile(plays)
    day_types = {row["day_type"] for row in result["by_day_type"]}
    assert day_types <= {"weekday", "weekend"}


# ---------------------------------------------------------------------------
# Favourites
# ---------------------------------------------------------------------------


def test_artist_affinity_prices_in_skips(plays):
    result = analytics.artist_affinity(plays)
    # A: 4 plays, 25% skipped. B: 4 plays, none skipped. C: 4 plays, 75% skipped.
    assert result["rows"][0]["artist"] == "Artist B"
    assert result["rows"][0]["affinity_score"] == pytest.approx(1.0, abs=1e-3)
    assert result["rows"][-1]["artist"] == "Artist C"


def test_artist_affinity_reports_the_window_it_used(plays):
    result = analytics.artist_affinity(plays, days=45)
    assert result["meta"]["days"] == 45
    assert result["meta"]["window_plays"] == 8


# ---------------------------------------------------------------------------
# Windows and baselines
# ---------------------------------------------------------------------------


def test_window_ending_anchors_on_the_data_not_the_wall_clock(plays):
    # The fixture ends 2026-03-04. A 45-day window starts mid-January, so
    # February and March survive and January does not.
    window = analytics.window_ending(plays, days=45)
    assert len(window) == 8
    assert set(window["month"]) == {"2026-02", "2026-03"}


def test_window_ending_can_be_anchored_explicitly(plays):
    # 20 days before 15 February starts on 26 January, so only February plays
    # survive -- and nothing after 15 February leaks in either.
    window = analytics.window_ending(plays, days=20, as_of="2026-02-15")
    assert set(window["month"]) == {"2026-02"}
    assert window["played_at_local"].max() <= __import__("pandas").Timestamp("2026-02-15", tz="Asia/Kolkata")


def test_listener_baseline_summarises_taste(plays):
    baseline = analytics.listener_baseline(plays, days=90)
    assert baseline["plays"] == 12
    assert baseline["mean_energy"] == pytest.approx(0.40, abs=1e-3)
    assert baseline["mean_valence"] == pytest.approx(0.40, abs=1e-3)
    assert set(baseline["genre_share"]) == {"lo-fi", "house", "metal"}
    assert baseline["genre_share"]["house"] == pytest.approx(1 / 3, abs=1e-3)
