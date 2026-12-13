"""Cross-sheet behaviour: the join, the taste comparison, and candidate search."""

from __future__ import annotations

import pandas as pd
import pytest

from music_mcp import trends

# ---------------------------------------------------------------------------
# The join
# ---------------------------------------------------------------------------


def test_chart_context_join_keeps_unmatched_plays(plays, catalogue):
    with_local = pd.concat(
        [plays, plays.head(1).assign(track_id="loc_001")], ignore_index=True
    )
    joined = trends.attach_chart_context(with_local, catalogue)

    assert len(joined) == len(with_local)  # a left join, nothing dropped
    local_row = joined[joined["track_id"] == "loc_001"].iloc[0]
    assert pd.isna(local_row["popularity"])
    assert pd.isna(local_row["chart_rank"])


def test_chart_context_join_attaches_rank_and_trend(plays, catalogue):
    joined = trends.attach_chart_context(plays, catalogue)
    # trk_005 is charted in the fixture: rank 50, was 55 -> climbed 5 -> rising.
    row = joined.set_index("track_id").loc["trk_005"]
    assert row["chart_rank"] == 50
    assert row["trend"] == "rising"


# ---------------------------------------------------------------------------
# Genre baseline
# ---------------------------------------------------------------------------


def test_genre_baseline_shares_sum_to_one(catalogue):
    baseline = trends.genre_baseline(catalogue)
    assert baseline["catalogue_share"].sum() == pytest.approx(1.0, abs=1e-6)
    assert baseline["chart_share"].sum() == pytest.approx(1.0, abs=1e-6)


def test_genre_baseline_weights_chart_share_by_popularity(catalogue):
    baseline = trends.genre_baseline(catalogue).set_index("genre")
    # indie pop has only two tracks but the highest popularities (78, 90).
    assert baseline.loc["indie pop", "catalogue_tracks"] == 2
    assert baseline.loc["indie pop", "chart_share"] > baseline.loc["indie pop", "catalogue_share"]


# ---------------------------------------------------------------------------
# Taste vs charts
# ---------------------------------------------------------------------------


def test_compare_taste_over_and_under_indexes(plays, catalogue):
    result = trends.compare_taste_with_charts(plays, catalogue, days=90, top_n=10)
    rows = result["rows"]
    assert rows, "expected at least one genre row"

    over = rows[0]
    under = rows[-1]
    assert over["over_index"] >= under["over_index"]
    assert over["genre"] == "metal"       # all metal plays, little chart weight
    assert under["genre"] == "indie pop"  # heavily popular, never played


def test_compare_taste_reports_how_much_of_the_library_is_charted(plays, catalogue):
    result = trends.compare_taste_with_charts(plays, catalogue, days=90)
    # One of every four fixture tracks is charted.
    assert result["meta"]["share_of_plays_charted"] == pytest.approx(0.25, abs=1e-3)
    assert result["meta"]["your_mean_popularity"] == pytest.approx(50.0, abs=0.1)


def test_compare_taste_handles_an_empty_window(plays, catalogue):
    result = trends.compare_taste_with_charts(plays, catalogue, days=1, as_of="2020-01-01")
    assert result["rows"] == []
    assert "No plays" in result["summary"]


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def test_resolve_targets_uses_a_mood_preset():
    targets = trends.resolve_targets(mood="chill")
    assert targets["energy"] == pytest.approx(0.32)
    assert targets["valence"] == pytest.approx(0.45)
    assert targets["source"] == "mood"


def test_explicit_numbers_beat_the_preset():
    targets = trends.resolve_targets(mood="chill", target_energy=0.9)
    assert targets["energy"] == pytest.approx(0.9)
    assert targets["valence"] == pytest.approx(0.45)  # still from the preset
    assert targets["source"] == "explicit"


def test_targets_fall_back_to_the_listener_profile():
    baseline = {"mean_energy": 0.4, "mean_valence": 0.35, "mean_bpm": 96.0}
    targets = trends.resolve_targets(baseline=baseline)
    assert targets["energy"] == pytest.approx(0.4)
    assert targets["source"] == "profile"


def test_unknown_mood_raises_with_the_valid_options():
    with pytest.raises(ValueError) as excinfo:
        trends.resolve_targets(mood="interpretive-jazz-hands")
    assert "choose one of" in str(excinfo.value)


def test_mood_lookup_tolerates_case_and_spaces():
    targets = trends.resolve_targets(mood="Late Night")
    assert targets["source"] == "mood"
    assert targets["energy"] == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# Candidate search
# ---------------------------------------------------------------------------


def test_find_candidates_respects_the_genre_filter(plays, catalogue):
    ranked, meta = trends.find_candidates(
        plays, catalogue, genre="house", exclude_recent_days=0, top_n=50
    )
    assert not ranked.empty
    assert set(ranked["genre"]) == {"house"}
    assert meta["genre_filter"] == "house"


def test_find_candidates_is_ordered_by_score(plays, catalogue):
    ranked, _ = trends.find_candidates(plays, catalogue, exclude_recent_days=0, top_n=50)
    assert ranked["score"].is_monotonic_decreasing


def test_find_candidates_excludes_the_recent_window(plays, catalogue):
    ranked, meta = trends.find_candidates(
        plays, catalogue, exclude_recent_days=21, top_n=50
    )
    recent = plays[plays["played_at_local"] > plays["played_at_local"].max() - pd.Timedelta(days=21)]
    recent_ids = set(recent["track_id"])

    assert meta["excluded_recent_or_explicit"] == len(recent_ids)
    assert not (set(ranked["track_id"]) & recent_ids)


def test_find_candidates_honours_explicit_exclusions(plays, catalogue):
    ranked, _ = trends.find_candidates(
        plays, catalogue, exclude_recent_days=0, exclude_tracks=["trk_101"], top_n=50
    )
    assert "trk_101" not in set(ranked["track_id"])


def test_find_candidates_says_why_it_came_back_empty(plays, catalogue):
    ranked, meta = trends.find_candidates(
        plays, catalogue, genre="polka", exclude_recent_days=0
    )
    assert ranked.empty
    assert "reason" in meta
    assert "No candidates matched" in trends.describe_candidates(ranked, meta)


def test_find_candidates_rewards_chart_momentum(plays, catalogue):
    # Both indie pop tracks are close to the "happy" target. trk_108 is more
    # popular (90 vs 78) but steady; trk_107 is climbing. Momentum is worth
    # more than 12 points of popularity by design, so the climber leads.
    ranked, _ = trends.find_candidates(
        plays, catalogue, mood="happy", genre="indie pop", exclude_recent_days=0
    )
    assert ranked.iloc[0]["track_id"] == "trk_107"
    assert ranked.iloc[1]["track_id"] == "trk_108"
