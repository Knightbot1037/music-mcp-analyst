"""Generate the two sample spreadsheets.

    python scripts/generate_data.py

Writes ``data/global_trends.csv`` (catalogue + chart snapshot) and
``data/listening_history.csv`` (12 months of plays), plus ``data/README.md``.

The data is synthetic but *not* random noise: it has deliberately planted
patterns so that the analytics tools have real answers to find.

  1. Seasonal mood arc   -- valence/energy peak Jun-Jul, dip Sep-Oct (monsoon).
  2. Skip-rate spike     -- Feb 2026 "discovery experiment": the listener tries
                            metal/rock/electronic and skips most of it.
  3. Late-night drift    -- plays after 22:00 skew to lo-fi / ambient / jazz.
  4. Weekend energy lift -- house/afrobeats/latin on weekend nights.
  5. Artist obsession    -- one indie-pop artist dominates Apr-May 2026.
  6. Taste vs charts     -- ~35% of the catalogue never charted, and the
                            listener's library is only partly chart-driven.

Deterministic: same seed -> same files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Catalogue shape
# --------------------------------------------------------------------------

# genre -> (bpm, energy, valence, acousticness, instrumentalness, danceability)
GENRE_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "pop":         {"bpm": (100, 126), "energy": (0.60, 0.86), "valence": (0.55, 0.88), "acoustic": (0.02, 0.22), "instr": (0.00, 0.04), "dance": (0.58, 0.85)},
    "indie pop":   {"bpm": (95, 130),  "energy": (0.48, 0.78), "valence": (0.42, 0.80), "acoustic": (0.08, 0.45), "instr": (0.00, 0.08), "dance": (0.45, 0.75)},
    "hip hop":     {"bpm": (78, 102),  "energy": (0.55, 0.82), "valence": (0.35, 0.72), "acoustic": (0.02, 0.20), "instr": (0.00, 0.05), "dance": (0.62, 0.90)},
    "r&b":         {"bpm": (70, 100),  "energy": (0.38, 0.68), "valence": (0.38, 0.72), "acoustic": (0.05, 0.30), "instr": (0.00, 0.06), "dance": (0.52, 0.80)},
    "rock":        {"bpm": (105, 150), "energy": (0.68, 0.92), "valence": (0.32, 0.66), "acoustic": (0.01, 0.12), "instr": (0.00, 0.10), "dance": (0.30, 0.58)},
    "metal":       {"bpm": (128, 190), "energy": (0.85, 0.99), "valence": (0.20, 0.45), "acoustic": (0.00, 0.05), "instr": (0.02, 0.20), "dance": (0.20, 0.45)},
    "electronic":  {"bpm": (110, 135), "energy": (0.68, 0.94), "valence": (0.35, 0.70), "acoustic": (0.00, 0.10), "instr": (0.20, 0.80), "dance": (0.55, 0.82)},
    "house":       {"bpm": (118, 132), "energy": (0.72, 0.95), "valence": (0.50, 0.80), "acoustic": (0.00, 0.08), "instr": (0.10, 0.60), "dance": (0.70, 0.92)},
    "lo-fi":       {"bpm": (68, 95),   "energy": (0.22, 0.45), "valence": (0.30, 0.58), "acoustic": (0.35, 0.80), "instr": (0.30, 0.85), "dance": (0.35, 0.62)},
    "jazz":        {"bpm": (78, 140),  "energy": (0.28, 0.55), "valence": (0.38, 0.68), "acoustic": (0.55, 0.92), "instr": (0.10, 0.55), "dance": (0.30, 0.55)},
    "classical":   {"bpm": (58, 112),  "energy": (0.08, 0.30), "valence": (0.28, 0.55), "acoustic": (0.80, 0.99), "instr": (0.75, 0.99), "dance": (0.10, 0.32)},
    "folk":        {"bpm": (82, 120),  "energy": (0.25, 0.52), "valence": (0.32, 0.62), "acoustic": (0.60, 0.95), "instr": (0.02, 0.25), "dance": (0.28, 0.52)},
    "ambient":     {"bpm": (55, 82),   "energy": (0.04, 0.24), "valence": (0.22, 0.50), "acoustic": (0.45, 0.90), "instr": (0.70, 0.99), "dance": (0.10, 0.30)},
    "bollywood":   {"bpm": (88, 142),  "energy": (0.52, 0.86), "valence": (0.48, 0.82), "acoustic": (0.05, 0.35), "instr": (0.00, 0.06), "dance": (0.55, 0.85)},
    "afrobeats":   {"bpm": (98, 118),  "energy": (0.62, 0.88), "valence": (0.60, 0.90), "acoustic": (0.05, 0.30), "instr": (0.00, 0.08), "dance": (0.70, 0.92)},
    "latin":       {"bpm": (92, 120),  "energy": (0.60, 0.86), "valence": (0.62, 0.92), "acoustic": (0.10, 0.40), "instr": (0.00, 0.06), "dance": (0.68, 0.90)},
}

GENRE_WEIGHTS = {
    "pop": 1.35, "indie pop": 1.20, "hip hop": 1.15, "r&b": 0.95, "rock": 0.85,
    "metal": 0.45, "electronic": 0.75, "house": 0.90, "lo-fi": 1.00, "jazz": 0.65,
    "classical": 0.50, "folk": 0.60, "ambient": 0.55, "bollywood": 1.10,
    "afrobeats": 0.55, "latin": 0.55,
}

FIRST_NAMES = ["Aria", "Kiran", "Mira", "Zoya", "Rehan", "Nila", "Advait", "Tara", "Ishaan",
               "Leela", "Kabir", "Noor", "Vikram", "Sana", "Dev", "Anaya", "Rohan", "Ira",
               "Farhan", "Meera", "Jai", "Tanvi", "Omar", "Rhea", "Yash", "Diya", "Arjun",
               "Naina", "Sameer", "Pooja", "Neel", "Aisha", "Vivaan", "Kavya"]
LAST_NAMES = ["Sen", "Kapoor", "Rao", "Iyer", "Vaz", "Mehta", "Bose", "Nair", "Chandra",
              "Dutta", "Shah", "Menon", "Gill", "Roy", "Pillai", "Ahuja", "Joshi", "Bakshi",
              "Thakur", "Reddy", "Mistry", "Sethi", "Kaul", "Bhatt"]
ADJECTIVES = ["Midnight", "Golden", "Paper", "Velvet", "Electric", "Silent", "Neon", "Crimson",
              "Slow", "Wild", "Hollow", "Silver", "Distant", "Burning", "Faded", "Restless",
              "Quiet", "Lucid", "Amber", "Frozen", "Crooked", "Borrowed", "Wandering", "Pale"]
NOUNS = ["Skyline", "Monsoon", "Letters", "Highway", "Garden", "Signal", "Echo", "Harbour",
         "Cinema", "Static", "Rivers", "Lantern", "Horizon", "Tides", "Corridor", "Bloom",
         "Circuit", "Orbit", "Mirage", "Valley", "Kites", "Fever", "Atlas", "Weather"]

#: Genres the listener experiments with in the planted "discovery" month.
DISCOVERY_GENRES = ["metal", "rock", "electronic"]

#: Slot -> genre preferences, used to make time-of-day patterns real.
SLOT_GENRES = {
    "morning":    {"indie pop": 3.0, "folk": 2.0, "jazz": 1.8, "bollywood": 1.6, "lo-fi": 1.2, "pop": 1.0},
    "workday":    {"lo-fi": 3.2, "ambient": 2.4, "classical": 1.8, "jazz": 1.6, "electronic": 1.2, "indie pop": 1.0},
    "evening":    {"indie pop": 2.6, "pop": 2.2, "house": 1.8, "bollywood": 1.6, "r&b": 1.4, "hip hop": 1.0},
    "late_night": {"lo-fi": 3.4, "ambient": 2.6, "jazz": 2.0, "r&b": 1.4, "classical": 1.0},
    "weekend_day": {"house": 2.6, "pop": 2.2, "afrobeats": 1.8, "latin": 1.6, "indie pop": 1.4, "hip hop": 1.2},
    "weekend_night": {"house": 3.0, "electronic": 2.2, "pop": 1.8, "hip hop": 1.6, "afrobeats": 1.4},
}

#: (valence bias, energy bias) per calendar month -- the planted mood arc.
MONTH_MOOD = {
    1: (-0.04, -0.02), 2: (-0.03, 0.00), 3: (0.02, 0.02), 4: (0.04, 0.03),
    5: (0.06, 0.04), 6: (0.09, 0.06), 7: (0.08, 0.06), 8: (0.02, 0.01),
    9: (-0.08, -0.05), 10: (-0.10, -0.06), 11: (-0.02, -0.01), 12: (-0.05, -0.03),
}

#: Planted genre bias per month (multiplicative), on top of the slot bias.
MONTH_GENRE_BOOST: dict[int, dict[str, float]] = {
    6: {"house": 2.0, "pop": 1.5, "afrobeats": 1.6, "latin": 1.5},
    7: {"house": 2.1, "pop": 1.5, "latin": 1.6, "afrobeats": 1.4},
    9: {"lo-fi": 2.4, "ambient": 2.0, "classical": 1.5},
    10: {"lo-fi": 2.6, "ambient": 2.2, "folk": 1.4, "classical": 1.4},
    4: {"indie pop": 1.8},
    5: {"indie pop": 1.7},
}


def build_catalogue(rng: np.random.Generator, n_tracks: int = 600) -> pd.DataFrame:
    genres = list(GENRE_PROFILES)
    weights = np.array([GENRE_WEIGHTS[g] for g in genres], dtype=float)
    weights /= weights.sum()
    genre_counts = rng.multinomial(n_tracks, weights)

    # One artist per genre gets 2-6 tracks; artists are genre-locked.
    used_names: set[str] = set()
    used_titles: set[str] = set()
    rows: list[dict] = []
    track_no = 0

    def unique_artist() -> str:
        for _ in range(200):
            roll = rng.random()
            if roll < 0.45:
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            elif roll < 0.75:
                name = f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)}"
            else:
                name = f"The {rng.choice(NOUNS)}"
            if name not in used_names:
                used_names.add(name)
                return name
        return f"Artist {len(used_names) + 1}"

    def unique_title(artist: str) -> str:
        for _ in range(300):
            base = f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)}"
            if rng.random() < 0.18:
                base = f"{base} ({rng.choice(['Reprise', 'Live', 'Acoustic', 'Remix'])})"
            if base not in used_titles:
                used_titles.add(base)
                return base
        return f"{artist} Untitled {len(used_titles) + 1}"

    for genre, count in zip(genres, genre_counts, strict=True):
        profile = GENRE_PROFILES[genre]
        remaining = int(count)
        while remaining > 0:
            artist = unique_artist()
            n_by_artist = int(min(remaining, rng.integers(1, 6)))
            # A small per-artist shift so an artist's tracks sound related.
            bpm_shift = rng.normal(0, 6)
            energy_shift = rng.normal(0, 0.05)
            valence_shift = rng.normal(0, 0.05)
            for _ in range(n_by_artist):
                track_no += 1
                bpm = float(np.clip(rng.uniform(*profile["bpm"]) + bpm_shift, 50, 200))
                energy = float(np.clip(rng.uniform(*profile["energy"]) + energy_shift, 0.02, 0.99))
                valence = float(np.clip(rng.uniform(*profile["valence"]) + valence_shift, 0.02, 0.99))
                duration_ms = int(np.clip(rng.normal(215_000, 45_000), 95_000, 420_000))
                rows.append(
                    {
                        "track_id": f"trk_{track_no:04d}",
                        "track_name": unique_title(artist),
                        "artist": artist,
                        "genre": genre,
                        "release_year": int(rng.choice([2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], p=[0.05, 0.07, 0.09, 0.12, 0.15, 0.18, 0.20, 0.14])),
                        "duration_ms": duration_ms,
                        "bpm": round(bpm, 1),
                        "energy": round(energy, 3),
                        "valence": round(valence, 3),
                        "danceability": round(float(np.clip(rng.uniform(*profile["dance"]), 0.02, 0.99)), 3),
                        "acousticness": round(float(np.clip(rng.uniform(*profile["acoustic"]), 0.0, 1.0)), 3),
                        "instrumentalness": round(float(np.clip(rng.uniform(*profile["instr"]), 0.0, 1.0)), 3),
                        "explicit": bool(rng.random() < (0.22 if genre in {"hip hop", "metal", "r&b"} else 0.05)),
                    }
                )
                remaining -= 1
                if remaining <= 0:
                    break

    df = pd.DataFrame(rows)

    # Popularity: genre-driven base + per-track noise, clipped to 0-100.
    base = df["genre"].map({"pop": 62, "hip hop": 60, "bollywood": 58, "house": 52, "latin": 50,
                            "afrobeats": 48, "indie pop": 45, "electronic": 44, "rock": 42,
                            "r&b": 44, "lo-fi": 38, "jazz": 30, "folk": 28, "ambient": 24,
                            "classical": 22, "metal": 26}).fillna(35)
    df["popularity"] = np.clip(base + rng.normal(0, 16, len(df)), 1, 100).round().astype(int)

    # Chart: the top ~55% by popularity, ranked 1..N; the rest never charted.
    n_charted = int(len(df) * 0.55)
    order = df.sort_values("popularity", ascending=False).index
    df["chart_rank"] = np.nan
    df["prev_week_rank"] = np.nan
    df["weeks_on_chart"] = 0
    ranks = np.arange(1, n_charted + 1)
    df.loc[order[:n_charted], "chart_rank"] = ranks

    charted = df["chart_rank"].notna()
    movement = rng.choice([-1, 0, 1], size=n_charted, p=[0.30, 0.40, 0.30])
    prev = df.loc[order[:n_charted], "chart_rank"].to_numpy() + movement * rng.integers(1, 9, n_charted)
    df.loc[order[:n_charted], "prev_week_rank"] = np.clip(prev, 1, n_charted + 40).round()
    df.loc[charted, "weeks_on_chart"] = rng.integers(1, 60, n_charted)
    df.loc[~charted, "weeks_on_chart"] = 0

    df["primary_market"] = rng.choice(
        ["global", "india", "us", "uk", "latam"], size=len(df), p=[0.42, 0.24, 0.16, 0.10, 0.08]
    )
    df["snapshot_date"] = "2026-12-06"  # weekly chart snapshot, week ending Sunday
    df["chart_rank"] = df["chart_rank"].astype("Int64")
    df["prev_week_rank"] = df["prev_week_rank"].astype("Int64")
    df["weeks_on_chart"] = df["weeks_on_chart"].astype(int)
    return df.sort_values("track_id").reset_index(drop=True)


def build_listening_history(
    rng: np.random.Generator,
    catalogue: pd.DataFrame,
    n_plays: int,
    start: str = "2025-12-01",
    end: str = "2026-11-30",
) -> pd.DataFrame:
    """Simulate an honest-but-patterned year of listening."""
    days = pd.date_range(start, end, freq="D")

    # --- the listener's library: ~35% of the catalogue, taste-weighted -----
    genre_w = catalogue["genre"].map({"indie pop": 3.2, "lo-fi": 2.8, "bollywood": 2.4, "house": 2.0,
                                     "pop": 1.8, "jazz": 1.4, "r&b": 1.2, "ambient": 1.2,
                                     "folk": 1.1, "electronic": 1.0, "classical": 0.8,
                                     "hip hop": 0.9, "rock": 0.5, "afrobeats": 0.7,
                                     "latin": 0.6, "metal": 0.25}).fillna(1.0)
    affinity_raw = rng.gamma(shape=2.0, scale=1.0, size=len(catalogue)) * genre_w.to_numpy()
    affinity = pd.Series(affinity_raw, index=catalogue.index)

    # The library is the ~260 tracks the listener actually keeps around: the
    # high-affinity core plus a random tail, so a year of plays touches a few
    # hundred distinct tracks rather than a handful.
    n_library = min(len(catalogue), 260)
    core = affinity.nlargest(n_library - 30).index
    tail = pd.Index(rng.choice(
        [i for i in catalogue.index if i not in set(core)],
        size=30, replace=False,
    ))
    library = catalogue.loc[core.union(tail)].copy()
    raw = affinity.loc[library.index].to_numpy()
    # Flatten the head so repeats are common but not overwhelming.
    library["affinity"] = (raw / raw.max()) ** 0.55

    # One artist becomes an obsession in Apr-May 2026.
    indie = library[library["genre"] == "indie pop"]
    obsession_artist = indie.sort_values("affinity", ascending=False)["artist"].iloc[0] if len(indie) else None

    discovery_pool = catalogue[catalogue["genre"].isin(DISCOVERY_GENRES) & ~catalogue["track_id"].isin(library["track_id"])]

    # A few local/private files that never appear in the global catalogue.
    local_tracks = pd.DataFrame(
        [
            {
                "track_id": f"loc_{i:03d}",
                "track_name": f"Field Recording {i}",
                "artist": "Personal Archive",
                "genre": g,
                "bpm": bpm, "energy": e, "valence": v, "danceability": 0.4,
                "acousticness": 0.8, "instrumentalness": 0.7, "duration_ms": 240_000,
                "affinity": 0.03,
            }
            for i, (g, bpm, e, v) in enumerate(
                [("ambient", 64.0, 0.12, 0.30), ("lo-fi", 78.0, 0.30, 0.42), ("classical", 72.0, 0.15, 0.35),
                 ("folk", 96.0, 0.35, 0.48), ("ambient", 58.0, 0.09, 0.26), ("jazz", 104.0, 0.34, 0.55)],
                start=1,
            )
        ]
    )
    library = pd.concat([library, local_tracks], ignore_index=True)

    rows: list[dict] = []
    for day in days:
        month = day.month
        is_weekend = day.weekday() >= 5
        v_bias, e_bias = MONTH_MOOD[month]
        month_boost = MONTH_GENRE_BOOST.get(month, {})

        # Sessions per day, and the slots they occupy.
        n_sessions = int(rng.integers(2, 4)) if is_weekend else int(rng.integers(1, 4))
        if is_weekend:
            slot_pool = ["weekend_day", "weekend_night", "evening", "late_night", "morning"]
            slot_p = [0.34, 0.24, 0.22, 0.14, 0.06]
        else:
            slot_pool = ["morning", "workday", "evening", "late_night"]
            slot_p = [0.24, 0.34, 0.28, 0.14]
        slots = rng.choice(slot_pool, size=n_sessions, p=slot_p, replace=False)

        slot_start_hour = {"morning": 7, "workday": 10, "evening": 18, "late_night": 22,
                           "weekend_day": 12, "weekend_night": 21}

        for slot in slots:
            start_hour = slot_start_hour[slot] + float(rng.uniform(0, 2.5))
            cursor = day + pd.Timedelta(hours=start_hour)
            n_in_session = int(rng.integers(4, 15))
            genre_bias = SLOT_GENRES[slot]

            for _ in range(n_in_session):
                # Discovery month: Feb 2026, a chunk of plays are new genres.
                p_discovery = 0.34 if month == 2 and day.year == 2026 else 0.03
                if rng.random() < p_discovery and len(discovery_pool):
                    track = discovery_pool.sample(1, random_state=int(rng.integers(1 << 30))).iloc[0]
                    in_library = False
                else:
                    w = library["affinity"].to_numpy() * library["genre"].map(genre_bias).fillna(0.35).to_numpy()
                    if obsession_artist and month in (4, 5) and day.year == 2026:
                        w = w * np.where(library["artist"] == obsession_artist, 5.0, 1.0)
                    for g, boost in month_boost.items():
                        w = w * np.where(library["genre"] == g, boost, 1.0)
                    w = np.clip(w, 1e-6, None)
                    idx = int(rng.choice(len(library), p=w / w.sum()))
                    track = library.iloc[idx]
                    in_library = True

                genre = track["genre"]
                energy = float(np.clip(track["energy"] + e_bias + rng.normal(0, 0.04), 0.02, 0.99))
                valence = float(np.clip(track["valence"] + v_bias + rng.normal(0, 0.05), 0.02, 0.99))

                # Skip probability: low affinity, off-taste genre, discovery
                # month and late nights all push it up.
                p_skip = 0.07
                p_skip += 0.22 * (1.0 - float(track.get("affinity", 0.5)))
                if genre not in genre_bias:
                    p_skip += 0.16
                if not in_library:
                    p_skip += 0.30
                if slot == "late_night":
                    p_skip += 0.04
                if month == 2 and day.year == 2026:
                    p_skip += 0.12
                p_skip = float(np.clip(p_skip, 0.02, 0.90))
                skipped = bool(rng.random() < p_skip)

                duration_ms = int(track["duration_ms"])
                if skipped:
                    ms_played = int(duration_ms * float(rng.uniform(0.02, 0.35)))
                elif rng.random() < 0.08:
                    # Partially heard, not a skip: the listener moved on near the end.
                    ms_played = int(duration_ms * float(rng.uniform(0.40, 0.88)))
                else:
                    ms_played = int(duration_ms * float(rng.uniform(0.90, 1.0)))
                completed = ms_played >= 0.9 * duration_ms

                hour = cursor.hour
                if hour <= 5:
                    tod = "late_night"
                elif hour <= 11:
                    tod = "morning"
                elif hour <= 16:
                    tod = "afternoon"
                elif hour <= 21:
                    tod = "evening"
                else:
                    tod = "night"

                device = (
                    "phone" if slot in ("morning", "late_night")
                    else "laptop" if slot == "workday"
                    else "speaker"
                )
                source = str(rng.choice(["playlist", "radio", "album", "liked", "autoplay"],
                                        p=[0.40, 0.20, 0.15, 0.15, 0.10]))

                rows.append(
                    {
                        "played_at": cursor.floor("s").tz_localize("Asia/Kolkata").isoformat(),
                        "track_id": track["track_id"],
                        "track_name": track["track_name"],
                        "artist": track["artist"],
                        "genre": genre,
                        "bpm": round(float(track["bpm"]) + float(rng.normal(0, 0.4)), 1),
                        "energy": round(energy, 3),
                        "valence": round(valence, 3),
                        "danceability": round(float(track.get("danceability", 0.5)), 3),
                        "acousticness": round(float(track.get("acousticness", 0.3)), 3),
                        "duration_ms": duration_ms,
                        "ms_played": ms_played,
                        "skipped": skipped,
                        "completed": bool(completed),
                        "time_of_day": tod,
                        "hour_of_day": hour,
                        "device": device,
                        "source": source,
                    }
                )
                cursor = cursor + pd.Timedelta(milliseconds=ms_played + int(rng.integers(300, 4000)))

    df = pd.DataFrame(rows)

    # A session that starts late on the last day can spill past midnight; clip
    # so the file covers exactly the 12 requested months, with no stray
    # 6-play 13th bucket at the end.
    end_ts = pd.Timestamp(end, tz="Asia/Kolkata") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    df = df[pd.to_datetime(df["played_at"]) <= end_ts].reset_index(drop=True)

    # Trim to the requested play count by dropping random plays.
    if len(df) > n_plays:
        df = df.sample(n=n_plays, random_state=int(rng.integers(1 << 30))).sort_values("played_at")
    df = df.reset_index(drop=True)
    df.insert(0, "play_id", [f"pl_{i:06d}" for i in range(1, len(df) + 1)])
    return df


DATA_README = """# Sample data

Two spreadsheets, generated by `scripts/generate_data.py` (deterministic seed).

## `listening_history.csv` -- 12 months of one listener's plays

One row per play, {n_plays} rows, {first} to {last}, timestamps in IST (+05:30).

| column | meaning |
|---|---|
| `play_id` | row id |
| `played_at` | ISO-8601 timestamp with +05:30 offset |
| `track_id` / `track_name` / `artist` / `genre` | what was played |
| `bpm`, `energy`, `valence`, `danceability`, `acousticness` | audio features of that track |
| `duration_ms`, `ms_played` | track length vs. how long it actually played |
| `skipped` | True when the play ended before 90% of the track |
| `completed` | True when >= 90% of the track played |
| `time_of_day` | late_night / morning / afternoon / evening / night |
| `hour_of_day` | 0-23, local |
| `device` | phone / laptop / speaker |
| `source` | playlist / radio / album / liked / autoplay |

Note: a handful of tracks have `loc_*` ids -- personal files that are **not** in the
global catalogue. Joins must be left joins, and the playlist builder must skip them.

## `global_trends.csv` -- catalogue + chart snapshot

{n_tracks} tracks, chart snapshot week ending 2026-12-06.

| column | meaning |
|---|---|
| `track_id`, `track_name`, `artist`, `genre` | catalogue identity |
| `popularity` | 0-100 |
| `chart_rank` | 1-N for charted tracks, empty for uncharted |
| `prev_week_rank` | last week's rank (empty if newly charted / uncharted) |
| `weeks_on_chart` | how long it has been charting |
| `bpm`, `energy`, `valence`, `danceability`, `acousticness`, `instrumentalness` | audio features |
| `explicit`, `release_year`, `primary_market` | metadata |
| `snapshot_date` | the chart week this snapshot describes |

## Planted patterns (so the analysis has something to find)

1. **Seasonal mood arc** -- valence/energy peak in Jun-Jul, dip in Sep-Oct.
2. **Skip-rate spike in Feb 2026** -- a "discovery experiment" (metal/rock/electronic).
3. **Late-night drift** -- after 22:00 the mix shifts to lo-fi / ambient / jazz.
4. **Weekend energy lift** -- house / afrobeats / latin on weekend nights.
5. **Artist obsession** -- one indie-pop artist dominates Apr-May 2026.
6. **Taste vs charts** -- ~35% of the catalogue never charted; the library is only
   partly chart-driven, so "what you like" and "what's big" genuinely differ.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the sample music datasets.")
    parser.add_argument("--out", default="data", help="output directory (default: data)")
    parser.add_argument("--plays", type=int, default=6500, help="approx. number of plays")
    parser.add_argument("--tracks", type=int, default=600, help="catalogue size")
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    catalogue = build_catalogue(rng, n_tracks=args.tracks)
    history = build_listening_history(rng, catalogue, n_plays=args.plays)

    catalogue.to_csv(out / "global_trends.csv", index=False)
    history.to_csv(out / "listening_history.csv", index=False)

    summary = {
        "seed": args.seed,
        "tracks": len(catalogue),
        "charted_tracks": int(catalogue["chart_rank"].notna().sum()),
        "plays": len(history),
        "first_play": str(history["played_at"].min()),
        "last_play": str(history["played_at"].max()),
        "overall_skip_rate": round(float(history["skipped"].mean()), 4),
        "mean_valence": round(float(history["valence"].mean()), 4),
        "mean_energy": round(float(history["energy"].mean()), 4),
        "distinct_tracks_played": int(history["track_id"].nunique()),
        "plays_without_catalogue_match": int((~history["track_id"].isin(catalogue["track_id"])).sum()),
    }
    (out / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "README.md").write_text(
        DATA_README.format(
            n_plays=f"{len(history):,}",
            n_tracks=len(catalogue),
            first=summary["first_play"][:10],
            last=summary["last_play"][:10],
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
