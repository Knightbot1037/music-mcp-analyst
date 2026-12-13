"""Paths, environment knobs and mood presets.

Every value here can be overridden by an environment variable, because the same
code has to run against the synthetic sample data, a user's uploaded export, and
the test fixtures. Nothing in this module reads a file or computes anything --
it only answers "where is it" and "what is the default".

The path helpers are *functions*, not constants, and they read the environment
on every call. That matters: the chat app points the MCP server at a different
data directory per uploaded dataset by setting ``MUSIC_DATA_DIR`` in the child
process's environment, and tests repoint it with ``monkeypatch``.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent


# --- Data location ---------------------------------------------------------


def data_dir() -> Path:
    """Directory holding the two spreadsheets. Override with MUSIC_DATA_DIR."""
    return Path(os.environ.get("MUSIC_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()


def listening_history_path() -> Path:
    """One row per play."""
    return data_dir() / os.environ.get("MUSIC_LISTENING_FILE", "listening_history.csv")


def global_trends_path() -> Path:
    """Catalogue + chart snapshot, one row per track."""
    return data_dir() / os.environ.get("MUSIC_TRENDS_FILE", "global_trends.csv")


def column_map_path() -> Path:
    """Optional per-dataset override for files whose headers we can't guess."""
    return data_dir() / os.environ.get("MUSIC_COLUMN_MAP_FILE", "column_map.json")


# --- Uploads ---------------------------------------------------------------

#: Subdirectory of the repo's data/ dir where uploaded datasets are stored,
#: one content-addressed directory per upload. Gitignored.
UPLOADS_DIRNAME = "uploads"

#: Guard rails for uploaded files.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_ROWS = 200_000


# --- Sarvam API (chat app only; the MCP server never calls it) --------------

SARVAM_API_KEY_ENV = "SARVAM_API_KEY"
SARVAM_BASE_URL = os.environ.get("SARVAM_BASE_URL", "https://api.sarvam.ai")
SARVAM_CHAT_PATH = "/v2/chat/completions"
SARVAM_MODEL = os.environ.get("SARVAM_MODEL", "sarvam-105b")
SARVAM_TIMEOUT = float(os.environ.get("SARVAM_TIMEOUT", "90"))

#: Hard cap on tool-calling round trips per user turn. Six is enough for an
#: exploratory question (overview + three analyses + a comparison + answer).
MAX_TOOL_ITERATIONS = int(os.environ.get("MAX_TOOL_ITERATIONS", "6"))


# --- Analysis defaults -----------------------------------------------------

#: Rolling window, in days, used to build the "current taste" profile.
PROFILE_WINDOW_DAYS = int(os.environ.get("PROFILE_WINDOW_DAYS", "90"))

#: Plays from this many days back count as "recently played" for playlists.
DEFAULT_EXCLUDE_RECENT_DAYS = int(os.environ.get("DEFAULT_EXCLUDE_RECENT_DAYS", "21"))

#: Cap on rows any single tool returns, to keep the model's context small.
MAX_TOOL_ROWS = 50

#: --- Guard rails -----------------------------------------------------------
#: Longest question accepted. Anything past this is almost certainly a paste,
#: and it would be paid for on every round trip of the turn.
MAX_QUESTION_CHARS = int(os.environ.get("MAX_QUESTION_CHARS", "2000"))

#: Turns allowed in one browser session before the user must clear it. Stops a
#: runaway loop from quietly spending a budget.
MAX_SESSION_TURNS = int(os.environ.get("MAX_SESSION_TURNS", "30"))

#: Messages of history carried into the next turn. Older turns are dropped whole,
#: and a tool result is never kept without the assistant call that produced it.
MAX_HISTORY_MESSAGES = int(os.environ.get("MAX_HISTORY_MESSAGES", "24"))

#: A single tool call may not run longer than this. All the tools are local and
#: finish in milliseconds; a hang means something is wrong, not slow.
TOOL_TIMEOUT_SECONDS = float(os.environ.get("TOOL_TIMEOUT_SECONDS", "30"))

#: Track ids accepted in one ``create_playlist`` exclusion list.
MAX_EXCLUDE_TRACKS = 200

#: A period counts as a notable mood shift when mean valence or energy moves
#: by at least this much against the previous period.
NOTABLE_SHIFT_THRESHOLD = 0.05

#: A period's skip rate counts as a spike when it is both this many times the
#: median and this far above it in absolute terms.
SKIP_SPIKE_RATIO = 1.35
SKIP_SPIKE_ABS = 0.05

#: Mood presets: target audio profile used when the user asks for "something
#: chill" rather than giving numbers. Tuned against the sample catalogue's
#: genre profiles so each preset has plausible candidates.
MOOD_PRESETS: dict[str, dict[str, float]] = {
    "chill": {"energy": 0.32, "valence": 0.45, "bpm": 88.0},
    "focus": {"energy": 0.28, "valence": 0.42, "bpm": 82.0},
    "mellow": {"energy": 0.38, "valence": 0.50, "bpm": 95.0},
    "happy": {"energy": 0.72, "valence": 0.82, "bpm": 118.0},
    "energetic": {"energy": 0.88, "valence": 0.66, "bpm": 128.0},
    "workout": {"energy": 0.92, "valence": 0.62, "bpm": 136.0},
    "party": {"energy": 0.85, "valence": 0.78, "bpm": 124.0},
    "melancholy": {"energy": 0.30, "valence": 0.22, "bpm": 84.0},
    "sad": {"energy": 0.25, "valence": 0.18, "bpm": 78.0},
    "late-night": {"energy": 0.30, "valence": 0.38, "bpm": 80.0},
    "commute": {"energy": 0.62, "valence": 0.60, "bpm": 108.0},
}


def mood_preset(mood: str | None) -> dict[str, float] | None:
    """Look up a mood preset, tolerating case and spaces. None means "use the
    listener's own profile" rather than a preset."""
    if not mood:
        return None
    key = mood.strip().lower().replace("_", "-").replace(" ", "-")
    if key not in MOOD_PRESETS:
        raise ValueError(
            f"unknown mood {mood!r}; choose one of: {', '.join(sorted(MOOD_PRESETS))}"
        )
    return MOOD_PRESETS[key]
