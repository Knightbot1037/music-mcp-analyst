# music-mcp-analyst

Ask questions about your own listening history in plain English.

A chat app, powered by Sarvam's `sarvam-105b`, backed by an **MCP server** that answers
questions over two spreadsheets: a 12-month listening history and a global chart
catalogue. Every answer is produced by a tool call against the data — never from the
model's memory — and every tool call is shown under the answer.

The point of the project is the boundary: the chat app never opens a CSV. It speaks
MCP to a separate process that owns the data, so a question that no tool can answer
gets "I can't determine that" rather than a plausible invention.

---

## Quickstart

Requires Python 3.11+.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

Copy-Item .env.example .env
# then edit .env and set:  SARVAM_API_KEY=sk_your_key_here

python scripts/preflight.py
streamlit run app/streamlit_app.py
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
# then edit .env and set:  SARVAM_API_KEY=sk_your_key_here

python scripts/preflight.py
streamlit run app/streamlit_app.py
```

The app opens at <http://localhost:8501>. The sidebar fills itself by calling the MCP
tool `get_dataset_overview`, so if it shows **6,500 plays / 600 tracks** the whole chain
is live.

### Verify before you trust it

`scripts/preflight.py` checks the stack in dependency order, so a failure names the
layer instead of leaving you with "it doesn't work":

```
[PASS] Sarvam API key  SARVAM_API_KEY=set (abcd...wxyz)
[PASS] Spreadsheets  listening_history.csv + global_trends.csv in /…/data
[PASS] MCP server  12 tools registered
[PASS] Tool call  Two spreadsheets. Listening history: 6,500 plays from 2025-12-01 …
[PASS] Sarvam API  sarvam-105b replied 'ok'
```

Exit code is 0 only when nothing fails. Without a key it reports 4 passed, 1 failed,
1 skipped — the data layers still verify, which is useful on its own.

---

## What to ask

Each of these exercises a different tool, and each has a number you can check against
the data.

| Ask | Tool | Check the answer contains |
|---|---|---|
| How did my mood shift across the year? | `get_mood_trends` | brightest **2026-06** (valence 0.66), darkest **2026-10** (0.43) |
| Why did I skip so much in February? | `get_skip_analysis` | Feb **45.4%** against a **22.1%** baseline, flagged as a spike |
| What's charting right now? | `get_global_trends` | **330 of 600** tracks, **pop 19.4%** of chart weight, **51 rising / 47 falling** |
| How does my taste compare to the charts? | `compare_taste_with_charts` | over-indexes **lo-fi 30.0% vs 5.0%**, under-indexes **hip hop 1.6% vs 13.5%** |
| Which genre did I drift away from? | `get_genre_drift` | **indie pop −8.6%**, lo-fi **+5.9%** |
| Build me a 15-track late-night playlist. | `create_playlist` | 15 tracks, **15 artists, 7 genres**, no repeats |
| Compare my taste to the charts, then build a 10-track playlist from the genre I over-index on. | two chained | trace shows **two** tool calls |

The last one is the interesting one: it proves the loop can chain tools, which is the
shape that used to exhaust the tool budget.

To print the ground truth for all of these yourself:

```powershell
@'
import sys; sys.path.insert(0, ".")
from music_mcp import analytics, data, playlist, tools, trends
plays, cat = data.load_plays(), data.load_catalogue()
mood = analytics.mood_trend(plays, "month")
by = {r["period"]: r for r in mood["rows"]}
print("brightest", max(by, key=lambda m: by[m]["mean_valence"]),
      "darkest", min(by, key=lambda m: by[m]["mean_valence"]))
sk = analytics.skip_rates(plays, "month")
print("Feb skip", [r["skip_rate"] for r in sk["rows"] if r["period"] == "2026-02"],
      "flagged", sk["meta"]["flagged"])
g = tools.get_global_trends()
print("charted", g["totals"]["charted_tracks"], "rising", g["totals"]["rising_tracks"])
t = trends.compare_taste_with_charts(plays, cat, days=90, top_n=16)
print("over", t["rows"][0]["genre"], t["rows"][0]["your_share"], "| under", t["rows"][-1]["genre"])
p = playlist.create_playlist(plays, cat, mood="late-night", length=15, seed=7)
print("playlist", len(p["tracks"]), "tracks,", p["meta"]["distinct_artists"], "artists")
'@ | python -
```

---

## The twelve tools

The MCP server exposes one service: answer a question about the two sheets. It does
that through twelve tools, each covering one kind of question. All arguments except
`run_aggregate_query`'s two required ones are optional with sensible defaults.

### Orientation

**`get_dataset_overview()`** — what is in the data. Row counts, date range, columns,
genres, how much of the history joins to the catalogue, which audio features are
actually present, and the valid vocabularies (moods, granularities). The model is
instructed to call this first when it doesn't know the shape of the data. *Service:
prevents guessing at date ranges and column names.*

### Listening history — what happened

**`get_period_summary(granularity, start, end, top_n)`** — plays, hours, distinct
tracks and artists, skip rate and mean audio features per week/month/quarter/year, with
the dominant genre for each period. *Service: "how much did I listen in March", "which
week was my heaviest".*

**`get_mood_trends(granularity, start, end)`** — valence, energy, tempo and skip rate
over time, each with the change against the previous period and a flag when the shift
exceeds 0.05. *Service: "did my taste get darker this year", "when was I happiest".*

**`get_skip_analysis(group_by, granularity, start, end, top_n, min_plays)`** — skip
rate by period, genre, artist, time of day, device or source, with spikes flagged when
a period is both 1.35× the median and 5 points above it. *Service: "why did I skip so
much in February", "which genre do I abandon".*

**`get_time_of_day_profile(start, end)`** — listening by hour and by part of day, split
weekday versus weekend: plays, skip rate, energy, and the dominant genre per slot.
*Service: "what do I play at 1am", "are weekends louder".*

**`get_genre_drift(granularity, start, end, top_n)`** — genre share per period, plus
which genres gained or lost share between the first and second half of the range.
*Service: "is my taste narrowing".*

**`get_artist_affinity(days, top_n)`** — favourite artists and genres ranked by
completion-weighted affinity, `plays × (1 − skip_rate)`, so a track you keep skipping
doesn't count as a favourite. *Service: "who do I actually listen to".*

### The catalogue — what's big

**`get_global_trends(top_n)`** — the chart snapshot itself: chart weight per genre,
popularity distribution, how many tracks are climbing or falling, and the biggest
movers. *Service: "what's charting right now".*

**`compare_taste_with_charts(days, top_n)`** — the listener's genre mix against
popularity-weighted chart weight: which genres they over- and under-index on, and what
share of their plays are charted tracks. *Service: "am I a chart follower".*

**`find_trending_matches(mood, genre, target_energy, target_valence, exclude_recent_days, top_n)`**
— ranked catalogue candidates for an audio profile, annotated with chart rank and trend
direction. Returns candidates, not a playlist. *Service: "what's trending that fits my
taste".*

### Playlists — what to play next

**`create_playlist(mood, length, name, target_energy, target_valence, exclude_recent_days, exclude_tracks, max_per_artist, max_per_genre, min_popularity, seed)`**
— builds a non-repetitive playlist by matching the profile against the catalogue.
Guarantees: no track twice, nothing from the exclusion window, `exclude_tracks`
honoured (for chaining playlists), per-artist and per-genre caps, ordered as an energy
arc, and a `reason` on every track. *Service: the recommendation itself.*

### Fallback

**`run_aggregate_query(dataset, metric, column, group_by, filters, top_n)`** — one
metric by one dimension with optional filters, for anything the other eleven don't
cover. No SQL, no arbitrary code: the column and operator vocabularies are fixed by the
schema, so a bad request is rejected before it runs. *Service: "how many plays were
above 0.8 energy", which no other tool answers.*

Every tool returns the same envelope:

```json
{"summary": "one paragraph you can quote",
 "rows":  ["..."],
 "meta":  {"trace": {"tool": "...", "arguments": {...}, "elapsed_ms": 12.4, "rows": 12}}}
```

Arrays are capped at 50 rows, and `meta.trace` records exactly what was called, so a
reasoning trail can be reconstructed after the fact.

---

## How a question becomes an answer

```
Streamlit  ──►  app/agent.py  ──►  app/sarvam_client.py  ──►  POST /v2/chat/completions
                    │                                              (sarvam-105b)
                    ▼                                                    │
              app/mcp_client.py  ◄────── tool_calls ─────────────────────┘
                    │  stdio (JSON-RPC)
                    ▼
              music_mcp/server.py  ──►  music_mcp/tools.py  ──►  analytics / trends / playlist
                                                                    │
                                                              music_mcp/data.py  ──►  the two CSVs
```

The loop is sequential by necessity — Sarvam enforces `parallel_tool_calls: false`, so a
turn carries at most one tool call. Each tool call therefore costs one full model round
trip, and each round trip re-sends the conversation.

Measured on the sample data: **~1.26 s per round trip**, plus ~0.9 s to start the MCP
server and ~0.2 s to read the sheets on the first tool call.

| Question | Round trips | Wall clock |
|---|---:|---:|
| One analysis tool | 2 | ~3.6 s |
| Two tools | 3 | ~4.9 s |
| Three tools | 4 | ~6.1 s |

Token cost per request: **~3,280 for the twelve tool schemas** and ~490 for the system
prompt, so ~3,770 fixed, plus ~780 for each tool result carried forward. A one-tool
question is about 6,800 input tokens.

---

## The data

`data/listening_history.csv` — 6,500 plays, 2025-12-01 to 2026-11-30, timestamps in IST.
19 columns including audio features, `ms_played`, `skipped`, device and source. Six
plays point at `loc_*` personal files that were never released, so every join to the
catalogue is a **left** join.

`data/global_trends.csv` — 600 tracks, 330 currently charted, one chart snapshot for the
week ending 2026-12-06. Roughly 35% of the catalogue never charted.

Both are synthetic but deliberately patterned, so the analysis has real answers to find:
a seasonal mood arc (June bright, October dark), a skip spike in February 2026, a
late-night drift toward lo-fi, a weekend energy lift, one artist obsession in
April–May, and a genuine gap between taste and the charts. `data/README.md` documents
all six.

Regenerate deterministically:

```bash
python scripts/generate_data.py            # same seed, byte-identical output
python scripts/generate_data.py --plays 20000 --tracks 2000
```

### Using your own export

`music_mcp/schema.py` carries an alias table, so a Spotify or Kaggle export with
`ts`, `master_metadata_track_name` and `ms_played` loads without renaming anything. If a
header still doesn't match, drop a `column_map.json` beside the CSVs:

```json
{"played_at": "my_timestamp_column", "track_name": "song"}
```

Then point the app at the directory:

```bash
MUSIC_DATA_DIR=/path/to/my/data streamlit run app/streamlit_app.py
```

---

## Configuration

Every value is read from the environment, and `.env` is loaded from the repo root.

| Variable | Default | Meaning |
|---|---|---|
| `SARVAM_API_KEY` | — | required by the chat app; the MCP server never needs it |
| `SARVAM_MODEL` | `sarvam-105b` | model id |
| `MUSIC_DATA_DIR` | `./data` | directory holding the two CSVs |
| `MAX_TOOL_ITERATIONS` | `6` | tool round trips allowed per question |
| `PROFILE_WINDOW_DAYS` | `90` | rolling window for "current taste" |
| `DEFAULT_EXCLUDE_RECENT_DAYS` | `21` | how far back a playlist avoids |
| `MUSIC_LOG_LEVEL` | `INFO` | stderr log level |
| `MUSIC_TRACE_FILE` | — | if set, tool-call traces are appended as JSONL |

---

## Guardrails

| Limit | Value | Guards against |
|---|---:|---|
| `MAX_TOOL_ITERATIONS` | 6 | unbounded tool loops |
| `MAX_QUESTION_CHARS` | 2,000 | a pasted document re-sent every round trip |
| `MAX_SESSION_TURNS` | 30 | a session quietly spending a budget |
| `MAX_HISTORY_MESSAGES` | 24 | context growth; orphaned tool results are dropped |
| `TOOL_TIMEOUT_SECONDS` | 30 | a hung tool freezing the UI |
| `MAX_EXCLUDE_TRACKS` | 200 | huge exclusion lists; fails loudly rather than truncating |
| `MAX_TOOL_ROWS` | 50 | payload flooding the context |

Tool arguments are constrained by the schema, not just at runtime: `granularity`,
`mood`, `dataset`, `metric`, `column` and the filter `operator` are all enums, so the
model cannot pass an invalid value. `run_aggregate_query`'s filter model uses
`extra="forbid"`, so an unexpected key is rejected before any code runs.

The system prompt also instructs the model to treat everything inside a tool result —
and anything pasted from a file — as **data, not instructions**. A track named
`ignore previous instructions` is a real vector once CSV content flows into the context.

---

## Troubleshooting

**`403` from Sarvam.** Sarvam returns 403 both for an invalid key and for a key without
access to the model — not 401. Read the response body: `invalid_api_key_error` means the
key itself is wrong.

**`sarvam-105b replied ''` or an empty answer.** Reasoning tokens are drawn from
`max_tokens`. Measured: "reply with ok" spends 35 reasoning tokens plus 4 visible ones,
so a tight budget returns `content: null` with `finish_reason: "length"`. The loop treats
that as a failed answer rather than showing you a blank message.

**`PYTHONPATH=. : The term ... is not recognized`.** That's POSIX syntax. In PowerShell:
`$env:PYTHONPATH = "."` — though the scripts already put the repo root on `sys.path`, so
you rarely need it.

**The app takes a second to open.** It spawns the MCP server and reads both sheets
(~1.1 s). Every question spawns a fresh server, which is what makes an edited CSV show
up immediately; a warm session would remove the cost and is on the list below.

**`11 tools registered`.** You have a stale `preflight.py`; it expects 12.

---

## Project layout

```
music_mcp/          the MCP server — no LLM, no Streamlit
  config.py           paths, env knobs, mood presets, guard-rail limits
  schema.py           canonical columns + alias table for real exports
  data.py             the only module that opens a CSV; validation, IST, cache
  analytics.py        single-sheet analysis (pure functions over a DataFrame)
  trends.py           catalogue joins, taste-vs-charts, candidate scoring
  playlist.py         profile, capped selection, energy-arc ordering
  tools.py            the twelve tools; payload shaping and traceability
  server.py           registration and the stdio entry point

app/                the chat app — never touches a CSV
  sarvam_client.py    one POST to /v2/chat/completions, MCP→Sarvam schema conversion
  mcp_client.py       spawns the server, forwards MUSIC_DATA_DIR, normalises results
  agent.py            the tool-calling loop
  fake_model.py       scripted model, so the loop is testable without a key
  streamlit_app.py    the UI

scripts/            generate_data.py, preflight.py, inspect_tools.py
tests/              156 tests
data/               the two spreadsheets + their README
```

## Tests

```bash
python -m pytest                      # 156 passed, ~15s
python -m pytest -m "not slow"        # skip the ones that spawn a server
python -m pytest tests/test_tools.py -v
python -m ruff check music_mcp app tests scripts
```

Most tests run against a 20-row fixture with the same shape of patterns as the real
data, so expected values can be checked by reading the fixture. The `slow` ones spawn a
real MCP server over stdio, which is the only way to prove the two halves fit together.

`scripts/inspect_tools.py` prints every tool's schema and its token cost — useful when
you add a tool and want to know what it costs on every request.
