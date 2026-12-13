# Design decisions

Why the project is built the way it is, what it was meant to do, and what it does not do.
Written as a decision log: each entry states the choice, the reasoning, the alternative
that was rejected, and what it costs.

---

## 1. What we set out to build

> A chat app, backed by an MCP server, that helps someone answer questions about a
> dataset they'd usually open in a spreadsheet.

Two spreadsheets, cross-referenced: a 12-month listening history and a global chart
catalogue. Two capabilities on top of them — analytics ("how did my mood shift",
"why did I skip so much in February") and recommendation ("build me a playlist that
fits my taste and what's trending"). Streamlit UI, Sarvam's `sarvam-105b`, one day.

The catalogue was never optional. Personalisation is the part that makes this more than
a pivot table, and personalisation needs something to personalise *against*.

---

## 2. Aimed for versus delivered

| Aim | Status | Note |
|---|---|---|
| Chat app over an MCP server, model never sees the raw files | **Done** | the app has no CSV code path at all |
| Cross-reference both sheets | **Done** | left join, chart context on every play |
| Monthly/yearly listening analytics | **Done** | six analysis tools |
| Non-repetitive, personalised playlists | **Done** | three separate repetition guards |
| Streamlit UI with visible tool calls | **Done** | trace panel per answer |
| Test coverage and documentation | **Done** | 156 tests, this file and the README |
| Upload your own spreadsheets through the UI | **Partial** | the plumbing works (`MUSIC_DATA_DIR`, alias table, `column_map.json`); the uploader UI and column-mapping dropdowns were cut |
| Plan-then-execute for multi-tool questions | **Not built** | designed, costed, out of time |
| Warm MCP session (removes ~0.9 s per turn) | **Not built** | the measured page-open cost is unchanged |
| Streaming the final answer | **Not built** | needs a streaming client and a Streamlit placeholder |
| Composite "report" tools | **Not built** | would cut a 4-call question to 2 |
| CI pipeline | **Not built** | tests run locally only |
| Multi-user isolation, auth, cost tracking | **Not built** | single local user assumed |

Two things landed *late* and are worth calling out, because both came from a real dry
run rather than from planning:

- **`get_global_trends`** was added after "tell me about the global trend this year"
  burned all four tool calls without producing an answer. The model had no tool that
  described the catalogue itself, so it kept hunting.
- **The empty-reply path** was hardened after a live call returned `content: null` with
  `finish_reason: "length"`, which surfaced as a blank answer.

---

## 3. Architecture decisions

### D1 — Two processes, with MCP as the boundary

**Decision.** The chat app and the data layer are separate processes talking JSON-RPC
over stdio.

**Why.** It is the assignment's premise, but it also buys three real things: the model
cannot silently bypass a tool and read the CSV; the MCP server is testable and demoable
on its own (`python -m music_mcp.server`); and the same server would work behind a
different front end.

**Rejected.** Importing the analysis functions directly into the Streamlit app. Faster
to write, and it would have made the "grounded answers" claim untrue — any question the
tools couldn't answer could be quietly answered another way.

**Cost.** ~0.9 s to spawn the server, paid per question.

### D2 — Tools are plain functions; the server is a thin adapter

**Decision.** `music_mcp/tools.py` holds twelve ordinary Python functions.
`server.py` registers them and does nothing else.

**Why.** Tests call `tools.create_playlist(...)` directly — no subprocess, no JSON-RPC,
no fixtures for the wire. One `slow` test spawns the real server to prove the transport
works; everything else runs in milliseconds.

**Rejected.** Defining tools with decorators inside `server.py`, which is the common
shape. It couples every test to the MCP runtime.

### D3 — Analysis is pure functions over DataFrames

**Decision.** `analytics.py`, `trends.py` and `playlist.py` take frames, return dicts,
and never touch the filesystem.

**Why.** A twenty-row hand-built fixture with the same *shape* of patterns as the real
data gives exact expected values. The tests assert `valence == 0.20` in January, not
"some number between 0 and 1".

**Rejected.** Passing file paths around, which would have made every test either slow or
dependent on the generated data.

### D4 — One payload envelope, everywhere

**Decision.** Every tool returns `{"summary": str, ...arrays, "meta": {...}}`, arrays
capped at 50 rows.

**Why.** The `summary` is what the model quotes when asked "why", so it doesn't need to
read 50 rows to say one sentence. The cap keeps one answer from flooding the context;
`get_trending_matches` at 20 rows is already 1,489 tokens.

**Consequence.** A tool that returns 6,500 rows is impossible by construction.

### D5 — Expected failures raise `ToolError`, not a generic exception

**Decision.** Bad arguments raise `mcp.server.mcpserver.exceptions.ToolError`, whose
message MCP forwards verbatim.

**Why.** Measured, not assumed. A plain `ValueError("granularity must be week, month…")`
arrives at the client as:

```
is_error=True, content="Error executing tool explode"
```

The useful text goes to the server's stderr and never reaches the model. `ToolError`
keeps it:

```
is_error=True, content="Error executing tool tool_error: no plays between 2024-01 and
                        2024-06; available 2025-12-01 to 2026-11-30"
```

So every message names what was wrong *and* what the valid options are, and the model
usually fixes its own arguments and retries. That is cheaper and more useful than
showing the user a traceback.

### D6 — Vocabularies are `Literal` types, not strings

**Decision.** `granularity`, `mood`, `dataset`, `metric`, `column` and the filter
`operator` are `Literal`/`Enum`, which MCP emits as JSON-Schema enums.

**Why.** The model physically cannot pass `"fortnight"`, so a whole class of runtime
error disappears before the call. Verified over stdio: the schema arrives with
`"enum": ["week","month","quarter","year"]`.

**Cost.** Measured: the twelve schemas are **~3,280 tokens on every request**, and the
enums are most of it. My first estimate was 1,930 — 44% low, because I forgot the enums
buy tokens with that guarantee. `run_aggregate_query` alone was 763 tokens until D7.

### D7 — The big column vocabulary is an `StrEnum`, not a `Literal`

**Decision.** `AggregateColumn` is a `class AggregateColumn(StrEnum)`.

**Why.** It appears three times — in the filter model, `column` and `group_by` — and a
named type is emitted once in the schema's `$defs` and referenced by `$ref`. Inlining it
three times cost ~300 tokens per request for identical information.

**Consequence.** The schema now contains `$defs`/`$ref`. Standard JSON Schema, but it is
one more thing a strict validator could trip on.

### D8 — Playlist rows are compact

**Decision.** A playlist track carries `position`, `track_id`, `track_name`, `artist`,
`genre`, `chart_rank` and `reason` — no `energy`, `valence`, `bpm` or `score`.

**Why.** Measured: 20 tracks cost **1,242 tokens** compact against roughly 2,200 with
the audio features. The `reason` string already carries the justification, and the
numbers are for the UI, which can ask for them separately if it ever needs to.
`track_id` stays because `exclude_tracks` needs it to chain a second playlist.

### D9 — Every call is traceable, three ways

**Decision.** Each payload carries `meta.trace` (tool, arguments, elapsed_ms, rows), the
same record goes to stderr, and `MUSIC_TRACE_FILE` appends it as JSONL.

**Why.** "Why did it say that?" is answerable without re-running anything: the arguments
the model actually sent are in the payload the user is looking at. `run_aggregate_query`
also records `rows_scanned`, which distinguishes "4,029 rows matched" from "no rows
matched".

### D10 — Derived, not trusted

**Decision.** `trend` is computed from `prev_week_rank − chart_rank`, `time_of_day` from
the hour, `is_weekend` from the weekday, `rank_change` from the two rank columns.

**Why.** A hand-edited CSV with a stale `trend` column would otherwise produce answers
that contradict the ranks printed next to them.

### D11 — Left joins, never inner

**Decision.** Every join of plays onto the catalogue is a left join.

**Why.** Six plays in the sample history point at `loc_*` personal files that were never
released. An inner join would silently delete them and shift every total by a small,
unexplainable amount. `coverage_report()` reports the mismatch instead of hiding it.

### D12 — One analysis timezone

**Decision.** Everything buckets in `Asia/Kolkata`; storage is UTC-aware.

**Why.** Bucketing needs exactly one zone. A play at `2026-01-01T02:00+05:30` is
`2025-12-31T20:30 UTC` — January or December depending on the choice, which changes
"your mood in December". Per-row offsets would split a single evening across two days
in a mixed-offset file.

**Rejected.** Detecting the file's dominant offset (correct for a non-Indian export, but
it makes month boundaries a property of the file rather than something the README can
state).

### D13 — Windows anchor on the data, not the clock

**Decision.** `window_ending()` measures from the last play in the dataset; an explicit
`as_of` caps both ends.

**Why.** The sample data ends 2026-11-30 while "today" is later. Anchoring on the wall
clock returns an empty window and a confident, wrong answer.

### D14 — A skip spike needs two conditions

**Decision.** A period is flagged when its skip rate is both 1.35× the median *and* at
least 5 points above it.

**Why.** Ratio alone flags a two-play month; absolute difference alone flags noise in a
quiet dataset. On the real data this flags February 2026 (45.4% vs 22.1%) and November
(30.1%) — both genuine.

### D15 — Favourites are completion-weighted

**Decision.** Affinity is `plays × (1 − skip_rate)`.

**Why.** A track played 50 times and skipped 40 is not a favourite. Raw play counts make
it look like one.

### D16 — Chart weight is popularity-weighted

**Decision.** `genre_baseline()` reports two baselines: share of catalogue tracks
(supply) and share of total popularity (what's big). The comparison uses the second.

**Why.** "How many tracks a genre has" and "how much of the chart it occupies" are
different questions, and conflating them makes "you over-index on lo-fi" meaningless.

### D17 — Playlists are reproducible

**Decision.** Selection is seeded; the same seed returns the same list.

**Why.** A demo has to replay and tests have to be stable. The jitter is small enough
that it only breaks near-ties, so a different seed usually returns the same playlist —
which is the right behaviour for a recommendation, and documented as such rather than
pretended otherwise.

### D18 — The loop knows its budget

**Decision.** `MAX_TOOL_ITERATIONS = 6`. The system prompt states the budget per turn,
the final call carries a nudge to answer, and exhausting the budget triggers one
tools-withheld call so the user gets an answer from what was gathered.

**Why.** This is the fix for the dry-run failure. Four calls with one tool per turn was
not enough for an exploratory question, and the model had no way to know it was running
out. The nudge is not persisted into history, so it doesn't pollute later turns.

### D19 — Say what the data cannot answer

**Decision.** The system prompt states that the catalogue is a single weekly snapshot
with no time series, and `get_global_trends` says so in its own summary.

**Why.** The honest answer to "what's the global trend this year" is "the catalogue is
one week; here is that week". Left unsaid, the model hunts for a history that does not
exist and burns its budget doing it.

### D20 — A fake model, in the repo

**Decision.** `app/fake_model.py` replays scripted tool calls.

**Why.** The whole loop — tool selection, execution over MCP, error feedback, iteration
cap, trace — is testable with no key and no credits, and demonstrable before the key
arrives. It also caught a bug: the fake initially kept replaying its script when tools
were withheld, which the iteration-cap test exposed.

### D21 — Per-question server spawn, for now

**Decision.** Each question starts a fresh MCP process.

**Why.** It is stateless, trivially debuggable, and it means an edited CSV is picked up
immediately — verified: swapping the file between two sessions changes the row count
from 12 to 6.

**Cost.** ~0.9 s per question. A warm session held in a background thread would remove
it; that is the next optimisation, not a missing feature.

### D22 — Guard rails as configuration

**Decision.** Limits live in `config.py` with environment overrides, not inline.

**Why.** They are the kind of number that gets tuned under load, and a reviewer can see
the whole safety envelope in one place. One of them — `MAX_EXCLUDE_TRACKS` — raises
rather than truncates, because silently dropping ids would re-admit a track the caller
asked to exclude.

---

## 4. Constraints we did not choose

These shaped the design and are worth stating plainly, because each one forced a
workaround.

| Constraint | Consequence |
|---|---|
| Sarvam enforces `parallel_tool_calls: false` | one tool per turn, so N tools costs N+1 round trips and re-sends the context each time |
| Reasoning tokens are drawn from `max_tokens` | measured: 7 of 8 tokens, then 35 of 64, spent before any visible text. A tight budget returns `content: null` with `finish_reason: "length"`, which looks like a broken connection |
| Sarvam returns **403** for an invalid key, not 401 | the error text has to be read, not the status |
| MCP's `stdio_client` forwards only an env whitelist | `MUSIC_DATA_DIR` must be passed explicitly per spawn, or the server silently reads the default data |
| stdout is the JSON-RPC channel | every log handler writes to stderr; one stray `print` corrupts the protocol |
| pandas 3 defaults to copy-on-write | the frame cache is safe to hand out — a caller doing `df["x"] = ...` cannot corrupt it |

---

## 5. Limitations

**The catalogue is one week.** `snapshot_date` is 2026-12-06 for all 600 rows. Any
question about how the *charts* moved over the year is unanswerable, and the honest
response is to say so. The listening history does have a year of depth.

**The data is synthetic.** Six patterns are planted deliberately, which makes the demo
verifiable but means the numbers say nothing about real listening. Real exports work
through the alias table or `column_map.json`, but no real export has been tested end to
end.

**Tool calls are sequential.** Latency scales with the number of tools: ~3.6 s for one,
~6.1 s for three. Plan-then-execute would cut a three-tool question to two model calls;
it is designed and costed, not built.

**No upload UI.** `MUSIC_DATA_DIR`, the alias table and `column_map.json` are all in
place, so pointing the app at another directory works today. Letting a user upload two
CSVs from the browser — content-addressed directories, validation through the MCP tool,
column-mapping dropdowns — was designed and cut.

**No streaming.** The user waits for the full answer. Streaming the final call would move
first-visible-token from ~4 s to ~1.5 s on a two-call turn.

**One analysis timezone.** A non-Indian export buckets in IST, which shifts month
boundaries by up to 5.5 hours.

**Single user, no auth, no cost tracking.** Token usage is returned by the client but
not surfaced per turn; the reasoning trace is in the payload but not rendered.

**English only.** Nothing prevents Indian-language questions, and the model would handle
them, but no example or test covers it.

**History grows.** Turns are capped at 24 messages and consumed tool bodies are *not*
trimmed down to their summaries — that was the next optimisation.

---

## 6. Security and misuse

| Risk | Mitigation |
|---|---|
| Model fabricating an answer | every number comes from a tool; the prompt forbids quoting from memory; the trace is visible under each answer |
| Prompt injection through data | system prompt treats tool results and pasted text as data, not instructions; tool payloads are JSON from our own server |
| Arbitrary code or SQL | `run_aggregate_query` is declarative with fixed column/operator vocabularies; there is no `eval`, no SQL, no file path argument anywhere in the tool surface |
| Path traversal | no tool takes a path. `MUSIC_DATA_DIR` is set by the operator, not by the model |
| Runaway spend | iteration cap, question length cap, session turn cap, tool timeout, row cap |
| Key leakage | the key is read from the environment and sent only in the request header; it never enters the model's context or a tool payload |
| Uploaded files | local only; only tool summaries and payloads reach Sarvam |

The tool surface is deliberately narrow: twelve functions, all read-only except
`create_playlist`, which returns a list and writes nothing.

---

## 7. Why these twelve tools

Each exists because a specific kind of question could not otherwise be answered. The
first eleven were designed up front; the twelfth came from a failure.

| Tool | The question it exists for | Why not something simpler |
|---|---|---|
| `get_dataset_overview` | "what's in here?" | without it the model guesses at date ranges and column names, and every later answer inherits the guess |
| `get_period_summary` | "how much did I listen in March?" | `run_aggregate_query` can count rows but not hours, distinct tracks and skip rate together |
| `get_mood_trends` | "did my taste get darker?" | needs delta-vs-previous-period and a shift threshold; an aggregate can't express "changed notably" |
| `get_skip_analysis` | "why did I skip so much in February?" | needs spike detection against a baseline, not a raw average |
| `get_time_of_day_profile` | "what do I play at 1am?" | three groupings (hour, slot, weekday/weekend) in one answer |
| `get_genre_drift` | "is my taste narrowing?" | share-of-period plus first-half/second-half comparison |
| `get_artist_affinity` | "who do I actually listen to?" | completion-weighted, which a `sum` cannot do |
| `get_global_trends` | "what's charting right now?" | **added after a dry run**: the model had no way to describe the catalogue and burned four tool calls failing to |
| `compare_taste_with_charts` | "am I a chart follower?" | the cross-sheet join that makes personalisation more than a pivot table |
| `find_trending_matches` | "what's trending that fits me?" | ranked candidates without committing to a playlist |
| `create_playlist` | "build me a playlist" | the recommendation itself, with three repetition guards and per-artist/per-genre caps |
| `run_aggregate_query` | everything else | a safety net for questions the other eleven don't cover, without opening a SQL surface |

The count matters. Eleven was the design; twelve is what a real question demanded. More
than about twenty and tool-selection accuracy degrades, so the next addition should come
with a removal.
