"""Music analytics + playlist assistant, exposed over MCP.

Layer map -- each layer only depends on the ones above it:

    config.py    paths, environment knobs, mood presets. No I/O, no logic.
    schema.py    the canonical column contract and the alias table real
                 exports are matched against.
    data.py      the only module that opens a CSV. Loads, renames, validates,
                 derives time columns, caches.
    analytics.py single-sheet analysis of the listening history.
    trends.py    joins between the listening history and the global catalogue.
    playlist.py  profile building, candidate scoring, non-repetitive selection.
    tools.py     the MCP tool surface: plain functions, JSON-shaped payloads.
    server.py    registers tools.py on an MCP server and runs stdio.

Nothing below `tools.py` knows about MCP, and nothing anywhere below the
`app/` package knows about the LLM.
"""

__version__ = "0.1.0"
