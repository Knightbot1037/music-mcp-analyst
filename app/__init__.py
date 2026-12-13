"""The chat app: an MCP client plus a Sarvam-backed agent loop.

Layer rule -- nothing in this package analyses music. It talks to
``music_mcp.server`` over stdio and to the Sarvam API over HTTPS, and renders
the result. If a question can't be answered through an MCP tool, the answer is
"that tool doesn't exist yet", not "let me open the CSV".

    sarvam_client.py  one HTTP call to /v2/chat/completions
    mcp_client.py     spawn the server, list its tools, call them
    agent.py          the tool-calling loop that joins the two
    fake_model.py     a scripted stand-in so the loop is testable without a key
    streamlit_app.py  the UI (phase 8)
"""
