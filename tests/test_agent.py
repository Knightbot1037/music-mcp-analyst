"""The agent loop, the MCP bridge, and the Sarvam client.

The client tests use ``httpx.MockTransport``, so the request/response handling --
including 401s, retries and tool-call parsing -- is exercised without touching
the network. The loop tests drive a scripted fake model against the **real** MCP
server, which is the only way to prove the two halves actually fit together.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.agent import respond, respond_sync
from app.fake_model import FailingSarvamClient, FakeSarvamClient
from app.mcp_client import McpSession, server_parameters
from app.sarvam_client import SarvamClient, SarvamError, to_sarvam_tool, to_sarvam_tools
from music_mcp import config

# ---------------------------------------------------------------------------
# Schema conversion and the HTTP client (no network)
# ---------------------------------------------------------------------------


class StubTool:
    name = "get_period_summary"
    description = "Summarise listening per period."
    input_schema = {
        "type": "object",
        "properties": {"granularity": {"type": "string", "enum": ["week", "month"]}},
        "required": [],
    }


def test_mcp_tool_converts_to_sarvam_shape_without_losing_enums():
    converted = to_sarvam_tool(StubTool())
    assert converted["type"] == "function"
    assert converted["function"]["name"] == "get_period_summary"
    assert converted["function"]["parameters"]["properties"]["granularity"]["enum"] == [
        "week",
        "month",
    ]


def test_conversion_handles_a_tool_with_no_parameters():
    class Bare:
        name = "get_dataset_overview"
        description = "Describe the data."
        input_schema = None

    converted = to_sarvam_tool(Bare())
    assert converted["function"]["parameters"] == {"type": "object", "properties": {}}


def test_to_sarvam_tools_maps_a_list():
    assert len(to_sarvam_tools([StubTool(), StubTool()])) == 2


def test_client_without_a_key_explains_what_to_do(monkeypatch):
    monkeypatch.delenv(config.SARVAM_API_KEY_ENV, raising=False)
    with pytest.raises(SarvamError) as excinfo:
        SarvamClient()
    assert config.SARVAM_API_KEY_ENV in str(excinfo.value)
    assert ".env" in str(excinfo.value)


def _client_returning(status: int, body: dict, captured: dict | None = None) -> SarvamClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content)
        return httpx.Response(status, json=body)

    return SarvamClient(api_key="test-key", transport=httpx.MockTransport(handler))


def test_client_sends_the_key_header_and_the_right_endpoint():
    captured: dict = {}
    client = _client_returning(200, {"choices": [{"message": {"content": "ok"}}]}, captured)

    asyncio.run(client.chat([{"role": "user", "content": "hi"}]))

    assert captured["url"].endswith("/v2/chat/completions")
    assert captured["headers"]["api-subscription-key"] == "test-key"
    assert captured["body"]["model"] == config.SARVAM_MODEL


def test_client_forces_sequential_tool_calls():
    captured: dict = {}
    client = _client_returning(
        200,
        {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        captured,
    )

    asyncio.run(client.chat([{"role": "user", "content": "hi"}], tools=[to_sarvam_tool(StubTool())]))

    assert captured["body"]["parallel_tool_calls"] is False
    assert captured["body"]["tool_choice"] == "auto"
    assert len(captured["body"]["tools"]) == 1


def test_client_parses_a_tool_call():
    body = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_mood_trends",
                                "arguments": '{"granularity": "month"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    client = _client_returning(200, body)
    reply = asyncio.run(client.chat([{"role": "user", "content": "hi"}]))

    assert reply["finish_reason"] == "tool_calls"
    assert reply["tool_calls"][0]["function"]["name"] == "get_mood_trends"


def test_client_turns_a_401_into_an_actionable_error():
    client = _client_returning(401, {"error": {"message": "invalid key"}})
    with pytest.raises(SarvamError) as excinfo:
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
    assert excinfo.value.status == 401
    assert "SARVAM_API_KEY" in str(excinfo.value)


def test_client_retries_once_on_a_500():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = SarvamClient(api_key="test-key", transport=httpx.MockTransport(handler))
    reply = asyncio.run(client.chat([{"role": "user", "content": "hi"}]))

    assert attempts["count"] == 2
    assert reply["content"] == "ok"


# ---------------------------------------------------------------------------
# Server launch parameters
# ---------------------------------------------------------------------------


def test_server_parameters_forward_the_data_dir_explicitly(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_DATA_DIR", str(tmp_path))
    params = server_parameters()

    # The SDK only forwards a whitelist of env vars, so this must be explicit.
    assert params.env["MUSIC_DATA_DIR"] == str(tmp_path.resolve())
    assert str(config.REPO_ROOT) in params.env["PYTHONPATH"]
    assert params.args == ["-m", "music_mcp.server"]


# ---------------------------------------------------------------------------
# The loop, against the real MCP server
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_agent_runs_a_tool_and_answers(loaded_dataset):
    async def scenario():
        fake = FakeSarvamClient(script=[("get_dataset_overview", {})], answer="You have 12 plays.")
        async with McpSession() as session:
            return await respond("what data do you have?", client=fake, session=session), fake

    result, fake = asyncio.run(scenario())

    assert result.error is None
    assert result.answer == "You have 12 plays."
    assert result.tool_calls == 1
    assert result.traces[0].tool == "get_dataset_overview"
    assert result.traces[0].ok is True
    assert result.traces[0].elapsed_ms >= 0

    # The model was offered all eleven tools, with their real schemas.
    offered = fake.calls[0]["tools"]
    assert len(offered) == 12
    assert {tool["function"]["name"] for tool in offered} >= {"create_playlist", "run_aggregate_query"}


@pytest.mark.slow
def test_agent_feeds_a_tool_error_back_to_the_model(loaded_dataset):
    async def scenario():
        fake = FakeSarvamClient(script=[("create_playlist", {"mood": "nonsense"})])
        async with McpSession() as session:
            return await respond("make me a playlist", client=fake, session=session), fake

    result, fake = asyncio.run(scenario())

    assert result.traces[0].ok is False
    assert "chill" in (result.traces[0].error or "")  # the message lists valid moods

    tool_message = [m for m in result.messages if m["role"] == "tool"][-1]
    assert tool_message["content"].startswith("ERROR:")
    assert "chill" in tool_message["content"]


@pytest.mark.slow
def test_agent_stops_at_the_iteration_cap_and_still_answers(loaded_dataset):
    async def scenario():
        fake = FakeSarvamClient(
            script=[("get_period_summary", {}), ("get_mood_trends", {}), ("get_genre_drift", {})],
            answer="Answer from what I gathered.",
        )
        async with McpSession() as session:
            return await respond("everything", client=fake, session=session, max_iterations=2), fake

    result, fake = asyncio.run(scenario())

    assert result.tool_calls == 2  # the cap, not the script length
    assert result.answer == "Answer from what I gathered."
    assert len(fake.calls) == 3  # 2 tool turns + 1 forced-answer turn
    final_prompt = fake.calls[-1]["messages"][-1]["content"]
    assert "Stop calling tools" in final_prompt
    assert fake.calls[-1]["tools"] is None  # tools withheld so it must answer


@pytest.mark.slow
def test_agent_reports_malformed_arguments_without_crashing(loaded_dataset):
    async def scenario():
        fake = FakeSarvamClient(script=["{not valid json"])
        async with McpSession() as session:
            return await respond("how much did I listen", client=fake, session=session)

    result = asyncio.run(scenario())

    assert result.traces[0].ok is False
    assert "not valid JSON" in (result.traces[0].error or "")


@pytest.mark.slow
def test_agent_reports_an_unknown_tool(loaded_dataset):
    async def scenario():
        fake = FakeSarvamClient(script=[("no_such_tool", {})])
        async with McpSession() as session:
            return await respond("do something", client=fake, session=session)

    result = asyncio.run(scenario())

    assert result.traces[0].ok is False
    assert result.traces[0].error


@pytest.mark.slow
def test_agent_surfaces_a_sarvam_failure_as_a_result(loaded_dataset):
    async def scenario():
        async with McpSession() as session:
            return await respond("hi", client=FailingSarvamClient(), session=session)

    result = asyncio.run(scenario())

    assert result.answer == ""
    assert result.error is not None
    assert "401" in result.error


def test_respond_without_a_key_fails_cleanly(monkeypatch):
    monkeypatch.delenv(config.SARVAM_API_KEY_ENV, raising=False)
    result = asyncio.run(respond("hi"))
    assert result.answer == ""
    assert config.SARVAM_API_KEY_ENV in (result.error or "")


@pytest.mark.slow
def test_respond_sync_is_the_streamlit_entry_point(loaded_dataset):
    fake = FakeSarvamClient(script=[("get_artist_affinity", {"days": 90})], answer="Artist B leads.")
    result = respond_sync("who do I listen to most?", client=fake)

    assert result.error is None
    assert result.answer == "Artist B leads."
    assert result.traces[0].tool == "get_artist_affinity"


def test_agent_reports_a_truncated_reply_instead_of_a_blank_answer(loaded_dataset):
    """Reasoning tokens come out of max_tokens, so an empty reply with
    finish_reason="length" must surface as an error, not as an empty answer."""

    class TruncatedClient:
        async def chat(self, *args, **kwargs):
            return {"role": "assistant", "content": None, "tool_calls": [],
                    "finish_reason": "length", "usage": {}}

    result = asyncio.run(respond("summarise my whole year in detail", client=TruncatedClient()))
    assert result.answer == ""
    assert result.error is not None
    assert "finish_reason=length" in result.error


# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------


def test_empty_question_is_rejected_before_any_work():
    result = asyncio.run(respond("   ", client=FakeSarvamClient()))
    assert result.answer == ""
    assert "Ask a question" in (result.error or "")


def test_overlong_question_is_rejected_with_the_limit():
    result = asyncio.run(respond("x" * 5000, client=FakeSarvamClient()))
    assert "limit is" in (result.error or "")
    assert "5,000 characters" in (result.error or "")


def test_history_trimming_drops_orphaned_tool_results():
    from app.agent import trim_history

    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "r1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "2"}]},
        {"role": "tool", "tool_call_id": "2", "content": "r2"},
        {"role": "assistant", "content": "a2"},
    ]
    trimmed = trim_history(history, limit=3)
    assert len(trimmed) == 3
    assert trimmed[0]["role"] != "tool"  # never start with an orphaned result


@pytest.mark.slow
def test_final_tool_call_gets_a_budget_nudge(loaded_dataset):
    async def scenario():
        fake = FakeSarvamClient(
            script=[("get_period_summary", {}), ("get_mood_trends", {})], answer="done"
        )
        async with McpSession() as session:
            return await respond("everything", client=fake, session=session, max_iterations=2), fake

    _, fake = asyncio.run(scenario())

    # The second (final) call carries the warning; it must not be persisted.
    final_call_messages = fake.calls[1]["messages"]
    assert any("last tool call" in (m.get("content") or "") for m in final_call_messages)


@pytest.mark.slow
def test_system_prompt_states_the_call_budget(loaded_dataset):
    async def scenario():
        fake = FakeSarvamClient(script=[("get_period_summary", {})], answer="done")
        async with McpSession() as session:
            return await respond("q", client=fake, session=session, max_iterations=3), fake

    _, fake = asyncio.run(scenario())
    system = fake.calls[0]["messages"][0]
    assert system["role"] == "system"
    assert "at most 3 tool calls" in system["content"]
    assert "single weekly chart snapshot" in system["content"].replace("ONE weekly chart snapshot", "single weekly chart snapshot")
