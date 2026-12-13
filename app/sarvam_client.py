"""A thin async client for the Sarvam chat completions API.

One method -- :meth:`SarvamClient.chat` -- because the agent loop needs exactly
that: send messages plus tool definitions, get back a message that either
contains text or a tool call.

Two things worth knowing about this endpoint:

* ``POST /v2/chat/completions`` is the OpenAI-compatible surface; ``/v1`` is the
  legacy one. We use V2.
* ``parallel_tool_calls`` is forced to ``false`` by the API, so a turn carries at
  most one tool call. Sending it explicitly documents that we expect it.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from music_mcp import config


class SarvamError(RuntimeError):
    """A chat completion failed. ``status`` is the HTTP status when there was one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def to_sarvam_tool(tool: Any) -> dict[str, Any]:
    """Convert one MCP ``Tool`` into Sarvam's function-calling format.

    This is the only place the two schemas meet, so there is no hand-written
    duplicate to drift out of sync with the server.
    """
    parameters = getattr(tool, "input_schema", None) or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": (tool.description or "").strip(),
            "parameters": parameters,
        },
    }


def to_sarvam_tools(tools: list[Any]) -> list[dict[str, Any]]:
    return [to_sarvam_tool(tool) for tool in tools]


class SarvamClient:
    """Async wrapper around the chat completions endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get(config.SARVAM_API_KEY_ENV, "").strip()
        if not self.api_key:
            raise SarvamError(
                f"{config.SARVAM_API_KEY_ENV} is not set. Copy .env.example to .env and add "
                f"your key, or export it in the shell before running the app."
            )
        self.base_url = (base_url or config.SARVAM_BASE_URL).rstrip("/")
        self.model = model or config.SARVAM_MODEL
        self.timeout = timeout or config.SARVAM_TIMEOUT
        # Injectable so tests can drive the client without the network.
        self._transport = transport

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}{config.SARVAM_CHAT_PATH}"

    def _headers(self) -> dict[str, str]:
        return {"api-subscription-key": self.api_key, "content-type": "application/json"}

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float = 0.2,
        max_tokens: int = 2000,
    ) -> dict[str, Any]:
        """Send one turn and return the assistant message.

        The returned dict has ``content``, ``tool_calls``, ``finish_reason`` and
        ``usage``, mirroring the API so the caller doesn't have to know the envelope.

        Watch the token budget: ``sarvam-105b`` spends part of ``max_tokens`` on
        reasoning before writing any visible text, so a turn can come back with
        ``content: None`` and ``finish_reason: "length"``. Callers should treat
        that as a failure to answer, not as an empty answer.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
            # The API enforces this anyway; sending it makes the intent explicit.
            payload["parallel_tool_calls"] = False

        data = await self._post(payload)

        try:
            choice = data["choices"][0]
        except (KeyError, IndexError) as exc:
            raise SarvamError(f"unexpected response shape from Sarvam: {data!r}") from exc

        message = choice.get("message", {})
        return {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": message.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage", {}),
        }

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST with one retry on a transient failure, and readable errors."""
        last_error: Exception | None = None

        for attempt in range(2):
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, transport=self._transport
                ) as client:
                    response = await client.post(
                        self.endpoint, headers=self._headers(), json=payload
                    )
            except httpx.TimeoutException as exc:
                last_error = SarvamError(
                    f"Sarvam did not respond within {self.timeout:.0f}s. "
                    f"Try a shorter question or check the network."
                )
                if attempt == 0:
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                raise SarvamError(f"could not reach {self.endpoint}: {exc}") from exc

            if response.status_code == 200:
                return response.json()

            if response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                last_error = self._error_for(response)
                continue

            raise self._error_for(response)

        raise last_error or SarvamError("Sarvam request failed")

    @staticmethod
    def _error_for(response: httpx.Response) -> SarvamError:
        detail = response.text[:300].replace("\n", " ")
        hints = {
            400: "the request was rejected -- check the message history shape",
            401: "the API key was rejected -- check SARVAM_API_KEY in .env",
            403: "authentication failed -- Sarvam returns 403 for an invalid key as well as "
                 "for a key without access to this model",
            404: "model or endpoint not found -- check SARVAM_MODEL and SARVAM_BASE_URL",
            422: "a request field was invalid",
            429: "rate limited -- wait a moment and retry",
        }
        hint = hints.get(response.status_code, "see the response body")
        return SarvamError(f"Sarvam returned {response.status_code}: {hint}. {detail}", response.status_code)

    async def health(self) -> dict[str, Any]:
        """Cheapest possible real call, used by the preflight check.

        Returns the reply *and* why it was empty when it is. Measured on
        sarvam-105b: "reply with ok" costs 35 reasoning tokens plus 4 visible
        ones, so a budget of 8 yields ``content: None`` with
        ``finish_reason: "length"`` -- which looks like a broken connection and
        isn't.
        """
        message = await self.chat(
            [{"role": "user", "content": "Reply with the single word: ok"}],
            temperature=0.0,
            max_tokens=64,
        )
        usage = message.get("usage") or {}
        return {
            "content": (message.get("content") or "").strip(),
            "finish_reason": message.get("finish_reason"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        }
