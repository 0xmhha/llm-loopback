"""Helpers shared by the provider API adapters of the endpoint."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from typing import Final, Protocol

from llm_loopback.contracts import JSONValue, LLMRequest, Message, Role

__all__ = [
    "CHARS_PER_TOKEN",
    "OMITTED_FILE",
    "OMITTED_IMAGE",
    "ApiFormat",
    "RequestError",
    "approx_tokens",
    "collect_params",
    "dump_json",
    "est_prompt_tokens",
    "render_tool_call",
    "render_tool_result",
    "role_for",
    "sse_data",
    "sse_event",
]

CHARS_PER_TOKEN: Final = 4
OMITTED_IMAGE: Final = "[image omitted]"
OMITTED_FILE: Final = "[file omitted]"


class RequestError(Exception):
    """The request body is well-formed JSON but not a request the endpoint can serve."""


class ApiFormat(Protocol):
    """One provider API shape: request normalization and reply formatting."""

    sse: bool
    """True when a streaming request is answered as `text/event-stream`.

    When False, a streaming request is answered with the JSON from `reply`.
    """

    early_stream: bool
    """True when the SDK tolerates an early 200 response with `: keep-alive` comments.

    Such formats also get in-stream error frames when the responder fails late. For the
    others (OpenAI Responses, Gemini) the server sends nothing until the responder is done, so
    a failure is a normal HTTP error that the SDK raises as its usual exception.
    """

    def error_body(self, status: int, message: str) -> JSONValue:
        """Return the provider-shaped JSON error body."""
        ...

    def error_frame(self, status: int, message: str) -> bytes:
        """Return an SSE frame that reports an error after the stream has started."""
        ...

    def normalize(self, body: Mapping[str, JSONValue], request_id: str) -> LLMRequest:
        """Turn a decoded request body into an `LLMRequest`.

        Raises:
            RequestError: The body lacks something required.
        """
        ...

    def reply(self, request: LLMRequest, text: str) -> JSONValue:
        """Return the JSON reply body for a non-streaming (or JSON-array stream) request."""
        ...

    def stream_frames(self, request: LLMRequest, text: str) -> Iterable[bytes]:
        """Return the SSE frames that carry `text` as one content chunk."""
        ...


def approx_tokens(text: str) -> int:
    """Return the approximate token count of `text`."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def est_prompt_tokens(messages: Iterable[Message]) -> int:
    """Return the approximate token count of a whole conversation."""
    return approx_tokens("".join(message.content for message in messages))


def dump_json(value: JSONValue) -> bytes:
    """Serialize `value` as compact UTF-8 JSON."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sse_data(value: JSONValue) -> bytes:
    """Return an SSE frame with only a `data:` field."""
    return b"data: " + dump_json(value) + b"\n\n"


def sse_event(name: str, value: JSONValue) -> bytes:
    """Return an SSE frame with an `event:` name and a `data:` field."""
    return f"event: {name}\n".encode() + sse_data(value)


def render_tool_call(name: object, arguments: object) -> str:
    """Render a tool call from the history as readable text."""
    args = arguments if isinstance(arguments, str) else json.dumps(arguments, default=str)
    return f"[tool call] {name}({args})"


def render_tool_result(call_id: object, content: str) -> str:
    """Render a tool result from the history as readable text."""
    label = f" {call_id}" if call_id else ""
    return f"[tool result{label}] {content}"


def collect_params(body: Mapping[str, JSONValue], keys: Iterable[str]) -> dict[str, JSONValue]:
    """Return the sampling parameters named in `keys` that `body` carries."""
    return {key: body[key] for key in keys if body.get(key) is not None}


def role_for(value: object, mapping: Mapping[str, Role], default: Role = Role.USER) -> Role:
    """Map a provider role name to a `Role`."""
    return mapping.get(value, default) if isinstance(value, str) else default
