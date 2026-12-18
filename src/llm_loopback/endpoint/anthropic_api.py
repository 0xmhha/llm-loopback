"""Anthropic Messages API shape."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Final

from llm_loopback.contracts import JSONValue, LLMRequest, Message, Provider, Role

from ._common import (
    OMITTED_FILE,
    OMITTED_IMAGE,
    RequestError,
    approx_tokens,
    collect_params,
    est_prompt_tokens,
    render_tool_call,
    render_tool_result,
    role_for,
    sse_event,
)

__all__ = ["MessagesFormat", "error_body"]

_PARAMS: Final = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "stop_sequences",
    "thinking",
)
_ROLES: Final = {"user": Role.USER, "assistant": Role.ASSISTANT}
_ERROR_TYPES: Final = {
    400: "invalid_request_error",
    401: "authentication_error",
    404: "not_found_error",
    405: "invalid_request_error",
    413: "request_too_large",
}
_DEFAULT_ERROR_TYPE: Final = "api_error"
_STOP_REASON: Final = "end_turn"


def error_body(status: int, message: str) -> JSONValue:
    """Return an Anthropic-shaped error body."""
    return {
        "type": "error",
        "error": {"type": _ERROR_TYPES.get(status, _DEFAULT_ERROR_TYPE), "message": message},
    }


def _as_mapping(value: object) -> Mapping[str, JSONValue] | None:
    return value if isinstance(value, dict) else None


def _text_of(content: JSONValue) -> str:
    """Render tool-result or system content (string or text blocks) as text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError("content must be a string or a list of blocks")
    pieces: list[str] = []
    for block in content:
        item = _as_mapping(block)
        if item is None:
            raise RequestError("content blocks must be objects")
        kind = item.get("type")
        if kind == "text":
            text = item.get("text")
            pieces.append(text if isinstance(text, str) else "")
        elif kind == "image":
            pieces.append(OMITTED_IMAGE)
        elif kind in {"document", "file"}:
            pieces.append(OMITTED_FILE)
    return "".join(pieces)


def _message_parts(role: Role, content: JSONValue) -> list[Message]:
    """Split one Anthropic message into conversation messages.

    Tool results become their own `Role.TOOL` messages; everything else stays in one
    message with the original role.
    """
    if isinstance(content, str):
        return [Message(role, content)]
    if not isinstance(content, list):
        raise RequestError("message content must be a string or a list of blocks")
    pieces: list[str] = []
    tool_messages: list[Message] = []
    for block in content:
        item = _as_mapping(block)
        if item is None:
            raise RequestError("content blocks must be objects")
        kind = item.get("type")
        if kind == "text":
            text = item.get("text")
            pieces.append(text if isinstance(text, str) else "")
        elif kind == "image":
            pieces.append(OMITTED_IMAGE)
        elif kind in {"document", "file"}:
            pieces.append(OMITTED_FILE)
        elif kind in {"tool_use", "server_tool_use"}:
            pieces.append(render_tool_call(item.get("name"), item.get("input")))
        elif kind == "tool_result":
            body = _text_of(item.get("content"))
            tool_messages.append(
                Message(Role.TOOL, render_tool_result(item.get("tool_use_id"), body))
            )
    messages = list(tool_messages)
    text = "\n".join(piece for piece in pieces if piece)
    if text or not messages:
        messages.append(Message(role, text))
    return messages


class MessagesFormat:
    """`POST /v1/messages`."""

    sse = True
    early_stream = True

    def error_body(self, status: int, message: str) -> JSONValue:
        return error_body(status, message)

    def error_frame(self, status: int, message: str) -> bytes:
        return sse_event("error", error_body(status, message))

    def normalize(self, body: Mapping[str, JSONValue], request_id: str) -> LLMRequest:
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise RequestError("'model' is required and must be a non-empty string")
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list):
            raise RequestError("'messages' is required and must be a list")
        messages: list[Message] = []
        system = _text_of(body.get("system"))
        if system:
            messages.append(Message(Role.SYSTEM, system))
        for raw in raw_messages:
            item = _as_mapping(raw)
            if item is None:
                raise RequestError("each message must be an object")
            messages.extend(_message_parts(role_for(item.get("role"), _ROLES), item.get("content")))
        return LLMRequest(
            request_id=request_id,
            provider=Provider.ANTHROPIC,
            model=model,
            messages=tuple(messages),
            stream=body.get("stream") is True,
            params=collect_params(body, _PARAMS),
            tools=body.get("tools"),
            response_format=body.get("output_format", body.get("output_config")),
        )

    def reply(self, request: LLMRequest, text: str) -> JSONValue:
        return {
            "id": f"msg_{request.request_id}",
            "type": "message",
            "role": "assistant",
            "model": request.model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": _STOP_REASON,
            "stop_sequence": None,
            "usage": {
                "input_tokens": est_prompt_tokens(request.messages),
                "output_tokens": approx_tokens(text),
            },
        }

    def stream_frames(self, request: LLMRequest, text: str) -> Iterator[bytes]:
        prompt = est_prompt_tokens(request.messages)
        started: dict[str, JSONValue] = {
            "id": f"msg_{request.request_id}",
            "type": "message",
            "role": "assistant",
            "model": request.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": prompt, "output_tokens": 1},
        }
        yield sse_event("message_start", {"type": "message_start", "message": started})
        yield sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        )
        yield sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        )
        yield sse_event("content_block_stop", {"type": "content_block_stop", "index": 0})
        yield sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": _STOP_REASON, "stop_sequence": None},
                "usage": {"output_tokens": approx_tokens(text)},
            },
        )
        yield sse_event("message_stop", {"type": "message_stop"})
