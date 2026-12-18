"""Gemini API shape (`generateContent` and `streamGenerateContent`)."""

from __future__ import annotations

import json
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
    sse_data,
)

__all__ = ["GeminiFormat", "error_body"]

_PARAMS: Final = (
    "temperature",
    "topP",
    "topK",
    "maxOutputTokens",
    "stopSequences",
    "seed",
    "presencePenalty",
    "frequencyPenalty",
    "candidateCount",
    "thinkingConfig",
)
_FORMAT_KEYS: Final = ("responseMimeType", "responseSchema", "responseJsonSchema")
_ROLES: Final = {"user": Role.USER, "model": Role.ASSISTANT, "function": Role.TOOL}
_STATUS_NAMES: Final = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    404: "NOT_FOUND",
    405: "INVALID_ARGUMENT",
    413: "INVALID_ARGUMENT",
    502: "UNAVAILABLE",
}
_DEFAULT_STATUS: Final = "INTERNAL"
_FINISH_REASON: Final = "STOP"
_IMAGE_MIME_PREFIX: Final = "image/"


def error_body(status: int, message: str) -> JSONValue:
    """Return a Gemini-shaped error body."""
    return {
        "error": {
            "code": status,
            "message": message,
            "status": _STATUS_NAMES.get(status, _DEFAULT_STATUS),
        }
    }


def _as_mapping(value: object) -> Mapping[str, JSONValue] | None:
    return value if isinstance(value, dict) else None


def _first(source: Mapping[str, JSONValue], *names: str) -> JSONValue:
    """Return the first present value among camelCase and snake_case spellings."""
    for name in names:
        if name in source:
            return source[name]
    return None


def _blob_label(blob: JSONValue) -> str:
    mapping = _as_mapping(blob)
    mime = mapping.get("mimeType", mapping.get("mime_type")) if mapping is not None else None
    if isinstance(mime, str) and mime.startswith(_IMAGE_MIME_PREFIX):
        return OMITTED_IMAGE
    return OMITTED_FILE


def _render_parts(parts: JSONValue) -> tuple[str, list[Message]]:
    """Return the text of `parts` and any function responses as TOOL messages."""
    if parts is None:
        return "", []
    if not isinstance(parts, list):
        raise RequestError("'parts' must be a list")
    pieces: list[str] = []
    tool_messages: list[Message] = []
    for raw in parts:
        part = _as_mapping(raw)
        if part is None:
            raise RequestError("each part must be an object")
        text = part.get("text")
        if isinstance(text, str):
            pieces.append(text)
        inline = _first(part, "inlineData", "inline_data")
        if inline is not None:
            pieces.append(_blob_label(inline))
        file_data = _first(part, "fileData", "file_data")
        if file_data is not None:
            pieces.append(_blob_label(file_data))
        call = _as_mapping(_first(part, "functionCall", "function_call"))
        if call is not None:
            pieces.append(render_tool_call(call.get("name"), call.get("args")))
        response = _as_mapping(_first(part, "functionResponse", "function_response"))
        if response is not None:
            body = json.dumps(response.get("response"), ensure_ascii=False)
            tool_messages.append(Message(Role.TOOL, render_tool_result(response.get("name"), body)))
    return "\n".join(piece for piece in pieces if piece), tool_messages


def _system_text(source: JSONValue) -> str:
    if source is None:
        return ""
    if isinstance(source, str):
        return source
    mapping = _as_mapping(source)
    if mapping is None:
        raise RequestError("'systemInstruction' must be an object")
    text, _ = _render_parts(mapping.get("parts"))
    return text


class GeminiFormat:
    """One Gemini route: generate, streamed as SSE, or streamed as a JSON array."""

    def __init__(self, model: str, *, streaming: bool, sse: bool) -> None:
        self._model = model
        self._streaming = streaming
        self.sse = sse
        # google-genai fails on `: keep-alive` comments and cannot report in-stream errors.
        self.early_stream = False

    def error_body(self, status: int, message: str) -> JSONValue:
        return error_body(status, message)

    def error_frame(self, status: int, message: str) -> bytes:
        return sse_data(error_body(status, message))

    def normalize(self, body: Mapping[str, JSONValue], request_id: str) -> LLMRequest:
        contents = body.get("contents")
        if isinstance(contents, dict):
            contents = [contents]
        if not isinstance(contents, list):
            raise RequestError("'contents' is required and must be a list")
        messages: list[Message] = []
        system = _system_text(_first(body, "systemInstruction", "system_instruction"))
        if system:
            messages.append(Message(Role.SYSTEM, system))
        for raw in contents:
            item = _as_mapping(raw)
            if item is None:
                raise RequestError("each content must be an object")
            text, tool_messages = _render_parts(item.get("parts"))
            messages.extend(tool_messages)
            if text or not tool_messages:
                messages.append(Message(role_for(item.get("role"), _ROLES), text))
        config = _as_mapping(_first(body, "generationConfig", "generation_config")) or {}
        response_format = {key: config[key] for key in _FORMAT_KEYS if key in config}
        return LLMRequest(
            request_id=request_id,
            provider=Provider.GEMINI,
            model=self._model,
            messages=tuple(messages),
            stream=self._streaming,
            params=collect_params(config, _PARAMS),
            tools=body.get("tools"),
            response_format=response_format or None,
        )

    def _chunk(self, request: LLMRequest, text: str) -> dict[str, JSONValue]:
        prompt = est_prompt_tokens(request.messages)
        completion = approx_tokens(text)
        return {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": _FINISH_REASON,
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": prompt,
                "candidatesTokenCount": completion,
                "totalTokenCount": prompt + completion,
            },
            "modelVersion": request.model,
            "responseId": request.request_id,
        }

    def reply(self, request: LLMRequest, text: str) -> JSONValue:
        chunk = self._chunk(request, text)
        return [chunk] if self._streaming else chunk

    def stream_frames(self, request: LLMRequest, text: str) -> Iterator[bytes]:
        yield sse_data(self._chunk(request, text))
