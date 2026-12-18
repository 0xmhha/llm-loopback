"""OpenAI API shapes: Chat Completions, Responses and the model list."""

from __future__ import annotations

import time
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
    sse_event,
)

__all__ = [
    "ChatCompletionsFormat",
    "ResponsesFormat",
    "error_body",
    "models_body",
]

_CHAT_PARAMS: Final = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
    "n",
)
_RESPONSES_PARAMS: Final = (
    "temperature",
    "top_p",
    "max_output_tokens",
    "reasoning",
    "seed",
)
_ROLES: Final = {
    "system": Role.SYSTEM,
    "developer": Role.SYSTEM,
    "user": Role.USER,
    "assistant": Role.ASSISTANT,
    "tool": Role.TOOL,
    "function": Role.TOOL,
}
_STATUS_TYPES: Final = {
    400: "invalid_request_error",
    401: "invalid_request_error",
    404: "invalid_request_error",
    405: "invalid_request_error",
    413: "invalid_request_error",
}
_STATUS_CODES: Final = {401: "invalid_api_key", 404: "not_found", 413: "request_too_large"}
_DEFAULT_ERROR_TYPE: Final = "server_error"
_TEXT_PART_TYPES: Final = frozenset({"text", "input_text", "output_text", "refusal"})
_IMAGE_PART_TYPES: Final = frozenset({"image_url", "input_image", "image"})
_FILE_PART_TYPES: Final = frozenset({"file", "input_file", "input_audio", "audio"})


def error_body(status: int, message: str) -> JSONValue:
    """Return an OpenAI-shaped error body."""
    return {
        "error": {
            "message": message,
            "type": _STATUS_TYPES.get(status, _DEFAULT_ERROR_TYPE),
            "param": None,
            "code": _STATUS_CODES.get(status),
        }
    }


def models_body() -> JSONValue:
    """Return the (empty) OpenAI model list."""
    return {"object": "list", "data": []}


def _as_mapping(value: object) -> Mapping[str, JSONValue] | None:
    return value if isinstance(value, dict) else None


def render_content(content: JSONValue) -> str:
    """Render OpenAI message content (a string or a list of parts) as text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError("message content must be a string or a list of parts")
    pieces: list[str] = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
            continue
        item = _as_mapping(part)
        if item is None:
            raise RequestError("content parts must be objects")
        kind = item.get("type")
        if kind in _TEXT_PART_TYPES:
            text = item.get("text")
            pieces.append(text if isinstance(text, str) else "")
        elif kind in _IMAGE_PART_TYPES:
            pieces.append(OMITTED_IMAGE)
        elif kind in _FILE_PART_TYPES:
            pieces.append(OMITTED_FILE)
    return "".join(pieces)


class _OpenAIFormat:
    """Behavior shared by the two OpenAI request shapes."""

    sse = True
    early_stream = True

    def error_body(self, status: int, message: str) -> JSONValue:
        return error_body(status, message)

    def error_frame(self, status: int, message: str) -> bytes:
        return sse_data(error_body(status, message))


def _require_model(body: Mapping[str, JSONValue]) -> str:
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise RequestError("'model' is required and must be a non-empty string")
    return model


class ChatCompletionsFormat(_OpenAIFormat):
    """`POST /v1/chat/completions`."""

    def normalize(self, body: Mapping[str, JSONValue], request_id: str) -> LLMRequest:
        model = _require_model(body)
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list):
            raise RequestError("'messages' is required and must be a list")
        messages: list[Message] = []
        for raw in raw_messages:
            item = _as_mapping(raw)
            if item is None:
                raise RequestError("each message must be an object")
            role = role_for(item.get("role"), _ROLES)
            text = render_content(item.get("content"))
            if role is Role.TOOL:
                text = render_tool_result(item.get("tool_call_id") or item.get("name"), text)
            text = "\n".join(piece for piece in (text, *_tool_call_lines(item)) if piece)
            messages.append(Message(role, text))
        params = collect_params(body, _CHAT_PARAMS)
        tools = body.get("tools", body.get("functions"))
        stream = body.get("stream") is True
        options = _as_mapping(body.get("stream_options"))
        if stream and options is not None and options.get("include_usage") is True:
            params["stream_include_usage"] = True
        return LLMRequest(
            request_id=request_id,
            provider=Provider.OPENAI,
            model=model,
            messages=tuple(messages),
            stream=stream,
            params=params,
            tools=tools,
            response_format=body.get("response_format"),
        )

    def reply(self, request: LLMRequest, text: str) -> JSONValue:
        """Return a chat completion.

        When the request asks for `n` > 1 choices, the responder is still called once and
        every choice (indexes 0..n-1, at most `MAX_CHOICES`) carries the same reply text.
        """
        prompt = est_prompt_tokens(request.messages)
        completion = approx_tokens(text)
        choices: list[JSONValue] = [
            {
                "index": index,
                "message": {"role": "assistant", "content": text, "refusal": None},
                "finish_reason": "stop",
                "logprobs": None,
            }
            for index in range(_choice_count(request))
        ]
        return {
            "id": _completion_id(request),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": choices,
            "usage": _usage(prompt, completion),
        }

    def stream_frames(self, request: LLMRequest, text: str) -> Iterator[bytes]:
        created = int(time.time())
        base: dict[str, JSONValue] = {
            "id": _completion_id(request),
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
        }

        count = _choice_count(request)

        def chunk(delta: dict[str, JSONValue], finish: str | None) -> dict[str, JSONValue]:
            choices: list[JSONValue] = [
                {"index": index, "delta": delta, "finish_reason": finish} for index in range(count)
            ]
            return {**base, "choices": choices}

        yield sse_data(chunk({"role": "assistant", "content": text}, None))
        yield sse_data(chunk({}, "stop"))
        if request.params.get("stream_include_usage") is True:
            usage = _usage(est_prompt_tokens(request.messages), approx_tokens(text))
            yield sse_data({**base, "choices": [], "usage": usage})
        yield b"data: [DONE]\n\n"


MAX_CHOICES: Final = 16
"""Upper bound on the number of identical choices returned for `n` > 1."""


def _choice_count(request: LLMRequest) -> int:
    requested = request.params.get("n")
    if isinstance(requested, int) and not isinstance(requested, bool) and requested > 1:
        return min(requested, MAX_CHOICES)
    return 1


def _tool_call_lines(message: Mapping[str, JSONValue]) -> list[str]:
    lines: list[str] = []
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        call_map = _as_mapping(call)
        function = _as_mapping(call_map.get("function")) if call_map is not None else None
        if function is not None:
            lines.append(render_tool_call(function.get("name"), function.get("arguments")))
    legacy = _as_mapping(message.get("function_call"))
    if legacy is not None:
        lines.append(render_tool_call(legacy.get("name"), legacy.get("arguments")))
    return lines


def _completion_id(request: LLMRequest) -> str:
    return f"chatcmpl-{request.request_id}"


def _usage(prompt: int, completion: int) -> dict[str, JSONValue]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


class ResponsesFormat(_OpenAIFormat):
    """`POST /v1/responses` (text only)."""

    # The Responses SDK neither raises on a late in-stream error nor accepts keep-alive
    # comment lines reliably, so the server answers only once the responder has finished.
    early_stream = False

    def normalize(self, body: Mapping[str, JSONValue], request_id: str) -> LLMRequest:
        model = _require_model(body)
        messages: list[Message] = []
        instructions = body.get("instructions")
        if isinstance(instructions, str) and instructions:
            messages.append(Message(Role.SYSTEM, instructions))
        raw_input = body.get("input")
        if isinstance(raw_input, str):
            messages.append(Message(Role.USER, raw_input))
        elif isinstance(raw_input, list):
            for raw in raw_input:
                messages.extend(_input_item(raw))
        else:
            raise RequestError("'input' is required and must be a string or a list")
        params = collect_params(body, _RESPONSES_PARAMS)
        text_config = _as_mapping(body.get("text"))
        response_format = text_config.get("format") if text_config is not None else None
        return LLMRequest(
            request_id=request_id,
            provider=Provider.OPENAI,
            model=model,
            messages=tuple(messages),
            stream=body.get("stream") is True,
            params=params,
            tools=body.get("tools"),
            response_format=response_format,
        )

    def _response(
        self, request: LLMRequest, text: str, *, status: str, with_output: bool
    ) -> dict[str, JSONValue]:
        output: list[JSONValue] = []
        if with_output:
            output.append(_output_message(request, text, status="completed"))
        usage: JSONValue = None
        if status == "completed":
            prompt = est_prompt_tokens(request.messages)
            completion = approx_tokens(text)
            usage = {
                "input_tokens": prompt,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": completion,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": prompt + completion,
            }
        return {
            "id": f"resp_{request.request_id}",
            "object": "response",
            "created_at": float(int(time.time())),
            "status": status,
            "error": None,
            "incomplete_details": None,
            "instructions": request.system_prompt,
            "model": request.model,
            "output": output,
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "usage": usage,
        }

    def reply(self, request: LLMRequest, text: str) -> JSONValue:
        return self._response(request, text, status="completed", with_output=True)

    def stream_frames(self, request: LLMRequest, text: str) -> Iterator[bytes]:
        sequence = 0

        def event(name: str, payload: dict[str, JSONValue]) -> bytes:
            nonlocal sequence
            data: dict[str, JSONValue] = {"type": name, **payload, "sequence_number": sequence}
            sequence += 1
            return sse_event(name, data)

        item_id = f"msg_{request.request_id}"
        empty_part: dict[str, JSONValue] = {"type": "output_text", "text": "", "annotations": []}
        full_part: dict[str, JSONValue] = {**empty_part, "text": text}
        in_progress = self._response(request, "", status="in_progress", with_output=False)
        yield event("response.created", {"response": in_progress})
        yield event("response.in_progress", {"response": in_progress})
        started: dict[str, JSONValue] = {
            "id": item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
        yield event("response.output_item.added", {"output_index": 0, "item": started})
        location: dict[str, JSONValue] = {
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
        }
        yield event("response.content_part.added", {**location, "part": empty_part})
        yield event("response.output_text.delta", {**location, "delta": text, "logprobs": []})
        yield event("response.output_text.done", {**location, "text": text, "logprobs": []})
        yield event("response.content_part.done", {**location, "part": full_part})
        item = _output_message(request, text, status="completed")
        yield event("response.output_item.done", {"output_index": 0, "item": item})
        done = self._response(request, text, status="completed", with_output=True)
        yield event("response.completed", {"response": done})


def _output_message(request: LLMRequest, text: str, *, status: str) -> dict[str, JSONValue]:
    return {
        "id": f"msg_{request.request_id}",
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _input_item(raw: JSONValue) -> list[Message]:
    item = _as_mapping(raw)
    if item is None:
        raise RequestError("each input item must be an object")
    kind = item.get("type")
    if kind == "function_call":
        return [
            Message(
                Role.ASSISTANT,
                render_tool_call(item.get("name"), item.get("arguments")),
            )
        ]
    if kind == "function_call_output":
        output = item.get("output")
        text = output if isinstance(output, str) else render_content(output)
        return [Message(Role.TOOL, render_tool_result(item.get("call_id"), text))]
    if kind is not None and kind != "message":
        return []  # reasoning items and other bookkeeping carry no conversation text
    role = role_for(item.get("role"), _ROLES)
    return [Message(role, render_content(item.get("content")))]
