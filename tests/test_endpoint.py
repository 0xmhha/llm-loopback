"""Unit tests for the loopback endpoint, driven with the standard library only."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from llm_loopback.contracts import JSONValue, LLMRequest, Provider, RelayError, Role
from llm_loopback.endpoint import LoopbackServer
from llm_loopback.endpoint import server as server_module

TIMEOUT = 10.0
REPLY = "Hello from the loopback"


class Recorder:
    """A fake responder that records requests and answers with a configurable behavior."""

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []
        self.behavior: Callable[[LLMRequest], str] = lambda _request: REPLY

    def __call__(self, request: LLMRequest, /) -> str:
        self.requests.append(request)
        return self.behavior(request)


@dataclass
class Reply:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
def server(recorder: Recorder) -> Iterator[LoopbackServer]:
    with LoopbackServer(recorder) as running:
        yield running


def request(
    server: LoopbackServer,
    method: str,
    path: str,
    body: object = None,
    *,
    headers: dict[str, str] | None = None,
    auth: bool = True,
    connection: http.client.HTTPConnection | None = None,
) -> Reply:
    conn = connection or http.client.HTTPConnection("127.0.0.1", server.port, timeout=TIMEOUT)
    all_headers = dict(headers or {})
    if auth:
        all_headers.setdefault("Authorization", f"Bearer {server.token}")
    payload: bytes | None
    if isinstance(body, bytes) or body is None:
        payload = body
    else:
        payload = json.dumps(body).encode()
        all_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=payload, headers=all_headers)
        response = conn.getresponse()
        data = response.read()
        return Reply(response.status, {k.lower(): v for k, v in response.getheaders()}, data)
    finally:
        if connection is None:
            conn.close()


CHAT_BODY: dict[str, JSONValue] = {
    "model": "gpt-test",
    "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ],
}
ANTHROPIC_BODY: dict[str, JSONValue] = {
    "model": "claude-test",
    "max_tokens": 16,
    "system": "Be brief.",
    "messages": [{"role": "user", "content": "Hi"}],
}
GEMINI_BODY: dict[str, JSONValue] = {
    "systemInstruction": {"parts": [{"text": "Be brief."}]},
    "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
}
GEMINI_PATH = "/v1beta/models/gemini-test:generateContent"


# --- lifecycle ---------------------------------------------------------------------------


def test_lifecycle_properties_and_idempotent_close(recorder: Recorder) -> None:
    srv = LoopbackServer(recorder)
    with pytest.raises(RuntimeError):
        _ = srv.port
    srv.start()
    assert srv.port > 0
    assert srv.base_url == f"http://127.0.0.1:{srv.port}"
    assert len(srv.token) >= 32
    with pytest.raises(RuntimeError):
        srv.start()
    srv.close()
    srv.close()
    with pytest.raises(RuntimeError):
        srv.start()


def test_tokens_are_random_and_overridable(recorder: Recorder) -> None:
    assert LoopbackServer(recorder).token != LoopbackServer(recorder).token
    fixed = "fixed-value"
    assert LoopbackServer(recorder, token=fixed).token == fixed


@pytest.mark.parametrize(
    "kwargs",
    [{"token": ""}, {"max_body_bytes": 0}, {"port": -1}, {"port": 70000}],
)
def test_constructor_validates(recorder: Recorder, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        LoopbackServer(recorder, **kwargs)


def test_kernel_env(server: LoopbackServer) -> None:
    base = server.base_url
    assert server.kernel_env() == {
        "OPENAI_BASE_URL": f"{base}/v1",
        "OPENAI_API_BASE": f"{base}/v1",
        "ANTHROPIC_BASE_URL": base,
        "ANTHROPIC_API_URL": base,
        "GOOGLE_GEMINI_BASE_URL": base,
        "OPENAI_API_KEY": server.token,
        "ANTHROPIC_API_KEY": server.token,
        "GOOGLE_API_KEY": server.token,
    }


def test_closed_server_refuses_connections(recorder: Recorder) -> None:
    srv = LoopbackServer(recorder)
    srv.start()
    port = srv.port
    srv.close()
    with pytest.raises(OSError):
        http.client.HTTPConnection("127.0.0.1", port, timeout=2).request("GET", "/v1/models")


def _handler_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if "process_request_thread" in t.name]


def test_close_ends_idle_keep_alive_connections(recorder: Recorder) -> None:
    before = set(_handler_threads())
    srv = LoopbackServer(recorder)
    srv.start()
    connection = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    try:
        connection.request("GET", "/v1/models", headers={"Authorization": f"Bearer {srv.token}"})
        response = connection.getresponse()
        response.read()
        assert response.status == 200
        # The client keeps the connection open, so its handler waits for the next request.
        srv.close()
        for thread in set(_handler_threads()) - before:
            thread.join(timeout=2)
            assert not thread.is_alive()
    finally:
        connection.close()


# --- auth --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", CHAT_BODY),
        ("/v1/messages", ANTHROPIC_BODY),
        (GEMINI_PATH, GEMINI_BODY),
    ],
)
@pytest.mark.parametrize("how", ["bearer", "x-api-key", "x-goog-api-key", "query"])
def test_all_four_token_forms_authenticate(
    server: LoopbackServer, path: str, body: JSONValue, how: str
) -> None:
    headers: dict[str, str] = {}
    if how == "bearer":
        headers["Authorization"] = f"Bearer {server.token}"
    elif how == "query":
        path = f"{path}?key={server.token}"
    else:
        headers[how] = server.token
    reply = request(server, "POST", path, body, headers=headers, auth=False)
    assert reply.status == 200, reply.body


@pytest.mark.parametrize(
    ("path", "body", "shape"),
    [
        ("/v1/chat/completions", CHAT_BODY, "openai"),
        ("/v1/responses", {"model": "m", "input": "x"}, "openai"),
        ("/v1/messages", ANTHROPIC_BODY, "anthropic"),
        (GEMINI_PATH, GEMINI_BODY, "gemini"),
        ("/v1/models", None, "openai"),
    ],
)
@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic abc"])
def test_bad_token_is_401_in_provider_shape(
    server: LoopbackServer,
    recorder: Recorder,
    path: str,
    body: JSONValue,
    shape: str,
    header: str | None,
) -> None:
    headers = {"Authorization": header} if header else {}
    method = "GET" if body is None else "POST"
    reply = request(server, method, path, body, headers=headers, auth=False)
    assert reply.status == 401
    payload = reply.json()
    if shape == "openai":
        assert payload["error"]["code"] == "invalid_api_key"
    elif shape == "anthropic":
        assert payload["type"] == "error"
        assert payload["error"]["type"] == "authentication_error"
    else:
        assert payload["error"]["code"] == 401
        assert payload["error"]["status"] == "UNAUTHENTICATED"
    assert recorder.requests == []
    assert server.token not in reply.body.decode()


def test_wrong_key_with_same_prefix_is_rejected(server: LoopbackServer) -> None:
    headers = {"x-api-key": server.token[:-1]}
    assert request(server, "GET", "/v1/models", headers=headers, auth=False).status == 401


# --- OpenAI chat completions -------------------------------------------------------------


def test_chat_completion_reply_shape_and_normalization(
    server: LoopbackServer, recorder: Recorder
) -> None:
    body = {
        **CHAT_BODY,
        "temperature": 0.2,
        "max_tokens": 5,
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "response_format": {"type": "json_object"},
    }
    reply = request(server, "POST", "/v1/chat/completions", body)
    assert reply.status == 200
    assert reply.headers["content-type"] == "application/json"
    payload = reply.json()
    assert payload["object"] == "chat.completion"
    assert payload["model"] == "gpt-test"
    assert len(payload["choices"]) == 1
    choice = payload["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": REPLY, "refusal": None}
    assert choice["finish_reason"] == "stop"
    assert payload["usage"]["completion_tokens"] == -(-len(REPLY) // 4)
    assert "tool_calls" not in choice["message"]
    (seen,) = recorder.requests
    assert seen.provider is Provider.OPENAI
    assert seen.model == "gpt-test"
    assert [m.role for m in seen.messages] == [Role.SYSTEM, Role.USER]
    assert seen.system_prompt == "Be brief."
    assert seen.stream is False
    assert seen.params == {"temperature": 0.2, "max_tokens": 5}
    assert seen.tools == body["tools"]
    assert seen.response_format == {"type": "json_object"}


def test_chat_history_rendering(server: LoopbackServer, recorder: Recorder) -> None:
    body = {
        "model": "m",
        "messages": [
            {"role": "developer", "content": "dev rules"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look "},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                    {"type": "file", "file": {"file_id": "f"}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "42"},
        ],
    }
    assert request(server, "POST", "/v1/chat/completions", body).status == 200
    (seen,) = recorder.requests
    assert [m.role for m in seen.messages] == [Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.TOOL]
    assert seen.messages[1].content == "look [image omitted][file omitted]"
    assert seen.messages[2].content == "[tool call] f({})"
    assert seen.messages[3].content == "[tool result c1] 42"


def test_chat_stream_framing(server: LoopbackServer, recorder: Recorder) -> None:
    body = {**CHAT_BODY, "stream": True, "stream_options": {"include_usage": True}}
    reply = request(server, "POST", "/v1/chat/completions", body)
    assert reply.status == 200
    assert reply.headers["content-type"] == "text/event-stream"
    frames = reply.body.decode().split("\n\n")
    assert frames[-2] == "data: [DONE]"
    assert frames[-1] == ""
    chunks = [json.loads(f[len("data: ") :]) for f in frames[:-2]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    contents = [c["choices"][0]["delta"].get("content") for c in chunks if c["choices"]]
    assert "".join(c for c in contents if c) == REPLY
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["total_tokens"] > 0
    assert recorder.requests[0].stream is True


# --- OpenAI responses --------------------------------------------------------------------


def test_responses_reply_and_normalization(server: LoopbackServer, recorder: Recorder) -> None:
    body = {
        "model": "gpt-test",
        "instructions": "Be brief.",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "42"},
        ],
        "text": {"format": {"type": "json_object"}},
        "max_output_tokens": 9,
    }
    reply = request(server, "POST", "/v1/responses", body)
    assert reply.status == 200
    payload = reply.json()
    assert payload["object"] == "response"
    assert payload["status"] == "completed"
    assert payload["output"][0]["content"][0]["text"] == REPLY
    (seen,) = recorder.requests
    assert [m.role for m in seen.messages] == [Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.TOOL]
    assert seen.params == {"max_output_tokens": 9}
    assert seen.response_format == {"type": "json_object"}


def test_responses_string_input_and_stream_events(
    server: LoopbackServer, recorder: Recorder
) -> None:
    reply = request(server, "POST", "/v1/responses", {"model": "m", "input": "Hi", "stream": True})
    assert reply.status == 200
    events = [
        (block.splitlines()[0][len("event: ") :], json.loads(block.splitlines()[1][6:]))
        for block in reply.body.decode().strip().split("\n\n")
    ]
    names = [name for name, _ in events]
    assert names[0] == "response.created"
    assert names[-1] == "response.completed"
    assert "response.output_text.delta" in names
    assert [data["type"] for _, data in events] == names
    assert [data["sequence_number"] for _, data in events] == list(range(len(events)))
    delta = next(data for name, data in events if name == "response.output_text.delta")
    assert delta["delta"] == REPLY
    assert recorder.requests[0].messages[0].content == "Hi"


def test_models_list_is_empty(server: LoopbackServer) -> None:
    reply = request(server, "GET", "/v1/models")
    assert reply.status == 200
    assert reply.json() == {"object": "list", "data": []}


# --- Anthropic ---------------------------------------------------------------------------


def test_anthropic_reply_and_normalization(server: LoopbackServer, recorder: Recorder) -> None:
    body = {
        "model": "claude-test",
        "max_tokens": 10,
        "temperature": 0.5,
        "system": [{"type": "text", "text": "Be brief."}, {"type": "text", "text": "Be kind."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "42"},
                    {"type": "image", "source": {}},
                ],
            },
        ],
        "tools": [{"name": "f"}],
    }
    reply = request(server, "POST", "/v1/messages", body)
    assert reply.status == 200
    payload = reply.json()
    assert payload["type"] == "message"
    assert payload["role"] == "assistant"
    assert payload["content"] == [{"type": "text", "text": REPLY}]
    assert payload["stop_reason"] == "end_turn"
    assert payload["model"] == "claude-test"
    (seen,) = recorder.requests
    assert seen.provider is Provider.ANTHROPIC
    assert seen.system_prompt == "Be brief.Be kind."
    assert [m.role for m in seen.messages] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.USER,
    ]
    assert seen.messages[3].content == "[tool result t1] 42"
    assert seen.messages[4].content == "[image omitted]"
    assert seen.params == {"temperature": 0.5, "max_tokens": 10}
    assert seen.tools == [{"name": "f"}]


def test_anthropic_stream_framing(server: LoopbackServer) -> None:
    reply = request(server, "POST", "/v1/messages", {**ANTHROPIC_BODY, "stream": True})
    assert reply.status == 200
    blocks = [b.splitlines() for b in reply.body.decode().strip().split("\n\n")]
    names = [lines[0][len("event: ") :] for lines in blocks]
    assert names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    data = [json.loads(lines[1][len("data: ") :]) for lines in blocks]
    assert [d["type"] for d in data] == names
    assert data[2]["delta"] == {"type": "text_delta", "text": REPLY}
    assert data[4]["delta"]["stop_reason"] == "end_turn"


# --- Gemini ------------------------------------------------------------------------------


def test_gemini_reply_and_normalization(server: LoopbackServer, recorder: Recorder) -> None:
    body: dict[str, Any] = {
        **GEMINI_BODY,
        "contents": [
            {"role": "user", "parts": [{"text": "Hi"}, {"inlineData": {"mimeType": "image/png"}}]},
            {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {"a": 1}}}]},
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "f", "response": {"r": 2}}}],
            },
        ],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 7,
            "responseMimeType": "application/json",
            "responseSchema": {"type": "OBJECT"},
        },
        "tools": [{"functionDeclarations": []}],
    }
    reply = request(server, "POST", GEMINI_PATH, body)
    assert reply.status == 200
    payload = reply.json()
    assert len(payload["candidates"]) == 1
    candidate = payload["candidates"][0]
    assert candidate["content"] == {"role": "model", "parts": [{"text": REPLY}]}
    assert candidate["finishReason"] == "STOP"
    assert payload["usageMetadata"]["candidatesTokenCount"] == -(-len(REPLY) // 4)
    (seen,) = recorder.requests
    assert seen.provider is Provider.GEMINI
    assert seen.model == "gemini-test"
    assert seen.system_prompt == "Be brief."
    assert [m.role for m in seen.messages] == [Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.TOOL]
    assert seen.messages[1].content == "Hi\n[image omitted]"
    assert seen.messages[2].content == '[tool call] f({"a": 1})'
    assert seen.messages[3].content == '[tool result f] {"r": 2}'
    assert seen.params == {"temperature": 0.1, "maxOutputTokens": 7}
    assert seen.response_format == {
        "responseMimeType": "application/json",
        "responseSchema": {"type": "OBJECT"},
    }


@pytest.mark.parametrize("prefix", ["v1beta", "v1"])
def test_gemini_accepts_both_version_prefixes(server: LoopbackServer, prefix: str) -> None:
    path = f"/{prefix}/models/gemini-test:generateContent"
    assert request(server, "POST", path, GEMINI_BODY).status == 200


def test_gemini_stream_sse(server: LoopbackServer, recorder: Recorder) -> None:
    path = "/v1beta/models/gemini-test:streamGenerateContent?alt=sse"
    reply = request(server, "POST", path, GEMINI_BODY)
    assert reply.status == 200
    assert reply.headers["content-type"] == "text/event-stream"
    frames = [f for f in reply.body.decode().split("\n\n") if f]
    assert len(frames) == 1
    chunk = json.loads(frames[0][len("data: ") :])
    assert chunk["candidates"][0]["content"]["parts"][0]["text"] == REPLY
    assert recorder.requests[0].stream is True


def test_gemini_stream_without_alt_is_json_array(server: LoopbackServer) -> None:
    reply = request(server, "POST", "/v1beta/models/gemini-test:streamGenerateContent", GEMINI_BODY)
    assert reply.status == 200
    assert reply.headers["content-type"] == "application/json"
    payload = reply.json()
    assert isinstance(payload, list)
    assert payload[0]["candidates"][0]["finishReason"] == "STOP"


# --- errors ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "shape"),
    [
        ("/v1/chat/completions", "openai"),
        ("/v1/messages", "anthropic"),
        (GEMINI_PATH, "gemini"),
    ],
)
@pytest.mark.parametrize("raw", [b"{not json", b"[1, 2]", b'{"a": NaN}', b"\xff\xfe"])
def test_malformed_json_is_400(server: LoopbackServer, path: str, shape: str, raw: bytes) -> None:
    reply = request(server, "POST", path, raw)
    assert reply.status == 400
    assert_error_shape(reply.json(), shape, 400)


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"messages": []}),
        ("/v1/chat/completions", {"model": "m"}),
        ("/v1/responses", {"model": "m"}),
        ("/v1/messages", {"model": "m"}),
        (GEMINI_PATH, {}),
    ],
)
def test_missing_required_fields_is_400(server: LoopbackServer, path: str, body: JSONValue) -> None:
    assert request(server, "POST", path, body).status == 400


def assert_error_shape(payload: Any, shape: str, status: int) -> None:
    if shape == "openai":
        assert set(payload) == {"error"}
        assert {"message", "type"} <= set(payload["error"])
    elif shape == "anthropic":
        assert payload["type"] == "error"
        assert {"type", "message"} <= set(payload["error"])
    else:
        assert payload["error"]["code"] == status
        assert payload["error"]["message"]
        assert payload["error"]["status"]


@pytest.mark.parametrize(
    ("path", "shape"),
    [
        ("/v1/chat/completions", "openai"),
        ("/v1/messages", "anthropic"),
        (GEMINI_PATH, "gemini"),
    ],
)
def test_oversized_body_is_413_and_connection_closes(
    recorder: Recorder, path: str, shape: str
) -> None:
    with LoopbackServer(recorder, max_body_bytes=64) as srv:
        reply = request(srv, "POST", path, {"pad": "x" * 500})
    assert reply.status == 413
    assert reply.headers.get("connection") == "close"
    assert_error_shape(reply.json(), shape, 413)
    assert recorder.requests == []


def test_oversized_chunked_body_is_413(recorder: Recorder) -> None:
    with LoopbackServer(recorder, max_body_bytes=64) as srv:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=TIMEOUT)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Authorization", f"Bearer {srv.token}")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        chunk = b"x" * 100
        conn.send(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n0\r\n\r\n")
        response = conn.getresponse()
        assert response.status == 413
        conn.close()


@pytest.mark.parametrize("size", ["-1", "+5", "0x5", "1_0", "", "zz"])
def test_malformed_chunk_size_is_400(recorder: Recorder, size: str) -> None:
    with LoopbackServer(recorder, max_body_bytes=64) as srv:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=TIMEOUT)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Authorization", f"Bearer {srv.token}")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        conn.send(f"{size}\r\n".encode() + b"x" * 200)
        assert conn.getresponse().status == 400
        conn.close()
    assert recorder.requests == []


def test_chunked_request_body_is_accepted(server: LoopbackServer) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=TIMEOUT)
    payload = json.dumps(CHAT_BODY).encode()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=iter([payload[:10], payload[10:]]),
        headers={"Authorization": f"Bearer {server.token}"},
        encode_chunked=True,
    )
    assert conn.getresponse().status == 200
    conn.close()


@pytest.mark.parametrize(
    ("method", "path", "shape"),
    [
        ("POST", "/v1/unknown", "openai"),
        ("GET", "/nope", "openai"),
        ("POST", "/v1beta/models/x:embedContent", "gemini"),
        ("POST", "/v1/messages/batches", "anthropic"),
    ],
)
def test_unknown_path_is_404_naming_the_path(
    server: LoopbackServer, method: str, path: str, shape: str
) -> None:
    reply = request(server, method, path, {} if method == "POST" else None)
    assert reply.status == 404
    assert_error_shape(reply.json(), shape, 404)
    assert path in reply.body.decode()


def test_wrong_method_is_405(server: LoopbackServer) -> None:
    reply = request(server, "GET", "/v1/chat/completions")
    assert reply.status == 405
    assert reply.headers["allow"] == "POST"


@pytest.mark.parametrize(
    ("path", "body", "shape"),
    [
        ("/v1/chat/completions", CHAT_BODY, "openai"),
        ("/v1/messages", ANTHROPIC_BODY, "anthropic"),
        (GEMINI_PATH, GEMINI_BODY, "gemini"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_relay_error_is_502_and_other_errors_are_500(
    server: LoopbackServer,
    recorder: Recorder,
    path: str,
    body: dict[str, JSONValue],
    shape: str,
    stream: bool,
) -> None:
    if stream and shape == "gemini":
        path = path.replace(":generateContent", ":streamGenerateContent?alt=sse")
    send = {**body, "stream": True} if stream and shape != "gemini" else body

    def relay_fail(_request: LLMRequest) -> str:
        raise RelayError("backend exploded")

    def other_fail(_request: LLMRequest) -> str:
        raise RuntimeError(f"secret {server.token}")

    recorder.behavior = relay_fail
    reply = request(server, "POST", path, send)
    assert reply.status == 502
    assert_error_shape(reply.json(), shape, 502)
    assert "backend exploded" in reply.body.decode()

    recorder.behavior = other_fail
    reply = request(server, "POST", path, send)
    assert reply.status == 500
    assert_error_shape(reply.json(), shape, 500)
    assert server.token not in reply.body.decode()
    assert "secret" not in reply.body.decode()


def test_token_in_path_is_never_echoed(server: LoopbackServer) -> None:
    reply = request(server, "GET", f"/{server.token}/x")
    assert reply.status == 404
    assert server.token not in reply.body.decode()


# --- keep-alive, streaming under load, logging --------------------------------------------


def test_json_replies_keep_the_connection_alive(server: LoopbackServer) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=TIMEOUT)
    try:
        for _ in range(3):
            reply = request(server, "POST", "/v1/chat/completions", CHAT_BODY, connection=conn)
            assert reply.status == 200
            assert reply.headers["content-length"] == str(len(reply.body))
            assert reply.headers.get("connection", "keep-alive").lower() != "close"
    finally:
        conn.close()


def test_keep_alive_survives_a_400_with_a_read_body(server: LoopbackServer) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=TIMEOUT)
    try:
        assert (
            request(server, "POST", "/v1/chat/completions", {"x": 1}, connection=conn).status == 400
        )
        assert (
            request(server, "POST", "/v1/chat/completions", CHAT_BODY, connection=conn).status
            == 200
        )
    finally:
        conn.close()


def test_sse_sends_keepalive_comments_while_waiting(
    server: LoopbackServer, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_module, "KEEPALIVE_SECONDS", 0.05)
    release = threading.Event()

    def slow(_request: LLMRequest) -> str:
        assert release.wait(TIMEOUT)
        return REPLY

    recorder.behavior = slow
    threading.Timer(0.4, release.set).start()
    reply = request(server, "POST", "/v1/chat/completions", {**CHAT_BODY, "stream": True})
    assert reply.status == 200
    text = reply.body.decode()
    assert text.startswith(": keep-alive\n\n")
    assert text.count(": keep-alive") >= 2
    assert text.endswith("data: [DONE]\n\n")


def test_sse_error_after_keepalive_is_an_error_frame(
    server: LoopbackServer, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_module, "KEEPALIVE_SECONDS", 0.05)

    def slow_fail(_request: LLMRequest) -> str:
        threading.Event().wait(0.3)
        raise RelayError("late failure")

    recorder.behavior = slow_fail
    reply = request(server, "POST", "/v1/messages", {**ANTHROPIC_BODY, "stream": True})
    assert reply.status == 200
    text = reply.body.decode()
    assert "event: error" in text
    assert "late failure" in text


def test_parallel_requests_are_served_concurrently(
    server: LoopbackServer, recorder: Recorder
) -> None:
    barrier = threading.Barrier(3, timeout=TIMEOUT)

    def meet(_request: LLMRequest) -> str:
        barrier.wait()
        return REPLY

    recorder.behavior = meet
    statuses: list[int] = []

    def call() -> None:
        statuses.append(request(server, "POST", "/v1/chat/completions", CHAT_BODY).status)

    threads = [threading.Thread(target=call) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
    assert statuses == [200, 200, 200]


def test_no_request_content_or_token_is_logged(
    server: LoopbackServer, recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    secret_prompt = "very-secret-prompt-text"  # noqa: S105 - a marker, not a credential
    body = {**CHAT_BODY, "messages": [{"role": "user", "content": secret_prompt}]}
    request(server, "POST", "/v1/chat/completions", body)
    recorder.behavior = lambda _r: (_ for _ in ()).throw(RuntimeError(secret_prompt))
    request(server, "POST", "/v1/chat/completions", body)
    request(server, "GET", f"/v1/models?key={server.token}")
    logged = caplog.text
    assert secret_prompt not in logged
    assert server.token not in logged


# --- fixes after verification ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/responses", {"model": "m", "input": "Hi", "stream": True}),
        (
            "/v1beta/models/g:streamGenerateContent?alt=sse",
            GEMINI_BODY,
        ),
    ],
)
def test_late_formats_send_nothing_early(
    server: LoopbackServer,
    recorder: Recorder,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    body: JSONValue,
) -> None:
    """Responses and Gemini never send keep-alives; failures are plain HTTP errors."""
    monkeypatch.setattr(server_module, "KEEPALIVE_SECONDS", 0.05)

    def slow_ok(_request: LLMRequest) -> str:
        threading.Event().wait(0.3)
        return REPLY

    recorder.behavior = slow_ok
    reply = request(server, "POST", path, body)
    assert reply.status == 200
    assert b"keep-alive" not in reply.body

    def slow_fail(_request: LLMRequest) -> str:
        threading.Event().wait(0.3)
        raise RelayError("late failure")

    recorder.behavior = slow_fail
    reply = request(server, "POST", path, body)
    assert reply.status == 502
    assert reply.headers["content-type"] == "application/json"
    assert "late failure" in reply.body.decode()


def test_n_greater_than_one_returns_identical_choices(
    server: LoopbackServer, recorder: Recorder
) -> None:
    reply = request(server, "POST", "/v1/chat/completions", {**CHAT_BODY, "n": 3})
    choices = reply.json()["choices"]
    assert [c["index"] for c in choices] == [0, 1, 2]
    assert {c["message"]["content"] for c in choices} == {REPLY}
    assert len(recorder.requests) == 1
    streamed = request(
        server, "POST", "/v1/chat/completions", {**CHAT_BODY, "n": 2, "stream": True}
    )
    first = json.loads(streamed.body.decode().split("\n\n")[0][len("data: ") :])
    assert [c["index"] for c in first["choices"]] == [0, 1]


def test_n_is_capped(server: LoopbackServer) -> None:
    reply = request(server, "POST", "/v1/chat/completions", {**CHAT_BODY, "n": 10_000})
    assert len(reply.json()["choices"]) == 16


@pytest.mark.parametrize(
    ("path", "shape"),
    [
        ("/v1/chat/completions", "openai"),
        ("/v1/messages", "anthropic"),
        (GEMINI_PATH, "gemini"),
    ],
)
def test_stalled_body_is_408(
    server: LoopbackServer, monkeypatch: pytest.MonkeyPatch, path: str, shape: str
) -> None:
    monkeypatch.setattr(server_module, "BODY_READ_TIMEOUT_SECONDS", 0.3)
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=TIMEOUT)
    conn.putrequest("POST", path)
    conn.putheader("Authorization", f"Bearer {server.token}")
    conn.putheader("Content-Length", "500")
    conn.endheaders()
    conn.send(b'{"model": ')
    response = conn.getresponse()
    payload = json.loads(response.read())
    conn.close()
    assert response.status == 408
    assert_error_shape(payload, shape, 408)


@pytest.mark.parametrize(
    ("path", "shape"),
    [
        ("/v1/chat/completions", "openai"),
        ("/v1/messages", "anthropic"),
        (GEMINI_PATH, "gemini"),
    ],
)
def test_too_many_headers_is_a_provider_shaped_431(
    server: LoopbackServer, path: str, shape: str
) -> None:
    headers = {f"X-Extra-{i}": "v" for i in range(150)}
    reply = request(server, "POST", path, CHAT_BODY, headers=headers)
    assert reply.status == 431
    assert reply.headers["content-type"] == "application/json"
    assert_error_shape(reply.json(), shape, 431)


def test_oversized_request_line_is_json(server: LoopbackServer) -> None:
    reply = request(server, "GET", "/v1/models?" + "a" * 70000)
    assert reply.status == 414
    assert reply.headers["content-type"] == "application/json"
    assert "error" in reply.json()
