"""Streaming through real SDKs when the responder is slower than the keep-alive interval."""

from __future__ import annotations

import threading
from collections.abc import Callable

import anthropic
import openai
import pytest
from google import genai
from google.genai import errors, types
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from llm_loopback.contracts import LLMRequest, RelayError
from llm_loopback.endpoint import server as server_module

from .conftest import REPLY, Recorder
from .test_compat_langchain import _anthropic, _gemini, _openai

pytestmark = pytest.mark.compat

MODEL = "slow-compat"
DELAY = 0.4
KEEPALIVE = 0.05
FAILURE = "backend boom"
CHAT = [{"role": "user", "content": "hi"}]


@pytest.fixture
def slow_ok(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> Recorder:
    """A responder that outlasts the keep-alive interval and then answers."""
    monkeypatch.setattr(server_module, "KEEPALIVE_SECONDS", KEEPALIVE)

    def respond(_request: LLMRequest) -> str:
        threading.Event().wait(DELAY)
        return REPLY

    recorder.behavior = respond
    return recorder


@pytest.fixture
def slow_fail(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> Recorder:
    """A responder that outlasts the keep-alive interval and then fails."""
    monkeypatch.setattr(server_module, "KEEPALIVE_SECONDS", KEEPALIVE)

    def respond(_request: LLMRequest) -> str:
        threading.Event().wait(DELAY)
        raise RelayError(FAILURE)

    recorder.behavior = respond
    return recorder


def _oa() -> openai.OpenAI:
    return openai.OpenAI(max_retries=0, timeout=10)


def _an() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=0, timeout=10)


def _ge() -> genai.Client:
    return genai.Client(
        http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
    )


def _openai_chat() -> str:
    messages: list[openai.types.chat.ChatCompletionMessageParam] = [
        {"role": "user", "content": "hi"}
    ]
    stream = _oa().chat.completions.create(model=MODEL, messages=messages, stream=True)
    return "".join(c.choices[0].delta.content or "" for c in stream if c.choices)


def _openai_responses_create() -> str:
    stream = _oa().responses.create(model=MODEL, input="hi", stream=True)
    return "".join(e.delta for e in stream if e.type == "response.output_text.delta")


def _openai_responses_helper() -> str:
    with _oa().responses.stream(model=MODEL, input="hi") as stream:
        return "".join(e.delta for e in stream if e.type == "response.output_text.delta")


def _anthropic_create() -> str:
    stream = _an().messages.create(model=MODEL, max_tokens=8, messages=CHAT, stream=True)  # type: ignore[arg-type]
    pieces: list[str] = []
    for event in stream:
        if isinstance(event, anthropic.types.RawContentBlockDeltaEvent) and isinstance(
            event.delta, anthropic.types.TextDelta
        ):
            pieces.append(event.delta.text)
    return "".join(pieces)


def _anthropic_helper() -> str:
    with _an().messages.stream(model=MODEL, max_tokens=8, messages=CHAT) as stream:  # type: ignore[arg-type]
        return "".join(stream.text_stream)


def _gemini_stream() -> str:
    client = _ge()  # keep a reference: a collected client closes its HTTP session
    chunks = client.models.generate_content_stream(model=MODEL, contents="hi")
    return "".join(c.text or "" for c in chunks)


def _langchain(factory: Callable[[], BaseChatModel]) -> Callable[[], str]:
    def run() -> str:
        return "".join(c.text for c in factory().stream([HumanMessage("hi")]))

    return run


CASES = [
    pytest.param(_openai_chat, openai.APIError, id="openai-chat"),
    pytest.param(
        _openai_responses_create, openai.InternalServerError, id="openai-responses-create"
    ),
    pytest.param(
        _openai_responses_helper, openai.InternalServerError, id="openai-responses-helper"
    ),
    pytest.param(_anthropic_create, anthropic.APIStatusError, id="anthropic-create"),
    pytest.param(_anthropic_helper, anthropic.APIStatusError, id="anthropic-helper"),
    pytest.param(_gemini_stream, errors.ServerError, id="gemini"),
    pytest.param(_langchain(_openai), Exception, id="langchain-openai"),
    pytest.param(_langchain(_anthropic), Exception, id="langchain-anthropic"),
    pytest.param(_langchain(_gemini), Exception, id="langchain-gemini"),
]


@pytest.mark.parametrize(("call", "error"), CASES)
def test_slow_responder_streams_the_text(
    kernel_env: dict[str, str], slow_ok: Recorder, call: Callable[[], str], error: type[Exception]
) -> None:
    assert call() == REPLY
    assert len(slow_ok.requests) == 1


@pytest.mark.parametrize(("call", "error"), CASES)
def test_slow_failure_raises_the_normal_exception(
    kernel_env: dict[str, str], slow_fail: Recorder, call: Callable[[], str], error: type[Exception]
) -> None:
    with pytest.raises(error, match=FAILURE):
        call()
