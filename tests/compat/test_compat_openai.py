"""The official `openai` SDK against the endpoint, configured only by environment."""

from __future__ import annotations

import openai
import pytest

from llm_loopback.contracts import Provider, Role

from .conftest import REPLY, Recorder, assert_roles

pytestmark = pytest.mark.compat

MODEL = "gpt-compat"
MESSAGES: list[openai.types.chat.ChatCompletionMessageParam] = [
    {"role": "system", "content": "Answer in one sentence."},
    {"role": "user", "content": "Capital of France?"},
]


def test_chat_completion(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = openai.OpenAI(max_retries=0, timeout=10)
    completion = client.chat.completions.create(model=MODEL, messages=MESSAGES, temperature=0.3)
    assert completion.choices[0].message.content == REPLY
    assert completion.choices[0].finish_reason == "stop"
    assert completion.model == MODEL
    assert completion.usage is not None
    assert completion.usage.completion_tokens > 0
    seen = recorder.only()
    assert seen.provider is Provider.OPENAI
    assert seen.model == MODEL
    assert_roles(seen, [Role.SYSTEM, Role.USER])
    assert seen.system_prompt == "Answer in one sentence."
    assert seen.stream is False
    assert seen.params["temperature"] == 0.3


def test_chat_completion_stream(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = openai.OpenAI(max_retries=0, timeout=10)
    stream = client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True)
    text = "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)
    assert text == REPLY
    seen = recorder.only()
    assert seen.stream is True
    assert_roles(seen, [Role.SYSTEM, Role.USER])


def test_chat_completion_stream_with_usage(kernel_env: dict[str, str]) -> None:
    client = openai.OpenAI(max_retries=0, timeout=10)
    stream = client.chat.completions.create(
        model=MODEL, messages=MESSAGES, stream=True, stream_options={"include_usage": True}
    )
    chunks = list(stream)
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.total_tokens > 0


def test_responses(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = openai.OpenAI(max_retries=0, timeout=10)
    response = client.responses.create(
        model=MODEL, instructions="Answer in one sentence.", input="Capital of France?"
    )
    assert response.output_text == REPLY
    assert response.status == "completed"
    assert response.usage is not None
    seen = recorder.only()
    assert seen.provider is Provider.OPENAI
    assert_roles(seen, [Role.SYSTEM, Role.USER])
    assert seen.system_prompt == "Answer in one sentence."
    assert seen.stream is False


def test_responses_stream(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = openai.OpenAI(max_retries=0, timeout=10)
    with client.responses.stream(model=MODEL, input="Capital of France?") as stream:
        deltas = [e.delta for e in stream if e.type == "response.output_text.delta"]
        final = stream.get_final_response()
    assert "".join(deltas) == REPLY
    assert final.output_text == REPLY
    seen = recorder.only()
    assert seen.stream is True
    assert_roles(seen, [Role.USER])


def test_models_list(kernel_env: dict[str, str]) -> None:
    client = openai.OpenAI(max_retries=0, timeout=10)
    assert list(client.models.list()) == []


def test_wrong_key_raises_authentication_error(wrong_key: None, recorder: Recorder) -> None:
    client = openai.OpenAI(max_retries=0, timeout=10)
    with pytest.raises(openai.AuthenticationError):
        client.chat.completions.create(model=MODEL, messages=MESSAGES)
    assert recorder.requests == []


def test_responder_failure_raises_server_error(
    kernel_env: dict[str, str], recorder: Recorder
) -> None:
    from llm_loopback.contracts import RelayError

    def fail(_request: object) -> str:
        raise RelayError("backend unavailable")

    recorder.behavior = fail
    client = openai.OpenAI(max_retries=0, timeout=10)
    with pytest.raises(openai.InternalServerError, match="backend unavailable"):
        client.chat.completions.create(model=MODEL, messages=MESSAGES)
