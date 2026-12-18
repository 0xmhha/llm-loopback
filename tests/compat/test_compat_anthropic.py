"""The official `anthropic` SDK against the endpoint, configured only by environment."""

from __future__ import annotations

import anthropic
import pytest

from llm_loopback.contracts import Provider, RelayError, Role

from .conftest import REPLY, Recorder, assert_roles

pytestmark = pytest.mark.compat

MODEL = "claude-compat"


def test_messages(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = anthropic.Anthropic(max_retries=0, timeout=10)
    message = client.messages.create(
        model=MODEL,
        max_tokens=64,
        system="Answer in one sentence.",
        messages=[{"role": "user", "content": "Capital of France?"}],
        stop_sequences=["END"],
    )
    assert message.content[0].type == "text"
    assert message.content[0].text == REPLY
    assert message.stop_reason == "end_turn"
    assert message.usage.output_tokens > 0
    seen = recorder.only()
    assert seen.provider is Provider.ANTHROPIC
    assert seen.model == MODEL
    assert_roles(seen, [Role.SYSTEM, Role.USER])
    assert seen.system_prompt == "Answer in one sentence."
    assert seen.stream is False
    assert seen.params["max_tokens"] == 64
    assert seen.params["stop_sequences"] == ["END"]


def test_messages_stream(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = anthropic.Anthropic(max_retries=0, timeout=10)
    with client.messages.stream(
        model=MODEL,
        max_tokens=64,
        messages=[{"role": "user", "content": "Capital of France?"}],
    ) as stream:
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
    assert text == REPLY
    assert final.content[0].type == "text"
    assert final.content[0].text == REPLY
    assert final.stop_reason == "end_turn"
    seen = recorder.only()
    assert seen.stream is True
    assert_roles(seen, [Role.USER])


def test_wrong_key_raises_authentication_error(wrong_key: None, recorder: Recorder) -> None:
    client = anthropic.Anthropic(max_retries=0, timeout=10)
    with pytest.raises(anthropic.AuthenticationError):
        client.messages.create(
            model=MODEL, max_tokens=8, messages=[{"role": "user", "content": "hi"}]
        )
    assert recorder.requests == []


def test_responder_failure_raises_server_error(
    kernel_env: dict[str, str], recorder: Recorder
) -> None:
    def fail(_request: object) -> str:
        raise RelayError("backend unavailable")

    recorder.behavior = fail
    client = anthropic.Anthropic(max_retries=0, timeout=10)
    with pytest.raises(anthropic.InternalServerError, match="backend unavailable"):
        client.messages.create(
            model=MODEL, max_tokens=8, messages=[{"role": "user", "content": "hi"}]
        )
