"""The official `google-genai` SDK against the endpoint, configured only by environment."""

from __future__ import annotations

import pytest
from google import genai
from google.genai import errors, types

from llm_loopback.contracts import Provider, RelayError, Role

from .conftest import REPLY, Recorder, assert_roles

pytestmark = pytest.mark.compat

MODEL = "gemini-compat"
CONFIG = types.GenerateContentConfig(
    system_instruction="Answer in one sentence.", temperature=0.2, max_output_tokens=64
)


def test_generate_content(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = genai.Client()
    response = client.models.generate_content(
        model=MODEL, contents="Capital of France?", config=CONFIG
    )
    assert response.text == REPLY
    assert response.usage_metadata is not None
    assert response.usage_metadata.total_token_count
    seen = recorder.only()
    assert seen.provider is Provider.GEMINI
    assert seen.model == MODEL
    assert_roles(seen, [Role.SYSTEM, Role.USER])
    assert seen.system_prompt == "Answer in one sentence."
    assert seen.stream is False
    assert seen.params["temperature"] == pytest.approx(0.2)
    assert seen.params["maxOutputTokens"] == 64


def test_generate_content_stream(kernel_env: dict[str, str], recorder: Recorder) -> None:
    client = genai.Client()
    chunks = list(client.models.generate_content_stream(model=MODEL, contents="Capital of France?"))
    assert "".join(chunk.text or "" for chunk in chunks) == REPLY
    seen = recorder.only()
    assert seen.stream is True
    assert_roles(seen, [Role.USER])


def test_wrong_key_raises_client_error(wrong_key: None, recorder: Recorder) -> None:
    client = genai.Client()
    with pytest.raises(errors.ClientError) as excinfo:
        client.models.generate_content(model=MODEL, contents="hi")
    assert excinfo.value.code == 401
    assert recorder.requests == []


def test_responder_failure_raises_server_error(
    kernel_env: dict[str, str], recorder: Recorder
) -> None:
    def fail(_request: object) -> str:
        raise RelayError("backend unavailable")

    recorder.behavior = fail
    client = genai.Client(
        http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
    )
    with pytest.raises(errors.ServerError, match="backend unavailable"):
        client.models.generate_content(model=MODEL, contents="hi")
