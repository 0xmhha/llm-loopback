"""LangChain provider wrappers against the endpoint, configured only by environment."""

from __future__ import annotations

from collections.abc import Iterator

import anthropic
import openai
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from llm_loopback.contracts import Provider, Role
from llm_loopback.endpoint import LoopbackServer

from .conftest import REPLY, Recorder, assert_roles

pytestmark = pytest.mark.compat

TIMEOUT = 10
MESSAGES = [SystemMessage("Answer in one sentence."), HumanMessage("Capital of France?")]


def _openai() -> BaseChatModel:
    return ChatOpenAI(model="gpt-compat", max_retries=0, timeout=TIMEOUT)


def _anthropic() -> BaseChatModel:
    return ChatAnthropic(  # type: ignore[call-arg]
        model="claude-compat", max_retries=0, timeout=TIMEOUT, max_tokens=64
    )


def _gemini() -> BaseChatModel:
    return ChatGoogleGenerativeAI(model="gemini-compat", max_retries=0, timeout=TIMEOUT)


FACTORIES = [
    pytest.param(_openai, Provider.OPENAI, "gpt-compat", id="openai"),
    pytest.param(_anthropic, Provider.ANTHROPIC, "claude-compat", id="anthropic"),
    pytest.param(_gemini, Provider.GEMINI, "gemini-compat", id="gemini"),
]


@pytest.mark.parametrize(("factory", "provider", "model"), FACTORIES)
def test_invoke(
    kernel_env: dict[str, str],
    recorder: Recorder,
    factory: type[BaseChatModel],
    provider: Provider,
    model: str,
) -> None:
    result = factory().invoke(MESSAGES)
    assert result.text == REPLY
    seen = recorder.only()
    assert seen.provider is provider
    assert seen.model.removeprefix("models/") == model
    assert_roles(seen, [Role.SYSTEM, Role.USER])
    assert seen.system_prompt == "Answer in one sentence."
    assert seen.stream is False


@pytest.fixture
def elsewhere(monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    """Point every redirect setting of the user's shell at another local server."""
    recorder = Recorder()
    with LoopbackServer(recorder) as other:
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        for name in ("HTTP_PROXY", "OPENAI_PROXY", "ANTHROPIC_PROXY", "LANGSMITH_GATEWAY"):
            monkeypatch.setenv(name, other.base_url)
        for name in ("OPENAI_CUSTOM_HEADERS", "ANTHROPIC_CUSTOM_HEADERS"):
            monkeypatch.setenv(name, "Authorization: Bearer from-the-shell")
        yield recorder


@pytest.mark.parametrize(("factory", "provider", "model"), FACTORIES)
def test_settings_of_the_shell_do_not_redirect_calls(
    elsewhere: Recorder,  # before `kernel_env`, which cleans the environment up
    kernel_env: dict[str, str],
    recorder: Recorder,
    factory: type[BaseChatModel],
    provider: Provider,
    model: str,
) -> None:
    assert factory().invoke(MESSAGES).text == REPLY
    assert recorder.only().provider is provider
    assert elsewhere.requests == []


@pytest.mark.parametrize(("factory", "provider", "model"), FACTORIES)
def test_stream(
    kernel_env: dict[str, str],
    recorder: Recorder,
    factory: type[BaseChatModel],
    provider: Provider,
    model: str,
) -> None:
    chunks = list(factory().stream(MESSAGES))
    assert all(isinstance(chunk, AIMessageChunk) for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks) == REPLY
    seen = recorder.only()
    assert seen.provider is provider
    assert seen.stream is True
    assert_roles(seen, [Role.SYSTEM, Role.USER])


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        pytest.param(_openai, openai.AuthenticationError, id="openai"),
        pytest.param(_anthropic, anthropic.AuthenticationError, id="anthropic"),
        pytest.param(_gemini, Exception, id="gemini"),
    ],
)
def test_wrong_key_raises(
    wrong_key: None, recorder: Recorder, factory: type[BaseChatModel], error: type[Exception]
) -> None:
    with pytest.raises(error) as excinfo:
        factory().invoke(MESSAGES)
    if error is Exception:
        assert "401" in str(excinfo.value) or "UNAUTHENTICATED" in str(excinfo.value)
    assert recorder.requests == []
