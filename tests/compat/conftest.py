"""Fixtures for compatibility tests that drive the endpoint with real provider SDKs."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator

import pytest

from llm_loopback.contracts import LLMRequest, Role, kernel_env_remove, loopback_proxy_env
from llm_loopback.endpoint import LoopbackServer

REPLY = "Paris is the capital of France."
WRONG_KEY = "not-the-run-token"


class Recorder:
    """A fake responder that records every request it receives."""

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []
        self.behavior: Callable[[LLMRequest], str] = lambda _request: REPLY

    def __call__(self, request: LLMRequest, /) -> str:
        self.requests.append(request)
        return self.behavior(request)

    def only(self) -> LLMRequest:
        """Return the single recorded request."""
        assert len(self.requests) == 1, self.requests
        return self.requests[0]


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
def server(recorder: Recorder) -> Iterator[LoopbackServer]:
    with LoopbackServer(recorder) as running:
        yield running


@pytest.fixture
def kernel_env(server: LoopbackServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Configure the process environment exactly like a notebook kernel's."""
    for name in kernel_env_remove(os.environ):
        monkeypatch.delenv(name, raising=False)
    env = {**loopback_proxy_env(os.environ), **server.kernel_env()}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return env


@pytest.fixture
def wrong_key(kernel_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the kernel environment but replace every API key with a wrong one."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, WRONG_KEY)


def assert_roles(request: LLMRequest, roles: list[Role]) -> None:
    """Assert the normalized conversation has exactly these roles, in order."""
    assert [message.role for message in request.messages] == roles
