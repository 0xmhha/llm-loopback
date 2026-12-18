"""Tests for the router: backend selection, lazy construction and relay events."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from llm_loopback.backends import Router, SessionQueue
from llm_loopback.contracts import (
    Backend,
    LLMRequest,
    LLMResponder,
    Message,
    Provider,
    RelayError,
    RelayEvent,
    Role,
)

JOIN_TIMEOUT = 10.0
POLL_TIMEOUT = 5.0


def make_request(provider: Provider = Provider.OPENAI, request_id: str = "req-1") -> LLMRequest:
    return LLMRequest(
        request_id=request_id,
        provider=provider,
        model="gpt-4o",
        messages=(Message(Role.USER, "hi"),),
    )


class FakeClock:
    """A monotonic clock that advances by a fixed step on every read."""

    def __init__(self, step: float = 0.5) -> None:
        self._now = 0.0
        self._step = step

    def __call__(self) -> float:
        value = self._now
        self._now += self._step
        return value


class Factory:
    """A headless factory that records builds and returns per-backend responders."""

    def __init__(self, replies: dict[Backend, str | Exception] | None = None) -> None:
        self.replies = replies or {}
        self.builds: list[Backend] = []
        self.requests: list[tuple[Backend, LLMRequest]] = []
        self._lock = threading.Lock()

    def __call__(self, backend: Backend) -> LLMResponder:
        with self._lock:
            self.builds.append(backend)

        def responder(request: LLMRequest, /) -> str:
            with self._lock:
                self.requests.append((backend, request))
            outcome = self.replies.get(backend, f"{backend.value}-reply")
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return responder


def complete(routes: dict[Provider, Backend]) -> dict[Provider, Backend]:
    """Fill providers a test does not care about, as `resolve_routes` does."""
    return {provider: routes.get(provider, Backend.CLAUDE) for provider in Provider}


def make_router(
    routes: dict[Provider, Backend],
    *,
    factory: Callable[[Backend], LLMResponder] | None = None,
    session: SessionQueue | None = None,
    events: list[RelayEvent] | None = None,
) -> Router:
    return Router(
        complete(routes),
        session=session,
        headless_factory=factory if factory is not None else Factory(),
        on_event=events.append if events is not None else None,
        clock=FakeClock(),
    )


def test_each_provider_goes_to_its_own_backend() -> None:
    factory = Factory()
    router = make_router(
        {
            Provider.OPENAI: Backend.CODEX,
            Provider.ANTHROPIC: Backend.CLAUDE,
            Provider.GEMINI: Backend.AGY,
        },
        factory=factory,
    )

    assert router(make_request(Provider.OPENAI)) == "codex-reply"
    assert router(make_request(Provider.ANTHROPIC)) == "claude-reply"
    assert router(make_request(Provider.GEMINI)) == "agy-reply"
    assert [(backend, request.provider) for backend, request in factory.requests] == [
        (Backend.CODEX, Provider.OPENAI),
        (Backend.CLAUDE, Provider.ANTHROPIC),
        (Backend.AGY, Provider.GEMINI),
    ]


def test_mixed_routes_send_only_session_providers_to_the_session() -> None:
    factory = Factory()
    session = SessionQueue()
    router = make_router(
        {Provider.OPENAI: Backend.CODEX, Provider.ANTHROPIC: Backend.SESSION},
        factory=factory,
        session=session,
    )

    outcome: dict[str, str] = {}

    def ask_session() -> None:
        outcome["reply"] = router(make_request(Provider.ANTHROPIC, "session-req"))

    thread = threading.Thread(target=ask_session, daemon=True)
    thread.start()
    deadline = time.monotonic() + POLL_TIMEOUT
    while not session.pending():
        assert time.monotonic() < deadline
        time.sleep(0.005)

    assert router(make_request(Provider.OPENAI)) == "codex-reply"
    assert [p.request_id for p in session.pending()] == ["session-req"]
    session.answer("session-req", "from the conversation")
    thread.join(JOIN_TIMEOUT)

    assert not thread.is_alive()
    assert outcome["reply"] == "from the conversation"
    assert factory.builds == [Backend.CODEX]


def test_session_route_without_a_session_raises_a_helpful_error() -> None:
    events: list[RelayEvent] = []
    factory = Factory()
    router = make_router({Provider.OPENAI: Backend.SESSION}, factory=factory, events=events)

    with pytest.raises(RelayError, match="session mode needs the llm-loopback MCP server"):
        router(make_request())

    assert factory.builds == []
    assert len(events) == 1
    assert events[0].ok is False
    assert events[0].backend is Backend.SESSION


@pytest.mark.parametrize(
    "routes",
    [
        {},
        {Provider.OPENAI: Backend.CLAUDE},
        {Provider.OPENAI: Backend.CLAUDE, Provider.GEMINI: Backend.AGY},
    ],
)
def test_incomplete_routes_are_rejected_at_construction(routes: dict[Provider, Backend]) -> None:
    with pytest.raises(ValueError, match="no backend for"):
        Router(routes, session=None, headless_factory=Factory())


def test_incomplete_routes_error_names_the_missing_providers() -> None:
    with pytest.raises(ValueError, match="anthropic, gemini"):
        Router({Provider.OPENAI: Backend.CLAUDE}, session=None, headless_factory=Factory())


def test_raising_on_event_does_not_lose_a_successful_reply(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def explode(event: RelayEvent) -> None:
        raise RuntimeError("secret-detail")

    router = Router(complete({}), session=None, headless_factory=Factory(), on_event=explode)
    with caplog.at_level("WARNING"):
        assert router(make_request()) == "claude-reply"
    assert "RuntimeError" in caplog.text
    assert "secret-detail" not in caplog.text


def test_raising_on_event_does_not_replace_the_original_error() -> None:
    def explode(event: RelayEvent) -> None:
        raise RuntimeError("observer bug")

    original = RelayError("backend failed")
    router = Router(
        complete({}),
        session=None,
        headless_factory=Factory({Backend.CLAUDE: original}),
        on_event=explode,
    )
    with pytest.raises(RelayError) as info:
        router(make_request())
    assert info.value is original


def test_headless_responders_are_built_lazily_and_once() -> None:
    factory = Factory()
    router = make_router(
        {Provider.OPENAI: Backend.CLAUDE, Provider.ANTHROPIC: Backend.CLAUDE}, factory=factory
    )
    assert factory.builds == []

    router(make_request(Provider.OPENAI))
    router(make_request(Provider.ANTHROPIC))
    router(make_request(Provider.OPENAI))

    assert factory.builds == [Backend.CLAUDE]


def test_concurrent_first_calls_build_each_backend_once() -> None:
    barrier = threading.Barrier(8)
    builds: list[Backend] = []
    build_lock = threading.Lock()

    def slow_factory(backend: Backend) -> LLMResponder:
        with build_lock:
            builds.append(backend)
        time.sleep(0.05)
        return lambda request: f"{backend.value}:{request.request_id}"

    router = Router(
        complete({Provider.OPENAI: Backend.CODEX}),
        session=None,
        headless_factory=slow_factory,
    )
    replies: list[str] = []
    errors: list[BaseException] = []

    def call(index: int) -> None:
        try:
            barrier.wait(JOIN_TIMEOUT)
            replies.append(router(make_request(request_id=f"r{index}")))
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=call, args=(i,), daemon=True) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(JOIN_TIMEOUT)
        assert not thread.is_alive()

    assert errors == []
    assert builds == [Backend.CODEX]
    assert sorted(replies) == sorted(f"codex:r{i}" for i in range(8))


def test_a_failed_factory_is_retried_on_the_next_call() -> None:
    attempts: list[int] = []

    def flaky_factory(backend: Backend) -> LLMResponder:
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("cannot build")
        return lambda _request: f"{backend.value}-ok"

    events: list[RelayEvent] = []
    router = Router(
        complete({Provider.OPENAI: Backend.CODEX}),
        session=None,
        headless_factory=flaky_factory,
        on_event=events.append,
    )

    with pytest.raises(ValueError, match="cannot build"):
        router(make_request())
    assert router(make_request()) == "codex-ok"
    assert [event.ok for event in events] == [False, True]
    assert events[0].error == "ValueError: cannot build"


def test_success_event_contents() -> None:
    events: list[RelayEvent] = []
    router = make_router({Provider.ANTHROPIC: Backend.CLAUDE}, events=events)

    router(make_request(Provider.ANTHROPIC, "req-ok"))

    assert events == [
        RelayEvent(
            request_id="req-ok",
            provider=Provider.ANTHROPIC,
            backend=Backend.CLAUDE,
            model="gpt-4o",
            duration_seconds=0.5,
            ok=True,
            error=None,
        )
    ]


def test_failure_event_contents_and_error_is_reraised_unchanged() -> None:
    events: list[RelayEvent] = []
    original = RelayError("claude CLI exited with status 1: not signed in")
    factory = Factory({Backend.CLAUDE: original})
    router = make_router({Provider.OPENAI: Backend.CLAUDE}, factory=factory, events=events)

    with pytest.raises(RelayError) as info:
        router(make_request(Provider.OPENAI, "req-bad"))

    assert info.value is original
    assert events == [
        RelayEvent(
            request_id="req-bad",
            provider=Provider.OPENAI,
            backend=Backend.CLAUDE,
            model="gpt-4o",
            duration_seconds=0.5,
            ok=False,
            error="claude CLI exited with status 1: not signed in",
        )
    ]


def test_unexpected_exceptions_are_recorded_and_reraised() -> None:
    events: list[RelayEvent] = []
    factory = Factory({Backend.AGY: RuntimeError("bug")})
    router = make_router({Provider.GEMINI: Backend.AGY}, factory=factory, events=events)

    with pytest.raises(RuntimeError, match="bug"):
        router(make_request(Provider.GEMINI))

    assert len(events) == 1
    assert events[0].ok is False
    assert events[0].error == "RuntimeError: bug"


def test_session_failure_is_recorded_with_the_session_backend() -> None:
    events: list[RelayEvent] = []
    session = SessionQueue()
    session.cancel_all("run stopped")
    router = make_router({Provider.OPENAI: Backend.SESSION}, session=session, events=events)

    with pytest.raises(RelayError, match="run stopped"):
        router(make_request())

    assert len(events) == 1
    assert events[0].backend is Backend.SESSION
    assert events[0].error == "run stopped"


def test_exactly_one_event_per_call() -> None:
    events: list[RelayEvent] = []
    factory = Factory({Backend.CODEX: RelayError("nope")})
    router = make_router(
        {Provider.OPENAI: Backend.CLAUDE, Provider.GEMINI: Backend.CODEX},
        factory=factory,
        events=events,
    )

    router(make_request(Provider.OPENAI, "a"))
    router(make_request(Provider.OPENAI, "b"))
    with pytest.raises(RelayError):
        router(make_request(Provider.GEMINI, "c"))

    assert [event.request_id for event in events] == ["a", "b", "c"]
    assert [event.ok for event in events] == [True, True, False]


def test_router_works_without_an_event_callback() -> None:
    router = make_router({Provider.OPENAI: Backend.CLAUDE})
    assert router(make_request()) == "claude-reply"


def test_routes_are_copied_at_construction() -> None:
    routes = {Provider.OPENAI: Backend.CLAUDE}
    router = make_router(routes)
    routes[Provider.OPENAI] = Backend.CODEX
    assert router(make_request()) == "claude-reply"


# --- close ----------------------------------------------------------------------------------


class ClosableResponder:
    def __init__(self, error: Exception | None = None) -> None:
        self.closes = 0
        self.error = error

    def __call__(self, request: LLMRequest, /) -> str:
        return "ok"

    def close(self) -> None:
        self.closes += 1
        if self.error is not None:
            raise self.error


def test_close_closes_every_built_responder_that_has_close() -> None:
    built: dict[Backend, ClosableResponder] = {}

    def factory(backend: Backend) -> LLMResponder:
        built[backend] = ClosableResponder()
        return built[backend]

    router = make_router(
        {Provider.OPENAI: Backend.CODEX, Provider.ANTHROPIC: Backend.CLAUDE},
        factory=factory,
    )
    router(make_request(Provider.OPENAI))
    router(make_request(Provider.ANTHROPIC, "req-2"))

    router.close()
    router.close()

    assert {b: r.closes for b, r in built.items()} == {Backend.CODEX: 2, Backend.CLAUDE: 2}


def test_close_survives_a_failing_close_and_responders_without_close() -> None:
    failing = ClosableResponder(RuntimeError("boom"))
    healthy = ClosableResponder()

    def factory(backend: Backend) -> LLMResponder:
        if backend is Backend.CODEX:
            return failing
        if backend is Backend.CLAUDE:
            return healthy
        return Factory()(backend)

    router = make_router(
        {
            Provider.OPENAI: Backend.CODEX,
            Provider.ANTHROPIC: Backend.CLAUDE,
            Provider.GEMINI: Backend.AGY,
        },
        factory=factory,
    )
    for number, provider in enumerate(Provider):
        router(make_request(provider, f"req-{number}"))

    router.close()

    assert (failing.closes, healthy.closes) == (1, 1)


def test_requests_after_close_fail_without_building_a_responder() -> None:
    factory = Factory()
    events: list[RelayEvent] = []
    router = make_router({}, factory=factory, events=events)
    router.close()

    with pytest.raises(RelayError, match="run stopped"):
        router(make_request())

    assert factory.builds == []
    assert [e.ok for e in events] == [False]
