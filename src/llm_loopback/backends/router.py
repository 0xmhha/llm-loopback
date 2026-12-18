"""Route each relayed request to the backend its provider is configured for."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping

from llm_loopback.backends.session import SessionQueue
from llm_loopback.contracts import (
    Backend,
    LLMRequest,
    LLMResponder,
    Provider,
    RelayError,
    RelayEvent,
)

__all__ = ["Router"]

logger = logging.getLogger(__name__)


class Router:
    """An `LLMResponder` that picks the backend by the request's provider."""

    def __init__(
        self,
        routes: Mapping[Provider, Backend],
        *,
        session: SessionQueue | None,
        headless_factory: Callable[[Backend], LLMResponder],
        on_event: Callable[[RelayEvent], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create a router.

        Args:
            routes: The backend for each provider.
            session: Queue used by `Backend.SESSION`, or None when there is no conversation.
            headless_factory: Builds the responder for a headless backend. It is called at
                most once per backend, on first use.
            on_event: Receives one `RelayEvent` per relayed request. It should not raise;
                an exception is logged by type and otherwise ignored.
            clock: Monotonic clock for durations.

        Raises:
            ValueError: `routes` has no backend for some provider. Build it with
                `contracts.resolve_routes`.
        """
        missing = sorted(p.value for p in Provider if p not in routes)
        if missing:
            raise ValueError(f"routes have no backend for: {', '.join(missing)}")
        self._routes = dict(routes)
        self._session = session
        self._headless_factory = headless_factory
        self._on_event = on_event
        self._clock = clock
        self._lock = threading.Lock()
        self._responders: dict[Backend, LLMResponder] = {}
        self._closed = False

    def __call__(self, request: LLMRequest, /) -> str:
        """Answer `request` with its provider's backend and record the outcome.

        Raises:
            RelayError: The backend is unavailable or could not answer.
        """
        backend = self._routes[request.provider]
        started = self._clock()
        try:
            reply = self._answer(backend, request)
        except Exception as exc:  # record the failed relay, then re-raise unchanged
            self._emit(request, backend, started, error=_describe(exc))
            raise
        self._emit(request, backend, started, error=None)
        return reply

    def close(self) -> None:
        """Stop in-flight headless relays and refuse new ones. Safe to call repeatedly.

        Closes every headless responder that has a `close()` method. A failing `close()`
        is logged by type and does not stop the others.
        """
        with self._lock:
            self._closed = True
            responders = list(self._responders.values())
        for responder in responders:
            close = getattr(responder, "close", None)
            if close is None:
                continue
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - closing must reach every responder
                logger.warning("closing a responder raised %s", type(exc).__name__)

    def _answer(self, backend: Backend, request: LLMRequest) -> str:
        if backend is Backend.SESSION:
            if self._session is None:
                raise RelayError(
                    "session mode needs the llm-loopback MCP server; route this provider to "
                    "claude, codex or agy to run without a conversation"
                )
            return self._session.ask_llm(request)
        return self._headless_responder(backend)(request)

    def _headless_responder(self, backend: Backend) -> LLMResponder:
        with self._lock:
            if self._closed:
                raise RelayError("run stopped")
            responder = self._responders.get(backend)
            if responder is None:
                responder = self._headless_factory(backend)
                self._responders[backend] = responder
            return responder

    def _emit(
        self, request: LLMRequest, backend: Backend, started: float, *, error: str | None
    ) -> None:
        if self._on_event is None:
            return
        event = RelayEvent(
            request_id=request.request_id,
            provider=request.provider,
            backend=backend,
            model=request.model,
            duration_seconds=self._clock() - started,
            ok=error is None,
            error=error,
        )
        try:
            self._on_event(event)
        except Exception as exc:  # noqa: BLE001 - an observer must not change a relay's outcome
            logger.warning("on_event callback raised %s", type(exc).__name__)


def _describe(exc: Exception) -> str:
    """Return a short error text for a relay event."""
    if isinstance(exc, RelayError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"
