"""Session backend: hold requests until the agent CLI conversation answers them."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from llm_loopback.contracts import InputRequest, LLMRequest, Pending, PendingKind, RelayError

__all__ = ["SessionQueue"]

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Entry:
    """A waiting request and the signal that wakes its waiter."""

    pending: Pending
    done: threading.Event = field(default_factory=threading.Event)
    answer: str | None = None
    cancel_reason: str | None = None


class SessionQueue:
    """Thread-safe queue of requests that wait for an answer from the conversation.

    Endpoint threads call `ask_llm` and `ask_input`, which block. MCP tool threads read
    `pending` and call `answer`.
    """

    def __init__(
        self,
        *,
        on_change: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Create an empty queue.

        Args:
            on_change: Called, without the queue lock held, whenever the pending set changes.
                It should not raise; an exception is logged by type and otherwise ignored.
            clock: Wall-clock source for `Pending.created_at`.
        """
        self._on_change = on_change
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        self._cancel_reason: str | None = None

    def ask_llm(self, request: LLMRequest, timeout: float | None = None) -> str:
        """Wait for the conversation to answer an LLM request and return the reply text.

        Raises:
            RelayError: The wait timed out, or `cancel_all` was called.
            ValueError: A request with the same id is already waiting.
        """
        return self._ask(request.request_id, PendingKind.LLM, request, None, timeout)

    def ask_input(self, request: InputRequest, timeout: float | None = None) -> str:
        """Wait for the conversation to answer an `input()` request and return the text.

        Raises:
            RelayError: The wait timed out, or `cancel_all` was called.
            ValueError: A request with the same id is already waiting.
        """
        return self._ask(request.request_id, PendingKind.INPUT, None, request, timeout)

    def pending(self) -> tuple[Pending, ...]:
        """Return a snapshot of the waiting requests, oldest first."""
        with self._lock:
            return tuple(entry.pending for entry in self._entries.values())

    def answer(self, request_id: str, text: str) -> None:
        """Deliver the answer to a waiting request.

        Raises:
            KeyError: No request with this id is waiting, or it was already answered.
        """
        with self._lock:
            entry = self._entries.pop(request_id, None)
            if entry is None:
                raise KeyError(request_id)
            entry.answer = text
            entry.done.set()
        self._notify()

    def cancel_all(self, reason: str) -> None:
        """Fail every waiting request with `reason` and make later asks fail at once."""
        with self._lock:
            if self._cancel_reason is None:
                self._cancel_reason = reason
            entries = list(self._entries.values())
            self._entries.clear()
            for entry in entries:
                entry.cancel_reason = reason
                entry.done.set()
        if entries:
            self._notify()

    def _ask(
        self,
        request_id: str,
        kind: PendingKind,
        llm_request: LLMRequest | None,
        input_request: InputRequest | None,
        timeout: float | None,
    ) -> str:
        with self._lock:
            if self._cancel_reason is not None:
                raise RelayError(self._cancel_reason)
            if request_id in self._entries:
                raise ValueError(f"request {request_id!r} is already waiting")
            entry = _Entry(
                Pending(
                    request_id=request_id,
                    kind=kind,
                    created_at=self._clock(),
                    llm_request=llm_request,
                    input_request=input_request,
                )
            )
            self._entries[request_id] = entry
        try:
            self._notify()
            entry.done.wait(timeout)
        finally:
            with self._lock:
                removed = self._entries.pop(request_id, None) is entry
            if removed:
                self._notify()
        if entry.cancel_reason is not None:
            raise RelayError(entry.cancel_reason)
        if entry.answer is not None:
            return entry.answer
        raise RelayError(f"no answer arrived within {timeout:g} seconds")

    def _notify(self) -> None:
        if self._on_change is None:
            return
        try:
            self._on_change()
        except Exception as exc:  # noqa: BLE001 - an observer must not break queue state
            logger.warning("on_change callback raised %s", type(exc).__name__)
