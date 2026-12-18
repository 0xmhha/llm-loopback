"""Tests for the session queue: blocking asks, answers, timeouts and cancellation."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from llm_loopback.backends import SessionQueue
from llm_loopback.contracts import (
    InputRequest,
    LLMRequest,
    Message,
    Pending,
    PendingKind,
    Provider,
    RelayError,
    Role,
)

JOIN_TIMEOUT = 10.0
POLL_TIMEOUT = 5.0


def llm_request(request_id: str) -> LLMRequest:
    return LLMRequest(
        request_id=request_id,
        provider=Provider.ANTHROPIC,
        model="claude-x",
        messages=(Message(Role.USER, f"question {request_id}"),),
    )


class Waiter:
    """Runs one blocking ask on a thread and keeps its outcome."""

    def __init__(self, ask: Callable[[], str]) -> None:
        self.result: str | None = None
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(ask,), daemon=True)
        self._thread.start()

    def _run(self, ask: Callable[[], str]) -> None:
        try:
            self.result = ask()
        except BaseException as exc:  # noqa: BLE001 - the test inspects any failure
            self.error = exc

    def join(self) -> None:
        self._thread.join(JOIN_TIMEOUT)
        assert not self._thread.is_alive(), "waiter thread did not finish"


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + POLL_TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.005)


def start_llm(queue: SessionQueue, request_id: str, timeout: float | None = None) -> Waiter:
    return Waiter(lambda: queue.ask_llm(llm_request(request_id), timeout))


def test_ask_llm_returns_the_answer() -> None:
    queue = SessionQueue()
    waiter = start_llm(queue, "a")
    wait_until(lambda: len(queue.pending()) == 1)

    queue.answer("a", "the reply")
    waiter.join()

    assert waiter.result == "the reply"
    assert waiter.error is None
    assert queue.pending() == ()


def test_pending_describes_llm_and_input_requests() -> None:
    clock_values = iter([100.0, 101.0])
    queue = SessionQueue(clock=lambda: next(clock_values))
    request = llm_request("llm-1")
    input_request = InputRequest(request_id="in-1", prompt="Name? ", password=True)
    first = Waiter(lambda: queue.ask_llm(request))
    wait_until(lambda: len(queue.pending()) == 1)
    second = Waiter(lambda: queue.ask_input(input_request))
    wait_until(lambda: len(queue.pending()) == 2)

    llm_pending, input_pending = queue.pending()
    assert llm_pending == Pending(
        request_id="llm-1", kind=PendingKind.LLM, created_at=100.0, llm_request=request
    )
    assert input_pending == Pending(
        request_id="in-1", kind=PendingKind.INPUT, created_at=101.0, input_request=input_request
    )

    queue.answer("llm-1", "a")
    queue.answer("in-1", "b")
    first.join()
    second.join()
    assert (first.result, second.result) == ("a", "b")


def test_pending_is_oldest_first_and_a_snapshot() -> None:
    queue = SessionQueue()
    waiters = []
    for request_id in ("r1", "r2", "r3"):
        waiters.append(start_llm(queue, request_id))
        wait_until(lambda: request_id in [p.request_id for p in queue.pending()])  # noqa: B023

    snapshot = queue.pending()
    assert isinstance(snapshot, tuple)
    assert [p.request_id for p in snapshot] == ["r1", "r2", "r3"]

    queue.answer("r2", "x")
    assert [p.request_id for p in snapshot] == ["r1", "r2", "r3"]
    assert [p.request_id for p in queue.pending()] == ["r1", "r3"]

    queue.cancel_all("done")
    for waiter in waiters:
        waiter.join()


def test_many_waiters_are_answered_in_any_order() -> None:
    queue = SessionQueue()
    ids = [f"r{i}" for i in range(8)]
    waiters = {request_id: start_llm(queue, request_id) for request_id in ids}
    wait_until(lambda: len(queue.pending()) == len(ids))

    for request_id in reversed(ids):
        queue.answer(request_id, f"answer-{request_id}")
    for request_id, waiter in waiters.items():
        waiter.join()
        assert waiter.result == f"answer-{request_id}"
    assert queue.pending() == ()


def test_on_change_is_called_for_add_and_answer_without_the_lock() -> None:
    calls: list[int] = []

    def on_change() -> None:
        # Reading pending() takes the lock; it would deadlock if the lock were held.
        calls.append(len(queue.pending()))

    queue = SessionQueue(on_change=on_change)
    waiter = start_llm(queue, "a")
    wait_until(lambda: len(calls) >= 1)
    queue.answer("a", "ok")
    waiter.join()

    assert calls == [1, 0]


def test_on_change_is_called_once_per_change_on_timeout() -> None:
    calls: list[int] = []
    queue = SessionQueue(on_change=lambda: calls.append(len(queue.pending())))

    with pytest.raises(RelayError, match=r"no answer arrived within 0\.05 seconds"):
        queue.ask_llm(llm_request("a"), timeout=0.05)

    assert calls == [1, 0]
    assert queue.pending() == ()


def test_on_change_counts_for_cancel_all() -> None:
    calls: list[int] = []
    queue = SessionQueue(on_change=lambda: calls.append(len(queue.pending())))
    waiters = [start_llm(queue, f"r{i}") for i in range(3)]
    wait_until(lambda: len(calls) == 3)

    queue.cancel_all("stopped")
    for waiter in waiters:
        waiter.join()

    assert calls == [1, 2, 3, 0]


def test_ask_times_out_and_removes_its_entry() -> None:
    queue = SessionQueue()
    with pytest.raises(RelayError, match="no answer"):
        queue.ask_input(InputRequest(request_id="i", prompt="?"), timeout=0.05)
    assert queue.pending() == ()
    with pytest.raises(KeyError):
        queue.answer("i", "late")


def test_cancel_all_wakes_every_waiter_with_the_reason() -> None:
    queue = SessionQueue()
    llm_waiters = [start_llm(queue, f"l{i}") for i in range(3)]
    input_waiter = Waiter(
        lambda: queue.ask_input(InputRequest(request_id="i", prompt="?"), JOIN_TIMEOUT)
    )
    wait_until(lambda: len(queue.pending()) == 4)

    queue.cancel_all("run stopped")

    for waiter in [*llm_waiters, input_waiter]:
        waiter.join()
        assert isinstance(waiter.error, RelayError)
        assert str(waiter.error) == "run stopped"
        assert waiter.result is None
    assert queue.pending() == ()


def test_asks_after_cancel_all_fail_at_once() -> None:
    queue = SessionQueue()
    queue.cancel_all("run stopped")
    started = time.monotonic()
    with pytest.raises(RelayError, match="run stopped"):
        queue.ask_llm(llm_request("a"), timeout=JOIN_TIMEOUT)
    with pytest.raises(RelayError, match="run stopped"):
        queue.ask_input(InputRequest(request_id="i", prompt="?"), timeout=JOIN_TIMEOUT)
    assert time.monotonic() - started < 2
    assert queue.pending() == ()


def test_cancel_all_is_idempotent_and_keeps_the_first_reason() -> None:
    queue = SessionQueue()
    queue.cancel_all("first")
    queue.cancel_all("second")
    with pytest.raises(RelayError, match="first"):
        queue.ask_llm(llm_request("a"), timeout=JOIN_TIMEOUT)


def test_answer_for_an_unknown_id_raises_key_error() -> None:
    queue = SessionQueue()
    with pytest.raises(KeyError):
        queue.answer("missing", "text")


def test_double_answer_raises_key_error_and_keeps_the_first() -> None:
    queue = SessionQueue()
    waiter = start_llm(queue, "a")
    wait_until(lambda: len(queue.pending()) == 1)

    queue.answer("a", "first")
    with pytest.raises(KeyError):
        queue.answer("a", "second")
    waiter.join()

    assert waiter.result == "first"


def test_answer_after_cancel_all_raises_key_error() -> None:
    queue = SessionQueue()
    waiter = start_llm(queue, "a")
    wait_until(lambda: len(queue.pending()) == 1)
    queue.cancel_all("stop")
    waiter.join()
    with pytest.raises(KeyError):
        queue.answer("a", "late")


def test_duplicate_request_id_is_rejected_without_disturbing_the_first() -> None:
    queue = SessionQueue()
    waiter = start_llm(queue, "dup")
    wait_until(lambda: len(queue.pending()) == 1)

    with pytest.raises(ValueError, match="already waiting"):
        queue.ask_llm(llm_request("dup"), timeout=0.05)
    assert len(queue.pending()) == 1

    queue.answer("dup", "ok")
    waiter.join()
    assert waiter.result == "ok"


def test_a_request_id_can_be_reused_after_it_is_answered() -> None:
    queue = SessionQueue()
    for text in ("one", "two"):
        waiter = start_llm(queue, "same")
        wait_until(lambda: len(queue.pending()) == 1)
        queue.answer("same", text)
        waiter.join()
        assert waiter.result == text


def test_raising_on_change_does_not_break_asks_or_answers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def explode() -> None:
        raise RuntimeError("secret-detail")

    queue = SessionQueue(on_change=explode)
    with caplog.at_level("WARNING"):
        with pytest.raises(RelayError, match="no answer"):
            queue.ask_llm(llm_request("a"), timeout=0.05)
        assert queue.pending() == ()

        waiter = start_llm(queue, "b", timeout=JOIN_TIMEOUT)
        wait_until(lambda: len(queue.pending()) == 1)
        queue.answer("b", "delivered")
        waiter.join()
        assert waiter.result == "delivered"

        waiter = start_llm(queue, "c", timeout=JOIN_TIMEOUT)
        wait_until(lambda: len(queue.pending()) == 1)
        queue.cancel_all("stop")
        waiter.join()
        assert isinstance(waiter.error, RelayError)
    assert "RuntimeError" in caplog.text
    assert "secret-detail" not in caplog.text
    assert queue.pending() == ()


def test_concurrent_answers_and_asks_from_many_threads() -> None:
    queue = SessionQueue()
    count = 30
    waiters = [start_llm(queue, f"r{i}", timeout=JOIN_TIMEOUT) for i in range(count)]

    def answer_all() -> None:
        answered: set[str] = set()
        deadline = time.monotonic() + POLL_TIMEOUT
        while len(answered) < count and time.monotonic() < deadline:
            for pending in queue.pending():
                try:
                    queue.answer(pending.request_id, f"a-{pending.request_id}")
                except KeyError:
                    continue
                answered.add(pending.request_id)
            time.sleep(0.001)

    answerers = [threading.Thread(target=answer_all, daemon=True) for _ in range(3)]
    for thread in answerers:
        thread.start()
    for thread in answerers:
        thread.join(JOIN_TIMEOUT)
        assert not thread.is_alive()
    for index, waiter in enumerate(waiters):
        waiter.join()
        assert waiter.result == f"a-r{index}"
