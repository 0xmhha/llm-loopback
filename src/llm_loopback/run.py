"""Orchestrate notebook runs: endpoint, kernel, routing, input policy and run state.

`Run` executes one notebook on a worker thread. `RunManager` keeps several runs and
implements `contracts.RunController` for the MCP layer. Every collaborator (endpoint,
kernel, headless backend) is injectable so the state machine can be tested with fakes.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final, Protocol

from llm_loopback.backends import Router, SessionQueue, make_headless
from llm_loopback.contracts import (
    Backend,
    CellOutput,
    CellResult,
    CellStatus,
    InputRequest,
    InputResponder,
    JSONValue,
    LLMResponder,
    LoopbackError,
    Pending,
    Provider,
    RelayError,
    RelayEvent,
    RouteSpecError,
    RunOptions,
    RunSnapshot,
    RunState,
    kernel_env_remove,
    loopback_proxy_env,
    new_request_id,
)
from llm_loopback.endpoint import LoopbackServer
from llm_loopback.kernel import KernelSession, colab_shim_path
from llm_loopback.notebook import load_notebook, prepare_source, select_cells

__all__ = [
    "HeadlessFactory",
    "KernelFactory",
    "KernelLike",
    "Run",
    "RunManager",
    "ServerFactory",
    "ServerLike",
]

logger = logging.getLogger(__name__)

DEFAULT_MAX_ACTIVE: Final = 4
DEFAULT_KEEP_FINISHED: Final = 16
STOP_JOIN_SECONDS: Final = 10.0
"""Longest `stop` waits for the worker thread after the kernel and endpoint are closed."""
STOP_REASON: Final = "the run was stopped"
RUN_END_REASON: Final = "the run ended"
REDACTED_TOKEN: Final = "[llm-loopback token]"  # noqa: S105 - a marker, not a secret
"""Replaces the endpoint token in cell outputs."""
_ACTIVE_STATES: Final = frozenset({RunState.RUNNING, RunState.WAITING})
_NO_INPUT_MESSAGE: Final = (
    "the notebook asked for input but no one can answer: run it from the terminal or "
    "through the MCP server"
)


class ServerLike(Protocol):
    """The part of `LoopbackServer` that `Run` uses."""

    @property
    def token(self) -> str:
        """The shared secret that clients must present."""
        ...

    def start(self) -> None:
        """Bind and serve."""
        ...

    def close(self) -> None:
        """Stop serving. Safe to call more than once."""
        ...

    def kernel_env(self) -> dict[str, str]:
        """Environment variables that point provider SDKs at the server."""
        ...


class KernelLike(Protocol):
    """The part of `KernelSession` that `Run` uses."""

    def start(self) -> None:
        """Start the kernel."""
        ...

    def execute(
        self,
        code: str,
        *,
        index: int,
        on_input: InputResponder,
        on_output: Callable[[CellOutput], None] | None = None,
        timeout: float | None = None,
    ) -> CellResult:
        """Run one cell."""
        ...

    def interrupt(self) -> None:
        """Interrupt the running cell."""
        ...

    def shutdown(self) -> None:
        """Stop the kernel. Safe to call more than once."""
        ...


class ServerFactory(Protocol):
    """Build the endpoint for a run from its responder."""

    def __call__(self, responder: LLMResponder, /) -> ServerLike: ...


class KernelFactory(Protocol):
    """Build a kernel with the keyword arguments of `KernelSession`."""

    def __call__(
        self,
        *,
        python: str | None,
        cwd: Path | None,
        env_overrides: dict[str, str],
        env_remove: Iterable[str],
        extra_pythonpath: Sequence[Path],
    ) -> KernelLike: ...


class HeadlessFactory(Protocol):
    """Build the responder of a headless backend; `Run` binds the timeout."""

    def __call__(self, backend: Backend, /, *, timeout: float) -> LLMResponder: ...


class Run:
    """One notebook run on a worker thread.

    All methods are thread-safe. The state moves from RUNNING (or WAITING while session
    requests are pending) to DONE, ERROR or STOPPED. The kernel and endpoint are released
    before a final state becomes visible.
    """

    def __init__(
        self,
        options: RunOptions,
        *,
        session_mode: bool,
        terminal_input: InputResponder | None = None,
        on_cell: Callable[[CellResult], None] | None = None,
        on_cell_start: Callable[[int], None] | None = None,
        on_output: Callable[[int, CellOutput], None] | None = None,
        server_factory: ServerFactory = LoopbackServer,
        kernel_factory: KernelFactory = KernelSession,
        headless_factory: HeadlessFactory = make_headless,
    ) -> None:
        """Prepare a run. Nothing starts until `start` is called.

        Args:
            options: What to run and how.
            session_mode: True when an agent conversation answers requests through
                `respond`; False for a terminal run.
            terminal_input: Answers `input()` prompts when `session_mode` is False.
            on_cell: Called on the worker thread after each cell finishes. It should not
                raise; an exception is logged by type and ignored.
            on_cell_start: Called on the worker thread with the cell index before the cell
                runs. Same rule for exceptions.
            on_output: Called on the worker thread with the cell index and each output as
                it arrives, before the cell finishes. Same rule for exceptions.
            server_factory: Builds the endpoint from the router.
            kernel_factory: Builds the kernel.
            headless_factory: Builds a headless backend; called as `factory(backend,
                timeout=options.headless_timeout)`.

        Raises:
            RouteSpecError: `options.routes` has no backend for some provider.
        """
        missing = sorted(p.value for p in Provider if p not in options.routes)
        if missing:
            raise RouteSpecError(f"routes have no backend for: {', '.join(missing)}")
        self.run_id: str = new_request_id()
        self._options = options
        self._session_mode = session_mode
        self._terminal_input = terminal_input
        self._on_cell = on_cell
        self._on_cell_start = on_cell_start
        self._on_output = on_output
        self._input_failure: str | None = None
        self._server_factory = server_factory
        self._kernel_factory = kernel_factory
        self._headless_factory = headless_factory

        self._cond = threading.Condition(threading.RLock())
        self._queue: SessionQueue | None = (
            SessionQueue(on_change=self._notify) if session_mode else None
        )
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._final_state: RunState | None = None
        self._error: str | None = None
        self._current_cell: int | None = None
        self._results: list[CellResult] = []
        self._relays: list[RelayEvent] = []
        self._server: ServerLike | None = None
        self._token = ""
        """Kept after the endpoint closes: a stopped cell can still deliver its outputs."""
        self._router: Router | None = None
        self._kernel: KernelLike | None = None

    # --- public API --------------------------------------------------------------------

    def start(self) -> None:
        """Start the worker thread.

        Raises:
            RuntimeError: The run was already started.
        """
        with self._cond:
            if self._thread is not None:
                raise RuntimeError("the run was already started")
            thread = threading.Thread(
                target=self._work, name=f"llm-loopback-run-{self.run_id[:8]}", daemon=True
            )
            self._thread = thread
        thread.start()

    def wait(self, timeout: float) -> RunSnapshot:
        """Return once the state is not RUNNING, or after `timeout` seconds."""
        deadline = time.monotonic() + max(timeout, 0.0)
        with self._cond:
            while self._state_locked() is RunState.RUNNING:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            return self._snapshot_locked()

    def join(self, timeout: float | None = None) -> RunSnapshot:
        """Wait for the worker thread to end and return the snapshot.

        With a `timeout` the run may still be active when this returns.
        """
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        return self.snapshot()

    def snapshot(self) -> RunSnapshot:
        """Return a consistent view of the run."""
        with self._cond:
            return self._snapshot_locked()

    def respond(self, request_id: str, text: str) -> None:
        """Answer a pending session request.

        Raises:
            KeyError: No request with this id is pending (including in a terminal run).
        """
        if self._queue is None:
            raise KeyError(request_id)
        self._queue.answer(request_id, text)

    def stop(self) -> RunSnapshot:
        """Stop the run and release everything. Idempotent and safe from any thread.

        A run that already finished keeps its final state.
        """
        with self._cond:
            already_final = self._final_state is not None
            if not already_final:
                self._stop_event.set()
        if not already_final:
            self._release(interrupt=True)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_JOIN_SECONDS)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            logger.warning(
                "run %s: the worker did not end within %.0f s", self.run_id, STOP_JOIN_SECONDS
            )
        self._finish(RunState.STOPPED, None)
        return self.snapshot()

    # --- state -------------------------------------------------------------------------

    def _notify(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def _state_locked(self) -> RunState:
        if self._final_state is not None:
            return self._final_state
        if self._queue is not None and self._queue.pending():
            return RunState.WAITING
        return RunState.RUNNING

    def _pending_locked(self) -> tuple[Pending, ...]:
        if self._final_state is not None or self._queue is None:
            return ()
        return self._queue.pending()

    def _snapshot_locked(self) -> RunSnapshot:
        return RunSnapshot(
            run_id=self.run_id,
            state=self._state_locked(),
            notebook=self._options.notebook,
            current_cell=self._current_cell,
            cells=tuple(self._results),
            pending=self._pending_locked(),
            relays=tuple(self._relays),
            error=self._error,
        )

    def _finish(self, state: RunState, error: str | None) -> None:
        """Record the final state once. A stop request always wins over other outcomes."""
        error = _redact(error, self._token) if error else error
        with self._cond:
            if self._final_state is None:
                self._final_state = RunState.STOPPED if self._stop_event.is_set() else state
                self._error = None if self._final_state is RunState.STOPPED else error
                self._current_cell = None
            self._cond.notify_all()

    def _record_relay(self, event: RelayEvent) -> None:
        with self._cond:
            self._relays.append(event)
            self._cond.notify_all()

    # --- resources ---------------------------------------------------------------------

    def _release(self, *, interrupt: bool) -> None:
        """Cancel waiters, close the router, shut the kernel down, then close the endpoint.

        The router goes before the kernel so a headless CLI that is still running is killed
        and the endpoint thread waiting for it ends. Each resource is released only once.
        """
        with self._cond:
            kernel, self._kernel = self._kernel, None
            server, self._server = self._server, None
            router, self._router = self._router, None
        if self._queue is not None:
            self._queue.cancel_all(STOP_REASON if self._stop_event.is_set() else RUN_END_REASON)
        if router is not None:
            router.close()
        if kernel is not None:
            try:
                if interrupt:
                    kernel.interrupt()
            finally:
                kernel.shutdown()
        if server is not None:
            server.close()

    # --- worker ------------------------------------------------------------------------

    def _work(self) -> None:
        state = RunState.DONE
        error: str | None = None
        try:
            state, error = self._execute_all()
        except LoopbackError as exc:
            state, error = RunState.ERROR, str(exc)
        except Exception as exc:  # worker top level: report instead of dying silently
            logger.exception("run %s failed unexpectedly", self.run_id)
            state, error = RunState.ERROR, f"unexpected {type(exc).__name__}: {exc}"
        finally:
            try:
                self._release(interrupt=False)
            except Exception:  # cleanup must not hide the run's own outcome
                logger.exception("run %s: cleanup failed", self.run_id)
        self._finish(state, error)

    def _execute_all(self) -> tuple[RunState, str | None]:
        options = self._options
        notebook = load_notebook(options.notebook)
        cells = select_cells(notebook, options.cells)
        if self._stop_event.is_set():
            return RunState.STOPPED, None

        router = Router(
            options.routes,
            session=self._queue,
            headless_factory=self._build_headless,
            on_event=self._record_relay,
        )
        with self._cond:
            self._router = router
        server = self._server_factory(router)
        with self._cond:
            self._server = server
            self._token = server.token
        server.start()

        kernel = self._kernel_factory(
            python=options.python,
            cwd=options.cwd or notebook.path.parent,
            env_overrides={**loopback_proxy_env(os.environ), **server.kernel_env()},
            env_remove=kernel_env_remove(os.environ),
            extra_pythonpath=[colab_shim_path()] if options.colab_shim else [],
        )
        with self._cond:
            self._kernel = kernel
        kernel.start()
        if self._stop_event.is_set():
            # stop() may have shut the kernel down while it was still starting.
            kernel.shutdown()
            return RunState.STOPPED, None

        for cell in cells:
            if self._stop_event.is_set():
                return RunState.STOPPED, None
            prepared = prepare_source(cell.source, allow_installs=options.allow_installs)
            with self._cond:
                self._current_cell = cell.index
                self._cond.notify_all()
            self._input_failure = None
            self._call_observer(self._on_cell_start, cell.index)
            result = kernel.execute(
                prepared.code,
                index=cell.index,
                on_input=self._answer_input,
                on_output=self._relay_output(cell.index),
                timeout=options.cell_timeout,
            )
            result = self._finalize(result, prepared.skipped_lines)
            with self._cond:
                self._results.append(result)
                self._current_cell = None
                self._cond.notify_all()
            self._call_on_cell(result)
            if self._stop_event.is_set():
                return RunState.STOPPED, None
            if result.status is not CellStatus.OK and options.stop_on_error:
                return RunState.ERROR, _describe_failure(result)
        return RunState.DONE, None

    def _build_headless(self, backend: Backend) -> LLMResponder:
        return self._headless_factory(backend, timeout=self._options.headless_timeout)

    def _answer_input(self, request: InputRequest, /) -> str:
        try:
            return self._choose_input_answer(request)
        except RelayError as error:
            self._input_failure = str(error)
            raise

    def _choose_input_answer(self, request: InputRequest) -> str:
        if request.password:
            server = self._server
            if server is None:
                raise RelayError("the endpoint is not running")
            return server.token
        if self._queue is not None:
            return self._queue.ask_input(request)
        if self._terminal_input is not None:
            return self._terminal_input(request)
        raise RelayError(_NO_INPUT_MESSAGE)

    def _call_on_cell(self, result: CellResult) -> None:
        self._call_observer(self._on_cell, result)

    def _relay_output(self, index: int) -> Callable[[CellOutput], None] | None:
        observer = self._on_output
        if observer is None:
            return None

        def relay(output: CellOutput) -> None:
            self._call_observer(observer, index, _redact_output(output, self._token))

        return relay

    @staticmethod
    def _call_observer(observer: Callable[..., object] | None, *args: object) -> None:
        if observer is None:
            return
        try:
            observer(*args)
        except Exception as exc:  # noqa: BLE001 - an observer must not break the run
            logger.warning("run observer raised %s", type(exc).__name__)

    def _finalize(self, result: CellResult, skipped: tuple[str, ...]) -> CellResult:
        """Remove the endpoint token and add the skipped lines.

        A cell cancelled by an input failure also gets the reason.
        """
        token = self._token
        result = replace(
            result,
            outputs=tuple(_redact_output(output, token) for output in result.outputs),
            error_value=_redact(result.error_value, token) if result.error_value else None,
        )
        reason = self._input_failure
        if result.status is CellStatus.CANCELLED and reason and result.error_name is None:
            result = replace(result, error_name=RelayError.__name__, error_value=reason)
        return replace(result, skipped_lines=skipped) if skipped else result


def _redact(text: str, token: str) -> str:
    return text.replace(token, REDACTED_TOKEN) if token else text


def _redact_json(value: JSONValue, token: str) -> JSONValue:
    if isinstance(value, str):
        return _redact(value, token)
    if isinstance(value, list):
        return [_redact_json(item, token) for item in value]
    if isinstance(value, dict):
        return {key: _redact_json(item, token) for key, item in value.items()}
    return value


def _redact_output(output: CellOutput, token: str) -> CellOutput:
    """Return `output` without the endpoint token, which stands in for every API key."""
    data = {kind: _redact_json(value, token) for kind, value in output.data.items()}
    return replace(output, text=_redact(output.text, token), data=data)


def _describe_failure(result: CellResult) -> str:
    detail = f"{result.error_name}: {result.error_value}" if result.error_name else ""
    message = f"cell {result.index} ended with status {result.status.value}"
    return f"{message}: {detail}" if detail else message


class RunManager:
    """Keeps several runs and implements `contracts.RunController`."""

    def __init__(
        self,
        *,
        max_active: int = DEFAULT_MAX_ACTIVE,
        keep_finished: int = DEFAULT_KEEP_FINISHED,
        run_factory: Callable[[RunOptions], Run] | None = None,
    ) -> None:
        """Create a manager.

        Args:
            max_active: Most runs that may be RUNNING or WAITING at once.
            keep_finished: Finished runs kept for later `wait` calls; older ones are
                forgotten first.
            run_factory: Builds a run from options. The default builds session-mode runs.
        """
        self._max_active = max_active
        self._keep_finished = keep_finished
        self._run_factory = run_factory or _session_run
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, Run] = OrderedDict()

    def start(self, options: RunOptions) -> str:
        """Start a run in the background and return its id.

        Raises:
            LoopbackError: `max_active` runs are already active.
        """
        with self._lock:
            self._forget_old_locked()
            active = sum(1 for run in self._runs.values() if run.snapshot().state in _ACTIVE_STATES)
            if active >= self._max_active:
                raise LoopbackError(
                    f"{active} runs are already active (limit {self._max_active}); "
                    "stop one or wait for it to finish"
                )
            run = self._run_factory(options)
            run.start()
            self._runs[run.run_id] = run
            return run.run_id

    def wait(self, run_id: str, timeout: float) -> RunSnapshot:
        """Return once the run is not RUNNING or `timeout` seconds pass.

        Raises:
            KeyError: No run has this id.
        """
        return self._get(run_id).wait(timeout)

    def respond(self, run_id: str, request_id: str, text: str) -> None:
        """Answer a pending request of a run.

        Raises:
            KeyError: No run has this id, or the run has no such pending request.
        """
        self._get(run_id).respond(request_id, text)

    def stop(self, run_id: str) -> RunSnapshot:
        """Stop a run and return its final snapshot.

        Raises:
            KeyError: No run has this id.
        """
        snapshot = self._get(run_id).stop()
        with self._lock:
            self._forget_old_locked()
        return snapshot

    def close(self) -> None:
        """Stop every run and release kernels and endpoints."""
        with self._lock:
            runs = list(self._runs.values())
        for run in runs:
            try:
                run.stop()
            except Exception:  # keep stopping the other runs
                logger.exception("run %s could not be stopped", run.run_id)

    def _get(self, run_id: str) -> Run:
        with self._lock:
            run = self._runs.get(run_id)
        if run is None:
            raise KeyError(run_id)
        return run

    def _forget_old_locked(self) -> None:
        finished = [
            run_id
            for run_id, run in self._runs.items()
            if run.snapshot().state not in _ACTIVE_STATES
        ]
        for run_id in finished[: max(len(finished) - self._keep_finished, 0)]:
            del self._runs[run_id]


def _session_run(options: RunOptions) -> Run:
    return Run(options, session_mode=True)
