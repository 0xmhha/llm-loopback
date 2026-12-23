"""Unit tests for `Run` and `RunManager` with fake endpoint, kernel and headless backend."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from llm_loopback.contracts import (
    PROVIDER_ENV_VARS,
    Backend,
    CellOutput,
    CellResult,
    CellStatus,
    InputRequest,
    InputResponder,
    KernelError,
    LLMRequest,
    LLMResponder,
    LoopbackError,
    Message,
    OutputKind,
    PendingKind,
    Provider,
    RelayError,
    Role,
    RouteSpecError,
    RunOptions,
    RunState,
    new_request_id,
    resolve_routes,
)
from llm_loopback.kernel import colab_shim_path
from llm_loopback.run import REDACTED_TOKEN, Run, RunManager, _session_run

FIXTURES = Path(__file__).parent / "fixtures" / "run"
SIMPLE = FIXTURES / "simple_notebook.ipynb"
WAIT = 10.0
TOKEN = "fake-run-token"  # noqa: S105 - a fake endpoint token

Script = Callable[["Call"], CellResult]


def wait_until(predicate: Callable[[], bool], timeout: float = WAIT) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def ok_result(index: int, text: str = "") -> CellResult:
    outputs = (CellOutput(OutputKind.STREAM, text, stream_name="stdout"),) if text else ()
    return CellResult(index=index, status=CellStatus.OK, outputs=outputs)


def llm_request(provider: Provider = Provider.OPENAI) -> LLMRequest:
    return LLMRequest(
        request_id=new_request_id(),
        provider=provider,
        model="test-model",
        messages=(Message(Role.USER, "hello"),),
    )


@dataclass
class Call:
    """One `FakeKernel.execute` call, handed to the test's script."""

    code: str
    index: int
    on_input: InputResponder
    timeout: float | None
    harness: Harness
    kernel: FakeKernel
    on_output: Callable[[CellOutput], None] | None = None

    @property
    def responder(self) -> LLMResponder:
        return self.harness.servers[-1].responder


class FakeServer:
    def __init__(self, harness: Harness, responder: LLMResponder) -> None:
        self.harness = harness
        self.responder = responder
        self.token = TOKEN
        self.started = 0
        self.closed = 0

    def start(self) -> None:
        self.started += 1

    def close(self) -> None:
        self.closed += 1
        self.harness.log.append("server.close")

    def kernel_env(self) -> dict[str, str]:
        return {"OPENAI_API_KEY": self.token, "OPENAI_BASE_URL": "http://127.0.0.1:1/v1"}


class FakeKernel:
    def __init__(self, harness: Harness, kwargs: dict[str, object]) -> None:
        self.harness = harness
        self.kwargs = kwargs
        self.started = 0
        self.shutdowns = 0
        self.interrupts = 0
        self.calls: list[Call] = []
        self.stopped = threading.Event()
        """Set by interrupt and shutdown, like a real kernel ending the running cell."""

    def start(self) -> None:
        self.started += 1
        if self.harness.start_error is not None:
            raise self.harness.start_error

    def execute(
        self,
        code: str,
        *,
        index: int,
        on_input: InputResponder,
        on_output: Callable[[CellOutput], None] | None = None,
        timeout: float | None = None,
    ) -> CellResult:
        call = Call(code, index, on_input, timeout, self.harness, self, on_output)
        self.calls.append(call)
        return self.harness.script(call)

    def interrupt(self) -> None:
        self.interrupts += 1
        self.stopped.set()

    def shutdown(self) -> None:
        self.shutdowns += 1
        self.stopped.set()
        self.harness.log.append("kernel.shutdown")


@dataclass
class Harness:
    """Fake collaborators plus a record of what the run did with them."""

    log: list[str] = field(default_factory=list)
    servers: list[FakeServer] = field(default_factory=list)
    kernels: list[FakeKernel] = field(default_factory=list)
    headless: list[tuple[Backend, float]] = field(default_factory=list)
    runs: list[Run] = field(default_factory=list)
    start_error: Exception | None = None
    script: Script = lambda call: ok_result(call.index, f"ran {call.index}")

    def server_factory(self, responder: LLMResponder, /) -> FakeServer:
        server = FakeServer(self, responder)
        self.servers.append(server)
        return server

    def kernel_factory(
        self,
        *,
        python: str | None,
        cwd: Path | None,
        env_overrides: dict[str, str],
        env_remove: Iterable[str],
        extra_pythonpath: Sequence[Path],
    ) -> FakeKernel:
        kernel = FakeKernel(
            self,
            {
                "python": python,
                "cwd": cwd,
                "env_overrides": env_overrides,
                "env_remove": frozenset(env_remove),
                "extra_pythonpath": list(extra_pythonpath),
            },
        )
        self.kernels.append(kernel)
        return kernel

    def headless_factory(self, backend: Backend, /, *, timeout: float) -> LLMResponder:
        self.headless.append((backend, timeout))

        def answer(request: LLMRequest, /) -> str:
            return f"{backend.value} answers {request.provider.value}"

        return answer

    def make_run(
        self,
        options: RunOptions,
        *,
        session_mode: bool = True,
        terminal_input: InputResponder | None = None,
        on_cell: Callable[[CellResult], None] | None = None,
        on_cell_start: Callable[[int], None] | None = None,
        on_output: Callable[[int, CellOutput], None] | None = None,
    ) -> Run:
        run = Run(
            options,
            session_mode=session_mode,
            terminal_input=terminal_input,
            on_cell=on_cell,
            on_cell_start=on_cell_start,
            on_output=on_output,
            server_factory=self.server_factory,
            kernel_factory=self.kernel_factory,
            headless_factory=self.headless_factory,
        )
        self.runs.append(run)
        return run


@pytest.fixture
def harness() -> Iterator[Harness]:
    h = Harness()
    yield h
    for run in h.runs:
        run.stop()
    for run in h.runs:
        run.join(WAIT)


def options(
    notebook: Path = SIMPLE, backend: Backend = Backend.SESSION, **overrides: object
) -> RunOptions:
    base: dict[str, object] = {
        "notebook": notebook,
        "routes": resolve_routes({}, backend),
    }
    base.update(overrides)
    return RunOptions(**base)  # type: ignore[arg-type]  # test helper takes loose overrides


def finish(run: Run) -> RunState:
    run.start()
    return run.join(WAIT).state


# --- normal runs ------------------------------------------------------------------------


def test_runs_every_code_cell_and_releases_everything(harness: Harness) -> None:
    seen: list[int] = []
    run = harness.make_run(options(), on_cell=lambda result: seen.append(result.index))

    snapshot_state = finish(run)
    snapshot = run.snapshot()

    assert snapshot_state is RunState.DONE
    assert [c.index for c in snapshot.cells] == [1, 2, 3]
    assert seen == [1, 2, 3]
    assert snapshot.error is None
    assert snapshot.current_cell is None
    assert snapshot.pending == ()
    server, kernel = harness.servers[0], harness.kernels[0]
    assert (server.started, server.closed) == (1, 1)
    assert (kernel.started, kernel.shutdowns) == (1, 1)
    assert harness.log == ["kernel.shutdown", "server.close"]


def test_kernel_is_configured_from_options_and_server(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "x")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:1")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    run = harness.make_run(options(python="/opt/py", cwd=tmp_path, cell_timeout=42.0))

    finish(run)

    kernel = harness.kernels[0]
    assert kernel.kwargs["python"] == "/opt/py"
    assert kernel.kwargs["cwd"] == tmp_path
    env_remove = kernel.kwargs["env_remove"]
    assert isinstance(env_remove, frozenset)
    assert env_remove >= PROVIDER_ENV_VARS | {"LANGSMITH_API_KEY"}
    bypass = "127.0.0.1,localhost"
    assert kernel.kwargs["env_overrides"] == {
        **harness.servers[0].kernel_env(),
        "no_proxy": bypass,
        "NO_PROXY": bypass,
    }
    assert kernel.kwargs["extra_pythonpath"] == [colab_shim_path()]
    assert [call.timeout for call in kernel.calls] == [42.0, 42.0, 42.0]


def test_cwd_defaults_to_notebook_directory_and_shim_can_be_disabled(harness: Harness) -> None:
    run = harness.make_run(options(colab_shim=False, cell_timeout=None))

    finish(run)

    kernel = harness.kernels[0]
    assert kernel.kwargs["cwd"] == SIMPLE.parent
    assert kernel.kwargs["extra_pythonpath"] == []
    assert kernel.calls[0].timeout is None


def test_selected_cells_run_in_the_given_order(harness: Harness) -> None:
    run = harness.make_run(options(cells=(3, 1)))

    finish(run)

    assert [call.index for call in harness.kernels[0].calls] == [3, 1]
    assert [c.index for c in run.snapshot().cells] == [3, 1]


def test_install_lines_are_skipped_and_recorded(harness: Harness) -> None:
    run = harness.make_run(options(cells=(2,)))

    finish(run)

    call = harness.kernels[0].calls[0]
    assert not any(line.lstrip().startswith("!pip") for line in call.code.splitlines())
    assert "print('two')" in call.code
    assert run.snapshot().cells[0].skipped_lines == ("!pip install -q requests",)


def test_allow_installs_keeps_install_lines(harness: Harness) -> None:
    run = harness.make_run(options(cells=(2,), allow_installs=True))

    finish(run)

    assert "!pip install -q requests" in harness.kernels[0].calls[0].code
    assert run.snapshot().cells[0].skipped_lines == ()


def test_on_cell_exception_does_not_break_the_run(harness: Harness) -> None:
    def explode(result: CellResult) -> None:
        raise RuntimeError("observer failed")

    run = harness.make_run(options(), on_cell=explode)

    assert finish(run) is RunState.DONE
    assert len(run.snapshot().cells) == 3


def test_start_twice_is_rejected_and_thread_is_daemon(harness: Harness) -> None:
    run = harness.make_run(options())
    run.start()
    with pytest.raises(RuntimeError):
        run.start()
    run.join(WAIT)
    assert run._thread is not None
    assert run._thread.daemon


def test_incomplete_routes_are_rejected() -> None:
    bad = RunOptions(notebook=SIMPLE, routes={Provider.OPENAI: Backend.CLAUDE})
    with pytest.raises(RouteSpecError):
        Run(bad, session_mode=False)


# --- failures ---------------------------------------------------------------------------


@pytest.mark.parametrize("cells", [(0,), (99,)])
def test_bad_selection_ends_in_error_and_starts_nothing(
    harness: Harness, cells: tuple[int, ...]
) -> None:
    run = harness.make_run(options(cells=cells))

    state = finish(run)

    snapshot = run.snapshot()
    assert state is RunState.ERROR
    assert snapshot.error is not None
    assert str(cells[0]) in snapshot.error
    assert harness.servers == []
    assert harness.kernels == []
    assert snapshot.cells == ()


def test_missing_notebook_ends_in_error(harness: Harness, tmp_path: Path) -> None:
    run = harness.make_run(options(notebook=tmp_path / "missing.ipynb"))

    assert finish(run) is RunState.ERROR
    assert harness.kernels == []
    assert run.snapshot().error


def failing_second_cell(call: Call) -> CellResult:
    if call.index == 2:
        return CellResult(
            index=2,
            status=CellStatus.ERROR,
            error_name="ValueError",
            error_value="boom",
        )
    return ok_result(call.index)


def test_stop_on_error_ends_run_in_error_naming_the_cell(harness: Harness) -> None:
    harness.script = failing_second_cell
    run = harness.make_run(options(stop_on_error=True))

    state = finish(run)

    snapshot = run.snapshot()
    assert state is RunState.ERROR
    assert snapshot.error is not None
    assert "cell 2" in snapshot.error
    assert "ValueError: boom" in snapshot.error
    assert [c.index for c in snapshot.cells] == [1, 2]
    assert (harness.kernels[0].shutdowns, harness.servers[0].closed) == (1, 1)


@pytest.mark.parametrize("status", [CellStatus.TIMEOUT, CellStatus.CANCELLED])
def test_timeout_and_cancelled_cells_also_stop_the_run(
    harness: Harness, status: CellStatus
) -> None:
    harness.script = lambda call: CellResult(index=call.index, status=status)
    run = harness.make_run(options())

    assert finish(run) is RunState.ERROR
    assert f"cell 1 ended with status {status.value}" in (run.snapshot().error or "")


def test_continue_on_error_runs_every_cell_and_ends_done(harness: Harness) -> None:
    harness.script = failing_second_cell
    run = harness.make_run(options(stop_on_error=False))

    state = finish(run)

    snapshot = run.snapshot()
    assert state is RunState.DONE
    assert [c.status for c in snapshot.cells] == [CellStatus.OK, CellStatus.ERROR, CellStatus.OK]
    assert snapshot.error is None


def test_kernel_error_during_a_cell_ends_in_error(harness: Harness) -> None:
    def die(call: Call) -> CellResult:
        raise KernelError("the kernel stopped while a cell was running")

    harness.script = die
    run = harness.make_run(options())

    assert finish(run) is RunState.ERROR
    assert "kernel stopped" in (run.snapshot().error or "")
    assert (harness.kernels[0].shutdowns, harness.servers[0].closed) == (1, 1)


def test_kernel_start_failure_still_cleans_up(harness: Harness) -> None:
    harness.start_error = KernelError("cannot start the kernel")
    run = harness.make_run(options())

    assert finish(run) is RunState.ERROR
    assert "cannot start" in (run.snapshot().error or "")
    assert (harness.kernels[0].shutdowns, harness.servers[0].closed) == (1, 1)
    assert harness.log == ["kernel.shutdown", "server.close"]


def test_unexpected_exception_is_reported_and_cleaned_up(harness: Harness) -> None:
    def explode(call: Call) -> CellResult:
        raise ZeroDivisionError("oops")

    harness.script = explode
    run = harness.make_run(options())

    assert finish(run) is RunState.ERROR
    assert "ZeroDivisionError" in (run.snapshot().error or "")
    assert (harness.kernels[0].shutdowns, harness.servers[0].closed) == (1, 1)


# --- input policy -----------------------------------------------------------------------


def test_password_prompt_gets_the_token_without_asking_anyone(harness: Harness) -> None:
    answers: list[str] = []
    asked: list[InputRequest] = []

    def script(call: Call) -> CellResult:
        answers.append(call.on_input(InputRequest(new_request_id(), "API key: ", password=True)))
        return ok_result(call.index)

    harness.script = script

    def terminal(request: InputRequest, /) -> str:
        asked.append(request)
        return "typed"

    run = harness.make_run(options(cells=(1,)), session_mode=True, terminal_input=terminal)

    assert finish(run) is RunState.DONE
    assert answers == [TOKEN]
    assert asked == []
    assert run.snapshot().pending == ()


def test_the_token_is_removed_from_outputs_and_errors(harness: Harness) -> None:
    streamed: list[CellOutput] = []

    def script(call: Call) -> CellResult:
        output = CellOutput(
            OutputKind.RESULT,
            f"key={TOKEN}",
            data={"text/plain": f"key={TOKEN}", "application/json": {"keys": [TOKEN, 1]}},
        )
        assert call.on_output is not None
        call.on_output(output)
        return CellResult(
            call.index,
            CellStatus.ERROR,
            outputs=(output,),
            error_name="ValueError",
            error_value=f"bad key {TOKEN}",
        )

    harness.script = script
    run = harness.make_run(
        options(cells=(1,)), on_output=lambda _index, output: streamed.append(output)
    )

    assert finish(run) is RunState.ERROR
    snapshot = run.snapshot()
    expected = CellOutput(
        OutputKind.RESULT,
        f"key={REDACTED_TOKEN}",
        data={
            "text/plain": f"key={REDACTED_TOKEN}",
            "application/json": {"keys": [REDACTED_TOKEN, 1]},
        },
    )
    assert snapshot.cells[0].outputs == (expected,)
    assert streamed == [expected]
    assert snapshot.cells[0].error_value == f"bad key {REDACTED_TOKEN}"
    assert TOKEN not in (snapshot.error or "")


def test_the_token_is_removed_from_outputs_that_arrive_after_a_stop(harness: Harness) -> None:
    streamed: list[CellOutput] = []

    def script(call: Call) -> CellResult:
        output = CellOutput(OutputKind.STREAM, f"key={TOKEN}")
        with contextlib.suppress(RelayError):
            call.on_input(InputRequest(new_request_id(), "Name? "))
        assert call.on_output is not None
        call.on_output(output)
        return CellResult(call.index, CellStatus.CANCELLED, outputs=(output,))

    harness.script = script
    run = harness.make_run(
        options(cells=(1,)), on_output=lambda _index, output: streamed.append(output)
    )
    run.start()
    assert run.wait(WAIT).state is RunState.WAITING

    snapshot = run.stop()

    expected = CellOutput(OutputKind.STREAM, f"key={REDACTED_TOKEN}")
    assert streamed == [expected]
    assert snapshot.cells[0].outputs == (expected,)


def test_the_token_is_removed_from_a_kernel_error(harness: Harness) -> None:
    def script(call: Call) -> CellResult:
        raise KernelError(f"kernel died: OPENAI_API_KEY={TOKEN}")

    harness.script = script
    run = harness.make_run(options(cells=(1,)))
    assert finish(run) is RunState.ERROR
    assert run.snapshot().error == f"kernel died: OPENAI_API_KEY={REDACTED_TOKEN}"


def test_password_prompt_in_terminal_mode_gets_the_token(harness: Harness) -> None:
    answers: list[str] = []

    def script(call: Call) -> CellResult:
        answers.append(call.on_input(InputRequest(new_request_id(), "key", password=True)))
        return ok_result(call.index)

    harness.script = script
    run = harness.make_run(options(cells=(1,)), session_mode=False)

    assert finish(run) is RunState.DONE
    assert answers == [TOKEN]


def test_terminal_mode_input_goes_to_terminal_responder(harness: Harness) -> None:
    prompts: list[str] = []
    answers: list[str] = []

    def script(call: Call) -> CellResult:
        answers.append(call.on_input(InputRequest(new_request_id(), "Name? ")))
        return ok_result(call.index)

    harness.script = script

    def terminal(request: InputRequest, /) -> str:
        prompts.append(request.prompt)
        return "Ada"

    run = harness.make_run(options(cells=(3,)), session_mode=False, terminal_input=terminal)

    assert finish(run) is RunState.DONE
    assert prompts == ["Name? "]
    assert answers == ["Ada"]


def test_input_without_any_responder_cancels_the_cell(harness: Harness) -> None:
    errors: list[str] = []

    def script(call: Call) -> CellResult:
        try:
            call.on_input(InputRequest(new_request_id(), "Name? "))
        except RelayError as error:
            errors.append(str(error))
            return CellResult(index=call.index, status=CellStatus.CANCELLED)
        return ok_result(call.index)

    harness.script = script
    run = harness.make_run(options(cells=(3,)), session_mode=False)

    assert finish(run) is RunState.ERROR
    assert len(errors) == 1
    assert "no one can answer" in errors[0]


def test_session_mode_input_waits_for_respond(harness: Harness) -> None:
    answers: list[str] = []

    def script(call: Call) -> CellResult:
        answers.append(call.on_input(InputRequest(new_request_id(), "Name? ")))
        return ok_result(call.index)

    harness.script = script
    run = harness.make_run(options(cells=(3,)))
    run.start()

    snapshot = run.wait(WAIT)
    assert snapshot.state is RunState.WAITING
    assert [p.kind for p in snapshot.pending] == [PendingKind.INPUT]
    assert snapshot.current_cell == 3
    pending = snapshot.pending[0]
    assert pending.input_request is not None
    assert pending.input_request.prompt == "Name? "

    run.respond(pending.request_id, "Grace")
    final = run.join(WAIT)

    assert final.state is RunState.DONE
    assert answers == ["Grace"]


# --- relaying ---------------------------------------------------------------------------


def test_session_llm_request_makes_run_waiting_until_answered(harness: Harness) -> None:
    replies: list[str] = []

    def script(call: Call) -> CellResult:
        replies.append(call.responder(llm_request(Provider.ANTHROPIC)))
        return ok_result(call.index)

    harness.script = script
    run = harness.make_run(options(cells=(1,)))
    run.start()

    snapshot = run.wait(WAIT)
    assert snapshot.state is RunState.WAITING
    pending = snapshot.pending[0]
    assert pending.kind is PendingKind.LLM
    assert pending.llm_request is not None
    assert pending.llm_request.provider is Provider.ANTHROPIC

    run.respond(pending.request_id, "agent reply")
    final = run.join(WAIT)

    assert replies == ["agent reply"]
    assert final.state is RunState.DONE
    assert final.pending == ()
    assert [(e.provider, e.backend, e.ok) for e in final.relays] == [
        (Provider.ANTHROPIC, Backend.SESSION, True)
    ]


def test_headless_routes_answer_without_asking_the_conversation(harness: Harness) -> None:
    replies: list[str] = []

    def script(call: Call) -> CellResult:
        replies.append(call.responder(llm_request(Provider.OPENAI)))
        replies.append(call.responder(llm_request(Provider.GEMINI)))
        return ok_result(call.index)

    harness.script = script
    routes = resolve_routes({Provider.OPENAI: Backend.CODEX}, Backend.AGY)
    run = harness.make_run(
        RunOptions(notebook=SIMPLE, routes=routes, cells=(1,), headless_timeout=7.0)
    )

    assert finish(run) is RunState.DONE
    assert replies == ["codex answers openai", "agy answers gemini"]
    assert sorted(harness.headless, key=lambda item: item[0].value) == [
        (Backend.AGY, 7.0),
        (Backend.CODEX, 7.0),
    ]
    assert [(e.provider, e.backend) for e in run.snapshot().relays] == [
        (Provider.OPENAI, Backend.CODEX),
        (Provider.GEMINI, Backend.AGY),
    ]


def test_session_route_without_a_conversation_fails_with_relay_error(harness: Harness) -> None:
    errors: list[str] = []

    def script(call: Call) -> CellResult:
        try:
            call.responder(llm_request())
        except RelayError as error:
            errors.append(str(error))
            return CellResult(index=call.index, status=CellStatus.ERROR, error_name="RelayError")
        return ok_result(call.index)

    harness.script = script
    run = harness.make_run(options(cells=(1,)), session_mode=False)

    assert finish(run) is RunState.ERROR
    assert len(errors) == 1
    assert "session" in errors[0]
    assert [e.ok for e in run.snapshot().relays] == [False]


# --- state, wait and snapshot -----------------------------------------------------------


def test_wait_times_out_while_running_and_returns_early_when_done(harness: Harness) -> None:
    release = threading.Event()

    def script(call: Call) -> CellResult:
        assert release.wait(WAIT)
        return ok_result(call.index)

    harness.script = script
    run = harness.make_run(options(cells=(1,)))
    run.start()

    started = time.monotonic()
    snapshot = run.wait(0.2)
    assert snapshot.state is RunState.RUNNING
    assert snapshot.current_cell == 1
    assert 0.15 <= time.monotonic() - started < 5

    release.set()
    started = time.monotonic()
    assert run.wait(WAIT).state is RunState.DONE
    assert time.monotonic() - started < 5


def test_join_returns_the_final_snapshot_after_release(harness: Harness) -> None:
    run = harness.make_run(options())
    run.start()

    snapshot = run.join(WAIT)

    assert snapshot.state is RunState.DONE
    assert harness.servers[0].closed == 1


# --- stop -------------------------------------------------------------------------------


def blocking_input_script(harness: Harness, entered: threading.Event) -> Script:
    def script(call: Call) -> CellResult:
        entered.set()
        try:
            call.on_input(InputRequest(new_request_id(), "Name? "))
        except RelayError:
            harness.log.append("waiter.cancelled")
            return CellResult(index=call.index, status=CellStatus.CANCELLED)
        return ok_result(call.index)

    return script


def test_stop_while_pending_cancels_waiters_and_releases_everything(harness: Harness) -> None:
    entered = threading.Event()
    harness.script = blocking_input_script(harness, entered)
    run = harness.make_run(options(cells=(3,)))
    run.start()
    assert run.wait(WAIT).state is RunState.WAITING

    snapshot = run.stop()

    assert snapshot.state is RunState.STOPPED
    assert snapshot.pending == ()
    assert snapshot.error is None
    kernel, server = harness.kernels[0], harness.servers[0]
    assert kernel.interrupts == 1
    assert (kernel.shutdowns, server.closed) == (1, 1)
    assert "waiter.cancelled" in harness.log
    assert harness.log.index("kernel.shutdown") < harness.log.index("server.close")
    assert run._thread is not None
    assert not run._thread.is_alive()


def test_stop_is_idempotent(harness: Harness) -> None:
    entered = threading.Event()
    harness.script = blocking_input_script(harness, entered)
    run = harness.make_run(options(cells=(3,)))
    run.start()
    assert run.wait(WAIT).state is RunState.WAITING

    first = run.stop()
    second = run.stop()

    assert first.state is second.state is RunState.STOPPED
    assert (harness.kernels[0].shutdowns, harness.servers[0].closed) == (1, 1)


def test_stop_from_several_threads_releases_once(harness: Harness) -> None:
    entered = threading.Event()
    harness.script = blocking_input_script(harness, entered)
    run = harness.make_run(options(cells=(3,)))
    run.start()
    assert run.wait(WAIT).state is RunState.WAITING

    threads = [threading.Thread(target=run.stop) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)

    assert run.snapshot().state is RunState.STOPPED
    assert (harness.kernels[0].shutdowns, harness.servers[0].closed) == (1, 1)


def test_stop_after_done_keeps_done(harness: Harness) -> None:
    run = harness.make_run(options())
    assert finish(run) is RunState.DONE

    assert run.stop().state is RunState.DONE
    assert (harness.kernels[0].shutdowns, harness.servers[0].closed) == (1, 1)


def test_stop_before_start_starts_nothing(harness: Harness) -> None:
    run = harness.make_run(options())

    assert run.stop().state is RunState.STOPPED
    assert harness.servers == []
    assert harness.kernels == []


def test_stop_during_a_running_cell_interrupts_the_kernel(harness: Harness) -> None:
    in_cell = threading.Event()

    def script(call: Call) -> CellResult:
        in_cell.set()
        assert call.kernel.stopped.wait(WAIT)
        return CellResult(index=call.index, status=CellStatus.CANCELLED)

    harness.script = script
    run = harness.make_run(options(cells=(1,)))
    run.start()
    assert in_cell.wait(WAIT)

    snapshot = run.stop()

    kernel = harness.kernels[0]
    assert snapshot.state is RunState.STOPPED
    assert snapshot.error is None
    assert kernel.interrupts == 1
    assert kernel.shutdowns == 1


# --- respond ----------------------------------------------------------------------------


@pytest.mark.parametrize("session_mode", [True, False])
def test_respond_to_unknown_request_raises_key_error(harness: Harness, session_mode: bool) -> None:
    run = harness.make_run(options(), session_mode=session_mode)

    with pytest.raises(KeyError):
        run.respond("nope", "text")


# --- RunManager -------------------------------------------------------------------------


@pytest.fixture
def manager_harness(harness: Harness) -> Iterator[tuple[RunManager, Harness, threading.Event]]:
    release = threading.Event()

    def script(call: Call) -> CellResult:
        deadline = time.monotonic() + WAIT
        while not (release.is_set() or call.kernel.stopped.is_set()):
            if time.monotonic() > deadline:
                break
            time.sleep(0.01)
        return ok_result(call.index)

    harness.script = script
    manager = RunManager(
        max_active=2,
        keep_finished=2,
        run_factory=lambda opts: harness.make_run(opts, session_mode=True),
    )
    yield manager, harness, release
    release.set()
    manager.close()


def test_manager_rejects_runs_beyond_max_active(
    manager_harness: tuple[RunManager, Harness, threading.Event],
) -> None:
    manager, _, release = manager_harness
    first = manager.start(options(cells=(1,)))
    manager.start(options(cells=(1,)))

    with pytest.raises(LoopbackError, match="already active"):
        manager.start(options(cells=(1,)))

    manager.stop(first)
    manager.start(options(cells=(1,)))
    release.set()


def test_manager_enforces_max_active_across_threads(
    manager_harness: tuple[RunManager, Harness, threading.Event],
) -> None:
    manager, _, _ = manager_harness
    outcomes: list[str] = []
    lock = threading.Lock()

    def attempt() -> None:
        try:
            manager.start(options(cells=(1,)))
            result = "started"
        except LoopbackError:
            result = "rejected"
        with lock:
            outcomes.append(result)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)

    assert outcomes.count("started") == 2
    assert outcomes.count("rejected") == 6


def test_manager_forgets_oldest_finished_runs(harness: Harness) -> None:
    manager = RunManager(
        max_active=2,
        keep_finished=2,
        run_factory=lambda opts: harness.make_run(opts, session_mode=True),
    )
    ids = []
    for _ in range(5):
        run_id = manager.start(options(cells=(1,)))
        assert manager.wait(run_id, WAIT).state is RunState.DONE
        ids.append(run_id)
        harness.runs[-1].join(WAIT)

    for forgotten in ids[:2]:
        with pytest.raises(KeyError):
            manager.wait(forgotten, 0.0)
    for kept in ids[2:]:
        assert manager.wait(kept, 0.0).state is RunState.DONE
    manager.close()


def test_manager_unknown_ids_raise_key_error() -> None:
    manager = RunManager()
    with pytest.raises(KeyError):
        manager.wait("nope", 0.0)
    with pytest.raises(KeyError):
        manager.respond("nope", "req", "text")
    with pytest.raises(KeyError):
        manager.stop("nope")


def test_manager_respond_delegates_to_the_run(harness: Harness) -> None:
    answers: list[str] = []

    def script(call: Call) -> CellResult:
        answers.append(call.on_input(InputRequest(new_request_id(), "Name? ")))
        return ok_result(call.index)

    harness.script = script
    manager = RunManager(run_factory=lambda opts: harness.make_run(opts, session_mode=True))
    run_id = manager.start(options(cells=(3,)))

    snapshot = manager.wait(run_id, WAIT)
    assert snapshot.state is RunState.WAITING
    with pytest.raises(KeyError):
        manager.respond(run_id, "wrong-request", "x")
    manager.respond(run_id, snapshot.pending[0].request_id, "Linus")

    assert manager.wait(run_id, WAIT).state in (RunState.RUNNING, RunState.DONE)
    harness.runs[-1].join(WAIT)
    assert answers == ["Linus"]
    manager.close()


def test_manager_close_stops_every_run(
    manager_harness: tuple[RunManager, Harness, threading.Event],
) -> None:
    manager, harness, _ = manager_harness
    ids = [manager.start(options(cells=(1,))), manager.start(options(cells=(1,)))]
    assert wait_until(lambda: len(harness.kernels) == 2 and all(k.calls for k in harness.kernels))

    manager.close()

    for run_id in ids:
        assert manager.wait(run_id, 0.0).state is RunState.STOPPED
    assert [k.shutdowns for k in harness.kernels] == [1, 1]
    assert [s.closed for s in harness.servers] == [1, 1]


def test_default_run_factory_builds_session_mode_runs() -> None:
    run = _session_run(options())

    assert run._queue is not None
    with pytest.raises(KeyError):
        run.respond("nope", "x")


# --- end to end: real kernel and real endpoint -----------------------------------------

LLM_NOTEBOOK = FIXTURES / "llm_notebook.ipynb"
E2E_TIMEOUT = 180.0


def all_text(snapshot_cells: Sequence[CellResult]) -> str:
    return "\n".join(o.text for cell in snapshot_cells for o in cell.outputs)


def assert_notebook_outputs(cells: Sequence[CellResult], answer: Callable[[str], str]) -> None:
    text = all_text(cells)
    assert [c.status for c in cells] == [CellStatus.OK] * 6, text
    assert f"OPENAI: {answer('openai')}" in text
    assert f"ANTHROPIC: {answer('anthropic')}" in text
    assert f"GEMINI: {answer('gemini')}" in text
    assert "NAME: Ada" in text
    assert "GETPASS_IS_TOKEN: True" in text
    assert "USERDATA_IS_TOKEN: True" in text
    assert cells[0].skipped_lines == ("!pip install -q openai",)


@pytest.mark.e2e
def test_e2e_notebook_with_headless_responder() -> None:
    asked: list[str] = []

    def headless(backend: Backend, /, *, timeout: float) -> LLMResponder:
        def answer(request: LLMRequest, /) -> str:
            return f"{backend.value} says {request.provider.value}"

        return answer

    def terminal(request: InputRequest, /) -> str:
        asked.append(request.prompt)
        return "Ada"

    run = Run(
        options(LLM_NOTEBOOK, backend=Backend.CLAUDE, cell_timeout=E2E_TIMEOUT),
        session_mode=False,
        terminal_input=terminal,
        headless_factory=headless,
    )
    try:
        run.start()
        snapshot = run.join(E2E_TIMEOUT)
    finally:
        run.stop()

    assert snapshot.state is RunState.DONE, snapshot.error
    assert_notebook_outputs(snapshot.cells, lambda provider: f"claude says {provider}")
    assert asked == ["Your name? "]  # the getpass prompt never reached the terminal
    assert sorted(e.provider.value for e in snapshot.relays) == ["anthropic", "gemini", "openai"]
    assert all(e.backend is Backend.CLAUDE and e.ok for e in snapshot.relays)


@pytest.mark.e2e
def test_e2e_notebook_in_session_mode_answered_through_respond() -> None:
    answered: list[str] = []
    run = Run(
        options(LLM_NOTEBOOK, backend=Backend.SESSION, cell_timeout=E2E_TIMEOUT),
        session_mode=True,
    )
    deadline = time.monotonic() + E2E_TIMEOUT
    try:
        run.start()
        while time.monotonic() < deadline:
            snapshot = run.wait(1.0)
            if snapshot.state not in (RunState.RUNNING, RunState.WAITING):
                break
            for pending in snapshot.pending:
                if pending.llm_request is not None:
                    reply = f"session says {pending.llm_request.provider.value}"
                    answered.append(pending.llm_request.provider.value)
                else:
                    assert pending.input_request is not None
                    assert not pending.input_request.password
                    reply = "Ada"
                    answered.append("input")
                run.respond(pending.request_id, reply)
        snapshot = run.join(E2E_TIMEOUT)
    finally:
        run.stop()

    assert snapshot.state is RunState.DONE, snapshot.error
    assert_notebook_outputs(snapshot.cells, lambda provider: f"session says {provider}")
    assert sorted(answered) == ["anthropic", "gemini", "input", "openai"]
    assert all(e.backend is Backend.SESSION for e in snapshot.relays)


@pytest.mark.e2e
def test_e2e_session_route_in_a_terminal_run_fails_the_cell_with_relay_error() -> None:
    run = Run(
        options(LLM_NOTEBOOK, backend=Backend.SESSION, cells=(1,), cell_timeout=E2E_TIMEOUT),
        session_mode=False,
    )
    try:
        run.start()
        snapshot = run.join(E2E_TIMEOUT)
    finally:
        run.stop()

    assert snapshot.state is RunState.ERROR
    cell = snapshot.cells[0]
    assert cell.status is CellStatus.ERROR
    assert (
        "session mode needs the llm-loopback MCP server"
        in f"{cell.error_value}\n{all_text(snapshot.cells)}"
    )
    # The OpenAI SDK retries a 502, so more than one failed relay is expected.
    assert snapshot.relays
    assert not any(e.ok for e in snapshot.relays)


# --- observers, input failure reason and release order -------------------------------------


def test_observers_see_cell_start_outputs_and_result_in_order(harness: Harness) -> None:
    events: list[str] = []

    def script(call: Call) -> CellResult:
        assert call.on_output is not None
        call.on_output(CellOutput(OutputKind.STREAM, f"out {call.index}", stream_name="stdout"))
        return ok_result(call.index)

    harness.script = script
    run = harness.make_run(
        options(cells=(1, 2)),
        on_cell_start=lambda index: events.append(f"start {index}"),
        on_output=lambda index, output: events.append(f"output {index} {output.text}"),
        on_cell=lambda result: events.append(f"done {result.index}"),
    )

    assert finish(run) is RunState.DONE
    assert events == [
        "start 1",
        "output 1 out 1",
        "done 1",
        "start 2",
        "output 2 out 2",
        "done 2",
    ]


def test_cell_cancelled_by_an_input_failure_carries_the_reason(harness: Harness) -> None:
    def script(call: Call) -> CellResult:
        try:
            call.on_input(InputRequest(new_request_id(), "Name? "))
        except RelayError:
            return CellResult(index=call.index, status=CellStatus.CANCELLED)
        return ok_result(call.index)

    harness.script = script

    def closed(request: InputRequest, /) -> str:
        raise RelayError("input() needs a terminal: stdin is closed")

    run = harness.make_run(options(cells=(3,)), session_mode=False, terminal_input=closed)

    assert finish(run) is RunState.ERROR
    cell = run.snapshot().cells[0]
    assert cell.error_name == "RelayError"
    assert cell.error_value == "input() needs a terminal: stdin is closed"
    assert "stdin is closed" in (run.snapshot().error or "")


def test_release_closes_the_router_before_the_kernel_and_the_server(harness: Harness) -> None:
    observed: list[bool] = []

    def script(call: Call) -> CellResult:
        # A headless call in flight: it must be refused once the run is released.
        assert call.kernel.stopped.wait(WAIT)
        try:
            call.responder(llm_request())
        except RelayError as error:
            observed.append("run stopped" in str(error))
            harness.log.append("relay.refused")
        return CellResult(index=call.index, status=CellStatus.CANCELLED)

    harness.script = script
    run = harness.make_run(options(backend=Backend.CLAUDE, cells=(1,)), session_mode=False)
    run.start()
    assert wait_until(lambda: bool(harness.kernels and harness.kernels[0].calls))

    run.stop()

    assert observed == [True]
