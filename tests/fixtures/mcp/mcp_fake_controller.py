"""A scripted `RunController` for the MCP server tests."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from llm_loopback.contracts import (
    CellOutput,
    CellResult,
    CellStatus,
    InputRequest,
    LLMRequest,
    Message,
    OutputKind,
    Pending,
    PendingKind,
    Provider,
    RelayEvent,
    Role,
    RunOptions,
    RunSnapshot,
    RunState,
)

RUN_ID = "run-1"


def make_snapshot(
    notebook: Path,
    *,
    state: RunState = RunState.RUNNING,
    cells: Sequence[CellResult] = (),
    pending: Sequence[Pending] = (),
    relays: Sequence[RelayEvent] = (),
    current_cell: int | None = None,
    error: str | None = None,
    run_id: str = RUN_ID,
) -> RunSnapshot:
    """Build a snapshot with sensible defaults."""
    return RunSnapshot(
        run_id=run_id,
        state=state,
        notebook=notebook,
        current_cell=current_cell,
        cells=tuple(cells),
        pending=tuple(pending),
        relays=tuple(relays),
        error=error,
    )


def make_cell(index: int, text: str = "ok", *, status: CellStatus = CellStatus.OK) -> CellResult:
    """Build a finished cell with one stdout output."""
    return CellResult(
        index=index,
        status=status,
        outputs=(CellOutput(kind=OutputKind.STREAM, text=text, stream_name="stdout"),),
        execution_count=index + 1,
    )


def llm_pending(request_id: str = "req-1", created_at: float = 100.0) -> Pending:
    """Build a pending LLM request with tools and a response format."""
    request = LLMRequest(
        request_id=request_id,
        provider=Provider.OPENAI,
        model="gpt-4o-mini",
        messages=(
            Message(Role.SYSTEM, "Be brief."),
            Message(Role.USER, "Say hi"),
        ),
        params={"temperature": 0.2},
        tools=[{"type": "function"}],
        response_format={"type": "json_object"},
    )
    return Pending(
        request_id=request_id,
        kind=PendingKind.LLM,
        created_at=created_at,
        llm_request=request,
    )


def input_pending(request_id: str = "req-2", created_at: float = 100.0) -> Pending:
    """Build a pending input() request."""
    return Pending(
        request_id=request_id,
        kind=PendingKind.INPUT,
        created_at=created_at,
        input_request=InputRequest(request_id=request_id, prompt="Name? ", password=False),
    )


class FakeController:
    """Records calls and returns scripted snapshots.

    `wait` and `stop` pop the next scripted snapshot; the last one repeats. `start` fails
    with `start_error`, and `respond`/`wait`/`stop` fail with `KeyError` for any run id other
    than `RUN_ID`.
    """

    def __init__(
        self,
        snapshots: Sequence[RunSnapshot] = (),
        *,
        start_error: Exception | None = None,
    ) -> None:
        self.snapshots = list(snapshots)
        self.start_error = start_error
        self.started: list[RunOptions] = []
        self.waits: list[tuple[str, float]] = []
        self.responses: list[tuple[str, str, str]] = []
        self.stops: list[str] = []
        self.closed = False

    def _next(self) -> RunSnapshot:
        if len(self.snapshots) > 1:
            return self.snapshots.pop(0)
        return self.snapshots[0]

    def start(self, options: RunOptions) -> str:
        """Record the options and return the fixed run id."""
        if self.start_error is not None:
            raise self.start_error
        self.started.append(options)
        return RUN_ID

    def wait(self, run_id: str, timeout: float) -> RunSnapshot:
        """Record the wait and return the next snapshot."""
        self.waits.append((run_id, timeout))
        if run_id != RUN_ID:
            raise KeyError(run_id)
        return self._next()

    def respond(self, run_id: str, request_id: str, text: str) -> None:
        """Record the answer; unknown ids raise KeyError."""
        if run_id != RUN_ID or request_id.startswith("bad"):
            raise KeyError(request_id)
        self.responses.append((run_id, request_id, text))

    def stop(self, run_id: str) -> RunSnapshot:
        """Record the stop and return the next snapshot."""
        if run_id != RUN_ID:
            raise KeyError(run_id)
        self.stops.append(run_id)
        return self._next()

    def close(self) -> None:
        """Mark the controller closed."""
        self.closed = True
