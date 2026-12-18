"""Run notebook cells in a private Jupyter kernel.

`KernelSession` starts `python -m ipykernel_launcher` without installed kernelspecs, with
a private connection directory and IPython directory, and executes code through a
blocking client. `input()` requests go to a callback; timeouts and cancellation interrupt
the kernel instead of killing it, so later cells can still run.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Final, cast

import zmq
from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager
from jupyter_client.manager import KernelManager

from llm_loopback.contracts import (
    CellOutput,
    CellResult,
    CellStatus,
    InputRequest,
    InputResponder,
    JSONValue,
    KernelError,
    OutputKind,
    RelayError,
    new_request_id,
)

__all__ = ["KernelSession", "colab_shim_path"]

logger = logging.getLogger(__name__)

SHIMS_DIRNAME: Final = "kernel_shims"
_KERNEL_NAME: Final = "llm-loopback"
_POLL_SECONDS: Final = 0.05
_REPLY_TIMEOUT_SECONDS: Final = 15.0
_INTERRUPT_DRAIN_SECONDS: Final = 15.0
_INTERRUPT_RETRY_SECONDS: Final = 3.0
_KILL_WAIT_SECONDS: Final = 5.0
_PRIVATE_DIR_MODE: Final = 0o700
_PRIVATE_FILE_MODE: Final = 0o600
_STDERR_FILENAME: Final = "kernel.stderr"
_TCP_WARNING_MARKER: Final = "running over TCP without encryption"
_READY_POLL_SECONDS: Final = 1
_STDERR_TAIL_CHARS: Final = 2000
_STDERR_TAIL_BYTES: Final = 4 * _STDERR_TAIL_CHARS  # UTF-8 needs up to 4 bytes per character
_PYTHONPATH_ENV: Final = "PYTHONPATH"
_IPYTHONDIR_ENV: Final = "IPYTHONDIR"
_STDOUT: Final = "stdout"
_ANSI_RE: Final = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

OutputCallback = Callable[[CellOutput], None]


def colab_shim_path() -> Path:
    """Return the directory that holds the `google.colab` stand-in.

    Add it to the kernel's `PYTHONPATH` (for example through `extra_pythonpath`).
    """
    return Path(__file__).resolve().parent / SHIMS_DIRNAME


class _FixedSpecManager(KernelSpecManager):
    """Serve one in-memory kernelspec so no installed kernelspec is consulted."""

    def __init__(self, spec: KernelSpec) -> None:
        super().__init__()
        self._fixed_spec = spec

    def get_kernel_spec(self, kernel_name: str) -> KernelSpec:
        del kernel_name
        return self._fixed_spec


class KernelSession:
    """One Jupyter kernel that runs cells one after another and keeps their state.

    Use it as a context manager, or call `start` and `shutdown` yourself. `execute` is not
    re-entrant; `interrupt` and `shutdown` may be called from another thread.
    """

    def __init__(
        self,
        *,
        python: str | None = None,
        cwd: Path | None = None,
        env_overrides: Mapping[str, str] | None = None,
        env_remove: Iterable[str] = (),
        extra_pythonpath: Sequence[Path] = (),
        startup_timeout: float = 60.0,
    ) -> None:
        self._python = python or sys.executable
        self._cwd = cwd
        self._env_overrides = dict(env_overrides or {})
        self._env_remove = frozenset(env_remove)
        self._extra_pythonpath = tuple(extra_pythonpath)
        self._startup_timeout = startup_timeout
        self._manager: Any = None
        self._client: BlockingKernelClient | None = None
        self._private_dirs: list[Path] = []
        self._lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._stderr_path: Path | None = None
        self._started = False
        self._closed = False

    # --- lifecycle ---------------------------------------------------------------------

    def __enter__(self) -> KernelSession:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.shutdown()

    @property
    def pid(self) -> int | None:
        """Process id of the kernel, or None when it is not running."""
        manager = self._manager
        provisioner = getattr(manager, "provisioner", None) if manager is not None else None
        pid = getattr(provisioner, "pid", None)
        return pid if isinstance(pid, int) else None

    def start(self) -> None:
        """Start the kernel and wait until it answers.

        Raises:
            KernelError: The kernel cannot be launched or does not become ready in time.
        """
        with self._lock:
            if self._closed:
                raise KernelError("this kernel session was shut down; create a new one")
            if self._started:
                return
            self._started = True
        try:
            self._launch()
        except KernelError:
            self.shutdown()
            raise
        except Exception as error:
            # jupyter_client raises many unrelated types (RuntimeError, OSError, zmq errors);
            # whatever the cause, clean up and report one error type.
            report = self._stderr_report()
            self.shutdown()
            raise KernelError(f"cannot start the kernel: {error}{report}") from error

    def _launch(self) -> None:
        connection_dir = self._make_private_dir("llm-loopback-conn-")
        ipython_dir = self._make_private_dir("llm-loopback-ipython-")
        connection_file = connection_dir / "kernel.json"
        self._stderr_path = connection_dir / _STDERR_FILENAME

        spec = KernelSpec(
            argv=[
                self._python,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
                "--HistoryManager.enabled=False",
            ],
            name=_KERNEL_NAME,
            display_name=_KERNEL_NAME,
            language="python",
        )
        manager = KernelManager(
            kernel_name=_KERNEL_NAME,
            kernel_spec_manager=_FixedSpecManager(spec),
            connection_file=str(connection_file),
        )
        self._manager = manager
        env = self._build_env(ipython_dir)
        cwd = str(self._cwd) if self._cwd is not None else None
        # The kernel must never share our stdout: in MCP mode it carries the protocol.
        # Its stderr goes to a private file so startup failures can be reported.
        stderr_fd = os.open(
            self._stderr_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, _PRIVATE_FILE_MODE
        )
        try:
            with os.fdopen(stderr_fd, "wb") as stderr_file:
                manager.start_kernel(
                    env=env, cwd=cwd, stdout=subprocess.DEVNULL, stderr=stderr_file
                )
        except OSError as error:
            raise KernelError(f"cannot launch {self._python!r}: {error}") from error

        client = manager.client()
        self._client = client
        client.start_channels()
        self._wait_until_ready(manager, client)

    def _wait_until_ready(self, manager: Any, client: BlockingKernelClient) -> None:
        """Wait for the kernel to answer, failing at once if its process exits."""
        deadline = time.monotonic() + self._startup_timeout
        while True:
            exit_code = _process_exit_code(manager)
            if exit_code is not None:
                raise KernelError(
                    f"kernel exited with code {exit_code} during startup{self._stderr_report()}"
                )
            remaining = deadline - time.monotonic()
            try:
                client.wait_for_ready(timeout=max(1, min(_READY_POLL_SECONDS, int(remaining))))
            except RuntimeError as error:
                if time.monotonic() >= deadline or _process_exit_code(manager) is not None:
                    exit_code = _process_exit_code(manager)
                    reason = (
                        f"kernel exited with code {exit_code} during startup"
                        if exit_code is not None
                        else f"the kernel did not become ready within {self._startup_timeout:g} s"
                    )
                    raise KernelError(f"{reason}{self._stderr_report()}") from error
            else:
                return

    def _stderr_report(self) -> str:
        """Return the kernel's last stderr text formatted for an error message, or ''."""
        path = self._stderr_path
        if path is None:
            return ""
        try:
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - _STDERR_TAIL_BYTES))
                tail = stream.read().decode("utf-8", errors="replace")
        except OSError:
            return ""
        tail = _drop_startup_noise(tail)[-_STDERR_TAIL_CHARS:].strip()
        return f"\nkernel stderr (last {_STDERR_TAIL_CHARS} characters):\n{tail}" if tail else ""

    def _make_private_dir(self, prefix: str) -> Path:
        path = Path(tempfile.mkdtemp(prefix=prefix))
        path.chmod(_PRIVATE_DIR_MODE)
        self._private_dirs.append(path)
        return path

    def _build_env(self, ipython_dir: Path) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in self._env_remove}
        env.update(self._env_overrides)
        env[_IPYTHONDIR_ENV] = str(ipython_dir)
        if self._extra_pythonpath:
            parts = [str(path) for path in self._extra_pythonpath]
            existing = env.get(_PYTHONPATH_ENV)
            if existing:
                parts.append(existing)
            env[_PYTHONPATH_ENV] = os.pathsep.join(parts)
        return env

    def shutdown(self) -> None:
        """Stop the kernel and remove its temporary directories. Safe to call repeatedly."""
        # Held for the whole shutdown: a concurrent second caller waits here, then finds
        # `_closed` set and returns, so "no child process left" holds when any call returns.
        with self._shutdown_lock:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                client, manager = self._client, self._manager
                self._client = None
            if client is not None:
                client.stop_channels()
            if manager is not None:
                self._stop_kernel(manager)
            for path in self._private_dirs:
                shutil.rmtree(path, ignore_errors=True)
            self._private_dirs.clear()

    @staticmethod
    def _stop_kernel(manager: Any) -> None:
        try:
            manager.shutdown_kernel(now=False, restart=False)
        except Exception:
            # Shutdown is best effort and must never mask the caller's error. The kill
            # below handles every case where the kernel is still alive.
            logger.debug("graceful kernel shutdown failed", exc_info=True)
        deadline = time.monotonic() + _KILL_WAIT_SECONDS
        try:
            while manager.is_alive() and time.monotonic() < deadline:
                time.sleep(_POLL_SECONDS)
            if manager.is_alive():
                manager.shutdown_kernel(now=True)
        except Exception:
            logger.warning("forced kernel shutdown failed", exc_info=True)

    # --- execution ---------------------------------------------------------------------

    def interrupt(self) -> None:
        """Interrupt the running cell, like pressing Stop in a notebook."""
        manager = self._manager
        if manager is None or self._closed:
            return
        try:
            manager.interrupt_kernel()
        except (OSError, RuntimeError):
            logger.debug("interrupt failed", exc_info=True)

    def execute(
        self,
        code: str,
        *,
        index: int,
        on_input: InputResponder,
        on_output: OutputCallback | None = None,
        timeout: float | None = None,
    ) -> CellResult:
        """Run `code` and return its outputs.

        Args:
            code: The cell source.
            index: The notebook cell index recorded in the result.
            on_input: Called for each `input()` or `getpass()` prompt. It returns the text
                to send to the kernel, or raises `RelayError` to cancel the cell.
            on_output: Called with each output as it arrives. Stream outputs arrive in
                fragments; the result merges neighbouring fragments of one stream.
            timeout: Seconds the code may run. Time spent inside `on_input` does not
                count. None waits without limit.

        Returns:
            A result with status OK, ERROR, TIMEOUT or CANCELLED.

        Raises:
            KernelError: The kernel is not running, died, or ignored an interrupt.
        """
        client = self._client
        if client is None or self._closed:
            raise KernelError("the kernel is not running")
        run = _Execution(self, client, index, on_input, on_output, timeout)
        try:
            return run.run(code)
        except zmq.ZMQError as error:
            # The sockets were closed under us, which means shutdown() ran in another thread.
            raise KernelError("the kernel connection was closed during execution") from error
        except Exception as error:
            # jupyter_client can fail with other types (closed event loop, missing channel)
            # when shutdown() races with this call; report those as a KernelError too.
            if self._closed:
                raise KernelError("the kernel was shut down during execution") from error
            raise

    def _check_alive(self) -> None:
        manager = self._manager
        if self._closed or manager is None or not manager.is_alive():
            raise KernelError(f"the kernel stopped while a cell was running{self._stderr_report()}")


class _Execution:
    """State of one `KernelSession.execute` call."""

    def __init__(
        self,
        session: KernelSession,
        client: BlockingKernelClient,
        index: int,
        on_input: InputResponder,
        on_output: OutputCallback | None,
        timeout: float | None,
    ) -> None:
        self._session = session
        self._client = client
        self._index = index
        self._on_input = on_input
        self._on_output = on_output
        self._deadline = None if timeout is None else time.monotonic() + timeout
        self._outputs: list[CellOutput] = []
        self._clear_pending = False
        self._msg_id = ""

    def run(self, code: str) -> CellResult:
        client = self._client
        self._msg_id = client.execute(code, allow_stdin=True, stop_on_error=False)
        status = CellStatus.OK
        try:
            idle = self._pump()
        except _CellCancelledError:
            status = CellStatus.CANCELLED
            idle = self._interrupt_and_drain()
        except _CellTimeoutError:
            status = CellStatus.TIMEOUT
            idle = self._interrupt_and_drain()
        if not idle:
            raise KernelError("the kernel did not stop after an interrupt")

        reply = self._wait_reply()
        content = reply.get("content", {})
        execution_count = content.get("execution_count")
        error_name = content.get("ename") if content.get("status") == "error" else None
        error_value = content.get("evalue") if content.get("status") == "error" else None
        if status is CellStatus.OK and content.get("status") != "ok":
            status = CellStatus.ERROR
        if status is not CellStatus.OK and status is not CellStatus.ERROR:
            error_name = error_value = None
        return CellResult(
            index=self._index,
            status=status,
            outputs=tuple(self._merged_outputs()),
            execution_count=execution_count if isinstance(execution_count, int) else None,
            error_name=error_name if isinstance(error_name, str) else None,
            error_value=error_value if isinstance(error_value, str) else None,
        )

    # --- message loop ------------------------------------------------------------------

    def _pump(self) -> bool:
        """Handle messages until the cell is idle. Returns True when idle was seen."""
        while True:
            self._session._check_alive()
            if self._deadline is not None and time.monotonic() >= self._deadline:
                raise _CellTimeoutError
            self._handle_stdin()
            try:
                msg = self._client.get_iopub_msg(timeout=_POLL_SECONDS)
            except queue.Empty:
                continue
            if self._handle_iopub(msg):
                return True

    def _handle_stdin(self) -> None:
        try:
            msg = self._client.get_stdin_msg(timeout=0)
        except queue.Empty:
            return
        if msg["header"]["msg_type"] != "input_request":
            return
        content = msg["content"]
        request = InputRequest(
            request_id=new_request_id(),
            prompt=str(content.get("prompt", "")),
            password=bool(content.get("password", False)),
        )
        started = time.monotonic()
        try:
            answer = self._on_input(request)
        except RelayError as error:
            raise _CellCancelledError from error
        finally:
            if self._deadline is not None:
                self._deadline += time.monotonic() - started
        self._client.input(answer)

    def _handle_iopub(self, msg: Mapping[str, Any]) -> bool:
        if msg.get("parent_header", {}).get("msg_id") != self._msg_id:
            return False
        msg_type = msg["header"]["msg_type"]
        content = msg["content"]
        if msg_type == "status":
            return bool(content.get("execution_state") == "idle")
        if msg_type == "stream":
            self._emit(
                CellOutput(
                    kind=OutputKind.STREAM,
                    text=str(content.get("text", "")),
                    stream_name=str(content.get("name", _STDOUT)),
                )
            )
        elif msg_type in ("execute_result", "display_data"):
            data = cast("dict[str, JSONValue]", dict(content.get("data", {})))
            plain = data.get("text/plain", "")
            kind = OutputKind.RESULT if msg_type == "execute_result" else OutputKind.DISPLAY
            self._emit(CellOutput(kind=kind, text=_as_text(plain), data=data))
        elif msg_type == "error":
            traceback = "\n".join(_strip_ansi(str(line)) for line in content.get("traceback", []))
            self._emit(CellOutput(kind=OutputKind.ERROR, text=traceback))
        elif msg_type == "clear_output":
            if content.get("wait"):
                self._clear_pending = True
            else:
                self._outputs.clear()
        return False

    def _emit(self, output: CellOutput) -> None:
        if self._clear_pending:
            self._outputs.clear()
            self._clear_pending = False
        self._outputs.append(output)
        if self._on_output is not None:
            self._on_output(output)

    def _merged_outputs(self) -> list[CellOutput]:
        merged: list[CellOutput] = []
        for output in self._outputs:
            previous = merged[-1] if merged else None
            if (
                previous is not None
                and output.kind is OutputKind.STREAM
                and previous.kind is OutputKind.STREAM
                and previous.stream_name == output.stream_name
            ):
                merged[-1] = CellOutput(
                    kind=OutputKind.STREAM,
                    text=previous.text + output.text,
                    stream_name=output.stream_name,
                )
            else:
                merged.append(output)
        return merged

    # --- interrupt and reply -----------------------------------------------------------

    def _interrupt_and_drain(self) -> bool:
        """Interrupt the kernel and read messages until it is idle again."""
        self._session.interrupt()
        deadline = time.monotonic() + _INTERRUPT_DRAIN_SECONDS
        next_retry = time.monotonic() + _INTERRUPT_RETRY_SECONDS
        while time.monotonic() < deadline:
            self._session._check_alive()
            self._answer_stdin_with_empty_text()
            try:
                msg = self._client.get_iopub_msg(timeout=_POLL_SECONDS)
            except queue.Empty:
                # An interrupt that lands between two statements of a handler can be missed.
                if time.monotonic() >= next_retry:
                    next_retry = time.monotonic() + _INTERRUPT_RETRY_SECONDS
                    self._session.interrupt()
                continue
            if self._handle_iopub(msg):
                return True
        return False

    def _answer_stdin_with_empty_text(self) -> None:
        # A cell that catches the interrupt and asks again must not block the drain.
        try:
            msg = self._client.get_stdin_msg(timeout=0)
        except queue.Empty:
            return
        if msg["header"]["msg_type"] == "input_request":
            self._client.input("")

    def _wait_reply(self) -> dict[str, Any]:
        deadline = time.monotonic() + _REPLY_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            self._session._check_alive()
            try:
                reply = self._client.get_shell_msg(timeout=_POLL_SECONDS)
            except queue.Empty:
                continue
            if reply.get("parent_header", {}).get("msg_id") == self._msg_id:
                return reply
        raise KernelError("the kernel did not send an execute reply")


class _CellCancelledError(Exception):
    """Internal: `on_input` refused, so the cell must be cancelled."""


class _CellTimeoutError(Exception):
    """Internal: the cell ran past its timeout."""


def _process_exit_code(manager: Any) -> int | None:
    """Return the kernel process's exit code, or None while it runs or is unknown."""
    provisioner = getattr(manager, "provisioner", None)
    process = getattr(provisioner, "process", None)
    poll = getattr(process, "poll", None)
    code = poll() if callable(poll) else None
    return code if isinstance(code, int) else None


def _drop_startup_noise(text: str) -> str:
    """Remove the kernel's TCP-encryption warning and its indented continuation lines."""
    kept: list[str] = []
    skipping = False
    for line in text.splitlines():
        if _TCP_WARNING_MARKER in line:
            skipping = True
            continue
        if skipping and line[:1].isspace():
            continue
        skipping = False
        kept.append(line)
    return "\n".join(kept)


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _as_text(value: JSONValue) -> str:
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return value if isinstance(value, str) else ""
