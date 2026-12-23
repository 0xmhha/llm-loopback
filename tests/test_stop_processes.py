"""Stopping a run must end in-flight headless CLI processes, kernels and temp dirs.

Every test starts a real kernel and endpoint and a fake `claude` that hangs for 60 s, then
stops the run in one of the supported ways and checks that nothing is left behind.
"""

from __future__ import annotations

import asyncio
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from llm_loopback.contracts import Backend, RunOptions, RunState, resolve_routes
from llm_loopback.run import Run, RunManager

pytestmark = pytest.mark.e2e

FIXTURES = Path(__file__).parent / "fixtures" / "run"
OPENAI_CALL = FIXTURES / "openai_call.ipynb"
SLEEP_CELL = FIXTURES / "sleep_cell.ipynb"
INPUT_CELL = FIXTURES / "input_cell.ipynb"
FAKE_SLEEP = FIXTURES / "fake_claude_sleep.py"
STARTUP_TIMEOUT = 120.0
STOP_BUDGET = 15.0
ALL_CLAUDE = "openai=claude,anthropic=claude,gemini=claude"


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(predicate: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def read_pid(path: Path, timeout: float = STARTUP_TIMEOUT) -> int:
    assert wait_until(lambda: path.exists() and bool(path.read_text(encoding="utf-8")), timeout)
    return int(path.read_text(encoding="utf-8"))


class Sandbox:
    """A private temp directory, a fake `claude` that hangs, and the environment for them."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.temp = tmp_path / "tmp"
        self.temp.mkdir()
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        self.pid_file = tmp_path / "claude.pid"
        script = self.bin / "claude"
        script.write_text(
            f"#!{sys.executable}\n{FAKE_SLEEP.read_text(encoding='utf-8')}", encoding="utf-8"
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PATH"] = f"{self.bin}{os.pathsep}{env['PATH']}"
        env["PID_FILE"] = str(self.pid_file)
        env["TMPDIR"] = str(self.temp)
        return env

    def leftovers(self) -> list[str]:
        return sorted(path.name for path in self.temp.iterdir())

    def assert_clean(self, claude_pid: int) -> None:
        assert wait_until(lambda: not process_exists(claude_pid), 5), "fake claude is still alive"
        assert wait_until(lambda: self.leftovers() == [], 5), self.leftovers()


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sandbox:
    box = Sandbox(tmp_path)
    for key, value in box.env().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(tempfile, "tempdir", str(box.temp))
    return box


def headless_options() -> RunOptions:
    return RunOptions(
        notebook=OPENAI_CALL,
        routes=resolve_routes({}, Backend.CLAUDE),
        cell_timeout=120.0,
        headless_timeout=120.0,
    )


def handler_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if "process_request_thread" in t.name]


# --- in process -----------------------------------------------------------------------------


def test_run_stop_ends_the_in_flight_headless_process(sandbox: Sandbox) -> None:
    run = Run(headless_options(), session_mode=False)
    run.start()
    claude_pid = read_pid(sandbox.pid_file)

    started = time.monotonic()
    snapshot = run.stop()

    assert time.monotonic() - started < STOP_BUDGET
    assert snapshot.state is RunState.STOPPED
    sandbox.assert_clean(claude_pid)
    assert wait_until(lambda: handler_threads() == [], 10), handler_threads()
    assert run._thread is not None
    assert not run._thread.is_alive()


def test_run_manager_close_ends_the_in_flight_headless_process(sandbox: Sandbox) -> None:
    manager = RunManager(run_factory=lambda options: Run(options, session_mode=False))
    run_id = manager.start(headless_options())
    claude_pid = read_pid(sandbox.pid_file)

    started = time.monotonic()
    manager.close()

    assert time.monotonic() - started < STOP_BUDGET
    assert manager.wait(run_id, 0.0).state is RunState.STOPPED
    sandbox.assert_clean(claude_pid)
    assert wait_until(lambda: handler_threads() == [], 10), handler_threads()


# --- MCP over stdio -------------------------------------------------------------------------


def test_mcp_stop_run_ends_the_in_flight_headless_process(sandbox: Sandbox) -> None:
    async def scenario() -> float:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "llm_loopback", "mcp", "--root", str(FIXTURES), "--routes", ALL_CLAUDE],
            env=sandbox.env(),
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            started: Any = await session.call_tool(
                "run_notebook",
                {"path": "openai_call.ipynb", "wait_seconds": 1},
            )
            assert not started.is_error, started.content
            run_id = started.structured_content["run_id"]
            claude_pid = await asyncio.to_thread(read_pid, sandbox.pid_file)
            begin = time.monotonic()
            stopped: Any = await session.call_tool("stop_run", {"run_id": run_id})
            elapsed = time.monotonic() - begin
            assert not stopped.is_error, stopped.content
            assert stopped.structured_content["state"] == "stopped"
            await asyncio.to_thread(sandbox.assert_clean, claude_pid)
            return elapsed

    elapsed = asyncio.run(asyncio.wait_for(scenario(), STARTUP_TIMEOUT + 60))

    assert elapsed < STOP_BUDGET


# --- the terminal command, as a subprocess --------------------------------------------------


def start_cli(sandbox: Sandbox, notebook: Path, *extra: str) -> subprocess.Popen[str]:
    return subprocess.Popen(  # noqa: S603 - fixed argv built from test constants
        [sys.executable, "-m", "llm_loopback", "run", str(notebook), "--backend", "claude", *extra],
        env=sandbox.env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def read_until(process: subprocess.Popen[str], marker: str, timeout: float) -> str:
    """Read merged output until `marker` appears; fail if the process ends or time runs out."""
    assert process.stdout is not None
    seen: list[str] = []

    def reader() -> None:
        assert process.stdout is not None
        while char := process.stdout.read(1):
            seen.append(char)
            if marker in "".join(seen[-len(marker) - 1 :]):
                return

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    thread.join(timeout)
    text = "".join(seen)
    assert marker in text, text
    return text


def finish_cli(process: subprocess.Popen[str], timeout: float = STOP_BUDGET + 15) -> int:
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(10)
        raise


@pytest.mark.parametrize(
    ("signum", "expected_code"),
    [
        (signal.SIGINT, 130),
        (signal.SIGTERM, 128 + signal.SIGTERM),
        (signal.SIGHUP, 128 + signal.SIGHUP),
    ],
)
def test_cli_signal_stops_an_in_flight_headless_process(
    sandbox: Sandbox, signum: signal.Signals, expected_code: int
) -> None:
    process = start_cli(sandbox, OPENAI_CALL, "--headless-timeout", "120")
    try:
        claude_pid = read_pid(sandbox.pid_file)
        process.send_signal(signum)
        code = finish_cli(process)
    finally:
        if process.poll() is None:
            process.kill()

    assert code == expected_code
    sandbox.assert_clean(claude_pid)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_cli_signal_during_a_sleeping_cell_removes_kernel_temp_dirs(
    sandbox: Sandbox, signum: signal.Signals
) -> None:
    process = start_cli(sandbox, SLEEP_CELL)
    try:
        read_until(process, "sleeping", STARTUP_TIMEOUT)
        assert sandbox.leftovers()  # the kernel's private dirs exist while it runs
        process.send_signal(signum)
        code = finish_cli(process)
    finally:
        if process.poll() is None:
            process.kill()

    assert code == 128 + signum
    assert wait_until(lambda: sandbox.leftovers() == [], 5), sandbox.leftovers()


def test_cli_prints_cell_output_before_the_input_prompt(sandbox: Sandbox) -> None:
    process = start_cli(sandbox, INPUT_CELL)
    try:
        text = read_until(process, "who? ", STARTUP_TIMEOUT)
        assert process.stdin is not None
        process.stdin.write("Bob\n")
        process.stdin.close()
        rest = process.stdout.read() if process.stdout is not None else ""
        code = finish_cli(process)
    finally:
        if process.poll() is None:
            process.kill()

    output = text + rest
    assert code == 0, output
    assert output.index("before") < output.index("who? ") < output.index("after Bob")
    assert "1 cell run, 0 failed; run done" in output
    assert output.endswith("done\n")


def test_cli_closed_stdin_ends_the_cell_with_a_clear_reason(sandbox: Sandbox) -> None:
    completed = subprocess.run(  # noqa: S603 - fixed argv built from test constants
        [sys.executable, "-m", "llm_loopback", "run", str(INPUT_CELL), "--backend", "claude"],
        env=sandbox.env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT + 60,
        check=False,
    )

    assert completed.returncode == 1
    assert "RelayError: input() needs a terminal: stdin is closed" in completed.stdout
    assert "[0] cancelled" in completed.stdout
    assert "Traceback" not in completed.stderr
    assert sandbox.leftovers() == []
