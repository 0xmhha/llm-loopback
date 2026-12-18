"""Kernel integration tests. Each test starts a real Jupyter kernel."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from llm_loopback.contracts import (
    CellOutput,
    CellResult,
    CellStatus,
    InputRequest,
    InputResponder,
    KernelError,
    OutputKind,
    RelayError,
)
from llm_loopback.kernel import KernelSession, colab_shim_path

pytestmark = pytest.mark.kernel

CELL_TIMEOUT = 60.0
KERNEL_EXIT_WAIT = 10.0


def _no_input(request: InputRequest, /) -> str:
    raise AssertionError(f"unexpected input request: {request}")


def _run(
    session: KernelSession,
    code: str,
    *,
    on_input: InputResponder = _no_input,
    timeout: float | None = CELL_TIMEOUT,
    outputs: list[CellOutput] | None = None,
) -> CellResult:
    return session.execute(
        code,
        index=0,
        on_input=on_input,
        on_output=outputs.append if outputs is not None else None,
        timeout=timeout,
    )


def _text(result: CellResult, kind: OutputKind = OutputKind.STREAM) -> str:
    return "".join(o.text for o in result.outputs if o.kind is kind)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.fixture
def session() -> Iterator[KernelSession]:
    kernel = KernelSession(startup_timeout=CELL_TIMEOUT)
    try:
        kernel.start()
        yield kernel
    finally:
        kernel.shutdown()


# --- outputs ----------------------------------------------------------------------------


def test_print_and_result_outputs(session: KernelSession) -> None:
    seen: list[CellOutput] = []
    result = _run(
        session, "print('hello')\nprint('err', file=__import__('sys').stderr)\n6 * 7", outputs=seen
    )
    assert result.status is CellStatus.OK
    assert result.execution_count is not None
    assert [o.kind for o in result.outputs] == [
        OutputKind.STREAM,
        OutputKind.STREAM,
        OutputKind.RESULT,
    ]
    assert (result.outputs[0].stream_name, result.outputs[0].text) == ("stdout", "hello\n")
    assert (result.outputs[1].stream_name, result.outputs[1].text) == ("stderr", "err\n")
    assert result.outputs[2].text == "42"
    assert result.outputs[2].data["text/plain"] == "42"
    assert len(seen) >= 3  # on_output saw every output as it arrived


def test_display_output(session: KernelSession) -> None:
    result = _run(session, "from IPython.display import display, HTML\ndisplay(HTML('<b>x</b>'))")
    display = [o for o in result.outputs if o.kind is OutputKind.DISPLAY]
    assert len(display) == 1
    assert display[0].data["text/html"] == "<b>x</b>"
    assert "HTML" in display[0].text


def test_state_persists_between_cells(session: KernelSession) -> None:
    _run(session, "value = 5")
    assert _text(_run(session, "print(value + 1)")) == "6\n"


def test_exception_has_clean_traceback(session: KernelSession) -> None:
    result = _run(session, "def boom():\n    raise ValueError('bad value')\nboom()")
    assert result.status is CellStatus.ERROR
    assert (result.error_name, result.error_value) == ("ValueError", "bad value")
    errors = [o for o in result.outputs if o.kind is OutputKind.ERROR]
    assert len(errors) == 1
    assert "ValueError: bad value" in errors[0].text
    assert "boom" in errors[0].text
    assert "\x1b" not in errors[0].text
    assert _text(_run(session, "print('still alive')")) == "still alive\n"


def test_syntax_error_is_an_error_result(session: KernelSession) -> None:
    result = _run(session, "def (:")
    assert result.status is CellStatus.ERROR
    assert result.error_name == "SyntaxError"


def test_top_level_await(session: KernelSession) -> None:
    result = _run(session, "import asyncio\nawait asyncio.sleep(0)\nprint('awaited')")
    assert result.status is CellStatus.OK
    assert _text(result) == "awaited\n"


def test_clear_output_drops_earlier_outputs(session: KernelSession) -> None:
    code = "from IPython.display import clear_output\nprint('one')\nclear_output()\nprint('two')"
    assert _text(_run(session, code)) == "two\n"


# --- input ------------------------------------------------------------------------------


def test_input_is_relayed_with_prompt(session: KernelSession) -> None:
    requests: list[InputRequest] = []

    def on_input(request: InputRequest, /) -> str:
        requests.append(request)
        return "Ada"

    result = _run(session, "name = input('Your name? ')\nprint('hi', name)", on_input=on_input)
    assert result.status is CellStatus.OK
    assert _text(result) == "hi Ada\n"
    assert [(r.prompt, r.password) for r in requests] == [("Your name? ", False)]
    assert requests[0].request_id


def test_getpass_is_relayed_as_password(session: KernelSession) -> None:
    requests: list[InputRequest] = []

    def on_input(request: InputRequest, /) -> str:
        requests.append(request)
        return "placeholder-key"

    result = _run(
        session,
        "import getpass\nkey = getpass.getpass('API key: ')\nprint(key)",
        on_input=on_input,
    )
    assert result.status is CellStatus.OK
    assert _text(result) == "placeholder-key\n"
    assert [(r.prompt, r.password) for r in requests] == [("API key: ", True)]


def test_relay_error_cancels_the_cell_and_kernel_survives(session: KernelSession) -> None:
    def on_input(request: InputRequest, /) -> str:
        raise RelayError("stopped")

    result = _run(session, "input('?')\nprint('not reached')", on_input=on_input)
    assert result.status is CellStatus.CANCELLED
    assert "not reached" not in _text(result)
    assert _text(_run(session, "print('usable')")) == "usable\n"


def test_input_wait_does_not_count_toward_timeout(session: KernelSession) -> None:
    def slow_input(request: InputRequest, /) -> str:
        time.sleep(2.0)
        return "late"

    result = _run(session, "print(input('?'))", on_input=slow_input, timeout=1.0)
    assert result.status is CellStatus.OK
    assert _text(result) == "late\n"


# --- timeout ----------------------------------------------------------------------------


def test_timeout_interrupts_and_kernel_stays_usable(session: KernelSession) -> None:
    started = time.monotonic()
    result = _run(session, "import time\ntime.sleep(60)", timeout=1.0)
    assert result.status is CellStatus.TIMEOUT
    assert time.monotonic() - started < 30
    assert _text(_run(session, "print('after timeout')")) == "after timeout\n"


def test_interrupt_from_another_thread_ends_the_cell(session: KernelSession) -> None:
    timer = threading.Timer(1.0, session.interrupt)
    timer.start()
    try:
        result = _run(session, "import time\ntime.sleep(60)")
    finally:
        timer.cancel()
    assert result.status is CellStatus.ERROR
    assert result.error_name == "KeyboardInterrupt"


# --- environment ------------------------------------------------------------------------


def test_env_overrides_and_removals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOPBACK_TEST_REMOVED", "secret")
    monkeypatch.setenv("LOOPBACK_TEST_KEPT", "kept")
    with KernelSession(
        env_overrides={"LOOPBACK_TEST_SET": "value"},
        env_remove=["LOOPBACK_TEST_REMOVED", "LOOPBACK_TEST_MISSING"],
        startup_timeout=CELL_TIMEOUT,
    ) as kernel:
        result = _run(
            kernel,
            "import os\n"
            "print(os.environ.get('LOOPBACK_TEST_SET'))\n"
            "print(os.environ.get('LOOPBACK_TEST_KEPT'))\n"
            "print('LOOPBACK_TEST_REMOVED' in os.environ)",
        )
    assert _text(result) == "value\nkept\nFalse\n"


def test_ipythondir_is_private_and_removed(session: KernelSession) -> None:
    result = _run(session, "import os\nprint(os.environ['IPYTHONDIR'])")
    ipython_dir = Path(_text(result).strip())
    assert ipython_dir.is_dir()
    assert (ipython_dir.stat().st_mode & 0o777) == 0o700
    assert str(ipython_dir) != str(Path.home() / ".ipython")
    session.shutdown()
    assert not ipython_dir.exists()


def test_connection_file_directory_is_private_and_removed() -> None:
    kernel = KernelSession(startup_timeout=CELL_TIMEOUT)
    kernel.start()
    try:
        result = _run(kernel, "import ipykernel.connect as c\nprint(c.get_connection_file())")
        connection_file = Path(_text(result).strip())
        assert connection_file.exists()
        assert (connection_file.parent.stat().st_mode & 0o777) == 0o700
    finally:
        kernel.shutdown()
    assert not connection_file.parent.exists()


def test_cwd_is_applied(tmp_path: Path) -> None:
    with KernelSession(cwd=tmp_path, startup_timeout=CELL_TIMEOUT) as kernel:
        result = _run(kernel, "import os\nprint(os.getcwd())")
    assert Path(_text(result).strip()).resolve() == tmp_path.resolve()


def test_extra_pythonpath_is_importable_and_prepended(tmp_path: Path) -> None:
    (tmp_path / "loopback_probe.py").write_text("VALUE = 'from extra path'\n", encoding="utf-8")
    with KernelSession(extra_pythonpath=[tmp_path], startup_timeout=CELL_TIMEOUT) as kernel:
        result = _run(kernel, "import loopback_probe, os\nprint(loopback_probe.VALUE)")
    assert _text(result) == "from extra path\n"


def test_python_argument_selects_interpreter() -> None:
    with KernelSession(python=sys.executable, startup_timeout=CELL_TIMEOUT) as kernel:
        result = _run(kernel, "import sys\nprint(sys.executable)")
    assert _text(result).strip() == sys.executable


# --- Colab shim -------------------------------------------------------------------------


def test_colab_shim_path_points_at_packaged_files() -> None:
    shim = colab_shim_path()
    assert shim.name == "kernel_shims"
    assert (shim / "google" / "colab" / "userdata.py").is_file()
    assert (shim / "google" / "colab" / "drive.py").is_file()
    assert not (shim / "google" / "__init__.py").exists()


@pytest.fixture
def shim_session() -> Iterator[KernelSession]:
    kernel = KernelSession(
        env_overrides={"LOOPBACK_SECRET": "placeholder"},
        env_remove=["LOOPBACK_MISSING_SECRET"],
        extra_pythonpath=[colab_shim_path()],
        startup_timeout=CELL_TIMEOUT,
    )
    try:
        kernel.start()
        yield kernel
    finally:
        kernel.shutdown()


def test_colab_userdata_returns_env_value(shim_session: KernelSession) -> None:
    result = _run(
        shim_session,
        "from google.colab import userdata\nprint(userdata.get('LOOPBACK_SECRET'))",
    )
    assert _text(result) == "placeholder\n"


def test_colab_userdata_missing_secret_raises(shim_session: KernelSession) -> None:
    result = _run(
        shim_session,
        "from google.colab import userdata\nuserdata.get('LOOPBACK_MISSING_SECRET')",
    )
    assert result.status is CellStatus.ERROR
    assert result.error_name == "SecretNotFoundError"
    assert "LOOPBACK_MISSING_SECRET" in (result.error_value or "")


def test_colab_userdata_error_type_is_exposed(shim_session: KernelSession) -> None:
    result = _run(
        shim_session,
        "from google.colab import userdata\n"
        "try:\n"
        "    userdata.get('LOOPBACK_MISSING_SECRET')\n"
        "except userdata.SecretNotFoundError as error:\n"
        "    print('caught', isinstance(error, Exception))",
    )
    assert _text(result) == "caught True\n"


def test_colab_drive_mount_warns_and_returns_none(shim_session: KernelSession) -> None:
    result = _run(
        shim_session,
        "from google.colab import drive\nprint(drive.mount('/content/drive', force_remount=True))",
    )
    assert result.status is CellStatus.OK
    stdout = "".join(o.text for o in result.outputs if o.stream_name == "stdout")
    stderr = "".join(o.text for o in result.outputs if o.stream_name == "stderr")
    assert stdout == "None\n"
    assert "drive.mount" in stderr
    assert stderr.count("\n") == 1  # a one-line warning


def test_colab_shim_merges_with_installed_google_namespace(shim_session: KernelSession) -> None:
    result = _run(
        shim_session,
        "import google.genai\nfrom google.colab import userdata\nprint(google.genai.__name__)",
    )
    assert result.status is CellStatus.OK, result.outputs
    assert _text(result) == "google.genai\n"


def test_colab_module_is_absent_without_the_shim(session: KernelSession) -> None:
    result = _run(session, "import google.colab")
    assert result.status is CellStatus.ERROR
    assert result.error_name == "ModuleNotFoundError"


# --- shutdown and failures --------------------------------------------------------------


def test_shutdown_leaves_no_kernel_process_and_is_idempotent() -> None:
    kernel = KernelSession(startup_timeout=CELL_TIMEOUT)
    kernel.start()
    pid = kernel.pid
    assert pid is not None
    assert _pid_alive(pid)

    kernel.shutdown()
    deadline = time.monotonic() + KERNEL_EXIT_WAIT
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(pid)

    kernel.shutdown()  # second call is a no-op
    kernel.shutdown()
    assert kernel.pid is None or not _pid_alive(kernel.pid)


def test_shutdown_kills_a_busy_kernel() -> None:
    kernel = KernelSession(startup_timeout=CELL_TIMEOUT)
    kernel.start()
    pid = kernel.pid
    assert pid is not None
    runner = threading.Thread(
        target=lambda: _swallow(lambda: _run(kernel, "while True:\n    pass", timeout=None)),
        daemon=True,
    )
    runner.start()
    time.sleep(1.0)
    kernel.shutdown()
    runner.join(timeout=CELL_TIMEOUT)
    assert not runner.is_alive()
    deadline = time.monotonic() + KERNEL_EXIT_WAIT
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(pid)


def _swallow(call: Callable[[], object]) -> None:
    with contextlib.suppress(KernelError):
        call()


def test_context_manager_shuts_down() -> None:
    with KernelSession(startup_timeout=CELL_TIMEOUT) as kernel:
        pid = kernel.pid
        assert pid is not None
    deadline = time.monotonic() + KERNEL_EXIT_WAIT
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(pid)


def test_execute_before_start_or_after_shutdown_raises(session: KernelSession) -> None:
    fresh = KernelSession()
    with pytest.raises(KernelError, match="not running"):
        _run(fresh, "1")
    session.shutdown()
    with pytest.raises(KernelError, match="not running"):
        _run(session, "1")
    with pytest.raises(KernelError, match="shut down"):
        session.start()


def test_start_failure_raises_kernel_error(tmp_path: Path) -> None:
    kernel = KernelSession(python=str(tmp_path / "no-such-python"), startup_timeout=5.0)
    with pytest.raises(KernelError):
        kernel.start()
    kernel.shutdown()  # still safe after a failed start


def test_kernel_that_dies_raises_kernel_error(session: KernelSession) -> None:
    with pytest.raises(KernelError):
        _run(session, "import os\nos._exit(1)")


# --- parent stdout/stderr isolation and startup diagnostics ----------------------------

HARNESS_TIMEOUT = 180.0
_HARNESS = """
import subprocess, sys
from llm_loopback.contracts import CellStatus
from llm_loopback.kernel import KernelSession

CODE = '''
import os, subprocess, sys
os.write(1, b"FD1-LEAK\\\\n")
os.write(2, b"FD2-LEAK\\\\n")
subprocess.run(["echo", "SUBPROCESS-STDOUT-LEAK"], check=True)
subprocess.run(["sh", "-c", "echo SUBPROCESS-STDERR-LEAK >&2"], check=True)
print("plain print")
'''

def refuse(request):
    raise AssertionError("no input expected")

with KernelSession(startup_timeout=60) as kernel:
    result = kernel.execute(CODE, index=0, on_input=refuse, timeout=60)
assert result.status is CellStatus.OK, result
sys.stdout.write("HARNESS-OK\\n")
"""


def test_kernel_never_writes_to_the_parents_stdout_or_stderr(tmp_path: Path) -> None:
    script = tmp_path / "harness.py"
    script.write_text(_HARNESS, encoding="utf-8")
    completed = subprocess.run(  # noqa: S603  # fixed argv, trusted test script
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=HARNESS_TIMEOUT,
        check=False,
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "HARNESS-OK\n"
    # No fd-level output and no "running over TCP without encryption" startup warning.
    assert completed.stderr == ""


def test_kernel_stderr_file_is_private_and_removed(session: KernelSession) -> None:
    path = session._stderr_path
    assert path is not None
    assert (path.stat().st_mode & 0o777) == 0o600
    assert (path.parent.stat().st_mode & 0o777) == 0o700
    session.shutdown()
    assert not path.exists()


def _fake_python(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake-python"
    script.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    script.chmod(0o755)
    return str(script)


def test_bad_python_reports_the_kernel_stderr(tmp_path: Path) -> None:
    python = _fake_python(tmp_path, 'echo "boom: broken interpreter" >&2\nexit 3')
    kernel = KernelSession(python=python, startup_timeout=CELL_TIMEOUT)
    with pytest.raises(KernelError, match="boom: broken interpreter"):
        kernel.start()
    kernel.shutdown()


def test_stderr_report_keeps_only_the_last_2000_characters(tmp_path: Path) -> None:
    python = _fake_python(
        tmp_path, 'head -c 6000 /dev/zero | tr "\\0" x >&2\necho " END-MARKER" >&2\nexit 1'
    )
    kernel = KernelSession(python=python, startup_timeout=CELL_TIMEOUT)
    with pytest.raises(KernelError) as caught:
        kernel.start()
    message = str(caught.value)
    assert "END-MARKER" in message
    assert message.count("x") <= 2000
    kernel.shutdown()


def test_kernel_death_message_includes_stderr(session: KernelSession) -> None:
    with pytest.raises(KernelError, match="DYING-WORDS"):
        _run(session, "import os\nos.write(2, b'DYING-WORDS\\n')\nos._exit(1)")


# --- concurrent shutdown ----------------------------------------------------------------


def test_second_shutdown_waits_for_the_first_to_finish() -> None:
    kernel = KernelSession(startup_timeout=CELL_TIMEOUT)
    kernel.start()
    pid = kernel.pid
    assert pid is not None
    private_dirs = list(kernel._private_dirs)
    busy = threading.Thread(
        target=lambda: _swallow(lambda: _run(kernel, "while True:\n    pass", timeout=None)),
        daemon=True,
    )
    busy.start()
    time.sleep(1.0)
    first = threading.Thread(target=kernel.shutdown, daemon=True)
    first.start()
    deadline = time.monotonic() + KERNEL_EXIT_WAIT
    while not kernel._closed and time.monotonic() < deadline:
        time.sleep(0.01)
    assert kernel._closed
    assert first.is_alive()  # a busy kernel makes the first shutdown take seconds

    kernel.shutdown()  # second caller: must not return before the kernel is gone

    assert not _pid_alive(pid)
    assert all(not path.exists() for path in private_dirs)
    first.join(timeout=CELL_TIMEOUT)
    busy.join(timeout=CELL_TIMEOUT)
    assert not first.is_alive()
    assert not busy.is_alive()


# --- startup failures --------------------------------------------------------------------


def test_kernel_that_exits_during_startup_fails_fast_with_exit_code() -> None:
    kernel = KernelSession(python="/usr/bin/false", startup_timeout=60.0)
    started = time.monotonic()
    with pytest.raises(KernelError, match=r"kernel exited with code \d+ during startup"):
        kernel.start()
    assert time.monotonic() - started < 20.0
    kernel.shutdown()


def test_startup_error_tail_drops_the_tcp_warning(tmp_path: Path) -> None:
    python = _fake_python(
        tmp_path,
        'echo "[IPKernelApp] WARNING | Kernel is running over TCP without encryption. x" >&2\n'
        'echo "   indented continuation" >&2\n'
        'echo "real failure: ImportError" >&2\n'
        "exit 4",
    )
    kernel = KernelSession(python=python, startup_timeout=60.0)
    with pytest.raises(KernelError) as caught:
        kernel.start()
    message = str(caught.value)
    assert "code 4" in message
    assert "real failure: ImportError" in message
    assert "TCP" not in message
    assert "indented continuation" not in message
    kernel.shutdown()


# --- Colab userdata aliases --------------------------------------------------------------


@pytest.fixture
def google_key_session() -> Iterator[KernelSession]:
    kernel = KernelSession(
        env_overrides={"GOOGLE_API_KEY": "placeholder-google"},
        env_remove=["GEMINI_API_KEY", "ANTHROPIC_API_KEY"],
        extra_pythonpath=[colab_shim_path()],
        startup_timeout=CELL_TIMEOUT,
    )
    try:
        kernel.start()
        yield kernel
    finally:
        kernel.shutdown()


def test_userdata_gemini_key_falls_back_to_google_key(google_key_session: KernelSession) -> None:
    result = _run(
        google_key_session,
        "from google.colab import userdata\nprint(userdata.get('GEMINI_API_KEY'))",
    )
    assert _text(result) == "placeholder-google\n"


def test_userdata_explicit_gemini_key_wins_over_alias() -> None:
    with KernelSession(
        env_overrides={"GOOGLE_API_KEY": "from-google", "GEMINI_API_KEY": "from-gemini"},
        extra_pythonpath=[colab_shim_path()],
        startup_timeout=CELL_TIMEOUT,
    ) as kernel:
        result = _run(
            kernel, "from google.colab import userdata\nprint(userdata.get('GEMINI_API_KEY'))"
        )
    assert _text(result) == "from-gemini\n"


def test_userdata_other_unknown_names_are_not_aliased(google_key_session: KernelSession) -> None:
    result = _run(
        google_key_session,
        "from google.colab import userdata\nuserdata.get('ANTHROPIC_API_KEY')",
    )
    assert result.status is CellStatus.ERROR
    assert result.error_name == "SecretNotFoundError"
    assert "ANTHROPIC_API_KEY" in (result.error_value or "")


def test_userdata_notebook_access_error_exists(google_key_session: KernelSession) -> None:
    result = _run(
        google_key_session,
        "from google.colab import userdata\n"
        "try:\n"
        "    userdata.get('NOT_SET_ANYWHERE')\n"
        "except userdata.NotebookAccessError:\n"
        "    print('wrong handler')\n"
        "except userdata.SecretNotFoundError:\n"
        "    print('missing', issubclass(userdata.NotebookAccessError, Exception))",
    )
    assert _text(result) == "missing True\n"
