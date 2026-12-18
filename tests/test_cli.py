"""Tests for the command line: parsing, exit codes, output format and the fake-CLI run."""

from __future__ import annotations

import io
import json
import os
import stat
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar

import pytest

from llm_loopback import __version__, cli, mcp_server
from llm_loopback.contracts import (
    ROUTES_ENV,
    Backend,
    CellOutput,
    CellResult,
    CellStatus,
    InputRequest,
    OutputKind,
    Provider,
    RelayError,
    RunOptions,
    RunSnapshot,
    RunState,
)

FIXTURES = Path(__file__).parent / "fixtures" / "run"
SIMPLE = FIXTURES / "simple_notebook.ipynb"
LLM_NOTEBOOK = FIXTURES / "llm_notebook.ipynb"
FAKE_CLAUDE = FIXTURES / "fake_claude.py"
ALL_CLAUDE = ["--backend", "claude"]


# --- fake Run -----------------------------------------------------------------------------


class FakeRun:
    """Stands in for `run.Run`: replays scripted cell results and records its inputs."""

    created: ClassVar[list[FakeRun]] = []
    results: ClassVar[list[CellResult]] = []
    final_state: RunState = RunState.DONE
    final_error: str | None = None
    interrupt: bool = False

    def __init__(
        self,
        options: RunOptions,
        *,
        session_mode: bool,
        terminal_input: Callable[[InputRequest], str] | None = None,
        on_cell: Callable[[CellResult], None] | None = None,
        on_cell_start: Callable[[int], None] | None = None,
        on_output: Callable[[int, CellOutput], None] | None = None,
    ) -> None:
        self.on_cell_start = on_cell_start
        self.on_output = on_output
        self.options = options
        self.session_mode = session_mode
        self.terminal_input = terminal_input
        self.on_cell = on_cell
        self.started = False
        self.stopped = False
        FakeRun.created.append(self)

    def start(self) -> None:
        self.started = True
        for result in FakeRun.results:
            if self.on_cell_start is not None:
                self.on_cell_start(result.index)
            for output in result.outputs:
                if self.on_output is not None:
                    self.on_output(result.index, output)
            if self.on_cell is not None:
                self.on_cell(result)

    def join(self, timeout: float | None = None) -> RunSnapshot:
        if FakeRun.interrupt:
            raise KeyboardInterrupt
        return self._snapshot()

    def _snapshot(self) -> RunSnapshot:
        return RunSnapshot(
            run_id="r1",
            state=FakeRun.final_state,
            notebook=self.options.notebook,
            current_cell=None,
            cells=tuple(FakeRun.results),
            pending=(),
            relays=(),
            error=FakeRun.final_error,
        )

    def stop(self) -> RunSnapshot:
        self.stopped = True
        return self._snapshot()


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> type[FakeRun]:
    FakeRun.created = []
    FakeRun.results = [
        CellResult(1, CellStatus.OK, (CellOutput(OutputKind.STREAM, "one\n", "stdout"),)),
        CellResult(2, CellStatus.OK, (CellOutput(OutputKind.RESULT, "42"),)),
    ]
    FakeRun.final_state = RunState.DONE
    FakeRun.final_error = None
    FakeRun.interrupt = False
    monkeypatch.setattr(cli, "Run", FakeRun)
    monkeypatch.delenv(ROUTES_ENV, raising=False)
    return FakeRun


# --- parse_cell_indices -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1", (1,)),
        ("1,3,5-8", (1, 3, 5, 6, 7, 8)),
        (" 2 , 4-4 ", (2, 4)),
        ("3,1", (3, 1)),
        ("0", (0,)),
    ],
)
def test_parse_cell_indices(text: str, expected: tuple[int, ...]) -> None:
    assert cli.parse_cell_indices(text) == expected


@pytest.mark.parametrize("text", ["", "a", "1,,2", "8-5", "-1", "1-", "1-2-3", "1.5"])
def test_parse_cell_indices_rejects_bad_text(text: str) -> None:
    with pytest.raises(ValueError):
        cli.parse_cell_indices(text)


# --- general ------------------------------------------------------------------------------


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"llm-loopback {__version__}"


def test_command_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    assert "required" in capsys.readouterr().err


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "--help"]) == 0
    assert "--cells" in capsys.readouterr().out


# --- run: usage errors ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        ["--backend", "nosuch"],
        ["--route", "nosuch=claude", *ALL_CLAUDE],
        ["--route", "openai", *ALL_CLAUDE],
        ["--route", "openai=claude", "--route", "openai=codex", *ALL_CLAUDE],
        ["--cells", "x", *ALL_CLAUDE],
        ["--cells", "0", *ALL_CLAUDE],
        ["--cells", "99", *ALL_CLAUDE],
    ],
)
def test_run_usage_errors_exit_2(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    assert cli.main(["run", str(SIMPLE), *extra]) == 2

    assert fake_run.created == []
    captured = capsys.readouterr()
    assert captured.err.strip()
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_run_missing_notebook_exits_2(
    fake_run: type[FakeRun], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", str(tmp_path / "missing.ipynb"), *ALL_CLAUDE]) == 2

    assert fake_run.created == []
    assert "missing.ipynb" in capsys.readouterr().err


def test_provider_left_on_session_exits_2_naming_providers(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", str(SIMPLE), "--route", "openai=claude"]) == 2

    err = capsys.readouterr().err
    assert "no backend for anthropic, gemini;" in err
    assert "--backend" in err
    assert "--route" in err
    assert fake_run.created == []


def test_no_routes_at_all_exits_2(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", str(SIMPLE)]) == 2

    err = capsys.readouterr().err
    assert all(provider.value in err for provider in Provider)


def test_explicit_session_route_is_rejected(fake_run: type[FakeRun]) -> None:
    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE, "--route", "gemini=session"]) == 2


# --- run: route resolution and option mapping -----------------------------------------------


def test_environment_routes_are_the_default(
    fake_run: type[FakeRun], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROUTES_ENV, "openai=codex,anthropic=claude,gemini=agy")

    assert cli.main(["run", str(SIMPLE)]) == 0

    assert dict(fake_run.created[0].options.routes) == {
        Provider.OPENAI: Backend.CODEX,
        Provider.ANTHROPIC: Backend.CLAUDE,
        Provider.GEMINI: Backend.AGY,
    }


def test_backend_overrides_environment_and_route_overrides_backend(
    fake_run: type[FakeRun], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROUTES_ENV, "openai=agy,gemini=agy")

    code = cli.main(["run", str(SIMPLE), "--backend", "codex", "--route", "gemini=claude"])

    assert code == 0
    assert dict(fake_run.created[0].options.routes) == {
        Provider.OPENAI: Backend.CODEX,
        Provider.ANTHROPIC: Backend.CODEX,
        Provider.GEMINI: Backend.CLAUDE,
    }


def test_environment_fills_providers_the_flags_leave_out(
    fake_run: type[FakeRun], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROUTES_ENV, "gemini=agy")

    code = cli.main(["run", str(SIMPLE), "--route", "openai=claude", "--route", "anthropic=codex"])

    assert code == 0
    assert fake_run.created[0].options.routes[Provider.GEMINI] is Backend.AGY


def test_options_are_mapped_from_flags(fake_run: type[FakeRun]) -> None:
    code = cli.main(
        [
            "run",
            str(SIMPLE),
            *ALL_CLAUDE,
            "--cells",
            "1,3",
            "--python",
            "/opt/py",
            "--allow-installs",
            "--no-colab-shim",
            "--cell-timeout",
            "12.5",
            "--headless-timeout",
            "9",
            "--continue-on-error",
        ]
    )

    assert code == 0
    run = fake_run.created[0]
    assert run.started
    assert not run.session_mode
    assert isinstance(run.terminal_input, cli.TerminalInput)
    options = run.options
    assert options.notebook == SIMPLE
    assert options.cells == (1, 3)
    assert options.python == "/opt/py"
    assert options.allow_installs
    assert not options.colab_shim
    assert options.cell_timeout == 12.5
    assert options.headless_timeout == 9.0
    assert not options.stop_on_error


def test_default_options(fake_run: type[FakeRun]) -> None:
    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE]) == 0

    options = fake_run.created[0].options
    assert options.cells is None
    assert options.python is None
    assert not options.allow_installs
    assert options.colab_shim
    assert options.cell_timeout == 600.0
    assert options.stop_on_error


def test_cell_timeout_zero_means_no_limit(fake_run: type[FakeRun]) -> None:
    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE, "--cell-timeout", "0"]) == 0

    assert fake_run.created[0].options.cell_timeout is None


# --- run: output and exit codes -------------------------------------------------------------


def test_run_prints_each_cell_and_exits_zero(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE]) == 0

    captured = capsys.readouterr()
    assert captured.out == "[1] running\none\n[1] ok\n[2] running\n42\n[2] ok\n"
    assert "2 cells run, 0 failed; run done" in captured.err


def test_failed_cell_gives_exit_1_and_prints_the_error(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run.results = [
        CellResult(
            1,
            CellStatus.ERROR,
            (CellOutput(OutputKind.ERROR, "Traceback (most recent call last):\nValueError: boom"),),
            error_name="ValueError",
            error_value="boom",
        )
    ]
    fake_run.final_state = RunState.ERROR
    fake_run.final_error = "cell 1 ended with status error: ValueError: boom"

    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE]) == 1

    captured = capsys.readouterr()
    assert captured.out == (
        "[1] running\nTraceback (most recent call last):\nValueError: boom\n"
        "[1] error\nValueError: boom\n"
    )
    assert "cell 1 ended with status error" in captured.err


def test_done_run_with_a_failed_cell_still_exits_1(fake_run: type[FakeRun]) -> None:
    fake_run.results = [CellResult(1, CellStatus.TIMEOUT)]

    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE, "--continue-on-error"]) == 1


def test_run_error_without_failed_cells_exits_1(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run.results = []
    fake_run.final_state = RunState.ERROR
    fake_run.final_error = "cannot start the kernel"

    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE]) == 1

    assert "cannot start the kernel" in capsys.readouterr().err


def test_ctrl_c_stops_the_run_and_exits_130(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run.interrupt = True

    code = cli.main(["run", str(SIMPLE), *ALL_CLAUDE])

    assert code == 130
    assert fake_run.created[0].stopped
    assert "interrupted" in capsys.readouterr().err


def test_output_flag_writes_a_valid_executed_notebook(
    fake_run: type[FakeRun], tmp_path: Path
) -> None:
    destination = tmp_path / "out.ipynb"

    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE, "--output", str(destination)]) == 0

    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["nbformat"] == 4
    code_cells = [c for c in document["cells"] if c["cell_type"] == "code"]
    assert code_cells[0]["outputs"][0]["text"] == ["one\n"]
    assert code_cells[1]["outputs"][0]["output_type"] == "execute_result"


def test_output_is_written_even_when_a_cell_failed(fake_run: type[FakeRun], tmp_path: Path) -> None:
    fake_run.results = [CellResult(1, CellStatus.ERROR, error_name="X", error_value="y")]
    fake_run.final_state = RunState.ERROR
    destination = tmp_path / "out.ipynb"

    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE, "--output", str(destination)]) == 1

    assert destination.exists()


def test_unwritable_output_exits_1(
    fake_run: type[FakeRun], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["run", str(SIMPLE), *ALL_CLAUDE, "--output", str(tmp_path)])

    assert code == 1
    assert "cannot write" in capsys.readouterr().err


def test_cell_printer_streams_output_and_closes_the_cell(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = cli.CellPrinter()
    result = CellResult(
        3,
        CellStatus.OK,
        skipped_lines=("!pip install x",),
    )

    printer.start(3)
    printer.output(3, CellOutput(OutputKind.STREAM, "no newline", "stdout"))
    printer.output(3, CellOutput(OutputKind.DISPLAY, "<Figure>"))
    printer.output(3, CellOutput(OutputKind.STREAM, "", "stdout"))
    printer.done(result)
    printer.start(4)
    printer.done(CellResult(4, CellStatus.CANCELLED, error_name="RelayError", error_value="why"))

    assert capsys.readouterr().out == (
        "[3] running\nno newline\n<Figure>\n(skipped) !pip install x\n[3] ok\n"
        "[4] running\n[4] cancelled\nRelayError: why\n"
    )


# --- terminal input -------------------------------------------------------------------------


def test_terminal_input_prompts_on_stderr_style_stream_and_reads_a_line() -> None:
    stdin = io.StringIO("Ada\nsecond\n")
    prompts = io.StringIO()
    responder = cli.TerminalInput(stdin, prompts)

    assert responder(InputRequest("1", "Name? ")) == "Ada"
    assert responder(InputRequest("2", "Again? ")) == "second"
    assert prompts.getvalue() == "Name? \nAgain? \n"


def test_terminal_input_uses_stderr_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("typed\r\n"))

    assert cli.TerminalInput()(InputRequest("1", "Prompt: ")) == "typed"

    captured = capsys.readouterr()
    assert captured.err == "Prompt: \n"
    assert captured.out == ""


def test_terminal_input_without_stdin_raises_relay_error() -> None:
    responder = cli.TerminalInput(io.StringIO(""), io.StringIO())

    with pytest.raises(RelayError, match="input\\(\\) needs a terminal: stdin is closed"):
        responder(InputRequest("1", "Name? "))


# --- inspect --------------------------------------------------------------------------------


def test_inspect_prints_a_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["inspect", str(SIMPLE)]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["#", "type", "flags", "first", "line"]
    assert lines[1].split(maxsplit=3)[:2] == ["0", "markdown"]
    assert "print('one')" in lines[2]
    assert "install" in lines[3]
    assert "input" in lines[4]
    assert len(lines) == 5


def test_inspect_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["inspect", str(SIMPLE), "--json"]) == 0

    cells = json.loads(capsys.readouterr().out)
    assert [c["index"] for c in cells] == [0, 1, 2, 3]
    assert cells[0]["cell_type"] == "markdown"
    assert cells[2]["installs"] is True
    assert cells[3]["uses_input"] is True
    assert cells[1]["first_line"] == "print('one')"
    assert set(cells[0]) == {
        "index",
        "cell_type",
        "first_line",
        "calls_llm",
        "uses_input",
        "installs",
    }


def test_inspect_flags_llm_cells(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["inspect", str(LLM_NOTEBOOK), "--json"]) == 0

    cells = json.loads(capsys.readouterr().out)
    assert [c["index"] for c in cells if c["calls_llm"]][:3] == [1, 2, 3]


def test_inspect_missing_notebook_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["inspect", str(tmp_path / "missing.ipynb")]) == 2
    assert "error:" in capsys.readouterr().err


# --- mcp ------------------------------------------------------------------------------------


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_serve(
        *,
        root: Path,
        default_routes: Mapping[Provider, Backend],
        default_python: str | None = None,
    ) -> None:
        calls.append(
            {
                "root": root,
                "default_routes": dict(default_routes),
                "default_python": default_python,
            }
        )

    monkeypatch.setattr(mcp_server, "serve", fake_serve)
    monkeypatch.delenv(ROUTES_ENV, raising=False)
    return calls


def test_mcp_passes_root_and_routes_and_prints_nothing(
    served: list[dict[str, object]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["mcp", "--root", str(tmp_path), "--routes", "openai=codex,gemini=agy"])

    assert code == 0
    assert served == [
        {
            "root": tmp_path.resolve(),
            "default_routes": {Provider.OPENAI: Backend.CODEX, Provider.GEMINI: Backend.AGY},
            "default_python": None,
        }
    ]
    assert capsys.readouterr().out == ""


def test_mcp_defaults_to_cwd_and_environment_routes(
    served: list[dict[str, object]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(ROUTES_ENV, "anthropic=claude")

    assert cli.main(["mcp"]) == 0

    assert served[0]["root"] == tmp_path.resolve()
    assert served[0]["default_routes"] == {Provider.ANTHROPIC: Backend.CLAUDE}
    assert capsys.readouterr().out == ""


def test_mcp_rejects_bad_routes_and_bad_root(
    served: list[dict[str, object]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["mcp", "--routes", "nonsense"]) == 2
    assert cli.main(["mcp", "--root", str(tmp_path / "missing")]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err
    assert served == []


# --- config ---------------------------------------------------------------------------------


def test_config_claude_code(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "claude-code"]) == 0

    out = capsys.readouterr().out
    assert "claude mcp add llm-loopback -- llm-loopback mcp" in out
    assert "--routes" in out


def test_config_codex(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "codex"]) == 0

    out = capsys.readouterr().out
    assert "~/.codex/config.toml" in out
    assert "[mcp_servers.llm-loopback]" in out
    assert 'command = "llm-loopback"' in out
    assert 'args = ["mcp"]' in out
    assert "--routes" in out


def test_config_antigravity(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "antigravity"]) == 0

    out = capsys.readouterr().out
    assert "agy mcp add llm-loopback llm-loopback mcp" in out
    assert "mcpServers" in out
    start = out.index("{")
    entry = json.loads(out[start : out.index("\n\n", start)])
    assert entry == {"mcpServers": {"llm-loopback": {"command": "llm-loopback", "args": ["mcp"]}}}
    assert "--routes" in out


def test_config_rejects_unknown_client(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "vim"]) == 2
    assert "invalid choice" in capsys.readouterr().err


# --- python -m ------------------------------------------------------------------------------


def test_dunder_main_exits_with_the_command_status(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    monkeypatch.setattr(sys, "argv", ["llm-loopback", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("llm_loopback", run_name="__main__")
    assert exit_info.value.code == 0


# --- end to end with a fake `claude` on PATH --------------------------------------------------


def install_fake_claude(directory: Path) -> None:
    directory.mkdir()
    script = directory / "claude"
    body = FAKE_CLAUDE.read_text(encoding="utf-8")
    script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.mark.e2e
def test_run_command_end_to_end_with_fake_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bin_dir = tmp_path / "bin"
    install_fake_claude(bin_dir)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv(ROUTES_ENV, raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO("Ada\n"))
    destination = tmp_path / "out.ipynb"

    code = cli.main(["run", str(LLM_NOTEBOOK), "--backend", "claude", "--output", str(destination)])

    captured = capsys.readouterr()
    assert code == 0, captured.err
    for expected in (
        "OPENAI: fake answer",
        "ANTHROPIC: fake answer",
        "GEMINI: fake answer",
        "NAME: Ada",
        "GETPASS_IS_TOKEN: True",
        "USERDATA_IS_TOKEN: True",
    ):
        assert expected in captured.out
    assert "[1] ok" in captured.out
    assert "(skipped) !pip install -q openai" in captured.out
    assert "Your name? " in captured.err
    assert "API key" not in captured.err

    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["nbformat"] == 4
    code_cells = [c for c in document["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    printed = "".join("".join(out.get("text", [])) for c in code_cells for out in c["outputs"])
    assert "OPENAI: fake answer" in printed
    assert all(c["execution_count"] for c in code_cells)


# --- timeouts, summary, --python ------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        ["--cell-timeout", "-1"],
        ["--cell-timeout", "nan"],
        ["--cell-timeout", "abc"],
        ["--headless-timeout", "0"],
        ["--headless-timeout", "-5"],
        ["--headless-timeout", "inf"],
    ],
)
def test_bad_timeouts_exit_2(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE, *extra]) == 2

    assert fake_run.created == []
    assert capsys.readouterr().err.strip()


def test_summary_uses_the_singular_for_one_cell(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run.results = fake_run.results[:1]

    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE]) == 0

    assert "1 cell run, 0 failed; run done" in capsys.readouterr().err


def test_summary_starts_on_a_new_line_after_unfinished_output(
    fake_run: type[FakeRun], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run.results = [
        CellResult(1, CellStatus.OK, (CellOutput(OutputKind.STREAM, "tail", "stdout"),))
    ]

    assert cli.main(["run", str(SIMPLE), *ALL_CLAUDE]) == 0

    captured = capsys.readouterr()
    assert captured.out == "[1] running\ntail\n[1] ok\n"


def test_mcp_python_is_passed_to_serve(
    served: list[dict[str, object]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["mcp", "--root", str(tmp_path), "--python", sys.executable]) == 0

    assert served[0]["default_python"] == sys.executable
    assert capsys.readouterr().out == ""


def test_mcp_python_resolves_a_bare_name_on_path(
    served: list[dict[str, object]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = tmp_path / "bin" / "mypython"
    link.parent.mkdir()
    link.symlink_to(sys.executable)
    monkeypatch.setenv("PATH", str(link.parent))

    assert cli.main(["mcp", "--root", str(tmp_path), "--python", "mypython"]) == 0

    assert served[0]["default_python"] == str(link)


def test_mcp_python_defaults_to_none(served: list[dict[str, object]], tmp_path: Path) -> None:
    assert cli.main(["mcp", "--root", str(tmp_path)]) == 0

    assert served[0]["default_python"] is None


def test_mcp_python_must_be_an_executable_file(
    served: list[dict[str, object]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = tmp_path / "not-executable"
    plain.write_text("x", encoding="utf-8")
    plain.chmod(0o644)

    for bad in (str(tmp_path / "missing"), str(plain), str(tmp_path)):
        assert cli.main(["mcp", "--root", str(tmp_path), "--python", bad]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("error:") == 3
    assert served == []


@pytest.mark.parametrize("client", ["claude-code", "codex", "antigravity"])
def test_config_mentions_the_python_argument(
    client: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["config", client]) == 0

    out = capsys.readouterr().out
    assert "--python" in out
    assert "--routes" in out
