"""Command line interface: `run`, `inspect`, `mcp` and `config`.

`main` returns an exit code instead of exiting, so tests can call it directly. Errors go to
stderr as one line; expected failures never print a traceback. The `mcp` command writes
nothing to stdout because stdout is the MCP transport.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import signal
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from types import FrameType
from typing import Final, TextIO

from llm_loopback import __version__
from llm_loopback.contracts import (
    ROUTES_ENV,
    Backend,
    CellOutput,
    CellResult,
    CellStatus,
    InputRequest,
    LoopbackError,
    OutputKind,
    Provider,
    RelayError,
    RunOptions,
    RunState,
    parse_backend,
    parse_routes,
    resolve_routes,
)
from llm_loopback.notebook import (
    CellSummary,
    load_notebook,
    select_cells,
    summarize,
    write_executed_notebook,
)
from llm_loopback.run import Run

__all__ = ["TerminalInput", "main", "parse_cell_indices"]

PROG: Final = "llm-loopback"
EXIT_OK: Final = 0
EXIT_FAILED: Final = 1
EXIT_USAGE: Final = 2
EXIT_INTERRUPTED: Final = 130
EXIT_SIGNAL_BASE: Final = 128
DEFAULT_CELL_TIMEOUT: Final = 600.0
DEFAULT_HEADLESS_TIMEOUT: Final = 300.0
POLL_SECONDS: Final = 0.25
MCP_SERVER_NAME: Final = "llm-loopback"
CLIENTS: Final = ("claude-code", "codex", "antigravity")
ROUTES_EXAMPLE: Final = "openai=codex,gemini=agy"

_TABLE_HEADERS: Final = ("#", "type", "flags", "first line")


def _print_err(message: str) -> None:
    sys.stderr.write(f"{message}\n")


def _print_out(message: str) -> None:
    sys.stdout.write(f"{message}\n")


# --- cell selection ---------------------------------------------------------------------


def parse_cell_indices(text: str) -> tuple[int, ...]:
    """Parse a cell selection such as `1,3,5-8` into indices, in the order given.

    Raises:
        ValueError: The text is empty, has a bad item or a reversed range.
    """
    indices: list[int] = []
    for raw_item in text.split(","):
        item = raw_item.strip()
        if not item:
            raise ValueError(f"empty item in cell selection {text!r}")
        first, dash, last = item.partition("-")
        try:
            start = int(first)
            end = int(last) if dash else start
        except ValueError:
            raise ValueError(f"{item!r} is not a cell number or a range like 5-8") from None
        if start < 0 or end < start:
            raise ValueError(f"{item!r} is not a valid cell number or range")
        indices.extend(range(start, end + 1))
    return tuple(indices)


def _non_negative_seconds(text: str) -> float:
    value = _seconds(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative (use 0 for no limit)")
    return value


def _positive_seconds(text: str) -> float:
    value = _seconds(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be a finite number of seconds")
    return value


def _cells_argument(text: str) -> tuple[int, ...]:
    try:
        return parse_cell_indices(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


STDIN_CLOSED_MESSAGE: Final = "input() needs a terminal: stdin is closed"


def _is_terminal(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


# --- terminal input ---------------------------------------------------------------------


class TerminalInput:
    """Answer `input()` prompts by reading a line from the terminal.

    Password prompts never reach this class: the run answers them itself.
    """

    def __init__(self, stdin: TextIO | None = None, prompt_stream: TextIO | None = None) -> None:
        """Create a responder.

        Args:
            stdin: Where to read answers. None uses `sys.stdin` at call time.
            prompt_stream: Where to print prompts. None uses `sys.stderr` at call time.
        """
        self._stdin = stdin
        self._prompt_stream = prompt_stream

    def __call__(self, request: InputRequest, /) -> str:
        """Print the prompt to stderr and return one line from stdin.

        Raises:
            RelayError: Standard input is closed.
        """
        out = self._prompt_stream if self._prompt_stream is not None else sys.stderr
        source = self._stdin if self._stdin is not None else sys.stdin
        out.write(request.prompt)
        out.flush()
        line = source.readline()
        if not line:
            out.write("\n")
            out.flush()
            raise RelayError(STDIN_CLOSED_MESSAGE)
        if not _is_terminal(source):
            # A terminal echoes the Enter key; piped input does not, so end the prompt line.
            out.write("\n")
            out.flush()
        return line.rstrip("\r\n")


# --- cell printing ----------------------------------------------------------------------


class CellPrinter:
    """Print a run's cells to stdout as they happen.

    Each cell gets a `[N] running` line, its output as it arrives, and a closing
    `[N] status` line. Errors add an `ErrorName: value` line.
    """

    def __init__(self) -> None:
        self._at_line_start = True

    def start(self, index: int) -> None:
        """Announce a cell that is about to run."""
        self._ensure_newline()
        self._write(f"[{index}] running\n")

    def output(self, index: int, output: CellOutput) -> None:
        """Print one output of the running cell."""
        del index
        if not output.text:
            return
        if output.kind is not OutputKind.STREAM:
            self._ensure_newline()
        self._write(output.text)
        if output.kind is not OutputKind.STREAM:
            self._ensure_newline()

    def done(self, result: CellResult) -> None:
        """Print the closing lines of a finished cell."""
        self._ensure_newline()
        for line in result.skipped_lines:
            self._write(f"(skipped) {line}\n")
        self._write(f"[{result.index}] {result.status.value}\n")
        if result.error_name is not None:
            self._write(f"{result.error_name}: {result.error_value or ''}\n")

    def finish(self) -> None:
        """End the last line so later messages start on a new line."""
        self._ensure_newline()

    def _ensure_newline(self) -> None:
        if not self._at_line_start:
            self._write("\n")

    def _write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()
        self._at_line_start = text.endswith("\n")


class _Terminated(Exception):
    """Raised in the main thread when SIGTERM or SIGHUP asks the run to stop."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def _install_termination_handlers() -> Callable[[], None]:
    """Turn SIGTERM and SIGHUP into `_Terminated`; return a function that undoes it."""
    previous: dict[int, object] = {}
    state = {"seen": False}

    def handle(signum: int, frame: FrameType | None) -> None:
        del frame
        if state["seen"]:
            return
        state["seen"] = True
        raise _Terminated(signum)

    for name in ("SIGTERM", "SIGHUP"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            previous[signum] = signal.signal(signum, handle)
        except ValueError:
            # Not the main thread: the host owns signal handling.
            continue

    def restore() -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler)  # type: ignore[arg-type]

    return restore


# --- parser -----------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Run notebooks whose LLM SDK calls are answered by an agent CLI.",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    run = commands.add_parser(
        "run",
        help="run a notebook from the terminal",
        description=(
            "Run the code cells of a notebook. Every provider must be routed to a headless "
            f"CLI: --backend sets all of them, --route overrides one, and ${ROUTES_ENV} "
            "gives defaults."
        ),
    )
    run.add_argument("notebook", type=Path, help="path to the .ipynb file")
    run.add_argument(
        "--backend",
        metavar="NAME",
        help="headless CLI for every provider: claude, codex or agy",
    )
    run.add_argument(
        "--route",
        action="append",
        metavar="PROVIDER=BACKEND",
        help="route one provider, for example openai=codex (repeatable)",
    )
    run.add_argument(
        "--cells", type=_cells_argument, metavar="LIST", help="cell indices such as 1,3,5-8"
    )
    run.add_argument("--python", metavar="PATH", help="Python executable for the kernel")
    run.add_argument("--output", type=Path, metavar="PATH", help="write the executed notebook here")
    run.add_argument(
        "--allow-installs",
        action="store_true",
        help="run pip/conda install lines instead of skipping",
    )
    run.add_argument(
        "--no-colab-shim", action="store_true", help="do not provide a google.colab stand-in"
    )
    run.add_argument(
        "--cell-timeout",
        type=_non_negative_seconds,
        default=DEFAULT_CELL_TIMEOUT,
        metavar="SECONDS",
        help=f"seconds one cell may run, 0 for no limit (default {DEFAULT_CELL_TIMEOUT:g})",
    )
    run.add_argument(
        "--headless-timeout",
        type=_positive_seconds,
        default=DEFAULT_HEADLESS_TIMEOUT,
        metavar="SECONDS",
        help=f"seconds one CLI answer may take (default {DEFAULT_HEADLESS_TIMEOUT:g})",
    )
    run.add_argument(
        "--continue-on-error",
        action="store_true",
        help="keep running after a cell fails (the exit code is still 1)",
    )
    run.set_defaults(handler=_cmd_run)

    inspect = commands.add_parser("inspect", help="list the cells of a notebook")
    inspect.add_argument("notebook", type=Path, help="path to the .ipynb file")
    inspect.add_argument("--json", action="store_true", help="print JSON instead of a table")
    inspect.set_defaults(handler=_cmd_inspect)

    mcp = commands.add_parser(
        "mcp", help="serve the MCP tools on stdio", description="Serve the MCP tools on stdio."
    )
    mcp.add_argument(
        "--root",
        type=Path,
        default=None,
        metavar="DIR",
        help="directory the tools may read notebooks from (default: current directory)",
    )
    mcp.add_argument(
        "--routes",
        metavar="SPEC",
        default=None,
        help=f"default provider routes such as {ROUTES_EXAMPLE} (default: ${ROUTES_ENV})",
    )
    mcp.add_argument(
        "--python",
        metavar="PATH",
        default=None,
        help="Python executable for the kernel of every run (needs ipykernel and the "
        "notebook's packages; default: the interpreter running llm-loopback)",
    )
    mcp.set_defaults(handler=_cmd_mcp)

    config = commands.add_parser(
        "config", help="show how to register the MCP server with an agent CLI"
    )
    config.add_argument("client", choices=CLIENTS, help="the agent CLI to configure")
    config.set_defaults(handler=_cmd_config)
    return parser


# --- commands ---------------------------------------------------------------------------


def _build_routes(args: argparse.Namespace) -> dict[Provider, Backend]:
    """Combine the environment, `--backend` and `--route` into one route per provider."""
    combined = dict(parse_routes(os.environ.get(ROUTES_ENV, "")))
    if args.backend is not None:
        backend = parse_backend(args.backend)
        combined.update(dict.fromkeys(Provider, backend))
    combined.update(parse_routes(args.route or []))
    return resolve_routes(combined, Backend.SESSION)


def _cmd_run(args: argparse.Namespace) -> int:
    routes = _build_routes(args)
    on_session = [p.value for p in Provider if routes[p] is Backend.SESSION]
    if on_session:
        _print_err(
            f"error: no backend for {', '.join(on_session)}; a terminal run has no agent "
            "conversation to answer them. Use --backend NAME for all providers or "
            "--route PROVIDER=BACKEND for each one."
        )
        return EXIT_USAGE

    notebook = load_notebook(args.notebook)
    select_cells(notebook, args.cells)  # validate before anything starts

    options = RunOptions(
        notebook=args.notebook,
        routes=routes,
        cells=args.cells,
        python=args.python,
        allow_installs=args.allow_installs,
        colab_shim=not args.no_colab_shim,
        cell_timeout=args.cell_timeout or None,
        stop_on_error=not args.continue_on_error,
        headless_timeout=args.headless_timeout,
    )
    printer = CellPrinter()
    run = Run(
        options,
        session_mode=False,
        terminal_input=TerminalInput(),
        on_cell=printer.done,
        on_cell_start=printer.start,
        on_output=printer.output,
    )
    restore_handlers = _install_termination_handlers()
    try:
        run.start()
        snapshot = run.join(POLL_SECONDS)
        while snapshot.state in (RunState.RUNNING, RunState.WAITING):
            snapshot = run.join(POLL_SECONDS)
    except (KeyboardInterrupt, _Terminated) as interruption:
        run.stop()
        printer.finish()
        _print_err("interrupted; the run was stopped")
        if isinstance(interruption, _Terminated):
            return EXIT_SIGNAL_BASE + interruption.signum
        return EXIT_INTERRUPTED
    finally:
        restore_handlers()
    printer.finish()

    if args.output is not None:
        try:
            write_executed_notebook(notebook, snapshot.cells, args.output)
        except (LoopbackError, OSError) as error:
            _print_err(f"error: cannot write {args.output}: {error}")
            return EXIT_FAILED
    failed = [cell for cell in snapshot.cells if cell.status is not CellStatus.OK]
    count = len(snapshot.cells)
    noun = "cell" if count == 1 else "cells"
    _print_err(f"{count} {noun} run, {len(failed)} failed; run {snapshot.state.value}")
    if snapshot.error:
        _print_err(f"error: {snapshot.error}")
    return EXIT_OK if snapshot.state is RunState.DONE and not failed else EXIT_FAILED


def _summary_flags(summary: CellSummary) -> str:
    flags = [
        name
        for name, present in (
            ("llm", summary.calls_llm),
            ("input", summary.uses_input),
            ("install", summary.installs),
        )
        if present
    ]
    return ",".join(flags)


def _cmd_inspect(args: argparse.Namespace) -> int:
    summaries = summarize(load_notebook(args.notebook))
    if args.json:
        payload = [
            {**asdict(summary), "cell_type": summary.cell_type.value} for summary in summaries
        ]
        _print_out(json.dumps(payload, indent=2))
        return EXIT_OK
    rows = [(str(s.index), s.cell_type.value, _summary_flags(s), s.first_line) for s in summaries]
    widths = [
        max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(_TABLE_HEADERS)
    ]
    for row in (_TABLE_HEADERS, *rows):
        cells = [value.ljust(width) for value, width in zip(row[:-1], widths[:-1], strict=True)]
        _print_out("  ".join([*cells, row[-1]]).rstrip())
    return EXIT_OK


def _resolve_python(value: str) -> str | None:
    """Return the path of an executable file named by `value`, or None."""
    candidate = Path(value).expanduser()
    if not candidate.is_absolute() and os.sep not in value:
        found = shutil.which(value)
        candidate = Path(found) if found else candidate
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def _cmd_mcp(args: argparse.Namespace) -> int:
    # Imported here so the other commands do not load the MCP stack.
    from llm_loopback import mcp_server

    root = (args.root if args.root is not None else Path.cwd()).resolve()
    if not root.is_dir():
        _print_err(f"error: --root {root} is not a directory")
        return EXIT_USAGE
    default_python: str | None = None
    if args.python is not None:
        default_python = _resolve_python(args.python)
        if default_python is None:
            _print_err(f"error: --python {args.python} is not an executable file")
            return EXIT_USAGE
    spec = args.routes if args.routes is not None else os.environ.get(ROUTES_ENV, "")
    mcp_server.serve(root=root, default_routes=parse_routes(spec), default_python=default_python)
    return EXIT_OK


def _config_text(client: str) -> str:
    command = f"{MCP_SERVER_NAME} mcp"
    routes_note = (
        f"Optional arguments after `mcp`: `--routes {ROUTES_EXAMPLE}` answers some providers "
        f"with a one-shot CLI instead of this conversation (default: ${ROUTES_ENV}); "
        "`--python /path/to/python` runs notebooks with that interpreter, which needs "
        "ipykernel and the notebook's packages (default: the one running llm-loopback)."
    )
    if client == "claude-code":
        return (
            "Register the MCP server with Claude Code:\n\n"
            f"  claude mcp add {MCP_SERVER_NAME} -- {command}\n\n"
            "Add `--scope user` after `add` to make it available in every project.\n"
            f"{routes_note}\n"
        )
    if client == "codex":
        return (
            "Add this block to ~/.codex/config.toml:\n\n"
            f"  [mcp_servers.{MCP_SERVER_NAME}]\n"
            f'  command = "{MCP_SERVER_NAME}"\n'
            '  args = ["mcp"]\n\n'
            f"{routes_note}\n"
        )
    entry = {"mcpServers": {MCP_SERVER_NAME: {"command": MCP_SERVER_NAME, "args": ["mcp"]}}}
    snippet = "\n".join(f"  {line}" for line in json.dumps(entry, indent=2).splitlines())
    return (
        "Register the MCP server with Antigravity:\n\n"
        f"  agy mcp add {MCP_SERVER_NAME} {MCP_SERVER_NAME} mcp\n\n"
        "Or add this entry to the `mcpServers` section of Antigravity's MCP settings:\n\n"
        f"{snippet}\n\n"
        f"{routes_note} With `agy mcp add`, put `--` before the command when an argument "
        f"starts with a dash: `agy mcp add {MCP_SERVER_NAME} -- {MCP_SERVER_NAME} mcp "
        f"--routes {ROUTES_EXAMPLE}`.\n"
    )


def _cmd_config(args: argparse.Namespace) -> int:
    sys.stdout.write(_config_text(args.client))
    return EXIT_OK


# --- entry point ------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the process exit code.

    Exit codes: 0 success, 1 a cell or run failed, 2 usage or configuration error,
    130 interrupted.
    """
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_request:
        code = exit_request.code
        return code if isinstance(code, int) else EXIT_USAGE
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except KeyboardInterrupt:
        _print_err("interrupted")
        return EXIT_INTERRUPTED
    except LoopbackError as error:
        _print_err(f"error: {error}")
        return EXIT_USAGE
    except Exception as error:  # top-level boundary: one line, no traceback
        logging.getLogger(__name__).debug("unexpected failure", exc_info=True)
        _print_err(f"error: unexpected {type(error).__name__}: {error}")
        return EXIT_FAILED
