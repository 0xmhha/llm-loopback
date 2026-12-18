"""Headless CLI backends: answer one request with a one-shot agent CLI process.

Each call runs `claude -p`, `codex exec` or `agy -p` in a new empty temporary directory,
without a shell, using the CLI's own sign-in. Provider API keys are removed from the
environment so a CLI never falls back to a key, and so `claude` does not refuse to run
because it was started from inside another Claude Code session.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from llm_loopback.contracts import (
    HEADLESS_BACKENDS,
    PROVIDER_ENV_VARS,
    Backend,
    JSONValue,
    LLMRequest,
    LLMResponder,
    RelayError,
    Role,
)

__all__ = [
    "CommandResult",
    "CommandRunner",
    "make_headless",
    "render_prompt",
    "subprocess_runner",
]

logger = logging.getLogger(__name__)

MAX_STDERR_CHARS = 500
"""Longest stderr tail that an error message carries."""

_MAX_TOOLS_CHARS = 8000
_KILL_GRACE_SECONDS = 5.0
_TEMP_PREFIX = "llm-loopback-"
_PARENT_SESSION_ENV = "CLAUDECODE"
"""Set by Claude Code in child processes; `claude -p` refuses to start while it is set."""
_SYSTEM_PROMPT_FILE_MODE = 0o600
MAX_AGY_PROMPT_BYTES = 100 * 1024
"""Largest prompt passed to `agy` as an argument; operating systems cap argument size."""
_ROUTE_ELSEWHERE_HINT = "route this provider to claude, codex or session instead"

_EXECUTABLES: Mapping[Backend, str] = {
    Backend.CLAUDE: "claude",
    Backend.CODEX: "codex",
    Backend.AGY: "agy",
}
_AGY_REPLY_KEYS = ("response", "result", "content")

_HEADERS: Mapping[Role, str] = {
    Role.USER: "[User]",
    Role.ASSISTANT: "[Assistant]",
    Role.TOOL: "[Tool]",
}
_TRANSCRIPT_INSTRUCTION = (
    "Write only the next assistant reply to this conversation, without any header."
)
_TOOLS_NOTICE = (
    "The caller defined the tools below. You cannot call them: answer in plain text only."
)
_JSON_SCHEMA_NOTICE = (
    "Answer with JSON only, with no text before or after it, that matches this JSON schema:"
)
_JSON_OBJECT_NOTICE = "Answer with a single JSON object only, with no text before or after it."


# --- Running commands ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CommandResult:
    """The outcome of a finished command."""

    returncode: int
    stdout: str
    stderr: str


class CommandRunner(Protocol):
    """Run a command to completion without a shell.

    Implementations raise `TimeoutError` after killing the process when `timeout` passes,
    and `OSError` when the process cannot be started.
    """

    def __call__(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None,
        cwd: Path,
        env: Mapping[str, str],
        timeout: float,
    ) -> CommandResult: ...


def _kill_process_tree(process: subprocess.Popen[str]) -> None:
    """Kill the child and, on POSIX, every process in its session."""
    if sys.platform == "win32":
        process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def subprocess_runner(
    argv: Sequence[str],
    *,
    stdin_text: str | None,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
) -> CommandResult:
    """Run `argv` with UTF-8 text pipes and kill its process group on timeout.

    Raises:
        TimeoutError: The command did not finish within `timeout` seconds.
        OSError: The command could not be started.
    """
    process = subprocess.Popen(  # noqa: S603 - argv list, never a shell
        list(argv),
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=dict(env),
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=sys.platform != "win32",
    )
    try:
        stdout, stderr = process.communicate(input=stdin_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_tree(process)
        _reap(process)
        raise TimeoutError(f"command did not finish within {timeout:g} seconds") from None
    except BaseException:
        _kill_process_tree(process)
        _reap(process)
        raise
    return CommandResult(returncode=process.returncode, stdout=stdout, stderr=stderr)


def _reap(process: subprocess.Popen[str]) -> None:
    """Collect a killed process so it leaves no zombie and its pipes close."""
    try:
        process.communicate(timeout=_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        logger.warning("killed process did not close its pipes in time")


# --- Prompt rendering ----------------------------------------------------------------------


def _dump_json(value: JSONValue) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _find_schema(response_format: Mapping[str, JSONValue]) -> JSONValue:
    """Return the JSON schema inside a response format, or None if there is none."""
    wrapped = response_format.get("json_schema")
    if isinstance(wrapped, dict) and "schema" in wrapped:
        return wrapped["schema"]
    if "schema" in response_format:
        return response_format["schema"]
    if response_format.get("type") not in (None, "text", "json_object", "json_schema") or (
        "properties" in response_format
    ):
        # A bare schema, as Gemini's responseSchema is kept.
        return dict(response_format)
    return None


def _describe_response_format(response_format: JSONValue) -> str | None:
    if not isinstance(response_format, dict):
        return None
    schema = _find_schema(response_format)
    if schema is not None:
        return f"{_JSON_SCHEMA_NOTICE}\n{_dump_json(schema)}"
    if response_format.get("type") in ("json_object", "json_schema"):
        return _JSON_OBJECT_NOTICE
    return None


def _describe_extras(request: LLMRequest) -> list[str]:
    extras: list[str] = []
    if request.tools:
        tools_text = _dump_json(request.tools)
        if len(tools_text) > _MAX_TOOLS_CHARS:
            tools_text = tools_text[:_MAX_TOOLS_CHARS] + "... (truncated)"
        extras.append(f"{_TOOLS_NOTICE}\n{tools_text}")
    format_text = _describe_response_format(request.response_format)
    if format_text is not None:
        extras.append(format_text)
    return extras


def render_prompt(request: LLMRequest) -> tuple[str | None, str]:
    """Return the system prompt and the prompt text for a request.

    A single plain user message is the prompt as it is. A longer conversation becomes a
    transcript with `[User]`, `[Assistant]` and `[Tool]` headers that ends with an
    instruction to write only the next assistant reply. Tools and a response format, when
    present, are described in plain text after the conversation.
    """
    turns = [message for message in request.messages if message.role is not Role.SYSTEM]
    extras = _describe_extras(request)
    if len(turns) == 1 and turns[0].role is Role.USER:
        sections = [turns[0].content, *extras]
    else:
        transcript = "\n\n".join(f"{_HEADERS[turn.role]}\n{turn.content}" for turn in turns)
        sections = [transcript, *extras, _TRANSCRIPT_INSTRUCTION] if turns else []
    return request.system_prompt, "\n\n".join(section for section in sections if section)


# --- Invocations and reply parsing ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Invocation:
    argv: tuple[str, ...]
    stdin_text: str | None
    reply_file: Path | None = None


def _write_private_file(path: Path, text: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _SYSTEM_PROMPT_FILE_MODE)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)


def _with_system_prompt(system: str | None, prompt: str) -> str:
    if system is None:
        return prompt
    return f"[System instructions]\n{system}\n\n[Request]\n{prompt}"


def _claude_invocation(
    executable: str, system: str | None, prompt: str, model: str | None, scratch: Path
) -> _Invocation:
    argv = [
        executable,
        "-p",
        "--output-format",
        "json",
        "--no-session-persistence",
        "--tools",
        "",
        "--strict-mcp-config",
    ]
    if system is not None:
        system_file = scratch / "system-prompt.txt"
        _write_private_file(system_file, system)
        argv += ["--system-prompt-file", str(system_file)]
    if model:
        argv += ["--model", model]
    return _Invocation(tuple(argv), stdin_text=prompt)


def _codex_invocation(
    executable: str, system: str | None, prompt: str, model: str | None, scratch: Path
) -> _Invocation:
    reply_file = scratch / "last-message.txt"
    argv = [
        executable,
        "exec",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--color",
        "never",
        "--output-last-message",
        str(reply_file),
    ]
    if model:
        argv += ["--model", model]
    argv.append("-")
    return _Invocation(
        tuple(argv), stdin_text=_with_system_prompt(system, prompt), reply_file=reply_file
    )


def _agy_invocation(
    executable: str, system: str | None, prompt: str, model: str | None, scratch: Path
) -> _Invocation:
    del scratch
    argv = [
        executable,
        "-p",
        _with_system_prompt(system, prompt),
        "--output-format",
        "json",
        "--sandbox",
    ]
    if model:
        argv += ["--model", model]
    return _Invocation(tuple(argv), stdin_text=None)


def _encodable(text: str) -> str:
    """Return `text` with characters that UTF-8 cannot encode (lone surrogates) replaced."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _tail(text: str) -> str:
    return text.strip()[-MAX_STDERR_CHARS:]


def _parse_claude(result: CommandResult, reply_file: Path | None) -> str:
    del reply_file
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("output is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("output is not a JSON object")
    reply = payload.get("result")
    if payload.get("is_error") is True:
        detail = _tail(reply) if isinstance(reply, str) else "no detail"
        raise ValueError(f"the CLI reported an error: {detail}")
    if not isinstance(reply, str):
        raise ValueError("output has no 'result' text")
    return reply


def _parse_codex(result: CommandResult, reply_file: Path | None) -> str:
    del result
    if reply_file is None:
        raise ValueError("no reply file")
    try:
        return reply_file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ValueError("the CLI wrote no last-message file") from exc


def _parse_agy(result: CommandResult, reply_file: Path | None) -> str:
    del reply_file
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return result.stdout
    if not isinstance(payload, dict):
        return result.stdout
    for key in _AGY_REPLY_KEYS:
        value = payload.get(key)
        if isinstance(value, str):
            return value
    raise ValueError("JSON output has none of 'response', 'result' or 'content'")


_InvocationBuilder = Callable[[str, str | None, str, str | None, Path], _Invocation]
_ReplyParser = Callable[[CommandResult, Path | None], str]

_BUILDERS: Mapping[Backend, _InvocationBuilder] = {
    Backend.CLAUDE: _claude_invocation,
    Backend.CODEX: _codex_invocation,
    Backend.AGY: _agy_invocation,
}
_PARSERS: Mapping[Backend, _ReplyParser] = {
    Backend.CLAUDE: _parse_claude,
    Backend.CODEX: _parse_codex,
    Backend.AGY: _parse_agy,
}


def _child_environment() -> dict[str, str]:
    """Return this process's environment without provider keys and the parent-session flag."""
    blocked = PROVIDER_ENV_VARS | {_PARENT_SESSION_ENV}
    return {name: value for name, value in os.environ.items() if name not in blocked}


class _HeadlessResponder:
    """Answer requests by running one CLI process per call."""

    def __init__(
        self,
        backend: Backend,
        *,
        timeout: float,
        runner: CommandRunner,
        which: Callable[[str], str | None],
        model: str | None,
    ) -> None:
        self._backend = backend
        self._name = backend.value
        self._timeout = timeout
        self._runner = runner
        self._which = which
        self._model = model

    def __call__(self, request: LLMRequest, /) -> str:
        system, prompt = render_prompt(request)
        # Lone surrogates cannot be encoded to UTF-8; replace them instead of failing.
        prompt = _encodable(prompt)
        system = _encodable(system) if system is not None else None
        if not prompt.strip():
            raise RelayError(f"{self._name}: the request has no user message to answer")
        executable = self._which(_EXECUTABLES[self._backend])
        if executable is None:
            raise RelayError(
                f"{self._name} CLI not found on PATH; install it and sign in, or route to "
                "another backend"
            )
        self._check_prompt_fits(system, prompt)
        work_dir = Path(tempfile.mkdtemp(prefix=_TEMP_PREFIX))
        scratch_dir = Path(tempfile.mkdtemp(prefix=_TEMP_PREFIX))
        try:
            invocation = _BUILDERS[self._backend](
                executable, system, prompt, self._model, scratch_dir
            )
            result = self._run(invocation, work_dir)
            return self._parse(result, invocation.reply_file)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def _check_prompt_fits(self, system: str | None, prompt: str) -> None:
        """Reject prompts that cannot be passed to `agy` as one argument."""
        if self._backend is not Backend.AGY:
            return
        text = _with_system_prompt(system, prompt)
        if "\x00" in text:
            raise RelayError(
                f"agy takes the prompt as an argument, which cannot hold a NUL character; "
                f"{_ROUTE_ELSEWHERE_HINT}"
            )
        if len(text.encode("utf-8")) > MAX_AGY_PROMPT_BYTES:
            raise RelayError(
                f"agy takes the prompt as an argument and this prompt is larger than "
                f"{MAX_AGY_PROMPT_BYTES // 1024} KiB; {_ROUTE_ELSEWHERE_HINT}"
            )

    def _run(self, invocation: _Invocation, work_dir: Path) -> CommandResult:
        try:
            result = self._runner(
                invocation.argv,
                stdin_text=invocation.stdin_text,
                cwd=work_dir,
                env=_child_environment(),
                timeout=self._timeout,
            )
        except TimeoutError:
            raise RelayError(
                f"{self._name} CLI timed out after {self._timeout:g} seconds"
            ) from None
        except OSError as exc:
            raise RelayError(
                f"could not run the {self._name} CLI: {exc.strerror or type(exc).__name__}"
            ) from exc
        except ValueError as exc:
            raise RelayError(
                f"could not run the {self._name} CLI: the command is not valid ({exc})"
            ) from exc
        if result.returncode != 0:
            detail = _tail(result.stderr) or "no stderr output"
            raise RelayError(f"{self._name} CLI exited with status {result.returncode}: {detail}")
        return result

    def _parse(self, result: CommandResult, reply_file: Path | None) -> str:
        try:
            reply = _PARSERS[self._backend](result, reply_file).strip()
        except ValueError as exc:
            raise RelayError(f"{self._name} CLI gave an unusable reply: {exc}") from exc
        if not reply:
            raise RelayError(f"{self._name} CLI gave an empty reply")
        logger.debug("%s CLI answered with %d characters", self._name, len(reply))
        return reply


def make_headless(
    backend: Backend,
    *,
    timeout: float = 300.0,
    runner: CommandRunner | None = None,
    which: Callable[[str], str | None] = shutil.which,
    model: str | None = None,
) -> LLMResponder:
    """Return a responder that answers each request with a one-shot CLI process.

    Args:
        backend: `Backend.CLAUDE`, `Backend.CODEX` or `Backend.AGY`.
        timeout: Seconds one CLI process may run before it is killed.
        runner: Runs the command. None uses `subprocess_runner`.
        which: Finds an executable on PATH; a test seam.
        model: A model name for the CLI's `--model`. The notebook's own model name is never
            forwarded, so None lets the CLI use its default.

    Raises:
        ValueError: `backend` is not a headless backend.
    """
    if backend not in HEADLESS_BACKENDS:
        raise ValueError(f"{backend.value!r} is not a headless backend")
    return _HeadlessResponder(
        backend,
        timeout=timeout,
        runner=runner if runner is not None else subprocess_runner,
        which=which,
        model=model,
    )
