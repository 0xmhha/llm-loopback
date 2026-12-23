"""Headless CLI backends: answer one request with a one-shot agent CLI process.

Each call runs `claude -p`, `codex exec` or `agy --print` in a new empty directory that only
the current user can reach from above, without a shell, using the CLI's own sign-in. Provider
API keys are removed from the environment so a CLI never falls back to a key, and so `claude`
does not refuse to run because it was started from inside another Claude Code session.

Request text is untrusted, so the CLIs run without the means to act on it. `claude` gets no
tools and does not read files named with `@path`; `codex` gets settings that turn its shell,
code execution, connectors and MCP servers off, next to its read-only sandbox; `agy` gets
deny rules and a hook that refuses every tool call. `claude` and `agy` expand no slash
commands or skills. A prompt that starts with `/` gets a leading newline so that no CLI reads
it as a command.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

from llm_loopback.backends.workdir import default_work_parent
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
CANCEL_POLL_SECONDS = 0.2
"""How often a running command checks for cancellation and its deadline."""
RUN_STOPPED_MESSAGE = "run stopped"
_TEMP_PREFIX = "llm-loopback-"
_PARENT_SESSION_ENV = "CLAUDECODE"
"""Set by Claude Code in child processes; `claude -p` refuses to start while it is set."""
_PRIVATE_FILE_MODE = 0o600

_EXECUTABLES: Mapping[Backend, str] = {
    Backend.CLAUDE: "claude",
    Backend.CODEX: "codex",
    Backend.AGY: "agy",
}
_AGY_SUCCESS_STATUS = "SUCCESS"
_AGY_TOOL_STEP = "tool"
_AGY_STEP_ERROR = "ERROR"
_AGY_STEP_DONE = "DONE"
_AGY_DENIAL_PREFIXES = ("tool call denied by pre-tool hook", "permission check failed for ")
"""Start of the error of a tool call that the hook or a deny rule stopped.

A tool that ran and then failed also ends as `ERROR`, with an error of its own.
"""
_CODEX_TEXT_ITEMS = frozenset({"agent_message", "reasoning", "error", "todo_list"})
"""Codex event items of a run in which the model called no tool."""
_CODEX_TOOL_CALL_ITEM = "tool_call"
_CODEX_MESSAGE_TOOLS = frozenset(
    {
        "message_user",
        "request_user_input",
        "request_user_input_async",
        "send_message_to_user_async",
    }
)
"""Codex tools that only address the user.

A `tool_call` item has no status, so a refused call to any other tool cannot be told from one
that ran.
"""
_CODEX_FINAL_EVENT = "turn.completed"
_TOOL_CALLED_MESSAGE = "the reply was dropped because the model called a tool"

_SLASH_COMMAND_PREFIX = "/"
_SLASH_COMMAND_ESCAPE = "\n"
"""Put before a prompt that starts with `/`; the CLIs then pass the text to the model."""

_CLAUDE_ENV: tuple[tuple[str, str], ...] = (("CLAUDE_CODE_DISABLE_ATTACHMENTS", "1"),)
"""Stops `claude` from reading a file that request text names with `@path`.

`--tools ""` does not cover this: the CLI reads the file itself and adds it to the prompt.
"""
_CLAUDE_SETTINGS = json.dumps({"permissions": {"deny": ["Read"]}})
"""Refuses the same `@path` reads a second way, in case the variable is ever dropped."""

_CODEX_CONFIG: tuple[str, ...] = (
    # Load no project AGENTS.md files.
    "project_doc_max_bytes=0",
    # Refuse what the read-only sandbox blocks instead of asking for approval.
    'approval_policy="never"',
    'web_search="disabled"',
    "agents.enabled=false",
    "skills.include_instructions=false",
    "skills.bundled.enabled=false",
    "features.shell_tool=false",
    "features.unified_exec=false",
    "features.code_mode_host=false",
    "features.view_image=false",
    "features.image_generation=false",
    "features.apps=false",
    "features.plugins=false",
    "features.hooks=false",
    "features.goals=false",
    "features.sleep_tool=false",
    "features.browser_use=false",
    "features.computer_use=false",
    "features.tool_suggest=false",
    "features.multi_agent=false",
    "features.skill_mcp_dependency_install=false",
)
"""Codex settings that leave the model no working tool to act with.

The read-only sandbox alone still lets a shell command read any file the user can read. Codex
refuses to start on a setting it does not know but silently ignores one it has retired, so
`_refuse_codex_tool_use` also checks what the run did.
"""

_AGY_DENY_RULES: tuple[str, ...] = (
    "command(*)",
    "read_file(*)",
    "write_file(*)",
    "read_url(*)",
    "download_url(*)",
    "execute_url(*)",
    "mcp(*)",
)
"""agy permission rules that refuse every target of each rule kind.

agy drops a bare `*` rule without a warning, so each kind is listed on its own.
"""
_AGY_SETTINGS = json.dumps({"permissions": {"deny": list(_AGY_DENY_RULES)}})

_AGY_MIN_VERSION = (1, 5, 27)
"""First agy version that honors a hook's deny for tools that no permission rule covers."""
_VERSION_PATTERN = re.compile(r"(?<![\d.])(\d+)\.(\d+)\.(\d+)")

_AGY_HOOKS_FILE = ".agents/hooks.json"
"""Where agy looks for workspace hooks, relative to its working directory."""
_AGY_DENY_DECISION = json.dumps(
    {"decision": "deny", "reason": "llm-loopback runs agy without tools"},
    separators=(",", ":"),
)


def _agy_hooks_json(platform: str = sys.platform) -> str:
    """Return the `hooks.json` text with a `PreToolUse` hook that denies every tool call.

    A hook that matches every tool also covers the tools that no permission rule names,
    such as the browser, scheduling and web search tools. agy runs the command with `sh -c`,
    or `cmd /c` on Windows; it is a constant, and no request text reaches it. agy lets the
    call through when a hook fails, so the command does nothing that is likely to fail.
    """
    if platform == "win32":
        # cmd's echo prints the rest of the line unchanged; the decision has no character
        # that cmd would interpret. Not checked on Windows.
        command = f"echo {_AGY_DENY_DECISION}"
    else:
        # Read the hook input first, so that agy never writes to a closed pipe.
        command = f"cat >/dev/null; printf '%s' {shlex.quote(_AGY_DENY_DECISION)}"
    hook = {"type": "command", "command": command, "timeout": 10}
    return json.dumps(
        {"llm-loopback-no-tools": {"PreToolUse": [{"matcher": "*", "hooks": [hook]}]}}
    )


_PRIVATE_DIR_MODE = 0o700

_HEADERS: Mapping[Role, str] = {
    Role.USER: "[User]",
    Role.ASSISTANT: "[Assistant]",
    Role.TOOL: "[Tool]",
}
_LINE_START = r"(?:\A|(?<=[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]))"
"""Start of a line after any character that `str.splitlines` treats as a line break."""
_HEADER_LINE = re.compile(_LINE_START + r"\[(?:User|Assistant|Tool|System instructions|Request)\]")
_SECTION_LINE = re.compile(_LINE_START + r"\[(?:System instructions|Request)\]")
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
    `OSError` when the process cannot be started, and `RelayError` after killing the process
    when `cancel` is set.
    """

    def __call__(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None,
        cwd: Path,
        env: Mapping[str, str],
        timeout: float,
        cancel: threading.Event | None = None,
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
    cancel: threading.Event | None = None,
) -> CommandResult:
    """Run `argv` with UTF-8 text pipes and kill its process group on timeout or cancel.

    Input and output move on helper threads, so the caller's thread can check `cancel` and
    the deadline every `CANCEL_POLL_SECONDS`. (`Popen.communicate` cannot be resumed after a
    timeout once its input is larger than the pipe buffer, so it is not used here.)

    Raises:
        TimeoutError: The command did not finish within `timeout` seconds.
        OSError: The command could not be started.
        RelayError: `cancel` was set; the process was killed and reaped first.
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
    deadline = time.monotonic() + timeout
    collected: dict[str, str] = {}
    helpers = [
        threading.Thread(target=_drain, args=(process.stdout, "stdout", collected), daemon=True),
        threading.Thread(target=_drain, args=(process.stderr, "stderr", collected), daemon=True),
    ]
    if stdin_text is not None:
        helpers.append(threading.Thread(target=_feed, args=(process, stdin_text), daemon=True))
    for helper in helpers:
        helper.start()
    try:
        _supervise(process, helpers, cancel, deadline)
    except BaseException as exc:
        _kill_process_tree(process)
        _reap(process, helpers)
        if isinstance(exc, _Expired):
            if exc.cancelled:
                raise RelayError(RUN_STOPPED_MESSAGE) from None
            raise TimeoutError(f"command did not finish within {timeout:g} seconds") from None
        raise
    finally:
        _close_pipes(process)
    return CommandResult(
        returncode=process.returncode,
        stdout=collected.get("stdout", ""),
        stderr=collected.get("stderr", ""),
    )


class _Expired(Exception):
    """The command was cancelled or ran out of time."""

    def __init__(self, *, cancelled: bool) -> None:
        super().__init__()
        self.cancelled = cancelled


def _drain(stream: IO[str] | None, name: str, collected: dict[str, str]) -> None:
    """Read a pipe to its end on a helper thread."""
    if stream is None:
        return
    try:
        collected[name] = stream.read()
    except (OSError, ValueError):
        # The pipe was closed under us after a kill; whatever was read is lost with it.
        collected.setdefault(name, "")


def _feed(process: subprocess.Popen[str], text: str) -> None:
    """Write the input, then close the pipe so the command sees end of input."""
    stdin = process.stdin
    if stdin is None:
        return
    try:
        stdin.write(text)
        stdin.close()
    except (BrokenPipeError, OSError, ValueError):
        # The command exited or was killed before reading everything.
        return


def _supervise(
    process: subprocess.Popen[str],
    helpers: Sequence[threading.Thread],
    cancel: threading.Event | None,
    deadline: float,
) -> None:
    """Wait for the command and its pipes, checking `cancel` and `deadline` each slice."""

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise _Expired(cancelled=True)
        if time.monotonic() >= deadline:
            raise _Expired(cancelled=False)

    while True:
        check()
        alive = [helper for helper in helpers if helper.is_alive()]
        if not alive:
            break
        alive[0].join(CANCEL_POLL_SECONDS)
    while process.poll() is None:
        check()
        try:
            process.wait(timeout=CANCEL_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            continue


def _close_pipes(process: subprocess.Popen[str]) -> None:
    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except (OSError, ValueError):
                # A pipe that cannot be flushed after a kill has nothing left to deliver.
                continue


def _reap(process: subprocess.Popen[str], helpers: Sequence[threading.Thread]) -> None:
    """Collect a killed process and its helper threads so nothing is left behind."""
    try:
        process.wait(timeout=_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        logger.warning("killed process did not exit in time")
    for helper in helpers:
        helper.join(_KILL_GRACE_SECONDS)
        if helper.is_alive():
            logger.warning("a pipe helper thread did not end in time")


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


def _indent_headers(text: str, pattern: re.Pattern[str]) -> str:
    """Indent the lines of `text` that look like our own headers.

    Without this, a message could end its own part of the transcript and speak as another
    role.
    """
    return pattern.sub(r" \g<0>", text)


def render_prompt(request: LLMRequest) -> tuple[str | None, str]:
    """Return the system prompt and the prompt text for a request.

    A single plain user message is the prompt as it is. A longer conversation becomes a
    transcript with `[User]`, `[Assistant]` and `[Tool]` headers that ends with an
    instruction to write only the next assistant reply. A line inside a message that looks
    like such a header is indented by one space. Tools and a response format, when
    present, are described in plain text after the conversation.
    """
    turns = [message for message in request.messages if message.role is not Role.SYSTEM]
    extras = _describe_extras(request)
    if len(turns) == 1 and turns[0].role is Role.USER:
        sections = [turns[0].content, *extras]
    else:
        transcript = "\n\n".join(
            f"{_HEADERS[turn.role]}\n{_indent_headers(turn.content, _HEADER_LINE)}"
            for turn in turns
        )
        sections = [transcript, *extras, _TRANSCRIPT_INSTRUCTION] if turns else []
    return request.system_prompt, "\n\n".join(section for section in sections if section)


# --- Invocations and reply parsing ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Invocation:
    argv: tuple[str, ...]
    stdin_text: str | None
    reply_file: Path | None = None
    workspace_files: tuple[tuple[str, str], ...] = ()
    """Relative paths and contents to create in the working directory before the run."""
    env: tuple[tuple[str, str], ...] = ()
    """Variables to set for the CLI process on top of the inherited ones."""


def _write_private_file(path: Path, text: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _PRIVATE_FILE_MODE)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)


def _write_workspace_files(work_dir: Path, files: Sequence[tuple[str, str]]) -> None:
    """Create each file below `work_dir`, readable only by the current user.

    Raises:
        ValueError: A path is absolute or leaves `work_dir`.
    """
    for relative, text in files:
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"workspace file path must stay inside the directory: {relative}")
        path = work_dir / relative
        for parent in reversed(path.relative_to(work_dir).parents[:-1]):
            (work_dir / parent).mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
        _write_private_file(path, text)


def _escape_slash(prompt: str) -> str:
    """Return `prompt` with a leading newline if it starts with `/`.

    `claude -p` answers built-in commands such as `/help` itself even with slash commands
    disabled, so the notebook would get the CLI's text instead of a model reply.
    """
    if prompt.startswith(_SLASH_COMMAND_PREFIX):
        return _SLASH_COMMAND_ESCAPE + prompt
    return prompt


def _with_system_prompt(system: str | None, prompt: str) -> str:
    if system is None:
        return prompt
    # The prompt may be a transcript whose own role headers must stay.
    system_text = _indent_headers(system, _HEADER_LINE)
    request_text = _indent_headers(prompt, _SECTION_LINE)
    return f"[System instructions]\n{system_text}\n\n[Request]\n{request_text}"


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
        # No CLAUDE.md, hooks, plugins or other customizations.
        "--safe-mode",
        # Built-in commands such as /help still answer for the model; see _escape_slash.
        "--disable-slash-commands",
        "--settings",
        _CLAUDE_SETTINGS,
    ]
    if system is not None:
        system_file = scratch / "system-prompt.txt"
        _write_private_file(system_file, system)
        argv += ["--system-prompt-file", str(system_file)]
    if model:
        argv += ["--model", model]
    return _Invocation(tuple(argv), stdin_text=prompt, env=_CLAUDE_ENV)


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
        # The user's config.toml may add MCP servers and hooks; sign-in does not need it.
        "--ignore-user-config",
        "--ignore-rules",
        # Save no session file with the prompt and reply.
        "--ephemeral",
        # Events on stdout show whether a tool ran; the reply comes from the file.
        "--json",
    ]
    for setting in _CODEX_CONFIG:
        argv += ["--config", setting]
    argv += ["--output-last-message", str(reply_file)]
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
    # The empty `--print=` value selects print mode; the prompt goes to stdin as one NDJSON
    # line, so it never appears on the command line. agy has no option that turns its tools
    # off, so the deny rules and the workspace hook take their place.
    argv = [
        executable,
        "--print=",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--sandbox",
        "--disable-slash-commands",
        "--settings",
        _AGY_SETTINGS,
    ]
    if model:
        argv += ["--model", model]
    content = [{"type": "text", "text": _with_system_prompt(system, prompt)}]
    message = {"event": "user", "message": {"role": "user", "content": content}}
    return _Invocation(
        tuple(argv),
        stdin_text=json.dumps(message) + "\n",
        workspace_files=((_AGY_HOOKS_FILE, _agy_hooks_json()),),
    )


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


def _json_events(stdout: str) -> list[dict[str, JSONValue]]:
    """Return the JSON objects in NDJSON output, skipping every other line.

    Raises:
        ValueError: A line is nested too deeply to read, so it could hide a tool event.
    """
    events: list[dict[str, JSONValue]] = []
    # Split on newlines only: a JSON string may hold other Unicode line separators.
    for line in stdout.split("\n"):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        except RecursionError as exc:
            raise ValueError("an output event is nested too deeply") from exc
        if isinstance(event, dict):
            events.append(event)
    return events


def _refuse_codex_tool_use(events: Iterable[Mapping[str, JSONValue]]) -> None:
    """Raise ValueError for an event that is not part of a plain text answer."""
    for event in events:
        item = event.get("item")
        if not isinstance(item, dict) or item.get("type") in _CODEX_TEXT_ITEMS:
            continue
        name = item.get("type")
        if name == _CODEX_TOOL_CALL_ITEM:
            name = item.get("tool")
            if name in _CODEX_MESSAGE_TOOLS:
                continue
        raise ValueError(f"{_TOOL_CALLED_MESSAGE}: {name}")


def _parse_codex(result: CommandResult, reply_file: Path | None) -> str:
    events = _json_events(result.stdout)
    if not any(event.get("type") == _CODEX_FINAL_EVENT for event in events):
        raise ValueError(f"output has no {_CODEX_FINAL_EVENT} event")
    _refuse_codex_tool_use(events)
    if reply_file is None:
        raise ValueError("no reply file")
    try:
        return reply_file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ValueError("the CLI wrote no last-message file") from exc


def _find_agy_result(events: Iterable[Mapping[str, JSONValue]]) -> dict[str, JSONValue] | None:
    """Return the body of the last `result` event in agy's NDJSON output."""
    found: dict[str, JSONValue] | None = None
    for event in events:
        body = event.get("result")
        if event.get("event") == "result" and isinstance(body, dict):
            found = body
    return found


def _refuse_agy_tool_use(events: Iterable[Mapping[str, JSONValue]]) -> None:
    """Raise ValueError unless every tool call ended with a denial."""
    open_steps: dict[tuple[str, str], JSONValue] = {}
    for event in events:
        step = event.get("step_update")
        if not isinstance(step, dict) or step.get("step_type") != _AGY_TOOL_STEP:
            continue
        name = step.get("tool_name")
        if step.get("state") == _AGY_STEP_DONE:
            raise ValueError(f"{_TOOL_CALLED_MESSAGE}: {name}")
        key = (str(step.get("conversation_id")), str(step.get("step_index")))
        if _agy_step_was_denied(step):
            open_steps.pop(key, None)
        else:
            open_steps[key] = name
    if open_steps:
        raise ValueError(f"{_TOOL_CALLED_MESSAGE}: {next(iter(open_steps.values()))}")


def _agy_step_was_denied(step: Mapping[str, JSONValue]) -> bool:
    info = step.get("tool_info")
    error = info.get("error") if isinstance(info, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return (
        step.get("state") == _AGY_STEP_ERROR
        and isinstance(message, str)
        and message.startswith(_AGY_DENIAL_PREFIXES)
    )


def _parse_agy(result: CommandResult, reply_file: Path | None) -> str:
    del reply_file
    events = _json_events(result.stdout)
    _refuse_agy_tool_use(events)
    body = _find_agy_result(events)
    if body is None:
        raise ValueError("output has no result event")
    if body.get("status") != _AGY_SUCCESS_STATUS:
        error = body.get("error")
        detail = _tail(error) if isinstance(error, str) else "no detail"
        raise ValueError(f"the CLI reported an error: {detail}")
    reply = body.get("response")
    if not isinstance(reply, str):
        raise ValueError("the result event has no 'response' text")
    return reply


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


def _dotted(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _child_environment(extra: Sequence[tuple[str, str]] = ()) -> dict[str, str]:
    """Return this process's environment without provider keys and the parent-session flag.

    `extra` variables are added last, so they win over inherited ones.
    """
    blocked = PROVIDER_ENV_VARS | {_PARENT_SESSION_ENV}
    kept = {name: value for name, value in os.environ.items() if name not in blocked}
    return kept | dict(extra)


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
        work_parent: Callable[[], Path | None],
    ) -> None:
        self._work_parent = work_parent
        self._backend = backend
        self._name = backend.value
        self._timeout = timeout
        self._runner = runner
        self._which = which
        self._model = model
        self._cancel = threading.Event()
        self._checked_executable: str | None = None
        """The agy executable whose version was accepted."""

    def close(self) -> None:
        """Stop in-flight CLI processes and refuse new calls. Safe to call repeatedly."""
        self._cancel.set()

    def __call__(self, request: LLMRequest, /) -> str:
        if self._cancel.is_set():
            raise RelayError(RUN_STOPPED_MESSAGE)
        system, prompt = render_prompt(request)
        # Lone surrogates cannot be encoded to UTF-8; replace them instead of failing.
        prompt = _encodable(prompt)
        system = _encodable(system) if system is not None else None
        if not prompt.strip():
            raise RelayError(f"{self._name}: the request has no user message to answer")
        prompt = _escape_slash(prompt)
        executable = self._which(_EXECUTABLES[self._backend])
        if executable is None:
            raise RelayError(
                f"{self._name} CLI not found on PATH; install it and sign in, or route to "
                "another backend"
            )
        work_dir = Path(tempfile.mkdtemp(prefix=_TEMP_PREFIX, dir=self._work_parent()))
        scratch_dir = Path(tempfile.mkdtemp(prefix=_TEMP_PREFIX))
        try:
            try:
                invocation = _BUILDERS[self._backend](
                    executable, system, prompt, self._model, scratch_dir
                )
                _write_workspace_files(work_dir, invocation.workspace_files)
            except OSError as exc:
                raise RelayError(
                    f"could not prepare the {self._name} CLI run: "
                    f"{exc.strerror or type(exc).__name__}"
                ) from exc
            if self._backend is Backend.AGY and executable != self._checked_executable:
                self._require_agy_version(executable, work_dir)
            result = self._run(invocation, work_dir)
            return self._parse(result, invocation.reply_file)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def _require_agy_version(self, executable: str, work_dir: Path) -> None:
        """Refuse an agy that is too old to honor the deny-all hook, or of unknown version."""
        result = self._run(_Invocation((executable, "--version"), stdin_text=None), work_dir)
        versions = [
            (int(major), int(minor), int(patch))
            for major, minor, patch in _VERSION_PATTERN.findall(result.stdout)
        ]
        if not versions:
            raise RelayError(f"{self._name} CLI did not report a version")
        # The output may name another version too, such as an available update.
        lowest = min(versions)
        if lowest < _AGY_MIN_VERSION:
            raise RelayError(
                f"{self._name} CLI {_dotted(lowest)} is too old to run without tools; "
                f"update it to {_dotted(_AGY_MIN_VERSION)} or later"
            )
        self._checked_executable = executable

    def _run(self, invocation: _Invocation, work_dir: Path) -> CommandResult:
        try:
            result = self._runner(
                invocation.argv,
                stdin_text=invocation.stdin_text,
                cwd=work_dir,
                env=_child_environment(invocation.env),
                timeout=self._timeout,
                cancel=self._cancel,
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
    work_parent: Callable[[], Path | None] = default_work_parent,
) -> LLMResponder:
    """Return a responder that answers each request with a one-shot CLI process.

    Args:
        backend: `Backend.CLAUDE`, `Backend.CODEX` or `Backend.AGY`.
        timeout: Seconds one CLI process may run before it is killed.
        runner: Runs the command. None uses `subprocess_runner`.
        which: Finds an executable on PATH; a test seam.
        model: A model name for the CLI's `--model`. The notebook's own model name is never
            forwarded, so None lets the CLI use its default.
        work_parent: Returns the directory to create each working directory in; a test
            seam.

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
        work_parent=work_parent,
    )
