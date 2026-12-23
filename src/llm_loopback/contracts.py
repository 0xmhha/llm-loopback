"""Types and interfaces shared by the llm-loopback modules.

The endpoint, kernel, backends, run and MCP layers exchange only the types defined here.
Keeping them in one module lets each layer be built and tested on its own.
"""

from __future__ import annotations

import enum
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeAlias

__all__ = [
    "HEADLESS_BACKENDS",
    "PROVIDER_ENV_VARS",
    "ROUTES_ENV",
    "Backend",
    "Cell",
    "CellOutput",
    "CellResult",
    "CellStatus",
    "CellType",
    "InputRequest",
    "InputResponder",
    "JSONValue",
    "KernelError",
    "LLMRequest",
    "LLMResponder",
    "LoopbackError",
    "Message",
    "NotebookError",
    "OutputKind",
    "Pending",
    "PendingKind",
    "Provider",
    "RelayError",
    "RelayEvent",
    "Role",
    "RouteSpecError",
    "RunController",
    "RunOptions",
    "RunSnapshot",
    "RunState",
    "kernel_env_remove",
    "loopback_proxy_env",
    "new_request_id",
    "parse_backend",
    "parse_routes",
    "resolve_routes",
]

JSONValue: TypeAlias = bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"] | None


# --- Errors -------------------------------------------------------------------------------


class LoopbackError(Exception):
    """Base class for every error raised by llm-loopback."""


class RelayError(LoopbackError):
    """A backend could not produce an answer for a relayed request."""


class RouteSpecError(LoopbackError, ValueError):
    """A provider route specification is malformed."""


class NotebookError(LoopbackError):
    """A notebook file cannot be read or is not a valid notebook."""


class KernelError(LoopbackError):
    """The Jupyter kernel failed to start or stopped responding."""


# --- Providers, backends and routing -------------------------------------------------------


class Provider(enum.StrEnum):
    """LLM provider APIs that the local endpoint emulates."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class Backend(enum.StrEnum):
    """Where a relayed request is answered."""

    SESSION = "session"
    """The agent CLI conversation answers through the MCP tools."""
    CLAUDE = "claude"
    """A one-shot `claude -p` process."""
    CODEX = "codex"
    """A one-shot `codex exec` process."""
    AGY = "agy"
    """A one-shot `agy --print` process."""


HEADLESS_BACKENDS: frozenset[Backend] = frozenset({Backend.CLAUDE, Backend.CODEX, Backend.AGY})

ROUTES_ENV = "LLM_LOOPBACK_ROUTES"
"""Environment variable holding a default route spec such as `openai=codex,gemini=agy`."""

_PROVIDER_ALIASES: Mapping[str, Provider] = {
    "openai": Provider.OPENAI,
    "anthropic": Provider.ANTHROPIC,
    "claude": Provider.ANTHROPIC,
    "gemini": Provider.GEMINI,
    "google": Provider.GEMINI,
}

_BACKEND_ALIASES: Mapping[str, Backend] = {
    "session": Backend.SESSION,
    "claude": Backend.CLAUDE,
    "claude-cli": Backend.CLAUDE,
    "codex": Backend.CODEX,
    "codex-cli": Backend.CODEX,
    "agy": Backend.AGY,
    "agy-cli": Backend.AGY,
    "antigravity": Backend.AGY,
}

PROVIDER_ENV_VARS: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_ORG_ID",
        "OPENAI_ORGANIZATION",
        "OPENAI_PROJECT_ID",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_AD_TOKEN",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_URL",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_APPLICATION_CREDENTIALS",
    }
)
"""Provider credentials and endpoints that the notebook kernel must not inherit.

The kernel gets placeholder values from the local endpoint instead, so notebook code never
sees a real key and never reaches a real provider by accident.
"""

_KERNEL_BLOCKED_NAME = re.compile(
    r"AWS_BEARER_TOKEN_BEDROCK"
    r"|(?:OPENAI|AZURE_(?:AI|API|OPENAI)|ANTHROPIC|CLAUDE|CODEX|GEMINI|AGY|ANTIGRAVITY"
    r"|GOOGLE_(?:AI|API|GEMINI|GENAI|GENERATIVE_AI|VERTEX)|VERTEX|VERTEXAI"
    r"|LANGCHAIN|LANGSMITH)_\w+"
)
"""Settings of the providers, the agent CLIs and LangSmith, by name.

The SDKs read many of them: keys, custom headers, proxies, gateways and tracing switches can
each send a prompt or the endpoint token somewhere else. Blocking the whole prefix also covers
names that a later SDK version adds.
"""
_KERNEL_ALLOWED_NAME = re.compile(r"\w+_MODEL(?:_ID|_NAME)?")
"""Model choices, which notebooks read themselves."""

_PROXY_ENV_VARS: frozenset[str] = frozenset({"http_proxy", "all_proxy"})
_NO_PROXY_ENV_VARS: tuple[str, ...] = ("no_proxy", "NO_PROXY")
_NO_PROXY_ALL = "*"
_LOOPBACK_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost")


def kernel_env_remove(names: Iterable[str]) -> frozenset[str]:
    """Return the variables that the notebook kernel must not inherit.

    The result has every name in `PROVIDER_ENV_VARS`, and each of `names` that belongs to a
    provider, an agent CLI or LangSmith and is not a model name. The agent CLIs themselves
    still get their own sign-in variables.
    """
    blocked = {
        name
        for name in names
        if _KERNEL_BLOCKED_NAME.fullmatch(name) and not _KERNEL_ALLOWED_NAME.fullmatch(name)
    }
    return PROVIDER_ENV_VARS | blocked


def loopback_proxy_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Return the variables that keep loopback calls away from the proxy set in `environ`.

    The provider SDKs send even `127.0.0.1` requests to an HTTP proxy unless `NO_PROXY` names
    the host. The result is empty without a proxy, because setting `NO_PROXY` alone would make
    Python ignore the proxy in the system settings.
    """
    if not any(value and name.lower() in _PROXY_ENV_VARS for name, value in environ.items()):
        return {}
    # Clients differ in which spelling they read, so both get the hosts of both.
    current = [environ.get(name, "").strip().strip(",") for name in _NO_PROXY_ENV_VARS]
    if _NO_PROXY_ALL in current:
        return dict.fromkeys(_NO_PROXY_ENV_VARS, _NO_PROXY_ALL)
    bypass = ",".join(dict.fromkeys(filter(None, (*current, *_LOOPBACK_HOSTS))))
    return dict.fromkeys(_NO_PROXY_ENV_VARS, bypass)


def parse_backend(name: str) -> Backend:
    """Return the backend for a name or alias such as `claude-cli`.

    Raises:
        RouteSpecError: The name is not a known backend.
    """
    backend = _BACKEND_ALIASES.get(name.strip().lower())
    if backend is None:
        known = ", ".join(sorted(_BACKEND_ALIASES))
        raise RouteSpecError(f"unknown backend {name.strip()!r}; expected one of: {known}")
    return backend


def parse_routes(spec: str | Iterable[str]) -> dict[Provider, Backend]:
    """Parse provider routes such as `openai=codex,gemini=agy`.

    Args:
        spec: A comma-separated string, or an iterable of `provider=backend` items. Empty
            items are ignored.

    Returns:
        Only the providers named in `spec`. Use `resolve_routes` to fill in the rest.

    Raises:
        RouteSpecError: An item has no `=`, names an unknown provider or backend, or names
            a provider twice.
    """
    items = spec.split(",") if isinstance(spec, str) else list(spec)
    routes: dict[Provider, Backend] = {}
    for raw_item in items:
        item = raw_item.strip()
        if not item:
            continue
        provider_name, separator, backend_name = item.partition("=")
        if not separator:
            raise RouteSpecError(f"route {item!r} must look like provider=backend")
        provider = _PROVIDER_ALIASES.get(provider_name.strip().lower())
        if provider is None:
            known = ", ".join(sorted(_PROVIDER_ALIASES))
            raise RouteSpecError(
                f"unknown provider {provider_name.strip()!r}; expected one of: {known}"
            )
        if provider in routes:
            raise RouteSpecError(f"provider {provider.value!r} is routed twice")
        routes[provider] = parse_backend(backend_name)
    return routes


def resolve_routes(routes: Mapping[Provider, Backend], default: Backend) -> dict[Provider, Backend]:
    """Return a route for every provider, using `default` where `routes` has none."""
    return {provider: routes.get(provider, default) for provider in Provider}


# --- Relayed requests ----------------------------------------------------------------------


class Role(enum.StrEnum):
    """Author of a message in a normalized conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class Message:
    """One message of a normalized conversation. Non-text parts are already rendered as text."""

    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """A provider API request, normalized by the endpoint.

    `params`, `tools` and `response_format` keep what the caller sent so that whoever
    answers can see it. Backends answer with text only; they never return tool calls.
    """

    request_id: str
    provider: Provider
    model: str
    messages: tuple[Message, ...]
    stream: bool = False
    params: Mapping[str, JSONValue] = field(default_factory=dict)
    tools: JSONValue = None
    response_format: JSONValue = None

    @property
    def system_prompt(self) -> str | None:
        """Return the system messages joined by blank lines, or None if there are none."""
        parts = [message.content for message in self.messages if message.role is Role.SYSTEM]
        return "\n\n".join(parts) if parts else None


@dataclass(frozen=True, slots=True)
class InputRequest:
    """A call to `input()` or `getpass()` made by notebook code."""

    request_id: str
    prompt: str
    password: bool = False


class LLMResponder(Protocol):
    """Answer a relayed LLM request with the reply text.

    Implementations block until the answer is ready. They raise `RelayError` when no
    answer can be produced.
    """

    def __call__(self, request: LLMRequest, /) -> str: ...


class InputResponder(Protocol):
    """Answer an `input()` request with the text the notebook should receive.

    Implementations raise `RelayError` when no answer can be produced.
    """

    def __call__(self, request: InputRequest, /) -> str: ...


def new_request_id() -> str:
    """Return a new random request id."""
    return uuid.uuid4().hex


class PendingKind(enum.StrEnum):
    """What a pending session request is waiting for."""

    LLM = "llm"
    INPUT = "input"


@dataclass(frozen=True, slots=True)
class Pending:
    """A request waiting for an answer from the agent CLI conversation.

    Exactly one of `llm_request` and `input_request` is set, matching `kind`.
    """

    request_id: str
    kind: PendingKind
    created_at: float
    """Wall-clock time (`time.time()`) when the request started waiting."""
    llm_request: LLMRequest | None = None
    input_request: InputRequest | None = None


@dataclass(frozen=True, slots=True)
class RelayEvent:
    """A finished relay of one LLM request, recorded for run history."""

    request_id: str
    provider: Provider
    backend: Backend
    model: str
    duration_seconds: float
    ok: bool
    error: str | None = None


# --- Notebooks and cell results ------------------------------------------------------------


class CellType(enum.StrEnum):
    """Notebook cell type."""

    CODE = "code"
    MARKDOWN = "markdown"
    RAW = "raw"


@dataclass(frozen=True, slots=True)
class Cell:
    """One notebook cell. `index` counts every cell from 0, including markdown cells."""

    index: int
    cell_type: CellType
    source: str


class OutputKind(enum.StrEnum):
    """Kind of a cell output, named as in the notebook format."""

    STREAM = "stream"
    RESULT = "execute_result"
    DISPLAY = "display_data"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class CellOutput:
    """One output of an executed cell.

    `text` is a plain-text rendering: the stream text, the `text/plain` value, or the
    traceback without ANSI colors. `data` keeps the full MIME bundle of results and
    displays so an executed notebook can be written back.
    """

    kind: OutputKind
    text: str
    stream_name: str | None = None
    data: Mapping[str, JSONValue] = field(default_factory=dict)


class CellStatus(enum.StrEnum):
    """How the execution of one cell ended."""

    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class CellResult:
    """The result of executing one code cell."""

    index: int
    status: CellStatus
    outputs: tuple[CellOutput, ...] = ()
    execution_count: int | None = None
    error_name: str | None = None
    error_value: str | None = None
    skipped_lines: tuple[str, ...] = ()
    """Source lines that were not executed, such as package installs."""


# --- Runs ----------------------------------------------------------------------------------


class RunState(enum.StrEnum):
    """Lifecycle state of a notebook run."""

    RUNNING = "running"
    """Cells are executing and nothing waits for the agent CLI conversation."""
    WAITING = "waiting"
    """At least one request waits for an answer from the agent CLI conversation."""
    DONE = "done"
    """Every selected cell ran, or the run continued past cell errors as asked."""
    ERROR = "error"
    """The run stopped early: the kernel failed, or a cell failed and stop_on_error is set."""
    STOPPED = "stopped"
    """The run was stopped on request."""


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Everything needed to start a notebook run."""

    notebook: Path
    routes: Mapping[Provider, Backend]
    """A backend for every provider. Build it with `resolve_routes`."""
    cells: tuple[int, ...] | None = None
    """Notebook cell indices to run, in order. None runs every code cell."""
    python: str | None = None
    """Python executable for the kernel. It must have ipykernel. None uses this interpreter."""
    cwd: Path | None = None
    """Kernel working directory. None uses the notebook's directory."""
    allow_installs: bool = False
    """Run `!pip install` and `%pip install` lines instead of skipping them."""
    colab_shim: bool = True
    """Provide a minimal `google.colab` module (userdata, drive) in the kernel."""
    cell_timeout: float | None = 600.0
    stop_on_error: bool = True
    headless_timeout: float = 300.0
    """Timeout in seconds for one headless CLI answer."""


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """A consistent view of a run at one moment."""

    run_id: str
    state: RunState
    notebook: Path
    current_cell: int | None
    cells: tuple[CellResult, ...]
    """Finished cells, in execution order."""
    pending: tuple[Pending, ...]
    """Requests waiting for the agent CLI conversation, oldest first."""
    relays: tuple[RelayEvent, ...]
    error: str | None = None


class RunController(Protocol):
    """Run management as the MCP layer uses it. `run.RunManager` implements it."""

    def start(self, options: RunOptions) -> str:
        """Start a run in the background and return its run id."""
        ...

    def wait(self, run_id: str, timeout: float) -> RunSnapshot:
        """Return once the run is not RUNNING or `timeout` seconds pass.

        Raises:
            KeyError: No run has this id.
        """
        ...

    def respond(self, run_id: str, request_id: str, text: str) -> None:
        """Answer a pending request of a run.

        Raises:
            KeyError: No run has this id, or the run has no such pending request.
        """
        ...

    def stop(self, run_id: str) -> RunSnapshot:
        """Stop a run, cancel its pending requests and return its final snapshot.

        Raises:
            KeyError: No run has this id.
        """
        ...

    def close(self) -> None:
        """Stop every run and release kernels and endpoints."""
        ...
