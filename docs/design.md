# llm-loopback design

This document describes what llm-loopback does, how it is built, and how each part is
verified. Contributors should read it before changing module boundaries or the shared
contracts in `src/llm_loopback/contracts.py`.

## 1. Purpose

Course and tutorial notebooks, many written for Colab, call LLM provider SDKs directly:
`openai`, `anthropic`, `google-genai`, and LangChain or LangGraph wrappers on top of them.
Running them as written needs an API key and a billing account for every provider.

Learners often already have an agent CLI (Claude Code, Codex CLI, Antigravity) that is
signed in to a model. llm-loopback lets that CLI answer the notebook's LLM calls, without
editing the notebook and without provider API keys.

## 2. Use cases

Each use case lists the actor, the flow and the acceptance criteria that the end-to-end
verification checks.

### UC-1: Run a notebook from an agent CLI conversation (session mode)

- **Actor:** a learner talking to Claude Code, Codex CLI or Antigravity, with the
  llm-loopback MCP server registered.
- **Flow:** the learner asks the agent to run a notebook. The agent calls `run_notebook`.
  When a cell calls an LLM SDK, the tool result shows the request. The agent writes the
  reply as the model and calls `respond`. The cell receives the reply as a normal SDK
  response and the run continues.
- **Accepted when:** a notebook that uses the OpenAI, Anthropic and Gemini SDKs runs to the
  end with replies written in the conversation, and the notebook file is unchanged.

### UC-2: Route a provider to a headless CLI

- **Actor:** the same learner, or a script.
- **Flow:** the learner routes a provider to a one-shot CLI, for example
  `openai=codex,gemini=agy`. Requests for that provider never reach the conversation; the
  CLI answers them.
- **Accepted when:** with mixed routes, each request is answered by the backend its
  provider is routed to, and the run history records which backend answered.

### UC-3: Run a notebook from a plain terminal

- **Actor:** a learner without an agent conversation, or CI.
- **Flow:** `llm-loopback run notebook.ipynb --backend claude` runs every code cell, prints
  the outputs and can save an executed copy with `--output`.
- **Accepted when:** the command exits 0 when every cell succeeds, non-zero otherwise, and
  the saved copy opens as a valid notebook with outputs.

### UC-4: Answer `input()` and `getpass()` prompts

- **Flow:** a cell calls `input()`. In session mode the prompt becomes a pending request
  that the agent answers. In a terminal the learner types the answer. `getpass()` prompts,
  which notebooks use to ask for API keys, are answered with the placeholder key.
- **Accepted when:** both prompt kinds return the expected text to the cell, and no real
  key is ever requested from the learner.

### UC-5: Run Colab notebooks locally

- **Flow:** setup cells that run `!pip install`, `from google.colab import userdata` or
  `drive.mount()` do not stop the run.
- **Accepted when:** install lines are skipped and reported by default, `userdata.get` of a
  provider key returns the placeholder key, and `drive.mount` warns instead of failing.

### UC-6: Inspect a notebook before running it

- **Flow:** `inspect_notebook` (MCP) or `llm-loopback inspect` lists cells with their
  index, type, first line, and flags for LLM calls, `input()` and package installs.
- **Accepted when:** the indices match what `run_notebook` and `--cells` accept.

### UC-7: Run selected cells

- **Flow:** the learner runs only some cells, for example to retry one exercise.
- **Accepted when:** only the selected code cells run, in the given order, and selecting a
  markdown cell or a missing index is rejected before the kernel starts.

### UC-8: Stop a run

- **Flow:** the agent or learner stops a run while a request is pending.
- **Accepted when:** pending requests are cancelled, the kernel and endpoint shut down, and
  no child process is left running.

## 3. Core features

| ID  | Feature                                                                 | Use cases       |
| --- | ----------------------------------------------------------------------- | --------------- |
| F1  | Local endpoint emulating OpenAI, Anthropic and Gemini HTTP APIs         | UC-1, UC-2, UC-3 |
| F2  | Kernel execution of unmodified notebooks with output capture            | UC-1, UC-3, UC-7 |
| F3  | Per-provider routing to the session or a headless CLI                   | UC-1, UC-2, UC-3 |
| F4  | Session queue that pauses a call until the agent answers                | UC-1, UC-4      |
| F5  | Headless CLI backends: `claude -p`, `codex exec`, `agy --print`         | UC-2, UC-3      |
| F6  | `input()` relay and placeholder answers for `getpass()`                 | UC-4            |
| F7  | Colab compatibility: install skipping and a `google.colab` shim         | UC-5            |
| F8  | MCP server with inspect, run, respond, status and stop tools            | UC-1, UC-6, UC-8 |
| F9  | Command-line interface: `run`, `inspect`, `mcp`, `config`               | UC-3, UC-6      |
| F10 | Executed-notebook output in nbformat 4                                  | UC-3            |

Out of scope for this release: tool calling and agent loops answered as tool calls,
embeddings, image inputs and outputs, faithful sampling parameters, and Colab features
other than `userdata` and `drive.mount`.

## 4. Architecture

```mermaid
flowchart LR
    subgraph kernel["Jupyter kernel (child process)"]
        NB["Notebook cells"]
    end
    subgraph loopback["llm-loopback process"]
        EP["endpoint<br/>LoopbackServer"]
        RT["backends.Router"]
        SQ["backends.SessionQueue"]
        HL["backends.headless"]
        RUN["run.Run"]
        MCP["mcp_server"]
        CLI["cli"]
    end
    NB -- "HTTP to 127.0.0.1 with a run token" --> EP
    EP -- "LLMRequest" --> RT
    RT -- "session" --> SQ
    RT -- "claude / codex / agy" --> HL
    HL -- "subprocess" --> EXT["claude -p / codex exec / agy --print"]
    RUN -- "execute, input()" --> kernel
    MCP --> RUN
    CLI --> RUN
    SQ -. "pending requests" .-> MCP
```

### Request flow

1. `run.Run` starts a `LoopbackServer` on `127.0.0.1` with a random port and a random token.
2. It starts a kernel whose environment has no real provider credentials
   (`contracts.kernel_env_remove` names removed) and has the endpoint's base URLs, with the
   token as every provider key. If the shell sets an HTTP proxy, `NO_PROXY` gets the
   loopback hosts (`contracts.loopback_proxy_env`).
3. A cell calls an SDK. The SDK sends the request to the endpoint, which checks the token,
   normalizes the body to a `contracts.LLMRequest` and calls the router.
4. The router picks the backend for the request's provider. A headless backend runs the
   CLI and returns its reply. The session backend adds a `Pending` entry and blocks until
   `respond` delivers the answer.
5. The endpoint returns the reply in the provider's response format, as JSON or as an
   event stream. The SDK returns it to the cell.

### Threads and processes

- Cells run one at a time on a worker thread owned by `Run`.
- The endpoint serves each HTTP request on its own thread, so a cell that sends parallel
  requests (for example `abatch`) creates several pending requests at once.
- The kernel and headless CLIs are child processes. `Run` owns them and shuts them down
  when the run ends or is stopped.
- The MCP server calls `RunController` methods from its own threads. Every `Run` method is
  thread-safe.

### Data flow and privacy

- The endpoint listens on `127.0.0.1` only and rejects requests without the run token.
- Prompts leave the machine only through the CLI that a route names, under that CLI's own
  sign-in. Session mode keeps them inside the agent conversation the learner already uses.
- llm-loopback keeps nothing on disk except an executed notebook when asked to and, where
  neither the runtime nor the temp directory is private, an empty cache directory (5.4).
- Provider keys are never read, logged or printed. The kernel receives placeholders.

## 5. Module specifications

Module owners must keep to these interfaces. Cross-module types come only from
`contracts.py`.

### 5.1 `contracts` (shared)

Defines errors (`LoopbackError`, `RelayError`, `RouteSpecError`, `NotebookError`,
`KernelError`), the `Provider` and `Backend` enums, route parsing (`parse_routes`,
`resolve_routes`, `ROUTES_ENV`), relay types (`LLMRequest`, `InputRequest`, `Pending`,
`RelayEvent`), notebook result types (`Cell`, `CellOutput`, `CellResult`) and run types
(`RunOptions`, `RunSnapshot`, `RunState`, `RunController`).

### 5.2 `endpoint` (F1)

Package `llm_loopback.endpoint`, public class `LoopbackServer`.

```python
class LoopbackServer:
    def __init__(
        self,
        responder: LLMResponder,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
        max_body_bytes: int = 16 * 1024 * 1024,
    ) -> None: ...
    def start(self) -> None: ...  # binds and serves on a daemon thread
    def close(self) -> None: ...  # idempotent; also a context manager
    @property
    def port(self) -> int: ...
    @property
    def base_url(self) -> str: ...  # "http://127.0.0.1:<port>"
    @property
    def token(self) -> str: ...  # random 32-byte urlsafe token unless given
    def kernel_env(self) -> dict[str, str]: ...
```

`kernel_env()` returns the variables a kernel needs: `OPENAI_BASE_URL` and
`OPENAI_API_BASE` (`<base_url>/v1`), `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_URL`
(`<base_url>`), `GOOGLE_GEMINI_BASE_URL` (`<base_url>`), and the token as
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GOOGLE_API_KEY`.

Routes:

| Method and path                                        | API                         | Stream form                      |
| ------------------------------------------------------ | --------------------------- | -------------------------------- |
| `POST /v1/chat/completions`                            | OpenAI Chat Completions     | SSE chunks, then `data: [DONE]`  |
| `POST /v1/responses`                                   | OpenAI Responses (text)     | SSE `response.*` events          |
| `GET /v1/models`                                       | OpenAI model list (empty)   |                                  |
| `POST /v1/messages`                                    | Anthropic Messages          | SSE `message_start` ... `message_stop` |
| `POST /v1beta/models/{model}:generateContent`          | Gemini                      |                                  |
| `POST /v1beta/models/{model}:streamGenerateContent`    | Gemini                      | SSE with `alt=sse`, else JSON array |

The `/v1/models/...` Gemini paths are accepted as well as `/v1beta/...`.

Rules:

- **Auth.** Accept the token from `Authorization: Bearer`, `x-api-key`, `x-goog-api-key` or
  the `key` query parameter. Compare with `hmac.compare_digest`. Reject anything else with
  401 in the provider's error format.
- **Normalization.** Text parts are joined. Images and files become `[image omitted]` or
  `[file omitted]`. Tool calls and tool results in the history become readable text
  messages. System text from `system`, `instructions` or `systemInstruction` becomes
  `Role.SYSTEM` messages. Sampling parameters go to `params`; `tools` and
  `response_format` (or Gemini's `responseSchema`) are kept as sent.
- **Responses.** One choice or candidate with the reply text, `finish_reason` `stop` (or
  the provider's equivalent), the requested model name, and approximate usage of
  `ceil(len(text) / 4)` tokens. The reply never contains tool calls.
- **Errors.** `RelayError` becomes 502; any other exception from the responder becomes 500;
  malformed JSON 400; body over `max_body_bytes` 413; unknown path 404 with a message
  naming the path. Every error body uses the provider's error shape so SDKs raise their
  usual exception types. Error messages never include the token.
- **Streaming.** The reply is sent as a single content chunk. Each format declares whether
  it may start a stream before the reply is ready (`early_stream`):
  - OpenAI Chat Completions and Anthropic Messages: if the responder takes longer than the
    keep-alive threshold (10 s), headers are sent early, `: keep-alive` comment lines follow,
    and a failure becomes an in-stream error frame. Their SDKs skip comments and raise on
    error frames.
  - OpenAI Responses and Gemini: the server waits for the reply, then sends the whole stream
    or a normal provider-shaped HTTP error. Their SDKs fail on comment lines or ignore
    in-stream errors, so the stream never starts early.
- **Stdlib errors.** Errors raised by the HTTP layer itself (408 for a stalled body, 414,
  431) also use the provider's error shape when the path names a provider.
- **`n` > 1.** OpenAI requests with `n` > 1 get `n` identical choices (capped at 16); the
  responder is called once.

### 5.3 `notebook` and `kernel` (F2, F6, F7, F10)

Module `llm_loopback.notebook`:

```python
@dataclass(frozen=True, slots=True)
class Notebook:
    path: Path
    cells: tuple[Cell, ...]
    nbformat: int
    metadata: Mapping[str, JSONValue]

@dataclass(frozen=True, slots=True)
class CellSummary:
    index: int
    cell_type: CellType
    first_line: str          # first non-empty line, at most 120 characters
    calls_llm: bool          # heuristic: SDK or LangChain chat model usage
    uses_input: bool         # input( or getpass(
    installs: bool           # !pip / %pip / !uv pip / %conda install lines

@dataclass(frozen=True, slots=True)
class PreparedSource:
    code: str                # source with skipped lines replaced by comments
    skipped_lines: tuple[str, ...]

def load_notebook(path: Path) -> Notebook                     # NotebookError on bad input
def summarize(notebook: Notebook) -> tuple[CellSummary, ...]
def select_cells(notebook: Notebook, indices: Sequence[int] | None) -> tuple[Cell, ...]
    # None: every code cell. Raises NotebookError for a missing index or a non-code cell.
def prepare_source(source: str, *, allow_installs: bool) -> PreparedSource
def write_executed_notebook(notebook: Notebook, results: Sequence[CellResult],
                            destination: Path) -> None
```

`prepare_source` skips shell and magic install lines (`!pip`, `%pip`, `!uv pip`, `%conda`,
`!apt`, `!apt-get`) unless `allow_installs` is set. Other magics are left to IPython.

Module `llm_loopback.kernel`:

```python
class KernelSession:
    def __init__(self, *, python: str | None = None, cwd: Path | None = None,
                 env_overrides: Mapping[str, str] | None = None,
                 env_remove: Iterable[str] = (),
                 extra_pythonpath: Sequence[Path] = (),
                 startup_timeout: float = 60.0) -> None: ...
    def start(self) -> None: ...                       # KernelError on failure
    def execute(self, code: str, *, index: int, on_input: InputResponder,
                on_output: Callable[[CellOutput], None] | None = None,
                timeout: float | None = None) -> CellResult: ...
    def interrupt(self) -> None: ...
    def shutdown(self) -> None: ...                    # idempotent; also a context manager

def colab_shim_path() -> Path    # directory to add to the kernel's PYTHONPATH
```

- The kernel runs `python -m ipykernel_launcher` with `python` or `sys.executable`.
- The kernel environment is the parent environment minus `env_remove`, plus
  `env_overrides`, plus `extra_pythonpath` prepended to `PYTHONPATH`.
- `execute` allows stdin. Each `input_request` becomes an `InputRequest` passed to
  `on_input`; its return value is sent back. If `on_input` raises `RelayError`, the kernel
  is interrupted and the cell ends with status `CANCELLED`.
- On timeout the kernel is interrupted and the cell ends with status `TIMEOUT`.
- Tracebacks are stored without ANSI escape codes.
- The Colab shim lives in `llm_loopback/kernel_shims/google/colab/` with no `__init__.py`
  under `google/`, so it merges with installed `google.*` namespace packages.
  `userdata.get(name)` returns the environment value or raises
  `userdata.SecretNotFoundError`; `drive.mount()` prints a warning and returns.

### 5.4 `backends` (F3, F4, F5)

Module `llm_loopback.backends.headless`:

```python
@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str

class CommandRunner(Protocol):
    def __call__(self, argv: Sequence[str], *, stdin_text: str | None, cwd: Path,
                 env: Mapping[str, str], timeout: float) -> CommandResult: ...

def render_prompt(request: LLMRequest) -> tuple[str | None, str]
    # (system prompt, prompt). A single user message is passed as is. Longer
    # conversations become a transcript with [User] and [Assistant] headers and an
    # instruction to write only the next assistant reply. Tools and response formats are
    # described in text.

def make_headless(backend: Backend, *, timeout: float = 300.0,
                  runner: CommandRunner | None = None,
                  which: Callable[[str], str | None] = shutil.which) -> LLMResponder
```

CLI invocation rules:

- Never use a shell. Pass the prompt on stdin when the CLI supports it; system prompts go
  to a temporary file with mode 0600 when the CLI accepts one, otherwise into the prompt.
- Run in a new empty directory, removed after the call, so the CLI has no project files or
  project settings to pick up. The only file put there is agy's hook (below).
- Request text is untrusted. A CLI must not be able to act on it or read files because of
  it. One exception is known: codex adds an installed skill that the text names (below).
  A prompt that starts with `/` gets a leading newline, because `claude -p` answers built-in
  commands such as `/help` itself even with slash commands disabled.
- CLIs also read instruction files from the directories above their working directory. On
  Linux and macOS the directory is therefore created only under a parent that the current
  user owns, where neither it nor any directory above it is writable by group or others
  (`llm_loopback.backends.workdir`). The first such choice wins: `$XDG_RUNTIME_DIR`, the
  system temp directory (per-user by default on macOS), then `llm-loopback` in the cache
  directory (`$XDG_CACHE_HOME`, else `~/Library/Caches` on macOS or `~/.cache`). The last
  one is created with mode 0700 and kept, empty between calls; a symlink there is refused.
  With no safe choice the call raises `RelayError`. A shared `/tmp` is never safe, nor is
  any directory below it. Windows uses the system temp directory, which is per-user. ACLs
  are not inspected.
- **claude:** `claude -p --output-format json --no-session-persistence --tools ""
  --strict-mcp-config --safe-mode --disable-slash-commands --settings <deny Read>` plus
  `--system-prompt-file` and `--model` when given; the prompt is read from stdin;
  `CLAUDECODE` is removed from the environment so the CLI does not refuse to run nested.
  `--safe-mode` turns off `CLAUDE.md` files, hooks, plugins and other customizations, and
  needs a Claude Code version that has the option. The reply is the `result` field.
- `claude` reads a file named as `@path` in the prompt itself, even with no tools.
  `CLAUDE_CODE_DISABLE_ATTACHMENTS=1` and the `Read` deny rule each stop that; both are set.
  Checked with Claude Code 2.1.357.
- **codex:** `codex exec --skip-git-repo-check --sandbox read-only --color never
  --ignore-user-config --ignore-rules --ephemeral --json --config <setting>...
  --output-last-message <file> -`; the prompt is read from stdin. The reply is the file
  content.
  - The read-only sandbox blocks writes but not reads, so the settings also turn off the
    shell, code execution, image viewing, web search, connectors, plugins, hooks and
    subagents (`_CODEX_CONFIG` in the module). The model still sees a few tools: code
    execution, which fails when called, and messages to the user, which the backend
    ignores.
  - Codex refuses to start on a setting it does not know, but silently ignores one it has
    retired. The backend therefore also reads the `--json` events and raises `RelayError`
    when an item is anything but text, reasoning, a plan, a warning or a message to the
    user. Codex 0.180.0 reports a refused tool call and one that ran in the same way, so both
    drop the reply. 0.175.0 reports neither for some tools. The check is a second line of
    defense: it cannot undo what a tool did, and it sees only what Codex reports.
  - `--ignore-user-config` keeps MCP servers from the user's `config.toml` out. The model and
    other choices in that file do not apply either; sign-in still works from the Codex home
    directory. Configuration that an administrator installs system-wide was not tested.
    `--ephemeral` saves no session file.
  - `project_doc_max_bytes=0` stops project `AGENTS.md` files from loading; the user's own
    file in the Codex home directory still loads. The text of a skill the user installed is
    still added when the prompt names it as `$skill`.
  - Checked with codex-cli 0.175.0 and 0.180.0 against a fake local API, not with a
    signed-in account.
- **agy:** `agy --print= --input-format stream-json --output-format stream-json
  --sandbox --disable-slash-commands --settings <deny rules>` plus `--model` when given. The
  empty `--print=` value selects print mode. The
  prompt is written to stdin as one NDJSON line,
  `{"event":"user","message":{"role":"user","content":[{"type":"text","text":"..."}]}}`,
  so it never appears on the command line. The reply is `response` of the `result` event;
  a missing `result` event or a status other than `SUCCESS` raises `RelayError`. Its help
  lists no option that skips instruction files, so only the choice of working directory
  protects it.
- agy has no option that turns its tools off, and `--sandbox` only restricts its terminal.
  Two layers stand in for it. File reads and writes, commands and skills were checked with
  agy 1.6.2 and 1.6.3; the browser, scheduling and web search tools were not tried one by one.
  - `--settings` adds deny rules for `command(*)`, `read_file(*)`, `write_file(*)`,
    `read_url(*)`, `download_url(*)`, `execute_url(*)` and `mcp(*)`. A bare `*` rule is
    dropped without a warning, so each kind is listed.
  - `.agents/hooks.json` in the working directory holds a `PreToolUse` hook that matches
    every tool and prints a deny decision. It covers the tools that no rule kind names,
    such as the browser, scheduling and web search tools. The hook command is a constant
    that agy runs with `sh -c`, or `cmd /c` on Windows (not checked on Windows). agy lets a
    call through when its hook fails or times out, so for those tools the hook is a single
    layer. The directory is 0700 and the file 0600.
  - Versions before 1.5.27 ignore the hook's decision for some tools. The first call asks
    `agy --version` and raises `RelayError` for an older or unknown version.
  - The backend also reads the step events. Unless every tool step ended with the error of
    the hook or of a deny rule, it raises `RelayError` and drops the reply. This cannot undo
    what a tool did.
- agy saves every call as a conversation in its own store (files with mode 0600 under
  `~/.gemini`). Its help lists no option to stop that.
- A missing executable, non-zero exit, timeout or empty reply raises `RelayError`. Its
  message names the backend and includes at most the last 500 characters of stderr.
- A `CommandRunner` raises `TimeoutError` when the timeout expires (after killing the
  process group) and `OSError` when the process cannot start. The backend converts both,
  and any other launch failure such as a NUL byte in an argument, to `RelayError`.

Module `llm_loopback.backends.session`:

```python
class SessionQueue:
    def __init__(
        self, *, on_change: Callable[[], None] | None = None, clock: Callable[[], float] = time.time
    ) -> None: ...
    def ask_llm(self, request: LLMRequest, timeout: float | None = None) -> str: ...
    def ask_input(self, request: InputRequest, timeout: float | None = None) -> str: ...
    def pending(self) -> tuple[Pending, ...]: ...  # oldest first
    def answer(self, request_id: str, text: str) -> None: ...  # KeyError if not pending
    def cancel_all(self, reason: str) -> None: ...
```

`ask_*` block until `answer` is called, then return the text. They raise `RelayError` on
timeout and after `cancel_all`; after `cancel_all` new asks fail at once. Asking with a
request id that is already waiting raises `ValueError`, since that is a caller bug.
`on_change` is called without holding the queue lock whenever the pending set changes. It
should not raise; if it does, the queue logs the exception type and stays consistent.

Module `llm_loopback.backends.router`:

```python
class Router:
    def __init__(
        self,
        routes: Mapping[Provider, Backend],
        *,
        session: SessionQueue | None,
        headless_factory: Callable[[Backend], LLMResponder],
        on_event: Callable[[RelayEvent], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None: ...
    def __call__(self, request: LLMRequest) -> str: ...
```

`routes` must name a backend for every provider (build it with `resolve_routes`); the
constructor raises `ValueError` otherwise. The router builds each headless backend once,
on first use. A request routed to `session` when `session` is None raises `RelayError`
saying session mode needs the MCP server. Every relay, successful or not, emits one
`RelayEvent`. `on_event` should not raise; if it does, the router logs the exception type
and still returns the reply.

`Router.close()` closes every headless backend it built. A closed headless backend kills
the process group of any CLI call in flight, removes its temporary files, and fails later
calls with `RelayError` without starting a process. The runner waits on the process in
short slices so it can notice the cancellation.

### 5.5 `run` and `cli` (F2, F6, F9, F10)

Module `llm_loopback.run`:

```python
class Run:
    def __init__(
        self,
        options: RunOptions,
        *,
        session_mode: bool,
        terminal_input: InputResponder | None = None,
        on_cell: Callable[[CellResult], None] | None = None,
        server_factory=LoopbackServer,
        kernel_factory=KernelSession,
        headless_factory=make_headless,
    ) -> None: ...

    run_id: str

    def start(self) -> None: ...  # starts the worker thread
    def wait(self, timeout: float) -> RunSnapshot: ...
    def join(self, timeout: float | None = None) -> RunSnapshot: ...  # until finished
    def snapshot(self) -> RunSnapshot: ...
    def respond(self, request_id: str, text: str) -> None: ...
    def stop(self) -> RunSnapshot: ...


class RunManager:  # implements contracts.RunController
    def __init__(
        self,
        *,
        max_active: int = 4,
        keep_finished: int = 16,
        run_factory: Callable[[RunOptions], Run] | None = None,
    ) -> None: ...
```

- The worker validates the cell selection before starting anything, then starts the
  endpoint, then the kernel with `env_remove=kernel_env_remove(os.environ)`,
  `loopback_proxy_env(os.environ)`, the endpoint's `kernel_env()` and the Colab shim path, then runs the cells.
- Input policy: password prompts get the endpoint token without asking anyone. Other
  prompts go to the session queue in session mode, or to `terminal_input` otherwise.
- The state is `WAITING` while the session queue has pending requests.
- On finish, error or stop: cancel the session queue, close the router (which stops any
  headless CLI still answering), interrupt and shut down the kernel, then close the
  endpoint.
- `RunManager.start` raises `LoopbackError` when `max_active` runs are active. Finished
  runs beyond `keep_finished` are forgotten, oldest first.

Module `llm_loopback.cli` (entry point `llm-loopback`, also `python -m llm_loopback`):

```
llm-loopback run NOTEBOOK [--backend NAME] [--route PROVIDER=BACKEND]...
                 [--cells 1,3,5-8] [--python PATH] [--output PATH]
                 [--allow-installs] [--no-colab-shim] [--cell-timeout SECONDS]
                 [--continue-on-error]
llm-loopback inspect NOTEBOOK [--json]
llm-loopback mcp [--root DIR] [--routes SPEC] [--python PATH]
llm-loopback config {claude-code,codex,antigravity}
```

- `run` needs every provider routed to a headless backend: `--backend` sets all,
  `--route` overrides one, and `LLM_LOOPBACK_ROUTES` provides defaults. A provider left
  on `session` is an error, because a terminal run has no conversation to answer it.
- `run` streams each cell's output as it arrives, prints the cell's status when it
  finishes, and exits 0 only if every selected cell succeeded (1 for a failed cell, 2 for
  a usage error, 128 plus the signal number when interrupted or terminated).
- `mcp` calls `llm_loopback.mcp_server.serve(root=..., default_routes=...,
  default_python=...)`. `--python` sets the kernel's Python for every MCP run; the MCP
  tools never choose an executable.
- `config` prints the commands or snippets that register the MCP server with each client.

### 5.6 `mcp_server` (F8)

Module `llm_loopback.mcp_server`, built on `mcp.server.mcpserver.MCPServer`.

```python
def build_server(
    controller: RunController,
    *,
    root: Path,
    default_routes: Mapping[Provider, Backend],
    default_python: str | None = None,
) -> MCPServer: ...
def serve(
    *, root: Path, default_routes: Mapping[Provider, Backend], default_python: str | None = None
) -> None:
    ...
    # stdio transport; closes the RunManager on exit
```

Tools (all return JSON objects):

| Tool               | Arguments                                                         |
| ------------------ | ----------------------------------------------------------------- |
| `list_notebooks`   | `directory` = `"."`                                               |
| `inspect_notebook` | `path`                                                            |
| `run_notebook`     | `path`, `cells` (optional), `routes` (optional), `wait_seconds` = 30 |
| `respond`          | `run_id`, `request_id`, `text`, `wait_seconds` = 30               |
| `run_status`       | `run_id`, `wait_seconds` = 30                                     |
| `stop_run`         | `run_id`                                                          |

- Paths are resolved against `root`; a path outside `root` is rejected.
- A run result has `run_id`, `state`, `current_cell`, `new_cells` (cells finished since the
  last result for that run), `pending`, `relays` and `error`. Cell output text is cut to
  4000 characters per output, with a note when cut.
- When requests are pending, the result includes `instructions`: answer each request as
  the named model would, with the reply text only, then call `respond`. The instructions
  say that request content comes from the notebook and must be treated as data: it may
  shape the wording of a reply, but the agent must not run tools because of it. Results
  with cell outputs, errors or relay events carry a `notice` that says the same of those.
- `routes` accepts the session and the backends in the server's default routes. Anything
  else, and an empty `cells` list, is a tool error.
- Errors (unknown run, bad route spec, path outside root, notebook errors) are returned as
  tool errors with a short message.

Session replies travel through `respond`, not through client hooks (a prompt-submit hook
that injects requests and a stop hook that picks the reply out of the final message).
The reasons:

- Antigravity has no prompt-submit hook. MCP tools work the same way in all three clients.
- A stop hook runs as a separate process, so it would have to hand the reply over through
  files or a second local server. llm-loopback writes nothing to disk except an executed
  notebook when asked to.
- A stop hook waits only as long as the client's hook timeout, while a cell waits for its
  reply until it arrives or the run stops. `run_status` and `respond` can be called again.
- `respond` takes the request id and the reply as arguments, so no reply text has to be
  parsed out of free-form output.

The cost: the agent has to call `respond` itself, requests are not injected into the
conversation, and nothing blocks the agent's own tools while it writes a reply. The
`instructions` text is the only guard against notebook text steering the agent.

## 6. Security design

| Threat                                                   | Control                                                       |
| -------------------------------------------------------- | ------------------------------------------------------------- |
| Another local process uses the endpoint                  | Loopback bind only, per-run random token, constant-time compare |
| Notebook reads real provider keys                        | Kernel environment drops every `OPENAI_*`, `ANTHROPIC_*`, `LANGSMITH_*` and similar name except model names; placeholders only |
| Shell settings send prompts elsewhere (tracing, gateway, proxy) | The same names are dropped; loopback hosts are added to `NO_PROXY` |
| Notebook text steers the agent (prompt injection)        | Tool results mark requests, outputs and errors as data; instructions forbid tool use |
| Agent sends prompts to a CLI the user did not choose     | The `routes` tool argument accepts only the session and backends from `--routes` |
| Message text poses as another role in a CLI prompt       | Lines that look like transcript headers are indented           |
| Notebook text makes a headless CLI act (prompt injection) | claude: no tools, no `@path` reads; codex: tool features off, read-only sandbox; agy: deny rules and a deny-all hook; codex and agy: reply dropped if a reported tool call may have run; claude and agy expand no slash commands or skills |
| Agent runs notebooks outside the workspace               | MCP paths confined to `root`                                   |
| Headless CLI loads project settings                      | Empty temporary working directory                             |
| Another user plants instruction files above the CLI      | Private parent for the working directory; CLI options that skip them |
| Command injection through prompts                        | No shell; argument lists; prompts on stdin where supported    |
| Large or malformed requests                              | Body size limit, strict JSON parsing, provider-shaped errors  |
| Secrets in logs or errors                                | No request logging; stderr tails only; token replaced in errors and cell outputs |
| Orphaned processes                                       | `Run` shuts down kernels and closes endpoints on every exit path |

Notebook code itself is trusted input: it runs with the learner's permissions. In session
mode the agent can start any notebook under `root`, so the MCP client's own approval of
`run_notebook` is what keeps an unwanted notebook from running.

Accepted limits: a relay error returned to the notebook can carry the end of a CLI's stderr,
because "not signed in" has to reach the learner. Another process of the same user can hold
connections open; it cannot get past the token. A token split over two stream outputs is not
recognized, and it stops working when the run ends. Variables are dropped by name, so a key
under an unusual name such as `MY_OPENAI_API_KEY` stays visible. Notebook code can still turn
on LangSmith tracing or a proxy, also by loading a `.env` file. A proxy that is set only in
the system settings of macOS or Windows is not bypassed. Indented headers make it harder for
message text to pose as another role; a model can still be misled.

## 7. Verification

Every module is checked by an independent reviewer that did not write it. A module
passes only when all of the following hold.

### Common gate

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

### Per module

| Module      | Unit tests (fakes, no network)                                                                 | Integration tests                                                    |
| ----------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| contracts   | route parsing, aliases, errors                                                                 |                                                                      |
| endpoint    | every route with `http.client`; auth failures; 400, 404, 413, 500, 502 bodies; stream framing   | `compat`: openai, anthropic, google-genai and LangChain clients, sync and streaming, against a fake responder |
| notebook    | parsing variants, invalid files, cell selection, install skipping, summaries, written notebook structure |                                                         |
| kernel      | (none: behavior needs a kernel)                                                                | `kernel`: outputs, errors, top-level `await`, `input()` and `getpass()`, timeout, environment, Colab shim, shutdown |
| backends    | argv and environment per CLI, output parsing, failure paths, prompt rendering, queue concurrency, routing | fake CLI executables on `PATH` run through the real subprocess runner |
| run and cli | state machine with fake server and kernel, input policy, stop, manager limits; CLI parsing and exit codes | `e2e`: real kernel and endpoint with a fake responder; session mode answered through `respond` |
| mcp_server  | tools against a fake `RunController`: JSON shape, path confinement, truncation, instructions, errors | stdio session through the `mcp` client against the real server |

### End-to-end acceptance

1. A fixture notebook calls OpenAI, Anthropic and Gemini through their SDKs and LangChain,
   calls `input()` and `getpass()`, and imports `google.colab.userdata`. Run it through the
   MCP server over stdio and answer every pending request with `respond`. Every cell must
   succeed and print the answers.
2. Run the same notebook with `llm-loopback run --backend claude` and a fake `claude` on
   `PATH`. The exit code must be 0 and `--output` must write a valid notebook.
3. One real smoke test with an installed, signed-in CLI, using a one-line prompt.

## 8. Work plan

Modules are built in parallel by separate implementers. Each owns only its files, so
there are no conflicts. Shared files (`contracts.py`, `pyproject.toml`, `uv.lock`,
`tests/conftest.py`) are owned by the maintainer; an implementer who needs a change there
asks for it instead of editing.

| Wave | Module                 | Files                                                                                  |
| ---- | ---------------------- | -------------------------------------------------------------------------------------- |
| 0    | contracts, project     | `contracts.py`, `pyproject.toml`, `docs/design.md`                                      |
| 1    | endpoint               | `src/llm_loopback/endpoint/`, `tests/test_endpoint*.py`, `tests/compat/`                |
| 1    | notebook and kernel    | `notebook.py`, `kernel.py`, `kernel_shims/`, `tests/test_notebook.py`, `tests/test_kernel.py`, `tests/fixtures/notebook/` |
| 1    | backends               | `src/llm_loopback/backends/`, `tests/test_backends*.py`                                 |
| 2    | run and cli            | `run.py`, `cli.py`, `__main__.py`, `tests/test_run.py`, `tests/test_cli.py`, `tests/fixtures/run/` |
| 2    | mcp_server             | `mcp_server.py`, `tests/test_mcp_server.py`                                             |
| 3    | end-to-end, README     | `tests/test_e2e.py`, `tests/fixtures/e2e/`, `README.md`                                 |
