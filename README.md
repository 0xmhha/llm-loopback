# llm-loopback

[![CI](https://github.com/0xmhha/llm-loopback/actions/workflows/ci.yml/badge.svg)](https://github.com/0xmhha/llm-loopback/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

Run notebooks that call LLM APIs without API keys.

llm-loopback runs a Jupyter or Colab notebook in a local Jupyter kernel and catches each
OpenAI, Anthropic or Gemini SDK call on a local endpoint. An agent CLI you already use, such
as Claude Code, Codex CLI or Antigravity, answers the request, and the notebook gets the
answer in the SDK's own format. The notebook itself is not edited.

> [!NOTE]
> **Status: alpha.** llm-loopback is not on PyPI yet; install it from GitHub. Commands and
> MCP tools may change before 1.0.

## The problem

Prompt-engineering courses and tutorials ship as Colab or Jupyter notebooks that call LLM
provider SDKs directly. To run them as written, a learner needs:

- an API key and a billing account for every provider the notebook uses, often OpenAI,
  Anthropic and Google in the same course;
- a way to keep those keys out of notebooks, screenshots and commits;
- a budget for every run while experimenting.

Many learners already have an agent CLI that is signed in to a model. That model cannot
answer the notebook's SDK calls, so they either buy keys anyway or rewrite the notebook to
call something else. Rewriting drifts from the course material and breaks again when the
course is updated.

llm-loopback closes that gap without touching the notebook. The SDK calls loop back to a
local endpoint, and the agent CLI answers them.

## How it works

```mermaid
flowchart LR
    NB["Notebook cell<br/>(unmodified)"] --> K["Jupyter kernel"]
    K -- "SDK call to 127.0.0.1" --> EP["llm-loopback<br/>local endpoint"]
    EP --> R{"Route by provider"}
    R -- "session" --> S["Your agent CLI conversation<br/>(MCP tools)"]
    R -- "headless" --> H["One-shot CLI<br/>claude -p / codex exec / agy --print"]
    S -- "answer" --> EP
    H -- "answer" --> EP
    EP -- "SDK-shaped response" --> K
```

1. **The notebook runs as is.** Cells run in a real Jupyter kernel, so top-level `await`,
   `display()`, magics and `input()` behave as they do in Jupyter.
2. **SDK calls stay local.** The kernel starts with base URL variables such as
   `OPENAI_BASE_URL` that point at a local endpoint speaking each provider's HTTP API, and
   with a random placeholder key so SDK clients start without real keys.
3. **Each provider has a route.**
   - **Session.** You ask your agent to run the notebook through MCP tools. Each request
     shows up in the conversation, and the model you are talking to writes the answer.
   - **Headless.** Each request runs a one-shot CLI process, for example `claude -p`. This
     is how `llm-loopback run` works in a plain terminal.
4. **The answer comes back in the SDK's format,** and the notebook continues.

## Supported agent CLIs

| Agent CLI   | Session (MCP)            | Headless     |
| ----------- | ------------------------ | ------------ |
| Claude Code | `claude mcp add`         | `claude -p`  |
| Codex CLI   | `~/.codex/config.toml`   | `codex exec` |
| Antigravity | `agy mcp add`            | `agy --print` |

Codex CLI headless mode has been tested with codex-cli 0.175.0 and 0.180.0 against a fake
local API, not yet with a signed-in account. It ignores your `~/.codex/config.toml`, so a model set
there does not apply.

## Requirements

- Python 3.11 or later on macOS or Linux. Windows is not tested.
- At least one agent CLI from the table above, installed and signed in.
- The packages the notebook imports, such as `openai` or `langchain-openai`, installed in
  the Python environment the kernel uses (see [Installation](#installation)).

## Installation

The kernel runs with the same Python as llm-loopback, so the simplest setup is to install
it into the virtual environment that already has the notebook's packages:

```bash
pip install "git+https://github.com/0xmhha/llm-loopback.git"
```

If you prefer a single global install, install it as a tool and pass the notebook's
environment with `--python`. That environment needs `ipykernel`.

```bash
uv tool install "git+https://github.com/0xmhha/llm-loopback.git"
llm-loopback run lesson.ipynb --backend claude --python .venv/bin/python
```

The MCP server takes the same option: `llm-loopback mcp --python /abs/path/.venv/bin/python`.

## Quick start

### Run a notebook from the terminal

```bash
llm-loopback run lesson.ipynb --backend claude --output lesson.out.ipynb
```

Every SDK call in the notebook is answered by `claude -p`. Cell outputs print as each cell
finishes, `input()` prompts are asked in the terminal, and `--output` saves the executed
notebook.

### Let your agent run the notebook

Register the MCP server once. For Claude Code:

```bash
claude mcp add llm-loopback -- llm-loopback mcp
```

For the other clients, `llm-loopback config codex` and `llm-loopback config antigravity`
print the setup. If llm-loopback is installed in a virtual environment, use the absolute
path to its `llm-loopback` executable.

Then ask the agent, in the directory that holds the notebook:

> Run lesson.ipynb with llm-loopback.

The agent starts the run and receives each LLM request and `input()` prompt as a tool
result. It writes the answer and sends it back, until the notebook finishes.

## Usage

### Commands

| Command                         | What it does                                                |
| ------------------------------- | ----------------------------------------------------------- |
| `llm-loopback run NOTEBOOK`     | Run the code cells, answering every call with a CLI         |
| `llm-loopback inspect NOTEBOOK` | List the cells and mark LLM calls, input and install lines  |
| `llm-loopback mcp`              | Serve the MCP tools on stdio for an agent CLI               |
| `llm-loopback config CLIENT`    | Print how to register the MCP server with a client          |

Useful options for `run`:

| Option                   | Meaning                                                        |
| ------------------------ | -------------------------------------------------------------- |
| `--cells 1,3,5-8`        | Run only these cells; numbers are positions shown by `inspect` |
| `--output PATH`          | Save the executed notebook                                     |
| `--python PATH`          | Python executable for the kernel                               |
| `--continue-on-error`    | Keep going after a cell fails                                  |
| `--allow-installs`       | Run `!pip install` lines instead of skipping them              |
| `--cell-timeout SECONDS` | Time limit per cell, `0` for none (default 600)                |

`run` exits with `0` when every cell succeeds, `1` when a cell fails, `2` for a usage error
and `130` when interrupted. See `llm-loopback run --help` for every option.

`mcp` takes `--root DIR` to limit which notebooks the agent can open (default: the current
directory), `--routes SPEC` for default routes and `--python PATH` for the kernel.

### Routes

A route sends one provider's calls to a backend.

- Providers: `openai`, `anthropic` (or `claude`), `gemini` (or `google`).
- Backends: `session`, `claude`, `codex`, `agy` (or `antigravity`).

```bash
# Claude Code answers everything except OpenAI calls, which go to Codex CLI.
llm-loopback run lesson.ipynb --backend claude --route openai=codex

# Defaults for every command, overridden by --backend and --route.
export LLM_LOOPBACK_ROUTES="openai=codex,anthropic=claude,gemini=agy"
```

In MCP runs, providers without a route stay in the session. The agent can change routes for
one run, but only to the session or to a backend that you enabled with `mcp --routes` or
`LLM_LOOPBACK_ROUTES`. In terminal runs, every provider needs a CLI backend.

### MCP tools

| Tool               | Purpose                                                |
| ------------------ | ------------------------------------------------------ |
| `list_notebooks`   | Find `.ipynb` files under the root                     |
| `inspect_notebook` | Show the cells of a notebook                           |
| `run_notebook`     | Start a run and wait for the first request or the end  |
| `respond`          | Answer a pending LLM request or `input()` prompt       |
| `run_status`       | Wait for progress on a run                             |
| `stop_run`         | Stop a run and shut down its kernel                    |

## Notebook compatibility

Supported:

- **OpenAI SDK:** Chat Completions and the Responses API, sync, async and streaming.
- **Anthropic SDK:** Messages, including `messages.stream()`.
- **Google GenAI SDK:** `generate_content`, streaming and chat sessions.
- **LangChain:** `ChatOpenAI`, `ChatAnthropic` and `ChatGoogleGenerativeAI` with `invoke`,
  `stream`, `batch`, their async forms, and chains built on them.
- **Input:** `input()` is relayed to you. `getpass()` receives the placeholder key, so key
  prompts need no answer.
- **Colab helpers:** `google.colab.userdata.get()` returns the placeholder key for provider
  keys, and `drive.mount()` is skipped with a warning.
- **Install lines:** `!pip install` and `%pip install` lines are skipped by default.
  Install the notebook's packages beforehand, or pass `--allow-installs`.

Not supported yet:

- tool calling and structured output, such as `bind_tools`, `with_structured_output` and
  agents built on them;
- embeddings, images, audio and token counting;
- other `google.colab` modules.

Replies are approximations of a real API response. Streaming delivers the whole reply as
one chunk, `n` > 1 returns copies of one reply, sampling parameters are ignored, and token
usage is estimated.

## Security and privacy

- The local endpoint listens on `127.0.0.1` only and accepts only requests that carry a
  random per-run token.
- The kernel does not inherit your shell's provider, agent CLI and LangSmith variables, such
  as `OPENAI_*`, `ANTHROPIC_*`, `CLAUDE_*` and `LANGSMITH_*`. Model names like
  `OPENAI_MODEL` and other variables, such as a search API key, are passed on.
- llm-loopback sends prompts only to the agent CLI you choose, under that CLI's own sign-in
  and terms. Notebook code can still send data elsewhere, for example when it or a `.env`
  file it loads turns on LangSmith tracing.
- If your shell sets an HTTP proxy, calls to the local endpoint bypass it. A proxy that is set
  only in the system settings of macOS or Windows is not bypassed, so SDK calls may go through
  it. Set `HTTP_PROXY` in the shell as well to avoid that.
- Headless CLIs run without a shell, in an empty temporary directory, and without provider
  credentials in their environment. Request text is treated as untrusted:
  - Claude Code runs with its tools, slash commands and skills disabled, and does not read
    files that a prompt names with `@path`.
  - Antigravity (1.5.27 or later) runs with slash commands and skills disabled, deny rules
    for commands, file access, URLs and MCP tools, and a hook that refuses the other
    tools. It still saves each call in its own conversation store.
  - Codex runs in a read-only sandbox with its shell, code execution, web search and
    connectors turned off, without the MCP servers in your `config.toml`, and saves no
    session file. A prompt that names one of your skills as `$skill` still adds that skill's
    text to the request.
  - As a second check, the reply is dropped and the notebook gets an error if Antigravity
    or Codex reports a tool call that may have run. With Codex this can also happen when the
    call was refused. The check cannot undo what a tool did.
  - A prompt that starts with `/` reaches the model as text, not as a CLI command.
- llm-loopback keeps nothing on disk except the notebook you ask for with `--output`. While
  it runs, private temporary files hold the kernel's connection details and, for some CLIs,
  the system prompt or the reply; they are removed afterwards.
- In session mode, request content is presented to the agent as untrusted data. A
  notebook can still try to steer the agent, so run only notebooks you trust.

## What llm-loopback is not

- **Not a model benchmark.** In session mode one model answers every provider's calls, so
  the output is not what the named model would produce. Use headless routing or real API
  keys to compare models.
- **Not a sandbox.** Notebook code runs with your user's permissions.
- **Not affiliated** with OpenAI, Anthropic, Google or Project Jupyter. Product names are
  used only to describe compatibility.

## Roadmap

- [x] Run notebooks in a Jupyter kernel with OpenAI, Anthropic and Gemini endpoints.
- [x] Route each provider to the agent session or a headless CLI.
- [ ] Publish to PyPI.
- [ ] Tool calling, so agent notebooks can run.
- [ ] Windows support.

## Contributing

Issues and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first,
and report security problems as described in [SECURITY.md](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE).
