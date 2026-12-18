# llm-loopback

Run notebooks that call LLM APIs without API keys.

llm-loopback runs a notebook in a Jupyter kernel and catches each OpenAI, Anthropic or
Gemini SDK call on a local endpoint. It then hands the request to an agent CLI you already
use, such as Claude Code, Codex CLI or Antigravity, and returns the answer to the notebook
in the SDK's own format. The notebook itself is not edited.

> [!NOTE]
> **Status: early development.** This repository holds the project setup and design. The
> relay core is being extracted from a working prototype, and nothing is published to PyPI
> yet. See the [roadmap](#roadmap).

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
    K -- "SDK call, base URL set to 127.0.0.1" --> EP["llm-loopback<br/>local endpoint"]
    EP --> R{"Route by provider"}
    R -- "session mode" --> S["Agent CLI chat session<br/>(MCP tools and hooks)"]
    R -- "headless mode" --> H["One-shot CLI<br/>claude -p / codex exec / agy -p"]
    S -- "answer" --> EP
    H -- "answer" --> EP
    EP -- "SDK-shaped response" --> K
```

1. **Run the notebook as is.** Cells run in a real Jupyter kernel, so top-level `await`,
   `display()`, magics and `input()` behave as they do in Jupyter.
2. **Catch SDK calls locally.** The kernel starts with base URL variables
   (`OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`) that point at a local
   endpoint speaking each provider's HTTP API. Placeholder keys let the SDK clients start
   without real keys.
3. **Relay each request.** Every request goes to one of two backends, chosen per provider:
   - **Session mode.** The request appears in your agent CLI conversation, and the model you
     are already talking to writes the answer. MCP tools carry the request and the
     response; client hooks keep the reply clean.
   - **Headless mode.** The request runs a one-shot CLI process. For example, OpenAI calls
     can go to `codex exec` and Gemini calls to `agy -p`.
4. **Answer in the SDK's format.** The endpoint wraps the reply as the provider's response,
   and the notebook continues.

## Supported agent CLIs

| Agent CLI   | Session mode                              | Headless mode |
| ----------- | ----------------------------------------- | ------------- |
| Claude Code | MCP tools and hooks                       | `claude -p`   |
| Codex CLI   | MCP tools and hooks                       | `codex exec`  |
| Antigravity | MCP tools only (no prompt-submit hook)    | `agy -p`      |

## Scope

The first release targets plain text generation:

- chat and message calls through the official OpenAI, Anthropic and Google GenAI SDKs, and
  through LangChain wrappers that read the same base URL variables;
- streaming requests, answered with the full reply as a single chunk;
- `input()` prompts in cells, relayed to the session like model requests.

Not in scope yet:

- **Tool calling and agents.** `bind_tools`, `with_structured_output` and `create_agent`
  cells are not supported. A later milestone may let the session model write tool calls,
  but the result would differ from a real model's behavior.
- **Sampling fidelity.** `temperature`, `logprobs` and token usage are accepted but only
  approximated.
- **Colab-only modules.** Setup cells that import `google.colab` to mount Drive or read
  Colab secrets do not run outside Colab.
- **Gemini through LangChain.** It is not yet confirmed that `langchain_google_genai`
  honors a base URL variable.

## What llm-loopback is not

- **Not a model benchmark.** In session mode one model answers every provider's calls, so
  the output is not what the named model would produce. Use headless routing or real API
  keys to compare models.
- **Not a sandbox.** Notebook code runs with your user's permissions. Run only notebooks you
  trust.
- **Not affiliated** with OpenAI, Anthropic, Google or Project Jupyter. Product names are
  used only to describe compatibility.

## Data flow and privacy

These are design commitments for the first release:

- The local endpoint listens on `127.0.0.1` only.
- Prompts leave your machine only through the agent CLI you choose, under that CLI's own
  sign-in and terms.
- Requests and responses are logged under a local `.llm-loopback/` directory for debugging.
  It is ignored by git; delete it when you no longer need it.
- llm-loopback never asks for provider API keys and never prints any part of one.

## Roadmap

- [ ] **M1: Relay core.** Package the request broker, the client hook bridge, per-provider
      headless routing and the MCP server from the prototype. Move notebook-specific names
      into configuration, and add a command that writes client settings.
- [ ] **M2: Kernel and endpoint.** Run cells in a Jupyter kernel and serve OpenAI- and
      Anthropic-compatible endpoints: text responses, single-chunk streaming and relayed
      `input()`.
- [ ] **M3: Gemini endpoint.** Serve the Google GenAI API shape and confirm the LangChain
      path.
- [ ] **Later, optional: tool calling.** Let the session model produce tool calls so agent
      notebooks can run.

## Installation

Not published yet. To work on the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Contributing

Issues and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first,
and report security problems as described in [SECURITY.md](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE).
