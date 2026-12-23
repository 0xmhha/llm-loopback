# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Project setup: packaging, CI, and contribution and security guides.
- Design document with use cases, module contracts and verification steps.
- Local endpoint that emulates the OpenAI Chat Completions and Responses, Anthropic
  Messages and Gemini generateContent APIs, including streaming.
- Notebook runner on a Jupyter kernel, with relayed `input()`, automatic `getpass()`
  answers, a `google.colab` stand-in and skipped install lines.
- Per-provider routing to the agent session or to headless `claude`, `codex` and `agy`
  CLIs.
- MCP server for session mode, and the `llm-loopback` command with `run`, `inspect`, `mcp`
  and `config`.

### Changed

- The `agy` backend sends the prompt on stdin instead of the command line, which removes the
  100 KiB and NUL-character limits.

### Security

- Headless CLIs no longer run below a directory that other users can write,
  such as a shared `/tmp`, and `claude` and `codex` skip instruction files.
- The `agy` backend no longer lets request text run commands, read or write files or use
  any other tool: it runs with deny rules and a hook that refuses every tool call, and
  needs agy 1.5.27 or later.
- The `claude` backend no longer reads local files that request text names with `@path`.
- The `codex` backend no longer offers the model a shell or other tools, ignores the MCP
  servers in the user's `config.toml`, and saves no session file.
- `claude` and `agy` no longer expand slash commands or skills from request text, and a
  prompt that starts with `/` is sent to the model instead of being answered by the CLI.
