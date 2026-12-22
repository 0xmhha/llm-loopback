# Contributing to llm-loopback

Thank you for your interest in llm-loopback. The project is in early development, so for
anything larger than a small fix, please open an issue first. Agreeing on the approach
before writing code saves both of us time.

## Ground rules

- Be respectful and assume good intent.
- Keep each pull request to one topic.
- Never commit secrets: API keys, tokens, `.env` files, or recorded prompts that contain
  private data.
- Tests must not call real LLM providers or need a signed-in agent CLI.

## Development setup

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/0xmhha/llm-loopback.git
cd llm-loopback
uv sync
```

`uv sync` creates `.venv/`, installs the package in editable mode, and installs the `dev`
and `compat` dependency groups. The `compat` group holds the provider SDKs and LangChain
packages that the compatibility tests drive against the local endpoint.

Read [docs/design.md](docs/design.md) before changing a module: it lists the use cases,
each module's contract and how each module is verified.

## Checks

Run these before you push. CI runs the same commands.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Some tests start real Jupyter kernels and bind local ports on `127.0.0.1`. They are marked
`kernel`, `compat` or `e2e`; to run only the fast unit tests, use
`uv run pytest -m "not kernel and not compat and not e2e"`.

## Coding guidelines

- Add type hints to every public function; mypy runs in strict mode.
- Prefer the standard library. Explain any new dependency in the pull request.
- Give every subprocess and network call a timeout.
- Never print or log an API key, not even a prefix.
- Use fakes for agent CLIs in tests, and cover failure paths as well as the happy path.
  Provider SDKs may only talk to the local endpoint.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `type: summary` in the
imperative mood, for example `feat: route Gemini requests to agy`. Common types are `feat`,
`fix`, `docs`, `test`, `refactor`, `ci` and `chore`.

## Pull requests

1. Fork the repository and branch from `main`. Name the branch after the change, such as
   `feat/anthropic-endpoint` or `fix/stream-keepalive`.
2. Make the change and add tests.
3. Run the checks above.
4. Add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
5. Open a pull request and fill in the template.

## Reporting bugs and proposing features

Use the issue templates. Remove API keys, tokens and private prompts from anything you
paste. For security problems, follow [SECURITY.md](SECURITY.md) instead of opening a public
issue.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
