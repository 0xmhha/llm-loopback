"""Colab secrets backed by environment variables."""

from __future__ import annotations

import os

# Names that notebooks ask for but the kernel environment sets under another name.
# Only these are aliased; any other unknown name raises SecretNotFoundError.
_ALIASES: dict[str, str] = {"GEMINI_API_KEY": "GOOGLE_API_KEY"}


class SecretNotFoundError(Exception):
    """The requested secret is not set in the environment."""


class NotebookAccessError(Exception):
    """Colab raises this when a notebook may not read a secret; never raised here."""


def get(name: str) -> str:
    """Return the secret `name` from the environment.

    `GEMINI_API_KEY` falls back to `GOOGLE_API_KEY` when it is not set itself.

    Raises:
        SecretNotFoundError: No environment variable has this name or its alias.
    """
    value = os.environ.get(name)
    if value is None and name in _ALIASES:
        value = os.environ.get(_ALIASES[name])
    if value is None:
        raise SecretNotFoundError(f"Secret {name!r} does not exist")
    return value
