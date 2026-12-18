"""Backends that answer relayed LLM requests: the agent CLI session or one-shot CLIs."""

from llm_loopback.backends.headless import (
    CommandResult,
    CommandRunner,
    make_headless,
    render_prompt,
    subprocess_runner,
)
from llm_loopback.backends.router import Router
from llm_loopback.backends.session import SessionQueue

__all__ = [
    "CommandResult",
    "CommandRunner",
    "Router",
    "SessionQueue",
    "make_headless",
    "render_prompt",
    "subprocess_runner",
]
