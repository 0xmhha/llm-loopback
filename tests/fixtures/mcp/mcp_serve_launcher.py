"""Run `serve()` with a stand-in `RunManager` that records `close()` calls.

Usage: python mcp_serve_launcher.py ROOT CLOSE_LOG READY_FILE

The stand-in appends one line to CLOSE_LOG per `close()` call and creates READY_FILE when it
is built, which is after `serve()` has installed its signal handlers.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

from llm_loopback.mcp_server import serve

ROOT = Path(sys.argv[1])
CLOSE_LOG = Path(sys.argv[2])
READY_FILE = Path(sys.argv[3])


class RecordingManager:
    """Controller stand-in: nothing runs, only `close()` is recorded."""

    def __init__(self) -> None:
        READY_FILE.write_text("ready", encoding="utf-8")

    def close(self) -> None:
        """Record the call."""
        with CLOSE_LOG.open("a", encoding="utf-8") as handle:
            handle.write("closed\n")


def main() -> None:
    """Install the stand-in `llm_loopback.run` module and serve on stdio."""
    module = types.ModuleType("llm_loopback.run")
    module.RunManager = RecordingManager  # type: ignore[attr-defined]
    sys.modules["llm_loopback.run"] = module
    serve(root=ROOT, default_routes={})


if __name__ == "__main__":
    main()
