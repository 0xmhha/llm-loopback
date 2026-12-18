"""Run the MCP server on stdio with a fake controller.

Usage: python mcp_stdio_launcher.py ROOT NOTEBOOK_RELATIVE_PATH
"""

from __future__ import annotations

import sys
from pathlib import Path

from llm_loopback.contracts import RunState
from llm_loopback.mcp_server import build_server

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp_fake_controller import FakeController, llm_pending, make_cell, make_snapshot


def main() -> None:
    """Serve a controller whose run asks one LLM question, then finishes."""
    root = Path(sys.argv[1])
    notebook = root / sys.argv[2]
    controller = FakeController(
        [
            make_snapshot(notebook, state=RunState.WAITING, pending=[llm_pending()]),
            make_snapshot(notebook, state=RunState.DONE, cells=[make_cell(1, "hi")]),
        ]
    )
    build_server(controller, root=root, default_routes={}).run("stdio")


if __name__ == "__main__":
    main()
