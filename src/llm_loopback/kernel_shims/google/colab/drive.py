"""Google Drive stand-in that does nothing."""

from __future__ import annotations

import sys
from typing import Any


def mount(*args: Any, **kwargs: Any) -> None:
    """Warn that Drive is not available and return, so the notebook keeps running."""
    del args, kwargs
    sys.stderr.write("llm-loopback: google.colab.drive.mount() is not supported; skipping.\n")
