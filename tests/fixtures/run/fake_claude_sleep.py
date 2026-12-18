"""A fake `claude` CLI that records its pid and then hangs, for stop and signal tests."""

import os
import sys
import time
from pathlib import Path

sys.stdin.read()
Path(os.environ["PID_FILE"]).write_text(str(os.getpid()), encoding="utf-8")
time.sleep(60)
