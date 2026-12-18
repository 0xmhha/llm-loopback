"""A fake `claude` CLI for tests: read stdin, print a JSON result like `claude -p`."""

import json
import sys

sys.stdin.read()
sys.stdout.write(json.dumps({"result": "fake answer", "is_error": False}))
