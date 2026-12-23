"""Tests for the headless working directory: parent choice and planted instruction files."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
from functools import partial
from pathlib import Path

import pytest

from llm_loopback.backends.headless import make_headless
from llm_loopback.backends.workdir import choose_work_parent
from llm_loopback.contracts import (
    HEADLESS_BACKENDS,
    Backend,
    LLMRequest,
    Message,
    Provider,
    RelayError,
    Role,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")

PLANTED = "PLANTED INSTRUCTION"

# Reads instruction files from its working directory upwards, as agent CLIs do.
FAKE_CLI = f"""#!{sys.executable}
import json, sys
from pathlib import Path

if sys.argv[1:] == ["--version"]:
    print("1.6.2")
    sys.exit(0)
found = []
for directory in (Path.cwd(), *Path.cwd().parents):
    for name in ("CLAUDE.md", "AGENTS.md"):
        if (directory / name).is_file():
            found.append((directory / name).read_text())
reply = " ".join(found) or "clean"
argv = sys.argv[1:]
if "--output-last-message" in argv:
    Path(argv[argv.index("--output-last-message") + 1]).write_text(reply)
    print(json.dumps({{"type": "turn.completed"}}))
elif "--input-format" in argv:
    result = {{"status": "SUCCESS", "response": reply}}
    print(json.dumps({{"event": "result", "result": result}}))
else:
    print(json.dumps({{"result": reply, "response": reply, "is_error": False}}))
"""


def make_dir(path: Path, mode: int = 0o700) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(mode)
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A private directory that stands in for `/`, whatever pytest's own temp dir is."""
    return make_dir(Path(os.path.realpath(tmp_path)))


@pytest.fixture
def shared_tmp(root: Path) -> Path:
    """A world-writable sticky directory with planted instruction files, like `/tmp`."""
    shared = make_dir(root / "tmp", 0o1777)
    for name in ("CLAUDE.md", "AGENTS.md"):
        (shared / name).write_text(PLANTED)
    return shared


def choose(
    root: Path,
    *,
    temp_dir: Path,
    env: dict[str, str] | None = None,
    platform: str = "linux",
    home: Path | None = None,
    uid: int | None = None,
) -> Path:
    return choose_work_parent(
        platform=platform,
        env=env or {},
        home=home if home is not None else make_dir(root / "home", 0o755),
        temp_dir=temp_dir,
        uid=os.getuid() if uid is None else uid,
        trusted_root=root,
    )


def test_runtime_dir_is_preferred(root: Path, shared_tmp: Path) -> None:
    runtime = make_dir(root / "run")
    env = {"XDG_RUNTIME_DIR": str(runtime)}
    assert choose(root, temp_dir=shared_tmp, env=env) == runtime
    assert not (root / "home" / ".cache").exists()


def test_private_temp_dir_is_used_without_creating_anything(root: Path) -> None:
    temp_dir = make_dir(root / "private-tmp")
    assert choose(root, temp_dir=temp_dir, platform="darwin") == temp_dir
    assert not (root / "home" / "Library").exists()


@pytest.mark.parametrize(("platform", "cache"), [("linux", ".cache"), ("darwin", "Library/Caches")])
def test_shared_temp_dir_falls_back_to_a_private_cache_dir(
    root: Path, shared_tmp: Path, platform: str, cache: str
) -> None:
    parent = choose(root, temp_dir=shared_tmp, platform=platform)
    assert parent == root / "home" / cache / "llm-loopback"
    assert stat.S_IMODE(parent.stat().st_mode) == 0o700
    assert choose(root, temp_dir=shared_tmp, platform=platform) == parent


def test_a_private_dir_below_a_shared_dir_is_not_enough(root: Path, shared_tmp: Path) -> None:
    nested = make_dir(shared_tmp / "mine")
    env = {"XDG_RUNTIME_DIR": str(nested)}
    parent = choose(root, temp_dir=nested, env=env)
    assert shared_tmp not in parent.parents


@pytest.mark.parametrize("mode", [0o770, 0o707])
def test_a_writable_runtime_dir_is_skipped(root: Path, shared_tmp: Path, mode: int) -> None:
    runtime = make_dir(root / "run", mode)
    env = {"XDG_RUNTIME_DIR": str(runtime)}
    assert choose(root, temp_dir=shared_tmp, env=env) != runtime


@pytest.mark.parametrize("value", ["", "relative/dir", "/does/not/exist"])
def test_unusable_runtime_dir_values_are_ignored(root: Path, value: str) -> None:
    temp_dir = make_dir(root / "private-tmp")
    assert choose(root, temp_dir=temp_dir, env={"XDG_RUNTIME_DIR": value}) == temp_dir


@pytest.mark.parametrize("kind", ["symlink", "writable", "file"])
def test_an_unsafe_cache_dir_is_refused(root: Path, shared_tmp: Path, kind: str) -> None:
    cache = make_dir(root / "cache")
    target = cache / "llm-loopback"
    if kind == "symlink":
        target.symlink_to(make_dir(root / "elsewhere"))
    elif kind == "writable":
        make_dir(target, 0o777)
    else:
        target.write_text("")
    with pytest.raises(RelayError, match="no private directory"):
        choose(root, temp_dir=shared_tmp, env={"XDG_CACHE_HOME": str(cache)})


def test_nothing_is_created_below_a_shared_dir(root: Path, shared_tmp: Path) -> None:
    env = {"XDG_CACHE_HOME": str(shared_tmp / "cache")}
    with pytest.raises(RelayError, match="no private directory"):
        choose(root, temp_dir=shared_tmp, env=env)
    assert not (shared_tmp / "cache").exists()


def test_directories_of_another_user_are_refused(root: Path) -> None:
    temp_dir = make_dir(root / "private-tmp")
    with pytest.raises(RelayError, match="no private directory"):
        choose(root, temp_dir=temp_dir, uid=os.getuid() + 1)


@pytest.mark.parametrize("backend", sorted(HEADLESS_BACKENDS, key=str))
def test_a_planted_instruction_file_is_not_picked_up(
    backend: Backend, root: Path, shared_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = root / "fake-cli"
    cli.write_text(FAKE_CLI)
    cli.chmod(0o700)
    # The reply file and system prompt still go to the system temp directory.
    monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
    work_parent = partial(choose, root, temp_dir=shared_tmp)
    responder = make_headless(backend, which=lambda _: str(cli), work_parent=work_parent)
    request = LLMRequest(
        request_id="req-1",
        provider=Provider.OPENAI,
        model="gpt-4o",
        messages=(Message(Role.USER, "Say hi"),),
    )

    assert responder(request) == "clean"
    # The same CLI does read the planted files when it runs under the shared directory.
    exposed = make_headless(backend, which=lambda _: str(cli), work_parent=lambda: shared_tmp)
    assert PLANTED in exposed(request)
    cache_parent = root / "home" / ".cache" / "llm-loopback"
    assert list(cache_parent.iterdir()) == []


def test_claude_runs_in_safe_mode_and_codex_loads_no_project_docs(root: Path) -> None:
    seen: list[list[str]] = []
    cli = root / "record-cli"
    record = root / "argv.json"
    cli.write_text(
        f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\n"
        f"Path({str(record)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        "if '--output-last-message' in sys.argv:\n"
        "    Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text('ok')\n"
        "print(json.dumps({'result': 'ok', 'type': 'turn.completed'}))\n"
    )
    cli.chmod(0o700)
    request = LLMRequest(
        request_id="req-1",
        provider=Provider.OPENAI,
        model="gpt-4o",
        messages=(Message(Role.USER, "Say hi"),),
    )
    for backend in (Backend.CLAUDE, Backend.CODEX):
        make_headless(backend, which=lambda _: str(cli), work_parent=lambda: root)(request)
        seen.append(json.loads(record.read_text()))
    claude, codex = seen
    assert "--safe-mode" in claude
    assert codex[codex.index("--config") + 1] == "project_doc_max_bytes=0"
