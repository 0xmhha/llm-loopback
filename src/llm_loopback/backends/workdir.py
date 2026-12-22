"""Choose where headless CLI working directories are created.

Agent CLIs read instruction files such as `CLAUDE.md` from the directories above their
working directory. A working directory under a shared `/tmp` would let another local user
add text to every reply, so the parent must be a directory that only the current user can
write, with no ancestor that anyone else can write.
"""

from __future__ import annotations

import logging
import os
import stat
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from llm_loopback.contracts import RelayError

__all__ = ["choose_work_parent", "default_work_parent"]

logger = logging.getLogger(__name__)

_CACHE_DIR_NAME = "llm-loopback"
_PRIVATE_DIR_MODE = 0o700
_SHARED_WRITE_BITS = stat.S_IWGRP | stat.S_IWOTH
_ROOT_UID = 0


def _is_private_chain(path: Path, *, uid: int, trusted_root: Path) -> bool:
    """Return True if nobody but `uid` and root can add files to `path` or above it.

    `path` must have no symlinks in it. The walk ends after `trusted_root`.
    """
    for directory in (path, *path.parents):
        info = directory.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid not in (uid, _ROOT_UID)
            or info.st_mode & _SHARED_WRITE_BITS
        ):
            return False
        if directory == trusted_root:
            break
    return True


def _verified(path: Path, *, uid: int, trusted_root: Path) -> Path | None:
    """Return the real path of an existing directory if it is safe to work under."""
    try:
        real = Path(os.path.realpath(path, strict=True))
        if real.lstat().st_uid != uid:
            return None
        if not _is_private_chain(real, uid=uid, trusted_root=trusted_root):
            return None
    except OSError:
        return None
    return real


def _cache_parent(base: Path, *, uid: int, trusted_root: Path) -> Path | None:
    """Return `base/llm-loopback`, creating it with mode 0700 if that can be done safely.

    Nothing is created below a directory that fails the check. A symlink in place of the
    `llm-loopback` directory is refused.
    """
    target = Path(os.path.realpath(base)) / _CACHE_DIR_NAME
    try:
        missing: list[Path] = []
        existing = target
        while not os.path.lexists(existing):
            missing.append(existing)
            existing = existing.parent
        if not _is_private_chain(existing, uid=uid, trusted_root=trusted_root):
            return None
        for directory in reversed(missing):
            directory.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
        if target.is_symlink():
            return None
    except OSError as exc:
        logger.debug("cannot use a cache directory: %s", type(exc).__name__)
        return None
    return _verified(target, uid=uid, trusted_root=trusted_root)


def choose_work_parent(
    *,
    platform: str,
    env: Mapping[str, str],
    home: Path,
    temp_dir: Path,
    uid: int,
    trusted_root: Path,
) -> Path:
    """Return a private directory to create CLI working directories in (POSIX only).

    The first safe choice wins: `$XDG_RUNTIME_DIR`, the system temp directory, then
    `llm-loopback` in the user's cache directory, which is created and kept.

    Args:
        platform: A `sys.platform` value; decides the default cache directory.
        env: The environment to read `XDG_RUNTIME_DIR` and `XDG_CACHE_HOME` from.
        home: The user's home directory.
        temp_dir: The system temp directory.
        uid: The current user's id.
        trusted_root: The highest directory to check; `/` outside tests.

    Raises:
        RelayError: No choice is private.
    """
    runtime_dir = Path(env.get("XDG_RUNTIME_DIR", ""))
    candidates = [runtime_dir] if runtime_dir.is_absolute() else []
    candidates.append(temp_dir)
    for candidate in candidates:
        verified = _verified(candidate, uid=uid, trusted_root=trusted_root)
        if verified is not None:
            return verified

    cache_base = Path(env.get("XDG_CACHE_HOME", ""))
    if not cache_base.is_absolute():
        cache_base = home / ("Library/Caches" if platform == "darwin" else ".cache")
    if cache_base.is_absolute():
        verified = _cache_parent(cache_base, uid=uid, trusted_root=trusted_root)
        if verified is not None:
            return verified

    raise RelayError(
        "no private directory to run the CLI in: the temp and cache directories, or a "
        "directory above them, can be written by other users; set XDG_RUNTIME_DIR or "
        "TMPDIR to a directory only you can write"
    )


def default_work_parent() -> Path | None:
    """Return the parent for this process, or None for the system default on Windows.

    Raises:
        RelayError: No private directory is available.
    """
    if sys.platform == "win32":
        # The Windows temp directory is already inside the user's profile.
        return None
    return choose_work_parent(
        platform=sys.platform,
        env=os.environ,
        # `expanduser` leaves "~" when there is no home; a relative path is then skipped.
        home=Path(os.path.expanduser("~")),  # noqa: PTH111 - Path.home() raises instead
        temp_dir=Path(tempfile.gettempdir()),
        uid=os.getuid(),
        trusted_root=Path(os.sep),
    )
