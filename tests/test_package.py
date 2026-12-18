"""Smoke tests for the package skeleton."""

from importlib.metadata import version

import llm_loopback


def test_version_matches_installed_metadata() -> None:
    assert llm_loopback.__version__ == version("llm-loopback")
