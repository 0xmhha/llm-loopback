"""Tests for the shared contracts: route parsing and request helpers."""

import pytest

from llm_loopback.contracts import (
    Backend,
    LLMRequest,
    Message,
    Provider,
    Role,
    RouteSpecError,
    new_request_id,
    parse_backend,
    parse_routes,
    resolve_routes,
)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("", {}),
        (" , ", {}),
        ("openai=codex", {Provider.OPENAI: Backend.CODEX}),
        (
            "openai=codex-cli, gemini=agy , claude=session",
            {
                Provider.OPENAI: Backend.CODEX,
                Provider.GEMINI: Backend.AGY,
                Provider.ANTHROPIC: Backend.SESSION,
            },
        ),
        (
            ["google=antigravity", "anthropic=CLAUDE"],
            {
                Provider.GEMINI: Backend.AGY,
                Provider.ANTHROPIC: Backend.CLAUDE,
            },
        ),
    ],
)
def test_parse_routes_accepts_aliases(
    spec: str | list[str], expected: dict[Provider, Backend]
) -> None:
    assert parse_routes(spec) == expected


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("openai", "must look like provider=backend"),
        ("mistral=claude", "unknown provider 'mistral'"),
        ("openai=gpt", "unknown backend 'gpt'"),
        ("openai=codex,openai=claude", "provider 'openai' is routed twice"),
        ("claude=codex,anthropic=agy", "provider 'anthropic' is routed twice"),
    ],
)
def test_parse_routes_rejects_bad_specs(spec: str, message: str) -> None:
    with pytest.raises(RouteSpecError, match=message):
        parse_routes(spec)


def test_route_spec_error_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="unknown backend"):
        parse_backend("nope")


def test_resolve_routes_fills_every_provider() -> None:
    routes = resolve_routes({Provider.GEMINI: Backend.AGY}, Backend.SESSION)
    assert routes == {
        Provider.OPENAI: Backend.SESSION,
        Provider.ANTHROPIC: Backend.SESSION,
        Provider.GEMINI: Backend.AGY,
    }


def test_system_prompt_joins_system_messages() -> None:
    request = LLMRequest(
        request_id=new_request_id(),
        provider=Provider.OPENAI,
        model="gpt-test",
        messages=(
            Message(Role.SYSTEM, "Be brief."),
            Message(Role.USER, "Hi"),
            Message(Role.SYSTEM, "Answer in English."),
        ),
    )
    assert request.system_prompt == "Be brief.\n\nAnswer in English."


def test_system_prompt_is_none_without_system_messages() -> None:
    request = LLMRequest(
        request_id="r1",
        provider=Provider.GEMINI,
        model="gemini-test",
        messages=(Message(Role.USER, "Hi"),),
    )
    assert request.system_prompt is None


def test_new_request_id_is_unique_hex() -> None:
    ids = {new_request_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(len(value) == 32 and int(value, 16) >= 0 for value in ids)
