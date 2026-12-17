"""Mocked unit tests for AMEMemoryProvider (`ame`) — zero live HTTP calls."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from memory_bench.memory import REGISTRY, get_memory_provider
from memory_bench.memory.ame import (
    _MAX_QUERY_CHARS,
    AMEMemoryProvider,
    _chunk_turns,
)
from memory_bench.models import Document


_REAL_HTTPX_CLIENT = httpx.Client


def _attach_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler,
) -> None:
    """Route all httpx.Client requests through httpx.MockTransport without altering header wiring."""

    def _mock_client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_HTTPX_CLIENT(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _mock_client_factory)


def test_registry_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AME_AML_URL", raising=False)
    monkeypatch.delenv("AME_API_KEY", raising=False)
    monkeypatch.delenv("AME_AML_CHUNK_CHARS", raising=False)
    monkeypatch.delenv("AME_AML_BATCH_SIZE", raising=False)
    monkeypatch.delenv("AME_AML_TOP_K", raising=False)

    assert REGISTRY["ame"] is AMEMemoryProvider
    provider = get_memory_provider("ame")
    assert isinstance(provider, AMEMemoryProvider)
    assert provider.name == "ame"
    assert provider.kind == "cloud"
    assert provider.provider == "ame"
    assert provider.variant == "http-aml"
    assert provider.link == "https://artificialmind.me"
    assert provider._base_url == "http://localhost:8000"
    assert provider._api_key is None
    assert provider._chunk_chars == 2_000
    assert provider._batch_size == 40
    assert provider._default_top_k == 30


def test_env_configuration_and_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AME_AML_URL", "https://example.invalid/aml/")
    monkeypatch.setenv("AME_API_KEY", "  test-token-123  ")
    monkeypatch.setenv("AME_AML_CHUNK_CHARS", "50000")
    monkeypatch.setenv("AME_AML_BATCH_SIZE", "999")
    monkeypatch.delenv("AME_AML_TOP_K", raising=False)

    provider = AMEMemoryProvider()
    assert provider._base_url == "https://example.invalid/aml"
    assert provider._api_key == "test-token-123"
    assert provider._chunk_chars == 22_000
    assert provider._batch_size == 50
    # Large chunks default top_k to 10 unless AME_AML_TOP_K is explicitly set.
    assert provider._default_top_k == 10

    monkeypatch.setenv("AME_AML_CHUNK_CHARS", "100")
    monkeypatch.setenv("AME_AML_BATCH_SIZE", "0")
    monkeypatch.setenv("AME_AML_TOP_K", "17")
    provider_low = AMEMemoryProvider()
    assert provider_low._chunk_chars == 800
    assert provider_low._batch_size == 1
    assert provider_low._default_top_k == 17


def test_chunk_turns_role_inheritance_and_date_canonicalization() -> None:
    content = (
        "[July-01-2024 | Turn 1] User: Hi, I moved to Seattle.\n\n"
        "[Turn 2] Assistant: Welcome to Seattle!\n\n"
        "Here are three neighborhoods you might like.\n\n"
        "User: Thanks, I prefer Ballard."
    )
    chunks = _chunk_turns(content, max_chars=2_000)

    assert len(chunks) == 3
    assert chunks[0] == ("user", "[2024-07-01 | Turn 1] User: Hi, I moved to Seattle.")
    assert chunks[1][0] == "assistant"
    assert chunks[1][1] == (
        "[2024-07-01 | Turn 2] Assistant: Welcome to Seattle!\n\n"
        "[2024-07-01] Here are three neighborhoods you might like."
    )
    assert chunks[2] == ("user", "[2024-07-01] User: Thanks, I prefer Ballard.")


def test_chunk_turns_canonicalizes_iso_and_fallback_dates() -> None:
    content = (
        "[2024-08-15 | Turn 3] Assistant: First part.\n\n"
        "Continuation line."
    )
    chunks = _chunk_turns(content, max_chars=2_000)
    assert chunks == [
        ("assistant", "[2024-08-15 | Turn 3] Assistant: First part.\n\n[2024-08-15] Continuation line."),
    ]

    unheaded = _chunk_turns("User: No header here\n\nAssistant: Reply", max_chars=2_000, fallback_date_str="2024-09-01")
    assert unheaded == [
        ("user", "[2024-09-01] User: No header here"),
        ("assistant", "[2024-09-01] Assistant: Reply"),
    ]
    assert _chunk_turns("   \n\n  ", max_chars=2_000) == []


def test_chunk_turns_splits_oversized_blocks_preserving_header() -> None:
    sentence = "Detailed architectural guidance for distributed systems. "
    body = " ".join([sentence] * 30)
    block = f"[July-04-2024 | Turn 7] Assistant: {body}"
    chunks = _chunk_turns(block, max_chars=800)

    assert len(chunks) >= 2
    for role, text in chunks:
        assert role == "assistant"
        assert text.startswith("[2024-07-04 | Turn 7] Assistant: ")
        assert len(text) <= 850


def test_prepare_health_scope_delete_404_and_reset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.raw_path.decode(), request.content))
        if request.method == "GET" and request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        if request.method == "DELETE" and request.url.path == "/scopes/u-missing":
            return httpx.Response(404, json={"detail": "not found"})
        if request.method == "DELETE" and request.url.path.startswith("/scopes/"):
            return httpx.Response(200, json={"deleted": True})
        if request.method == "POST" and request.url.path == "/reset":
            return httpx.Response(200, json={"reset": True})
        return httpx.Response(500, json={"error": "unexpected"})

    _attach_mock_transport(monkeypatch, handler)
    monkeypatch.setenv("AME_AML_URL", "http://mock-ame.local")
    provider = AMEMemoryProvider()
    provider._chunks_sent = 99
    provider._batches_sent = 7

    # unit_ids triggers per-scope DELETE and tolerates 404
    provider.prepare(tmp_path, unit_ids={"u-present", "u-missing", "u/slash"}, reset=True)
    assert provider._chunks_sent == 0
    assert provider._batches_sent == 0
    assert [c[:2] for c in calls] == [
        ("GET", "/health"),
        ("DELETE", "/scopes/u-missing"),
        ("DELETE", "/scopes/u-present"),
        ("DELETE", "/scopes/u%2Fslash"),
    ]

    # unit_ids=None triggers POST /reset
    calls.clear()
    provider.prepare(tmp_path, unit_ids=None, reset=True)
    assert [(m, p) for m, p, _ in calls] == [("GET", "/health"), ("POST", "/reset")]
    assert json.loads(calls[1][2]) == {}

    # reset=False performs only /health check
    calls.clear()
    provider.prepare(tmp_path, unit_ids=None, reset=False)
    assert [(m, p) for m, p, _ in calls] == [("GET", "/health")]
    provider.cleanup()


def test_prepare_raises_on_unhealthy_or_non_404_delete_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def unhealthy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": False})

    _attach_mock_transport(monkeypatch, unhealthy_handler)
    provider = AMEMemoryProvider()
    with pytest.raises(RuntimeError, match="health check failed"):
        provider.prepare(tmp_path)
    provider.cleanup()

    def delete_err_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(500, json={"error": "boom"})

    _attach_mock_transport(monkeypatch, delete_err_handler)
    provider2 = AMEMemoryProvider()
    with pytest.raises(httpx.HTTPStatusError):
        provider2.prepare(tmp_path, unit_ids={"u1"}, reset=True)
    provider2.cleanup()


def test_ingest_shared_corpus_clamping_and_batching(monkeypatch: pytest.MonkeyPatch) -> None:
    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/add"
        sent_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    _attach_mock_transport(monkeypatch, handler)
    monkeypatch.setenv("AME_AML_URL", "http://mock-ame.local")
    monkeypatch.setenv("AME_AML_BATCH_SIZE", "2")
    provider = AMEMemoryProvider()

    # Empty ingest should send no requests
    provider.ingest([])
    assert sent_payloads == []

    far_future = (datetime.now(timezone.utc) + timedelta(days=900)).strftime("%Y-%m-%dT%H:%M:%SZ")
    docs = [
        Document(
            id="doc-shared-1",
            user_id=None,  # falls back to _default_user_id for shared-corpus parity
            timestamp="1950-05-01T12:00:00Z",  # clamped up to 1970-01-02
            content=(
                "User: First message\n\n"
                "Assistant: Second message\n\n"
                "User: Third message"
            ),
        ),
        Document(
            id="doc-user-future",
            user_id="alice",
            timestamp=far_future,  # clamped down near now()
            content="[July-10-2024 | Turn 1] User: Explicit turn anchor wins",
        ),
        Document(
            id="doc-user-future-2",
            user_id="alice",
            timestamp=far_future,  # clamped down near now()
            content="User: No turn anchor, uses clamped doc timestamp",
        ),
    ]

    before_now = datetime.now(timezone.utc) - timedelta(seconds=5)
    provider.ingest(docs)
    after_now = datetime.now(timezone.utc) + timedelta(seconds=5)

    assert provider._chunks_sent == 5
    assert provider._batches_sent == 3
    assert len(sent_payloads) == 3

    # Shared corpus user batches (3 messages -> batch_size 2 -> 2 batches)
    b0, b1, b2 = sent_payloads
    assert b0["user_id"] == "amb-ame-default"
    assert b0["session_id"] == "amb-ame-default_b0"
    assert b0["request_id"].startswith("amb-ame-default_b0_")
    assert len(b0["messages"]) == 2
    assert [m["role"] for m in b0["messages"]] == ["user", "assistant"]
    assert b0["messages"][0]["timestamp"] == "1970-01-02T00:00:00Z"

    assert b1["user_id"] == "amb-ame-default"
    assert b1["session_id"] == "amb-ame-default_b1"
    assert len(b1["messages"]) == 1
    assert b1["messages"][0]["role"] == "user"

    # Per-user batch for alice
    assert b2["user_id"] == "alice"
    assert b2["session_id"] == "alice_b0"
    assert len(b2["messages"]) == 2
    assert b2["messages"][0]["timestamp"] == "2024-07-10T00:00:00Z"
    assert b2["messages"][0]["content"] == "[2024-07-10 | Turn 1] User: Explicit turn anchor wins"

    clamped_dt = datetime.fromisoformat(b2["messages"][1]["timestamp"].replace("Z", "+00:00"))
    assert before_now <= clamped_dt <= after_now
    provider.cleanup()


def test_retrieve_payload_headers_document_mapping_and_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["headers"] = dict(request.headers)
        captured["json"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "mem-1",
                        "content": "[2024-07-01 | Turn 1] User: I live in Seattle.",
                        "created_at": "2024-07-01T00:00:00Z",
                        "score": 0.91,
                    },
                    {
                        "id": "mem-empty",
                        "content": "",
                        "created_at": "2024-07-01T00:00:01Z",
                        "score": 0.12,
                    },
                    {
                        "id": 42,
                        "content": "Assistant: Noted!",
                        "score": 0.77,
                    },
                ]
            },
        )

    _attach_mock_transport(monkeypatch, handler)
    monkeypatch.setenv("AME_AML_URL", "http://mock-ame.local")
    monkeypatch.setenv("AME_API_KEY", "ame-secret-key")
    monkeypatch.delenv("AME_AML_TOP_K", raising=False)
    monkeypatch.delenv("AME_AML_CHUNK_CHARS", raising=False)

    provider = AMEMemoryProvider()
    provider._chunks_sent = 12
    provider._batches_sent = 2

    long_query = "q" * (_MAX_QUERY_CHARS + 250)
    docs, raw = provider.retrieve(long_query, k=5, user_id=None)

    assert captured["method"] == "POST"
    assert captured["path"] == "/search"
    assert captured["headers"]["x-api-key"] == "ame-secret-key"
    assert captured["headers"]["authorization"] == "Bearer ame-secret-key"
    assert captured["json"] == {
        "user_id": "amb-ame-default",
        "query": "q" * _MAX_QUERY_CHARS,
        "top_k": 30,  # max(k=5, _default_top_k=30)
    }

    assert len(docs) == 2
    assert docs[0] == Document(
        id="mem-1",
        content="[2024-07-01 | Turn 1] User: I live in Seattle.",
        user_id="amb-ame-default",
        timestamp="2024-07-01T00:00:00Z",
    )
    assert docs[1] == Document(
        id="42",
        content="Assistant: Noted!",
        user_id="amb-ame-default",
        timestamp=None,
    )

    assert raw is not None
    assert raw["hits"] == 2
    assert raw["chunks_sent"] == 12
    assert raw["batches_sent"] == 2
    assert raw["scores"] == [0.91, 0.12, 0.77]
    assert isinstance(raw["retrieve_ms"], float)
    provider.cleanup()


def test_request_retries_on_transient_status(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"data": []})

    _attach_mock_transport(monkeypatch, handler)
    monkeypatch.setattr(time, "sleep", lambda _secs: None)
    provider = AMEMemoryProvider()
    docs, raw = provider.retrieve("hello", k=50, user_id="u-retry")

    assert attempts == 2
    assert docs == []
    assert raw is not None and raw["hits"] == 0
    provider.cleanup()
