"""Mocked unit tests for AmeMemoryProvider (`ame`) — zero live HTTP calls."""

from __future__ import annotations

import asyncio
import io
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from memory_bench.memory import REGISTRY, get_memory_provider
from memory_bench.memory.ame import (
    AMEMemoryProvider,
    AmeMemoryProvider,
    _AmeHttpError,
    _estimate_passage_tokens_linear,
    _extract_credential_rule_labels,
    _redact_bearer_linear,
    _redact_pem_private_keys_linear_ex,
    _redact_raw_credentials,
    _reconcile_partial_credential_batch,
    _split_utf16_chunks,
    _translate_filters,
    _validate_batch_response,
)
from memory_bench.models import Document

ROOT = Path(__file__).parents[1]


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _http_error(
    url: str,
    status: int,
    body: dict[str, Any] | str,
    headers: dict[str, str] | None = None,
) -> urllib.error.HTTPError:
    raw = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
    return urllib.error.HTTPError(
        url=url,
        code=status,
        msg=f"HTTP {status}",
        hdrs=headers or {},  # type: ignore[arg-type]
        fp=io.BytesIO(raw),
    )


def _install_mock_urlopen(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float | None = None) -> _FakeHttpResponse:
        raw_body = req.data.decode("utf-8") if req.data else None
        headers = {k.lower(): v for k, v in req.header_items()}
        entry = {
            "method": req.get_method(),
            "url": req.full_url,
            "path": urllib.parse.urlparse(req.full_url).path,
            "headers": headers,
            "body": json.loads(raw_body) if raw_body is not None else None,
            "timeout": timeout,
        }
        calls.append(entry)
        result = handler(entry)
        if isinstance(result, Exception):
            raise result
        return _FakeHttpResponse(result)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    return calls


def _health_ok(rerank: str = "bge", visual: bool = False) -> dict[str, Any]:
    return {
        "ok": True,
        "version": "1.0.0-test",
        "retrievalStack": {
            "profile": "strict",
            "embeddingProvider": "remote",
            "embeddingModel": "test-embed",
            "rerankProvider": rerank,
            "rerankModel": "test-rerank" if rerank != "none" else None,
            "visualSidecarConfigured": visual,
            "failClosed": {
                "semanticRag": True,
                "embedding": True,
                "rerank": rerank != "none",
                "visual": visual,
            },
        },
    }


def _make_fake_sk() -> str:
    return "sk" + "-proj-" + "unitTEST000011112222"


def _make_fake_gh() -> str:
    return "ghp" + "_" + "unitTEST000011112222"


def _make_fake_slack() -> str:
    return "xoxb" + "-" + "0000-1111-unitTEST"


def _make_fake_aws() -> str:
    return "AKIA" + "000011112222"


def _make_fake_google() -> str:
    return "AIza" + "unitTEST00001111"


def _make_fake_jwt() -> str:
    return "eyJhbGci" + ".eyJzdWIiOiJ0ZXN0In0" + ".sigTEST1234"


def _make_fake_pem(closed: bool = True) -> str:
    header = "-----BEGIN " + "PRIVATE KEY-----"
    footer = "-----END " + "PRIVATE KEY-----"
    body = "\nMIIB_UNIT_TEST_KEY_MATERIAL\n"
    return f"{header}{body}{footer}" if closed else f"{header}{body}TRAILING_SECRET_BODY"


def _make_fake_db_uri() -> str:
    return "postgres://" + "dbuser:dbpass" + "@" + "db.example.invalid:5432/app"


class _FakeAnswerLLM:
    model_id = "fake-answer-model"

    def __init__(self, response: Any) -> None:
        self._response = response
        self.calls: list[tuple[str, Any]] = []

    def generate(self, prompt: str, schema: Any) -> Any:
        self.calls.append((prompt, schema))
        return self._response


def test_registry_metadata_and_catalog_parity() -> None:
    assert REGISTRY["ame"] is AmeMemoryProvider
    assert AMEMemoryProvider is AmeMemoryProvider
    provider = get_memory_provider("ame")
    assert isinstance(provider, AmeMemoryProvider)
    assert provider.name == "ame"
    assert provider.kind == "local"
    assert provider.provider == "ame"
    assert provider.variant == "http"
    assert provider.link == "https://artificialmind.me"
    assert provider.logo is None
    assert provider.concurrency == 4
    assert provider.supports_filters is True

    catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
    assert catalog["providers"]["ame"] == {
        "link": "https://artificialmind.me",
        "logo": None,
        "variants": {
            "http": {
                "key": "ame",
                "description": provider.description,
                "kind": "local",
            }
        },
    }


def test_initialize_prepare_ingest_retrieve_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AME_BASE_URL", "https://ame.example.invalid/")
    monkeypatch.setenv("AME_API_KEY", "unit-test-key")
    monkeypatch.delenv("AME_RERANK", raising=False)
    monkeypatch.delenv("AME_INCLUDE_VISUAL", raising=False)

    created = 0

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal created
        path = req["path"]
        method = req["method"]
        if method == "GET" and path == "/v1/health":
            assert "x-ame-api-key" not in req["headers"]
            return _health_ok(rerank="bge", visual=True)
        if method == "POST" and path == "/v1/minds":
            created += 1
            return {"mindId": f"mind-{created}"}
        if method == "POST" and path.endswith("/memories"):
            return {"memoryId": "mem-single"}
        if method == "POST" and path.endswith("/memories/batch"):
            n = len(req["body"]["items"])
            return {
                "ingestedCount": n,
                "rejectedCount": 0,
                "results": [{"index": i, "ok": True, "memoryId": f"m-{i}"} for i in range(n)],
            }
        if method == "POST" and path.endswith("/memories/flush"):
            return {"ok": True, "pendingEmbeddings": 0}
        if method == "POST" and path.endswith("/memories/search"):
            return {
                "totalMatches": 1,
                "results": [
                    {
                        "memoryId": "m-0",
                        "content": "Alice moved to Seattle.",
                        "summary": "Seattle move",
                        "eventTimestampIso": "2026-06-01T12:00:00Z",
                        "score": 0.87,
                        "tags": ["amb_doc:doc-1", "topic:home"],
                        "metadata": {"docId": "doc-1", "filename": "chat.txt", "path": "chats/chat.txt", "page": 2},
                    }
                ],
            }
        if method == "DELETE" and path == "/v1/minds/mind-2":
            raise _http_error(req["url"], 404, {"error": "not_found"})
        if method == "DELETE" and path.startswith("/v1/minds/"):
            return {"ok": True}
        raise AssertionError(f"Unexpected call: {method} {path}")

    calls = _install_mock_urlopen(monkeypatch, handler)
    provider = AmeMemoryProvider(run_id="run-basic")
    provider.prepare(tmp_path, unit_ids={"alice", "bob"}, reset=True)

    assert provider.base_url == "https://ame.example.invalid"
    assert provider._rerank_enabled is True
    assert provider._include_visual is True
    assert provider._created_mind_ids == ["mind-1", "mind-2"]

    provider.ingest(
        [
            Document(
                id="doc-1",
                user_id="alice",
                content="Alice moved to Seattle.",
                timestamp="2026-06-01T12:00:00Z",
                context="Seattle move",
                tags=["topic:home"],
            ),
            Document(
                id="doc-2",
                content="",
                user_id="alice",
                messages=[{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}],
            ),
        ]
    )

    docs, meta = provider.retrieve(
        "Where did Alice move?",
        k=5,
        user_id="alice",
        query_timestamp="2026-06-15T00:00:00Z",
    )
    assert len(docs) == 1
    assert docs[0] == Document(
        id="doc-1",
        content="Alice moved to Seattle.",
        user_id="alice",
        timestamp="2026-06-01T12:00:00Z",
        context="Seattle move",
        source_ids=["doc-1"],
        tags=["amb_doc:doc-1", "topic:home"],
        filename="chat.txt",
        path="chats/chat.txt",
        page=2,
    )
    assert meta == {
        "memories": [
            {
                "memory": 1,
                "text": "Alice moved to Seattle.",
                "source": "user",
                "timestamp": "2026-06-01T12:00:00Z",
                "context": "Seattle move",
                "filename": "chat.txt",
                "page": 2,
            }
        ]
    }

    search_call = next(c for c in calls if c["path"].endswith("/memories/search"))
    assert search_call["headers"]["x-ame-api-key"] == "unit-test-key"
    assert search_call["body"]["includeRevoked"] is False
    assert search_call["body"]["rerank"] is True
    assert search_call["body"]["includeVisual"] is True
    assert search_call["body"]["queryTimestampIso"] == "2026-06-15T00:00:00Z"

    provider.cleanup()
    assert provider._created_mind_ids == []
    assert provider._minds_by_user == {}
    assert provider._shared_mind_id is None


def test_cleanup_preserves_failed_minds(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(req: dict[str, Any]) -> dict[str, Any]:
        if req["method"] == "DELETE" and req["path"].endswith("/m-fail"):
            raise _http_error(req["url"], 403, {"error": "forbidden"})
        return {"ok": True}

    _install_mock_urlopen(monkeypatch, handler)
    provider = AmeMemoryProvider(base_url="https://ame.example.invalid", api_key="k", max_retries=0)
    provider._resolve_config()
    provider._created_mind_ids = ["m-ok", "m-fail"]
    provider._minds_by_user = {"alice": "m-ok", "bob": "m-fail"}

    with pytest.raises(RuntimeError, match="Failed to delete 1 AME mind"):
        provider.cleanup()
    assert provider._created_mind_ids == ["m-fail"]
    assert provider._minds_by_user == {"bob": "m-fail"}


def test_shared_corpus_and_user_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    created_personas: dict[str, str] = {}
    searched_minds: list[str] = []

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        path = req["path"]
        method = req["method"]
        if method == "GET" and path == "/v1/health":
            return _health_ok(rerank="none", visual=False)
        if method == "POST" and path == "/v1/minds":
            persona_name = req["body"]["persona"]["name"]
            mind_id = f"mind-{persona_name}"
            created_personas[persona_name] = mind_id
            return {"mindId": mind_id}
        if method == "POST" and path.endswith("/memories"):
            return {"memoryId": "mem-1"}
        if method == "POST" and path.endswith("/memories/flush"):
            return {"ok": True, "pendingEmbeddings": 0}
        if method == "POST" and path.endswith("/memories/search"):
            mind_id = path.split("/")[3]
            searched_minds.append(mind_id)
            if mind_id == "mind-amb-shared-corpus":
                return {
                    "totalMatches": 2,
                    "results": [
                        {"memoryId": "s1", "content": "shared manual rule alpha", "score": 0.90, "tags": ["amb_doc:manual-1"]},
                        {"memoryId": "s2", "content": "shared manual rule beta " * 40, "score": 0.85, "tags": ["amb_doc:manual-2"]},
                    ],
                }
            if mind_id == "mind-amb-alice":
                return {
                    "totalMatches": 1,
                    "results": [
                        {"memoryId": "a1", "content": "alice exception note", "score": 0.80, "tags": ["amb_doc:alice-1"]},
                    ],
                }
            raise AssertionError(f"Bob's mind must never be searched: {mind_id}")
        raise AssertionError(f"Unexpected call: {method} {path}")

    _install_mock_urlopen(monkeypatch, handler)
    provider = AmeMemoryProvider(base_url="https://ame.example.invalid", api_key="k", run_id="iso-1")
    provider.ingest(
        [
            Document(id="manual-1", user_id=None, content="Shared manual content"),
            Document(id="alice-1", user_id="alice", content="Alice private note"),
            Document(id="bob-1", user_id="bob", content="Bob private note"),
        ]
    )

    assert set(created_personas) == {"amb-shared-corpus", "amb-alice", "amb-bob"}

    # Shared-only query never touches user minds
    searched_minds.clear()
    shared_docs, _ = provider.retrieve("rule", k=5, user_id=None)
    assert searched_minds == ["mind-amb-shared-corpus"]
    assert all(d.user_id is None for d in shared_docs)

    # User query merges user + shared without starving either and never touches bob
    searched_minds.clear()
    merged_docs, meta = provider.retrieve("rule", k=3, user_id="alice")
    assert searched_minds == ["mind-amb-alice", "mind-amb-shared-corpus"]
    assert {d.id for d in merged_docs} == {"manual-1", "manual-2", "alice-1"}
    assert any(d.user_id == "alice" for d in merged_docs)
    assert any(d.user_id is None for d in merged_docs)
    assert meta is not None
    assert len(meta["memories"]) == 3
    assert all("id" not in m for m in meta["memories"])
    assert [m["memory"] for m in meta["memories"]] == [1, 2, 3]
    assert {m["source"] for m in meta["memories"]} == {"user", "shared"}
    assert {m["text"] for m in meta["memories"]} == {d.content for d in merged_docs}

    # Combined max_tokens budget trims across merged sources; tiny budget returns None raw_response
    trimmed_docs, trimmed_meta = provider.retrieve("rule", k=3, user_id="alice", filters={"max_tokens": 55})
    assert len(trimmed_docs) < len(merged_docs)
    assert trimmed_meta is not None and trimmed_meta.get("truncatedByMaxTokens") is True
    assert len(json.dumps(trimmed_meta, ensure_ascii=True)) <= 55 * 4
    _, tiny_meta = provider.retrieve("rule", k=3, user_id="alice", filters={"max_tokens": 5})
    assert tiny_meta is None

    # Blank/NUL/surrogate user_id fails closed
    for bad_uid in ("", "   ", "a\x00b", "\ud800"):
        with pytest.raises(ValueError):
            provider.retrieve("rule", k=1, user_id=bad_uid)


def test_ascii_only_credential_redaction_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sk = _make_fake_sk()
    fake_gh = _make_fake_gh()
    fake_slack = _make_fake_slack()
    fake_aws = _make_fake_aws()
    fake_google = _make_fake_google()
    fake_jwt = _make_fake_jwt()
    fake_pem_closed = _make_fake_pem(closed=True)
    fake_pem_open = _make_fake_pem(closed=False)
    fake_db = _make_fake_db_uri()

    sample = " | ".join([fake_sk, fake_gh, fake_slack, fake_aws, fake_google, fake_jwt, fake_db, fake_pem_closed])
    redacted = _redact_raw_credentials(sample)
    for secret in (fake_sk, fake_gh, fake_slack, fake_aws, fake_google, fake_jwt, fake_db, "MIIB_UNIT_TEST_KEY_MATERIAL"):
        assert secret not in redacted
    assert "[REDACTED_CREDENTIAL]" in redacted

    pem_out, unclosed = _redact_pem_private_keys_linear_ex(f"prefix {fake_pem_open}")
    assert unclosed is True
    assert "TRAILING_SECRET_BODY" not in pem_out
    assert pem_out == "prefix [REDACTED_CREDENTIAL]"

    # ASCII-only Bearer/Authorization redaction handles non-ASCII lookalikes cleanly without index drift
    turkish_prefix = "Authorİzation: "
    bearer_tok = "tok_1234567890abcdef"
    ascii_res = _redact_bearer_linear(f"Authorization: Bearer {bearer_tok} tail")
    assert ascii_res == "[REDACTED_CREDENTIAL] tail"
    unicode_res = _redact_bearer_linear(f"{turkish_prefix}Bearer {bearer_tok} tail")
    assert bearer_tok not in unicode_res
    assert unicode_res == f"{turkish_prefix}[REDACTED_CREDENTIAL] tail"
    assert _redact_bearer_linear("bearer plainword") == "bearer plainword"

    # Partial-batch credential rejection retries ONLY the failed item after redaction
    seen_batch_items: list[list[dict[str, Any]]] = []
    seen_single_items: list[dict[str, Any]] = []

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        if req["method"] == "GET" and req["path"] == "/v1/health":
            return _health_ok(rerank="none", visual=False)
        if req["method"] == "POST" and req["path"] == "/v1/minds":
            return {"mindId": "mind-cred"}
        if req["method"] == "POST" and req["path"].endswith("/memories/batch"):
            items = req["body"]["items"]
            seen_batch_items.append(items)
            return {
                "ingestedCount": 1,
                "rejectedCount": 1,
                "results": [
                    {"index": 0, "ok": True, "memoryId": "ok-0"},
                    {"index": 1, "ok": False, "error": "Raw credentials must not be passed (raw_credential_sk)"},
                ],
            }
        if req["method"] == "POST" and req["path"].endswith("/memories"):
            seen_single_items.append(req["body"])
            return {"memoryId": "retried-1"}
        if req["method"] == "POST" and req["path"].endswith("/memories/flush"):
            return {"ok": True, "pendingEmbeddings": 0}
        raise AssertionError(f"Unexpected call: {req['method']} {req['path']}")

    _install_mock_urlopen(monkeypatch, handler)
    provider = AmeMemoryProvider(base_url="https://ame.example.invalid", api_key="k", run_id="cred-1")
    provider.ingest(
        [
            Document(id="clean-doc", user_id="u1", content="Normal text message"),
            Document(id="cred-doc", user_id="u1", content=f"Leaked token {fake_sk} here"),
        ]
    )

    assert len(seen_batch_items) == 1
    assert len(seen_single_items) == 1
    assert fake_sk not in seen_single_items[0]["content"]
    assert "[REDACTED_CREDENTIAL]" in seen_single_items[0]["content"]
    assert seen_single_items[0]["metadata"]["docId"] == "cred-doc"


def test_http_400_credential_retry_doc_alias_roundtrip_and_filter_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sk = _make_fake_sk()
    orig_doc_id = f"doc:{fake_sk}"
    stored_payloads: list[dict[str, Any]] = []
    search_payloads: list[dict[str, Any]] = []

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        if req["method"] == "GET" and req["path"] == "/v1/health":
            return _health_ok(rerank="none", visual=False)
        if req["method"] == "POST" and req["path"] == "/v1/minds":
            return {"mindId": "mind-alias"}
        if req["method"] == "POST" and req["path"].endswith("/memories"):
            stored_payloads.append(req["body"])
            if len(stored_payloads) == 1:
                raise _http_error(req["url"], 400, {"error": "raw_credential_rejected"})
            return {"memoryId": "mem-alias"}
        if req["method"] == "POST" and req["path"].endswith("/memories/flush"):
            return {"ok": True, "pendingEmbeddings": 0}
        if req["method"] == "POST" and req["path"].endswith("/memories/search"):
            search_payloads.append(req["body"])
            alias = stored_payloads[-1]["metadata"]["docId"]
            return {
                "totalMatches": 1,
                "results": [
                    {
                        "memoryId": "mem-alias",
                        "content": "Safe redacted content",
                        "score": 0.95,
                        "tags": [f"amb_doc:{alias}", f"media_root:{alias}"],
                        "metadata": {"docId": alias},
                    }
                ],
            }
        raise AssertionError(f"Unexpected call: {req['method']} {req['path']}")

    _install_mock_urlopen(monkeypatch, handler)
    provider = AmeMemoryProvider(base_url="https://ame.example.invalid", api_key="k", run_id="alias-1")
    provider.ingest([Document(id=orig_doc_id, user_id="u1", content=f"key={fake_sk}")])

    assert len(stored_payloads) == 2
    redacted_item = stored_payloads[1]
    alias = redacted_item["metadata"]["docId"]
    assert alias.startswith("doc_alias_")
    assert fake_sk not in alias
    assert f"amb_doc:{alias}" in redacted_item["tags"]
    assert fake_sk not in redacted_item["content"]

    docs, raw_resp = provider.retrieve(
        "find doc",
        k=5,
        user_id="u1",
        filters={
            "all": [f"amb_doc:{orig_doc_id}"],
            "any": [[f"media_root:{orig_doc_id}"]],
            "none": ["excluded"],
            "narrow_any": [{"tags": [f"amb_doc:{orig_doc_id}"], "resolve": "exact"}],
            "max_tokens": 500,
        },
    )

    wire_filters = search_payloads[0]["tagFilters"]
    assert wire_filters["all"] == [f"amb_doc:{alias}"]
    assert wire_filters["any"] == [[f"media_root:{alias}"]]
    assert wire_filters["none"] == ["excluded"]
    assert wire_filters["narrowAny"] == [{"tags": [f"amb_doc:{alias}"], "resolve": "exact"}]
    assert search_payloads[0]["precisionMode"] == "high"
    assert search_payloads[0]["maxTokens"] == 500

    assert len(docs) == 1
    assert docs[0].id == orig_doc_id
    assert docs[0].source_ids == [orig_doc_id]
    assert docs[0].tags == [f"amb_doc:{orig_doc_id}", f"media_root:{orig_doc_id}"]
    assert raw_resp is not None
    serialized_raw = json.dumps(raw_resp)
    assert orig_doc_id not in serialized_raw
    assert fake_sk not in serialized_raw
    assert "id" not in raw_resp["memories"][0]

    # Invalid filter shapes fail closed
    for bad_filter in (
        {"unknown": ["x"]},
        {"any": []},
        {"narrow_any": [[]]},
        {"narrow_any": [{"tags": ["t"], "resolve": "regex"}]},
        {"max_tokens": True},
        {"max_tokens": 0},
        {"max_tokens": 200_001},
    ):
        with pytest.raises(ValueError):
            _translate_filters(bad_filter)


def test_strict_batch_validation_and_rule_allowlist() -> None:
    # Valid canonical and legacy payloads
    _validate_batch_response(
        {"ingestedCount": 2, "rejectedCount": 0, "results": [{"index": 0, "ok": True}, {"index": 1, "ok": True}]},
        2,
        "m1",
    )
    _validate_batch_response({"ingested": 2}, 2, "m1")
    _validate_batch_response({"memories": [{"id": "a"}, {"id": "b"}]}, 2, "m1")

    invalid_payloads: list[Any] = [
        "not-a-dict",
        {},
        {"ingestedCount": True},
        {"rejectedCount": False},
        {"rejectedCount": 1},
        {"ingestedCount": 1},
        {"ingestedCount": 2, "results": [{"index": 0, "ok": True}]},
        {"ingestedCount": 2, "results": [{"index": 0, "ok": True}, {"index": 0, "ok": True}]},
        {"ingestedCount": 2, "results": [{"index": 0, "ok": True}, {"index": True, "ok": True}]},
        {"ingestedCount": 2, "results": [{"index": 0, "ok": True}, {"index": 1, "ok": False}]},
        {"ingestedCount": 2, "results": [{"index": 0, "ok": True}, {"index": 2, "ok": True}]},
        {"ingestedCount": 2, "results": [{"index": 0, "ok": True}, {"index": 1, "ok": "yes"}]},
    ]
    for bad in invalid_payloads:
        with pytest.raises(RuntimeError):
            _validate_batch_response(bad, 2, "m1")

    # Partial reconciliation rejects mixed/malformed failures
    assert (
        _reconcile_partial_credential_batch(
            {
                "ingestedCount": 1,
                "rejectedCount": 1,
                "results": [
                    {"index": 0, "ok": True},
                    {"index": 1, "ok": False, "error": "other error"},
                ],
            },
            2,
        )
        is None
    )
    assert (
        _reconcile_partial_credential_batch(
            {
                "ingestedCount": 2,
                "rejectedCount": 1,
                "results": [
                    {"index": 0, "ok": True},
                    {"index": 1, "ok": False, "error": "Raw credentials must not be passed (raw_credential_sk)"},
                ],
            },
            2,
        )
        is None
    )

    assert _extract_credential_rule_labels(
        [
            {"error": "Raw credentials must not be passed (raw_credential_sk)"},
            {"error": "Raw credentials must not be passed (arbitrary_secret_dump)"},
        ]
    ) == ["raw_credential_sk", "raw_credential_rejected"]


def test_direct_answer_with_question_date(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(req: dict[str, Any]) -> dict[str, Any]:
        if req["method"] == "GET" and req["path"] == "/v1/health":
            return _health_ok(rerank="none", visual=False)
        if req["method"] == "POST" and req["path"].endswith("/memories/search"):
            mind_id = req["path"].split("/")[3]
            if mind_id == "shared-m":
                return {
                    "totalMatches": 1,
                    "results": [
                        {
                            "memoryId": "s1",
                            "content": "Standard refund window is 30 days.",
                            "tags": ["amb_doc:manual-1"],
                            "metadata": {"docId": "manual-1", "filename": "policy.pdf", "page": 4},
                        }
                    ],
                }
            return {
                "totalMatches": 1,
                "results": [
                    {
                        "memoryId": "u1",
                        "content": "Approved 60-day exception for Alice.",
                        "summary": "approved exception",
                        "eventTimestampIso": "2026-12-01T09:00:00Z",
                        "tags": ["amb_doc:exc-1"],
                        "metadata": {"docId": "exc-1"},
                    }
                ],
            }
        raise AssertionError(f"Unexpected call: {req['method']} {req['path']}")

    _install_mock_urlopen(monkeypatch, handler)
    llm = _FakeAnswerLLM({"reasoning": "Exception overrides manual.", "answer": "  60 days  "})
    provider = AmeMemoryProvider(base_url="https://ame.example.invalid", api_key="k", answer_llm=llm)
    provider._minds_by_user["alice"] = "user-m"
    provider._shared_mind_id = "shared-m"

    answer, context_text, meta = provider.direct_answer(
        "What is my refund window?",
        user_id="alice",
        query_timestamp="2026-12-30T10:00:00Z",
    )
    assert answer == "60 days"
    assert "source=shared" in context_text and "file=policy.pdf" in context_text and "page=4" in context_text
    assert "source=user" in context_text and "date=2026-12-01T09:00:00Z" in context_text and "note=approved exception" in context_text
    prompt, schema = llm.calls[0]
    assert "QUESTION DATE: 2026-12-30T10:00:00Z" in prompt
    assert "QUESTION:\nWhat is my refund window?" in prompt
    assert schema.required == ["reasoning", "answer"]
    assert meta is not None and meta["answerModel"] == "fake-answer-model"
    assert "mindMeta" in meta and "mindId" in meta["mindMeta"]
    assert "memories" not in meta["mindMeta"]

    # Async wrapper and omitted query_timestamp
    async_answer, _, _ = asyncio.run(provider.async_direct_answer("What is my refund window?", user_id="alice"))
    assert async_answer == "60 days"
    assert "QUESTION DATE:" not in llm.calls[1][0]

    # Empty answer fails closed
    bad_provider = AmeMemoryProvider(
        base_url="https://ame.example.invalid",
        api_key="k",
        answer_llm=_FakeAnswerLLM({"reasoning": "none", "answer": "   "}),
    )
    bad_provider._shared_mind_id = "shared-m"
    with pytest.raises(RuntimeError, match="empty answer"):
        bad_provider.direct_answer("Anything?", user_id=None)


def test_transient_retry_fail_closed_and_containment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    attempts = 0

    def retry_handler(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _http_error(req["url"], 429, {"error": "rate_limited"}, headers={"Retry-After": "0"})
        return {"ok": True}

    _install_mock_urlopen(monkeypatch, retry_handler)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    provider = AmeMemoryProvider(base_url="https://ame.example.invalid", api_key="k", retry_base_delay_s=0.01)
    provider.initialize()
    assert attempts == 2

    fc_attempts = 0

    def fail_closed_handler(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal fc_attempts
        fc_attempts += 1
        raise _http_error(req["url"], 503, {"error": "SEMANTIC_RAG_FAIL_CLOSED sensitive-internal-detail"})

    _install_mock_urlopen(monkeypatch, fail_closed_handler)
    with pytest.raises(_AmeHttpError) as exc_info:
        provider._request("POST", "/v1/minds/m1/memories/search", body={"query": "x"})
    assert fc_attempts == 1
    assert exc_info.value.is_fail_closed is True
    assert "sensitive-internal-detail" not in str(exc_info.value)

    # Media root containment rejects files outside allowed root and masks host paths
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"\x89PNG\r\n\x1a\n")
    contained = AmeMemoryProvider(allowed_media_roots=[allowed_root])
    assert contained._safe_relative_path(str(outside)) == "secret.png"
    with pytest.raises(ValueError, match="outside authorized root"):
        contained._read_contained_media_bytes(str(outside))

    # UTF-16 chunking and token estimate parity for astral characters
    astral = "😀" * 5
    assert _estimate_passage_tokens_linear(astral) == (5 * 16 + 11) // 12
    assert _split_utf16_chunks("hello\n\nworld", max_units=8) == ["hello", "world"]


def test_raw_response_id_scrubbing_media_descriptor_and_payload_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(req: dict[str, Any]) -> dict[str, Any]:
        if req["method"] == "GET" and req["path"] == "/v1/health":
            return _health_ok(rerank="none", visual=False)
        if req["method"] == "POST" and req["path"].endswith("/memories/search"):
            mind_id = req["path"].split("/")[3]
            if mind_id == "m-lme":
                return {
                    "totalMatches": 3,
                    "results": [
                        {
                            "memoryId": "r1",
                            "content": "Went skiing in Aspen.",
                            "summary": "Session q7_answer_2023-02-10 - happened on 2023-02-10 UTC.",
                            "tags": ["amb_doc:q7_answer_2023-02-10"],
                            "metadata": {"docId": "q7_answer_2023-02-10", "filename": "q7_answer_2023-02-10.md"},
                        },
                        {
                            "memoryId": "r2",
                            "summary": "Fallback summary citing exc_answer_42 policy.",
                            "tags": ["amb_doc:exc_answer_42"],
                            "metadata": {"docId": "exc_answer_42"},
                        },
                        {
                            "memoryId": "r3",
                            "content": "[media:image/png] report-10-final.png — Session 10 on 2023-02-10 with 10 GB (page 10)",
                            "tags": ["amb_doc:10"],
                            "metadata": {"docId": "10", "filename": "report-10-final.png"},
                        },
                    ],
                }
            raise AssertionError(f"Unexpected search mind: {mind_id}")
        raise AssertionError(f"Unexpected call: {req['method']} {req['path']}")

    _install_mock_urlopen(monkeypatch, handler)
    llm = _FakeAnswerLLM({"reasoning": "Grounded.", "answer": "Aspen"})
    provider = AmeMemoryProvider(base_url="https://ame.example.invalid", api_key="k", answer_llm=llm)
    provider._minds_by_user["u-lme"] = "m-lme"

    docs, raw = provider.retrieve("skiing", k=5, user_id="u-lme")
    assert [d.id for d in docs] == ["q7_answer_2023-02-10", "exc_answer_42", "10"]
    assert raw is not None
    raw_json = json.dumps(raw)
    assert "answer_" not in raw_json
    assert "q7_answer_2023-02-10" not in raw_json
    assert "exc_answer_42" not in raw_json
    assert "2023-02-10" in raw_json
    assert "with 10 GB" in raw_json
    assert "(page 10)" in raw_json
    assert "report-memory-3-final.png" in raw_json

    # direct_answer applies the exact same media & ID scrubbing without reporting unused payload-cap truncation
    monkeypatch.setenv("AME_MAX_RAW_RESPONSE_CHARS", "1")
    ans, ctx, da_meta = provider.direct_answer("skiing", user_id="u-lme")
    assert ans == "Aspen"
    assert "answer_" not in ctx
    assert "report-memory-3-final.png" in ctx
    assert "with 10 GB" in ctx
    assert "(page 10)" in ctx
    assert da_meta is not None and "truncatedByPayloadCap" not in da_meta["mindMeta"]

    # Payload cap leaves retrieval docs intact, sets truncatedByPayloadCap (not truncatedByMaxTokens), 0-byte overrun
    monkeypatch.setenv("AME_MAX_RAW_RESPONSE_CHARS", "260")
    cap_docs, cap_raw = provider.retrieve("skiing", k=5, user_id="u-lme")
    assert len(cap_docs) == 3
    assert cap_raw is not None
    assert cap_raw.get("truncatedByPayloadCap") is True
    assert "truncatedByMaxTokens" not in cap_raw
    assert len(json.dumps(cap_raw, ensure_ascii=True)) <= 260

    # Late-flag repack keeps smaller fitting candidate instead of dropping to None
    abc_docs = [
        Document(id="a1", content="A" * 18, user_id="u"),
        Document(id="b1", content="B" * 80, user_id="u"),
        Document(id="c1", content="hi", user_id="u"),
    ]
    monkeypatch.setenv("AME_MAX_RAW_RESPONSE_CHARS", "103")
    abc_raw, _, abc_cap = AmeMemoryProvider._build_llm_raw_response(abc_docs, total_matches=3, truncated=False)
    assert abc_cap is True and abc_raw is not None
    assert [m["text"] for m in abc_raw["memories"]] == ["hi"]
    assert len(json.dumps(abc_raw, ensure_ascii=True)) <= 103

    # Joint pair packing preserves per-source floor when shorter user+shared pair fits
    pair_docs = [
        Document(id="u_long", content="U" * 70, user_id="alice"),
        Document(id="u_short", content="u_ok", user_id="alice"),
        Document(id="s_short", content="s_ok", user_id=None),
    ]
    monkeypatch.setenv("AME_MAX_RAW_RESPONSE_CHARS", "170")
    pair_raw, _, pair_cap = AmeMemoryProvider._build_llm_raw_response(
        pair_docs, total_matches=3, truncated=False, max_items=2
    )
    assert pair_cap is True and pair_raw is not None
    assert {m["source"] for m in pair_raw["memories"]} == {"user", "shared"}
    assert len(json.dumps(pair_raw, ensure_ascii=True)) <= 170
