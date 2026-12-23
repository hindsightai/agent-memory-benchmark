"""AME (Artificial Mind Engine) HTTP cloud memory provider for Agent Memory Benchmark."""

import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import httpx

from ..models import Document
from .base import MemoryProvider

logger = logging.getLogger(__name__)

_DEFAULT_CHUNK_CHARS = 2_000
_DEFAULT_BATCH_SIZE = 40
_MAX_QUERY_CHARS = 3_900
_MAX_RETRIES = 4


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _extract_turn_anchor_dt(turn_text: str) -> datetime | None:
    if not turn_text.startswith("["):
        return None
    close_idx = turn_text.find("]", 1, 96)
    if close_idx <= 1:
        return None
    header = turn_text[1:close_idx]
    anchor = header.split("|", 1)[0].strip()
    if not anchor or anchor.lower().startswith("turn "):
        return None
    norm = " ".join(anchor.replace("_", " ").replace("-", " ").replace(",", " ").split())
    for fmt in ("%B %d %Y", "%b %d %Y", "%Y %m %d", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(norm, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _clamp_ame_dt(dt: datetime) -> datetime:
    floor_dt = datetime(1970, 1, 2, tzinfo=timezone.utc)
    ceil_dt = datetime.now(timezone.utc) + timedelta(days=300)
    if dt < floor_dt:
        return floor_dt
    if dt > ceil_dt:
        return datetime.now(timezone.utc)
    return dt


def _normalize_turn_block(
    block: str,
    active_date_str: str | None,
    prev_role: str = "user",
) -> tuple[str, str, str | None]:
    """Detect speaker role (inheriting prev_role for continuation paragraphs) and preserve date header."""
    anchor_dt = _extract_turn_anchor_dt(block)
    next_date_str = anchor_dt.strftime("%Y-%m-%d") if anchor_dt else active_date_str

    header = ""
    rest = block
    if block.startswith("["):
        close_idx = block.find("]", 1, 96)
        if close_idx > 1:
            header = block[1:close_idx].strip()
            rest = block[close_idx + 1:].lstrip()

    role = prev_role
    if rest.startswith("Assistant:") or rest.startswith("assistant:"):
        role = "assistant"
    elif rest.startswith("User:") or rest.startswith("user:"):
        role = "user"

    if not next_date_str:
        return role, block, next_date_str

    if header:
        if header.lower().startswith("turn "):
            normalized_header = f"[{next_date_str} | {header}]"
            return role, f"{normalized_header} {rest}", next_date_str
        if anchor_dt:
            # Canonicalize human month headers (e.g. "July-01-2024 | Turn 1") for consistent lexical/date search
            if "|" in header:
                _, tail = header.split("|", 1)
                normalized_header = f"[{next_date_str} | {tail.strip()}]"
            else:
                normalized_header = f"[{next_date_str}]"
            return role, f"{normalized_header} {rest}", next_date_str
        return role, block, next_date_str

    return role, f"[{next_date_str}] {block}", next_date_str


def _chunk_turns(
    content: str,
    max_chars: int,
    fallback_date_str: str | None = None,
) -> list[tuple[str, str]]:
    if not content or not content.strip():
        return []
    blocks = [b for b in content.split("\n\n") if b.strip()]
    chunks: list[tuple[str, str]] = []
    cur_parts: list[str] = []
    cur_role = "user"
    cur_len = 0
    active_date_str = fallback_date_str

    def _flush() -> None:
        nonlocal cur_parts, cur_len
        if cur_parts:
            chunks.append((cur_role, "\n\n".join(cur_parts)))
            cur_parts = []
            cur_len = 0

    def _split_oversized(role: str, block: str) -> list[tuple[str, str]]:
        parts: list[tuple[str, str]] = []
        header_prefix = ""
        if block.startswith("["):
            close_idx = block.find("]", 1, 96)
            if close_idx > 1:
                after = block[close_idx + 1:].lstrip()
                role_tag = ""
                if after.startswith("Assistant:") or after.startswith("assistant:"):
                    role_tag = after[:10] + " "
                elif after.startswith("User:") or after.startswith("user:"):
                    role_tag = after[:5] + " "
                header_prefix = block[: close_idx + 1] + " " + role_tag
        start = 0
        n = len(block)
        while start < n:
            budget = max_chars if start == 0 else max(400, max_chars - len(header_prefix))
            end = min(n, start + budget)
            if end < n:
                nl = block.rfind("\n", start + budget // 2, end)
                if nl > start:
                    end = nl + 1
                else:
                    sp = block.rfind(" ", start + budget // 2, end)
                    if sp > start:
                        end = sp + 1
            seg = block[start:end].strip()
            if seg:
                if start > 0 and header_prefix and not seg.startswith("["):
                    seg = header_prefix + seg
                parts.append((role, seg))
            start = end
        return parts

    for raw_block in blocks:
        role, block, active_date_str = _normalize_turn_block(raw_block, active_date_str, cur_role)
        if len(block) > max_chars:
            _flush()
            chunks.extend(_split_oversized(role, block))
            cur_role = role
            continue
        if cur_parts and cur_role != role:
            _flush()
        cur_role = role
        added = len(block) if not cur_parts else len(block) + 2
        if cur_parts and cur_len + added > max_chars:
            _flush()
            cur_role = role
        cur_parts.append(block)
        cur_len = len(block) if len(cur_parts) == 1 else cur_len + added

    _flush()
    return chunks


class AMEMemoryProvider(MemoryProvider):
    """Stateless HTTP client adapter for an AME AML endpoint (`/health`, `/scopes/{uid}`, `/reset`, `/add`, `/search`)."""

    name = "ame"
    description = "AME (Artificial Mind Engine) via HTTP AML adapter."
    kind = "cloud"
    provider = "ame"
    variant = "http-aml"
    link = "https://artificialmind.me"
    concurrency = 4

    def __init__(self):
        self._base_url = (os.environ.get("AME_AML_URL") or "http://localhost:8000").rstrip("/")
        self._api_key = (os.environ.get("AME_API_KEY") or "").strip() or None
        self._chunk_chars = max(800, min(22000, int(os.environ.get("AME_AML_CHUNK_CHARS") or _DEFAULT_CHUNK_CHARS)))
        self._batch_size = max(1, min(50, int(os.environ.get("AME_AML_BATCH_SIZE") or _DEFAULT_BATCH_SIZE)))
        self._default_top_k = int(os.environ.get("AME_AML_TOP_K") or (30 if self._chunk_chars <= 3500 else 10))
        self._client: httpx.Client | None = None
        self._default_user_id = "amb-ame-default"
        self._chunks_sent = 0
        self._batches_sent = 0

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            headers = {"Accept": "application/json"}
            if self._api_key:
                headers["X-Api-Key"] = self._api_key
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._client = httpx.Client(
                timeout=httpx.Timeout(120.0, connect=10.0),
                headers=headers,
            )
        return self._client

    def cleanup(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _request_with_retry(self, method: str, path: str, **kwargs) -> httpx.Response:
        client = self._get_client()
        url = f"{self._base_url}{path}"
        delay = 1.0
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                res = client.request(method, url, **kwargs)
                if res.status_code in (429, 502, 503, 504) and attempt < _MAX_RETRIES - 1:
                    retry_after = res.headers.get("retry-after")
                    wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else delay
                    time.sleep(min(wait, 15.0))
                    delay *= 2
                    continue
                res.raise_for_status()
                return res
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"AME AML request failed: {method} {url}")

    def prepare(self, store_dir: Path, unit_ids: set[str] | None = None, reset: bool = True) -> None:
        res = self._request_with_retry("GET", "/health")
        body = res.json()
        if not body.get("ok"):
            raise RuntimeError(f"AME AML health check failed: {body}")

        if reset:
            if unit_ids:
                for uid in sorted(unit_ids):
                    try:
                        self._request_with_retry("DELETE", f"/scopes/{quote(uid, safe='')}")
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code != 404:
                            raise
            else:
                self._request_with_retry("POST", "/reset", json={})

        self._chunks_sent = 0
        self._batches_sent = 0

    def ingest(self, documents: list[Document]) -> None:
        if not documents:
            return

        base_fallback_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        per_user_msgs: dict[str, list[dict]] = {}

        for doc in documents:
            uid = doc.user_id or self._default_user_id
            doc_dt = _parse_iso_dt(doc.timestamp) or base_fallback_dt
            fallback_date_str = doc_dt.strftime("%Y-%m-%d") if doc.timestamp else None
            chunks = _chunk_turns(doc.content or "", self._chunk_chars, fallback_date_str)
            if not chunks and doc.content and doc.content.strip():
                chunks = [("user", doc.content.strip())]
            buf = per_user_msgs.setdefault(uid, [])
            for doc_idx, (role, chunk) in enumerate(chunks):
                anchor_dt = _extract_turn_anchor_dt(chunk) or doc_dt
                ts_dt = _clamp_ame_dt(anchor_dt + timedelta(seconds=min(doc_idx, 43_200)))
                buf.append({
                    "role": role,
                    "timestamp": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "content": chunk,
                })

        total_chunks = 0
        total_batches = 0
        for uid, msgs in per_user_msgs.items():
            for batch_idx, offset in enumerate(range(0, len(msgs), self._batch_size)):
                batch = msgs[offset:offset + self._batch_size]
                payload = {
                    "request_id": f"{uid}_b{batch_idx}_{uuid.uuid4().hex[:8]}",
                    "user_id": uid,
                    "session_id": f"{uid}_b{batch_idx}",
                    "messages": batch,
                }
                self._request_with_retry("POST", "/add", json=payload)
                total_chunks += len(batch)
                total_batches += 1

        self._chunks_sent += total_chunks
        self._batches_sent += total_batches
        logger.info(
            "[ame] ingested chunks_sent=%d batches_sent=%d users=%d",
            total_chunks,
            total_batches,
            len(per_user_msgs),
        )

    def retrieve(
        self,
        query: str,
        k: int = 10,
        user_id: str | None = None,
        query_timestamp: str | None = None,
    ) -> tuple[list[Document], dict | None]:
        uid = user_id or self._default_user_id
        effective_k = max(k, self._default_top_k)
        t0 = time.perf_counter()
        res = self._request_with_retry(
            "POST",
            "/search",
            json={
                "user_id": uid,
                "query": (query or "")[:_MAX_QUERY_CHARS],
                "top_k": effective_k,
            },
        )
        retrieve_ms = round((time.perf_counter() - t0) * 1000, 1)
        payload = res.json()
        hits = payload.get("data") or []
        docs = [
            Document(
                id=str(hit.get("id", "")),
                content=str(hit.get("content", "")),
                user_id=uid,
                timestamp=hit.get("created_at"),
            )
            for hit in hits
            if hit.get("content")
        ]
        raw = {
            "retrieve_ms": retrieve_ms,
            "hits": len(docs),
            "chunks_sent": self._chunks_sent,
            "batches_sent": self._batches_sent,
            "scores": [hit.get("score") for hit in hits],
        }
        return docs, raw
