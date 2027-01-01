"""Upstream Agent Memory Benchmark (AMB) drop-in provider for AME.

Drop into `src/memory_bench/memory/ame.py` in `hindsightai/agent-memory-benchmark`
and register in `src/memory_bench/memory/__init__.py` (see `REGISTRY_PATCH.md`).

Python 3.11+ standard library only (zero third-party dependencies).
Pure thin HTTP protocol adapter with zero dataset-specific logic or prompts.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import mimetypes
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from bisect import bisect_left
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:  # Inside upstream hindsightai/agent-memory-benchmark
    from ..models import Document  # type: ignore[import-not-found]
    from .base import MemoryProvider  # type: ignore[import-not-found]
except ImportError:  # Standalone import fallback (unit tests & local live E2E)
    from abc import ABC, abstractmethod
    from dataclasses import dataclass

    @dataclass
    class Document:  # type: ignore[no-redef]
        id: str
        content: str
        user_id: str | None = None
        messages: list[dict[str, Any]] | None = None
        timestamp: str | None = None
        context: str | None = None
        source_ids: list[str] | None = None
        tags: list[str] | None = None
        path: str | None = None
        filename: str | None = None
        page: int | None = None

    class MemoryProvider(ABC):  # type: ignore[no-redef]
        name: str
        description: str
        kind: str
        provider: str | None = None
        variant: str | None = None
        link: str | None = None
        logo: str | None = None
        concurrency: int = 4
        supports_filters: bool = False

        def initialize(self) -> None: ...
        def cleanup(self) -> None: ...
        def prepare(self, store_dir: Path, unit_ids: set[str] | None = None, reset: bool = True) -> None: ...
        def set_extraction_labels(self, labels: list[Any] | None) -> None: ...
        @abstractmethod
        def ingest(self, documents: list[Document]) -> None: ...
        @abstractmethod
        def retrieve(
            self,
            query: str,
            k: int = 10,
            user_id: str | None = None,
            query_timestamp: str | None = None,
            filters: Any | None = None,
        ) -> tuple[list[Document], dict[str, Any] | None]: ...


_LOG = logging.getLogger(__name__)
_BATCH_SIZE = 50
_MAX_BATCH_BYTES = 768 * 1024  # Safely under the 1 MiB server body limit
_FLUSH_EVERY_BATCHES = 4  # Periodically drain embeddings so large corpora never exceed HTTP/server timeouts
_FLUSH_EVERY_CHARS = 1_500_000
_FLUSH_EVERY_MEDIA = 200
_MAX_MEDIA_FILE_BYTES = 10 * 1024 * 1024  # Matches server 10 MiB decoded media limit
_MAX_VIDEO_FILE_BYTES = 256 * 1024 * 1024  # Local file ceiling for ffmpeg keyframe extraction
_MAX_PDF_FILE_BYTES = 128 * 1024 * 1024  # Local file ceiling for binary-only PDF text extraction
_MAX_PDF_PAGES = 2_000
_MAX_PDF_EXTRACTED_BYTES = 32 * 1024 * 1024
_PDF_EXTRACT_TIMEOUT_S = 60.0
_DEFAULT_RETRIEVE_TOP_K = 24
_DEFAULT_RAG_MAX_TOKENS = 16_000
_DEFAULT_DIRECT_ANSWER_TOP_K = 24
_NARROW_ANY_EXACT_TAG_CAP = 512  # Matches server exact narrowAny cap
_NARROW_ANY_FUZZY_TAG_CAP = 128  # Matches server fuzzy narrowAny cap (DoS bound)
_NARROW_ANY_TOTAL_TAG_CAP = 1024
_NARROW_ANY_TOTAL_FUZZY_CAP = 256
_SOURCE_TAG_PREFIX = "amb_doc:"
_MAX_CONTENT_UTF16_UNITS = 32_000
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_FAIL_CLOSED_MARKERS = ("SEMANTIC_RAG_FAIL_CLOSED", "VISUAL_SIDECAR_FAIL_CLOSED")
_SERVER_RASTER_MIMES = frozenset({"image/png", "image/jpeg", "image/jpg", "image/webp"})
_SERVER_MEDIA_MIMES = frozenset({
    "image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif",
    "application/pdf",
    "video/mp4", "video/webm", "video/quicktime", "video/x-matroska",
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/ogg", "audio/webm", "audio/mp4",
})
_EXT_TO_SERVER_MEDIA_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".pdf": "application/pdf",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
}
_MIME_ALIASES: dict[str, str] = {
    "audio/x-wav": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/x-m4a": "audio/mp4",
    "video/x-m4v": "video/mp4",
    "image/jpg": "image/jpeg",
}
_NON_MEDIA_CODE_SUFFIXES = frozenset({
    ".ts", ".tsx", ".mts", ".cts", ".js", ".mjs", ".py", ".rs", ".go", ".md", ".txt", ".json", ".yaml", ".yml",
})
_ALLOWED_FILTER_KEYS = frozenset({"all", "any", "none", "narrow_any", "narrowAny", "max_tokens", "maxTokens"})


def _sanitize_utf8(raw: Any) -> str:
    """Strip NUL bytes and replace unpaired UTF-16 surrogates cleanly."""
    if raw is None:
        return ""
    return str(raw).replace("\x00", "").encode("utf-8", errors="replace").decode("utf-8")


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return None


def _read_field(obj: Any, *names: str) -> Any:
    for name in names:
        val = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _split_utf16_chunks(text: str, max_units: int = _MAX_CONTENT_UTF16_UNITS) -> list[str]:
    """Split text cleanly by UTF-16 code units, preferring natural line/paragraph boundaries."""
    if not text or not text.strip():
        return []
    if len(text) * 2 <= max_units:
        return [text]
    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        units = 0
        end = start
        min_units = int(max_units * 0.75)
        last_para = -1
        last_nl = -1
        last_ws = -1
        while end < n:
            ch = text[end]
            cu = 2 if ord(ch) > 0xFFFF else 1
            if units + cu > max_units:
                break
            if units >= min_units:
                if ch == "\n":
                    if end > start and text[end - 1] == "\n":
                        last_para = end - 1
                    last_nl = end
                elif ch in (" ", "\t"):
                    last_ws = end
            units += cu
            end += 1
        if end >= n:
            tail = text[start:n]
            if tail.strip():
                chunks.append(tail)
            break
        split_at = last_para if last_para > start else (last_nl if last_nl > start else (last_ws if last_ws > start else end))
        if split_at <= start:
            split_at = max(start + 1, end)
        chunk = text[start:split_at]
        if chunk.strip():
            chunks.append(chunk)
        # Skip inter-chunk separator whitespace so next chunk begins cleanly while every chunk stays a verbatim substring.
        next_start = split_at
        while next_start < n and text[next_start] in ("\n", "\r", " ", "\t"):
            next_start += 1
        start = next_start if next_start > split_at else split_at
    return chunks if chunks else ([text] if text.strip() else [])


def _pack_batches(
    items: list[tuple[dict[str, Any], int]],
    *,
    max_items: int = _BATCH_SIZE,
    max_bytes: int = _MAX_BATCH_BYTES,
) -> list[list[tuple[dict[str, Any], int]]]:
    """Pack items into batches bounded by item count and serialized UTF-8 byte budget."""
    batches: list[list[tuple[dict[str, Any], int]]] = []
    current: list[tuple[dict[str, Any], int]] = []
    base_overhead = len(b'{"items":[]}')
    current_bytes = base_overhead
    for pair in items:
        item_bytes = len(json.dumps(pair[0], ensure_ascii=False).encode("utf-8"))
        added = item_bytes if not current else item_bytes + 2
        if current and (len(current) >= max_items or current_bytes + added > max_bytes):
            batches.append(current)
            current, current_bytes = [pair], base_overhead + item_bytes
        else:
            current.append(pair)
            current_bytes += added
    if current:
        batches.append(current)
    return batches


_CREDENTIAL_PLACEHOLDER = "[REDACTED_CREDENTIAL]"
_RAW_CRED_ERR_MARKER = "Raw credentials must not be passed"
_DOC_ALIAS_PREFIX = "doc_alias_"
_ALLOWED_CREDENTIAL_RULES = frozenset({
    "raw_credential_sk",
    "raw_credential_github_pat",
    "raw_credential_slack_token",
    "raw_credential_bearer",
    "raw_credential_jwt",
    "raw_credential_aws_access_key",
    "raw_credential_google_api_key",
    "raw_credential_pem_private_key",
    "raw_credential_db_uri",
    "raw_credential_rejected",
})
_PEM_BEGIN_MARKER = "-----BEGIN"
_PEM_END_MARKER = "-----END"
_PEM_BEGIN_RE = re.compile(
    r"-----BEGIN\s+(?:(?:RSA|EC|DSA|OPENSSH|PGP|ENCRYPTED)\s+)?PRIVATE\s+KEY-----",
    re.ASCII,
)
_PEM_END_RE = re.compile(
    r"-----END\s+(?:(?:RSA|EC|DSA|OPENSSH|PGP|ENCRYPTED)\s+)?PRIVATE\s+KEY-----",
    re.ASCII,
)
_BEARER_RE = re.compile(r"\bbearer\b", re.IGNORECASE | re.ASCII)
_JWT_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")
_BEARER_TOK_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._~+/=-")
_LINEAR_CRED_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|live-|test-|ant-api\d+-)[A-Za-z0-9_-]{4,}\b|\bsk-[A-Za-z0-9_-]{8,}\b", re.IGNORECASE | re.ASCII),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{4,}\b", re.ASCII),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{4,}\b", re.ASCII),
    re.compile(r"\bAKIA[0-9A-Z]{8,}\b", re.ASCII),
    re.compile(r"\bAIza[0-9A-Za-z_-]{8,}\b", re.ASCII),
    re.compile(
        r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?)://[^\s:@/'\"<>]{1,64}:[^\s@/'\"<>]{1,128}@[^\s'\"<>]{1,256}",
        re.IGNORECASE | re.ASCII,
    ),
)

_PDF_EXTRACT_WORKER_CODE = """
import json, sys
if sys.path and sys.path[0] == "":
    sys.path.pop(0)
try:
    import resource
    _lim = 1536 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (_lim, _lim))
except Exception:
    pass
path, max_pages, req_page, max_out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
out = sys.stdout.buffer
used_bytes = 0
def _emit(raw):
    global used_bytes
    used_bytes += len(raw)
    if used_bytes > max_out:
        sys.stderr.write("output_limit_exceeded\\n")
        sys.exit(6)
    out.write(raw)
def _run_pages(total, get_text):
    if req_page > 0:
        if req_page > total:
            sys.stderr.write(f"page_out_of_range:{req_page}:{total}\\n")
            sys.exit(3)
        targets = [req_page - 1]
    else:
        if total > max_pages:
            sys.stderr.write(f"too_many_pages:{total}:{max_pages}\\n")
            sys.exit(4)
        targets = range(total)
    skipped_empty = 0
    first = True
    _emit(b'{"pages":[')
    for i in targets:
        raw_t = get_text(i) or ""
        t = raw_t.encode("utf-8", errors="replace").decode("utf-8").strip()
        if t:
            chunk = json.dumps([i + 1, t], ensure_ascii=True).encode("ascii")
            _emit(chunk if first else (b"," + chunk))
            first = False
        else:
            skipped_empty += 1
    _emit(f'],"skipped_empty":{skipped_empty}}}'.encode("ascii"))
used = False
try:
    from pypdf import PdfReader
except ImportError:
    pass
else:
    used = True
    reader = PdfReader(path)
    _run_pages(len(reader.pages), lambda i: reader.pages[i].extract_text())
if not used:
    try:
        import fitz
    except ImportError:
        sys.stderr.write("no_pdf_backend\\n")
        sys.exit(5)
    doc = fitz.open(path)
    try:
        _run_pages(len(doc), lambda i: doc[i].get_text("text"))
    finally:
        doc.close()
""".strip()


def _estimate_passage_tokens_linear(text: str) -> int:
    """Exact UTF-16 parity port of AME kernel estimatePassageTokensLinear()."""
    weighted_twelfths = 0
    for ch in text:
        code = ord(ch)
        if code > 0xFFFF:
            # Astral plane encodes as 2 UTF-16 surrogate code units (>= 0x1100 each).
            weighted_twelfths += 16
        elif code >= 0x1100:
            weighted_twelfths += 8
        elif (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122) or code <= 32:
            weighted_twelfths += 3
        else:
            weighted_twelfths += 6
    return max(1, (weighted_twelfths + 11) // 12)


class _AmeHttpError(RuntimeError):
    """Sanitized HTTP error preserving typed flags without echoing untrusted response bodies."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        is_fail_closed: bool = False,
        is_raw_credential: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.is_fail_closed = is_fail_closed
        self.is_raw_credential = is_raw_credential


def _is_word_char(ch: str) -> bool:
    """ASCII-only JS \\w parity (matches JavaScript regex engine in AME kernel)."""
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "_"


def _is_ascii_letter(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def _validate_user_id(user_id: str | None) -> str | None:
    """Only explicit None denotes the shared corpus; blank/NUL/surrogate IDs fail closed."""
    if user_id is None:
        return None
    if not isinstance(user_id, str):
        raise ValueError(f"user_id must be str or None, got {type(user_id).__name__}")
    if "\x00" in user_id or not user_id.strip():
        raise ValueError("user_id must be None (shared corpus) or a non-blank string without NUL bytes")
    try:
        user_id.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError("user_id must be valid UTF-8 without unpaired surrogates") from exc
    return user_id


def _redact_pem_private_keys_linear_ex(text: str) -> tuple[str, bool]:
    """Strictly linear PEM redaction. Never leaves trailing private-key body past a fixed byte cap."""
    if _PEM_BEGIN_MARKER not in text:
        return text, False
    n = len(text)
    out: list[str] = []
    cursor = 0
    unclosed = False
    while cursor < n:
        idx = text.find(_PEM_BEGIN_MARKER, cursor)
        if idx == -1:
            out.append(text[cursor:])
            break
        m = _PEM_BEGIN_RE.match(text, idx)
        if m is None:
            out.append(text[cursor : idx + len(_PEM_BEGIN_MARKER)])
            cursor = idx + len(_PEM_BEGIN_MARKER)
            continue
        out.append(text[cursor:idx])
        out.append(_CREDENTIAL_PLACEHOLDER)
        header_end = m.end()

        # Find next BEGIN or END anywhere ahead (strictly O(L) forward scan, no 16KB blind truncation leak).
        next_begin_idx = -1
        scan_b = header_end
        while scan_b < n:
            b_pos = text.find(_PEM_BEGIN_MARKER, scan_b)
            if b_pos == -1:
                break
            if _PEM_BEGIN_RE.match(text, b_pos) is not None:
                next_begin_idx = b_pos
                break
            scan_b = b_pos + len(_PEM_BEGIN_MARKER)

        matched_end_stop = -1
        scan_e = header_end
        search_e_limit = next_begin_idx if next_begin_idx != -1 else n
        while scan_e < search_e_limit:
            e_pos = text.find(_PEM_END_MARKER, scan_e, search_e_limit)
            if e_pos == -1:
                break
            em = _PEM_END_RE.match(text, e_pos)
            if em is not None:
                matched_end_stop = em.end()
                break
            scan_e = e_pos + len(_PEM_END_MARKER)

        if matched_end_stop != -1:
            cursor = matched_end_stop
        elif next_begin_idx != -1:
            cursor = next_begin_idx
        else:
            cursor = n
            unclosed = True
    return "".join(out), unclosed


def _redact_pem_private_keys_linear(text: str) -> str:
    redacted, _ = _redact_pem_private_keys_linear_ex(text)
    return redacted


def _strip_leading_open_pem(text: str) -> tuple[str, bool]:
    """Consume continuation body of a PEM block opened in an earlier chunk of the same document."""
    n = len(text)
    scan_e = 0
    while scan_e < n:
        e_pos = text.find(_PEM_END_MARKER, scan_e)
        if e_pos == -1:
            return _CREDENTIAL_PLACEHOLDER, True
        em = _PEM_END_RE.match(text, e_pos)
        if em is not None:
            tail = text[em.end() :]
            return (_CREDENTIAL_PLACEHOLDER + tail), False
        scan_e = e_pos + len(_PEM_END_MARKER)
    return _CREDENTIAL_PLACEHOLDER, True


def _redact_jwts_linear(text: str) -> str:
    if "eyJ" not in text:
        return text
    n = len(text)
    out: list[str] = []
    out_pos = 0
    cursor = 0
    while cursor < n:
        idx = text.find("eyJ", cursor)
        if idx == -1:
            break
        if idx > 0 and _is_word_char(text[idx - 1]):
            cursor = idx + 3
            continue
        p1 = idx + 3
        while p1 < n and text[p1] in _JWT_CHARS:
            p1 += 1
        if p1 - (idx + 3) < 4 or p1 >= n or text[p1] != ".":
            cursor = p1
            continue
        p2_start = p1 + 1
        p2 = p2_start
        while p2 < n and text[p2] in _JWT_CHARS:
            p2 += 1
        if p2 - p2_start < 4:
            cursor = p2
            continue
        end = p2
        if end < n and text[end] == ".":
            p3 = end + 1
            while p3 < n and text[p3] in _JWT_CHARS:
                p3 += 1
            end = p3
        if end < n and _is_word_char(text[end]):
            cursor = end
            continue
        out.append(text[out_pos:idx])
        out.append(_CREDENTIAL_PLACEHOLDER)
        out_pos = end
        cursor = end
    if out_pos == 0:
        return text
    out.append(text[out_pos:])
    return "".join(out)


def _redact_bearer_linear(text: str) -> str:
    """Length-preserving ASCII-only case-insensitive Bearer/Authorization redactor (immune to İ/Unicode shift)."""
    n = len(text)
    out: list[str] = []
    out_pos = 0
    cursor = 0
    while cursor < n:
        m = _BEARER_RE.search(text, cursor)
        if m is None:
            break
        idx = m.start()
        end_kw = m.end()
        if idx > 0 and _is_word_char(text[idx - 1]):
            cursor = end_kw
            continue
        p = end_kw
        if p >= n or not text[p].isspace():
            cursor = p
            continue
        while p < n and text[p].isspace():
            p += 1
        tok_start = p
        while p < n and text[p] in _BEARER_TOK_CHARS:
            p += 1
        tok_end = p
        while tok_end > tok_start and text[tok_end - 1] == ".":
            tok_end -= 1
        tok_len = tok_end - tok_start
        if tok_len < 4:
            cursor = max(end_kw, tok_end)
            continue

        # Check optional `Authorization:` header prefix immediately preceding `Bearer` using ASCII-only match.
        auth_start: int | None = None
        back = idx - 1
        while back >= out_pos and text[back].isspace():
            back -= 1
        if back >= out_pos and text[back] == ":":
            back -= 1
            while back >= out_pos and text[back].isspace():
                back -= 1
            cand_start = back - len("authorization") + 1
            if cand_start >= out_pos:
                slice_txt = text[cand_start : back + 1]
                if (
                    slice_txt.isascii()
                    and slice_txt.lower() == "authorization"
                    and (cand_start == 0 or not _is_word_char(text[cand_start - 1]))
                ):
                    auth_start = cand_start

        tok = text[tok_start:tok_end]
        has_non_letter = any(not _is_ascii_letter(c) for c in tok)
        is_cap_mixed = (
            text[idx] == "B"
            and not has_non_letter
            and any("A" <= c <= "Z" for c in tok[1:])
        )
        matched = (
            (auth_start is not None)
            or tok_len >= 16
            or has_non_letter
            or is_cap_mixed
        )
        if matched:
            rep_start = auth_start if auth_start is not None else idx
            out.append(text[out_pos:rep_start])
            out.append(_CREDENTIAL_PLACEHOLDER)
            out_pos = tok_end
            cursor = tok_end
        else:
            cursor = end_kw
    if out_pos == 0:
        return text
    out.append(text[out_pos:])
    return "".join(out)


def _redact_raw_credentials(text: str) -> str:
    """Linear-time, ReDoS-safe credential redactor matching AME's RAW_CREDENTIAL_MATCHERS."""
    if not text:
        return text
    out = _redact_pem_private_keys_linear(text)
    out = _redact_jwts_linear(out)
    out = _redact_bearer_linear(out)
    for pattern in _LINEAR_CRED_REGEXES:
        out = pattern.sub(_CREDENTIAL_PLACEHOLDER, out)
    return out


def _utf16_len(text: str) -> int:
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)


def _clamp_utf16(text: str, max_units: int) -> str:
    if not text or _utf16_len(text) <= max_units:
        return text
    pieces = _split_utf16_chunks(text, max_units)
    return pieces[0] if pieces else ""


def _make_doc_id_alias(raw_id: str) -> str:
    return f"{_DOC_ALIAS_PREFIX}{hashlib.sha256(raw_id.encode('utf-8')).hexdigest()[:16]}"


def _redact_item_credentials_ex(
    item: dict[str, Any],
    *,
    alias_map: dict[str, str] | None = None,
    open_pem: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Return (redacted_copy, leaves_unclosed_pem). Aliases credential-like doc IDs & redacts filename."""
    redacted = dict(item)
    still_open_pem = False

    def _alias_if_sensitive(orig_id: str) -> str:
        if _redact_raw_credentials(orig_id) == orig_id:
            return orig_id
        alias = _make_doc_id_alias(orig_id)
        if alias_map is not None:
            alias_map[alias] = orig_id
        return alias

    if isinstance(redacted.get("content"), str):
        raw_c = redacted["content"]
        if open_pem:
            raw_c, still_open_pem = _strip_leading_open_pem(raw_c)
        if not still_open_pem:
            raw_c, new_open = _redact_pem_private_keys_linear_ex(raw_c)
            still_open_pem = new_open
        clean_content = _redact_raw_credentials(raw_c)
        redacted["content"] = clean_content if clean_content.strip() else _CREDENTIAL_PLACEHOLDER
    if isinstance(redacted.get("filename"), str):
        redacted["filename"] = _clamp_utf16(_redact_raw_credentials(redacted["filename"]), 256)
    if isinstance(redacted.get("docId"), str):
        redacted["docId"] = _alias_if_sensitive(redacted["docId"])
    for field in ("summary", "context"):
        if isinstance(redacted.get(field), str):
            redacted[field] = _clamp_utf16(_redact_raw_credentials(redacted[field]), 1_000)
    if isinstance(redacted.get("textContent"), str):
        redacted["textContent"] = _redact_raw_credentials(redacted["textContent"])
    if isinstance(redacted.get("tags"), list):
        new_tags: list[Any] = []
        for t in redacted["tags"]:
            if not isinstance(t, str):
                new_tags.append(t)
            elif t.startswith(_SOURCE_TAG_PREFIX):
                orig_id = t[len(_SOURCE_TAG_PREFIX) :]
                new_tags.append(f"{_SOURCE_TAG_PREFIX}{_alias_if_sensitive(orig_id)}")
            elif t.startswith("media_root:"):
                orig_root = t[len("media_root:") :]
                new_tags.append(f"media_root:{_alias_if_sensitive(orig_root)}")
            else:
                new_tags.append(_clamp_utf16(_redact_raw_credentials(t), 128))
        redacted["tags"] = new_tags
    if isinstance(redacted.get("metadata"), dict):
        new_meta: dict[str, Any] = {}
        for k, v in redacted["metadata"].items():
            if not isinstance(v, str):
                new_meta[k] = v
            elif k in ("docId", "rootAssetId"):
                new_meta[k] = _alias_if_sensitive(v)
            else:
                new_meta[k] = _redact_raw_credentials(v)
        redacted["metadata"] = new_meta
    return redacted, still_open_pem


def _redact_item_credentials(item: dict[str, Any]) -> dict[str, Any]:
    red, _ = _redact_item_credentials_ex(item)
    return red


def _split_redacted_item(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Re-split redacted memory item if placeholder expansion pushed content past 32,000 UTF-16 units."""
    content = item.get("content")
    if not isinstance(content, str) or _utf16_len(content) <= _MAX_CONTENT_UTF16_UNITS:
        return [item]
    pieces = _split_utf16_chunks(content, _MAX_CONTENT_UTF16_UNITS)
    if not pieces:
        pieces = [_CREDENTIAL_PLACEHOLDER]
    out: list[dict[str, Any]] = []
    for sub_i, piece in enumerate(pieces):
        sub_item = dict(item)
        sub_item["content"] = piece
        if len(pieces) > 1:
            meta = dict(item.get("metadata") or {}) if isinstance(item.get("metadata"), dict) else {}
            meta["redactedSubIdx"] = sub_i
            sub_item["metadata"] = meta
        out.append(sub_item)
    return out


def _is_raw_credential_http_error(exc: RuntimeError) -> bool:
    if isinstance(exc, _AmeHttpError):
        return exc.is_raw_credential
    msg = str(exc)
    return "HTTP 400" in msg and ("raw_credential_rejected" in msg or _RAW_CRED_ERR_MARKER in msg)


def _extract_credential_rule_labels(failed: list[dict[str, Any]]) -> list[str]:
    """Emit ONLY exact allowlisted rule-code tokens; never echo arbitrary server error text."""
    rules: list[str] = []
    for entry in failed:
        err = str(entry.get("error") or "")
        lp, rp = err.rfind("("), err.rfind(")")
        raw_label = err[lp + 1 : rp].strip().lower() if 0 <= lp < rp else "raw_credential_rejected"
        label = raw_label if raw_label in _ALLOWED_CREDENTIAL_RULES else "raw_credential_rejected"
        if label not in rules:
            rules.append(label)
    return rules


def _validate_batch_response(res: dict[str, Any], expected_count: int, mind_id: str) -> None:
    if not isinstance(res, dict):
        raise RuntimeError(f"Batch memory ingest for mind {mind_id} returned non-object response")
    raw_rej = res.get("rejectedCount")
    raw_ing = res.get("ingestedCount")
    results = res.get("results")
    if raw_rej is not None and (not isinstance(raw_rej, int) or isinstance(raw_rej, bool)):
        raise RuntimeError(f"Batch memory ingest for mind {mind_id} returned malformed rejectedCount")
    if raw_ing is not None and (not isinstance(raw_ing, int) or isinstance(raw_ing, bool)):
        raise RuntimeError(f"Batch memory ingest for mind {mind_id} returned malformed ingestedCount")
    rejected_cnt = raw_rej or 0
    if isinstance(results, list):
        failed_entries = [r for r in results if isinstance(r, dict) and r.get("ok") is False]
        if rejected_cnt > 0 or failed_entries:
            safe_details = "; ".join(
                f"idx={r.get('index') if isinstance(r.get('index'), int) and not isinstance(r.get('index'), bool) else '?'}: rejected"
                for r in failed_entries[:3]
            )
            suffix = f" ({safe_details})" if safe_details else ""
            raise RuntimeError(
                f"Batch memory ingest for mind {mind_id} rejected {max(rejected_cnt, len(failed_entries))} of {expected_count} item(s){suffix}"
            )
        if len(results) != expected_count:
            raise RuntimeError(
                f"Batch memory ingest for mind {mind_id} returned {len(results)} result(s) for {expected_count} item(s)"
            )
        seen: set[int] = set()
        for entry in results:
            if not isinstance(entry, dict):
                raise RuntimeError(f"Batch memory ingest for mind {mind_id} returned malformed result entry")
            idx = entry.get("index")
            ok_flag = entry.get("ok")
            if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < expected_count) or idx in seen:
                raise RuntimeError(f"Batch memory ingest for mind {mind_id} returned invalid or duplicate result index")
            if ok_flag is not True:
                raise RuntimeError(f"Batch memory ingest for mind {mind_id} returned non-true result ok flag")
            seen.add(idx)
        if raw_ing is not None and raw_ing != expected_count:
            raise RuntimeError(
                f"Batch memory ingest count mismatch for mind {mind_id}: expected {expected_count}"
            )
        return
    if rejected_cnt > 0:
        raise RuntimeError(
            f"Batch memory ingest for mind {mind_id} rejected {rejected_cnt} of {expected_count} item(s)"
        )
    if raw_ing is not None:
        if raw_ing != expected_count:
            raise RuntimeError(
                f"Batch memory ingest count mismatch for mind {mind_id}: expected {expected_count}"
            )
        return
    legacy_ing = res.get("ingested")
    if isinstance(legacy_ing, int) and not isinstance(legacy_ing, bool) and legacy_ing == expected_count:
        return
    legacy_mems = res.get("memories")
    if isinstance(legacy_mems, list) and len(legacy_mems) == expected_count:
        return
    raise RuntimeError(
        f"Batch memory ingest for mind {mind_id} returned incomplete response for {expected_count} item(s)"
    )


def _reconcile_partial_credential_batch(res: dict[str, Any], expected_count: int) -> list[dict[str, Any]] | None:
    """Return validated failed entries ONLY if every index 0..N-1 appears exactly once and counts match."""
    results_list = res.get("results")
    if not isinstance(results_list, list) or len(results_list) != expected_count:
        return None
    seen_indices: set[int] = set()
    ok_count = 0
    failed_entries: list[dict[str, Any]] = []
    for entry in results_list:
        if not isinstance(entry, dict):
            return None
        idx = entry.get("index")
        ok_flag = entry.get("ok")
        if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < expected_count):
            return None
        if idx in seen_indices or not isinstance(ok_flag, bool):
            return None
        seen_indices.add(idx)
        if ok_flag:
            ok_count += 1
        else:
            if _RAW_CRED_ERR_MARKER not in str(entry.get("error") or ""):
                return None
            failed_entries.append(entry)
    if not failed_entries or len(seen_indices) != expected_count:
        return None
    raw_ing = res.get("ingestedCount")
    raw_rej = res.get("rejectedCount")
    if raw_ing is not None and (
        not isinstance(raw_ing, int) or isinstance(raw_ing, bool) or raw_ing != ok_count
    ):
        return None
    if raw_rej is not None and (
        not isinstance(raw_rej, int) or isinstance(raw_rej, bool) or raw_rej != len(failed_entries)
    ):
        return None
    return failed_entries


def _format_document_content(doc: Document) -> str:
    text = _sanitize_utf8(doc.content).strip()
    if text:
        return text
    if not doc.messages:
        return ""
    lines = []
    for msg in doc.messages:
        if not isinstance(msg, dict):
            continue
        role = _sanitize_utf8(msg.get("role") or msg.get("speaker") or "speaker").strip()
        body = _sanitize_utf8(msg.get("content") or msg.get("text") or "").strip()
        if body:
            lines.append(f"{role}: {body}")
    return "\n".join(lines)


_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _resolve_default_retrieve_top_k() -> int:
    raw = os.environ.get("AME_RETRIEVE_DEFAULT_TOP_K", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return min(100, parsed)
        except ValueError:
            pass
    return _DEFAULT_RETRIEVE_TOP_K


def _resolve_default_rag_max_tokens() -> int | None:
    raw = os.environ.get("AME_RETRIEVE_MAX_TOKENS", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed <= 0:
                return None
            return min(200_000, parsed)
        except ValueError:
            pass
    return _DEFAULT_RAG_MAX_TOKENS


def _normalize_ampm_token(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.lower().replace(".", "").strip()
    return cleaned if cleaned in ("am", "pm") else None


def _parse_utc_offset_token(token: str) -> timezone | None:
    t = token.strip()
    low = t.lower()
    if low in ("z", "utc", "gmt"):
        return timezone.utc
    if (low.startswith("utc") or low.startswith("gmt")) and len(t) > 3 and t[3] in "+-":
        t = t[3:]
    if len(t) in (3, 5, 6) and t[0] in "+-":
        sign = 1 if t[0] == "+" else -1
        rest = t[1:]
        if len(rest) == 2:
            if not (rest.isascii() and rest.isdigit()):
                return None
            oh, om = int(rest), 0
        elif ":" in rest:
            parts = rest.split(":")
            if len(parts) != 2 or not (parts[0].isascii() and parts[0].isdigit() and len(parts[0]) == 2 and parts[1].isascii() and parts[1].isdigit() and len(parts[1]) == 2):
                return None
            oh, om = int(parts[0]), int(parts[1])
        else:
            if not (rest.isascii() and rest.isdigit() and len(rest) == 4):
                return None
            oh, om = int(rest[:2]), int(rest[2:])
        total_mins = oh * 60 + om
        if 0 <= oh <= 14 and 0 <= om <= 59 and total_mins <= 14 * 60:
            return timezone(timedelta(minutes=sign * total_mins))
    return None


_CALENDAR_FILLER_TOKENS: frozenset[str] = frozenset({
    "on", "at",
    "mon", "monday", "tue", "tues", "tuesday", "wed", "weds", "wednesday",
    "thu", "thur", "thurs", "thursday", "fri", "friday", "sat", "saturday", "sun", "sunday",
})


def _parse_hhmmss_linear(token: str, ampm: str | None = None) -> tuple[int, int, int, int] | None:
    # Support attached am/pm/a.m./p.m. suffixes like `8:00pm`, `8:00p.m.`, `8pm`, `8p.m.`
    work = token.strip()
    attached_ap: str | None = None
    low_work = work.lower()
    for suf, norm in (("a.m.", "am"), ("p.m.", "pm"), ("a.m", "am"), ("p.m", "pm"), ("am", "am"), ("pm", "pm")):
        if low_work.endswith(suf) and len(work) > len(suf):
            attached_ap = norm
            work = work[: -len(suf)]
            break
    eff_ap = attached_ap or _normalize_ampm_token(ampm)
    if attached_ap and ampm and _normalize_ampm_token(ampm):
        return None  # conflicting duplicate am/pm

    # Parse optional trailing fractional seconds `.250` -> microseconds (1..9 digits)
    us = 0
    if "." in work:
        main_part, frac_part = work.split(".", 1)
        if not (frac_part.isascii() and frac_part.isdigit() and 1 <= len(frac_part) <= 9):
            return None
        us = int(frac_part[:6].ljust(6, "0"))
        work = main_part

    if ":" in work:
        parts = work.split(":")
        if len(parts) not in (2, 3):
            return None
        if not all(p.isascii() and p.isdigit() and 1 <= len(p) <= 2 for p in parts):
            return None
        hh = int(parts[0])
        mm = int(parts[1])
        ss = int(parts[2]) if len(parts) == 3 else 0
    elif eff_ap and work.isascii() and work.isdigit() and 1 <= len(work) <= 2:
        # Compact hour-only 12-hour time such as `8pm` or `8 pm`
        hh, mm, ss = int(work), 0, 0
    else:
        return None

    if eff_ap:
        if hh < 1 or hh > 12:
            return None
        if eff_ap == "am":
            hh = 0 if hh == 12 else hh
        elif eff_ap == "pm":
            hh = 12 if hh == 12 else hh + 12
        else:
            return None
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    return hh, mm, ss, us


def _extract_time_and_tz_from_tokens(
    tokens: list[str], skip_indices: set[int]
) -> tuple[int, int, int, int, timezone] | None:
    """Parse optional time & numeric UTC offset strictly; allow ONLY known filler words (weekdays, 'on', 'at')
    and return None for ANY unknown/unsupported timezone, duplicate timezone, or malformed token."""
    hh, mm, ss, us = 0, 0, 0, 0
    tz_obj: timezone = timezone.utc
    saw_time = False
    saw_tz = False
    i = 0
    n = len(tokens)
    while i < n:
        if i in skip_indices:
            i += 1
            continue
        tok = tokens[i]
        low_tok = tok.lower().rstrip(".")
        if low_tok in _CALENDAR_FILLER_TOKENS:
            i += 1
            continue

        # 1. Numeric UTC offset / Z / UTC / GMT token
        parsed_off = _parse_utc_offset_token(tok)
        if parsed_off is not None:
            if saw_tz:
                return None  # Reject duplicate/conflicting timezone tokens
            tz_obj = parsed_off
            saw_tz = True
            i += 1
            continue

        # 2. Time token (`HH:MM[:SS][.fff][am/pm][+HH:MM]` or compact `8pm` / `8 pm`)
        next_ap = (
            tokens[i + 1]
            if (i + 1 < n and (i + 1) not in skip_indices and _normalize_ampm_token(tokens[i + 1]))
            else None
        )
        is_compact_ampm = bool(
            (next_ap is not None and tok.isascii() and tok.isdigit() and 1 <= len(tok) <= 2)
            or any(
                tok.lower().endswith(s) and tok[: -len(s)].isascii() and tok[: -len(s)].isdigit()
                for s in ("am", "pm", "a.m.", "p.m.", "a.m", "p.m")
            )
        )
        if (":" in tok and not (tok[0] in "+-")) or is_compact_ampm:
            if saw_time:
                return None
            time_part = tok
            inline_tz: timezone | None = None
            if ":" in time_part:
                if time_part.endswith(("Z", "z")):
                    inline_tz = timezone.utc
                    time_part = time_part[:-1]
                else:
                    for sign_pos in range(1, len(time_part)):
                        if time_part[sign_pos] in "+-":
                            parsed_inline = _parse_utc_offset_token(time_part[sign_pos:])
                            if parsed_inline is None:
                                return None
                            inline_tz = parsed_inline
                            time_part = time_part[:sign_pos]
                            break
            parsed_t = _parse_hhmmss_linear(time_part, next_ap)
            if parsed_t is None:
                return None
            hh, mm, ss, us = parsed_t
            saw_time = True
            if inline_tz is not None:
                if saw_tz:
                    return None
                tz_obj = inline_tz
                saw_tz = True
            i += 2 if next_ap is not None else 1
            continue

        # 3. Any unrecognized leftover token (ET, MSK, Asia/Seoul, Europe/Paris, 2530, etc.) MUST fail closed!
        return None
    return hh, mm, ss, us, tz_obj


def _validate_iso_offset_strict(text: str) -> bool:
    """Validate ISO-8601 date-time separator (calendar, week incl. reduced, ordinal) and numeric timezone offset strictly ([-14:00, +14:00])."""
    sep_pos = -1
    if len(text) > 10 and text[4:5] == "-" and text[7:8] == "-":
        # Calendar extended: YYYY-MM-DD<sep>HH...
        if text[10] not in ("T", "t", " "):
            return False
        sep_pos = 10
    elif len(text) > 10 and text[4:6] in ("-W", "-w") and text[8:9] == "-":
        # ISO week extended with day: YYYY-Www-D<sep>HH...
        if text[10] not in ("T", "t", " "):
            return False
        sep_pos = 10
    elif (
        len(text) > 8
        and text[4:6] in ("-W", "-w")
        and text[6:8].isascii()
        and text[6:8].isdigit()
        and text[8:9] != "-"
    ):
        # ISO week extended reduced (no day): YYYY-Www<sep>HH...
        if text[8] not in ("T", "t", " "):
            return False
        sep_pos = 8
    elif (
        len(text) > 8
        and text[:4].isascii()
        and text[:4].isdigit()
        and text[4:5] in ("W", "w")
        and text[5:8].isascii()
        and text[5:8].isdigit()
    ):
        # ISO week basic with day: YYYYWwwD<sep>HH...
        if text[8] not in ("T", "t", " "):
            return False
        sep_pos = 8
    elif (
        len(text) > 7
        and text[:4].isascii()
        and text[:4].isdigit()
        and text[4:5] in ("W", "w")
        and text[5:7].isascii()
        and text[5:7].isdigit()
        and not text[7:8].isdigit()
    ):
        # ISO week basic reduced (no day): YYYYWww<sep>HH...
        if text[7] not in ("T", "t", " "):
            return False
        sep_pos = 7
    elif len(text) > 8 and text[:4].isascii() and text[:4].isdigit() and text[4:5] == "-" and text[5:8].isascii() and text[5:8].isdigit():
        # ISO ordinal extended: YYYY-DDD<sep>HH...
        if text[8] not in ("T", "t", " "):
            return False
        sep_pos = 8
    elif len(text) > 8 and text[:8].isascii() and text[:8].isdigit():
        # Calendar basic: YYYYMMDD<sep>HH...
        if text[8] not in ("T", "t", " "):
            return False
        sep_pos = 8
    else:
        sep_pos = max(text.find("T"), text.find("t"), text.find(" "))
    if sep_pos < 0:
        return True
    tail = text[sep_pos + 1 :]
    for idx, ch in enumerate(tail):
        if ch in "+-":
            off = _parse_utc_offset_token(tail[idx:])
            return off is not None
    return True


def _normalize_iso_timestamp(raw: str | None) -> str | None:
    text = _sanitize_utf8(raw).strip() if raw else ""
    if not text or len(text) > 128:
        return None
    # 1. Fast path: standard ISO-8601 (with strict separator and numeric offset validation)
    if _validate_iso_offset_strict(text):
        try:
            iso_in = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
            dt = datetime.fromisoformat(iso_in)
            if dt.year < 1969 or dt.year > 2101:
                return None
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                off = dt.utcoffset()
                if off is not None and abs(off) > timedelta(hours=14):
                    return None
            dt_utc = dt.astimezone(timezone.utc)
            if 1970 <= dt_utc.year <= 2100:
                return dt_utc.isoformat().replace("+00:00", "Z")
            return None
        except (ValueError, OverflowError):
            pass

    # 2. Linear token-based calendar parser (zero backtracking regex):
    #    Handles `YYYY/MM/DD (Dow) HH:MM[:SS]`, `YYYY/MM/DD`, `H:MM am/pm/p.m. on D Month, YYYY`,
    #    `D Month YYYY`, `Month D, YYYY`, plus numeric UTC offsets; rejects ambiguous/invalid time or tz.
    cleaned_chars = []
    for ch in text:
        if ch in "(),":
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    tokens = "".join(cleaned_chars).split()
    if not tokens:
        return None

    # 2a. Leading YYYY/MM/DD or YYYY-MM-DD token
    first = tokens[0]
    sep = "/" if "/" in first else ("-" if "-" in first else "")
    if sep:
        dparts = first.split(sep)
        if (
            len(dparts) == 3
            and dparts[0].isascii()
            and dparts[0].isdigit()
            and len(dparts[0]) == 4
            and dparts[1].isascii()
            and dparts[1].isdigit()
            and 1 <= len(dparts[1]) <= 2
            and dparts[2].isascii()
            and dparts[2].isdigit()
            and 1 <= len(dparts[2]) <= 2
        ):
            year, month, day = int(dparts[0]), int(dparts[1]), int(dparts[2])
            t_res = _extract_time_and_tz_from_tokens(tokens, {0})
            if t_res is None:
                return None
            hh, mm, ss, us, tz_obj = t_res
            if 1969 <= year <= 2101:
                try:
                    dt = datetime(year, month, day, hh, mm, ss, us, tzinfo=tz_obj)
                    dt_utc = dt.astimezone(timezone.utc)
                    if 1970 <= dt_utc.year <= 2100:
                        return dt_utc.isoformat().replace("+00:00", "Z")
                    return None
                except (ValueError, OverflowError):
                    return None

    # 2b. Named month formats: `... D Month YYYY` or `... Month D YYYY` with optional time & tz
    month_idx = -1
    month_num = 0
    for idx, tok in enumerate(tokens):
        m = _MONTH_MAP.get(tok.lower().rstrip("."))
        if m is not None:
            month_idx = idx
            month_num = m
            break
    if month_idx >= 0:
        day_num: int | None = None
        year_num: int | None = None
        used_indices: set[int] = {month_idx}
        # Check `D Month YYYY`
        if (
            month_idx > 0
            and tokens[month_idx - 1].isascii()
            and tokens[month_idx - 1].isdigit()
            and 1 <= int(tokens[month_idx - 1]) <= 31
            and month_idx + 1 < len(tokens)
            and tokens[month_idx + 1].isascii()
            and tokens[month_idx + 1].isdigit()
            and len(tokens[month_idx + 1]) == 4
        ):
            day_num = int(tokens[month_idx - 1])
            year_num = int(tokens[month_idx + 1])
            used_indices.update({month_idx - 1, month_idx + 1})
        # Check `Month D YYYY`
        elif (
            month_idx + 2 < len(tokens)
            and tokens[month_idx + 1].isascii()
            and tokens[month_idx + 1].isdigit()
            and 1 <= int(tokens[month_idx + 1]) <= 31
            and tokens[month_idx + 2].isascii()
            and tokens[month_idx + 2].isdigit()
            and len(tokens[month_idx + 2]) == 4
        ):
            day_num = int(tokens[month_idx + 1])
            year_num = int(tokens[month_idx + 2])
            used_indices.update({month_idx + 1, month_idx + 2})
        if day_num is not None and year_num is not None and 1969 <= year_num <= 2101:
            t_res = _extract_time_and_tz_from_tokens(tokens, used_indices)
            if t_res is None:
                return None
            hh, mm, ss, us, tz_obj = t_res
            try:
                dt = datetime(year_num, month_num, day_num, hh, mm, ss, us, tzinfo=tz_obj)
                dt_utc = dt.astimezone(timezone.utc)
                if 1970 <= dt_utc.year <= 2100:
                    return dt_utc.isoformat().replace("+00:00", "Z")
                return None
            except (ValueError, OverflowError):
                return None

    return None


def _idem_key(prefix: str, *parts: str) -> str:
    return f"{prefix}-{hashlib.sha256('|'.join(parts).encode('utf-8')).hexdigest()[:32]}"


def _normalize_extraction_labels(labels: list[Any] | None) -> list[dict[str, Any]] | None:
    if labels is None:
        return None
    if not isinstance(labels, (list, tuple)):
        raise ValueError("extraction_labels must be a list or None")
    if len(labels) > 32:
        raise ValueError(f"extraction_labels exceeds max 32 entries (got {len(labels)})")
    out: list[dict[str, Any]] = []
    for raw in labels:
        key = _sanitize_utf8(_read_field(raw, "key")).strip()
        label_type = _sanitize_utf8(_read_field(raw, "type")).strip()
        if not key:
            raise ValueError("extraction_labels entry missing non-empty key")
        if label_type not in ("value", "multi-text"):
            raise ValueError(f"Unsupported extraction label type for key {key!r}: {label_type!r}")
        entry: dict[str, Any] = {"key": key[:64], "type": label_type}
        if isinstance(opt := _read_field(raw, "optional"), bool):
            entry["optional"] = opt
        if isinstance(tag_flag := _read_field(raw, "tag"), bool):
            entry["tag"] = tag_flag
        if isinstance(desc := _read_field(raw, "description"), str) and desc.strip():
            entry["description"] = _sanitize_utf8(desc).strip()[:512]
        raw_vals = _read_field(raw, "values")
        if raw_vals is not None:
            if not isinstance(raw_vals, (list, tuple)):
                raise ValueError(f"extraction_labels[{key!r}].values must be a list")
            if len(raw_vals) > 64:
                raise ValueError(f"extraction_labels[{key!r}].values exceeds max 64 entries")
            vals: list[dict[str, Any]] = []
            for v in raw_vals:
                val_s = _sanitize_utf8(v if isinstance(v, str) else _read_field(v, "value")).strip()[:128]
                if not val_s:
                    continue
                item: dict[str, Any] = {"value": val_s}
                if not isinstance(v, str) and isinstance(vd := _read_field(v, "description"), str) and vd.strip():
                    item["description"] = _sanitize_utf8(vd).strip()[:512]
                vals.append(item)
            if vals:
                entry["values"] = vals
        out.append(entry)
    return out


def _validate_tag_list(raw: Any, field: str, cap: int = 64, *, dedupe: bool = False) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"filters.{field} must be a list of tag strings, got {type(raw).__name__}")
    if len(raw) == 0:
        raise ValueError(f"filters.{field} must not be empty")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"filters.{field} entries must be strings")
        s = _sanitize_utf8(item).strip()
        if not s:
            raise ValueError(f"filters.{field} must not contain blank tags")
        if dedupe:
            if s in seen:
                continue
            seen.add(s)
        cleaned.append(s)
    if len(cleaned) > cap:
        raise ValueError(f"filters.{field} exceeds server limit of {cap} tags (got {len(cleaned)})")
    return cleaned


def _translate_filters(filters: Any) -> tuple[dict[str, Any] | None, int | None]:
    """Strictly validate and translate AMB filters 1:1 into AME `(tagFilters, maxTokens)`."""
    if filters is None:
        return None, None
    if isinstance(filters, dict):
        unknown = sorted(k for k in filters.keys() if k not in _ALLOWED_FILTER_KEYS)
        if unknown:
            raise ValueError(f"Unsupported filter key(s): {', '.join(unknown)}")
    tf: dict[str, Any] = {}
    if (raw_all := _read_field(filters, "all")) is not None:
        tf["all"] = _validate_tag_list(raw_all, "all", 64)
    if (raw_none := _read_field(filters, "none")) is not None:
        tf["none"] = _validate_tag_list(raw_none, "none", 64)

    if (raw_any := _read_field(filters, "any")) is not None:
        if not isinstance(raw_any, (list, tuple)):
            raise ValueError("filters.any must be a list")
        if len(raw_any) > 0:
            groups: list[list[str]] = []
            if all(isinstance(x, str) for x in raw_any):
                groups.append(_validate_tag_list(raw_any, "any", 64))
            else:
                if len(raw_any) > 16:
                    raise ValueError(f"filters.any exceeds server limit of 16 groups (got {len(raw_any)})")
                for idx, grp in enumerate(raw_any):
                    if isinstance(grp, str):
                        s = _sanitize_utf8(grp).strip()
                        if not s:
                            raise ValueError(f"filters.any[{idx}] must not be blank")
                        groups.append([s])
                    else:
                        groups.append(_validate_tag_list(grp, f"any[{idx}]", 64))
            if groups:
                tf["any"] = groups

    if (raw_narrow := _read_field(filters, "narrow_any", "narrowAny")) is not None:
        if not isinstance(raw_narrow, (list, tuple)) or len(raw_narrow) == 0:
            raise ValueError("filters.narrow_any must be a non-empty list")
        if len(raw_narrow) > 16:
            raise ValueError(f"filters.narrow_any exceeds server limit of 16 clauses (got {len(raw_narrow)})")
        clauses: list[dict[str, Any]] = []
        total_narrow_tags = 0
        total_fuzzy_tags = 0
        for idx, clause in enumerate(raw_narrow):
            if isinstance(clause, str):
                s = _sanitize_utf8(clause).strip()
                if not s:
                    raise ValueError(f"filters.narrow_any[{idx}] must not be blank")
                clauses.append({"tags": [s], "resolve": "fuzzy"})
                total_narrow_tags += 1
                total_fuzzy_tags += 1
            elif isinstance(clause, (list, tuple)):
                if len(clause) == 0:
                    continue
                tags_list = _validate_tag_list(clause, f"narrow_any[{idx}]", _NARROW_ANY_FUZZY_TAG_CAP, dedupe=True)
                clauses.append({"tags": tags_list, "resolve": "fuzzy"})
                total_narrow_tags += len(tags_list)
                total_fuzzy_tags += len(tags_list)
            else:
                if isinstance(clause, dict):
                    bad_clause_keys = sorted(k for k in clause.keys() if k not in ("tags", "resolve"))
                    if bad_clause_keys:
                        raise ValueError(f"Unsupported narrow_any[{idx}] key(s): {', '.join(bad_clause_keys)}")
                c_raw = _read_field(clause, "tags")
                if c_raw is None:
                    raise ValueError(f"filters.narrow_any[{idx}] missing tags")
                res_raw = _read_field(clause, "resolve")
                res: str | None = None
                if res_raw is not None:
                    res = _sanitize_utf8(res_raw).strip().lower()
                    if res not in ("exact", "fuzzy"):
                        raise ValueError(f"Invalid narrow_any resolve mode: {res_raw!r}")
                if isinstance(c_raw, (list, tuple)) and len(c_raw) == 0:
                    continue
                # Match server memory-inverted-index default: omitted resolve executes as "exact".
                eff_mode = res or "exact"
                cap = _NARROW_ANY_EXACT_TAG_CAP if eff_mode == "exact" else _NARROW_ANY_FUZZY_TAG_CAP
                tags_list = _validate_tag_list(c_raw, f"narrow_any[{idx}].tags", cap, dedupe=True)
                obj: dict[str, Any] = {"tags": tags_list}
                if res is not None:
                    obj["resolve"] = res
                clauses.append(obj)
                total_narrow_tags += len(tags_list)
                if eff_mode == "fuzzy":
                    total_fuzzy_tags += len(tags_list)
        # Never fail-open an all-empty narrowing filter into an unfiltered search!
        if not clauses:
            raise ValueError("filters.narrow_any must contain at least one non-empty tag clause")
        if total_narrow_tags > _NARROW_ANY_TOTAL_TAG_CAP:
            raise ValueError(
                f"filters.narrow_any exceeds server limit of {_NARROW_ANY_TOTAL_TAG_CAP} total tags (got {total_narrow_tags})"
            )
        if total_fuzzy_tags > _NARROW_ANY_TOTAL_FUZZY_CAP:
            raise ValueError(
                f"filters.narrow_any exceeds server limit of {_NARROW_ANY_TOTAL_FUZZY_CAP} total fuzzy tags (got {total_fuzzy_tags})"
            )
        tf["narrowAny"] = clauses

    max_tokens: int | None = None
    if (raw_max := _read_field(filters, "max_tokens", "maxTokens")) is not None:
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 1 or raw_max > 200_000:
            raise ValueError(f"filters.max_tokens must be an integer in 1..200000, got {raw_max!r}")
        max_tokens = raw_max

    # Never fail-open a standalone empty `any: []` filter when no other filter clause is present.
    if _read_field(filters, "any") is not None and not tf and max_tokens is None:
        raise ValueError("filters.any must not be empty when no other filter clause is set")

    return (tf or None), max_tokens


def _guess_server_media_mime(path: Path, filename: str) -> str | None:
    """Return an AME-supported media MIME type deterministically across OS/Python versions."""
    candidates: list[str] = []
    if filename:
        candidates.append(filename)
    if path.name and path.name not in candidates:
        candidates.append(path.name)
    for name in candidates:
        suffix = Path(name).suffix.lower()
        if not suffix:
            continue
        if suffix in _NON_MEDIA_CODE_SUFFIXES:
            return None
        if suffix in _EXT_TO_SERVER_MEDIA_MIME:
            return _EXT_TO_SERVER_MEDIA_MIME[suffix]
        guessed, _ = mimetypes.guess_type(name)
        mime = _MIME_ALIASES.get(guessed.lower(), guessed.lower()) if guessed else ""
        if mime in _SERVER_MEDIA_MIMES:
            return mime
    return None


def _project_safe_retrieval_stack(raw: Any) -> dict[str, Any] | None:
    """Project server retrievalStack onto allow-listed scalar/boolean keys before logging."""
    if not isinstance(raw, dict):
        return None
    fc_raw = raw.get("failClosed")
    fc = (
        {k: bool(fc_raw.get(k)) for k in ("semanticRag", "embedding", "rerank", "visual")}
        if isinstance(fc_raw, dict)
        else {}
    )
    return {
        "profile": str(raw.get("profile") or "")[:32] or None,
        "embeddingProvider": str(raw.get("embeddingProvider") or "none")[:32],
        "embeddingModel": str(raw["embeddingModel"])[:80] if isinstance(raw.get("embeddingModel"), str) else None,
        "rerankProvider": str(raw.get("rerankProvider") or "none")[:32],
        "rerankModel": str(raw["rerankModel"])[:80] if isinstance(raw.get("rerankModel"), str) else None,
        "visualSidecarConfigured": bool(raw.get("visualSidecarConfigured")),
        "failClosed": fc,
    }


class AmeMemoryProvider(MemoryProvider):
    """Unified single public MIT thin HTTP adapter for Artificial Mind Engine (AME)."""

    name = "ame"
    description = (
        "Artificial Mind Engine (AME) cognitive memory kernel via HTTP API "
        "(generic protocol pass-through, Ed25519 D3 erasure)."
    )
    kind = "local"
    provider = "ame"
    variant = "http"
    link = "https://artificialmind.me"
    logo = None
    concurrency = 4
    supports_filters = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        domain: str = "personal_agent",
        language: str = "en",
        timeout_s: float = 60.0,
        flush_timeout_s: float = 300.0,
        run_id: str | None = None,
        rerank: bool | None = None,
        include_visual: bool | None = None,
        allowed_media_roots: list[str | Path] | None = None,
        answer_llm: Any | None = None,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.25,
    ) -> None:
        self._explicit_base_url = base_url
        self._explicit_api_key = api_key
        self._explicit_rerank = rerank
        self._explicit_include_visual = include_visual
        self._explicit_answer_llm = answer_llm
        self._explicit_media_roots: list[Path] | None = (
            [Path(r).resolve() for r in allowed_media_roots] if allowed_media_roots is not None else None
        )
        self._store_dir_root: Path | None = None
        self.base_url = ""
        self._api_key = ""
        self.domain = domain
        self.language = language
        self.timeout_s = float(timeout_s)
        env_flush_timeout = os.environ.get("AME_FLUSH_TIMEOUT_S", "").strip()
        resolved_flush_timeout = float(flush_timeout_s)
        if env_flush_timeout:
            try:
                parsed_ft = float(env_flush_timeout)
                if parsed_ft > 0:
                    resolved_flush_timeout = parsed_ft
            except ValueError:
                pass
        self.flush_timeout_s = max(self.timeout_s, resolved_flush_timeout)
        env_flush_every = os.environ.get("AME_FLUSH_EVERY_BATCHES", "").strip()
        resolved_flush_every = _FLUSH_EVERY_BATCHES
        if env_flush_every:
            try:
                parsed_fe = int(env_flush_every)
                if parsed_fe > 0:
                    resolved_flush_every = parsed_fe
            except ValueError:
                pass
        self._flush_every_batches = resolved_flush_every
        self.run_id = (run_id or f"amb_{uuid.uuid4().hex[:12]}").strip()
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay_s = max(0.01, float(retry_base_delay_s))
        self._minds_by_user: dict[str, str] = {}
        self._shared_mind_id: str | None = None
        self._shared_vocab_df: dict[str, int] = {}
        self._shared_vocab_canonical: dict[str, str] = {}
        self._shared_vocab_doc_terms: dict[str, set[str]] = {}
        self._shared_vocab_memberships: int = 0
        self._shared_doc_count: int = 0
        self._bridge_checked_user_docs: dict[tuple[str, str], bool] = {}
        self._doc_id_aliases_by_mind: dict[str, dict[str, str]] = {}
        self._orig_to_alias_by_mind: dict[str, dict[str, str]] = {}
        self._created_mind_ids: list[str] = []
        self._extraction_labels: list[dict[str, Any]] | None = None
        self._labels_set_explicitly = False
        self._schema_synced_minds: set[str] = set()
        self._rerank_enabled = False
        self._include_visual = False
        self._server_version: str | None = None
        self._retrieval_stack: dict[str, Any] | None = None
        self._initialized = False

    def _resolve_config(self) -> None:
        url = (
            self._explicit_base_url
            if self._explicit_base_url is not None
            else os.environ.get("AME_BASE_URL", "http://127.0.0.1:8090")
        ).strip()
        key = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else os.environ.get("AME_API_KEY", "")
        ).strip()
        if not url:
            raise ValueError("AME_BASE_URL must not be empty")
        if not key:
            raise ValueError("AME_API_KEY environment variable (or api_key arg) is required")
        self.base_url, self._api_key = url.rstrip("/"), key

    def _allowed_media_roots(self) -> list[Path]:
        roots: list[Path] = []
        if self._explicit_media_roots is not None:
            roots.extend(self._explicit_media_roots)
        env_roots = os.environ.get("AME_ALLOWED_MEDIA_ROOTS", "").strip()
        if env_roots:
            for part in env_roots.split(os.pathsep):
                if p := part.strip():
                    roots.append(Path(p).resolve())
        if self._store_dir_root is not None:
            roots.append(self._store_dir_root)
        return roots

    def _safe_relative_path(self, raw_path: str) -> str:
        """Never leak host usernames/absolute paths to remote AME endpoints."""
        try:
            resolved = Path(raw_path).resolve()
            for root in self._allowed_media_roots():
                if resolved.is_relative_to(root):
                    return resolved.relative_to(root).as_posix()[:512]
        except OSError:
            pass
        return Path(raw_path).name[:256]

    def _open_contained_file_fd(self, raw_path: str) -> tuple[Path, int]:
        """Open a regular file strictly inside an authorized root without following symlinks at any component."""
        roots = self._allowed_media_roots()
        if not roots:
            raise ValueError(
                "Refusing to read local media path without an authorized media root (call prepare() or set AME_ALLOWED_MEDIA_ROOTS)"
            )
        resolved = Path(raw_path).resolve(strict=True)
        matched_root = next((r for r in roots if resolved.is_relative_to(r)), None)
        if matched_root is None:
            raise ValueError(f"Refusing to read media path outside authorized root(s): {raw_path}")

        rel_parts = resolved.relative_to(matched_root).parts
        if not rel_parts:
            raise ValueError(f"Media path is not a regular file: {raw_path}")

        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        # POSIX: traverse component-by-component via dir_fd + O_NOFOLLOW (race-free against root/parent dir swaps).
        if hasattr(os, "O_DIRECTORY") and os.open in getattr(os, "supports_dir_fd", set()):
            dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
            cur_dir_fd = os.open(str(matched_root), dir_flags)
            try:
                if not os.path.samestat(os.fstat(cur_dir_fd), os.stat(matched_root)):
                    raise ValueError(f"Authorized media root changed during open verification: {raw_path}")
                for part in rel_parts[:-1]:
                    next_fd = os.open(part, dir_flags, dir_fd=cur_dir_fd)
                    os.close(cur_dir_fd)
                    cur_dir_fd = next_fd
                file_fd = os.open(rel_parts[-1], open_flags, dir_fd=cur_dir_fd)
            finally:
                os.close(cur_dir_fd)
            return resolved, file_fd

        # Windows fallback (dir_fd unavailable): reject any symlink along the relative path + O_NOFOLLOW + samestat.
        cur = matched_root
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink in media path: {raw_path}")
        file_fd = os.open(str(cur), open_flags)
        try:
            fd_stat = os.fstat(file_fd)
            recheck = Path(raw_path).resolve(strict=True)
            if not recheck.is_relative_to(matched_root) or not os.path.samestat(fd_stat, os.stat(recheck)):
                raise ValueError(f"Media path changed during open verification: {raw_path}")
        except BaseException:
            os.close(file_fd)
            raise
        return resolved, file_fd

    def _copy_contained_video_to_private_temp(self, raw_path: str, mime: str) -> tuple[Path, str, str]:
        """Verify root containment via race-free fd traversal, validate container magic bytes, and copy
        bounded bytes from the verified fd into a private temp file (eliminates TOCTOU & format smuggling)."""
        if mime in ("video/mp4", "video/quicktime"):
            demuxer = "mov"
            format_whitelist = "mov,mp4,m4a,3gp,3g2,mj2"
        elif mime in ("video/webm", "video/x-matroska"):
            demuxer = "matroska"
            format_whitelist = "matroska,webm"
        else:
            raise ValueError(f"Unsupported binary-only video MIME type: {mime}")

        resolved, fd = self._open_contained_file_fd(raw_path)
        tmp_path = ""
        try:
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                raise ValueError(f"Media path is not a regular file: {raw_path}")
            if fd_stat.st_size <= 0:
                raise ValueError(f"Media file is empty: {raw_path}")
            if fd_stat.st_size > _MAX_VIDEO_FILE_BYTES:
                raise ValueError(f"Media file exceeds {_MAX_VIDEO_FILE_BYTES} byte limit: {raw_path}")

            with os.fdopen(fd, "rb", closefd=True) as src_fh:
                fd = -1
                header = src_fh.read(16)
                if len(header) < 8:
                    raise ValueError(f"Video file header truncated: {raw_path}")
                if demuxer == "mov":
                    box_type = header[4:8]
                    if box_type not in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
                        raise ValueError(f"Video file signature does not match {mime}: {raw_path}")
                else:
                    if not header.startswith(b"\x1a\x45\xdf\xa3"):
                        raise ValueError(f"Video file signature does not match {mime}: {raw_path}")

                with tempfile.NamedTemporaryFile(prefix="ame_vid_", suffix=".bin", delete=False) as dst_fh:
                    tmp_path = dst_fh.name
                    dst_fh.write(header)
                    total = len(header)
                    while True:
                        buf = src_fh.read(1024 * 1024)
                        if not buf:
                            break
                        total += len(buf)
                        if total > _MAX_VIDEO_FILE_BYTES:
                            raise ValueError(f"Media file exceeds {_MAX_VIDEO_FILE_BYTES} byte limit: {raw_path}")
                        dst_fh.write(buf)
        except BaseException:
            if fd >= 0:
                os.close(fd)
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise
        return resolved, tmp_path, format_whitelist

    @staticmethod
    def _run_ffmpeg_bounded(
        cmd: list[str],
        *,
        max_stdout: int,
        max_stderr: int = 4096,
        timeout_s: float = 15.0,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> tuple[int, bytes, bytes, bool]:
        """Run subprocess with strictly bounded stdout/stderr pipe reads so oversized output can never exhaust RAM."""
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            env=env,
            cwd=cwd,
        )
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        exceeded = {"stdout": False}

        def _drain(pipe: Any, sink: list[bytes], cap: int, flag_key: str | None) -> None:
            total = 0
            try:
                while True:
                    chunk = pipe.read(65536)
                    if not chunk:
                        break
                    if total < cap:
                        take = chunk[: cap - total]
                        sink.append(take)
                    total += len(chunk)
                    if flag_key and total > cap:
                        exceeded[flag_key] = True
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        break
            finally:
                try:
                    pipe.close()
                except OSError:
                    pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks, max_stdout + 1, "stdout"), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks, max_stderr, None), daemon=True)
        t_out.start()
        t_err.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait(timeout=5)
        finally:
            t_out.join(timeout=2)
            t_err.join(timeout=2)
        return (
            proc.returncode if proc.returncode is not None else -1,
            b"".join(out_chunks),
            b"".join(err_chunks),
            timed_out or exceeded["stdout"],
        )

    def _extract_video_keyframe_jpeg(self, raw_path: str, mime: str) -> tuple[Path, bytes]:
        """Extract a single raster JPEG keyframe from a contained, magic-verified video/* file via ffmpeg."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise ValueError(
                f"ffmpeg is required to extract visual keyframes from binary-only video/* documents ({raw_path})"
            )
        resolved, tmp_path, format_whitelist = self._copy_contained_video_to_private_temp(raw_path, mime)
        demuxer = "mov" if mime in ("video/mp4", "video/quicktime") else "matroska"
        jpeg = b""
        last_err = ""
        try:
            for seek in ("00:00:01", "0"):
                rc, stdout_bytes, stderr_bytes, aborted = self._run_ffmpeg_bounded(
                    [
                        ffmpeg_bin,
                        "-nostdin",
                        "-v",
                        "error",
                        "-protocol_whitelist",
                        "file",
                        "-format_whitelist",
                        format_whitelist,
                        "-f",
                        demuxer,
                        "-ss",
                        seek,
                        "-i",
                        tmp_path,
                        "-frames:v",
                        "1",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "mjpeg",
                        "-q:v",
                        "4",
                        "pipe:1",
                    ],
                    max_stdout=_MAX_MEDIA_FILE_BYTES,
                    timeout_s=15.0,
                )
                if len(stdout_bytes) > _MAX_MEDIA_FILE_BYTES:
                    raise ValueError(f"Extracted video keyframe exceeds 10 MiB server limit: {raw_path}")
                if not aborted and rc == 0 and stdout_bytes:
                    jpeg = stdout_bytes
                    break
                if aborted:
                    last_err = f"timeout/limit at -ss {seek}"
                elif stderr_bytes:
                    last_err = stderr_bytes.decode("utf-8", errors="replace").strip()[:200]
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if len(jpeg) <= 3 or jpeg[:3] != b"\xff\xd8\xff":
            detail = f" ({last_err})" if last_err else ""
            raise ValueError(f"Failed to extract valid JPEG keyframe from video file: {raw_path}{detail}")
        if len(jpeg) > _MAX_MEDIA_FILE_BYTES:
            raise ValueError(f"Extracted video keyframe exceeds 10 MiB server limit: {raw_path}")
        return resolved, jpeg

    def _read_contained_media_bytes(self, raw_path: str) -> tuple[Path, bytes]:
        """Enforce root containment via O_NOFOLLOW/same-inode verification and bounded single-handle read."""
        roots = self._allowed_media_roots()
        if not roots:
            raise ValueError(
                "Refusing to read local media path without an authorized media root (call prepare() or set AME_ALLOWED_MEDIA_ROOTS)"
            )
        resolved = Path(raw_path).resolve(strict=True)
        matched_root = next((r for r in roots if resolved.is_relative_to(r)), None)
        if matched_root is None:
            raise ValueError(f"Refusing to read media path outside authorized root(s): {raw_path}")

        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        fd = os.open(str(resolved), open_flags)
        try:
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                raise ValueError(f"Media path is not a regular file: {raw_path}")
            recheck_resolved = Path(raw_path).resolve(strict=True)
            if not recheck_resolved.is_relative_to(matched_root) or not os.path.samestat(fd_stat, os.stat(recheck_resolved)):
                raise ValueError(f"Media path changed during open verification: {raw_path}")
            with os.fdopen(fd, "rb", closefd=True) as fh:
                fd = -1
                data = fh.read(_MAX_MEDIA_FILE_BYTES + 1)
        finally:
            if fd >= 0:
                os.close(fd)
        if len(data) == 0:
            raise ValueError(f"Media file is empty: {raw_path}")
        if len(data) > _MAX_MEDIA_FILE_BYTES:
            raise ValueError(f"Media file exceeds 10 MiB server limit: {raw_path}")
        return resolved, data

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        send_auth: bool = True,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {"Accept": "application/json"}
        if send_auth and self._api_key:
            headers["X-AME-API-Key"] = self._api_key
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key[:255]
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        if data is not None:
            headers["Content-Type"] = "application/json"

        upper = method.upper()
        req_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method=upper)
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                finally:
                    exc.close()
                is_fail_closed = exc.code == 503 and any(m in err_body for m in _FAIL_CLOSED_MARKERS)
                if not is_fail_closed and exc.code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    delay = self.retry_base_delay_s * (2**attempt)
                    if retry_after:
                        try:
                            delay = max(delay, min(5.0, float(retry_after)))
                        except ValueError:
                            pass
                    time.sleep(delay)
                    continue
                is_raw_cred = exc.code == 400 and ("raw_credential_rejected" in err_body or _RAW_CRED_ERR_MARKER in err_body)
                if is_fail_closed:
                    safe_code = next(m for m in _FAIL_CLOSED_MARKERS if m in err_body)
                elif is_raw_cred:
                    safe_code = "raw_credential_rejected"
                else:
                    safe_code = f"http_{exc.code}"
                raise _AmeHttpError(
                    f"AME API {upper} {path} failed with HTTP {exc.code}: {safe_code}",
                    status_code=exc.code,
                    is_fail_closed=is_fail_closed,
                    is_raw_credential=is_raw_cred,
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < self.max_retries:
                    time.sleep(self.retry_base_delay_s * (2**attempt))
                    continue
                raise RuntimeError(f"AME API {upper} {path} transport error: {exc}") from exc
        raise RuntimeError(f"AME API {upper} {path} exhausted retries")

    def initialize(self) -> None:
        self._resolve_config()
        health = self._request("GET", "/v1/health", send_auth=False)
        status = str(health.get("status") or "").lower()
        if not (health.get("ok") is True or (health.get("ok") is None and status in ("ok", "healthy", "ready"))):
            raise RuntimeError(f"AME gateway health check failed: {health}")

        self._server_version = str(health["version"])[:32] if health.get("version") else None
        stack = _project_safe_retrieval_stack(health.get("retrievalStack"))
        self._retrieval_stack = stack
        fc = stack["failClosed"] if stack else {}

        env_rerank, env_visual = _parse_bool_env("AME_RERANK"), _parse_bool_env("AME_INCLUDE_VISUAL")
        self._rerank_enabled = (
            bool(self._explicit_rerank)
            if self._explicit_rerank is not None
            else env_rerank
            if env_rerank is not None
            else bool(stack and (stack["rerankProvider"] != "none" or fc.get("rerank") is True))
        )
        self._include_visual = (
            bool(self._explicit_include_visual)
            if self._explicit_include_visual is not None
            else env_visual
            if env_visual is not None
            else bool(stack and (stack["visualSidecarConfigured"] is True or fc.get("visual") is True))
        )
        _LOG.info("AME initialized version=%s retrievalStack=%s", self._server_version, stack)
        self._initialized = True

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    def _sync_extraction_labels(self, mind_id: str) -> None:
        if not self._labels_set_explicitly or mind_id in self._schema_synced_minds:
            return
        enc = urllib.parse.quote(mind_id, safe="")
        self._request("PATCH", f"/v1/minds/{enc}/config", body={"extractionLabels": self._extraction_labels})
        self._schema_synced_minds.add(mind_id)

    def set_extraction_labels(self, labels: list[Any] | None) -> None:
        self._extraction_labels = _normalize_extraction_labels(labels)
        self._labels_set_explicitly = True
        self._schema_synced_minds.clear()
        if self._initialized:
            for mind_id in self._created_mind_ids:
                self._sync_extraction_labels(mind_id)

    def _get_or_create_mind(self, user_id: str | None) -> str:
        validated = _validate_user_id(user_id)
        if validated is None:
            return self._get_or_create_shared_mind()
        key = validated
        if existing := self._minds_by_user.get(key):
            self._sync_extraction_labels(existing)
            return existing
        payload = {
            "domain": self.domain,
            "persona": {"name": f"amb-{key.strip()[:48] or 'user'}", "role": "memory_benchmark_assistant", "language": self.language},
        }
        res = self._request("POST", "/v1/minds", body=payload, idempotency_key=_idem_key("amb-mind", self.base_url, self.run_id, key))
        mind_id = str(res.get("mindId") or res.get("id") or "")
        if not mind_id:
            raise RuntimeError(f"POST /v1/minds response missing mindId: {res}")
        self._minds_by_user[key] = mind_id
        if mind_id not in self._created_mind_ids:
            self._created_mind_ids.append(mind_id)
        self._sync_extraction_labels(mind_id)
        return mind_id

    def _get_or_create_shared_mind(self) -> str:
        """Create/reuse the dedicated shared-corpus mind for docs with user_id=None (never collides with user minds)."""
        if self._shared_mind_id:
            self._sync_extraction_labels(self._shared_mind_id)
            return self._shared_mind_id
        payload = {
            "domain": self.domain,
            "persona": {"name": "amb-shared-corpus", "role": "memory_benchmark_assistant", "language": self.language},
        }
        res = self._request(
            "POST",
            "/v1/minds",
            body=payload,
            idempotency_key=_idem_key("amb-shared-mind", self.base_url, self.run_id),
        )
        mind_id = str(res.get("mindId") or res.get("id") or "")
        if not mind_id:
            raise RuntimeError(f"POST /v1/minds response missing mindId: {res}")
        self._shared_mind_id = mind_id
        if mind_id not in self._created_mind_ids:
            self._created_mind_ids.append(mind_id)
        self._sync_extraction_labels(mind_id)
        return mind_id

    def _extract_pdf_pages(self, raw_path: str, *, requested_page: int | None = None) -> tuple[Path, list[tuple[int, str]]]:
        """Extract text from a contained, magic-verified binary-only PDF inside a bounded subprocess.

        When `requested_page` is set, it is treated as 1-based (page >= 1).
        """
        req_page = 0
        if requested_page is not None:
            if isinstance(requested_page, bool) or not isinstance(requested_page, int) or requested_page < 1:
                raise ValueError(f"PDF doc.page must be a 1-based integer >= 1, got {requested_page!r}")
            req_page = requested_page

        resolved, fd = self._open_contained_file_fd(raw_path)
        tmp_path = ""
        try:
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                raise ValueError(f"Media path is not a regular file: {raw_path}")
            if fd_stat.st_size <= 0:
                raise ValueError(f"PDF file is empty: {raw_path}")
            if fd_stat.st_size > _MAX_PDF_FILE_BYTES:
                raise ValueError(f"PDF file exceeds {_MAX_PDF_FILE_BYTES} byte limit: {raw_path}")
            with os.fdopen(fd, "rb", closefd=True) as src_fh:
                fd = -1
                header = src_fh.read(5)
                if not header.startswith(b"%PDF-"):
                    raise ValueError(f"File signature does not match application/pdf: {raw_path}")
                with tempfile.NamedTemporaryFile(prefix="ame_pdf_", suffix=".pdf", delete=False) as dst_fh:
                    tmp_path = dst_fh.name
                    dst_fh.write(header)
                    total = len(header)
                    while True:
                        buf = src_fh.read(1024 * 1024)
                        if not buf:
                            break
                        total += len(buf)
                        if total > _MAX_PDF_FILE_BYTES:
                            raise ValueError(f"PDF file exceeds {_MAX_PDF_FILE_BYTES} byte limit: {raw_path}")
                        dst_fh.write(buf)
            worker_env = {
                k: os.environ[k]
                for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "VIRTUAL_ENV", "PYTHONUSERBASE")
                if k in os.environ
            }
            worker_env["PYTHONIOENCODING"] = "utf-8"
            rc, stdout_bytes, stderr_bytes, aborted = self._run_ffmpeg_bounded(
                [sys.executable, "-c", _PDF_EXTRACT_WORKER_CODE, tmp_path, str(_MAX_PDF_PAGES), str(req_page), str(_MAX_PDF_EXTRACTED_BYTES)],
                max_stdout=_MAX_PDF_EXTRACTED_BYTES,
                timeout_s=_PDF_EXTRACT_TIMEOUT_S,
                env=worker_env,
                cwd=tempfile.gettempdir(),
            )
        finally:
            if fd >= 0:
                os.close(fd)
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        if aborted:
            raise ValueError(f"Binary-only PDF extraction exceeded timeout or output limit: {resolved.name}")
        if rc != 0:
            err_lines = stderr_bytes.decode("utf-8", errors="replace").strip().splitlines()
            last_err = err_lines[-1] if err_lines else ""
            if last_err == "no_pdf_backend":
                raise ValueError(
                    f"Binary-only PDF document requires optional 'pypdf' or 'pymupdf' to extract text: {resolved.name}"
                )
            if last_err == "output_limit_exceeded":
                raise ValueError(f"Binary-only PDF extraction exceeded output limit: {resolved.name}")
            if last_err.startswith("too_many_pages:") or last_err.startswith("page_out_of_range:"):
                raise ValueError(f"Binary-only PDF invalid page range: {resolved.name}")
            raise ValueError(f"Failed to parse binary-only PDF document: {resolved.name} (exit_{rc})")

        try:
            payload = json.loads(stdout_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid PDF extractor output for {resolved.name}: {type(exc).__name__}") from exc

        raw_pages = payload.get("pages") if isinstance(payload, dict) else None
        if not isinstance(raw_pages, list):
            raise ValueError(f"Invalid PDF extractor payload for {raw_path}")
        skipped_empty = int(payload.get("skipped_empty") or 0)
        if skipped_empty > 0:
            _LOG.info("AME PDF extraction skipped %d blank/no-text page(s) in %s", skipped_empty, resolved.name)
        pages = [(int(p[0]), _sanitize_utf8(p[1]).strip()) for p in raw_pages if isinstance(p, list) and len(p) == 2 and _sanitize_utf8(p[1]).strip()]
        return resolved, pages

    def prepare(self, store_dir: Path, unit_ids: set[str] | None = None, reset: bool = True) -> None:
        self._store_dir_root = Path(store_dir).resolve()
        self._ensure_initialized()
        if reset:
            self.cleanup()
        for uid in sorted(unit_ids or ()):
            validated = _validate_user_id(uid)
            if validated is not None:
                self._get_or_create_mind(validated)

    def _register_mind_aliases(self, mind_id: str, new_aliases: dict[str, str]) -> None:
        if not new_aliases:
            return
        a2o = self._doc_id_aliases_by_mind.setdefault(mind_id, {})
        o2a = self._orig_to_alias_by_mind.setdefault(mind_id, {})
        for alias, orig in new_aliases.items():
            a2o[alias] = orig
            o2a[orig] = alias

    def _translate_filter_tags_for_mind(self, mind_id: str, tag_filters: dict[str, Any] | None) -> dict[str, Any] | None:
        if not tag_filters:
            return tag_filters
        o2a = self._orig_to_alias_by_mind.get(mind_id)
        if not o2a:
            return tag_filters

        def _map_tag(tag: str) -> str:
            for prefix in (_SOURCE_TAG_PREFIX, "media_root:"):
                if tag.startswith(prefix):
                    orig = tag[len(prefix) :]
                    if orig in o2a:
                        return f"{prefix}{o2a[orig]}"
            return tag

        translated: dict[str, Any] = {}
        for key, val in tag_filters.items():
            if key in ("all", "none") and isinstance(val, list):
                translated[key] = [_map_tag(t) if isinstance(t, str) else t for t in val]
            elif key == "any" and isinstance(val, list):
                translated[key] = [
                    [_map_tag(t) if isinstance(t, str) else t for t in grp] if isinstance(grp, list) else grp
                    for grp in val
                ]
            elif key == "narrowAny" and isinstance(val, list):
                clauses = []
                for clause in val:
                    if isinstance(clause, dict) and isinstance(clause.get("tags"), list) and clause.get("resolve", "exact") == "exact":
                        c_copy = dict(clause)
                        c_copy["tags"] = [_map_tag(t) if isinstance(t, str) else t for t in clause["tags"]]
                        clauses.append(c_copy)
                    else:
                        clauses.append(clause)
                translated[key] = clauses
            else:
                translated[key] = val
        return translated

    def _ingest_media(
        self,
        mind_id: str,
        doc: Document,
        mime: str,
        tags: list[str],
        iso_ts: str | None,
        *,
        is_shared: bool = False,
    ) -> tuple[str | None, list[str]]:
        full_text = _redact_pem_private_keys_linear(_format_document_content(doc))
        if mime.startswith("video/") and not full_text:
            resolved, raw_bytes = self._extract_video_keyframe_jpeg(str(doc.path), mime)
            upload_mime = "image/jpeg"
        else:
            resolved, raw_bytes = self._read_contained_media_bytes(str(doc.path))
            upload_mime = mime
        filename = (_sanitize_utf8(doc.filename or resolved.name).strip() or resolved.name)[:256]
        text_chunks = _split_utf16_chunks(full_text) if full_text else []
        payload: dict[str, Any] = {
            "docId": _sanitize_utf8(doc.id).strip()[:128],
            "filename": filename,
            "mimeType": upload_mime,
            "mediaBase64": base64.b64encode(raw_bytes).decode("ascii"),
            "tags": tags,
        }
        if text_chunks:
            payload["textContent"] = text_chunks[0]
        if doc.page is not None:
            payload["page"] = max(0, int(doc.page))
        if doc.context:
            payload["context"] = _clamp_utf16(_sanitize_utf8(doc.context).strip(), 1_000)
        if iso_ts:
            payload["eventTimestampIso"] = iso_ts
        content_hash = hashlib.sha256(raw_bytes + (text_chunks[0] if text_chunks else "").encode("utf-8")).hexdigest()[:16]
        page_key = "" if doc.page is None else str(doc.page)
        enc = urllib.parse.quote(mind_id, safe="")
        media_idem = _idem_key("amb-media", mind_id, str(doc.id), filename, page_key, content_hash)
        extra_overflow: list[str] = []
        accepted_media_text = str(payload.get("textContent") or "")
        try:
            res = self._request(
                "POST",
                f"/v1/minds/{enc}/media/ingest",
                body=payload,
                idempotency_key=media_idem,
            )
        except RuntimeError as exc:
            if not _is_raw_credential_http_error(exc):
                raise
            local_aliases: dict[str, str] = {}
            redacted_payload, _ = _redact_item_credentials_ex(payload, alias_map=local_aliases)
            self._register_mind_aliases(mind_id, local_aliases)
            if isinstance(redacted_payload.get("textContent"), str) and _utf16_len(redacted_payload["textContent"]) > _MAX_CONTENT_UTF16_UNITS:
                red_pieces = _split_utf16_chunks(redacted_payload["textContent"], _MAX_CONTENT_UTF16_UNITS)
                redacted_payload["textContent"] = red_pieces[0] if red_pieces else _CREDENTIAL_PLACEHOLDER
                extra_overflow = red_pieces[1:]
            _LOG.warning("AME media ingest redacted credential-bearing metadata/text for mind %s", mind_id)
            res = self._request(
                "POST",
                f"/v1/minds/{enc}/media/ingest",
                body=redacted_payload,
                idempotency_key=_idem_key("amb-media-redacted", mind_id, str(doc.id), filename, page_key, content_hash),
            )
            accepted_media_text = str(redacted_payload.get("textContent") or "")
        if is_shared and accepted_media_text:
            self._index_shared_vocab_doc(accepted_media_text, doc_key=str(payload.get("docId") or "") or None)
        media_mem_id = str(res["memoryId"]) if isinstance(res.get("memoryId"), str) and res["memoryId"] else None
        return media_mem_id, extra_overflow + text_chunks[1:]

    def _flush_mind_embeddings(self, mind_id: str) -> None:
        enc = urllib.parse.quote(mind_id, safe="")
        try:
            res = self._request("POST", f"/v1/minds/{enc}/memories/flush", body={}, timeout_s=self.flush_timeout_s)
        except RuntimeError as exc:
            if self._retrieval_stack is None and "HTTP 404" in str(exc):
                return
            raise
        if not isinstance(res, dict) or res.get("ok") is not True:
            raise RuntimeError(f"AME /memories/flush failed for mind {mind_id}: {res}")
        pending = res.get("pendingEmbeddings")
        if not isinstance(pending, int) or isinstance(pending, bool) or pending != 0:
            raise RuntimeError(f"AME /memories/flush incomplete for mind {mind_id}: pendingEmbeddings={pending}")

    def ingest(self, documents: list[Document]) -> None:
        self._ensure_initialized()
        shared_docs: list[Document] = []
        user_groups: dict[str, list[Document]] = {}
        for doc in documents:
            validated_uid = _validate_user_id(doc.user_id)
            if validated_uid is None:
                shared_docs.append(doc)
            else:
                user_groups.setdefault(validated_uid, []).append(doc)

        buckets: list[tuple[bool, str, list[Document]]] = []
        if shared_docs:
            buckets.append((True, "", shared_docs))
        for uid, docs in user_groups.items():
            buckets.append((False, uid, docs))

        for is_shared, uid, docs in buckets:
            mind_id = self._get_or_create_shared_mind() if is_shared else self._get_or_create_mind(uid)
            enc = urllib.parse.quote(mind_id, safe="")
            items: list[tuple[dict[str, Any], int]] = []
            ingested_any = False
            media_ingested_since_flush = 0

            for doc in docs:
                doc_id = _sanitize_utf8(doc.id).strip()
                doc_tag = f"{_SOURCE_TAG_PREFIX}{doc_id}"
                other_tags = [_sanitize_utf8(t).strip() for t in (doc.tags or ()) if _sanitize_utf8(t).strip() and _sanitize_utf8(t).strip() != doc_tag]
                tags = [doc_tag, *other_tags][:32]
                iso_ts = _normalize_iso_timestamp(doc.timestamp)
                base_meta: dict[str, Any] = {"docId": doc_id[:128]}
                if doc.filename:
                    base_meta["filename"] = _sanitize_utf8(doc.filename).strip()[:256]
                if doc.path:
                    base_meta["path"] = self._safe_relative_path(doc.path)
                if doc.page is not None:
                    base_meta["page"] = max(0, int(doc.page))

                overflow_chunks: list[str] | None = None
                media_parent_id: str | None = None
                if doc.path:
                    mime = _guess_server_media_mime(Path(doc.path), doc.filename or "")
                    if mime is not None:
                        text_for_media = _format_document_content(doc)
                        if mime == "application/pdf" and not text_for_media:
                            resolved_pdf, pdf_pages = self._extract_pdf_pages(
                                str(doc.path), requested_page=doc.page
                            )
                            if not pdf_pages:
                                raise ValueError(
                                    f"Unsupported binary-only PDF document {doc_id!r}: no extractable text found"
                                )
                            pdf_filename = (_sanitize_utf8(doc.filename or resolved_pdf.name).strip() or resolved_pdf.name)[:256]
                            pdf_summary = _clamp_utf16(_sanitize_utf8(doc.context).strip(), 1_000) if doc.context else None
                            if not is_shared and uid:
                                self._record_user_doc_bridge_safety(
                                    uid,
                                    doc_id,
                                    *(pt for _, pt in pdf_pages),
                                    doc.context or "",
                                    pdf_filename,
                                )
                            ts_prefix = f"[{_sanitize_utf8(doc.timestamp).strip()}] " if (doc.timestamp and not iso_ts) else ""
                            for page_num, page_text in pdf_pages:
                                formatted_page = _redact_pem_private_keys_linear(f"{ts_prefix}[Page {page_num}]\n{page_text}")
                                page_chunks = _split_utf16_chunks(formatted_page)
                                for p_chunk_idx, p_chunk in enumerate(page_chunks):
                                    p_meta: dict[str, Any] = {
                                        **base_meta,
                                        "filename": pdf_filename,
                                        "page": page_num,
                                        "chunkIdx": p_chunk_idx,
                                    }
                                    p_item: dict[str, Any] = {
                                        "content": p_chunk,
                                        "epistemicTier": "T0a_tool_result",
                                        "category": "document",
                                        "tags": tags,
                                        "metadata": p_meta,
                                    }
                                    if iso_ts:
                                        p_item["eventTimestampIso"] = iso_ts
                                    if pdf_summary:
                                        p_item["summary"] = pdf_summary
                                    items.append((p_item, p_chunk_idx))
                            continue
                        if mime not in _SERVER_RASTER_MIMES and not mime.startswith("video/") and not text_for_media:
                            raise ValueError(
                                f"Unsupported binary-only media document {doc_id!r} ({mime}): extracted textContent is required"
                            )
                        if not is_shared and uid:
                            self._record_user_doc_bridge_safety(
                                uid,
                                doc_id,
                                text_for_media or "",
                                doc.context or "",
                                doc.filename or "",
                            )
                        media_parent_id, overflow_chunks = self._ingest_media(
                            mind_id, doc, mime, tags, iso_ts, is_shared=is_shared
                        )
                        ingested_any = True
                        media_ingested_since_flush += 1
                        if media_ingested_since_flush >= _FLUSH_EVERY_MEDIA:
                            self._flush_mind_embeddings(mind_id)
                            media_ingested_since_flush = 0
                        if not overflow_chunks:
                            continue
                    elif not _format_document_content(doc):
                        raise ValueError(
                            f"Unsupported media document {doc_id!r} ({doc.path!r}): unsupported file type with no text content"
                        )

                is_media_overflow = overflow_chunks is not None
                if is_media_overflow:
                    chunks = overflow_chunks or []
                    idx_offset = 1
                else:
                    content = _format_document_content(doc)
                    if not content:
                        continue
                    if not is_shared and uid:
                        self._record_user_doc_bridge_safety(
                            uid,
                            doc_id,
                            content,
                            doc.context or "",
                            doc.filename or "",
                        )
                    if doc.timestamp and not iso_ts:
                        content = f"[{_sanitize_utf8(doc.timestamp).strip()}] {content}"
                    # Pre-redact multi-line PEM blocks BEFORE splitting so continuation chunks are never stored raw.
                    content = _redact_pem_private_keys_linear(content)
                    chunks = _split_utf16_chunks(content)
                    idx_offset = 0

                root_id = doc_id[:128]
                chunk_tags = (
                    [doc_tag, f"media_root:{root_id}", *[t for t in other_tags if t != f"media_root:{root_id}"]][:32]
                    if is_media_overflow
                    else tags
                )
                for local_idx, chunk in enumerate(chunks):
                    c_idx = local_idx + idx_offset
                    meta = {**base_meta, "chunkIdx": c_idx}
                    if is_media_overflow:
                        meta["rootAssetId"] = root_id
                    # Decision D6 + D3: media overflow chunks stay T0a_tool_result and link via media_root + sourceMemoryIds.
                    item: dict[str, Any] = {
                        "content": chunk,
                        "epistemicTier": "T0a_tool_result" if is_media_overflow else "T1_verified_user",
                        "category": "media" if is_media_overflow else "conversation",
                        "tags": chunk_tags,
                        "metadata": meta,
                    }
                    if is_media_overflow and media_parent_id:
                        item["sourceMemoryIds"] = [media_parent_id]
                    if iso_ts:
                        item["eventTimestampIso"] = iso_ts
                    if doc.context:
                        item["summary"] = _clamp_utf16(_sanitize_utf8(doc.context).strip(), 1_000)
                    items.append((item, c_idx))

            offset = 0
            batches_since_flush = 0
            chars_since_flush = 0

            def _record_and_maybe_flush(batch_delta: int, char_delta: int) -> None:
                nonlocal batches_since_flush, chars_since_flush, media_ingested_since_flush
                batches_since_flush += batch_delta
                chars_since_flush += char_delta
                if batches_since_flush >= self._flush_every_batches or chars_since_flush >= _FLUSH_EVERY_CHARS:
                    self._flush_mind_embeddings(mind_id)
                    batches_since_flush = 0
                    chars_since_flush = 0
                    media_ingested_since_flush = 0

            def _redact_item_for_mind(raw_item: dict[str, Any]) -> dict[str, Any]:
                local_aliases: dict[str, str] = {}
                red_item, _ = _redact_item_credentials_ex(raw_item, alias_map=local_aliases)
                self._register_mind_aliases(mind_id, local_aliases)
                return red_item

            for batch in _pack_batches(items, max_items=_BATCH_SIZE, max_bytes=_MAX_BATCH_BYTES):
                chunk_items = [p[0] for p in batch]
                body_digest = hashlib.sha256(json.dumps(chunk_items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
                idem = _idem_key("amb-batch", mind_id, str(offset), body_digest)
                if len(chunk_items) == 1:
                    try:
                        self._request("POST", f"/v1/minds/{enc}/memories", body=chunk_items[0], idempotency_key=idem)
                    except RuntimeError as exc:
                        if not _is_raw_credential_http_error(exc):
                            raise
                        redacted_pieces = _split_redacted_item(_redact_item_for_mind(chunk_items[0]))
                        _LOG.warning("AME single-item ingest redacted credential-bearing item in mind %s (pieces=%d)", mind_id, len(redacted_pieces))
                        for sub_i, piece_item in enumerate(redacted_pieces):
                            red_digest = hashlib.sha256(json.dumps(piece_item, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
                            self._request(
                                "POST",
                                f"/v1/minds/{enc}/memories",
                                body=piece_item,
                                idempotency_key=_idem_key("amb-item-redacted", mind_id, f"{offset}:{sub_i}", red_digest),
                            )
                            ingested_any = True
                            if is_shared:
                                self._index_accepted_shared_items([piece_item])
                            _record_and_maybe_flush(1, len(piece_item.get("content", "")))
                    else:
                        ingested_any = True
                        if is_shared:
                            self._index_accepted_shared_items([chunk_items[0]])
                        _record_and_maybe_flush(1, len(chunk_items[0].get("content", "")))
                else:
                    try:
                        res = self._request("POST", f"/v1/minds/{enc}/memories/batch", body={"items": chunk_items}, idempotency_key=idem)
                    except RuntimeError as exc:
                        if not _is_raw_credential_http_error(exc):
                            raise
                        expanded = [sub for it in chunk_items for sub in _split_redacted_item(_redact_item_for_mind(it))]
                        _LOG.warning("AME batch ingest redacted %d item(s) (-> %d pieces) after HTTP 400 raw_credential_rejected in mind %s", len(chunk_items), len(expanded), mind_id)
                        for sb_i, sub_pack in enumerate(_pack_batches([(s, i) for i, s in enumerate(expanded)], max_items=_BATCH_SIZE, max_bytes=_MAX_BATCH_BYTES)):
                            sub_items = [p[0] for p in sub_pack]
                            red_digest = hashlib.sha256(json.dumps(sub_items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
                            sub_idem = _idem_key("amb-batch-redacted", mind_id, f"{offset}:{sb_i}", red_digest)
                            if len(sub_items) == 1:
                                self._request("POST", f"/v1/minds/{enc}/memories", body=sub_items[0], idempotency_key=sub_idem)
                            else:
                                sub_res = self._request("POST", f"/v1/minds/{enc}/memories/batch", body={"items": sub_items}, idempotency_key=sub_idem)
                                _validate_batch_response(sub_res, len(sub_items), mind_id)
                            ingested_any = True
                            if is_shared:
                                self._index_accepted_shared_items(sub_items)
                            _record_and_maybe_flush(1, sum(len(it.get("content", "")) for it in sub_items))
                    else:
                        failed_entries = _reconcile_partial_credential_batch(res, len(chunk_items))
                        if failed_entries is not None:
                            failed_idx_set = {int(e["index"]) for e in failed_entries}
                            rules = _extract_credential_rule_labels(failed_entries)
                            _LOG.warning(
                                "AME batch ingest redacted %d credential-bearing item(s) in mind %s (rules=%s)",
                                len(failed_entries),
                                mind_id,
                                ",".join(rules),
                            )
                            ingested_any = True
                            accepted_batch_items = [it for i, it in enumerate(chunk_items) if i not in failed_idx_set]
                            if is_shared and accepted_batch_items:
                                self._index_accepted_shared_items(accepted_batch_items)
                            _record_and_maybe_flush(1, sum(len(it.get("content", "")) for it in accepted_batch_items))
                            for entry in sorted(failed_entries, key=lambda e: int(e["index"])):
                                idx = int(entry["index"])
                                redacted_pieces = _split_redacted_item(_redact_item_for_mind(chunk_items[idx]))
                                for sub_i, piece_item in enumerate(redacted_pieces):
                                    red_digest = hashlib.sha256(
                                        json.dumps(piece_item, ensure_ascii=False, sort_keys=True).encode("utf-8")
                                    ).hexdigest()[:16]
                                    self._request(
                                        "POST",
                                        f"/v1/minds/{enc}/memories",
                                        body=piece_item,
                                        idempotency_key=_idem_key("amb-item-redacted", mind_id, f"{offset + idx}:{sub_i}", red_digest),
                                    )
                                    if is_shared:
                                        self._index_accepted_shared_items([piece_item])
                                    _record_and_maybe_flush(1, len(piece_item.get("content", "")))
                        else:
                            _validate_batch_response(res, len(chunk_items), mind_id)
                            ingested_any = True
                            if is_shared:
                                self._index_accepted_shared_items(chunk_items)
                            _record_and_maybe_flush(1, sum(len(it.get("content", "")) for it in chunk_items))
                offset += len(batch)

            if ingested_any and (batches_since_flush > 0 or media_ingested_since_flush > 0):
                self._flush_mind_embeddings(mind_id)

    def _search_mind(
        self,
        mind_id: str,
        query: str,
        k: int,
        user_id: str | None,
        query_timestamp: str | None,
        tag_filters: dict[str, Any] | None,
        max_tokens: int | None,
    ) -> tuple[list[tuple[Document, float | None]], dict[str, Any]]:
        body: dict[str, Any] = {"query": _clamp_utf16(_sanitize_utf8(query), 4_000), "topK": max(1, min(1_000, int(k))), "includeRevoked": False}
        if norm_qts := _normalize_iso_timestamp(query_timestamp):
            body["queryTimestampIso"] = norm_qts
        if self._rerank_enabled:
            body["rerank"] = True
        if self._include_visual:
            body["includeVisual"] = True
        eff_filters = self._translate_filter_tags_for_mind(mind_id, tag_filters)
        if eff_filters:
            body["tagFilters"] = eff_filters
            if eff_filters.get("narrowAny"):
                body["precisionMode"] = "high"
        if max_tokens is not None:
            body["maxTokens"] = max_tokens

        enc = urllib.parse.quote(mind_id, safe="")
        raw = self._request("POST", f"/v1/minds/{enc}/memories/search", body=body)
        mind_aliases = self._doc_id_aliases_by_mind.get(mind_id, {})
        scored_docs: list[tuple[Document, float | None]] = []
        summary_fallback_doc_ids: set[int] = set()
        weak_doc_ids: set[int] = set()
        weak_doc_keys: set[tuple[str, str]] = set()
        confident_doc_keys: set[tuple[str, str]] = set()
        for idx, row in enumerate(raw.get("results") or raw.get("memories") or ()):
            if not isinstance(row, dict):
                continue
            tags_raw = [str(t) for t in (row.get("tags") or ()) if isinstance(t, str)]
            tags: list[str] = []
            for t in tags_raw:
                if t.startswith(_SOURCE_TAG_PREFIX):
                    cand = t[len(_SOURCE_TAG_PREFIX) :]
                    tags.append(f"{_SOURCE_TAG_PREFIX}{mind_aliases.get(cand, cand)}")
                elif t.startswith("media_root:"):
                    cand = t[len("media_root:") :]
                    tags.append(f"media_root:{mind_aliases.get(cand, cand)}")
                else:
                    tags.append(t)
            src_ids = [t[len(_SOURCE_TAG_PREFIX) :] for t in tags if t.startswith(_SOURCE_TAG_PREFIX) and len(t) > len(_SOURCE_TAG_PREFIX)]
            if not src_ids and isinstance(row.get("sourceMemoryIds"), list):
                src_ids = [mind_aliases.get(str(s), str(s)) for s in row["sourceMemoryIds"] if s]
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            raw_meta_doc_id = str(meta["docId"]) if meta.get("docId") else None
            meta_doc_id = mind_aliases.get(raw_meta_doc_id, raw_meta_doc_id) if raw_meta_doc_id else None
            mem_id = str(row.get("memoryId") or row.get("id") or f"ame_{idx}")
            raw_content = row.get("content") or row.get("rawText")
            used_summary_fallback = (not raw_content) and bool(row.get("summary"))
            text = str(raw_content or row.get("summary") or "")
            summary = row.get("summary")
            ts = row.get("eventTimestampIso") or row.get("occurredAt") or None
            page_raw = meta.get("page")
            raw_score = row.get("score")
            score_val = (
                float(raw_score)
                if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) and math.isfinite(float(raw_score))
                else None
            )
            doc_obj = Document(
                id=src_ids[0] if src_ids else (meta_doc_id or mem_id),
                content=text,
                user_id=user_id,
                timestamp=str(ts) if ts else None,
                context=str(summary) if isinstance(summary, str) and summary and summary != text else None,
                source_ids=src_ids or ([meta_doc_id] if meta_doc_id else [mem_id]),
                tags=tags or None,
                filename=str(meta["filename"]) if meta.get("filename") else None,
                path=str(meta["path"]) if meta.get("path") else None,
                page=int(page_raw) if isinstance(page_raw, int) and not isinstance(page_raw, bool) else None,
            )
            if used_summary_fallback:
                summary_fallback_doc_ids.add(id(doc_obj))
            raw_rr = row.get("rawRerankScore")
            rr_val = (
                float(raw_rr)
                if isinstance(raw_rr, (int, float))
                and not isinstance(raw_rr, bool)
                and math.isfinite(float(raw_rr))
                else None
            )
            is_subfloor_rr = rr_val is not None and rr_val < 0.02
            has_confident_rr = rr_val is not None and rr_val >= 0.02
            is_visual_only = row.get("visualOnly") is True
            raw_vis = row.get("visualScore")
            vis_val = (
                float(raw_vis)
                if isinstance(raw_vis, (int, float))
                and not isinstance(raw_vis, bool)
                and math.isfinite(float(raw_vis))
                and float(raw_vis) >= 0.0
                else None
            )
            is_strong_visual = vis_val is not None and vis_val >= 0.25
            cal_vis = (
                min(1.0, 0.05 + 0.95 * ((vis_val - 0.25) / 0.75))
                if is_strong_visual and vis_val is not None
                else None
            )
            if is_visual_only and not has_confident_rr:
                effective_score = cal_vis if cal_vis is not None else score_val
            elif cal_vis is not None:
                effective_score = max(score_val, cal_vis) if score_val is not None else cal_vis
            else:
                effective_score = score_val
            sig = self._doc_dedupe_key(doc_obj)
            is_weak_hit = (
                (not is_strong_visual)
                if (is_visual_only and not has_confident_rr)
                else (
                    not is_strong_visual
                    and (is_subfloor_rr or (score_val is not None and score_val < 0.05))
                )
            )
            if is_weak_hit:
                weak_doc_ids.add(id(doc_obj))
                weak_doc_keys.add(sig)
            else:
                confident_doc_keys.add(sig)
            scored_docs.append((doc_obj, effective_score))
        weak_doc_keys -= confident_doc_keys
        compact_meta: dict[str, Any] = {
            "mindId": mind_id,
            "totalMatches": int(raw.get("totalMatches") or len(scored_docs)),
            "resultCount": len(scored_docs),
        }
        if summary_fallback_doc_ids:
            compact_meta["_summary_fallback_doc_ids"] = summary_fallback_doc_ids
        if weak_doc_ids:
            compact_meta["_weak_doc_ids"] = weak_doc_ids
        if weak_doc_keys:
            compact_meta["_weak_doc_keys"] = weak_doc_keys
        if raw.get("truncatedByMaxTokens") is True:
            compact_meta["truncatedByMaxTokens"] = True
        if raw.get("lowEvidence") is True or (
            len(scored_docs) > 0 and len(weak_doc_ids) == len(scored_docs)
        ):
            compact_meta["lowEvidence"] = True
        return scored_docs, compact_meta

    @staticmethod
    def _doc_dedupe_key(doc: Document) -> tuple[str, str]:
        return (doc.id, hashlib.sha256(doc.content.encode("utf-8", errors="replace")).hexdigest())

    @staticmethod
    def _find_iso_date_spans_linear(text: str) -> list[tuple[int, int]]:
        """Find complete YYYY-MM-DD date spans linearly (zero regex)."""
        spans: list[tuple[int, int]] = []
        n = len(text)
        i = 0
        while i + 10 <= n:
            if (
                text[i : i + 4].isascii()
                and text[i : i + 4].isdigit()
                and text[i + 4] == "-"
                and text[i + 5 : i + 7].isascii()
                and text[i + 5 : i + 7].isdigit()
                and text[i + 7] == "-"
                and text[i + 8 : i + 10].isascii()
                and text[i + 8 : i + 10].isdigit()
                and (i == 0 or not (text[i - 1].isascii() and text[i - 1].isdigit()))
                and (i + 10 == n or not (text[i + 10].isascii() and text[i + 10].isdigit()))
            ):
                spans.append((i, i + 10))
                i += 10
            else:
                i += 1
        return spans

    @classmethod
    def _collect_doc_scrub_tokens(cls, doc: Document) -> set[str]:
        tokens: set[str] = set()
        for cand in [doc.id, *(doc.source_ids or ())]:
            if isinstance(cand, str):
                s = cand.strip()
                if s:
                    tokens.add(s)
                if "~" in s:
                    base_part, tail = s.rsplit("~", 1)
                    if tail.isdigit() and base_part:
                        tokens.add(base_part)
        return tokens

    @classmethod
    def _build_id_scrub_ac(
        cls,
        tokens: set[str] | list[str],
    ) -> tuple[list[dict[str, int]], list[int], list[list[str] | None]]:
        """Build a linear-time Aho-Corasick multi-pattern automaton over exact ID strings."""
        goto: list[dict[str, int]] = [{}]
        fail: list[int] = [0]
        outputs: list[list[str] | None] = [None]
        for tok in tokens:
            if not tok:
                continue
            state = 0
            for ch in tok:
                nxt = goto[state].get(ch)
                if nxt is None:
                    nxt = len(goto)
                    goto[state][ch] = nxt
                    goto.append({})
                    fail.append(0)
                    outputs.append(None)
                state = nxt
            if outputs[state] is None:
                outputs[state] = [tok]
            else:
                outputs[state].append(tok)
        q: deque[int] = deque()
        for nxt in goto[0].values():
            fail[nxt] = 0
            q.append(nxt)
        while q:
            r = q.popleft()
            for ch, s in goto[r].items():
                q.append(s)
                f = fail[r]
                while f and ch not in goto[f]:
                    f = fail[f]
                fs = goto[f].get(ch, 0)
                fail[s] = fs
                if outputs[fs]:
                    if outputs[s] is None:
                        outputs[s] = list(outputs[fs])
                    else:
                        outputs[s].extend(outputs[fs])
        return goto, fail, outputs

    @classmethod
    def _sanitize_llm_context_text(
        cls,
        raw_text: str,
        doc: Document,
        memory_index: int,
        *,
        is_filename: bool = False,
        prebuilt_ac: tuple[list[dict[str, int]], list[int], list[list[str] | None]] | None = None,
    ) -> str:
        """Redact -> O(L) Aho-Corasick whole-token ID scrub -> redact so doc IDs/gold markers and secrets stay out of LLM prompts."""
        cleaned = _redact_raw_credentials(raw_text)
        if prebuilt_ac is not None:
            goto, fail, outputs = prebuilt_ac
        else:
            tokens = cls._collect_doc_scrub_tokens(doc)
            if not tokens:
                return cleaned
            goto, fail, outputs = cls._build_id_scrub_ac(tokens)

        date_spans = cls._find_iso_date_spans_linear(cleaned)
        date_ends = [de for _, de in date_spans]
        n_spans = len(date_spans)
        n = len(cleaned)
        best_end_by_start: dict[int, int] = {}
        state = 0
        for pos, ch in enumerate(cleaned):
            nxt = goto[state].get(ch)
            while nxt is None and state:
                state = fail[state]
                nxt = goto[state].get(ch)
            state = nxt if nxt is not None else 0
            outs = outputs[state]
            if outs is None:
                continue
            end = pos + 1
            next_ch = cleaned[end] if end < n else ""
            # Every valid boundary (numeric and non-numeric) forbids an ASCII alphanumeric next_ch.
            if next_ch and next_ch.isascii() and next_ch.isalnum():
                continue
            for tok in outs:
                start = end - len(tok)
                if start < 0:
                    continue
                prev_ch = cleaned[start - 1] if start > 0 else ""
                is_pure_digit = tok.isascii() and tok.isdigit()
                if is_pure_digit:
                    if prev_ch and ((prev_ch.isascii() and prev_ch.isalnum()) or prev_ch == "_"):
                        continue
                    if next_ch == "_":
                        continue
                    if not is_filename:
                        prefix_low = cleaned[max(0, start - 13) : start].lower()
                        in_id_slot = (
                            prefix_low.endswith("session ")
                            or prefix_low.endswith("conversation ")
                            or (prev_ch == "[" and next_ch == "]")
                            or (prev_ch == "(" and next_ch == ")")
                        )
                        if not in_id_slot:
                            continue
                else:
                    if prev_ch and prev_ch.isascii() and prev_ch.isalnum():
                        continue
                    # Short non-numeric tokens still require non-'_' boundary outside filenames to avoid prose hits.
                    if not is_filename and len(tok) < 4 and (prev_ch == "_" or next_ch == "_"):
                        continue
                # Preserve ISO date spans (incl. '02-10' or '2023-02-10'), but still scrub longer IDs that contain a date (e.g. 'q7_answer_2023-02-10').
                if n_spans:
                    overlaps_date = False
                    k_sp = bisect_left(date_ends, start + 1)
                    while k_sp < n_spans and date_spans[k_sp][0] < end:
                        ds, de = date_spans[k_sp]
                        if not (start <= ds and de <= end and len(tok) > de - ds):
                            overlaps_date = True
                            break
                        k_sp += 1
                    if overlaps_date:
                        continue
                if end > best_end_by_start.get(start, 0):
                    best_end_by_start[start] = end

        if not best_end_by_start:
            return cleaned
        replacement = f"memory-{memory_index}"
        out: list[str] = []
        cursor = 0
        for start in sorted(best_end_by_start):
            if start < cursor:
                continue
            if start > cursor:
                out.append(cleaned[cursor:start])
            out.append(replacement)
            cursor = best_end_by_start[start]
        if cursor < n:
            out.append(cleaned[cursor:])
        return _redact_raw_credentials("".join(out))

    @classmethod
    def _sanitize_media_or_fallback_text(cls, raw_text: str, doc: Document, memory_index: int) -> str:
        """Sanitize `[media:<mime>] <filename> — <context>` or summary-only text with filename rules on filename only."""
        if raw_text.startswith("[media:") and "]" in raw_text:
            close_idx = raw_text.find("]")
            prefix = raw_text[: close_idx + 1]
            rest = raw_text[close_idx + 1 :]
            if doc.filename and doc.filename in rest:
                fn_start = rest.find(doc.filename)
                fn_end = fn_start + len(doc.filename)
            else:
                lead_ws = len(rest) - len(rest.lstrip(" "))
                sep_idx = rest.find(" — ", lead_ws)
                if sep_idx < 0:
                    sep_idx = rest.find(" - ", lead_ws)
                fn_start = lead_ws
                fn_end = sep_idx if sep_idx >= lead_ws else len(rest)
            return (
                prefix
                + cls._sanitize_llm_context_text(rest[:fn_start], doc, memory_index, is_filename=False)
                + cls._sanitize_llm_context_text(rest[fn_start:fn_end], doc, memory_index, is_filename=True)
                + cls._sanitize_llm_context_text(rest[fn_end:], doc, memory_index, is_filename=False)
            )
        return cls._sanitize_llm_context_text(raw_text, doc, memory_index, is_filename=False)

    @classmethod
    def _build_llm_entry(cls, doc: Document, memory_index: int, *, scrub_text: bool = False) -> dict[str, Any]:
        """Build one neutral, ID-free memory entry safe to serialize into an answer LLM prompt."""
        needs_text_scrub = scrub_text or doc.content.startswith("[media:")
        safe_text = (
            cls._sanitize_media_or_fallback_text(doc.content, doc, memory_index)
            if needs_text_scrub
            else doc.content
        )
        entry: dict[str, Any] = {
            "memory": memory_index,
            "text": safe_text,
            "source": "shared" if doc.user_id is None else "user",
        }
        if doc.timestamp:
            entry["timestamp"] = doc.timestamp
        if doc.context:
            safe_ctx = cls._sanitize_llm_context_text(doc.context, doc, memory_index).strip()
            if safe_ctx:
                entry["context"] = safe_ctx
        if doc.filename:
            safe_fn = cls._sanitize_llm_context_text(doc.filename, doc, memory_index, is_filename=True).strip()
            if safe_fn:
                entry["filename"] = safe_fn
        if doc.page is not None:
            entry["page"] = doc.page
        return entry

    @staticmethod
    def _max_raw_response_json_chars() -> int:
        raw_cap = os.environ.get("AME_MAX_RAW_RESPONSE_CHARS", "").strip()
        if raw_cap:
            try:
                parsed = int(raw_cap)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass
        return 512_000

    @staticmethod
    def _apply_combined_token_budget(docs: list[Document], max_tokens: int) -> tuple[list[Document], bool]:
        """Enforce one combined content-token budget across merged user + shared docs (matches server packing)."""
        kept: list[Document] = []
        used = 0
        truncated = False
        for doc in docs:
            est_tokens = _estimate_passage_tokens_linear(doc.content)
            if used + est_tokens > max_tokens:
                truncated = True
                continue
            kept.append(doc)
            used += est_tokens
        return kept, truncated

    @classmethod
    def _merge_scored_docs(
        cls,
        user_hits: list[tuple[Document, float | None]],
        shared_hits: list[tuple[Document, float | None]],
        k: int,
        *,
        user_low_evidence: bool = False,
        shared_low_evidence: bool = False,
        user_weak_keys: set[tuple[str, str]] | frozenset[tuple[str, str]] | None = None,
        shared_weak_keys: set[tuple[str, str]] | frozenset[tuple[str, str]] | None = None,
        user_weak_ids: set[int] | frozenset[int] | None = None,
        shared_weak_ids: set[int] | frozenset[int] | None = None,
    ) -> list[Document]:
        """Merge isolated user-mind hits with shared-corpus hits preserving absolute relevance
        (never inflating low-score noise to 1.0) and per-document floor diversity."""
        cap = max(1, int(k))

        def _dedupe(
            hits: list[tuple[Document, float | None]],
            is_low_ev: bool,
            weak_keys: set[tuple[str, str]] | frozenset[tuple[str, str]] | None,
            weak_ids: set[int] | frozenset[int] | None,
        ) -> list[tuple[Document, float | None]]:
            best_by_key: dict[tuple[str, str], tuple[tuple[bool, float, int], Document, float | None, int]] = {}
            for idx, (doc, sc) in enumerate(hits):
                sig = cls._doc_dedupe_key(doc)
                sc_val = max(0.0, float(sc)) if sc is not None else -1.0
                row_low = (
                    is_low_ev
                    or (weak_ids is not None and id(doc) in weak_ids)
                    or (weak_keys is not None and sig in weak_keys)
                    or (sc is not None and sc_val < 0.05)
                )
                qual = (not row_low, sc_val, -idx)
                prev = best_by_key.get(sig)
                if prev is None or qual > prev[0]:
                    best_by_key[sig] = (qual, doc, sc, idx)
            # Keep winning rows in their original relative rank order.
            winners = sorted(best_by_key.values(), key=lambda x: x[3])
            return [(doc, sc) for _, doc, sc, _ in winners]

        u_dedup = _dedupe(user_hits, user_low_evidence, user_weak_keys, user_weak_ids)
        s_dedup = _dedupe(shared_hits, shared_low_evidence, shared_weak_keys, shared_weak_ids)
        if not u_dedup and not s_dedup:
            return []

        all_raw_scores = [
            max(0.0, float(sc))
            for src_list in (u_dedup, s_dedup)
            for _, sc in src_list
            if sc is not None
        ]
        common_denom = max(1.0, max(all_raw_scores)) if all_raw_scores else 1.0
        any_scored_across_both = bool(all_raw_scores)
        global_min_pos_abs = (
            min((s / common_denom for s in all_raw_scores if s > 0.0), default=0.05)
            if any_scored_across_both
            else 0.05
        )

        def _calibrate(
            src: list[tuple[Document, float | None]],
            is_low_ev: bool,
            weak_keys: set[tuple[str, str]] | frozenset[tuple[str, str]] | None = None,
            weak_ids: set[int] | frozenset[int] | None = None,
        ) -> list[tuple[Document, float, int, float, bool]]:
            has_any_scored = any(sc is not None for _, sc in src)
            min_pos_abs = (
                min(
                    (max(0.0, float(s)) / common_denom for _, s in src if s is not None and float(s) > 0.0),
                    default=0.05,
                )
                if has_any_scored
                else global_min_pos_abs
            )
            out: list[tuple[Document, float, int, float, bool]] = []
            for idx, (doc, sc) in enumerate(src):
                rrf_s = 1.0 / (idx + 1.0)
                if sc is not None:
                    raw_val = max(0.0, float(sc))
                    abs_s = raw_val / common_denom
                    hit_low = (
                        is_low_ev
                        or (weak_ids is not None and id(doc) in weak_ids)
                        or (weak_keys is not None and cls._doc_dedupe_key(doc) in weak_keys)
                        or raw_val < 0.05
                    )
                    if hit_low:
                        cal = 0.85 * abs_s + 0.15 * min(abs_s * 2.0, 0.05) * rrf_s
                    else:
                        cal = 0.65 * abs_s + 0.35 * rrf_s
                    out.append((doc, cal, idx, abs_s, hit_low))
                else:
                    hit_low = (
                        is_low_ev
                        or (weak_ids is not None and id(doc) in weak_ids)
                        or (weak_keys is not None and cls._doc_dedupe_key(doc) in weak_keys)
                    )
                    if any_scored_across_both:
                        fallback_abs = (
                            min(min_pos_abs * 0.5, 0.04)
                            if hit_low
                            else min(min_pos_abs * 0.95, 0.5) * rrf_s
                        )
                        out.append((doc, fallback_abs * rrf_s, idx, fallback_abs, hit_low))
                    else:
                        scale = 0.05 if hit_low else 1.0
                        out.append((doc, scale * rrf_s, idx, scale, hit_low))
            return out

        u_cal = _calibrate(u_dedup, user_low_evidence, user_weak_keys, user_weak_ids) if u_dedup else []
        s_cal = _calibrate(s_dedup, shared_low_evidence, shared_weak_keys, shared_weak_ids) if s_dedup else []
        # Resolve cross-source `(doc_id, content)` duplicates by per-hit confidence BEFORE slot
        # reservation so a weak hit in one mind never suppresses its confident copy in the other.
        # User source wins exact quality ties.
        if u_cal and s_cal:
            u_by_sig = {cls._doc_dedupe_key(t[0]): t for t in u_cal}
            s_by_sig = {cls._doc_dedupe_key(t[0]): t for t in s_cal}
            drop_from_u: set[tuple[str, str]] = set()
            drop_from_s: set[tuple[str, str]] = set()
            for sig in u_by_sig.keys() & s_by_sig.keys():
                ut = u_by_sig[sig]
                st = s_by_sig[sig]
                u_qual = (not ut[4], ut[3], ut[1])
                s_qual = (not st[4], st[3], st[1])
                if s_qual > u_qual:
                    drop_from_u.add(sig)
                else:
                    drop_from_s.add(sig)
            if drop_from_u:
                u_cal = [t for t in u_cal if cls._doc_dedupe_key(t[0]) not in drop_from_u]
            if drop_from_s:
                s_cal = [t for t in s_cal if cls._doc_dedupe_key(t[0]) not in drop_from_s]

        def _rank_single_source(
            cal_list: list[tuple[Document, float, int, float, bool]],
        ) -> list[Document]:
            ranked = sorted(cal_list, key=lambda t: (1 if t[4] else 0, -t[3], -t[1], t[2]))
            return [t[0] for t in ranked[:cap]]

        if not u_cal:
            return _rank_single_source(s_cal)
        if not s_cal:
            return _rank_single_source(u_cal)

        # For k=1, pick the highest-confidence winner across calibrated & deduplicated candidates
        # (user wins exact quality ties) so k=1 and k>=2 never disagree on weak vs confident hits.
        if cap == 1:
            best_u = max(u_cal, key=lambda t: (not t[4], t[3], t[1], -t[2]))
            best_s = max(s_cal, key=lambda t: (not t[4], t[3], t[1], -t[2]))
            u_q = (not best_u[4], best_u[3], best_u[1])
            s_q = (not best_s[4], best_s[3], best_s[1])
            return [best_s[0] if s_q > u_q else best_u[0]]

        conf_abs = [t[3] for t in u_cal if not t[4]] + [t[3] for t in s_cal if not t[4]]
        top_abs = (
            max(conf_abs)
            if conf_abs
            else max([t[3] for t in u_cal] + [t[3] for t in s_cal] + [0.0])
        )
        rel_floor = top_abs * 0.55
        picked_keys: set[tuple[str, str]] = set()
        doc_counts_by_source: dict[tuple[int, str], int] = {}

        def _take_diverse_floor(
            src_id: int,
            src: list[tuple[Document, float, int, float, bool]],
            target_count: int,
            *,
            is_low_ev: bool,
            other_low_ev: bool,
            max_per_doc: int = 2,
            skip_weak_hits: bool = False,
            min_abs_floor: float | None = None,
        ) -> list[tuple[Document, float, int, int]]:
            taken: list[tuple[Document, float, int, int]] = []
            deferred: list[tuple[Document, float, int, float, bool]] = []
            for doc, cal_val, rank_idx, abs_s, hit_low in src:
                if len(taken) >= target_count:
                    break
                if skip_weak_hits and (hit_low or (min_abs_floor is not None and abs_s < min_abs_floor)):
                    continue
                sig = cls._doc_dedupe_key(doc)
                if sig in picked_keys:
                    continue
                d_key = doc.id or ""
                cnt = doc_counts_by_source.get((src_id, d_key), 0)
                if d_key and cnt >= max_per_doc:
                    deferred.append((doc, cal_val, rank_idx, abs_s, hit_low))
                    continue
                picked_keys.add(sig)
                if d_key:
                    doc_counts_by_source[(src_id, d_key)] = cnt + 1
                # Floor guarantees membership, NOT artificial rank promotion over strong hits.
                # Keep genuine weak/low-evidence rows (tier 3) strictly below confident rows (tier 0/1/2).
                if hit_low or (is_low_ev and not other_low_ev):
                    pick_tier = 3
                elif abs_s < rel_floor:
                    pick_tier = 2
                else:
                    pick_tier = 0
                taken.append((doc, cal_val, rank_idx, pick_tier))
            for doc, cal_val, rank_idx, abs_s, hit_low in deferred:
                if len(taken) >= target_count:
                    break
                sig = cls._doc_dedupe_key(doc)
                if sig in picked_keys:
                    continue
                picked_keys.add(sig)
                d_key = doc.id or ""
                if d_key:
                    doc_counts_by_source[(src_id, d_key)] = doc_counts_by_source.get((src_id, d_key), 0) + 1
                if hit_low or (is_low_ev and not other_low_ev):
                    pick_tier = 3
                elif abs_s < rel_floor:
                    pick_tier = 2
                else:
                    pick_tier = 1
                taken.append((doc, cal_val, rank_idx, pick_tier))
            return taken

        base_floor = max(1, cap // 3) if cap >= 3 else 1
        weak_floor = min(base_floor, max(1, cap // 6))
        u_strong_count = sum(1 for t in u_cal if not t[4] and t[3] >= rel_floor)
        u_non_low_count = sum(1 for t in u_cal if not t[4])
        s_strong_count = sum(1 for t in s_cal if not t[4] and t[3] >= rel_floor)
        s_non_low_count = sum(1 for t in s_cal if not t[4])

        if user_low_evidence and not shared_low_evidence:
            u_floor, u_skip_weak, u_min_abs = (0 if s_non_low_count > 0 else weak_floor), False, None
        elif not user_low_evidence and u_strong_count > 0:
            u_floor, u_skip_weak, u_min_abs = min(base_floor, u_strong_count), True, rel_floor
        elif not user_low_evidence and u_non_low_count > 0:
            u_floor = min(base_floor if shared_low_evidence else weak_floor, u_non_low_count)
            u_skip_weak, u_min_abs = True, None
        elif not user_low_evidence and s_non_low_count > 0:
            u_floor, u_skip_weak, u_min_abs = 0, False, None
        else:
            u_floor, u_skip_weak, u_min_abs = base_floor, False, None

        if shared_low_evidence and not user_low_evidence:
            s_floor, s_skip_weak, s_min_abs = (0 if u_non_low_count > 0 else weak_floor), False, None
        elif not shared_low_evidence and s_strong_count > 0:
            s_floor, s_skip_weak, s_min_abs = min(base_floor, s_strong_count), True, rel_floor
        elif not shared_low_evidence and s_non_low_count > 0:
            s_floor = min(base_floor if user_low_evidence else weak_floor, s_non_low_count)
            s_skip_weak, s_min_abs = True, None
        elif not shared_low_evidence and u_non_low_count > 0:
            s_floor, s_skip_weak, s_min_abs = 0, False, None
        else:
            s_floor, s_skip_weak, s_min_abs = base_floor, False, None

        merged = _take_diverse_floor(
            0,
            u_cal,
            u_floor,
            is_low_ev=user_low_evidence,
            other_low_ev=shared_low_evidence,
            max_per_doc=2,
            skip_weak_hits=u_skip_weak,
            min_abs_floor=u_min_abs,
        )
        merged.extend(
            _take_diverse_floor(
                1,
                s_cal,
                s_floor,
                is_low_ev=shared_low_evidence,
                other_low_ev=user_low_evidence,
                max_per_doc=2,
                skip_weak_hits=s_skip_weak,
                min_abs_floor=s_min_abs,
            )
        )

        rem_strong: list[tuple[float, int, int, Document]] = []
        rem_weak: list[tuple[int, float, int, int, Document]] = []
        for src_id, cal_list, is_low_ev, other_low_ev in (
            (0, u_cal, user_low_evidence, shared_low_evidence),
            (1, s_cal, shared_low_evidence, user_low_evidence),
        ):
            for doc, cal_val, rank_idx, abs_s, hit_low in cal_list:
                if cls._doc_dedupe_key(doc) in picked_keys:
                    continue
                if hit_low or (is_low_ev and not other_low_ev):
                    rem_weak.append((3, -cal_val, src_id, rank_idx, doc))
                elif abs_s < rel_floor:
                    rem_weak.append((2, -cal_val, src_id, rank_idx, doc))
                else:
                    rem_strong.append((-cal_val, src_id, rank_idx, doc))
        rem_strong.sort(key=lambda t: (t[0], t[1], t[2]))
        rem_weak.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

        # Pass 1 (tier 0): admit diverse strong docs at the same rank tier as strong diverse floor picks
        # so floor guarantees membership without artificially promoting weaker floor hits over stronger remainder hits.
        rem_deferred: list[tuple[float, int, int, Document]] = []
        for neg_sv, src_id, r_idx, d in rem_strong:
            if len(merged) >= cap:
                break
            sig = cls._doc_dedupe_key(d)
            if sig in picked_keys:
                continue
            d_key = d.id or ""
            cnt = doc_counts_by_source.get((src_id, d_key), 0)
            if d_key and cnt >= 2:
                rem_deferred.append((neg_sv, src_id, r_idx, d))
                continue
            picked_keys.add(sig)
            if d_key:
                doc_counts_by_source[(src_id, d_key)] = cnt + 1
            merged.append((d, -neg_sv, r_idx, 0))

        # Pass 2 (tier 1): strong overflow chunks still outrank weak/low-evidence noise (tier 3)
        for neg_sv, src_id, r_idx, d in rem_deferred:
            if len(merged) >= cap:
                break
            sig = cls._doc_dedupe_key(d)
            if sig in picked_keys:
                continue
            picked_keys.add(sig)
            d_key = d.id or ""
            if d_key:
                doc_counts_by_source[(src_id, d_key)] = doc_counts_by_source.get((src_id, d_key), 0) + 1
            merged.append((d, -neg_sv, r_idx, 1))

        # Pass 3 (tier 2 confident below-rel_floor -> tier 3 weak/low-evidence tail) if slots still remain
        for row_tier, neg_sv, _, r_idx, d in rem_weak:
            if len(merged) >= cap:
                break
            sig = cls._doc_dedupe_key(d)
            if sig in picked_keys:
                continue
            picked_keys.add(sig)
            merged.append((d, -neg_sv, r_idx, row_tier))

        merged.sort(key=lambda t: (t[3], -t[1], t[2]))
        return [d for d, _, _, _ in merged[:cap]]

    @staticmethod
    def _split_identifier_segments_linear(token: str) -> list[str]:
        """Split a snake_case / camelCase technical identifier into lowercase whole segments linearly."""
        segs: list[str] = []
        buf: list[str] = []
        for idx, ch in enumerate(token):
            if ch in ("_", "-"):
                if buf:
                    segs.append("".join(buf).lower())
                    buf.clear()
            elif ch.isupper() and buf and (buf[-1].islower() or (idx + 1 < len(token) and token[idx + 1].islower())):
                segs.append("".join(buf).lower())
                buf = [ch]
            else:
                buf.append(ch)
        if buf:
            segs.append("".join(buf).lower())
        return segs

    _BRIDGE_STOPWORDS: frozenset[str] = frozenset({
        "about", "above", "after", "again", "against", "also", "always", "another", "back",
        "because", "been", "before", "being", "below", "between", "both", "could", "does",
        "doing", "down", "during", "each", "either", "every", "first", "from", "have", "having",
        "here", "into", "just", "like", "make", "many", "more", "most", "much", "must", "need",
        "never", "next", "none", "note", "only", "other", "over", "page", "please", "same",
        "should", "since", "some", "still", "such", "than", "that", "their", "them", "then",
        "there", "these", "they", "this", "those", "through", "time", "under", "until", "upon",
        "used", "user", "using", "very", "want", "were", "what", "when", "where", "which",
        "while", "will", "with", "within", "without", "would", "your",
    })
    _BRIDGE_SENSITIVE_SEGMENTS: frozenset[str] = frozenset({
        "secret", "secrets", "password", "passwords", "passwd", "passphrase", "passphrases",
        "passcode", "passcodes", "pass", "pwd", "apikey", "bearer", "token", "tokens",
        "private", "credential", "credentials", "redacted", "memory", "ssn", "cvv", "pin",
        "login", "auth", "key", "keys",
    })
    _BRIDGE_SENSITIVE_CUE_WORDS: frozenset[str] = frozenset({
        "pass", "passes", "password", "passwords", "passphrase", "passphrases",
        "passcode", "passcodes", "passwd", "pwd", "pw", "psk", "otp", "pincode", "pincodes",
        "seedphrase", "seedphrases", "mnemonic", "login", "logins", "creds",
        "secret", "secrets", "token", "tokens", "apikey", "key", "keys",
        "credential", "credentials", "redacted", "contact", "email", "emails",
        "phone", "phones", "ssn", "card", "cards", "cvv", "pin", "pins",
        "username", "usernames", "account", "accounts",
        "patient", "diagnosis", "diagnosed", "medical", "private",
        "비밀번호", "패스워드", "비번", "암호", "주민번호", "계좌번호", "인증번호", "카드번호",
        "보안코드", "접속코드", "도어코드",
        "연락처", "전화번호", "이메일", "계정", "토큰", "시크릿", "니모닉", "시드",
    })
    _BRIDGE_KOREAN_SENSITIVE_PREFIXES: frozenset[str] = frozenset({
        "비밀번호", "패스워드", "비번", "암호", "주민번호", "계좌번호", "인증번호", "카드번호",
        "보안코드", "접속코드", "도어코드", "전화번호", "연락처", "이메일", "니모닉", "시드",
    })
    _BRIDGE_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
        "password", "passphrase", "passcode", "passwd", "seedphrase", "pincode", "mnemonic",
        "recoverycode", "recoveryphrase", "unlockcode", "unlockphrase", "doorcode", "gatecode",
        "accesscode", "securityanswer", "securitycode", "securityquestion",
        "verificationcode", "authcode", "mfacode", "2facode", "backupcode", "safecombination",
        "비밀번호", "패스워드", "비번", "주민번호", "계좌번호", "인증번호", "카드번호",
        "보안코드", "접속코드", "도어코드", "전화번호", "니모닉", "시드구문", "복구구문", "복구코드",
    )
    _BRIDGE_SENSITIVE_PHRASES: frozenset[tuple[str, str]] = frozenset({
        ("seed", "phrase"),
        ("seed", "word"),
        ("recovery", "phrase"),
        ("recovery", "code"),
        ("recovery", "word"),
        ("backup", "phrase"),
        ("backup", "code"),
        ("door", "code"),
        ("gate", "code"),
        ("access", "code"),
        ("unlock", "phrase"),
        ("unlock", "code"),
        ("verification", "code"),
        ("security", "code"),
        ("2fa", "code"),
        ("mfa", "code"),
        ("auth", "code"),
        ("authentication", "code"),
        ("pin", "code"),
        ("pass", "code"),
        ("secret", "code"),
        ("safe", "combination"),
        ("lock", "combination"),
        ("vault", "combination"),
        ("security", "answer"),
        ("security", "question"),
        ("secret", "phrase"),
        ("master", "key"),
        ("api", "key"),
        ("access", "key"),
        ("private", "key"),
        ("시드", "구문"),
        ("복구", "구문"),
        ("복구", "코드"),
        ("인증", "번호"),
        ("카드", "번호"),
        ("보안", "코드"),
    })
    _SHARED_VOCAB_MAX_MEMBERSHIPS: int = 500_000
    _BRIDGE_CHECKED_DOCS_MAX: int = 100_000

    @classmethod
    def _scan_bridge_candidate_tokens_linear(cls, text: str) -> list[tuple[str, str, bool]]:
        """Strictly O(L) linear scanner returning `(low_tok, orig_form, is_technical_shape)` for
        safe ASCII tokens (len 4..40, no emails/URLs/dot-hostnames, no digit-heavy tokens, no
        stopwords or sensitive segments)."""
        out: list[tuple[str, str, bool]] = []
        for raw_word in text.split():
            if "@" in raw_word or "://" in raw_word or "." in raw_word.strip(".,;:!?()[]{}<>\"'`"):
                continue
            cleaned = raw_word.strip("()[]{}<>\"'`,;:!?/.")
            if not cleaned.isascii():
                continue
            if len(cleaned) < 4 or len(cleaned) > 40:
                continue
            if not cleaned[0].isalpha():
                continue
            if not all(c.isalnum() or c in ("_", "-") for c in cleaned):
                continue
            if cleaned[0] in ("_", "-") or cleaned[-1] in ("_", "-"):
                continue
            digit_cnt = sum(1 for c in cleaned if c.isdigit())
            if digit_cnt >= 3 or (digit_cnt > 0 and digit_cnt * 4 >= len(cleaned)):
                continue
            low = cleaned.lower()
            if low in cls._BRIDGE_STOPWORDS:
                continue
            segments = cls._split_identifier_segments_linear(cleaned)
            if any(seg in cls._BRIDGE_SENSITIVE_SEGMENTS for seg in segments):
                continue
            has_sep = ("_" in cleaned) or ("-" in cleaned)
            has_lower = any(c.islower() for c in cleaned)
            has_inner_upper = any(c.isupper() for c in cleaned[1:])
            is_tech = (has_sep and has_lower) or ((not has_sep) and has_lower and has_inner_upper and cleaned[0].islower())
            out.append((low, cleaned, is_tech))
        return out

    def _index_shared_vocab_doc(self, text: str, doc_key: str | None = None) -> None:
        """Index bounded, deduplicated, canonical public-corpus tokens from acknowledged,
        redacted shared-mind documents so 2-hop bridging emits ONLY canonical shared terms."""
        if not text:
            return
        safe = _redact_raw_credentials(_sanitize_utf8(text))
        if len(safe) > 32_000:
            safe = safe[:32_000]
        scanned = self._scan_bridge_candidate_tokens_linear(safe)
        if not scanned:
            return
        eff_key = (
            doc_key.strip()
            if isinstance(doc_key, str) and doc_key.strip()
            else f"sha:{hashlib.sha256(safe.encode('utf-8')).hexdigest()[:24]}"
        )
        seen_for_doc = self._shared_vocab_doc_terms.get(eff_key)
        if seen_for_doc is None:
            if (
                len(self._shared_vocab_doc_terms) >= 50_000
                or self._shared_vocab_memberships >= self._SHARED_VOCAB_MAX_MEMBERSHIPS
            ):
                return
            seen_for_doc = set()
            self._shared_vocab_doc_terms[eff_key] = seen_for_doc
            self._shared_doc_count = len(self._shared_vocab_doc_terms)
        for low, orig_form, _ in scanned:
            if self._shared_vocab_memberships >= self._SHARED_VOCAB_MAX_MEMBERSHIPS:
                break
            if low in seen_for_doc or len(seen_for_doc) >= 2_000:
                continue
            if low in self._shared_vocab_df:
                seen_for_doc.add(low)
                self._shared_vocab_memberships += 1
                self._shared_vocab_df[low] += 1
            elif len(self._shared_vocab_df) < 100_000:
                seen_for_doc.add(low)
                self._shared_vocab_memberships += 1
                self._shared_vocab_df[low] = 1
                self._shared_vocab_canonical[low] = orig_form

    def _index_accepted_shared_items(self, accepted_items: list[dict[str, Any]]) -> None:
        """Index shared vocabulary strictly AFTER the gateway acknowledges ingest."""
        for it in accepted_items:
            content = it.get("content")
            if not isinstance(content, str) or not content:
                continue
            meta = it.get("metadata")
            raw_doc_id = meta.get("docId") if isinstance(meta, dict) else None
            self._index_shared_vocab_doc(content, doc_key=str(raw_doc_id) if raw_doc_id else None)

    def _record_user_doc_bridge_safety(self, user_id: str, doc_id: str, *text_parts: str) -> None:
        """Record a sticky document-level bridge safety decision over the full unchunked user
        document BEFORE splitting, so a sensitive cue in chunk 0 suppresses bridging from chunk 1+."""
        clean_uid = user_id.strip()
        clean_doc_id = doc_id.strip()
        if not clean_uid or not clean_doc_id:
            return
        combined = "\n".join(p for p in text_parts if p)
        is_safe = (
            len(combined) <= 64_000
            and not self._text_has_sensitive_cue_linear(combined)
            and not self._text_has_sensitive_cue_linear(_redact_raw_credentials(combined))
        )
        key = (clean_uid, clean_doc_id)
        prev = self._bridge_checked_user_docs.get(key)
        if prev is False or not is_safe:
            if key in self._bridge_checked_user_docs or len(self._bridge_checked_user_docs) < self._BRIDGE_CHECKED_DOCS_MAX:
                self._bridge_checked_user_docs[key] = False
        elif prev is None and len(self._bridge_checked_user_docs) < self._BRIDGE_CHECKED_DOCS_MAX:
            self._bridge_checked_user_docs[key] = True

    @classmethod
    def _text_has_sensitive_cue_linear(cls, text: str) -> bool:
        """O(L) linear heuristic English/Korean sensitive-cue detector across a user document or hit.

        Normalizes with NFKC and strips Unicode format/zero-width characters (`Cf`) before splitting
        on non-alphanumeric boundaries, checking whole words, camelCase segments, distinctive
        substrings (`password`, `passphrase`, `seedphrase`, `비밀번호`, `비번`, etc.), Korean
        prefixes, and two-word phrases (`seed phrase`, `recovery code`, etc.). Short ambiguous words
        (`pin`, `key`, `pw`, `pass`) match only as whole tokens or identifier segments.
        """
        norm = unicodedata.normalize("NFKC", text)
        if any(unicodedata.category(ch) == "Cf" for ch in norm):
            norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Cf")
        n = len(norm)
        i = 0
        prev_seg = ""
        prev_norm = ""
        while i < n:
            if not norm[i].isalnum():
                i += 1
                continue
            j = i + 1
            while j < n and norm[j].isalnum():
                j += 1
            tok = norm[i:j]
            low = tok.lower()
            if low in cls._BRIDGE_SENSITIVE_CUE_WORDS:
                return True
            if any(sub in low for sub in cls._BRIDGE_SENSITIVE_SUBSTRINGS):
                return True
            if any(low.startswith(pref) for pref in cls._BRIDGE_KOREAN_SENSITIVE_PREFIXES):
                return True
            for seg in cls._split_identifier_segments_linear(tok):
                if seg in cls._BRIDGE_SENSITIVE_CUE_WORDS:
                    return True
                seg_norm = (
                    seg[:-1]
                    if seg.isascii() and len(seg) > 3 and seg.endswith("s") and not seg.endswith("ss")
                    else seg
                )
                if prev_seg and (
                    (prev_seg, seg) in cls._BRIDGE_SENSITIVE_PHRASES
                    or (prev_norm, seg_norm) in cls._BRIDGE_SENSITIVE_PHRASES
                ):
                    return True
                prev_seg = seg
                prev_norm = seg_norm
            i = j
        return False

    @classmethod
    def _extract_cross_store_bridge_terms_linear(
        cls,
        user_hits: list[tuple[Document, float | None]],
        query: str,
        max_terms: int = 8,
        *,
        shared_vocab: dict[str, int] | set[str] | frozenset[str] | None = None,
        shared_doc_count: int = 0,
        shared_canonical: dict[str, str] | None = None,
        checked_user_docs: dict[tuple[str, str], bool] | None = None,
        user_id: str | None = None,
    ) -> list[str]:
        """Strictly O(L) zero-LLM extractor for 2-hop cross-store query bridging.

        Guards: returns `[]` unless `shared_vocab` (terms already ingested into the public/shared
        corpus) is supplied; emits ONLY canonical tokens present in `shared_vocab`; requires a
        verified document-level safety decision (`checked_user_docs`) when supplied so split chunks
        whose full source was unchecked or sensitive are skipped; skips hits matching heuristic
        sensitive cues or exceeding 64k chars; and scrubs all hit IDs before truncation.
        """
        if not shared_vocab:
            return []
        q_low = _sanitize_utf8(query).lower()
        q_words: set[str] = set()
        buf: list[str] = []
        for ch in q_low:
            if ch.isalnum() or ch in ("_", "-"):
                buf.append(ch)
            else:
                if buf:
                    q_words.add("".join(buf).strip("-_"))
                    buf.clear()
        if buf:
            q_words.add("".join(buf).strip("-_"))

        # Scrub FULL text against ALL IDs/source_ids across ALL user_hits before truncating
        all_ids: list[str] = []
        for d, _ in user_hits:
            if d.id:
                all_ids.append(d.id)
            for sid in d.source_ids or ():
                if sid:
                    all_ids.append(sid)
        combined_id_doc = Document(id=all_ids[0] if all_ids else "u", content="", source_ids=all_ids)
        bridge_tokens = cls._collect_doc_scrub_tokens(combined_id_doc)
        bridge_ac = cls._build_id_scrub_ac(bridge_tokens) if bridge_tokens else None

        max_shared_df = max(2, int(shared_doc_count * 0.35)) if shared_doc_count >= 4 else 0
        token_scores: dict[str, tuple[int, int, str]] = {}
        for hit_idx, (doc, _) in enumerate(user_hits[:3], start=1):
            if checked_user_docs is not None:
                eff_uid = (user_id or doc.user_id or "").strip()
                doc_key_id = _sanitize_utf8(doc.id).strip() if doc.id else ""
                if not eff_uid or not doc_key_id or checked_user_docs.get((eff_uid, doc_key_id)) is not True:
                    continue
                if any(
                    checked_user_docs.get((eff_uid, _sanitize_utf8(sid).strip())) is False
                    for sid in (doc.source_ids or ())
                    if sid
                ):
                    continue
            raw_content = _sanitize_utf8(doc.content)
            if len(raw_content) > 64_000:
                continue
            full_scrubbed = (
                cls._sanitize_llm_context_text(raw_content, combined_id_doc, hit_idx, prebuilt_ac=bridge_ac)
                if bridge_ac is not None
                else _redact_raw_credentials(raw_content)
            )
            if cls._text_has_sensitive_cue_linear(raw_content) or cls._text_has_sensitive_cue_linear(full_scrubbed):
                continue

            seen_in_doc: set[str] = set()
            for low_tok, cleaned_word, is_tech in cls._scan_bridge_candidate_tokens_linear(full_scrubbed[:3_000]):
                if low_tok in q_words or low_tok in seen_in_doc:
                    continue
                if low_tok not in shared_vocab:
                    continue
                if isinstance(shared_vocab, dict) and max_shared_df > 0:
                    if shared_vocab[low_tok] > max_shared_df:
                        continue
                seen_in_doc.add(low_tok)
                # Always emit the canonical shared-corpus spelling (never private user casing)
                canonical_form = shared_canonical.get(low_tok, low_tok) if shared_canonical else low_tok
                weight = 5 if is_tech else 3
                if isinstance(shared_vocab, dict) and shared_vocab[low_tok] <= 2:
                    weight += 1
                prev_w, prev_rank, prev_form = token_scores.get(low_tok, (0, hit_idx, canonical_form))
                token_scores[low_tok] = (prev_w + weight, min(prev_rank, hit_idx), prev_form)

        ranked = sorted(token_scores.values(), key=lambda t: (-t[0], t[1], -len(t[2])))
        out: list[str] = []
        total_chars = 0
        for _, _, form in ranked:
            if len(out) >= max_terms:
                break
            if total_chars + len(form) + 1 > 160:
                break
            out.append(form)
            total_chars += len(form) + 1
        return out

    @classmethod
    def _fuse_same_mind_hits_rrf(
        cls,
        primary_hits: list[tuple[Document, float | None]],
        secondary_hits: list[tuple[Document, float | None]],
        k: int,
        *,
        weak_doc_ids: set[int] | frozenset[int] | None = None,
    ) -> list[tuple[Document, float | None]]:
        """Fuse two retrieval passes over the same mind with RRF rank order while preserving
        each hit's best confident original score so downstream score comparisons (e.g. k=1) stay calibrated."""
        rrf_k = 12.0
        rrf_scores: dict[tuple[str, str], float] = {}
        best_raw: dict[tuple[str, str], float | None] = {}
        best_conf: dict[tuple[str, str], bool] = {}
        doc_by_key: dict[tuple[str, str], Document] = {}
        for weight, hits in ((1.0, primary_hits), (0.85, secondary_hits)):
            seen_in_pass: set[tuple[str, str]] = set()
            unique_rank = 0
            for doc, raw_sc in hits:
                sig = cls._doc_dedupe_key(doc)
                is_conf = (weak_doc_ids is None or id(doc) not in weak_doc_ids) and (
                    raw_sc is None or raw_sc >= 0.05
                )
                if sig not in doc_by_key:
                    doc_by_key[sig] = doc
                    best_raw[sig] = raw_sc
                    best_conf[sig] = is_conf
                else:
                    prev_sc = best_raw.get(sig)
                    cand_q = (is_conf, float(raw_sc) if raw_sc is not None else -1.0)
                    prev_q = (best_conf[sig], float(prev_sc) if prev_sc is not None else -1.0)
                    if cand_q > prev_q:
                        doc_by_key[sig] = doc
                        best_raw[sig] = raw_sc
                        best_conf[sig] = is_conf
                if sig not in seen_in_pass:
                    seen_in_pass.add(sig)
                    rrf_scores[sig] = rrf_scores.get(sig, 0.0) + weight / (rrf_k + unique_rank + 1.0)
                    unique_rank += 1
        ordered = sorted(rrf_scores.items(), key=lambda kv: -kv[1])[: max(1, int(k))]
        return [(doc_by_key[sig], best_raw.get(sig)) for sig, _ in ordered]

    @classmethod
    def _doc_source_key(cls, doc: Document) -> tuple[bool, str, str]:
        """Source-qualified key `(is_shared, doc_id, content)` so weak hits in one mind never suppress confident hits in the other."""
        doc_id, content = cls._doc_dedupe_key(doc)
        return (doc.user_id is None, doc_id, content)

    @classmethod
    def _build_llm_raw_response(
        cls,
        docs: list[Document],
        *,
        total_matches: int,
        truncated: bool,
        max_tokens: int | None = None,
        max_items: int | None = None,
        primary_count: int | None = None,
        summary_fallback_doc_ids: set[int] | None = None,
        weak_doc_keys: set[tuple[bool, str, str]] | frozenset[tuple[bool, str, str]] | None = None,
    ) -> tuple[dict[str, Any] | None, bool, bool]:
        """Build a neutral, ID-free memory payload for AMB datasets that serialize `_raw_response`.

        Applies serialized JSON limits (including wrapper, separators, flags, and `ensure_ascii=True` escapes)
        ONLY to the LLM payload so retrieval-only `docs` are never dropped. Returns
        `(payload_or_none, truncated_by_max_tokens, truncated_by_payload_cap)`.
        """
        log = logging.getLogger(__name__)
        trunc_tok = bool(truncated)
        trunc_cap = False
        if not docs:
            if trunc_tok:
                log.warning(
                    "AME retrieve truncated all %d match(es) under token budget; returning None raw_response.",
                    total_matches,
                )
            return None, trunc_tok, trunc_cap

        fallback_ids = summary_fallback_doc_ids or set()
        weak_set = weak_doc_keys or frozenset()
        max_json_chars = cls._max_raw_response_json_chars()
        cap_items = len(docs) if max_items is None else max(0, int(max_items))
        p_end = min(len(docs), len(docs) if primary_count is None else max(0, int(primary_count)))
        base_chars = len('{"memories": []}')
        tok_flag_chars = len(', "truncatedByMaxTokens": true')
        cap_flag_chars = len(', "truncatedByPayloadCap": true')

        # Prioritize one fitting CONFIDENT doc from each source when k>=2 and both sources have confident hits,
        # then pack primary docs (confident -> weak) before backfill docs (confident -> weak).
        confident_user_idxs = [
            idx_c
            for idx_c, d_c in enumerate(docs)
            if d_c.user_id is not None and cls._doc_source_key(d_c) not in weak_set
        ]
        confident_shared_idxs = [
            idx_c
            for idx_c, d_c in enumerate(docs)
            if d_c.user_id is None and cls._doc_source_key(d_c) not in weak_set
        ]
        want_both_sources = cap_items >= 2 and bool(confident_user_idxs) and bool(confident_shared_idxs)
        # Cache per-doc serialized entry sizes across passes so fallback/pair checks never
        # repeatedly rebuild or re-serialize the same entries (1 build/doc when memory-1 is absent).
        size_cache: dict[tuple[int, int], tuple[int, int]] = {}
        pos1_entry_cache: dict[int, dict[str, Any]] = {}
        has_idx_scrub_cache: dict[int, bool] = {}

        def _entry_size(d_idx: int, pos: int) -> tuple[int, int]:
            digits = len(str(pos))
            base = size_cache.get((d_idx, 1))
            if base is None:
                d_obj = docs[d_idx]
                entry1 = cls._build_llm_entry(d_obj, 1, scrub_text=(id(d_obj) in fallback_ids))
                pos1_entry_cache[d_idx] = entry1
                has_idx_scrub_cache[d_idx] = any(
                    "memory-1" in str(v) for k, v in entry1.items() if k != "memory"
                )
                base = (
                    _estimate_passage_tokens_linear(str(entry1.get("text", ""))),
                    len(json.dumps(entry1, ensure_ascii=True)),
                )
                size_cache[(d_idx, 1)] = base
            if digits == 1 or not has_idx_scrub_cache[d_idx]:
                return base[0], base[1] + (digits - 1)
            key = (d_idx, digits)
            cached = size_cache.get(key)
            if cached is not None:
                return cached
            d_obj = docs[d_idx]
            entry = cls._build_llm_entry(d_obj, 10 ** (digits - 1), scrub_text=(id(d_obj) in fallback_ids))
            metrics = (
                _estimate_passage_tokens_linear(str(entry.get("text", ""))),
                len(json.dumps(entry, ensure_ascii=True)),
            )
            size_cache[key] = metrics
            return metrics

        def _pack(t_tok: bool, t_cap: bool) -> tuple[list[int], int, bool, bool]:
            flag_chars = (tok_flag_chars if t_tok else 0) + (cap_flag_chars if t_cap else 0)
            out_tok, out_cap = t_tok, t_cap
            picked_indices: list[int] = []
            picked_set: set[int] = set()

            def _measure_sizes(indices: list[int]) -> tuple[int, int]:
                ordered = sorted(indices)
                c_toks = 0
                c_chars = base_chars
                for pos, d_idx in enumerate(ordered, start=1):
                    e_toks, e_chars = _entry_size(d_idx, pos)
                    c_toks += e_toks
                    c_chars += e_chars + (2 if pos > 1 else 0)
                return c_toks, c_chars + flag_chars

            def _fits(c_toks: int, total_chars: int) -> tuple[bool, bool, bool]:
                tok_over = max_tokens is not None and (c_toks > max_tokens or max(1, (total_chars + 3) // 4) > max_tokens)
                cap_over = total_chars > max_json_chars
                return (not tok_over and not cap_over), tok_over, cap_over

            # Exact primary parity fast path: when ALL primary docs fit within cap_items, max_tokens,
            # and max_json_chars, return them verbatim in rank order (no silent backfill or source swaps).
            primary_idxs = list(range(min(p_end, cap_items)))
            if primary_idxs:
                pt_all, pc_all = _measure_sizes(primary_idxs)
                ok_all, _, _ = _fits(pt_all, pc_all)
                if ok_all:
                    return primary_idxs, pc_all, out_tok, out_cap

            if want_both_sources:
                # Pre-filter individually fitting confident candidates for O(U+S) fast path, then select best joint pair
                # preferring pairs within primary docs (`< p_end`) before consulting backfill candidates.
                fit_users: list[tuple[int, int, int]] = []
                for u_i in confident_user_idxs:
                    ut, uc = _measure_sizes([u_i])
                    ok, to, co = _fits(ut, uc)
                    if ok:
                        fit_users.append((u_i, ut, uc))
                    else:
                        out_tok = out_tok or to
                        out_cap = out_cap or co
                fit_shared: list[tuple[int, int, int]] = []
                for s_i in confident_shared_idxs:
                    st, sc = _measure_sizes([s_i])
                    ok, to, co = _fits(st, sc)
                    if ok:
                        fit_shared.append((s_i, st, sc))
                    else:
                        out_tok = out_tok or to
                        out_cap = out_cap or co
                best_pair: tuple[int, int] | None = None
                for primary_only in (True, False):
                    for u_i, _, _ in fit_users:
                        if primary_only and u_i >= p_end:
                            continue
                        for s_i, _, _ in fit_shared:
                            if primary_only and s_i >= p_end:
                                continue
                            if not primary_only and u_i < p_end and s_i < p_end:
                                continue
                            pt, pc = _measure_sizes([u_i, s_i])
                            ok, to, co = _fits(pt, pc)
                            if ok:
                                best_pair = (u_i, s_i)
                                break
                            out_tok = out_tok or to
                            out_cap = out_cap or co
                        if best_pair is not None:
                            break
                    if best_pair is not None:
                        break
                if best_pair is not None:
                    picked_indices.extend(best_pair)
                    picked_set.update(best_pair)

            # Pack primary `k` docs first (confident -> weak) so payload matches returned `docs` with no budget
            # pressure, then backfill leftover slots (confident -> weak) ONLY if primary docs were skipped.
            for range_start, range_end, allow_weak in (
                (0, p_end, False),
                (0, p_end, True),
                (p_end, len(docs), False),
                (p_end, len(docs), True),
            ):
                for idx_c in range(range_start, range_end):
                    if len(picked_indices) >= cap_items:
                        break
                    if idx_c in picked_set:
                        continue
                    is_weak = cls._doc_source_key(docs[idx_c]) in weak_set
                    if is_weak != allow_weak:
                        continue
                    ct, cc = _measure_sizes([*picked_indices, idx_c])
                    ok, to, co = _fits(ct, cc)
                    if ok:
                        picked_indices.append(idx_c)
                        picked_set.add(idx_c)
                    else:
                        out_tok = out_tok or to
                        out_cap = out_cap or co

            _, total_chars = _measure_sizes(picked_indices)
            return picked_indices, total_chars, out_tok, out_cap

        # Monotonic fixed-point repack (max 3 passes since trunc_tok/trunc_cap only move False -> True).
        final_picked: list[int] = []
        final_len = base_chars
        for _ in range(3):
            final_picked, final_len, new_tok, new_cap = _pack(trunc_tok, trunc_cap)
            if (new_tok, new_cap) == (trunc_tok, trunc_cap):
                break
            trunc_tok, trunc_cap = new_tok, new_cap

        memories: list[dict[str, Any]] = []
        for pos, d_idx in enumerate(sorted(final_picked), start=1):
            if pos == 1 and d_idx in pos1_entry_cache:
                memories.append(pos1_entry_cache[d_idx])
            else:
                d_obj = docs[d_idx]
                memories.append(cls._build_llm_entry(d_obj, pos, scrub_text=(id(d_obj) in fallback_ids)))

        if trunc_tok or trunc_cap:
            log.warning(
                "AME retrieve payload capped: kept=%d/%d (totalMatches=%d, max_tokens=%s, truncTok=%s, truncCap=%s, chars=%d/%d).",
                len(memories),
                len(docs),
                total_matches,
                max_tokens,
                trunc_tok,
                trunc_cap,
                final_len,
                max_json_chars,
            )
        if not memories:
            return None, trunc_tok, trunc_cap
        payload: dict[str, Any] = {"memories": memories}
        if trunc_tok:
            payload["truncatedByMaxTokens"] = True
        if trunc_cap:
            payload["truncatedByPayloadCap"] = True
        return payload, trunc_tok, trunc_cap

    def _retrieve_with_meta(
        self,
        query: str,
        k: int = 10,
        user_id: str | None = None,
        query_timestamp: str | None = None,
        filters: Any | None = None,
        *,
        build_payload: bool = True,
        default_max_tokens: int | None = None,
        enable_cross_store_bridge: bool = False,
    ) -> tuple[list[Document], dict[str, Any] | None, dict[str, Any]]:
        self._ensure_initialized()
        tag_filters, filter_max_tokens = _translate_filters(filters)
        max_tokens = filter_max_tokens if filter_max_tokens is not None else default_max_tokens
        validated_uid = _validate_user_id(user_id)
        if validated_uid is None:
            if not self._shared_mind_id:
                return [], None, {"mindId": None, "totalMatches": 0, "resultCount": 0}
            hits, meta = self._search_mind(
                self._shared_mind_id, query, k, None, query_timestamp, tag_filters, max_tokens
            )
            fallback_ids: set[int] = meta.pop("_summary_fallback_doc_ids", set())
            meta.pop("_weak_doc_ids", None)
            single_weak_raw: set[tuple[str, str]] = set(meta.pop("_weak_doc_keys", set()))
            docs = [d for d, _ in hits]
            single_weak: set[tuple[bool, str, str]] = (
                {self._doc_source_key(d) for d in docs}
                if meta.get("lowEvidence")
                else {(True, k[0], k[1]) for k in single_weak_raw}
            )
            trunc_tok = bool(meta.get("truncatedByMaxTokens"))
            trunc_cap = False
            payload = None
            if build_payload:
                payload, trunc_tok, trunc_cap = self._build_llm_raw_response(
                    docs,
                    total_matches=meta["totalMatches"],
                    truncated=trunc_tok,
                    max_tokens=max_tokens,
                    summary_fallback_doc_ids=fallback_ids,
                    weak_doc_keys=single_weak or None,
                )
            compact_meta: dict[str, Any] = {
                "mindId": self._shared_mind_id,
                "totalMatches": meta["totalMatches"],
                "resultCount": len(docs),
            }
            if trunc_tok:
                compact_meta["truncatedByMaxTokens"] = True
            if trunc_cap:
                compact_meta["truncatedByPayloadCap"] = True
            if meta.get("lowEvidence") or (
                bool(docs) and all(self._doc_source_key(d) in single_weak for d in docs)
            ):
                compact_meta["lowEvidence"] = True
            if fallback_ids:
                compact_meta["_summary_fallback_doc_ids"] = fallback_ids
            return docs, payload, compact_meta

        user_mind_id = self._minds_by_user.get(validated_uid)
        shared_mind_id = self._shared_mind_id
        if not user_mind_id and not shared_mind_id:
            return [], None, {"mindId": None, "totalMatches": 0, "resultCount": 0}
        if user_mind_id and not shared_mind_id:
            hits, meta = self._search_mind(
                user_mind_id, query, k, validated_uid, query_timestamp, tag_filters, max_tokens
            )
            fallback_ids = meta.pop("_summary_fallback_doc_ids", set())
            meta.pop("_weak_doc_ids", None)
            single_weak_raw = set(meta.pop("_weak_doc_keys", set()))
            docs = [d for d, _ in hits]
            single_weak = (
                {self._doc_source_key(d) for d in docs}
                if meta.get("lowEvidence")
                else {(d.user_id is None, *self._doc_dedupe_key(d)) for d in docs if self._doc_dedupe_key(d) in single_weak_raw}
            )
            trunc_tok = bool(meta.get("truncatedByMaxTokens"))
            trunc_cap = False
            payload = None
            if build_payload:
                payload, trunc_tok, trunc_cap = self._build_llm_raw_response(
                    docs,
                    total_matches=meta["totalMatches"],
                    truncated=trunc_tok,
                    max_tokens=max_tokens,
                    summary_fallback_doc_ids=fallback_ids,
                    weak_doc_keys=single_weak or None,
                )
            compact_meta = {
                "mindId": user_mind_id,
                "totalMatches": meta["totalMatches"],
                "resultCount": len(docs),
            }
            if trunc_tok:
                compact_meta["truncatedByMaxTokens"] = True
            if trunc_cap:
                compact_meta["truncatedByPayloadCap"] = True
            if meta.get("lowEvidence") or (
                bool(docs) and all(self._doc_source_key(d) in single_weak for d in docs)
            ):
                compact_meta["lowEvidence"] = True
            if fallback_ids:
                compact_meta["_summary_fallback_doc_ids"] = fallback_ids
            return docs, payload, compact_meta
        if not user_mind_id and shared_mind_id:
            hits, meta = self._search_mind(
                shared_mind_id, query, k, None, query_timestamp, tag_filters, max_tokens
            )
            fallback_ids = meta.pop("_summary_fallback_doc_ids", set())
            meta.pop("_weak_doc_ids", None)
            single_weak_raw = set(meta.pop("_weak_doc_keys", set()))
            docs = [d for d, _ in hits]
            single_weak = (
                {self._doc_source_key(d) for d in docs}
                if meta.get("lowEvidence")
                else {(d.user_id is None, *self._doc_dedupe_key(d)) for d in docs if self._doc_dedupe_key(d) in single_weak_raw}
            )
            trunc_tok = bool(meta.get("truncatedByMaxTokens"))
            trunc_cap = False
            payload = None
            if build_payload:
                payload, trunc_tok, trunc_cap = self._build_llm_raw_response(
                    docs,
                    total_matches=meta["totalMatches"],
                    truncated=trunc_tok,
                    max_tokens=max_tokens,
                    summary_fallback_doc_ids=fallback_ids,
                    weak_doc_keys=single_weak or None,
                )
            compact_meta = {
                "mindId": shared_mind_id,
                "totalMatches": meta["totalMatches"],
                "resultCount": len(docs),
            }
            if trunc_tok:
                compact_meta["truncatedByMaxTokens"] = True
            if trunc_cap:
                compact_meta["truncatedByPayloadCap"] = True
            if meta.get("lowEvidence") or (
                bool(docs) and all(self._doc_source_key(d) in single_weak for d in docs)
            ):
                compact_meta["lowEvidence"] = True
            if fallback_ids:
                compact_meta["_summary_fallback_doc_ids"] = fallback_ids
            return docs, payload, compact_meta

        assert user_mind_id is not None and shared_mind_id is not None
        user_hits, user_meta = self._search_mind(
            user_mind_id, query, k, validated_uid, query_timestamp, tag_filters, max_tokens
        )
        shared_hits, shared_meta = self._search_mind(
            shared_mind_id, query, k, None, query_timestamp, tag_filters, max_tokens
        )
        fallback_ids = set(user_meta.pop("_summary_fallback_doc_ids", set())) | set(
            shared_meta.pop("_summary_fallback_doc_ids", set())
        )
        user_weak_ids: set[int] = set(user_meta.pop("_weak_doc_ids", set()))
        primary_shared_weak_ids: set[int] = set(shared_meta.pop("_weak_doc_ids", set()))
        user_weak_keys: set[tuple[str, str]] = set(user_meta.pop("_weak_doc_keys", set()))
        primary_shared_weak: set[tuple[str, str]] = set(shared_meta.pop("_weak_doc_keys", set()))
        bridge_used = False
        primary_s_low = bool(shared_meta.get("lowEvidence")) or len(shared_hits) == 0
        s_low_ev = primary_s_low
        if primary_s_low:
            primary_shared_weak |= {self._doc_dedupe_key(d) for d, _ in shared_hits}
            primary_shared_weak_ids |= {id(d) for d, _ in shared_hits}
        shared_weak_keys: set[tuple[str, str]] | None = (
            primary_shared_weak if (primary_shared_weak and not primary_s_low) else None
        )
        shared_weak_ids: set[int] = set(primary_shared_weak_ids)
        u_low_ev = bool(user_meta.get("lowEvidence")) or len(user_hits) == 0
        confident_user_hits_for_bridge = (
            []
            if u_low_ev
            else [
                pair
                for pair in user_hits
                if id(pair[0]) not in user_weak_ids
                and self._doc_dedupe_key(pair[0]) not in user_weak_keys
                and isinstance(pair[1], (int, float))
                and not isinstance(pair[1], bool)
                and math.isfinite(float(pair[1]))
                and float(pair[1]) >= 0.05
            ]
        )
        if enable_cross_store_bridge and confident_user_hits_for_bridge and self._shared_vocab_df:
            bridge_terms = self._extract_cross_store_bridge_terms_linear(
                confident_user_hits_for_bridge,
                query,
                max_terms=8,
                shared_vocab=self._shared_vocab_df,
                shared_doc_count=self._shared_doc_count,
                shared_canonical=self._shared_vocab_canonical,
                checked_user_docs=self._bridge_checked_user_docs,
                user_id=validated_uid,
            )
            if bridge_terms:
                bridge_suffix = " ".join(bridge_terms)
                base_q = _sanitize_utf8(query).strip()
                # Reserve space inside the server's 4,000 UTF-16 code-unit query limit so bridge terms
                # are never rejected or truncated away even when the query contains emoji surrogate pairs.
                max_base_units = 4_000 - _utf16_len(bridge_suffix) - 1
                if max_base_units >= 16:
                    if _utf16_len(base_q) > max_base_units:
                        clamped = _clamp_utf16(base_q, max_base_units)
                        cut_q = clamped.rfind(" ")
                        base_q = clamped[:cut_q].rstrip() if cut_q >= 16 else clamped.rstrip()
                    bridged_query = f"{base_q} {bridge_suffix}".strip()
                    try:
                        bridged_hits, bridged_meta = self._search_mind(
                            shared_mind_id, bridged_query, k, None, query_timestamp, tag_filters, max_tokens
                        )
                    except Exception as exc:
                        if any(marker in str(exc) for marker in _FAIL_CLOSED_MARKERS):
                            raise
                        _LOG.warning("AME optional 2-hop cross-store bridge failed gracefully: %s", exc)
                        bridged_hits, bridged_meta = [], {}
                    fallback_ids |= set(bridged_meta.pop("_summary_fallback_doc_ids", set()))
                    bridged_weak_ids: set[int] = set(bridged_meta.pop("_weak_doc_ids", set()))
                    bridged_weak: set[tuple[str, str]] = set(bridged_meta.pop("_weak_doc_keys", set()))
                    bridged_low = bool(bridged_meta.get("lowEvidence")) or len(bridged_hits) == 0
                    if bridged_hits:
                        if bridged_low and not primary_s_low:
                            # Never let low-evidence bridge noise dilute confident primary shared hits.
                            pass
                        elif primary_s_low and not bridged_low:
                            # Prefer confident bridged hits strictly ahead of low-evidence primary hits,
                            # while keeping non-bridged weak primary hits AND sub-floor bridge tail hits
                            # marked weak so ONLY confident bridge hits claim reserved shared floor slots.
                            bridged_keys = {self._doc_dedupe_key(pair[0]) for pair in bridged_hits}
                            primary_keys = {self._doc_dedupe_key(pair[0]) for pair in shared_hits}
                            weak_combined = (primary_keys - bridged_keys) | bridged_weak
                            shared_weak_keys = weak_combined or None
                            shared_weak_ids = primary_shared_weak_ids | bridged_weak_ids
                            best_s_by_sig: dict[
                                tuple[str, str],
                                tuple[tuple[bool, float, int], tuple[Document, float | None], int],
                            ] = {}
                            for idx_b, pair in enumerate((*bridged_hits, *shared_hits)):
                                doc_b, sc_b = pair
                                sig = self._doc_dedupe_key(doc_b)
                                is_conf_b = (id(doc_b) not in shared_weak_ids) and (
                                    sc_b is None or float(sc_b) >= 0.05
                                )
                                q_b = (is_conf_b, float(sc_b) if sc_b is not None else -1.0, -idx_b)
                                prev_b = best_s_by_sig.get(sig)
                                if prev_b is None or q_b > prev_b[0]:
                                    best_s_by_sig[sig] = (q_b, pair, idx_b)
                            shared_hits = [
                                item[1] for item in sorted(best_s_by_sig.values(), key=lambda x: x[2])
                            ]
                            bridge_used = True
                            s_low_ev = False
                            shared_meta.pop("lowEvidence", None)
                            shared_meta["totalMatches"] = max(
                                int(shared_meta.get("totalMatches") or 0),
                                int(bridged_meta.get("totalMatches") or 0),
                                len(shared_hits),
                            )
                        else:
                            # Equal confidence: fuse full union so _merge_scored_docs performs final k cutting.
                            primary_keys = {self._doc_dedupe_key(pair[0]) for pair in shared_hits}
                            bridged_keys = {self._doc_dedupe_key(pair[0]) for pair in bridged_hits}
                            combined_weak_ids = primary_shared_weak_ids | bridged_weak_ids
                            shared_weak_ids = combined_weak_ids
                            if not primary_s_low and not bridged_low:
                                confident_primary = primary_keys - primary_shared_weak
                                confident_bridged = bridged_keys - bridged_weak
                                combined_weak = (primary_shared_weak - confident_bridged) | (
                                    bridged_weak - confident_primary
                                )
                                shared_weak_keys = combined_weak or None
                            shared_hits = self._fuse_same_mind_hits_rrf(
                                shared_hits,
                                bridged_hits,
                                len(shared_hits) + len(bridged_hits),
                                weak_doc_ids=combined_weak_ids or None,
                            )
                            bridge_used = True
                            shared_meta["totalMatches"] = max(
                                int(shared_meta.get("totalMatches") or 0),
                                int(bridged_meta.get("totalMatches") or 0),
                                len(shared_hits),
                            )
        if len(shared_hits) == 0:
            s_low_ev = True
        # Preserve per-source floor in primary `k` results; append remaining ranked candidates for payload backfill only.
        k_cap = max(1, int(k))
        primary = self._merge_scored_docs(
            user_hits,
            shared_hits,
            k_cap,
            user_low_evidence=u_low_ev,
            shared_low_evidence=s_low_ev,
            user_weak_keys=user_weak_keys or None,
            shared_weak_keys=shared_weak_keys,
            user_weak_ids=user_weak_ids or None,
            shared_weak_ids=shared_weak_ids or None,
        )
        picked_keys = {self._doc_dedupe_key(d) for d in primary}
        full_candidates = self._merge_scored_docs(
            user_hits,
            shared_hits,
            max(1, len(user_hits) + len(shared_hits)),
            user_low_evidence=u_low_ev,
            shared_low_evidence=s_low_ev,
            user_weak_keys=user_weak_keys or None,
            shared_weak_keys=shared_weak_keys,
            user_weak_ids=user_weak_ids or None,
            shared_weak_ids=shared_weak_ids or None,
        )
        all_merged_docs = primary + [d for d in full_candidates if self._doc_dedupe_key(d) not in picked_keys]
        docs = primary
        locally_truncated = False
        if max_tokens is not None:
            docs, locally_truncated = self._apply_combined_token_budget(docs, max_tokens)
        trunc_tok = bool(
            user_meta.get("truncatedByMaxTokens") or shared_meta.get("truncatedByMaxTokens") or locally_truncated
        )
        trunc_cap = False
        payload = None
        combined_total_matches = max(
            int(user_meta.get("totalMatches") or 0) + int(shared_meta.get("totalMatches") or 0),
            len(all_merged_docs),
        )
        if build_payload:
            payload_weak_keys: set[tuple[bool, str, str]] = set()
            for d_m in all_merged_docs:
                sig_m = self._doc_dedupe_key(d_m)
                if d_m.user_id is not None:
                    if u_low_ev or id(d_m) in user_weak_ids or sig_m in user_weak_keys:
                        payload_weak_keys.add((False, sig_m[0], sig_m[1]))
                else:
                    if (
                        s_low_ev
                        or id(d_m) in shared_weak_ids
                        or (shared_weak_keys is not None and sig_m in shared_weak_keys)
                    ):
                        payload_weak_keys.add((True, sig_m[0], sig_m[1]))
            payload, trunc_tok, trunc_cap = self._build_llm_raw_response(
                all_merged_docs,
                total_matches=combined_total_matches,
                truncated=trunc_tok,
                max_tokens=max_tokens,
                max_items=k_cap,
                primary_count=len(primary),
                summary_fallback_doc_ids=fallback_ids,
                weak_doc_keys=payload_weak_keys or None,
            )
        compact_meta = {
            "mindId": user_mind_id,
            "sharedMindId": shared_mind_id,
            "totalMatches": combined_total_matches,
            "resultCount": len(docs),
            "userResultCount": len(user_hits),
            "sharedResultCount": len(shared_hits),
        }
        if bridge_used:
            compact_meta["crossStoreBridge"] = True

        def _is_final_doc_weak(d_obj: Document) -> bool:
            sig_f = self._doc_dedupe_key(d_obj)
            if d_obj.user_id is not None:
                return bool(u_low_ev or id(d_obj) in user_weak_ids or sig_f in user_weak_keys)
            return bool(
                s_low_ev
                or id(d_obj) in shared_weak_ids
                or (shared_weak_keys is not None and sig_f in shared_weak_keys)
            )

        if (u_low_ev and s_low_ev) or (bool(docs) and all(_is_final_doc_weak(d_obj) for d_obj in docs)):
            compact_meta["lowEvidence"] = True
        if trunc_tok:
            compact_meta["truncatedByMaxTokens"] = True
        if trunc_cap:
            compact_meta["truncatedByPayloadCap"] = True
        if fallback_ids:
            compact_meta["_summary_fallback_doc_ids"] = fallback_ids
        return docs, payload, compact_meta

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        user_id: str | None = None,
        query_timestamp: str | None = None,
        filters: Any | None = None,
    ) -> tuple[list[Document], dict[str, Any] | None]:
        explicit_k = k is not None
        effective_k = int(k) if explicit_k else _resolve_default_retrieve_top_k()
        default_max_tok = None if explicit_k else _resolve_default_rag_max_tokens()
        docs, payload, _ = self._retrieve_with_meta(
            query,
            k=effective_k,
            user_id=user_id,
            query_timestamp=query_timestamp,
            filters=filters,
            default_max_tokens=default_max_tok,
        )
        return docs, payload

    async def async_retrieve(
        self,
        query: str,
        k: int | None = None,
        user_id: str | None = None,
        query_timestamp: str | None = None,
        filters: Any | None = None,
    ) -> tuple[list[Document], dict[str, Any] | None]:
        return await asyncio.to_thread(
            self.retrieve,
            query,
            k=k,
            user_id=user_id,
            query_timestamp=query_timestamp,
            filters=filters,
        )

    def _resolve_answer_llm_and_schema(self) -> tuple[Any, Any]:
        if self._explicit_answer_llm is not None:
            try:
                from ..llm.base import Schema  # type: ignore[import-not-found]
            except ImportError:
                from dataclasses import dataclass

                @dataclass
                class Schema:  # type: ignore[no-redef]
                    properties: dict[str, Any]
                    required: list[str]

            return self._explicit_answer_llm, Schema
        from ..llm import get_answer_llm  # type: ignore[import-not-found]
        from ..llm.base import Schema  # type: ignore[import-not-found]

        return get_answer_llm(), Schema

    def direct_answer(
        self,
        query: str,
        user_id: str | None = None,
        query_timestamp: str | None = None,
    ) -> tuple[str, str, dict[str, Any] | None]:
        """Generic direct answering over retrieved AME memories (and shared corpus when present)."""
        raw_k = os.environ.get("AME_DIRECT_ANSWER_TOP_K", "").strip()
        top_k = _DEFAULT_DIRECT_ANSWER_TOP_K
        if raw_k:
            try:
                parsed_k = int(raw_k)
                if parsed_k > 0:
                    top_k = min(100, parsed_k)
            except ValueError:
                pass
        docs, _, compact_meta = self._retrieve_with_meta(
            query,
            k=top_k,
            user_id=user_id,
            query_timestamp=query_timestamp,
            build_payload=False,
            enable_cross_store_bridge=True,
        )
        fallback_ids: set[int] = compact_meta.pop("_summary_fallback_doc_ids", set())
        blocks: list[str] = []
        if compact_meta.get("lowEvidence"):
            blocks.append(
                "[Note: retrieval confidence was low across stored records; do not assume unsupported facts.]"
            )
        for idx, doc in enumerate(docs, start=1):
            source_label = "shared" if doc.user_id is None else "user"
            header_parts = [f"Document {idx}", f"source={source_label}"]
            if doc.filename:
                safe_fn = self._sanitize_llm_context_text(doc.filename, doc, idx, is_filename=True).strip()
                if safe_fn:
                    header_parts.append(f"file={safe_fn}")
            if doc.page is not None:
                header_parts.append(f"page={doc.page}")
            if doc.timestamp:
                header_parts.append(f"date={doc.timestamp}")
            if doc.context:
                safe_ctx = self._sanitize_llm_context_text(doc.context, doc, idx).strip()
                if safe_ctx:
                    header_parts.append(f"note={safe_ctx}")
            body_text = (
                self._sanitize_media_or_fallback_text(doc.content, doc, idx)
                if (id(doc) in fallback_ids or doc.content.startswith("[media:"))
                else doc.content
            )
            blocks.append(f"## {' | '.join(header_parts)}\n{body_text}")
        context_text = "\n\n".join(blocks) if blocks else "(No relevant memories or documents found.)"

        qdate_line = f"QUESTION DATE: {_sanitize_utf8(query_timestamp).strip()}\n" if (query_timestamp and _sanitize_utf8(query_timestamp).strip()) else ""
        prompt = (
            "You are answering a user's question strictly from the retrieved context below.\n"
            "Rules:\n"
            "1. Rely only on facts stated in the retrieved context; do not fabricate or assume unsupported details.\n"
            "2. Distinguish between shared authoritative documentation and user-specific notes or history.\n"
            "3. If an older conversational note conflicts with authoritative documentation, follow the documentation "
            "unless an explicit approved user-specific exception overrides it.\n"
            "4. If the retrieved context lacks the information needed to answer, say so clearly.\n\n"
            f"RETRIEVED CONTEXT:\n{context_text}\n\n"
            f"{qdate_line}"
            f"QUESTION:\n{_sanitize_utf8(query)}\n"
        )
        llm, schema_cls = self._resolve_answer_llm_and_schema()
        schema = schema_cls(
            properties={
                "reasoning": {"type": "string", "description": "Brief step-by-step grounding in the retrieved context."},
                "answer": {"type": "string", "description": "Direct, accurate final answer strictly supported by context."},
            },
            required=["reasoning", "answer"],
        )
        data = llm.generate(prompt, schema)
        if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
            raise RuntimeError(f"direct_answer LLM returned unexpected payload: {type(data).__name__}")
        answer_text = _sanitize_utf8(data["answer"]).strip()
        if not answer_text:
            raise RuntimeError("direct_answer LLM returned an empty answer")
        return answer_text, context_text, {
            "mindMeta": compact_meta,
            "answerModel": getattr(llm, "model_id", None),
        }

    async def async_direct_answer(
        self,
        query: str,
        user_id: str | None = None,
        query_timestamp: str | None = None,
    ) -> tuple[str, str, dict[str, Any] | None]:
        return await asyncio.to_thread(self.direct_answer, query, user_id=user_id, query_timestamp=query_timestamp)

    def cleanup(self) -> None:
        if not self._created_mind_ids or not self.base_url or not self._api_key:
            return
        succeeded: set[str] = set()
        failures: list[str] = []
        for mind_id in list(self._created_mind_ids):
            try:
                self._request("DELETE", f"/v1/minds/{urllib.parse.quote(mind_id, safe='')}")
                succeeded.add(mind_id)
            except Exception as exc:
                if "HTTP 404" in str(exc):
                    succeeded.add(mind_id)
                else:
                    failures.append(f"{mind_id}: {exc}")
        if succeeded:
            self._created_mind_ids = [m for m in self._created_mind_ids if m not in succeeded]
            self._minds_by_user = {u: m for u, m in self._minds_by_user.items() if m not in succeeded}
            self._bridge_checked_user_docs = {
                k: v for k, v in self._bridge_checked_user_docs.items() if k[0] in self._minds_by_user
            }
            if self._shared_mind_id in succeeded:
                self._shared_mind_id = None
                self._shared_vocab_df.clear()
                self._shared_vocab_canonical.clear()
                self._shared_vocab_doc_terms.clear()
                self._shared_vocab_memberships = 0
                self._shared_doc_count = 0
            for mid in succeeded:
                self._doc_id_aliases_by_mind.pop(mid, None)
                self._orig_to_alias_by_mind.pop(mid, None)
            self._schema_synced_minds.difference_update(succeeded)
        if failures:
            raise RuntimeError(f"Failed to delete {len(failures)} AME mind(s): {'; '.join(failures)}")


AMEMemoryProvider = AmeMemoryProvider
