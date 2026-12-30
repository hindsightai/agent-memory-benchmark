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
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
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
_DEFAULT_DIRECT_ANSWER_TOP_K = 16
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


def _normalize_iso_timestamp(raw: str | None) -> str | None:
    text = _sanitize_utf8(raw).strip() if raw else ""
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith("Z") else text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if dt.year < 1970 or dt.year > 2100:
        return None
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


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
        self, mind_id: str, doc: Document, mime: str, tags: list[str], iso_ts: str | None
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
                            ts_prefix = f"[{_sanitize_utf8(doc.timestamp).strip()}] " if (doc.timestamp and not iso_ts) else ""
                            for page_num, page_text in pdf_pages:
                                formatted_page = _redact_pem_private_keys_linear(f"{ts_prefix}[Page {page_num}]\n{page_text}")
                                page_chunks = _split_utf16_chunks(formatted_page)
                                for p_chunk_idx, p_chunk in enumerate(page_chunks):
                                    p_meta: dict[str, Any] = {**base_meta, "filename": pdf_filename, "page": page_num}
                                    if len(page_chunks) > 1:
                                        p_meta["chunkIdx"] = p_chunk_idx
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
                        media_parent_id, overflow_chunks = self._ingest_media(mind_id, doc, mime, tags, iso_ts)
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
                    meta = {**base_meta, "chunkIdx": c_idx} if (len(chunks) > 1 or idx_offset > 0) else dict(base_meta)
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
                            _record_and_maybe_flush(1, len(piece_item.get("content", "")))
                    else:
                        ingested_any = True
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
                            _record_and_maybe_flush(1, sum(len(it.get("content", "")) for it in sub_items))
                    else:
                        failed_entries = _reconcile_partial_credential_batch(res, len(chunk_items))
                        if failed_entries is not None:
                            rules = _extract_credential_rule_labels(failed_entries)
                            _LOG.warning(
                                "AME batch ingest redacted %d credential-bearing item(s) in mind %s (rules=%s)",
                                len(failed_entries),
                                mind_id,
                                ",".join(rules),
                            )
                            ingested_any = True
                            _record_and_maybe_flush(1, sum(len(it.get("content", "")) for i, it in enumerate(chunk_items) if i not in {int(e["index"]) for e in failed_entries}))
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
                                    _record_and_maybe_flush(1, len(piece_item.get("content", "")))
                        else:
                            _validate_batch_response(res, len(chunk_items), mind_id)
                            ingested_any = True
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
        body: dict[str, Any] = {"query": _sanitize_utf8(query)[:4_000], "topK": max(1, min(1_000, int(k))), "includeRevoked": False}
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
            scored_docs.append((doc_obj, score_val))
        compact_meta: dict[str, Any] = {
            "mindId": mind_id,
            "totalMatches": int(raw.get("totalMatches") or len(scored_docs)),
            "resultCount": len(scored_docs),
        }
        if summary_fallback_doc_ids:
            compact_meta["_summary_fallback_doc_ids"] = summary_fallback_doc_ids
        if raw.get("truncatedByMaxTokens") is True:
            compact_meta["truncatedByMaxTokens"] = True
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
    def _sanitize_llm_context_text(
        cls,
        raw_text: str,
        doc: Document,
        memory_index: int,
        *,
        is_filename: bool = False,
    ) -> str:
        """Redact -> whole-token linear ID scrub -> redact so doc IDs/gold markers and secrets stay out of LLM prompts."""
        cleaned = _redact_raw_credentials(raw_text)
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
        if not tokens:
            return cleaned

        by_first: dict[str, list[str]] = {}
        for tok in sorted(tokens, key=len, reverse=True):
            by_first.setdefault(tok[0], []).append(tok)

        def _is_ascii_alnum(ch: str) -> bool:
            return ch.isascii() and ch.isalnum()

        date_spans = cls._find_iso_date_spans_linear(cleaned)
        span_idx = 0
        n_spans = len(date_spans)
        n = len(cleaned)
        replacement = f"memory-{memory_index}"
        out: list[str] = []
        i = 0
        while i < n:
            while span_idx < n_spans and date_spans[span_idx][1] <= i:
                span_idx += 1
            ch = cleaned[i]
            cands = by_first.get(ch)
            matched: str | None = None
            if cands:
                prev_ch = cleaned[i - 1] if i > 0 else ""
                for tok in cands:
                    end = i + len(tok)
                    if end > n or cleaned[i:end] != tok:
                        continue
                    next_ch = cleaned[end] if end < n else ""
                    # Preserve ISO date spans (incl. '02-10' or '2023-02-10'), but still scrub longer IDs that contain a date (e.g. 'q7_answer_2023-02-10').
                    overlaps_date = False
                    k_sp = span_idx
                    while k_sp < n_spans and date_spans[k_sp][0] < end:
                        ds, de = date_spans[k_sp]
                        if not (i <= ds and de <= end and len(tok) > de - ds):
                            overlaps_date = True
                            break
                        k_sp += 1
                    if overlaps_date:
                        continue
                    is_pure_digit = tok.isascii() and tok.isdigit()
                    # Treat ASCII alnum as word chars; allow '_' as boundary for non-numeric IDs (e.g. report_q1_answer_x_v2.pdf)
                    # and filenames, and keep '_' attached for numeric IDs so 100 doesn't split 100_2.
                    if is_pure_digit:
                        if prev_ch and (_is_ascii_alnum(prev_ch) or prev_ch == "_"):
                            continue
                        if next_ch and (_is_ascii_alnum(next_ch) or next_ch == "_"):
                            continue
                        if not is_filename:
                            prefix_low = cleaned[max(0, i - 13) : i].lower()
                            in_id_slot = (
                                prefix_low.endswith("session ")
                                or prefix_low.endswith("conversation ")
                                or (prev_ch == "[" and next_ch == "]")
                                or (prev_ch == "(" and next_ch == ")")
                            )
                            if not in_id_slot:
                                continue
                    else:
                        if _is_ascii_alnum(prev_ch):
                            continue
                        if _is_ascii_alnum(next_ch):
                            continue
                        # Short non-numeric tokens still require non-'_' boundary outside filenames to avoid prose hits.
                        if not is_filename and len(tok) < 4 and (prev_ch == "_" or next_ch == "_"):
                            continue
                    matched = tok
                    break
            if matched is not None:
                out.append(replacement)
                i += len(matched)
            else:
                out.append(ch)
                i += 1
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
    ) -> list[Document]:
        """Merge isolated user-mind hits with shared-corpus hits without starving either source."""
        cap = max(1, int(k))

        def _dedupe(hits: list[tuple[Document, float | None]]) -> list[tuple[Document, float | None]]:
            seen_keys: set[tuple[str, str]] = set()
            out: list[tuple[Document, float | None]] = []
            for doc, sc in hits:
                sig = cls._doc_dedupe_key(doc)
                if sig in seen_keys:
                    continue
                seen_keys.add(sig)
                out.append((doc, sc))
            return out

        u_dedup = _dedupe(user_hits)
        s_dedup = _dedupe(shared_hits)
        if not u_dedup:
            return [d for d, _ in s_dedup[:cap]]
        if not s_dedup:
            return [d for d, _ in u_dedup[:cap]]

        use_ranks = any(sc is None for _, sc in u_dedup) or any(sc is None for _, sc in s_dedup)
        picked_keys: set[tuple[str, str]] = set()

        def _take_unique(src: list[tuple[Document, float | None]], target_count: int) -> list[tuple[Document, float, int]]:
            taken: list[tuple[Document, float, int]] = []
            for rank_idx, (doc, sc) in enumerate(src):
                if len(taken) >= target_count:
                    break
                sig = cls._doc_dedupe_key(doc)
                if sig in picked_keys:
                    continue
                picked_keys.add(sig)
                sort_val = (1.0 / (rank_idx + 1)) if use_ranks else float(sc)  # type: ignore[arg-type]
                taken.append((doc, sort_val, rank_idx))
            return taken

        # For k=1, compare scores whenever both top hits carry finite scores; else prefer user rank 0.
        if cap == 1:
            u_top_sc = u_dedup[0][1]
            s_top_sc = s_dedup[0][1]
            if u_top_sc is not None and s_top_sc is not None:
                return [u_dedup[0][0] if float(u_top_sc) >= float(s_top_sc) else s_dedup[0][0]]
            return [u_dedup[0][0]]

        floor_each = max(1, cap // 3) if cap >= 3 else 1
        merged = _take_unique(u_dedup, floor_each)
        merged.extend(_take_unique(s_dedup, floor_each))

        # Fill remaining slots cleanly across both sources (by score if all scored, else alternating RRF rank).
        remainder: list[tuple[Document, float, int, int]] = []
        for rank_idx, (d, sc) in enumerate(u_dedup):
            if cls._doc_dedupe_key(d) not in picked_keys:
                sort_val = (1.0 / (rank_idx + 1)) if use_ranks else float(sc)  # type: ignore[arg-type]
                remainder.append((d, sort_val, 0, rank_idx))
        for rank_idx, (d, sc) in enumerate(s_dedup):
            if cls._doc_dedupe_key(d) not in picked_keys:
                sort_val = (1.0 / (rank_idx + 1)) if use_ranks else float(sc)  # type: ignore[arg-type]
                remainder.append((d, sort_val, 1, rank_idx))
        remainder.sort(key=lambda t: (-t[1], t[2], t[3]))
        for d, sv, _, r_idx in remainder:
            if len(merged) >= cap:
                break
            sig = cls._doc_dedupe_key(d)
            if sig in picked_keys:
                continue
            picked_keys.add(sig)
            merged.append((d, sv, r_idx))

        merged.sort(key=lambda t: (-t[1], t[2]))
        return [d for d, _, _ in merged[:cap]]

    @classmethod
    def _build_llm_raw_response(
        cls,
        docs: list[Document],
        *,
        total_matches: int,
        truncated: bool,
        max_tokens: int | None = None,
        max_items: int | None = None,
        summary_fallback_doc_ids: set[int] | None = None,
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
        max_json_chars = cls._max_raw_response_json_chars()
        cap_items = len(docs) if max_items is None else max(0, int(max_items))
        base_chars = len('{"memories": []}')
        tok_flag_chars = len(', "truncatedByMaxTokens": true')
        cap_flag_chars = len(', "truncatedByPayloadCap": true')

        # Prioritize one fitting doc from each source when k>=2 and both sources exist, then fill in rank order.
        has_user = any(d.user_id is not None for d in docs)
        has_shared = any(d.user_id is None for d in docs)
        want_both_sources = cap_items >= 2 and has_user and has_shared

        def _pack(t_tok: bool, t_cap: bool) -> tuple[list[dict[str, Any]], int, bool, bool]:
            flag_chars = (tok_flag_chars if t_tok else 0) + (cap_flag_chars if t_cap else 0)
            out_tok, out_cap = t_tok, t_cap
            picked_indices: list[int] = []
            picked_set: set[int] = set()

            def _measure(indices: list[int]) -> tuple[list[dict[str, Any]], int, int]:
                ordered = sorted(indices)
                entries: list[dict[str, Any]] = []
                c_toks = 0
                c_chars = base_chars
                for pos, d_idx in enumerate(ordered, start=1):
                    d_obj = docs[d_idx]
                    e = cls._build_llm_entry(d_obj, pos, scrub_text=(id(d_obj) in fallback_ids))
                    c_toks += _estimate_passage_tokens_linear(str(e.get("text", "")))
                    c_chars += len(json.dumps(e, ensure_ascii=True)) + (2 if entries else 0)
                    entries.append(e)
                return entries, c_toks, c_chars + flag_chars

            def _fits(c_toks: int, total_chars: int) -> tuple[bool, bool, bool]:
                tok_over = max_tokens is not None and (c_toks > max_tokens or max(1, (total_chars + 3) // 4) > max_tokens)
                cap_over = total_chars > max_json_chars
                return (not tok_over and not cap_over), tok_over, cap_over

            if want_both_sources:
                user_idxs = [idx_c for idx_c, d_c in enumerate(docs) if d_c.user_id is not None]
                shared_idxs = [idx_c for idx_c, d_c in enumerate(docs) if d_c.user_id is None]
                # Pre-filter individually fitting candidates for O(U+S) fast path, then select best joint pair.
                fit_users: list[tuple[int, int, int]] = []
                for u_i in user_idxs:
                    _, ut, uc = _measure([u_i])
                    ok, to, co = _fits(ut, uc)
                    if ok:
                        fit_users.append((u_i, ut, uc))
                    else:
                        out_tok = out_tok or to
                        out_cap = out_cap or co
                fit_shared: list[tuple[int, int, int]] = []
                for s_i in shared_idxs:
                    _, st, sc = _measure([s_i])
                    ok, to, co = _fits(st, sc)
                    if ok:
                        fit_shared.append((s_i, st, sc))
                    else:
                        out_tok = out_tok or to
                        out_cap = out_cap or co
                best_pair: tuple[int, int] | None = None
                for u_i, _, _ in fit_users:
                    for s_i, _, _ in fit_shared:
                        _, pt, pc = _measure([u_i, s_i])
                        ok, to, co = _fits(pt, pc)
                        if ok:
                            best_pair = (u_i, s_i)
                            break
                        out_tok = out_tok or to
                        out_cap = out_cap or co
                    if best_pair is not None:
                        break
                if best_pair is not None:
                    picked_indices.extend(best_pair)
                    picked_set.update(best_pair)

            for idx_c in range(len(docs)):
                if len(picked_indices) >= cap_items:
                    break
                if idx_c in picked_set:
                    continue
                _, ct, cc = _measure([*picked_indices, idx_c])
                ok, to, co = _fits(ct, cc)
                if ok:
                    picked_indices.append(idx_c)
                    picked_set.add(idx_c)
                else:
                    out_tok = out_tok or to
                    out_cap = out_cap or co

            packed, _, total_chars = _measure(picked_indices)
            return packed, total_chars, out_tok, out_cap

        # Monotonic fixed-point repack (max 3 passes since trunc_tok/trunc_cap only move False -> True).
        memories: list[dict[str, Any]] = []
        final_len = base_chars
        for _ in range(3):
            memories, final_len, new_tok, new_cap = _pack(trunc_tok, trunc_cap)
            if (new_tok, new_cap) == (trunc_tok, trunc_cap):
                break
            trunc_tok, trunc_cap = new_tok, new_cap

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
    ) -> tuple[list[Document], dict[str, Any] | None, dict[str, Any]]:
        self._ensure_initialized()
        tag_filters, max_tokens = _translate_filters(filters)
        validated_uid = _validate_user_id(user_id)
        if validated_uid is None:
            if not self._shared_mind_id:
                return [], None, {"mindId": None, "totalMatches": 0, "resultCount": 0}
            hits, meta = self._search_mind(
                self._shared_mind_id, query, k, None, query_timestamp, tag_filters, max_tokens
            )
            fallback_ids: set[int] = meta.pop("_summary_fallback_doc_ids", set())
            docs = [d for d, _ in hits]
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
            docs = [d for d, _ in hits]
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
            if fallback_ids:
                compact_meta["_summary_fallback_doc_ids"] = fallback_ids
            return docs, payload, compact_meta
        if not user_mind_id and shared_mind_id:
            hits, meta = self._search_mind(
                shared_mind_id, query, k, None, query_timestamp, tag_filters, max_tokens
            )
            fallback_ids = meta.pop("_summary_fallback_doc_ids", set())
            docs = [d for d, _ in hits]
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
        # Preserve per-source floor in primary `k` results; append remaining ranked candidates for payload backfill only.
        k_cap = max(1, int(k))
        primary = self._merge_scored_docs(user_hits, shared_hits, k_cap)
        picked_keys = {self._doc_dedupe_key(d) for d in primary}
        full_candidates = self._merge_scored_docs(user_hits, shared_hits, max(1, len(user_hits) + len(shared_hits)))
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
        if build_payload:
            payload, trunc_tok, trunc_cap = self._build_llm_raw_response(
                all_merged_docs,
                total_matches=user_meta["totalMatches"] + shared_meta["totalMatches"],
                truncated=trunc_tok,
                max_tokens=max_tokens,
                max_items=k_cap,
                summary_fallback_doc_ids=fallback_ids,
            )
        compact_meta = {
            "mindId": user_mind_id,
            "sharedMindId": shared_mind_id,
            "totalMatches": user_meta["totalMatches"] + shared_meta["totalMatches"],
            "resultCount": len(docs),
            "userResultCount": len(user_hits),
            "sharedResultCount": len(shared_hits),
        }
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
        k: int = 10,
        user_id: str | None = None,
        query_timestamp: str | None = None,
        filters: Any | None = None,
    ) -> tuple[list[Document], dict[str, Any] | None]:
        docs, payload, _ = self._retrieve_with_meta(
            query, k=k, user_id=user_id, query_timestamp=query_timestamp, filters=filters
        )
        return docs, payload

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
            query, k=top_k, user_id=user_id, query_timestamp=query_timestamp, build_payload=False
        )
        fallback_ids: set[int] = compact_meta.pop("_summary_fallback_doc_ids", set())
        blocks: list[str] = []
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
            if self._shared_mind_id in succeeded:
                self._shared_mind_id = None
            for mid in succeeded:
                self._doc_id_aliases_by_mind.pop(mid, None)
                self._orig_to_alias_by_mind.pop(mid, None)
            self._schema_synced_minds.difference_update(succeeded)
        if failures:
            raise RuntimeError(f"Failed to delete {len(failures)} AME mind(s): {'; '.join(failures)}")


AMEMemoryProvider = AmeMemoryProvider
