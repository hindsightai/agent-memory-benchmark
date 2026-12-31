"""Shilu local memory provider for Agent Memory Benchmark.

Shilu (https://github.com/shilu-rs/shilu) is a single-binary Rust + SQLite
local AI memory engine (GNU AGPL-3.0-only). It stores verbatim originals with
zero write-time LLM calls, zero plain-text vector DB, bitemporal coordinates,
SHA-256-verified raw original reads, and per-unit cryptographic erasure.

Requires the ``shilu`` binary on PATH or specified via ``SHILU_BINARY``.
Uses only the Python standard library — no extra dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..models import Document
from .base import MemoryProvider

_NON_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")


def _unit_dir_name(unit_id: str) -> str:
    raw = unit_id.strip() or "default"
    slug = _MULTI_HYPHEN_RE.sub("-", _NON_SLUG_RE.sub("-", raw.lower())).strip("-")
    slug = slug[:48].rstrip("-") or "unit"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{slug}-{digest}"


def _parse_epoch_us(ts: str | None) -> int:
    if not ts or not isinstance(ts, str):
        return 0
    text = ts.strip()
    if not text:
        return 0
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0, int(dt.timestamp() * 1_000_000))


def _resolve_shilu_binary(binary: str | None = None) -> str:
    candidate = (binary or "").strip() or os.environ.get("SHILU_BINARY", "").strip() or shutil.which("shilu")
    if not candidate:
        raise FileNotFoundError(
            "Shilu binary not found. Install from https://github.com/shilu-rs/shilu "
            "or set SHILU_BINARY to the executable path."
        )
    path = Path(candidate).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"SHILU_BINARY is not executable: {path}")
    return str(path)


class ShiluMemoryProvider(MemoryProvider):
    name = "shilu"
    description = (
        "Shilu (v0.3.3): single-binary Rust + SQLite local AI memory. "
        "0 write-time LLM tokens, 0 plain-text vectors; stores verbatim originals "
        "with bitemporal coordinates and SHA-256-verified raw-byte retrieval."
    )
    kind = "local"
    provider = "shilu"
    variant = "local"
    link = "https://github.com/shilu-rs/shilu"
    concurrency = 4

    def __init__(
        self,
        binary: str | None = None,
        namespace: str = "file",
        timeout: int = 120,
        open_window: int = 4096,
    ) -> None:
        self._configured_binary = binary
        self._binary: str | None = None
        self._namespace = namespace
        self._timeout = timeout
        self._open_window = open_window
        self._store_root: Path | None = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._locks_guard = threading.Lock()
        self._unit_locks: dict[str, threading.Lock] = {}

    def initialize(self) -> None:
        self._binary = _resolve_shilu_binary(self._configured_binary)

    def prepare(
        self,
        store_dir: Path,
        unit_ids: set[str] | None = None,
        reset: bool = True,
    ) -> None:
        if self._binary is None:
            self._binary = _resolve_shilu_binary(self._configured_binary)
        root = Path(store_dir) / "shilu"
        if reset and root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        self._store_root = root

    def cleanup(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def _root(self) -> Path:
        if self._store_root is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="amb-shilu-")
            self._store_root = Path(self._temp_dir.name)
        return self._store_root

    def _bin(self) -> str:
        if self._binary is None:
            self._binary = _resolve_shilu_binary(self._configured_binary)
        return self._binary

    def _lock_for(self, unit: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._unit_locks.get(unit)
            if lock is None:
                lock = threading.Lock()
                self._unit_locks[unit] = lock
            return lock

    def _unit_dir(self, user_id: str | None) -> Path:
        return self._root() / _unit_dir_name(user_id or "default")

    def _run(self, unit_dir: Path, *cmd_args: str, stdin_text: str | None = None) -> str:
        cmd = [
            self._bin(),
            "--db",
            str(unit_dir / "canonical.db"),
            "--trust",
            str(unit_dir / "trust"),
            "--allow",
            self._namespace,
            *cmd_args,
        ]
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            capture_output=True,
            encoding="utf-8",
            timeout=self._timeout,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"shilu {cmd_args[0]} failed (exit {proc.returncode}): {err}")
        return proc.stdout.strip()

    def _ensure_unit(self, unit_dir: Path) -> None:
        db = unit_dir / "canonical.db"
        trust = unit_dir / "trust"
        if db.is_file() and trust.is_dir():
            return
        unit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._run(unit_dir, "init")

    @staticmethod
    def _format_document(doc: Document) -> str:
        """Render a Document verbatim while preserving speaker turns and timestamp."""
        messages = doc.messages
        if not messages and doc.content.strip().startswith("["):
            try:
                parsed = json.loads(doc.content)
                if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                    messages = parsed
            except (json.JSONDecodeError, TypeError):
                pass

        if messages and isinstance(messages, list):
            parts: list[str] = []
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                role = str(msg.get("role", "user")).strip() or "user"
                parts.append(f"{role}: {content}")
            body = "\n".join(parts) if parts else doc.content.strip()
        else:
            body = doc.content.strip()

        if doc.timestamp:
            return f"[Date: {doc.timestamp}]\n{body}"
        return body

    def _open_verified(self, unit_dir: Path, witness_id: int, cursor: str, expected_sha256: str) -> str:
        data = bytearray()
        while True:
            payload = {
                "witness": witness_id,
                "cursor": cursor,
                "offset": len(data),
                "length": self._open_window,
            }
            frame = json.loads(self._run(unit_dir, "open", "--json", "-", stdin_text=json.dumps(payload)))
            evidence = frame.get("evidence") or []
            if len(evidence) != 1:
                raise RuntimeError(f"Expected 1 evidence row for witness {witness_id}, got {len(evidence)}")
            row = evidence[0]
            if row.get("derived") is not False:
                raise RuntimeError(f"Refusing derived payload for witness {witness_id}")
            if "text" in row:
                part = row["text"].encode("utf-8")
            elif "bytes_hex" in row:
                part = bytes.fromhex(row["bytes_hex"])
            else:
                raise RuntimeError(f"Missing raw bytes in witness {witness_id}")
            if len(part) != row.get("length") or hashlib.sha256(part).hexdigest() != row.get("range_sha256"):
                raise RuntimeError(f"Range SHA-256 mismatch for witness {witness_id}")
            total_bytes = int(row.get("total_bytes", 0))
            if not part and total_bytes > len(data):
                raise RuntimeError(
                    f"Empty chunk returned for witness {witness_id} at offset {len(data)}/{total_bytes}"
                )
            data.extend(part)
            if len(data) >= total_bytes:
                if len(data) != total_bytes or hashlib.sha256(data).hexdigest() != expected_sha256:
                    raise RuntimeError(f"Quote SHA-256 mismatch for witness {witness_id}")
                return data.decode("utf-8", errors="replace")

    def ingest(self, documents: list[Document]) -> None:
        if not documents:
            return

        grouped: dict[str, list[dict]] = {}
        for idx, doc in enumerate(documents):
            text = self._format_document(doc)
            if not text:
                continue
            unit = doc.user_id or "default"
            observed_us = _parse_epoch_us(doc.timestamp)
            idem_src = f"{unit}\x00{doc.id}\x00{idx}\x00{text}"
            record: dict = {
                "namespace": self._namespace,
                "source": doc.id or f"doc-{idx}",
                "logical": f"amb-unit:{_unit_dir_name(unit)}",
                "family": doc.context or "document",
                "text": text,
                "observed_us": observed_us,
                "auto_parent": True,
                "idempotency_key": hashlib.sha256(idem_src.encode("utf-8")).hexdigest(),
            }
            if observed_us > 0:
                record["occurred_from"] = observed_us
                record["occurred_to"] = observed_us
            grouped.setdefault(unit, []).append(record)

        for unit, records in grouped.items():
            unit_dir = self._unit_dir(unit)
            jsonl_body = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
            with self._lock_for(unit):
                self._ensure_unit(unit_dir)
                self._run(unit_dir, "import", "--jsonl", "-", stdin_text=jsonl_body)

    def retrieve(
        self,
        query: str,
        k: int = 10,
        user_id: str | None = None,
        query_timestamp: str | None = None,
    ) -> tuple[list[Document], dict | None]:
        unit = user_id or "default"
        unit_dir = self._unit_dir(unit)
        if not (unit_dir / "canonical.db").is_file():
            return [], {"hits": 0}

        q = (query or "").strip()
        if not q:
            return [], {"hits": 0}

        limit = max(1, min(int(k or 10), 64))
        req: dict = {
            "query": q,
            "kind": 1,
            "fields": "index",
            "limit": limit,
        }
        ts_us = _parse_epoch_us(query_timestamp)
        if ts_us > 0:
            req["time_to"] = ts_us
        with self._lock_for(unit):
            frame = json.loads(self._run(unit_dir, "locate", "--json", "-", stdin_text=json.dumps(req)))
            cursor = frame.get("cursor", "")
            hits = frame.get("evidence") or []
            docs: list[Document] = []
            for hit in hits:
                w = int(hit["w"])
                sha = str(hit["quote_sha256"])
                text = self._open_verified(unit_dir, w, cursor, sha)
                source = str(hit.get("source") or f"w-{w}")
                docs.append(
                    Document(
                        id=f"w-{w}",
                        content=text,
                        user_id=user_id,
                        source_ids=[source],
                    )
                )
            return docs, {
                "cursor": cursor,
                "searchable_s": frame.get("searchable_s"),
                "revocation_epoch": frame.get("revocation_epoch"),
                "witness_ids": [int(h["w"]) for h in hits],
            }
