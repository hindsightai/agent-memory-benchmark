"""AI-Memory-Book providers for Agent Memory Benchmark's retrieval mode.

Copy this file unchanged to ``memory_bench/memory/ai_memory_book.py`` and
register the two classes. Install a pinned AI-Memory-Book checkout, or set
AI_MEMORY_BOOK_REPO to that checkout. No fixture, labels, answer keys, model,
query expansion, or reranker is used. Native recall chooses every source span.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import threading

from memory_bench.memory.base import MemoryProvider
from memory_bench.models import Document


ADAPTER_VERSION = "native-source-spans-v1"
_PREFIX = "USER: "


def _memory_book_class():
    repo = os.getenv("AI_MEMORY_BOOK_REPO")
    if repo:
        source = (Path(repo).resolve() / "src")
        if not (source / "memory_book" / "__init__.py").is_file():
            raise ValueError("AI_MEMORY_BOOK_REPO must contain src/memory_book")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
    module = importlib.import_module("memory_book")
    if repo and not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError("memory_book was already imported from another checkout")
    return module.MemoryBook


def _project(user_id: str | None) -> str:
    # None, an empty string, case and surrounding whitespace remain distinct.
    raw = json.dumps(user_id, ensure_ascii=False).encode("utf-8")
    return "amb_" + hashlib.sha256(raw).hexdigest()


class AIMemoryBookProvider(MemoryProvider):
    """Native lexical retrieval, one opaque source document per session.

    Only Document.content is searchable. IDs are mapped outside the index;
    filename, tags and context are deliberately not copied into source text.
    The memory variant returns the first native hit per source document and
    uses the native 2,400-character budget. It does not support tag filters.
    """

    name = "ai-memory-book"
    description = "Local SQLite FTS5 memory with source-addressed native lexical retrieval; no models."
    kind = "local"
    provider = "ai-memory-book"
    variant = "native"
    link = "https://github.com/Afloat16/AI-Memory-Book"
    concurrency = 1
    supports_filters = False
    deduplicate_documents = True

    def __init__(self):
        self._lock = threading.RLock()
        self._path: Path | None = None
        self._mapping_path: Path | None = None
        self._sources: dict[tuple[str, str], dict] = {}
        self._identities: dict[tuple[str, str], str] = {}

    def initialize(self) -> None:
        _memory_book_class()

    def prepare(self, store_dir: Path, unit_ids: set[str] | None = None,
                reset: bool = True) -> None:
        with self._lock:
            directory = Path(store_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self._path = directory / "ai-memory-book.sqlite3"
            self._mapping_path = directory / "ai-memory-book-sources.json"
            self._sources.clear()
            self._identities.clear()
            if reset:
                # These are this provider's private files in the run directory.
                for path in (self._path, Path(str(self._path) + "-wal"),
                             Path(str(self._path) + "-shm"), self._mapping_path,
                             directory / "ai-memory-book-retrieval.jsonl"):
                    path.unlink(missing_ok=True)
            elif not self._path.is_file() or not self._mapping_path.is_file():
                raise RuntimeError("skip-ingestion requires a complete previous provider store")
            if self._mapping_path.is_file():
                for item in json.loads(self._mapping_path.read_text(encoding="utf-8")):
                    key = (item["project"], item["session"])
                    self._sources[key] = item
                    self._identities[(item["project"], item["document_id"])] = item["session"]
            with _memory_book_class()(self._path):
                pass

    def _require_prepared(self) -> None:
        if self._path is None:
            raise RuntimeError("prepare() must be called before ingestion or retrieval")

    def ingest(self, documents: list[Document]) -> None:
        with self._lock:
            self._require_prepared()
            with _memory_book_class()(self._path) as book:
                for doc in documents:
                    if doc.path is not None:
                        raise ValueError("AI-Memory-Book accepts plain-text documents, not files")
                    if not isinstance(doc.id, str) or not doc.id:
                        raise ValueError("document ID must be a nonempty string")
                    if doc.user_id is not None and not isinstance(doc.user_id, str):
                        raise ValueError("user_id must be a string or None")
                    project = _project(doc.user_id)
                    key = (project, doc.id)
                    session = self._identities.get(key, f"document-{len(self._sources):012d}")
                    payload = {
                        "project": project, "project_name": "Document archive",
                        "session_id": session, "task_id": "documents",
                        "task_title": "Documents", "title": "Document",
                        "messages": [{"role": "user", "content": doc.content}],
                    }
                    if doc.timestamp is not None:
                        payload["created_at"] = doc.timestamp
                    book.ingest(payload)
                    item = {"project": project, "session": session,
                            "document_id": doc.id, "user_id": doc.user_id}
                    self._sources[(project, session)] = item
                    self._identities[key] = session
            temporary = self._mapping_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(list(self._sources.values()), ensure_ascii=False),
                                 encoding="utf-8")
            temporary.replace(self._mapping_path)

    def _recall_options(self, filters: dict | None) -> dict:
        if filters:
            raise ValueError("the memory variant does not implement tag filters")
        return {}

    @staticmethod
    def _source_spans(hit: dict, content: str) -> list[tuple[int, int]]:
        """Translate cited turn coordinates, removing only our known role prefix."""
        spans = []
        for ref in hit["source_refs"]:
            if ref["turn_index"] != 0 or ref["message_indices"] != [0]:
                raise RuntimeError("source does not match the single-message document contract")
            start, end = ref["turn_start"], ref["turn_end"]
            if not (0 <= start < end <= len(_PREFIX) + len(content)):
                raise RuntimeError("source coordinates outside the ingested document")
            if end - start != ref["end"] - ref["start"]:
                raise RuntimeError("page and source coordinate lengths disagree")
            left, right = max(0, start - len(_PREFIX)), max(0, end - len(_PREFIX))
            if left < right:
                if spans and left == spans[-1][1]:
                    spans[-1] = (spans[-1][0], right)
                else:
                    spans.append((left, right))
        return spans

    def retrieve(self, query: str, k: int = 10, user_id: str | None = None,
                 query_timestamp: str | None = None,
                 filters: dict | None = None) -> tuple[list[Document], dict | None]:
        options = self._recall_options(filters)
        if type(k) is not int or not 0 <= k <= 50:
            raise ValueError("k must be an integer between 0 and 50")
        if user_id is not None and not isinstance(user_id, str):
            raise ValueError("user_id must be a string or None")
        project = _project(user_id)
        with self._lock:
            self._require_prepared()
            if k == 0:
                return [], {"adapter_version": ADAPTER_VERSION, "reason": "zero_limit"}
            with _memory_book_class()(self._path) as book:
                native = book.recall(query, project=project, limit=k,
                                     use_cache=False, **options)
                documents, selected, seen = [], [], set()
                originals = {}
                for hit in native["results"]:
                    refs = hit["source_refs"]
                    identities = {(r["project"], r["session_id"]) for r in refs}
                    if len(identities) != 1:
                        raise RuntimeError("native hit has inconsistent source identity")
                    identity = next(iter(identities))
                    if identity[0] != project or identity not in self._sources:
                        raise RuntimeError("native hit has an unmapped or cross-user source")
                    source = self._sources[identity]
                    doc_id = source["document_id"]
                    if self.deduplicate_documents and doc_id in seen:
                        continue
                    if identity not in originals:
                        originals[identity] = book.get_session(*identity)["messages"][0]["content"]
                    original = originals[identity]
                    spans = self._source_spans(hit, original)
                    content = "\n\n".join(original[a:b] for a, b in spans)
                    if not content.strip():
                        continue
                    documents.append(Document(id=doc_id, content=content,
                                              user_id=user_id, source_ids=[doc_id]))
                    selected.append({"document_id": doc_id, "page_id": hit["id"],
                                     "spans": [list(s) for s in spans]})
                    seen.add(doc_id)
            # A final exact count also covers token changes caused by removing
            # role labels. Keep a ranked prefix; never backfill or alter a span.
            budget = options.get("budget_tokens")
            if budget is not None:
                from memory_book.token_budget import TokenCounter
                counter = TokenCounter("cl100k_base")
                while documents and counter.count("\n\n".join(d.content for d in documents)) > budget:
                    documents.pop()
                    selected.pop()
            raw = {"adapter_version": ADAPTER_VERSION, "native": native,
                   "selected_source_spans": selected, "ignored_query_timestamp": query_timestamp,
                   "deduplicate_documents": self.deduplicate_documents}
            # The upstream runner drops provider_raw. Keep an independent,
            # append-only provider record for source and budget audits.
            audit = self._path.parent / "ai-memory-book-retrieval.jsonl"
            with audit.open("a", encoding="utf-8") as output:
                output.write(json.dumps({"query": query, "user_id": user_id, "k": k,
                    "filters": filters, "documents": [d.__dict__ for d in documents],
                    "provider_raw": raw}, ensure_ascii=False) + "\n")
            return documents, raw


class AIMemoryBookKnowledgeProvider(AIMemoryBookProvider):
    """Native pages, exact original text, and the caller's explicit token cap."""

    name = "ai-memory-book-knowledge"
    variant = "knowledge"
    description = "Local native lexical document retrieval with exact source spans and token budgets."
    supports_filters = True
    deduplicate_documents = False

    def _recall_options(self, filters: dict | None) -> dict:
        filters = {} if filters is None else filters
        if not isinstance(filters, dict) or filters.keys() - {"max_tokens"}:
            raise ValueError("the knowledge variant supports only the max_tokens budget filter")
        budget = filters.get("max_tokens", 4096)
        if type(budget) is not int or not 0 <= budget <= 100_000:
            raise ValueError("max_tokens must be an integer between 0 and 100000")
        return {"budget_chars": 100_000, "budget_tokens": budget,
                "tokenizer": "cl100k_base"}
