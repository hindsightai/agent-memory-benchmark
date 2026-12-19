"""Opt-in source routing by literal title evidence and compound names.

Scope, ingestion and guarded excerpt scoring match the batched variant.
The stored session is always checked against the selected document.
"""
from __future__ import annotations

import json
import re
import sqlite3

from memory_bench.memory import ai_memory_book_sections_batched as previous
from memory_bench.memory import ai_memory_book_sections_batched_core as core
from memory_bench.memory.ai_memory_book import _memory_book_class, _project
from memory_bench.models import Document

ADAPTER_VERSION = "session-sections-heading-v1"
_parts = previous._parts
_index = previous._index


class _Router:
    """One immutable source directory per caller scope, invalidated on ingestion."""
    def __init__(self, db, scope):
        from memory_book.source_routing import HeadingIndex

        self.headings = dict(db.execute("SELECT rowid,heading FROM works WHERE scope=? ORDER BY rowid", (scope,)))
        self.ids = list(self.headings)
        self.positions = {row: i for i, row in enumerate(self.ids)}
        self.index = HeadingIndex(self.headings.values())

    def prefer(self, source, fallback):
        if fallback is None or len(source) > 1024:
            return fallback
        choice = self.index.prefer(source, self.positions[fallback])
        if choice.index != self.positions[fallback]:
            return self.ids[choice.index]
        # A concatenated personal or brand name can instead be a prefix of a
        # compound and a nearby word. Only override if that pair is unique.
        compounds = re.findall(r'\b([A-Z][a-z]{2,})([A-Z][a-z]{3,})\b', source)
        if len(compounds) != 1:
            return fallback
        left, right = compounds[0]
        if any((left + right).casefold() in h.casefold() for h in self.headings.values()):
            return fallback
        pair = re.compile(r"\b" + left + r"[A-Z][a-z]+\s+(?i:" + right + r")\w*\b")
        candidates = [i for i, heading in self.headings.items() if pair.search(heading)]
        return candidates[0] if len(candidates) == 1 else fallback


class AIMemoryBookHeadingProvider(previous.AIMemoryBookSectionsBatchedProvider):
    name = "ai-memory-book-heading"
    variant = "heading"
    description = "Rerank ambiguous sources with scoped HeadingIndex before batched section recall."

    def prepare(self, store_dir, unit_ids=None, reset=True):
        with self._lock:
            self._routers = {}
            super().prepare(store_dir, unit_ids, reset)

    def ingest(self, documents):
        with self._lock:
            self._require_prepared()
            self._routers.clear()
            self._last = None
            super().ingest(documents)

    def _select(self, db, source, scope):
        fallback = previous._route(db, source, scope)
        if fallback is None:
            return None
        if scope not in self._routers:
            self._routers[scope] = _Router(db, scope)
        return self._routers[scope].prefer(source, fallback)

    def retrieve(self, query, k=10, user_id=None, query_timestamp=None, filters=None):
        from memory_book.token_budget import TokenCounter

        if type(k) is not int or not 0 <= k <= 50:
            raise ValueError("k must be between 0 and 50")
        if user_id is not None and not isinstance(user_id, str):
            raise ValueError("user_id must be a string or None")
        budget = self._recall_options(filters)["budget_tokens"]
        source, question = _parts(query)
        counter = TokenCounter("cl100k_base")
        documents, selected = [], []
        guard_receipt = {
            "adopted_adaptive": False, "reason": "fallback_no_route", "query_terms": [], "query_numbers": [],
            "baseline_spans": [], "adaptive_spans": [], "output_changed_from_v2": False,
            "baseline_query_anchor_count": 0, "omitted_anchor_count": 0,
            "baseline_anchor_counts_by_kind": {}, "omitted_anchor_counts_by_kind": {},
            "query_anchor_occurrences": [],
        }
        raw = {"adapter_version": ADAPTER_VERSION, "selected_source_spans": selected,
               "passage_query": question, "session": None, "project": None,
               "guard_policy": core.POLICY, "guard": guard_receipt}
        with self._lock:
            self._require_prepared()
            with sqlite3.connect(self._directory) as db:
                row = self._select(db, source, _project(user_id)) if k and budget else None
            if row is not None:
                doc = self._documents[row]
                if doc.user_id != user_id:
                    raise RuntimeError("cross-user directory match")
                project = _project(str(row))
                session = self._identities[project, doc.id]
                raw.update(project=project, session=session)
                if self._last is None or self._last[0] != (project, session):
                    with _memory_book_class()(self._path) as book:
                        text = book.get_session(project, session)["messages"][0]["content"]
                    if text != doc.content:
                        raise RuntimeError("stored source mismatch")
                    self._last = ((project, session), text, _index(text, counter))
                _, text, index = self._last
                spans, guard_receipt = core.windows(text, index, question, k, budget, counter)
                raw["guard"] = guard_receipt
                if len(spans) > k or any(type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text) for a, b in spans):
                    raise RuntimeError("invalid guarded source spans")
                ordered = sorted(spans)
                if any(b > c for (_, b), (c, _) in zip(ordered, ordered[1:])):
                    raise RuntimeError("overlapping guarded source spans")
                for a, b in spans:
                    documents.append(Document(id=doc.id, content=text[a:b], source_ids=[doc.id], user_id=user_id))
                    selected.append({"document_id": doc.id, "spans": [[a, b]]})
                if counter.count("\n\n".join(doc.content for doc in documents)) > budget:
                    raise RuntimeError("guarded source exceeds caller token budget")
            with (self._path.parent / "ai-memory-book-retrieval.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps({"query": query, "user_id": user_id, "k": k, "filters": filters,
                                      "documents": [doc.__dict__ for doc in documents], "provider_raw": raw},
                                     ensure_ascii=False) + "\n")
            return documents, raw
