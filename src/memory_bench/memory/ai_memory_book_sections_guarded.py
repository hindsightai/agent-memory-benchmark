"""Opt-in persisted-source section retrieval with an occurrence coverage guard.

Install unchanged as memory_bench.memory.ai_memory_book_sections_guarded,
alongside ai_memory_book_sections_guard_core and existing sections_v2.
The existing v2 provider/default is untouched. Only the selected allocation
changes, through an explicit instance-local call to the fixed pure guard.
"""
from __future__ import annotations

import json
import sqlite3

from memory_bench.memory import ai_memory_book_sections_v2 as previous
from memory_bench.memory import ai_memory_book_sections_guard_core as core
from memory_bench.memory.ai_memory_book import _memory_book_class, _project
from memory_bench.models import Document

ADAPTER_VERSION = "session-sections-guarded-v1"
_parts = previous._parts
_route = previous._route
_index = previous._index


def _windows(text, index, question, k, budget, counter):
    """Compatible audit interface for the sole frozen guarded allocation."""
    return core.windows(text, index, question, k, budget, counter)[0]


class AIMemoryBookSectionsGuardedProvider(previous.AIMemoryBookSectionsV2Provider):
    name = "ai-memory-book-sections-guarded"
    variant = "sections-guarded"
    description = "Scoped exact-source retrieval preserving query occurrences already covered by v2."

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
                row = _route(db, source, _project(user_id)) if k and budget else None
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
