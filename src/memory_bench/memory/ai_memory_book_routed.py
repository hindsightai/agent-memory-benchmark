"""Opt-in single-document retrieval for named reference works.

A user-scoped lexical directory picks one document. MemoryBook ranks pages
in that document. Return bounded, exact neighborhoods of those hits.
This cannot combine sources across documents. Use the ordinary knowledge
provider for open-ended search. No external IDs, filenames or tags are ranked.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import sqlite3

from memory_bench.memory.ai_memory_book import (
    AIMemoryBookKnowledgeProvider, _memory_book_class, _project,
)
from memory_bench.models import Document


class AIMemoryBookRoutedProvider(AIMemoryBookKnowledgeProvider):
    name = "ai-memory-book-routed"
    variant = "routed"
    description = "Single-document lexical routing followed by MemoryBook page recall and exact source windows."

    def prepare(self, store_dir: Path, unit_ids=None, reset=True):
        if not reset:
            raise ValueError("Routed retrieval requires fresh ingestion")
        super().prepare(store_dir, unit_ids, reset)
        self._directory = self._path.parent / "document-directory.sqlite3"
        self._directory.unlink(missing_ok=True)
        self._documents = {}
        with sqlite3.connect(self._directory) as db:
            db.execute("CREATE VIRTUAL TABLE works USING fts5(heading, body, scope UNINDEXED, tokenize='unicode61')")

    def ingest(self, documents):
        # A separate project per text keeps session search confined to its
        # contiguous FTS row range. Only ordinal numbers enter local addresses.
        with self._lock, sqlite3.connect(self._directory) as db:
            batch = []
            for doc in documents:
                row = len(self._documents) + 1
                self._documents[row] = doc
                db.execute("INSERT INTO works(rowid,heading,body,scope) VALUES(?,?,?,?)",
                           (row, doc.content[:4096], doc.content, _project(doc.user_id)))
                batch.append(replace(doc, user_id=str(row)))
            super().ingest(batch)

    def _route(self, query, user_id):
        words = re.findall(r"[^\W_]+", query)
        names = [w for w in words if len(w) > 1 and (w[0].isupper() or w.isdigit())]
        rest = [w for w in words if w not in names]
        with sqlite3.connect(self._directory) as db:
            for group in (names, words):
                terms = list(dict.fromkeys(w.lower() for w in group if len(w) > 1))[:64]
                if not terms:
                    continue
                expression = " OR ".join('"' + t + '"' for t in terms)
                hit = db.execute(
                    "SELECT rowid FROM works WHERE works MATCH ? AND scope=? "
                    "ORDER BY bm25(works, 5, 1), rowid LIMIT 1",
                    (expression, _project(user_id))).fetchone()
                if hit:
                    return hit[0], " ".join(rest) if group is names and rest else query
        return None, query

    def retrieve(self, query, k=10, user_id=None, query_timestamp=None, filters=None):
        from memory_book.token_budget import TokenCounter
        if type(k) is not int or not 0 <= k <= 50:
            raise ValueError("k must be between 0 and 50")
        budget = self._recall_options(filters)["budget_tokens"]
        counter = TokenCounter("cl100k_base")
        docs, selected = [], []
        with self._lock:
            row, passage_query = self._route(query, user_id)
            raw = {"adapter_version": "document-routing-v1", "selected_source_spans": selected,
                   "passage_query": passage_query, "native": None}
            if row is not None and k and budget:
                doc = self._documents[row]
                if doc.user_id != user_id:
                    raise RuntimeError("Cross-user directory match")
                project = _project(str(row))
                with _memory_book_class()(self._path) as book:
                    result = book.recall(passage_query, project=project, limit=k,
                                         budget_chars=100_000, use_cache=False)
                raw["native"] = result
                original = doc.content
                # Divide the actual budget among the returned pages. Limit
                # window growth using a character estimate, then check exact
                # counts on both the content and joined bundle before return.
                target = budget // max(1, len(result["results"]))
                for hit in result["results"]:
                    if not all(r["project"] == project and
                               self._sources[(project, r["session_id"])]["document_id"] == doc.id
                               for r in hit["source_refs"]):
                        raise RuntimeError("Inconsistent routed source")
                    spans = self._source_spans(hit, original)
                    if not spans:
                        continue
                    center = (spans[0][0] + spans[-1][1]) // 2
                    width = min(target * 4, len(original))
                    while width:
                        start = min(max(0, center - width // 2), len(original) - width)
                        end = start + width
                        content = original[start:end]
                        if counter.count(content) <= target:
                            break
                        width = width * 9 // 10
                    if not width or not content.strip():
                        continue
                    if any(s["spans"] == [[start, end]] for s in selected):
                        continue
                    if counter.count("\n\n".join([d.content for d in docs] + [content])) > budget:
                        break
                    docs.append(Document(id=doc.id, content=content, source_ids=[doc.id], user_id=user_id))
                    selected.append({"document_id": doc.id, "page_id": hit["id"],
                                     "spans": [[start, end]]})
            with (self._path.parent / "ai-memory-book-retrieval.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps({"query": query, "user_id": user_id, "k": k, "filters": filters,
                                      "documents": [d.__dict__ for d in docs],
                                      "provider_raw": raw}, ensure_ascii=False) + "\n")
            return docs, raw
