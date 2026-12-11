"""Opt-in section retrieval with small, explicit general concept expansions.

The source router, section index, scoring weights, definition rule and exact
source window packer retain the prior policy. Three general synonym groups
bridge common wording mismatches. No source IDs, filenames, query categories,
gold spans or benchmark answers enter retrieval.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
import difflib
import math
import json
import sqlite3

from memory_bench.memory import ai_memory_book_sections as baseline
from memory_bench.memory.ai_memory_book import _memory_book_class, _project
from memory_bench.models import Document

_parts = baseline._parts
_route = baseline._route
_words = baseline._words


_index = baseline._index

# General legal/information-management aliases; direct query matches retain
# their original larger weight. These contain no benchmark names or answers.
_EXTRA_CONCEPTS = tuple(tuple(dict.fromkeys(_words(group))) for group in (
    "retain keep store storage record recording archive archives log logs",
    "ordinary course conduct business operations operating",
    "audit auditing auditor auditors inspect inspection examine examination",
))


def _scores(question, blocks):
    words = _words(question)
    vocab = dict.fromkeys(term for _, bag, *_ in blocks for term in bag)
    def normalize(values):
        return [(difflib.get_close_matches(word, vocab, 1, cutoff=.88) or [word])[0]
                if len(word) >= 6 and word not in vocab else word for word in values]
    words = normalize(words)
    defining = "defin" in question.casefold() or "meaning" in question.casefold()
    exact = dict.fromkeys(words, 1.0)
    weights = exact.copy()
    for concept in baseline._CONCEPTS + _EXTRA_CONCEPTS:
        if exact.keys() & set(concept):
            for term in concept:
                weights.setdefault(term, baseline.SYN)
    frequencies = Counter(term for _, bag, *_ in blocks for term in weights if term in bag)
    for term in weights:
        weights[term] *= 1 + math.log((len(blocks) + 1) / (1 + frequencies[term]))
    bigrams = frozenset(zip(words, words[1:]))
    ranking = []
    for center, bag, pairs, definitions, listing, heading in blocks:
        lexical = sum(weight * 2 * bag[term] / (1 + bag[term])
                      for term, weight in weights.items() if term in bag)
        phrase = sum(weights[a] + weights[b] for a, b in sorted(bigrams & pairs))
        score = (lexical + baseline.PAIR * phrase) * (1 + baseline.COVER * len(exact.keys() & bag.keys()))
        if defining:
            score += baseline.DEFINITION * max(
                (len(exact.keys() & definition) / len(definition)
                 for definition in definitions if definition), default=0)
        score += baseline.HEADER * sum(weights[word] for word in dict.fromkeys(heading[1]) if word in weights)
        ranking.append((score * (baseline.PENALTY if listing else 1), center))
    anchors = {}
    for (score, _), block in zip(ranking, blocks):
        start, heading = block[-1]
        if start and set(heading) & weights.keys():
            anchors[start + 80] = max(anchors.get(start + 80, 0), score * baseline.ANCHOR)
    return ranking + [(score, center) for center, score in anchors.items()]


def _windows(text, index, question, k, budget, counter):
    offsets, blocks = index
    length = len(offsets) - 1
    if not k or not length or not budget or not text.strip():
        return []
    if length <= budget:
        return [(0, len(text))]
    scores = _scores(question, blocks)
    density = baseline.DENSITY * min(1, max(0, (length / max(1, budget) - 2) / 2))
    radius = budget / max(1, k)
    ordered = sorted((center, score) for score, center in scores)
    points = [center for center, _ in ordered]
    adjusted = []
    for score, center in scores:
        a = bisect_left(points, center - radius)
        b = bisect_right(points, center + radius)
        local = sum(value * (1 - abs(location - center) / radius) for location, value in ordered[a:b])
        adjusted.append((score + density * local, center))
    centers = [center for _, center in sorted(adjusted, key=lambda value: (-value[0], value[1]))]
    gaps, selected, remaining = [(0, length)], [], budget
    for _ in range(min(k, budget)):
        if not gaps or remaining <= 0:
            break
        target = max(1, (remaining - 3 * (k - len(selected) - 1)) // (k - len(selected)))
        threshold = min(target, max(b - a for a, b in gaps))
        candidate = next(((center, a, b) for center in centers for a, b in gaps
                          if a <= center < b and b - a >= threshold), None)
        if candidate is None:
            a, b = max(gaps, key=lambda gap: gap[1] - gap[0])
            center = (a + b) // 2
        else:
            center, a, b = candidate
        width = min(target, b - a)
        while width:
            start = max(a, min(center - width // 2, b - width))
            stop = start + width
            left, right = offsets[start], offsets[stop]
            piece = text[left:right]
            usage = counter.count("\n\n".join([text[x:y] for x, y in selected] + [piece]))
            if not piece.strip():
                width = 0
                break
            if usage <= budget:
                break
            width -= max(1, usage - budget)
        if not width:
            break
        selected.append((left, right))
        remaining = budget - usage
        gaps.remove((a, b))
        gaps.extend((x, y) for x, y in ((a, start), (stop, b)) if x < y)
    return selected


class AIMemoryBookSectionsV2Provider(baseline.AIMemoryBookSectionsProvider):
    name = "ai-memory-book-sections-v2"
    variant = "sections-v2"
    description = "Scoped exact-source section retrieval with explicit general aliases."

    def retrieve(self, query, k=10, user_id=None, query_timestamp=None, filters=None):
        from memory_book.token_budget import TokenCounter

        if type(k) is not int or not 0 <= k <= 50:
            raise ValueError("k must be between 0 and 50")
        budget = self._recall_options(filters)["budget_tokens"]
        source, question = _parts(query)
        counter = TokenCounter("cl100k_base")
        docs, selected = [], []
        raw = {"adapter_version": "session-sections-v2", "selected_source_spans": selected,
               "passage_query": question, "session": None, "project": None}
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
                for a, b in _windows(text, index, question, k, budget, counter):
                    docs.append(Document(id=doc.id, content=text[a:b], source_ids=[doc.id], user_id=user_id))
                    selected.append({"document_id": doc.id, "spans": [[a, b]]})
            with (self._path.parent / "ai-memory-book-retrieval.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps({"query": query, "user_id": user_id, "k": k, "filters": filters,
                                      "documents": [doc.__dict__ for doc in docs], "provider_raw": raw},
                                     ensure_ascii=False) + "\n")
            return docs, raw
