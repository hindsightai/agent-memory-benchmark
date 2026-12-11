"""Named-source retrieval with diverse, disjoint excerpts from a stored session.

For questions of the form 'source; question', search the source name first
and preserve the entire question for passage ranking. This is an optional
English lexical ranker, independent of any dataset loader, labels or IDs.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import difflib
import json
import math
import re
import sqlite3

from memory_bench.memory.ai_memory_book import _memory_book_class, _project
from memory_bench.memory.ai_memory_book_routed import AIMemoryBookRoutedProvider
from memory_bench.models import Document


_WORD = re.compile(r"[^\W_]+")
_TITLE_STOP = frozenset("""a an and the of by for to from their those between in within under
consider given regarding as is at with on s""".split())
_STOP = _TITLE_STOP.union("""he she i we can could may will would they it its this that no do does
what when who where how why which any such are if or my your our me be there about some into
want have has should shall please was been must did to their all document indicate mention
specify include state information contract agreement clause provision regarding regards""".split())

# English business/legal concepts. Weaker than direct query matches.
_RELATED = (
    "obligations duties covenants undertakings", "authorization consent permission approve",
    "privacy personal data information", "sell sale transfer disclose share distribute",
    "security protect safeguards encryption unauthorized", "access view see inspect",
    "retain keep store storage", "remove delete erase destroy", "payment credit card billing",
    "collect obtain gather receive", "notice notify notification", "use process processing",
    "location geographic gps", "customer client consumer user", "subpoena court law enforcement",
    "advertising marketing promotion", "employees personnel representatives",
    "children minors age", "liability indemnify damages", "fees costs expenses payments",
    "verbally oral orally", "assign assignment transfer", "own ownership title rights",
    "license grant rights", "dispute arbitration jurisdiction", "renew extension extend",
    "term duration expiration expiry", "termination terminate cancel cancellation",
    "survive survival continue remain", "competition competitive compete restrictive",
    "exclusivity exclusive solely", "revenue royalties royalty profit proceeds sales",
    "consideration exchange cash stock shares conversion", "definition means meaning defined",
    "closing conditions consummate consummation", "accurate accuracy correct true",
    "material adverse change effect", "representation represent warranty warrant warranties",
    "efforts reasonable best commercially", "antitrust regulatory hsr competition",
    "proposal offer bid proposals acquisition", "solicitation solicit shop negotiate",
    "approval vote shareholder stockholder", "termination fee expense reimbursement",
)


@lru_cache(65536)
def _stem(term):
    if len(term) > 5 and term.endswith("ies"):
        return term[:-3] + "y"
    return re.sub(r"(?<=\w{4})(?:ing|ed|es|s|e)$", "", term)


def _words(text):
    return [_stem(w) for w in _WORD.findall(text.casefold()) if len(w) > 1 and w not in _STOP]


_CONCEPTS = tuple(tuple(dict.fromkeys(_words(line))) for line in _RELATED)


def _parts(query):
    source, sep, question = query.partition(";")
    if sep and source.strip() and question.strip():
        return source.strip(), question.strip()
    return query.strip(), query.strip()


def _route(db, source, scope):
    expanded = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", source)
    names = re.findall(r'["“]([^"”]+)["”]', source)
    terms = [w for w in _WORD.findall((source + " " + expanded).casefold())
             if len(w) > 1 and w not in _TITLE_STOP]
    for group, order in ((names, "rank"), (terms, "bm25(works,5,1)")):
        keys = list(dict.fromkeys(" ".join(_WORD.findall(s)) for s in group))[:64]
        expression = " OR ".join('"' + t + '"' for t in keys if t)
        if not expression:
            continue
        rows = db.execute("SELECT rowid,heading FROM works WHERE works MATCH ? AND scope=? "
                          f"ORDER BY {order}, rowid LIMIT 8", (expression, scope)).fetchall()
        if rows:
            acronyms = set(re.findall(r"\b[A-Z]{3,}\b", source))

            def initials(row):
                names = set()
                for line in row[1][:1024].splitlines():
                    words = _WORD.findall(line)
                    if 2 <= len(words) <= 10:
                        names.add("".join(w[0] for w in words if w[0].isupper()))
                return len(names & acronyms)

            return (max(rows, key=initials) if acronyms else rows[0])[0]
    return None


def _index(text, counter):
    ids = counter.encoding.encode_ordinary(text)
    decoded, offsets = counter.encoding.decode_with_offsets(ids)
    if decoded != text:
        raise ValueError("tokenization changed source text")
    offsets.append(len(text))
    # Half-stride windows reduce sensitivity to paragraph and section breaks.
    blocks = []
    for i in range(0, len(ids), 80):
        chunk = text[offsets[i]:offsets[min(i + 160, len(ids))]]
        tokens = _words(chunk)
        definitions = [set(_words(m)) for m in re.findall(
            r'[“"]([^”"\n]{1,60})[”"]\s+(?:shall\s+)?(?:means?|refers?\s+to|includes?|is|has\s+the\s+meaning)\b',
            chunk, re.I)]
        lines = chunk.splitlines()
        listing = len(lines) >= 5 and sum(len(line) < 90 for line in lines) > 0.8 * len(lines)
        blocks.append((i + 80, Counter(tokens), frozenset(zip(tokens, tokens[1:])), definitions, listing))
    return offsets, blocks


def _centers(question, blocks):
    words = _words(question)
    vocab = dict.fromkeys(t for _, bag, *_ in blocks for t in bag)
    words = [(difflib.get_close_matches(w, vocab, 1, cutoff=0.88) or [w])[0]
             if len(w) >= 6 and w not in vocab else w for w in words]
    defining = "defin" in question.casefold() or "meaning" in question.casefold()
    exact = dict.fromkeys(words, 1.0)
    weights = exact.copy()
    for concept in _CONCEPTS:
        if exact.keys() & set(concept):
            for term in concept:
                weights.setdefault(term, 0.36)
    df = Counter(t for _, bag, *_ in blocks for t in weights if t in bag)
    for t in weights:
        weights[t] *= 1 + math.log((len(blocks) + 1) / (1 + df[t]))
    bigrams = frozenset(zip(words, words[1:]))
    ranking = []
    for center, bag, pairs, definitions, listing in blocks:
        lexical = sum(w * (2 * bag[t] / (1 + bag[t])) for t, w in weights.items() if t in bag)
        phrase = sum(weights[a] + weights[b] for a, b in sorted(bigrams & pairs))
        score = (lexical + phrase) * (1 + 0.22 * len(exact.keys() & bag.keys()))
        if defining:
            score += 60 * max((len(exact.keys() & d) / len(d) for d in definitions if d), default=0)
        ranking.append((-score * (0.7 if listing else 1), center))
    return [c for _, c in sorted(ranking)]


def _windows(text, index, question, k, budget, counter):
    """Rank contiguous token windows, clipping against earlier selections.

    Retokenize the joined text. Token boundaries can shift when a substring is
    severed or Unicode code points span multiple tokens.
    """
    offsets, blocks = index
    n = len(offsets) - 1
    if not k or not n or not budget or not text.strip():
        return []
    if n <= budget:
        return [(0, len(text))]
    centers = _centers(question, blocks)
    gaps = [(0, n)]
    selected = []
    remaining = budget
    for _ in range(min(k, budget)):
        if not gaps or remaining <= 0:
            break
        target = max(1, (remaining - 3 * (k - len(selected) - 1)) // (k - len(selected)))
        # Avoid fragments near an already selected border if a larger gap exists.
        threshold = min(target, max(b - a for a, b in gaps))
        candidate = next(((c, a, b) for c in centers for a, b in gaps
                          if a <= c < b and b - a >= threshold), None)
        if candidate is None:
            a, b = max(gaps, key=lambda gap: gap[1] - gap[0])
            c = (a + b) // 2
        else:
            c, a, b = candidate
        width = min(target, b - a)
        while width:
            start = max(a, min(c - width // 2, b - width))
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


class AIMemoryBookPassageProvider(AIMemoryBookRoutedProvider):
    name = "ai-memory-book-passage"
    variant = "passage"
    description = "Named-source FTS5 routing and distributed lexical excerpts from MemoryBook sessions."

    def prepare(self, store_dir, unit_ids=None, reset=True):
        super().prepare(store_dir, unit_ids, reset)
        self._last = None

    def retrieve(self, query, k=10, user_id=None, query_timestamp=None, filters=None):
        from memory_book.token_budget import TokenCounter
        if type(k) is not int or not 0 <= k <= 50:
            raise ValueError("k must be between 0 and 50")
        budget = self._recall_options(filters)["budget_tokens"]
        source, question = _parts(query)
        counter = TokenCounter("cl100k_base")
        docs, selected = [], []
        raw = {"adapter_version": "session-passages-v1", "selected_source_spans": selected,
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
                                      "documents": [d.__dict__ for d in docs],
                                      "provider_raw": raw}, ensure_ascii=False) + "\n")
            return docs, raw
