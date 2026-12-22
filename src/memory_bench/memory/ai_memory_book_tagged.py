"""Optional local subject, lifecycle and caller-tag filtering for short notes.

Install alongside ai_memory_book.py as memory_bench.memory.ai_memory_book_tagged.
Only the caller's tags and the document body are used at ingest. Names are
heuristic, intended for subject-first notes, explicit aliases or short headings.
Missing aliases, mentions mistaken for names and ambiguous tense are possible.
An approximate match never changes a caller's scope requirement. This is a
filter on the native top-k prefix. It cannot recover an absent source and
never substitutes a lower-ranked hit for an excluded one.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re

from memory_bench.memory.ai_memory_book import AIMemoryBookProvider, _project
from memory_bench.models import Document

VERSION = "subject-tags-v1"
_LOG = "ai-memory-book-tagged-retrieval.jsonl"
_WORD = re.compile(r"[\w@.+/#-]+", re.UNICODE)
_HISTORY = re.compile(
    r"\b(?:historical|obsolete|deprecated|retired|superseded|formerly|"
    r"previously used|no longer|replaced (?:by|with)|was replaced)\b", re.I)
_OPEN = re.compile(
    r"\b(?:unresolved|undecided|open question|not (?:yet )?decided|"
    r"pending decision|to be determined|under consideration)\b", re.I)
_ALIAS = re.compile(
    r"\b(?:also known as|aka|aliases?)\s*[:=]?\s*([^.;\n()]{1,80})|\(([^()\n]{1,60})\)", re.I)
_PREDICATE = re.compile(
    r"\b(?:is|are|was|were|has|have|will|must|should|can|uses?|requires?|"
    r"depends?|runs?|supports?|needs?|provides?|allows?|the|we|our|this)\b", re.I)


def _name(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", value.lower()))


def _subjects(text: str) -> set[str]:
    """Prefer the leading identifier. Avoid promoting entities in later prose."""
    head = text.lstrip()[:240]
    first = _WORD.match(head)
    if not first:
        return set()
    title = re.split(r"[:\n(=]|\s[-–—]\s", head, maxsplit=1)[0]
    prefix = _PREDICATE.split(title, maxsplit=1)[0].strip()
    names = {_name(first.group())}
    if prefix and 1 < len(prefix.split()) <= 4:
        names.add(_name(prefix))
    # Retain acronym, numeric and orthographic variants in an initial alias run.
    # The body's explicit alias syntax takes precedence over this weak signal.
    root = _name(first.group()).replace(" ", "")
    for word in _WORD.findall(prefix)[1:6]:
        name = _name(word)
        flat = name.replace(" ", "")
        if not flat or not root:
            continue
        if (word.isupper() or any(c.isdigit() for c in word)
                or (len(flat) >= 2 and (root.startswith(flat) or flat.startswith(root)))):
            names.add(name)
    for alias in _ALIAS.finditer(head):
        values = alias.group(1) or alias.group(2)
        values = re.sub(r"^\s*(?:aka|also known as|aliases?)\s*[:=]?\s+", "", values, flags=re.I)
        for value in re.split(r"[,;]|\s+or\s+", values, flags=re.I):
            if 1 <= len(value.split()) <= 4:
                names.add(_name(value))
    return {"name:" + n for n in names if n}


def _strings(values) -> set[str]:
    if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
        raise ValueError("expected a list of string tags")
    return set(values)


def _tags(document: Document) -> set[str]:
    tags = _strings(document.tags if document.tags is not None else [])
    if not any(t.startswith("name:") for t in tags):
        tags.update(_subjects(document.content))
    if not any(t.startswith("state:") for t in tags):
        state = ("historical" if _HISTORY.search(document.content)
                 else "open_question" if _OPEN.search(document.content) else "current")
        tags.add("state:" + state)
    return tags


def _trigrams(text: str) -> set[str]:
    padded = "  " + text + " "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def _similar(requested: str, actual: str) -> bool:
    if requested == actual:
        return True
    if not requested.startswith("name:") or not actual.startswith("name:"):
        return False
    left, right = requested[5:], actual[5:]
    if min(len(left), len(right)) < 4 or len(left.split()) != len(right.split()):
        return False
    a, b = _trigrams(left), _trigrams(right)
    # At least half the padded trigrams agree (Sørensen-Dice).
    return 4 * len(a & b) >= len(a) + len(b)


def _predicate(filters: dict | None):
    filters = {} if filters is None else filters
    if not isinstance(filters, dict) or filters.keys() - {"all", "any", "none", "narrow", "narrow_any"}:
        raise ValueError("unsupported tag filter")
    required, forbidden = (_strings(filters.get(k, [])) for k in ("all", "none"))
    groups, alternatives = (filters.get(k, []) for k in ("any", "narrow_any"))
    if not isinstance(groups, list) or not isinstance(alternatives, list):
        raise ValueError("invalid filter group")
    clauses = [_strings(group) for group in groups]
    if narrow := _strings(filters.get("narrow", [])):
        clauses.append(narrow)
    exact, fuzzy = set(), set()
    for branch in alternatives:
        if (not isinstance(branch, dict) or branch.keys() - {"tags", "resolve"}
                or branch.get("resolve", "exact") not in ("exact", "fuzzy")):
            raise ValueError("invalid narrow_any clause")
        target = fuzzy if branch.get("resolve") == "fuzzy" else exact
        target.update(_strings(branch.get("tags")))

    def accepts(tags):
        if not required <= tags or forbidden & tags or any(not group & tags for group in clauses):
            return False
        if not alternatives or (exact | fuzzy) & tags:
            return True
        return any(_similar(q, tag) for q in fuzzy for tag in tags)

    return accepts


class AIMemoryBookTaggedProvider(AIMemoryBookProvider):
    name = "ai-memory-book-tagged"
    variant = "tagged"
    description = "Local lexical recall with caller tags, inferred note subjects and states, and prefix filtering."
    supports_filters = True

    def prepare(self, store_dir: Path, unit_ids: set[str] | None = None,
                reset: bool = True) -> None:
        with self._lock:
            super().prepare(store_dir, unit_ids, reset)
            if reset:
                (Path(store_dir) / _LOG).unlink(missing_ok=True)
            elif any("tags" not in item for item in self._sources.values()):
                raise RuntimeError("tagged retrieval requires a tagged source map")

    def ingest(self, documents: Sequence[Document]) -> None:
        with self._lock:
            tagged = [(_project(d.user_id), d.id, sorted(_tags(d))) for d in documents]
            super().ingest(documents)
            for project, doc_id, tags in tagged:
                session = self._identities[(project, doc_id)]
                self._sources[(project, session)]["tags"] = tags
            tmp = self._mapping_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(self._sources.values()), ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._mapping_path)

    def retrieve(self, query: str, k: int = 10, user_id: str | None = None,
                 query_timestamp: str | None = None, filters: dict | None = None):
        accepts = _predicate(filters)
        with self._lock:
            prefix, raw = super().retrieve(query, k, user_id, query_timestamp)
            project = _project(user_id)
            selected, documents = [], []
            for doc, span in zip(prefix, raw.get("selected_source_spans", []), strict=True):
                session = self._identities[(project, doc.id)]
                if accepts(set(self._sources[(project, session)]["tags"])):
                    documents.append(doc)
                    selected.append(span)
            result = {**raw, "tag_version": VERSION, "prefix_count": len(prefix),
                      "selected_source_spans": selected, "retained_count": len(documents)}
            with (self._path.parent / _LOG).open("a", encoding="utf-8") as log:
                log.write(json.dumps({"query": query, "user_id": user_id, "k": k,
                                      "filters": filters, "documents": [d.__dict__ for d in documents],
                                      "provider_raw": result}, ensure_ascii=False) + "\n")
            return documents, result
