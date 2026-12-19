"""Parse dense aliases in a short identifier-first note before lexical retrieval.

Designed for plain-text exports which concatenate a key, an optional list
of aliases and a sentence. Boundaries are heuristic, especially for titles
and identifiers containing verbs. No document ID or query is used to
infer tags. When name filters are present, resolve those names against the
user's eligible tags and use their spelling for native recall. The larger
8,192-character internal prefix accommodates multi-subject queries. The
caller-provided document count limit applies before tag filtering.
"""
import json
import re
from dataclasses import replace

from memory_bench.memory.ai_memory_book import AIMemoryBookProvider, _project
from memory_bench.memory.ai_memory_book_subject import _heading_names
from memory_bench.memory.ai_memory_book_tagged import (
    AIMemoryBookTaggedProvider, _LOG, _PREDICATE, _name, _predicate, _tags,
)

_KEY = re.compile(r"[\w]+(?:[./-][\w]+)*")
_TOKEN = re.compile(r"[\w@.+/#-]+")
_RELATION = re.compile(
    r"\b(?:depends on|depends upon|links to|uses|requires|needs|"
    r"reports to|refers to|calls|relies on|connects to|belongs to)\b")
_BOUNDARY = re.compile(
    r"[:;()\n=!?]|\.(?:\s|$)|\s[-–—]\s|"
    r"\b(?:the|a|an|we|i|my|it|its|this|that|about|via|for|from|"
    r"with|in|on|at|by|as|and|or|but|if|when|which|where|then)\b", re.I)


_DELIBERATION = re.compile(
    r"\b(?:debating|deliberating|deciding between|considering whether)\b", re.I)
_EXPLICIT = re.compile(r"\b(?:also known as|aka|aliases?)\b", re.I)
_CONNECTORS = {"of", "to", "for", "by", "on", "as", "in", "with", "and", "or"}


def _alias_words(text: str, key: str) -> list[str]:
    """Read a short phrase up to a predicate or a likely sentence start."""
    header = _BOUNDARY.split(_PREDICATE.split(text, 1)[0], 1)[0]
    words = []
    for token in _TOKEN.findall(header):
        if token.istitle() and token.isalpha() and token.lower() not in key.split():
            if words and words[-1].islower():
                break
            if re.fullmatch(r"[A-Z][a-z]{2,}(?:s|ed|ing)", token):
                break
        words.append(token)
        if len(words) == 10:
            break
    return words


def _aliases(text: str) -> set[str] | None:
    text = text.lstrip()[:240]
    first = _KEY.match(text)
    if not first or _EXPLICIT.search(text) or text[first.end():].lstrip().startswith('('):
        return None
    key = _name(first.group())
    components = key.split()
    if len(components) < 2:
        return None
    words = _alias_words(text[first.end():], key)
    aliases = {_name(" ".join(words[i:i + n])) for i in range(len(words))
               for n in (1, 2, 3) if i + n <= len(words)}
    # A numbered object ("platform 12") is more specific than either
    # term individually. Keep the full phrase and its modifiers.
    for noun, number in zip(words, words[1:]):
        if number.isdecimal() and noun.isalpha():
            aliases.difference_update({_name(noun), number})
    if relation := _RELATION.search(key):
        # A relationship involves a target. Naming that target alone
        # should not identify the relationship note.
        target = key[relation.end():].strip()
        aliases.discard(target)
        aliases.difference_update(target.split())
        # Descriptors of the relation often contain other names. Only
        # the whole source, explicit acronyms and whole phrases stand alone.
        source = key[:relation.start()].strip()
        aliases = {name for name in aliases if " " in name or name == source
                   or any(w.isupper() and _name(w) == name for w in words)}
    if len(components) >= 3 and words and words[0].islower():
        # Repeating the head with several modifiers ("grain price",
        # "grain yield") describes facets, not the unqualified head.
        if _name(words[0]) == components[0] and (
            components[0] in map(_name, words[1:]) or
            len(words) > 1 and _name(words[1]) == components[-1]
        ):
            aliases.discard(components[0])
    return {"name:" + value for value in aliases | {key} if len(value) >= 2 and value not in _CONNECTORS}


def _one_edit(left: str, right: str) -> bool:
    """A substitution, adjacent transposition, insertion or deletion."""
    if len(left) > len(right):
        left, right = right, left
    if len(left) < 4 or len(right) - len(left) > 1:
        return False
    i = next((k for k, (a, b) in enumerate(zip(left, right)) if a != b), len(left))
    if len(left) < len(right):
        return left[i:] == right[i + 1:]
    if left == right:
        return True
    # A single substitution gives many unrelated matches on short words.
    if len(left) >= 6 and left[i + 1:] == right[i + 1:]:
        return True
    return left[i:i + 2] == right[i:i + 2][::-1] and left[i + 2:] == right[i + 2:]


def _lookup(query: str, filters: dict | None, tag_sets):
    """Turn requested fuzzy names into exact tag alternatives within the user's scope."""
    accepts = _predicate(filters)
    if not filters or not filters.get("narrow_any") or not query.strip():
        return query, accepts
    exact, fuzzy = set(), set()
    for clause in filters["narrow_any"]:
        for tag in clause["tags"]:
            if not tag.startswith("name:"):
                return query, accepts
            (fuzzy if clause.get("resolve") == "fuzzy" else exact).add(tag)
    within_scope = _predicate({k: v for k, v in filters.items() if k != "narrow_any"})
    eligible = {tag for tags in tag_sets if within_scope(tags)
                for tag in tags if tag.startswith("name:")}
    names = eligible & (exact | fuzzy)
    for tag in fuzzy - eligible:
        words = tag[5:].split()
        for candidate in eligible:
            proposal = candidate[5:].split()
            if len(words) != len(proposal):
                continue
            differing = [(a, b) for a, b in zip(words, proposal) if a != b]
            if len(differing) == 1 and _one_edit(*differing[0]):
                names.add(candidate)
    effective = {**filters, "narrow_any": [{"resolve": "exact", "tags": sorted(names)}]}
    # Retain query order where possible. Sorting makes unmatched fuzzy
    # alternatives and overlaps deterministic across Python hash seeds.
    text = _name(query)
    ordered = sorted((t[5:] for t in names), key=lambda n: (
        text.find(n) if n in text else len(text), -len(n), n))
    terms = dict.fromkeys(word for name in ordered for word in name.split())
    return " ".join(terms) or query, _predicate(effective)


class AIMemoryBookIdentityProvider(AIMemoryBookTaggedProvider):
    name = "ai-memory-book-identity"
    variant = "identity"
    description = "Local subject lookup with short alias phrases and relationship target protection."

    def _recall_options(self, filters):
        return {**super()._recall_options(filters), "budget_chars": 8192}

    def ingest(self, documents):
        enriched = []
        for doc in documents:
            tags = _tags(doc)
            if ("state:current" in tags and _DELIBERATION.search(doc.content)
                    and not any(t.startswith("state:") for t in (doc.tags or []))):
                tags.remove("state:current")
                tags.add("state:open_question")
            if not any(tag.startswith("name:") for tag in (doc.tags or [])):
                aliases = _aliases(doc.content)
                if aliases is None:
                    tags.update(_heading_names(doc.content))
                else:
                    tags = {tag for tag in tags if not tag.startswith("name:")} | aliases
            enriched.append(replace(doc, tags=sorted(tags)))
        super().ingest(enriched)

    def retrieve(self, query: str, k: int = 10, user_id: str | None = None,
                 query_timestamp: str | None = None, filters: dict | None = None):
        with self._lock:
            project = _project(user_id)
            vocabulary = (set(info["tags"]) for (owner, _), info in self._sources.items()
                          if owner == project)
            search, accepts = _lookup(query, filters, vocabulary)
            prefix, raw = AIMemoryBookProvider.retrieve(self, search, k, user_id, query_timestamp)
            selected, documents = [], []
            for doc, span in zip(prefix, raw.get("selected_source_spans", []), strict=True):
                session = self._identities[(project, doc.id)]
                if accepts(set(self._sources[(project, session)]["tags"])):
                    documents.append(doc)
                    selected.append(span)
            result = {**raw, "tag_version": "identity-v1", "prefix_count": len(prefix),
                      "search_query": search, "selected_source_spans": selected,
                      "retained_count": len(documents)}
            with (self._path.parent / _LOG).open("a", encoding="utf-8") as log:
                log.write(json.dumps({"query": query, "user_id": user_id, "k": k,
                                      "filters": filters, "documents": [d.__dict__ for d in documents],
                                      "provider_raw": result}, ensure_ascii=False) + "\n")
            return documents, result
