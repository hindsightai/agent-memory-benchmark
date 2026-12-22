"""Optional deterministic expansion of short, subject-first note headings.

Adds aliases at ingestion only. Retrieval, prefix size, lifecycle rules and
audit format (including the tagged log filename) are inherited unchanged.
This convention is ambiguous in free prose. Unmarked words can be mentions.
"""

from dataclasses import replace
import re

from memory_bench.memory.ai_memory_book_tagged import (
    AIMemoryBookTaggedProvider, _name, _tags, _PREDICATE,
)

# Stop at common clause boundaries before considering aliases. No corpus
# vocabulary, document identifiers, query terms or scorer fields are used.
_BOUNDARY = re.compile(
    r"[:;()\n=!?]|\.(?:\s|$)|\s[-–—]\s|"
    r"\b(?:for|from|with|via|in|on|of|by|at|to|as|and|or|but|if|when|"
    r"[a-z]{3,}(?:es|ed|ing))\b", re.I)
_SEPARATE = re.compile(r"\s*[,|]\s*|\s+/\s+")
_IDENTIFIER = re.compile(r"[\w@.+/#-]+")


def _heading_names(text: str) -> set[str]:
    head = text.lstrip()[:180]
    first = _IDENTIFIER.match(head)
    if not first:
        return set()
    root = first.group()
    tail = head[first.end():].strip()
    clause = _BOUNDARY.split(_PREDICATE.split(tail, maxsplit=1)[0], maxsplit=1)[0]
    # A repeated subject often signals the transition to descriptive text.
    label = _name(root)
    if not label:
        return set()
    repeat = re.compile(r"(?<!\w)" + r"[\W_]+".join(map(re.escape, label.split())) + r"(?!\w)", re.I)
    clause = repeat.split(clause, maxsplit=1)[0].strip()
    if not clause or len(clause.split()) > 8:
        return set()
    structured = any(c in root for c in "_./-@") or _SEPARATE.search(clause)
    output = set()
    for chunk in _SEPARATE.split(clause):
        words = _IDENTIFIER.findall(chunk)
        if not words or len(words) > 3:
            continue
        if structured or all(word[:1].isupper() for word in words):
            name = _name(" ".join(words))
            if len(name) >= 2:
                output.add("name:" + name)
        for token in words:
            if (any(c in token for c in "_./-@") or token.isupper()
                    or (token[:1].islower() and any(c.isupper() for c in token))):
                name = _name(token)
                if len(name) >= 2:
                    output.add("name:" + name)
    return output


class AIMemoryBookSubjectProvider(AIMemoryBookTaggedProvider):
    name = "ai-memory-book-subject"
    variant = "subject"
    description = "Local tagged lexical retrieval with short heading aliases."

    def ingest(self, documents):
        enriched = []
        for doc in documents:
            tags = _tags(doc)
            if not any(tag.startswith("name:") for tag in (doc.tags or [])):
                tags.update(_heading_names(doc.content))
            enriched.append(replace(doc, tags=sorted(tags)))
        super().ingest(enriched)
