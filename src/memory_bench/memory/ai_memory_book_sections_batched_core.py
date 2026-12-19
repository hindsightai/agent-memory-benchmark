"""Exact shared-ranking allocation with request-local batched anchor words.

Install unchanged as memory_bench.memory.ai_memory_book_sections_batched_core.
The ranking and both packers are the frozen shared-ranking implementation.
Only the occurrence guard's repeated source-word normalization is batched.
Complete words are matched on the original source before span containment;
case folding, word filtering, Porter output and receipt order stay unchanged.
No source index work is moved outside the call and no result cache is kept.
"""
from __future__ import annotations

from collections import Counter

from memory_bench.memory import ai_memory_book_sections_guard_core as frozen
from memory_bench.memory import ai_memory_book_sections_optimized_core as shared

POLICY = frozen.POLICY
IMPLEMENTATION = "shared-ranking-batched-anchors-v1"
_BATCH_WORDS = 4096


def anchors(text, question, baseline_spans):
    """Return the frozen complete occurrences using batched Porter calls.

    A case-folded raw word can contain several regex words (for example an
    uppercase dotted I introduces a combining mark). Retain each raw word's
    full normalized slice, including SQLite outputs containing spaces.
    Temporary maps live only for this call. Chunking bounds each SQLite batch
    and remains correct when the existing normalizer dictionary evicts items.
    """
    normalizer = frozen.previous.baseline
    wanted = set(frozen.previous._words(question))
    numbers = set(frozen.NUMBER.findall(question))
    matches, ranges, inputs = [], {}, []
    for match in normalizer._WORD.finditer(text):
        start, end = match.span()
        if not frozen.contained(start, end, baseline_spans):
            continue
        folded = match.group().casefold()
        matches.append((start, end, folded))
        if folded not in ranges:
            begin = len(inputs)
            inputs.extend(word for word in normalizer._WORD.findall(folded)
                          if len(word) > 1 and word not in normalizer._STOP)
            ranges[folded] = (begin, len(inputs))
    normalized = []
    for begin in range(0, len(inputs), _BATCH_WORDS):
        normalized.extend(normalizer.PORTER(inputs[begin:begin + _BATCH_WORDS]))
    terms = {word: sorted(set(normalized[begin:end]) & wanted)
             for word, (begin, end) in ranges.items()}
    found = []
    for start, end, folded in matches:
        for term in terms[folded]:
            found.append({"start": start, "end": end,
                          "kind": "query_term", "value": term})
    for match in frozen.NUMBER.finditer(text):
        if match.group() in numbers and frozen.contained(match.start(), match.end(), baseline_spans):
            found.append({"start": match.start(), "end": match.end(),
                          "kind": "query_number", "value": match.group()})
    found.sort(key=lambda item: (item["start"], item["end"], item["kind"], item["value"]))
    return found, sorted(wanted), sorted(numbers)


def choose(text, question, baseline_spans, adaptive_spans):
    """Apply the unchanged adoption rule and complete frozen receipt schema."""
    found, wanted, numbers = anchors(text, question, baseline_spans)
    evidence = [{**item, "retained": frozen.contained(item["start"], item["end"], adaptive_spans)}
                for item in found]
    missing = [item for item in evidence if not item["retained"]]
    if not found:
        adopted = False
        reason = "fallback_no_baseline_query_anchors"
    elif missing:
        adopted = False
        reason = "fallback_missing_baseline_query_anchors"
    else:
        adopted = True
        reason = "adopt_all_baseline_query_anchors_preserved"
    selected = adaptive_spans if adopted else baseline_spans
    counts = Counter(item["kind"] for item in evidence)
    omitted = Counter(item["kind"] for item in missing)
    audit = {
        "adopted_adaptive": adopted, "reason": reason,
        "query_terms": wanted, "query_numbers": numbers,
        "baseline_spans": [list(span) for span in baseline_spans],
        "adaptive_spans": [list(span) for span in adaptive_spans],
        "output_changed_from_v2": list(selected) != list(baseline_spans),
        "baseline_query_anchor_count": len(found), "omitted_anchor_count": len(missing),
        "baseline_anchor_counts_by_kind": dict(counts),
        "omitted_anchor_counts_by_kind": dict(omitted),
        "query_anchor_occurrences": evidence,
    }
    return list(selected), audit


def windows(text, index, question, k, budget, counter):
    """Keep shared-ranking spans and batch only occurrence normalization."""
    if type(k) is not int or type(budget) is not int or k < 0 or budget < 0:
        raise ValueError("Nonnegative integer limits required")
    offsets, blocks = index
    length = len(offsets) - 1
    if not k or not length or not budget or not text.strip():
        baseline_spans, adaptive_spans = [], []
    elif length <= budget:
        baseline_spans = [(0, len(text))]
        adaptive_spans = [(0, len(text))]
    else:
        ranking = frozen._adjusted_scores(question, blocks, length, budget, k)
        centers = [center for _, center in ranking]
        baseline_spans = shared._pack(text, offsets, centers, k, budget, counter, frontload=False)
        adaptive_spans = shared._pack(text, offsets, centers, k, budget, counter, frontload=True)
    return choose(text, question, baseline_spans, adaptive_spans)
