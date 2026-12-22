"""Portable source-only guard for the frozen frontload150 allocation.

Install unchanged as memory_bench.memory.ai_memory_book_sections_guard_core.
This is an explicit portability adaptation of the round7 frozen allocator
and occurrence guard, restricted to the sole selected frontload policy.
There are no report-path imports, benchmark IDs, labels or gold inputs.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
import re

from memory_bench.memory import ai_memory_book_sections_v2 as previous

POLICY = "guard-frontload-150"
NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?:%)?(?!\w)")


def _adjusted_scores(question, blocks, length, budget, k):
    scores = previous._scores(question, blocks)
    density = previous.baseline.DENSITY * min(1, max(0, (length / max(1, budget) - 2) / 2))
    radius = budget / max(1, k)
    ordered = sorted((center, score) for score, center in scores)
    points = [center for center, _ in ordered]
    adjusted = []
    for score, center in scores:
        a = bisect_left(points, center - radius)
        b = bisect_right(points, center + radius)
        local = sum(value * (1 - abs(location - center) / radius)
                    for location, value in ordered[a:b])
        adjusted.append((score + density * local, center))
    return sorted(adjusted, key=lambda value: (-value[0], value[1]))


def _adaptive_windows(text, index, question, k, budget, counter):
    """The frozen frontload150 branch, with its unused policy switch removed."""
    offsets, blocks = index
    length = len(offsets) - 1
    if not k or not length or not budget or not text.strip():
        return []
    if length <= budget:
        return [(0, len(text))]
    ranked = _adjusted_scores(question, blocks, length, budget, k)
    centers = [center for _, center in ranked]
    gaps, selected, remaining = [(0, length)], [], budget
    for _ in range(min(k, budget)):
        if not gaps or remaining <= 0:
            break
        slots = k - len(selected)
        usable = max(1, remaining - 3 * (slots - 1))
        nominal = max(1, usable // slots)
        target = max(1, int(usable * 1.5 / (slots + .5))) if len(selected) == 0 else nominal
        threshold = min(target, max(b - a for a, b in gaps))
        selected_center = next(((center, a, b) for center in centers for a, b in gaps
                                if a <= center < b and b - a >= threshold), None)
        if selected_center is None:
            a, b = max(gaps, key=lambda gap: gap[1] - gap[0])
            center = (a + b) // 2
        else:
            center, a, b = selected_center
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


def contained(start, end, spans):
    return any(left <= start and end <= right for left, right in spans)


def anchors(text, question, baseline_spans):
    """Match complete original-source occurrences before span containment."""
    wanted = set(previous._words(question))
    numbers = set(NUMBER.findall(question))
    found = []
    for match in previous.baseline._WORD.finditer(text):
        if contained(match.start(), match.end(), baseline_spans):
            for term in sorted(set(previous._words(match.group())) & wanted):
                found.append({"start": match.start(), "end": match.end(),
                              "kind": "query_term", "value": term})
    for match in NUMBER.finditer(text):
        if match.group() in numbers and contained(match.start(), match.end(), baseline_spans):
            found.append({"start": match.start(), "end": match.end(),
                          "kind": "query_number", "value": match.group()})
    found.sort(key=lambda item: (item["start"], item["end"], item["kind"], item["value"]))
    return found, sorted(wanted), sorted(numbers)


def choose(text, question, baseline_spans, adaptive_spans):
    """Preserve every baseline query occurrence, or return exact v2."""
    found, wanted, numbers = anchors(text, question, baseline_spans)
    evidence = [{**item, "retained": contained(item["start"], item["end"], adaptive_spans)}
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
    """One fixed policy; returns spans plus the complete source-only receipt."""
    if type(k) is not int or type(budget) is not int or k < 0 or budget < 0:
        raise ValueError("Nonnegative integer limits required")
    baseline_spans = previous._windows(text, index, question, k, budget, counter)
    adaptive_spans = _adaptive_windows(text, index, question, k, budget, counter)
    return choose(text, question, baseline_spans, adaptive_spans)
