"""Exact guarded allocation with one shared source/query ranking.

Install unchanged as memory_bench.memory.ai_memory_book_sections_optimized_core.
The frozen guard computes the same lexical and density ranking once for each
of its two allocations.  This module shares that ranking, retaining the exact
floating-point evaluation order and both original allocation formulas.  It
does not cache queries, change scores, select new spans, or inspect labels.
"""
from __future__ import annotations

from memory_bench.memory import ai_memory_book_sections_guard_core as frozen

POLICY = frozen.POLICY
IMPLEMENTATION = "shared-ranking-v1"


def _pack(text, offsets, centers, k, budget, counter, *, frontload):
    """Run one of the two frozen packers over an already ordered ranking."""
    length = len(offsets) - 1
    gaps, selected, remaining = [(0, length)], [], budget
    for _ in range(min(k, budget)):
        if not gaps or remaining <= 0:
            break
        slots = k - len(selected)
        if frontload:
            usable = max(1, remaining - 3 * (slots - 1))
            nominal = max(1, usable // slots)
            target = (max(1, int(usable * 1.5 / (slots + .5)))
                      if len(selected) == 0 else nominal)
        else:
            target = max(1, (remaining - 3 * (slots - 1)) // slots)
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


def windows(text, index, question, k, budget, counter):
    """Return exactly the frozen spans and complete occurrence-guard receipt."""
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
        # _adjusted_scores has the same summation order and stable tie breaks
        # as v2._windows.  Prefix sums would change floating-point rounding.
        ranking = frozen._adjusted_scores(question, blocks, length, budget, k)
        centers = [center for _, center in ranking]
        baseline_spans = _pack(text, offsets, centers, k, budget, counter, frontload=False)
        adaptive_spans = _pack(text, offsets, centers, k, budget, counter, frontload=True)
    return frozen.choose(text, question, baseline_spans, adaptive_spans)
