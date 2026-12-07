"""Summarize memory-study DolphinBench results: one row per (set-up, model).

Reads the per-test JSON files `setups.py test` writes (any directory, recursively) and prints a markdown
table with quality, speed, answer cost and memory calls, then the write-side cost of each set-up.

Answer cost is priced from the agent's token counts (prices.json): on a subscription Hermes reports
"included" cost, so its own estimate is 0. Quality: `passed` is decided only once judge checks are graded;
until then a test with judge checks counts only if its deterministic checks already failed it.

Usage: python dolphinbench/harness/summarize.py outputs/memstudy/smoke [--bank-usage F.jsonl] [--replay-usage F.jsonl]
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

PRICES = json.loads((Path(__file__).with_name("prices.json")).read_text())


def answer_cost(usage: dict, model: str) -> float:
    p = PRICES[model]
    read, write = usage.get("cache_read_tokens") or 0, usage.get("cache_write_tokens") or 0
    fresh = (usage.get("input_tokens") or 0) - read - write   # Hermes' input_tokens includes the cache
    if fresh < 0:
        raise ValueError(f"input_tokens below cache read + write ({usage}): check Hermes' usage fields")
    return (fresh * p["input"] + read * p["cache_read"] + write * p["cache_write"]
            + (usage.get("output_tokens") or 0) * p["output"])


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--bank-usage", help="load_with_usage.py output: fact-extraction tokens per saved message")
    ap.add_argument("--replay-usage", action="append", default=[], help="replay-memorymd usage.jsonl (model=path)")
    a = ap.parse_args()

    groups = defaultdict(list)
    for f in Path(a.results).rglob("*.json"):
        r = json.loads(f.read_text())
        if "setup" in r:
            groups[(r["setup"], r["model"])].append(r)

    print("| Set-up | Model | Tests | Failed to run | Passed (decided) | Pending judge | p50 s | p95 s | $/test | Memory calls/test |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (setup, model), rows in sorted(groups.items()):
        ok = [r for r in rows if r.get("exit") == 0 and r.get("usage")]
        decided = [r for r in ok if r.get("passed") is not None]
        secs = [r["seconds"] for r in ok]
        cost = [answer_cost(r["usage"], model) for r in ok]
        print(f"| {setup} | {model} | {len(rows)} | {len(rows) - len(ok)} | "
              f"{sum(bool(r['passed']) for r in decided)}/{len(decided)} | {len(ok) - len(decided)} | "
              f"{pct(secs, .5):.0f} | {pct(secs, .95):.0f} | {statistics.mean(cost) if cost else 0:.4f} | "
              f"{statistics.mean(r['memory_calls'] for r in ok) if ok else 0:.1f} |")

    if a.bank_usage:
        rows = [json.loads(line) for line in Path(a.bank_usage).read_text().splitlines()]
        good = [r["usage"] for r in rows if r.get("ok") and r.get("usage")]
        print(f"\nHindsight bank write (fact extraction, server model): {len(good)} saves, "
              f"{sum(u['input_tokens'] for u in good):,} input + {sum(u['output_tokens'] for u in good):,} output tokens. "
              "Consolidation (observations) tokens are not reported by the dev server.")
    for spec in a.replay_usage:
        model, path = spec.split("=", 1)
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        used = [r["usage"] for r in rows if r.get("usage")]
        total = sum(answer_cost(u, model) for u in used)
        print(f"\nMEMORY.md replay with {model}: {len(rows)} turns, ${total:.2f} "
              f"(${total / max(1, len(rows)):.4f}/turn), median {statistics.median(r['seconds'] for r in rows):.0f} s/turn.")


if __name__ == "__main__":
    main()
