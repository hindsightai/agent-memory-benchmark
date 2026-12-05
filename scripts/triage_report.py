"""Compare triagebench runs: python scripts/triage_report.py RUN_NAME [RUN_NAME ...] [--split stream] [--window 50]

Reads outputs/triagebench/<run>/triage/<split>.json (one rollout each) and prints, per run: accuracy
overall and per window of tickets, accuracy per rule a ticket needs, the repeat-mistake rate (wrong
on a ticket whose rule an earlier resolution already taught), and per window the agent's seconds
(median), memory calls, input tokens and cost per ticket.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ONCE = {"DUP", "NOT_DUP"}  # every duplicate is new: no earlier resolution teaches it


def rows(run: str, split: str) -> tuple[list[dict], dict]:
    files = sorted(Path(f"outputs/triagebench/{run}/triage").glob("*.json"))  # one split per run
    path = Path(f"outputs/triagebench/{run}/triage/{split}.json")
    r = json.loads((path if path.exists() else files[0]).read_text())
    meta = r["results"][0]["meta"]
    return meta["trg_tickets"], meta


def pct(xs) -> str:
    xs = list(xs)
    return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"


def main() -> None:
    args = sys.argv[1:]
    split = args[args.index("--split") + 1] if "--split" in args else "stream"
    win = int(args[args.index("--window") + 1]) if "--window" in args else 50
    runs = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
    data = {run: rows(run, split) for run in runs}
    n = min(len(t) for t, _ in data.values())
    print(f"split {split}, first {n} tickets of each run\n")
    head = f"{'':28}" + "".join(f"{run[:16]:>17}" for run in runs)
    print(head)

    def line(label, f):
        print(f"{label:28}" + "".join(f"{f(t[:n], m):>17}" for t, m in data.values()))

    line("accuracy", lambda t, m: pct(x["correct"] for x in t))
    for a in range(0, n, win):
        line(f"  tickets {a + 1}-{min(a + win, n)}", lambda t, m, a=a: pct(x["correct"] for x in t[a:a + win]))
    for k in sorted({x["kind"] for t, _ in data.values() for x in t[:n]}):
        line(f"  kind {k}", lambda t, m, k=k: pct(x["correct"] for x in t if x["kind"] == k))
    needs = sorted({nd for t, _ in data.values() for x in t[:n] for nd in x["needs"]})
    for nd in needs:
        line(f"  needs {nd}", lambda t, m, nd=nd: f"{sum(x['correct'] for x in t if nd in x['needs'])}/{sum(nd in x['needs'] for x in t)}")

    def repeat(t, m):
        seen, wrong, taught = set(), 0, 0
        for x in t:
            rules = set(x["needs"]) - ONCE
            if rules & seen:
                taught += 1
                wrong += not x["correct"]
            seen |= rules
        return f"{wrong}/{taught}"
    line("repeat mistakes", repeat)
    for a in range(0, n, win):
        sl = slice(a, a + win)
        line(f"  {a + 1}-{min(a + win, n)} p50 seconds", lambda t, m, sl=sl: f"{statistics.median(x['seconds'] for x in t[sl]):.1f}")
        line(f"  {a + 1}-{min(a + win, n)} memory calls", lambda t, m, sl=sl: f"{statistics.mean(x['memory_calls'] for x in t[sl]):.1f}")
        line(f"  {a + 1}-{min(a + win, n)} input tok (k)", lambda t, m, sl=sl: f"{statistics.mean(x['input_tokens'] + x['cache_read_tokens'] + x['cache_write_tokens'] for x in t[sl]) / 1000:.1f}")
    line("$ per ticket (Haiku)", lambda t, m: f"{sum(x['cost_usd'] for x in t) / len(t):.4f}")
    line("bank wait s (all)", lambda t, m: f"{m.get('trg_bank_wait_s') or 0:.0f}")
    line("wall s (all)", lambda t, m: f"{m.get('trg_wall_s') or 0:.0f}")


if __name__ == "__main__":
    main()
