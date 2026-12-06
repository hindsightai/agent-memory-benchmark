"""Summarize memory-study CL-Bench runs: one row per (set-up, model) from outputs/clbench/hermes-*-<suffix>.

Per question CL-Bench records reward, seconds, tokens, priced cost and memory tool calls (meta.clb_instances).
Prints a markdown table, plus a learning curve (reward by question index) as CSV for charts.

Usage: python clbench/harness/summarize_memstudy.py [--suffix mg15] [--curve out.csv]
"""
import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "clbench"


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="mg15")
    ap.add_argument("--curve")
    a = ap.parse_args()
    rows, curve = [], []
    for f in sorted(ROOT.glob(f"hermes-*-{a.suffix}/clbench/database_exploration.json")):
        run = f.parts[-3]
        arm, model = run.split("-")[1], run[len("hermes-") + len(run.split("-")[1]) + 1:-len(a.suffix) - 1]
        for res in json.loads(f.read_text())["results"]:
            inst = res["meta"].get("clb_instances") or []
            for i, x in enumerate(inst, 1):
                curve.append((arm, model, i, x["reward"]))
            rows.append((arm, model, inst, res["meta"].get("clb_hindsight_bank", "")))
    print("| Set-up | Model | Questions | Mean reward | Accuracy | p50 s | p95 s | $/question | Memory calls/question |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    order = {"none": 0, "default": 1, "rawlog": 2, "inject": 3, "hybrid": 4}
    for arm, model, inst, bank in sorted(rows, key=lambda r: (r[1], order.get(r[0], 9))):
        if not inst:
            print(f"| {arm} | {model} | 0 | | | | | | |")
            continue
        secs = [x["seconds"] for x in inst]
        print(f"| {arm} | {model} | {len(inst)} | {statistics.mean(x['reward'] for x in inst):.3f} | "
              f"{sum(bool(x['correct']) for x in inst)}/{len(inst)} | {pct(secs, .5):.0f} | {pct(secs, .95):.0f} | "
              f"{statistics.mean(x['cost_usd'] for x in inst):.4f} | "
              f"{statistics.mean((x.get('memory_calls') or {}).get('total', 0) for x in inst):.1f} |")
    if a.curve:
        Path(a.curve).write_text("setup,model,question,reward\n" + "".join(f"{s},{m},{q},{r}\n" for s, m, q, r in curve))


if __name__ == "__main__":
    main()
