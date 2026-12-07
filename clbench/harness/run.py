"""Run ONE CL-Bench rollout with one AMB arm and print its summary as JSON.

CL-Bench (https://github.com/pgasawa/continual-learning-bench) owns the tasks, the
environments and the scoring; this script only:

1. keeps a checkout of it at the commit pinned in `clbench/UPSTREAM`,
2. links AMB's arms (`clbench/systems/`) and extra schedules (`clbench/schedules/`)
   into that checkout, where CL-Bench discovers them,
3. runs `clbench run` for a single rollout and reduces its trace to a summary.

Usage:
    uv run python clbench/harness/run.py --system amb_hindsight --task database_exploration \
        --schedule multi_group_30 --run-index 0 --out /tmp/result.json

The rollout index picks the question order (CL-Bench's permute seeds), so arm A and
arm B at the same index answer the same questions in the same order.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLBENCH = HERE.parent
UPSTREAM_REPO = "https://github.com/pgasawa/continual-learning-bench.git"
UPSTREAM_SHA = (CLBENCH / "UPSTREAM").read_text().strip()
CHECKOUT = Path(os.environ.get("CLBENCH_CHECKOUT") or Path.home() / ".cache" / "amb" / "clbench")


def sh(*cmd: str, cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, stdout=sys.stderr)


def ensure_checkout(task: str) -> Path:
    if not (CHECKOUT / ".git").exists():
        CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        sh("git", "clone", "--filter=blob:none", UPSTREAM_REPO, str(CHECKOUT))
    head = subprocess.run(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != UPSTREAM_SHA:
        sh("git", "-C", str(CHECKOUT), "fetch", "--filter=blob:none", "origin", UPSTREAM_SHA)
        sh("git", "-C", str(CHECKOUT), "checkout", "--detach", UPSTREAM_SHA)
    for src in sorted((CLBENCH / "systems").iterdir()):
        _link(src, CHECKOUT / "src" / "systems" / src.name)
    for task_dir in sorted((CLBENCH / "schedules").iterdir()):
        for src in sorted(task_dir.glob("*.json")):
            _link(src, CHECKOUT / "src" / "tasks" / task_dir.name / "schedules" / src.name)
    marker = CHECKOUT / ".amb-synced"
    if not marker.exists() or marker.read_text().strip() != UPSTREAM_SHA:
        sh("uv", "sync", "--all-extras", cwd=CHECKOUT)
        marker.write_text(UPSTREAM_SHA)
    sh("uv", "run", "clbench", "setup", task, cwd=CHECKOUT)  # idempotent: skips present data
    return CHECKOUT


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() and dst.resolve() == src.resolve():
        return
    if dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        raise RuntimeError(f"{dst} exists in the CL-Bench checkout and is not AMB's link")
    dst.symlink_to(src)


def summarize(trace: dict, stages: list[int]) -> dict:
    outs = sorted(trace["instance_outcomes"], key=lambda o: o["instance_index"])
    # what an arm measured per question itself (the Hermes arms: seconds, tokens, $, memory calls)
    extra = {r["instance_index"]: r for r in ((trace.get("system_artifacts") or {}).get("per_question") or [])}
    if not outs:
        raise RuntimeError("the rollout produced no instance outcomes")

    def part(rows: list[dict]) -> dict:
        right = [o for o in rows if o.get("success")]
        return {
            "n": len(rows),
            "score": round(statistics.mean(o["reward"] for o in rows), 4),
            "accuracy": round(len(right) / len(rows), 4),
            "queries_per_correct": round(statistics.mean(o["metadata"]["num_queries"] for o in right), 2) if right else None,
        }

    # per stage, when the schedule has several (e.g. 20 before and 20 after a migration)
    by_stage, start = [], 0
    if len(stages) > 1:
        for n in stages:
            by_stage.append(part(outs[start:start + n]))
            start += n
    return {
        **part(outs),
        "stages": by_stage,
        "cost_usd": round(sum(o.get("cost_usd") or 0 for o in outs), 4),
        "wall_s": round(sum(o.get("latency_seconds") or 0 for o in outs), 1),
        "instances": [
            {"id": o["instance_id"], "reward": o["reward"], "correct": bool(o.get("success")),
             "queries": o["metadata"].get("num_queries"),
             **{k: v for k, v in extra.get(o["instance_index"], {}).items() if k not in ("instance_id", "instance_index")}}
            for o in outs
        ],
    }


def bank_cost(bank: str) -> dict:
    """What the Hindsight server spent writing the bank (retain, consolidation), priced like the
    coding arms. Servers without LLM request logging (`llm_trace` off) answer 404: then it is unknown."""
    import urllib.error
    import urllib.request
    from memory_bench.memory.hscoding import priced_usage

    url, key = os.environ["HINDSIGHT_HTTP_URL"].rstrip("/"), os.environ.get("HINDSIGHT_HTTP_KEY", "")

    def get(path: str) -> dict:
        req = urllib.request.Request(f"{url}/v1/default/banks/{path}", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    try:
        return priced_usage(get, bank)
    except urllib.error.HTTPError as e:
        return {"usd": None, "error": f"server reports no LLM usage for the bank (HTTP {e.code})"}


def stage_sizes(checkout: Path, task: str, schedule: str) -> list[int]:
    spec = json.loads((checkout / "src" / "tasks" / task / "schedules" / f"{schedule}.json").read_text())
    return [st["schedule"]["num_questions"] for st in spec["stages"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--task", default="database_exploration")
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--run-index", type=int, default=0)
    ap.add_argument("--model", default=None, help="agent model (default: the arm's, claude-sonnet-4-6)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    checkout = ensure_checkout(a.task)
    group = f"amb-{a.system}-{a.run_index}-{uuid.uuid4().hex[:6]}"
    system_params = {"model": a.model} if a.model else {}
    if (v := os.environ.get("CLB_CLAUDE_VERSION")) and not a.system.startswith("amb_hermes"):  # the Claude Code CLI release (arms pin 2.1.335)
        system_params["version"] = v
    task_params: dict = {"run_index": a.run_index}
    spec = json.loads((checkout / "src" / "tasks" / a.task / "schedules" / f"{a.schedule}.json").read_text())
    if not any(st.get("variant") for st in spec["stages"]):
        # a variant fixes its own question count; a schedule without one (a subset) sets it here
        task_params["num_questions"] = sum(stage_sizes(checkout, a.task, a.schedule))
    sh("uv", "run", "clbench", "run", "--system", a.system, "--task", a.task,
       "--task.schedule", a.schedule, "--task-params", json.dumps(task_params),
       "--system-params", json.dumps(system_params),
       # replicate: keep OUR run_index (permute would reset a single run to index 0)
       "--runs", "1", "--max-workers", "1", "--run-mode", "replicate",
       "--no-live-dashboard", "--run-group-id", group, cwd=checkout)
    trace_path = checkout / "results" / a.task / "traces" / group / "run_0000.json"
    trace = json.loads(trace_path.read_text())
    # an arm's own artifacts (e.g. the Hermes arms' per-question rows) are saved next to the trace
    artifacts = trace_path.parent / "artifacts" / trace_path.stem / "artifacts.json"
    if not trace.get("system_artifacts") and artifacts.exists():
        trace["system_artifacts"] = json.loads(artifacts.read_text())
    result = {
        "system": a.system, "task": a.task, "schedule": a.schedule, "run_index": a.run_index,
        "upstream_sha": UPSTREAM_SHA, "trace": str(trace_path),
        # the arm settings parity depends on (unset = the arm's default)
        "settings": {k: os.environ.get(k) for k in ("CLB_HERMES_MODEL", "CLB_HERMES_REASONING", "CLB_HS_PROMPT",
                                                    "CLB_HS_EXTRA", "CLB_MEMORY_STATUS", "CLB_TOOL_SEARCH",
                                                    "CLB_HERMES_PLUGIN_DIR", "AMB_PROMPT_SUFFIX")},
        **summarize(trace, stage_sizes(checkout, a.task, a.schedule)),
    }
    if bank := (trace.get("system_artifacts") or {}).get("hindsight_bank"):
        result["hindsight_bank"] = bank
        result["memory_cost"] = bank_cost(bank)
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "instances"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
