"""Chained sdebench: several tasks, one after another, in ONE Claude Code session (claude -p --continue),
the way real work goes. Each task gets a fresh checkout of its own repo in the same /work, its own
memory bank (the plugin is pointed at it per task), and is graded on its own hidden test with its
own feedback rounds. Classic (reflect on the session's first prompt) vs thoughts (follows every step).

  uv run python sdebench/harness/chain.py --arm classic|thoughts|none --bank-prefix sde-pub-r1 --name ch-c1 \
      [--chains 0,1] [--size 5] [--workers 2]
Env as run-bench.sh: SDE_HSCODING_PLUGIN_DIR, HINDSIGHT_AUTO_INJECT, SDE_HINDSIGHT_URL, CLAUDE_CODE_OAUTH_TOKEN.
"""
import argparse, json, os, random, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NEXT = ("Next task. The working directory now holds a fresh checkout for this task; "
        "your earlier changes are gone.\n\n")


RESET_ACK = ("for f in /tmp/hindsight-live/*/session.json; do [ -f \"$f\" ] && node -e "
             "'const fs=require(\"fs\");const f=process.argv[1];const s=JSON.parse(fs.readFileSync(f));"
             "s.ack=0;fs.writeFileSync(f,JSON.stringify(s))' \"$f\"; done")


def family(tid: str) -> str:
    return re.sub(r"-(history|amended)$", "", tid)


def make_chains(tids: list[str], size: int, seed: int = 7) -> list[list[str]]:
    """Fixed shuffle, chunks of `size` (the last short chunk joins the one before), no two variants of
    one task family in a chain (their recorded rules can differ)."""
    rng = random.Random(seed)
    for _ in range(10000):
        order = tids[:]
        rng.shuffle(order)
        chains = [order[i:i + size] for i in range(0, len(order), size)]
        if len(chains) > 1 and len(chains[-1]) < size // 2 + 1:
            last = chains.pop()
            chains[-1] += last
        if all(len({family(t) for t in c}) == len(c) for c in chains):
            return chains
    raise RuntimeError("no chain layout without repeated families")


def load_task(tid: str) -> dict:
    p = ROOT / "datasets" / "sdebench" / tid / "tasks" / "main" / "task.json"
    t = json.loads(p.read_text())
    t["_dir"] = str(p.parent)
    t.setdefault("repo", t.get("codebase") or t["task_id"])
    return t


def claude_turn(cid: str, bank: str, model: str, msg: str, resume: bool, timeout: int = 900) -> dict:
    cmd = ["docker", "exec", "-e", f"HINDSIGHT_BANK_ID={bank}", "-w", "/work", cid, "claude", "-p",
           "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits", "--model", model]
    if resume:
        cmd.append("--continue")
    cmd.append(msg)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
    return R._parse_claude(p.stdout, time.perf_counter() - t0)


def dexec(cid: str, script: str, data: str | None = None) -> str:
    return subprocess.run(["docker", "exec", "-i", cid, "sh", "-c", script], input=data,
                          capture_output=True, text=True).stdout


def run_chain(idx: int, tids: list[str], a) -> list[dict]:
    from memory_bench.memory.hscoding import HsCodingProvider
    hs = HsCodingProvider()
    model = "claude-sonnet-5"
    base = Path("/tmp/sdebench/chain") / f"{a.name}_{idx}"
    ws = base / "ws"
    subprocess.run(["rm", "-rf", str(base)])
    ws.mkdir(parents=True)
    tasks = [load_task(t) for t in tids]
    banks = [f"{a.bank_prefix}-{t['task_id']}" for t in tasks]
    none = a.arm == "none"  # no memory: no plugin, the past conversations as files (run.py's vanilla arm)
    env = R.load_env(None if none else banks[0])
    cid = R.start_agent_container(ws, env, "claude-code")
    out = []
    try:
        for pos, (task, bank) in enumerate(zip(tasks, banks)):
          try:
            work = base / f"t{pos}_{task['task_id']}"
            work.mkdir()
            dexec(cid, "find /work -mindepth 1 -delete")
            R.build_repo(task, work / "repo", "full")
            subprocess.run(["cp", "-a", f"{work / 'repo'}/.", str(ws)], check=True)
            subprocess.run(["rm", "-rf", str(work / "repo")])
            if none:
                # this task's past conversations replace the previous task's, reachable but not pointed at
                dexec(cid, "rm -rf /root/project-history")
                R.seed_transcript_files(cid, task.get("conversations") or [])
            else:
                cfg = json.loads(dexec(cid, "cat /root/.hindsight/coding-agent.json") or "{}")
                cfg["bankId"] = bank
                dexec(cid, "cat > /root/.hindsight/coding-agent.json", json.dumps(cfg))
                # The plugin keeps the last thought number it delivered (`ack`) across a bank switch, but
                # numbers are per bank: the new bank's lower-numbered thoughts would never be delivered.
                # Reset it on the switch (a plugin bug: a session that cd's into another repo has it too).
                dexec(cid, RESET_ACK)
            diag0 = len(dexec(cid, f"cat {R.PLUGIN_DIAG} 2>/dev/null").splitlines())
            m0 = {} if none else hs.memory_cost(bank)
            t_start = time.time()
            prompt = (NEXT if pos else "") + R.PROMPT.format(repo=task["repo"], bug_report=task["bug_report"],
                                                             instruction=R.VARIANTS["base"])
            rounds = [claude_turn(cid, bank, model, prompt, resume=pos > 0)]
            interventions = 0
            while True:
                # files the agent wrote as root (a `git add` it ran) would stop the host's git here
                dexec(cid, f"chown -R {os.getuid()}:{os.getgid()} /work")
                patch = R.capture_source_patch(ws)
                g = R.grade(task, patch, work)
                if g["resolved"] or interventions >= 5:
                    break
                interventions += 1
                fb = f"[Feedback #{interventions}] " + R.build_feedback(g)
                rounds.append(claude_turn(cid, bank, model, fb, resume=True))
            diag = [json.loads(l) for l in dexec(cid, f"cat {R.PLUGIN_DIAG} 2>/dev/null").splitlines()[diag0:]
                    if l.strip().startswith("{")]
            m1 = {} if none else hs.memory_cost(bank)
            says = [s.get("text", "") for r in rounds for s in r["trajectory"] if s.get("k") == "say"]
            res = {"task_id": task["task_id"], "chain": idx, "pos": pos, "bank": bank, "solved": g["resolved"],
                   "interventions": interventions, "first_try": g["resolved"] and interventions == 0,
                   "cost_usd": round(sum(r.get("cost", 0) for r in rounds), 4),
                   "memory_usd": round((m1.get("query_usd") or 0) - (m0.get("query_usd") or 0), 4),
                   "memory_usd_total": round((m1.get("usd") or 0) - (m0.get("usd") or 0), 4), "wall_s": round(sum(r["elapsed"] for r in rounds), 1),
                   "t_start": t_start, "t_end": time.time(),
                   "diag_events": [d.get("event") for d in diag],
                   "credits": [m for s in says for m in re.findall(r"Hindsight thought #\d+[^\n]{0,160}", s)]}
            (work / "result.json").write_text(json.dumps(res, indent=2))
            (work / "rounds.json").write_text(R._redact(json.dumps([{"traj": r["trajectory"], "tokens": r["tokens"]} for r in rounds])))
            print(f"[{a.name} chain {idx} pos {pos}] {task['task_id']} solved={g['resolved']} "
                  f"iv={interventions} diag={res['diag_events']}", flush=True)
            out.append(res)
          except Exception as e:  # a failed task is recorded, the chain goes on
            print(f"[{a.name} chain {idx} pos {pos}] {task['task_id']} ERROR {str(e)[:300]}", flush=True)
            out.append({"task_id": task["task_id"], "chain": idx, "pos": pos, "error": str(e)[:300]})
    finally:
        R.stop_agent_container(cid)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--bank-prefix", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--chains", default="")
    ap.add_argument("--size", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--first", type=int, default=0, help="only the first N tasks of each chain (smoke)")
    a = ap.parse_args()
    tids = sorted(p.parent.parent.parent.name for p in (ROOT / "datasets" / "sdebench").glob("boltons-*/tasks/main/task.json"))
    chains = make_chains(tids, a.size)
    pick = [int(x) for x in a.chains.split(",")] if a.chains else range(len(chains))
    jobs = [(i, chains[i][:a.first] if a.first else chains[i]) for i in pick]
    outf = ROOT / "outputs" / "chain" / f"{a.name}.json"
    outf.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(a.workers) as ex:
        for rs in ex.map(lambda j: run_chain(j[0], j[1], a), jobs):
            results += rs
            outf.write_text(json.dumps({"arm": a.arm, "chains": chains, "results": results}, indent=2))
    print(f"done: {len(results)} tasks -> {outf}")


if __name__ == "__main__":
    main()
