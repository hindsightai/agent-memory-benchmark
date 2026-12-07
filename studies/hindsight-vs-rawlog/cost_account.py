"""Cost and time account for the DolphinBench memory study: Hindsight vs raw log, same agent (Hermes, gpt-5.6-luna).

    ~/.cache/amb/dolphinbench/.venv/bin/python cost_account.py runs/final-hs runs/final-rawlog [--scale 600]

The interpreter above has tiktoken + pyyaml (needed for exact cl100k counts and the raw-log build timing);
any python3 works, it then falls back to chars/4 and skips the build timing. Every constant below names
its source; COSTS.md explains the method. Read-only: the raw-log build goes to a temp dir.
"""
import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

M = 1e6
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent                       # outputs/memstudy
DOLPHIN = Path.home() / ".cache/amb/dolphinbench"
LOG_MCP = Path.home() / "dev/amb-hermes/dolphinbench/harness/log_mcp.py"
PERSONAS = ("alex", "morgan", "riley")

# --- prices (USD per 1M tokens), looked up 2026-12-06 -------------------------------------------------
# GPT-5.6 Luna, Standard tier, prompt <=272K: https://developers.openai.com/api/docs/pricing
LUNA = {"input": 0.20, "cached": 0.02, "cache_write": 0.25, "output": 1.20}
LUNA_LONG = {"input": 0.40, "cached": 0.04, "cache_write": 0.50, "output": 1.80}   # prompt >272K
# Claude Haiku 5.5, Claude API list price: $0.10 / $0.50 per MTok for prompts <=100K, $0.50 / $2.50 above;
# cache reads 0.1x input, 5-min cache writes 1.25x (Anthropic model docs, claude-api skill models.md, 2026-12-06)
HAIKU = {"input": 0.10, "cached": 0.01, "cache_write": 0.125, "output": 0.50}
HAIKU_LONG = {"input": 0.50, "cached": 0.05, "cache_write": 0.625, "output": 2.50}
PRICES = {"luna": ("gpt-5.6-luna", "OpenAI Standard list", LUNA, LUNA_LONG, 272_000),
          "haiku": ("claude-haiku-5-5", "Claude API list", HAIKU, HAIKU_LONG, 100_000)}
PRICE = PRICES["luna"]   # set by --price
# cache_write: not on the OpenAI page (OpenAI does not bill cache writes); LiteLLM's 0.25 kept, and these
# runs report 0 cache-write tokens anyway.
# Gemma 4 26B-A4B (the Hindsight server's LLM, self-hosted vLLM): public per-token prices of the same model.
GEMMA_LOW = {"input": 0.07, "output": 0.34}    # https://deepinfra.com/google/gemma-4-26B-A4B-it
GEMMA_HIGH = {"input": 0.15, "output": 0.60}   # Vertex AI MaaS gemma-4-26b-a4b-it-maas (LiteLLM price table,
#                                                ~/.cache/amb/dolphinbench/pricing/latest.json, snapshot 2026-06-10)
# GPU the server's models run on: GKE g4-standard-48 (1x NVIDIA RTX PRO 6000), us-east4, spot node.
# https://gcloud-compute.com/g4-standard-48.html (updated 2026-12-06): on-demand 4.4999 $/h, spot 1.6626 $/h.
GPU_SPOT_H, GPU_ONDEMAND_H = 1.6626, 4.4999
# Hindsight Cloud list prices: https://docs.hindsight.ai/billing (2026-12-06)
HS_CLOUD = {"retain_per_M_content": 10.00, "recall_per_M_returned": 0.75, "reflect_per_call": 0.05}

# --- Hindsight ingestion (one-time; banks memstudy-dolphin-{alex,morgan,riley}) ------------------------
# Fact extraction: exact, summed from the server's per-retain `usage` in load-<p>-usage.jsonl (read below).
# Consolidation (observations, async on hindsight-worker): not reported per call. Measured from the dev
# cluster's Prometheus, hindsight_llm_tokens_{input,output}_tokens_total{scope="consolidation"} on the two
# single-process worker pods, 2026-12-04 10:04-12:08 UTC, when only alex+riley were consolidating (the
# 150 min before show zero retain/consolidation traffic): 83.78M in / 6.40M out for 10,139 messages.
# Per message: 8,263 in / 631 out, applied to morgan's 3,400 (its own window was not clean).
CONSOL_IN_PER_MSG = 83.78e6 / 10139
CONSOL_OUT_PER_MSG = 6.40e6 / 10139
# Wall time (UTC): alex+riley loaded in parallel, 6 workers each. First write 10:04:05 (load-*.log birth),
# last retain ~11:18-11:19 (load-*-usage.jsonl mtime), last consolidation op 12:04:58 / 12:07:36 (bank
# operations API). morgan's load was interrupted after 1,021 messages and resumed 2026-12-03 12:00:13;
# the resumed 2,379 took 24 min of retain, consolidation finished 13:10:44.
HS_INGEST_WALL = {  # persona: (retain minutes, retain+consolidation minutes, note)
    "alex": (74.2, 120.9, "measured"),
    "riley": (75.0, 123.5, "measured"),
    "morgan": (34.1, 70.5 + 10.0, "estimated: resumed part measured (24 min retain / 70.5 min total), "
                                  "first 1,021 msgs scaled at the same rate"),
}
# Ingestion GPU-hours upper bound: the gateway balances Gemma across 2 GPU nodes (us-east4 + us-central1),
# both shared with other dev traffic -> 2 GPUs x elapsed hours (alex+riley overlap: 2.06 h; morgan ~1.35 h).
INGEST_GPU_H = 2 * (2.06 + 1.35)

# --- Hindsight recall (per call, server side) -----------------------------------------------------------
# A recall makes no LLM call (memory_engine.recall_async). It embeds the query (bge-small-en-v1.5) and
# reranks up to 250 candidates (HINDSIGHT_API_RERANKER_MAX_CANDIDATES) with hs-decide-1-flash
# (hindsight-decision-0.8b). GPU-seconds from the inference gateway's own cost model (INFERENCE_SERVICES):
# rerank 0.0003 s/call + 4.7e-6 s/token, embed 0.0017 s/call. Reranked tokens = 250 x (mean returned
# fact tokens + query tokens). DB/API CPU is not counted.
RERANK_CANDIDATES = 250
# hindsight_reflect runs the server LLM. Prometheus scope=reflect* during the 120-test run (2026-12-06
# 07:18-07:58 UTC, cluster-wide, API pods scraped at ~1 of 2 processes -> x1.78): 1.06M in / 30.9K out
# captured for 3 reflect calls -> upper bound per call:
REFLECT_IN_PER_CALL = 1.06e6 * 1.78 / 3
REFLECT_OUT_PER_CALL = 30.9e3 * 1.78 / 3

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")   # the tokenizer Hindsight Cloud bills with

    def ntok(s: str) -> int:
        return len(_ENC.encode(s, disallowed_special=()))
    TOKENIZER = "cl100k_base (tiktoken)"
except ImportError:
    def ntok(s: str) -> int:
        return len(s) // 4
    TOKENIZER = "chars/4 (tiktoken not installed)"


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (k - lo)


def agent_cost(u: dict, price: dict) -> float:
    cached, write = u.get("cache_read_tokens", 0), u.get("cache_write_tokens", 0)
    uncached = u["input_tokens"] - cached - write   # Hermes' input_tokens is the whole prompt, cache included
    if uncached < 0:  # a Hermes that reports input without the cache would be billed twice for it
        raise ValueError(f"input_tokens {u['input_tokens']} < cache read {cached} + write {write}: check Hermes' usage fields")
    return (uncached * price["input"] + cached * price["cached"] + write * price["cache_write"]
            + u["output_tokens"] * price["output"]) / M


def returned_facts(transcript: str) -> tuple[list[str], int]:
    """Fact lines Hindsight returned (auto-recall block + hindsight_recall results), and the auto-recall count.
    Lines before '## Source conversations' only: chunks are returned but not billed."""
    try:
        msgs, _ = json.JSONDecoder().raw_decode(transcript)
    except ValueError:
        return [], 0
    blocks, auto = [], 0
    for m in msgs:
        if m["role"] == "user" and "<memory-context>" in (m.get("api_content") or ""):
            auto += 1
            blocks.append(m["api_content"].split("<memory-context>", 1)[1])
        if m["role"] == "tool" and m.get("tool_name") == "hindsight_recall":
            try:
                blocks.append(json.loads(m["content"]).get("result", ""))
            except (ValueError, AttributeError):
                blocks.append(m["content"] or "")
    facts = []
    for b in blocks:
        for line in b.split("## Source conversations", 1)[0].splitlines():
            if re.match(r"^(- |\d+\. )", line):
                facts.append(re.sub(r"^(- |\d+\. )", "", line))
    return facts, auto


def load(run_dir: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        try:
            rows.append(json.load(open(f)))
        except ValueError:
            print(f"  ! unreadable: {f}", file=sys.stderr)
    return rows


def account(rows: list[dict], scale: int) -> dict:
    n = len(rows)
    tok = {k: 0 for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens",
                          "reasoning_tokens", "api_calls")}
    aux_calls = 0
    secs, cost, cost_long_bound, big = [], 0.0, 0.0, 0
    mem_calls, tools = 0, {}
    recalls = reflects = autos = 0
    fact_tokens = query_tokens = nfacts = 0
    for r in rows:
        u = r["usage"] or {}
        for k in tok:
            tok[k] += u.get(k, 0) or 0
        aux = u.get("auxiliary") or {}
        aux_calls += aux.get("api_calls", 0)
        for k in ("input_tokens", "output_tokens", "cache_read_tokens"):
            tok[k] += aux.get(k, 0) or 0
        _, _, base, long_, long_at = PRICE
        cost += agent_cost(u, base) + (agent_cost(aux, base) if aux.get("input_tokens") else 0)
        if u["input_tokens"] > long_at:   # total over all calls; a single call above the threshold is billed long-context
            big += 1
            cost_long_bound += agent_cost(u, long_) - agent_cost(u, base)
        secs.append(r["seconds"])
        mem_calls += r.get("memory_calls", 0)
        for t in r.get("tool_trace") or []:
            if t["name"].startswith(("hindsight_", "mcp__log__")):
                tools[t["name"]] = tools.get(t["name"], 0) + 1
            if t["name"] == "hindsight_recall":
                query_tokens += ntok(str((t.get("args") or {}).get("query", "")))
            reflects += t["name"] == "hindsight_reflect"
        if r["setup"].startswith("hindsight"):
            facts, auto = returned_facts(r.get("transcript") or "")
            autos += auto
            recalls += auto + sum(t["name"] == "hindsight_recall" for t in r.get("tool_trace") or [])
            fact_tokens += sum(ntok(f) for f in facts)
            nfacts += len(facts)
    out = {"n": n, "exit_nonzero": sum(r["exit"] != 0 for r in rows), "tok": tok, "aux_calls": aux_calls,
           "secs": secs, "cost": cost, "cost_long_bound": cost_long_bound, "big": big,
           "mem_calls": mem_calls, "tools": tools, "recalls": recalls, "autos": autos, "reflects": reflects,
           "fact_tokens": fact_tokens, "nfacts": nfacts, "scale": scale}
    if recalls:
        mean_fact = fact_tokens / max(nfacts, 1)
        q = query_tokens / max(recalls - autos, 1)   # tool queries; auto-recall query = the user message, similar size
        gpu_s = 0.0017 + 0.0003 + 4.7e-6 * RERANK_CANDIDATES * (mean_fact + q)
        out.update(mean_fact=mean_fact, gpu_s_per_recall=gpu_s,
                   recall_gpu_usd=recalls * gpu_s * GPU_SPOT_H / 3600,
                   recall_gpu_usd_od=recalls * gpu_s * GPU_ONDEMAND_H / 3600,
                   reflect_usd=(reflects * (REFLECT_IN_PER_CALL * GEMMA_LOW["input"] + REFLECT_OUT_PER_CALL * GEMMA_LOW["output"]) / M,
                                reflects * (REFLECT_IN_PER_CALL * GEMMA_HIGH["input"] + REFLECT_OUT_PER_CALL * GEMMA_HIGH["output"]) / M),
                   cloud_recall=fact_tokens * HS_CLOUD["recall_per_M_returned"] / M,
                   cloud_reflect=reflects * HS_CLOUD["reflect_per_call"])
    return out


def hs_ingestion() -> dict:
    ext_in = ext_out = msgs = 0
    for p in PERSONAS:
        seen = set()
        for line in open(STUDY / f"load-{p}-usage.jsonl"):
            row = json.loads(line)
            if row.get("ok") and row["n"] not in seen:
                seen.add(row["n"])
                ext_in += row["usage"]["input_tokens"]
                ext_out += row["usage"]["output_tokens"]
        msgs += len(seen)
    con_in, con_out = CONSOL_IN_PER_MSG * msgs, CONSOL_OUT_PER_MSG * msgs
    content = None
    try:   # what Hindsight Cloud would bill: content + context tokens of every retained item
        import yaml
        content = 0
        for p in PERSONAS:
            sim = yaml.load(open(DOLPHIN / f"registry/personas/{p}/life_sim.yaml"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            rep = {r["message_number"]: r["response"] for r in json.load(open(DOLPHIN / f"results/hermes/gpt-5.6-luna/hindsight/{p}/ingestion.json"))["responses"]}
            k = 0
            for s in sim["sessions"]:
                for m in s["messages"]:
                    k += 1
                    ts = "2026-12-04T11:04:28+01:00"
                    turn = [{"role": "user", "content": f"User: [{s['narrative_date']}] {m.strip()}", "timestamp": ts},
                            {"role": "assistant", "content": f"Assistant: {rep[k]}", "timestamp": ts}]
                    content += ntok("[" + json.dumps(turn, ensure_ascii=False) + "]") + ntok("conversation between Hermes Agent and the User")
    except (ImportError, FileNotFoundError):
        pass
    tin, tout = ext_in + con_in, ext_out + con_out
    return {"msgs": msgs, "ext_in": ext_in, "ext_out": ext_out, "con_in": con_in, "con_out": con_out,
            "usd_low": (tin * GEMMA_LOW["input"] + tout * GEMMA_LOW["output"]) / M,
            "usd_high": (tin * GEMMA_HIGH["input"] + tout * GEMMA_HIGH["output"]) / M,
            "ext_usd_low": (ext_in * GEMMA_LOW["input"] + ext_out * GEMMA_LOW["output"]) / M,
            "ext_usd_high": (ext_in * GEMMA_HIGH["input"] + ext_out * GEMMA_HIGH["output"]) / M,
            "gpu_usd": (INGEST_GPU_H * GPU_SPOT_H, INGEST_GPU_H * GPU_ONDEMAND_H),
            "content_tokens": content,
            "cloud_usd": content * HS_CLOUD["retain_per_M_content"] / M if content else None}


def rawlog_ingestion() -> dict:
    out = {}
    try:
        import yaml  # noqa: F401  (log_mcp.py build needs it in this interpreter)
    except ImportError:
        return out
    with tempfile.TemporaryDirectory() as tmp:
        for p in PERSONAS:
            sim = DOLPHIN / f"registry/personas/{p}/life_sim.yaml"
            if not sim.exists() or not LOG_MCP.exists():
                continue
            db = Path(tmp) / f"{p}.db"
            t0 = time.perf_counter()
            subprocess.run([sys.executable, str(LOG_MCP), "build", "--life-sim", str(sim), "--db", str(db)],
                           check=True, capture_output=True)
            out[p] = (time.perf_counter() - t0, db.stat().st_size)
    return out


def fmt_tokens(x: float) -> str:
    return f"{x / M:,.2f}M" if x >= 1e5 else f"{x:,.0f}"


def report(name: str, a: dict, ingest_usd: tuple[float, float], ingest_note: str, cloud_ingest: float | None = None) -> None:
    n, t, s = a["n"], a["tok"], a["secs"]
    unc = t["input_tokens"] - t["cache_read_tokens"] - t["cache_write_tokens"]
    print(f"\n=== {name}: {n} tests ({a['exit_nonzero']} non-zero exit)")
    print(f"Agent LLM ({PRICE[0]}), total | mean per test:")
    for label, v in (("prompt tokens (all)", t["input_tokens"]), ("  of which cached", t["cache_read_tokens"]),
                     ("  of which uncached", unc), ("output tokens", t["output_tokens"]),
                     ("  of which reasoning", t["reasoning_tokens"]), ("LLM calls", t["api_calls"])):
        mean = f"{v / n:,.2f}" if v / n < 100 else f"{v / n:,.0f}"
        print(f"  {label:<22} {fmt_tokens(v):>10} | {mean:>10}")
    print(f"  auxiliary LLM calls    {a['aux_calls']:>10}")
    print(f"Memory tool calls: {a['mem_calls']} total, {a['mem_calls'] / n:.2f}/test  {a['tools']}")
    print(f"Wall time per test (s): mean {statistics.mean(s):.1f}  p50 {pct(s, .5):.1f}  p90 {pct(s, .9):.1f}  "
          f"max {max(s):.1f}  sum {sum(s) / 3600:.2f} h")
    print(f"Agent $ ({PRICE[1]}): total ${a['cost']:.2f}  per test ${a['cost'] / n:.4f}"
          f"   [{a['big']} test(s) >{PRICE[4] // 1000}K prompt in total; if every call there were long-context: +${a['cost_long_bound']:.2f}]")
    server = (0.0, 0.0)
    if a["recalls"]:
        print(f"Server recalls: {a['recalls']} ({a['autos']} automatic + {a['recalls'] - a['autos']} tool), "
              f"{a['recalls'] / n:.2f}/test; reflect calls {a['reflects']}")
        print(f"  returned fact tokens (approx, {TOKENIZER}): {fmt_tokens(a['fact_tokens'])} total, "
              f"{a['fact_tokens'] / a['recalls']:,.0f}/recall, mean fact {a['mean_fact']:.0f} tok")
        print(f"  recall compute est: {a['gpu_s_per_recall']:.3f} GPU-s/recall -> ${a['recall_gpu_usd']:.4f} (spot) "
              f"/ ${a['recall_gpu_usd_od']:.4f} (on-demand) for the run; no LLM")
        print(f"  reflect LLM est (upper bound): ${a['reflect_usd'][0]:.3f}-${a['reflect_usd'][1]:.3f}")
        server = (a["recall_gpu_usd"] + a["reflect_usd"][0], a["recall_gpu_usd_od"] + a["reflect_usd"][1])
        print(f"  Hindsight Cloud list price view: recall ${a['cloud_recall']:.3f} + reflect ${a['cloud_reflect']:.2f}")
    k = a["scale"] / n
    tag = "measured" if n == a["scale"] else f"extrapolated x{k:.2f} from {n}"
    run_lo = (a["cost"] + server[0]) * k
    run_hi = (a["cost"] + server[1]) * k
    print(f"{a['scale']}-test run ({tag}): agent ${a['cost'] * k:.2f} + server ${server[0] * k:.3f}-${server[1] * k:.3f}"
          f" = ${run_lo:.2f}-${run_hi:.2f}; agent wall {sum(s) * k / 3600:.1f} h (sum of tests)")
    print(f"  + one-time ingestion ${ingest_usd[0]:.2f}-${ingest_usd[1]:.2f} ({ingest_note})"
          f" => ${run_lo + ingest_usd[0]:.2f}-${run_hi + ingest_usd[1]:.2f}")
    if a["recalls"] and cloud_ingest:
        cloud = (a["cloud_recall"] + a["cloud_reflect"]) * k
        print(f"  Hindsight Cloud list price view instead of server compute: agent ${a['cost'] * k:.2f} + recall/reflect"
              f" ${cloud:.2f} + ingestion ${cloud_ingest:.2f} => ${a['cost'] * k + cloud + cloud_ingest:.2f}")


def _check() -> None:
    """Fails loudly if the pricing or the recall parsing drifts."""
    u = {"input_tokens": 1_000_000, "cache_read_tokens": 500_000, "cache_write_tokens": 0, "output_tokens": 1_000_000}
    assert abs(agent_cost(u, LUNA) - (0.5 * 0.20 + 0.5 * 0.02 + 1.20)) < 1e-9
    assert abs(agent_cost(u, HAIKU) - (0.5 * 0.10 + 0.5 * 0.01 + 0.50)) < 1e-9
    t = json.dumps([{"role": "user", "api_content": "q\n<memory-context>\n# H\n- fact a\n- fact b\n## Source conversations\n- chunk"},
                    {"role": "tool", "tool_name": "hindsight_recall", "content": json.dumps({"result": "1. fact c\n## Source conversations\nUser: x"})}])
    assert returned_facts(t) == (["fact a", "fact b", "fact c"], 1)


def main() -> None:
    _check()
    ap = argparse.ArgumentParser()
    ap.add_argument("hs_dir")
    ap.add_argument("rawlog_dir")
    ap.add_argument("--scale", type=int, default=600, help="tests in the full run (extrapolate to this)")
    ap.add_argument("--price", choices=PRICES, default="luna", help="agent model price card")
    a = ap.parse_args()
    global PRICE
    PRICE = PRICES[a.price]
    print(f"tokenizer for returned-memory counts: {TOKENIZER}")

    hi = hs_ingestion()
    print("\n=== Ingestion (one-time, both runs reuse it)")
    print(f"Hindsight: {hi['msgs']:,} messages retained into 3 banks (server LLM gemma-4-26b-a4b, self-hosted)")
    print(f"  fact extraction (exact):   {fmt_tokens(hi['ext_in'])} in / {fmt_tokens(hi['ext_out'])} out"
          f"  -> ${hi['ext_usd_low']:.2f}-${hi['ext_usd_high']:.2f}")
    print(f"  consolidation (estimated): {fmt_tokens(hi['con_in'])} in / {fmt_tokens(hi['con_out'])} out")
    print(f"  total at Gemma 4 public prices: ${hi['usd_low']:.2f} (DeepInfra) - ${hi['usd_high']:.2f} (Vertex)")
    print(f"  GPU-hour cross-check (2 shared GPUs x elapsed): ${hi['gpu_usd'][0]:.2f} spot / ${hi['gpu_usd'][1]:.2f} on-demand")
    for p, (r_min, tot_min, note) in HS_INGEST_WALL.items():
        print(f"  wall {p}: retain {r_min:.0f} min, retain+consolidation {tot_min:.0f} min ({note})")
    if hi["content_tokens"]:
        print(f"  Hindsight Cloud list price view: {fmt_tokens(hi['content_tokens'])} content tokens x $10/M = ${hi['cloud_usd']:.2f}")
    rl = rawlog_ingestion()
    print("Raw log: SQLite FTS5 build of the user messages, local CPU, no LLM, no embeddings")
    for p, (sec, size) in rl.items():
        print(f"  {p}: {sec:.2f} s, {size / 1e6:.1f} MB")
    if not rl:
        print("  (build not timed: run with an interpreter that has pyyaml)")

    hs, raw = account(load(a.hs_dir), a.scale), account(load(a.rawlog_dir), a.scale)
    report(f"Hindsight ({a.hs_dir})", hs, (hi["usd_low"], hi["usd_high"]), "Gemma 4 token prices", hi["cloud_usd"])
    report(f"Raw log ({a.rawlog_dir})", raw, (0.0, 0.0), "local SQLite build, ~$0")


if __name__ == "__main__":
    main()
