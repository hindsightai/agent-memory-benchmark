"""Fill a Hindsight bank with a persona's history the way the plugin would under the story clock: each
message's retain is stamped with its story date (the plugin stamps hermes_time.now(), which the test's
story clock sets), sent in story order. Optional bank config (JSON) is applied first.

usage: load_ts.py --persona alex --bank B --usage-out U.jsonl [--config '{"retain_extraction_mode":"verbose"}']
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402
sys.path.insert(0, str(run.CHECKOUT / "tools"))
from hindsight_load_saved_turns import plugin_item  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", required=True); ap.add_argument("--bank", required=True)
    ap.add_argument("--usage-out", required=True); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--config", default="")
    a = ap.parse_args()
    url, key = os.environ["HINDSIGHT_HTTP_URL"].rstrip("/"), os.environ["HINDSIGHT_HTTP_KEY"]
    H = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

    def call(method, path, body):
        req = urllib.request.Request(f"{url}{path}", data=json.dumps(body).encode(), method=method, headers=H)
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read() or b"{}")

    if a.config:
        call("PUT", f"/v1/default/banks/{a.bank}", {})
        call("PATCH", f"/v1/default/banks/{a.bank}/config", {"updates": json.loads(a.config)})
    sim = yaml.safe_load((run.CHECKOUT / f"registry/personas/{a.persona}/life_sim.yaml").read_text())
    replies = {r["message_number"]: r["response"] for r in json.loads(
        (run.CHECKOUT / f"results/hermes/gpt-5.6-luna/hindsight/{a.persona}/ingestion.json").read_text())["responses"]}
    out = Path(a.usage_out)
    done = {json.loads(l)["n"] for l in out.read_text().splitlines() if '"ok": true' in l} if out.exists() else set()
    jobs, n = [], 0
    for s in sim["sessions"]:
        for i, m in enumerate(s["messages"]):
            n += 1
            if n not in done:
                jobs.append((n, f"{s['id']}:{i}", f"[{s['narrative_date']}] {m.strip()}", str(s["narrative_date"])))

    def send(job):
        n, seed, user, when = job
        item = plugin_item(seed, user, replies[n])
        turn = json.loads(item["content"])[0]   # the plugin's shape: "[" + json(turn) + "]"
        for t in turn:
            t["timestamp"] = when
        item.update(content="[" + json.dumps(turn, ensure_ascii=False) + "]", timestamp=when)
        row = {"n": n, "ok": False}
        for attempt in range(10):
            try:
                row = {"n": n, "ok": True, "usage": call("POST", f"/v1/default/banks/{a.bank}/memories",
                                                         {"items": [item], "async": False}).get("usage")}
                break
            except Exception as exc:
                row = {"n": n, "ok": False, "error": repr(exc)[:200]}
                time.sleep(min(60, 2 ** attempt))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")

    print(f"{len(jobs)} to send ({len(done)} done)", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:   # ponytail: ~story order (workers interleave neighbours only)
        list(pool.map(send, jobs))
    print("LOAD DONE", flush=True)


if __name__ == "__main__":
    main()
