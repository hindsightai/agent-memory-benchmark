"""Load a persona's saved turns into a Hindsight bank, like the fork's loader, but keep each save's token usage.

The fork's `tools/hindsight_load_saved_turns.py` sends the exact retain the Hermes plugin sends; this reuses
its `plugin_item` and only adds what the memory study needs: the fact-extraction tokens the server reports
for every synchronous save, appended as one JSON line per message to --usage-out.

Usage (after `run.py load` has prepared the checkout once, or any `run.py` call):
    uv run python dolphinbench/harness/load_with_usage.py --persona morgan --bank B --usage-out U.jsonl
Env: HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402  (the harness: pinned checkout location)

run.ensure()
sys.path.insert(0, str(run.CHECKOUT / "tools"))
from hindsight_load_saved_turns import plugin_item  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--usage-out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    url, key = os.environ["HINDSIGHT_HTTP_URL"].rstrip("/"), os.environ["HINDSIGHT_HTTP_KEY"]
    root = run.CHECKOUT
    sim = yaml.safe_load((root / f"registry/personas/{a.persona}/life_sim.yaml").read_text())
    replies_path = root / f"results/hermes/gpt-5.6-luna/hindsight/{a.persona}/ingestion.json"
    replies = {r["message_number"]: r["response"] for r in json.loads(replies_path.read_text())["responses"]}
    done = set()
    out = Path(a.usage_out)
    if out.exists():  # resumable: skip messages already saved
        done = {json.loads(line)["n"] for line in out.read_text().splitlines() if '"ok": true' in line}

    jobs, n = [], 0
    for session in sim["sessions"]:
        for index, message in enumerate(session["messages"]):
            n += 1
            if n not in done:
                jobs.append((n, f"{session['id']}:{index}", f"[{session['narrative_date']}] {message.strip()}"))

    def send(job):
        n, seed_id, user = job
        body = json.dumps({"items": [plugin_item(seed_id, user, replies[n])], "async": False}).encode()
        req = urllib.request.Request(f"{url}/v1/default/banks/{a.bank}/memories", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        row = {"n": n, "ok": False}
        for attempt in range(10):
            try:
                with urllib.request.urlopen(req, timeout=900) as resp:
                    row = {"n": n, "ok": True, "usage": json.loads(resp.read()).get("usage")}
                break
            except Exception as exc:  # retry transient errors; back off on rate limits (429) and 5xx
                row = {"n": n, "ok": False, "error": repr(exc)[:200], "attempt": attempt + 1}
                retry_after = getattr(exc, "headers", None) and exc.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else min(60, 2 ** attempt))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")

    print(f"{len(jobs)} to send ({len(done)} already saved)", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(send, jobs))


if __name__ == "__main__":
    main()
