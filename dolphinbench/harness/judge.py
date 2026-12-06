"""Grade the LLM-judge checks of memory-study DolphinBench results, on the Codex subscription.

DolphinBench's judge is gpt-5.6-sol at medium reasoning, normally over Azure. This sends the judge's own
system and user prompts, unchanged, to the same model through the Codex endpoint (the user's ChatGPT
subscription login in ~/.hermes/auth.json), and grades each result from its saved app calls, so no test
reruns. Each result file gets "passed" (the full verdict) and "judge" (the grader's checks) written back.

Usage (the fork's environment, after any setups.py call has prepared it):
  ~/.cache/amb/dolphinbench/.venv/bin/python dolphinbench/harness/judge.py outputs/memstudy/smoke [--workers 4]
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402

sys.path.insert(0, str(run.CHECKOUT))
from graders import llm_judge  # noqa: E402
from graders.mechanical import grade_tool_trace  # noqa: E402
from harness.dataset import load_test  # noqa: E402

CODEX = "https://chatgpt.com/backend-api/codex/responses"
JUDGE_MODEL, JUDGE_EFFORT = "gpt-5.6-sol", "medium"  # DolphinBench's judge settings


def _token() -> str:
    pool = json.loads((Path.home() / ".hermes" / "auth.json").read_text())["credential_pool"]["openai-codex"]
    return pool[0]["access_token"]


def _headers(token: str) -> dict:
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))).get("https://api.openai.com/auth", {})
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "text/event-stream",
               "originator": "codex_cli_rs", "User-Agent": "codex_cli_rs/0.0.0 (amb memory study judge)"}
    if claims.get("chatgpt_account_id"):
        headers["ChatGPT-Account-ID"] = claims["chatgpt_account_id"]
    residency = claims.get("chatgpt_data_residency") or claims.get("chatgpt_compute_residency")
    if residency:
        headers["x-openai-internal-codex-residency"] = residency
    return headers


def codex_judge(system_prompt: str, user_prompt: str, config: dict, timeout: int | None = None) -> dict:
    body = {"model": JUDGE_MODEL, "instructions": system_prompt, "store": False, "stream": True,
            "reasoning": {"effort": JUDGE_EFFORT},
            "input": [{"role": "user", "content": [{"type": "input_text", "text": user_prompt}]}]}
    attempt = 0
    while True:  # 429: a short rate limit (back off) or the plan's usage window (sleep until it resets)
        req = urllib.request.Request(CODEX, data=json.dumps(body).encode(), headers=_headers(_token()), method="POST")
        try:
            return _stream(req, timeout)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            try:
                err = json.loads(e.read() or b"{}").get("error", {})
            except ValueError:
                err = {}
            if err.get("type") == "usage_limit_reached" and err.get("resets_in_seconds"):
                wait = float(err["resets_in_seconds"]) + 60
            else:
                attempt += 1
                if attempt > 8:
                    raise
                wait = float(e.headers.get("Retry-After") or min(600, 30 * 2 ** attempt))
            print(f"429 ({err.get('type', 'rate limit')}) from the judge endpoint; waiting {wait:.0f}s", flush=True)
            time.sleep(wait)


def _stream(req, timeout) -> dict:
    text = []
    with urllib.request.urlopen(req, timeout=timeout or 180) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:].strip() or "{}")
            if event.get("type") == "response.output_text.delta":
                text.append(event.get("delta", ""))
    return llm_judge._extract_json("".join(text))


llm_judge._call_judge = codex_judge


def grade(path: Path) -> str:
    try:
        return _grade(path)
    except Exception as e:  # one failing test must not stop the pass; it is retried next pass
        return f"{path.name} error={type(e).__name__}: {str(e)[:120]}"


def _grade(path: Path) -> str:
    r = json.loads(path.read_text())
    if "setup" not in r or not r.get("judge_checks") or "judge" in r or r.get("exit") != 0:
        return f"skip {path.name}"
    if r.get("passed") is False:  # its exact checks already failed: the verdict is fail, the judge can't change it
        return f"skip {path.name}"
    spec = load_test(run.CHECKOUT / "tests" / r["persona"] / f"{r['id']}.yaml")
    os.environ["DOLPHINBENCH_TODAY"] = str(spec["narrative_anchor_date"])
    verdict = grade_tool_trace(r["calls"], dict(spec["grade"]["config"]), spec["test"])
    r["passed"], r["judge"] = bool(verdict.get("passed")), verdict.get("details")
    path.write_text(json.dumps(r, indent=2, default=str))
    return f"{path.name} passed={r['passed']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    files = sorted(Path(a.results).rglob("*.json"))
    with ThreadPoolExecutor(a.workers) as pool:
        for line in pool.map(grade, files):
            print(line, flush=True)


if __name__ == "__main__":
    main()
