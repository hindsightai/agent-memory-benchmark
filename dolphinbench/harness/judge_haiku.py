"""Fast proxy judge for experiments: DolphinBench's judge prompts, unchanged, sent to Claude Haiku (the
study's Claude login, as Hermes calls it). Writes "passed_proxy"/"judge_proxy"; never touches "passed".

usage: judge_haiku.py RESULTS_DIR [--workers 16] [--force]
"""
import argparse, json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402
sys.path.insert(0, str(run.CHECKOUT))
from graders import llm_judge  # noqa: E402
from graders.mechanical import grade_tool_trace  # noqa: E402
from harness.dataset import load_test  # noqa: E402

PREFIX = "You are Claude Code, Anthropic's official CLI for Claude."   # the OAuth login requires it first


def haiku_judge(system_prompt, user_prompt, config, timeout=None):
    body = {"model": "claude-haiku-5-5", "max_tokens": 4000,
            "system": [{"type": "text", "text": PREFIX}, {"type": "text", "text": system_prompt}],
            "messages": [{"role": "user", "content": user_prompt}]}
    for attempt in range(8):
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {os.environ['CLAUDE_CODE_OAUTH_TOKEN']}", "anthropic-version": "2023-06-01",
            "anthropic-beta": "claude-code-20250219,oauth-2025-04-20", "content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                text = "".join(b.get("text", "") for b in json.loads(r.read())["content"])
            return llm_judge._extract_json(text)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 529):
                raise
            time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError("judge: too many retries")


llm_judge._call_judge = haiku_judge


def grade(path: Path, force: bool) -> str:
    try:
        r = json.loads(path.read_text())
        if "setup" not in r or r.get("exit") != 0 or ("passed_proxy" in r and not force):
            return "skip"
        if not r.get("passed_deterministic") or not r.get("judge_checks"):
            r["passed_proxy"] = bool(r.get("passed_deterministic")) if not r.get("judge_checks") else False
        else:
            spec = load_test(run.CHECKOUT / "tests" / r["persona"] / f"{r['id']}.yaml")
            os.environ["DOLPHINBENCH_TODAY"] = str(spec["narrative_anchor_date"])
            v = grade_tool_trace(r["calls"], dict(spec["grade"]["config"]), spec["test"])
            r["passed_proxy"], r["judge_proxy"] = bool(v.get("passed")), v.get("details")
        path.write_text(json.dumps(r, indent=2, default=str))
        return f"{path.name} {r['passed_proxy']}"
    except Exception as e:
        return f"{path.name} error {type(e).__name__}: {str(e)[:100]}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    files = [f for d in a.results for f in sorted(Path(d).rglob("*.json"))]
    with ThreadPoolExecutor(a.workers) as pool:
        for line in pool.map(lambda f: grade(f, a.force), files):
            if line != "skip":
                print(line, flush=True)
