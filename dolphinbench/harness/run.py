"""Load a DolphinBench persona into a Hindsight bank, or run ONE DolphinBench test against it.

DolphinBench (https://github.com/mem0ai/dolphinbench) owns the history, the tests, the
simulated apps and the graders. This script only:

1. keeps a checkout of our fork (pinned in `dolphinbench/UPSTREAM`), which adds the two
   tools this needs: a loader that writes the published run's saved turns into a bank, and
   a test driver that runs Hermes without the release's Docker image;
2. keeps a Hermes checkout at the commit pinned below, with the Hindsight client installed;
3. calls those tools and prints one JSON result.

Usage:
    uv run python dolphinbench/harness/run.py load --persona morgan --bank dolphinbench-morgan
    uv run python dolphinbench/harness/run.py test --persona morgan --test-id 015 \
        --bank dolphinbench-morgan --out /tmp/015.json

Env: HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY (the server), DOLPHINBENCH_CHECKOUT,
DOLPHINBENCH_HERMES_CHECKOUT (cache locations), DOLPHINBENCH_MODEL (agent, default gpt-5.6-luna).
The agent runs on the Codex subscription: it copies the openai-codex login from ~/.hermes/auth.json.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPSTREAM_REPO = "https://github.com/nicoloboschi/dolphinbench.git"
UPSTREAM_SHA = (ROOT / "UPSTREAM").read_text().strip()
HERMES_REPO = "https://github.com/NousResearch/hermes-agent.git"
HERMES_SHA = "fa4ed19da3468434d00d4bbc216f0790d57ea40c"  # needs >= 0.21.4 for Hindsight plugin 2.0.0
CACHE = Path.home() / ".cache" / "amb"
CHECKOUT = Path(os.environ.get("DOLPHINBENCH_CHECKOUT") or CACHE / "dolphinbench")
HERMES = Path(os.environ.get("DOLPHINBENCH_HERMES_CHECKOUT") or CACHE / "dolphinbench-hermes")


def sh(*cmd: str, cwd: Path | None = None, env: dict | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, stdout=sys.stderr, env=env)


def pinned_checkout(path: Path, repo: str, sha: str) -> None:
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        sh("git", "init", "-q", cwd=path)
        sh("git", "remote", "add", "origin", repo, cwd=path)
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if head != sha:
        sh("git", "-c", "http.version=HTTP/1.1", "fetch", "-q", "--depth", "1", "origin", sha, cwd=path)
        sh("git", "checkout", "-q", "--detach", sha, cwd=path)


def ensure() -> dict:
    """The fork and Hermes at their pins, each with its environment; returns the tools' env."""
    pinned_checkout(CHECKOUT, UPSTREAM_REPO, UPSTREAM_SHA)
    marker = CHECKOUT / ".amb-synced"
    if not marker.exists() or marker.read_text().strip() != UPSTREAM_SHA:
        sh("uv", "venv", "-q", "--allow-existing", "--python", "3.11", str(CHECKOUT / ".venv"))
        sh("uv", "pip", "install", "-q", "--python", str(CHECKOUT / ".venv/bin/python"), "-r", str(CHECKOUT / "requirements.txt"))
        # the simulated apps' own pins (the release's app environment)
        sh("uv", "venv", "-q", "--allow-existing", "--python", "3.11", str(CHECKOUT / ".apps-venv"))
        sh("uv", "pip", "install", "-q", "--python", str(CHECKOUT / ".apps-venv/bin/python"), "mcp==1.29.0", "pyyaml==6.0.3")
        marker.write_text(UPSTREAM_SHA)
    pinned_checkout(HERMES, HERMES_REPO, HERMES_SHA)
    hermes_marker = HERMES / ".amb-synced"
    if not hermes_marker.exists() or hermes_marker.read_text().strip() != HERMES_SHA:
        sh("uv", "sync", "-q", "--frozen", "--no-dev", "--extra", "mcp", "--python", "3.14", cwd=HERMES)
        sh("uv", "pip", "install", "-q", "--python", str(HERMES / ".venv/bin/python"), "hindsight-client>=0.10.1,<2")
        hermes_marker.write_text(HERMES_SHA)
    return {
        **os.environ,
        "HINDSIGHT_API_URL": os.environ.get("HINDSIGHT_HTTP_URL", ""),   # the raw log needs no server
        "HINDSIGHT_API_KEY": os.environ.get("HINDSIGHT_HTTP_KEY", ""),
        "DOLPHINBENCH_APP_PYTHON": str(CHECKOUT / ".apps-venv/bin/python"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["load", "test"])
    ap.add_argument("--persona", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--test-id")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=8, help="load: parallel saves")
    a = ap.parse_args()

    env = ensure()
    python = str(CHECKOUT / ".venv/bin/python")
    if a.command == "load":
        sh(python, "tools/hindsight_load_saved_turns.py", "--persona", a.persona, "--bank", a.bank,
           "--workers", str(a.workers), cwd=CHECKOUT, env=env)
        return 0

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        lines = Path(f.name)
    sh(python, "tools/hindsight_smoke.py", "--persona", a.persona, "--bank", a.bank, "--tests", a.test_id,
       "--hermes-source", str(HERMES), "--plugin-dir", "tools/hindsight-plugin-2.0.0",
       "--model", os.environ.get("DOLPHINBENCH_MODEL", "gpt-5.6-luna"), "--out", str(lines),
       cwd=CHECKOUT, env={**env, "DOLPHINBENCH_PERSONA": a.persona})
    result = json.loads(lines.read_text().splitlines()[-1])
    lines.unlink()
    result["upstream_sha"], result["hermes_sha"] = UPSTREAM_SHA, HERMES_SHA
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result.get(k) for k in ("id", "passed", "error")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
