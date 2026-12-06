"""Memory study: run ONE DolphinBench test under one of five memory set-ups, with Hermes as the agent.

Everything but memory stays as in the fork's driver (`tools/hindsight_smoke.py`): the same app servers,
test files, story clock and deterministic graders, imported from the pinned checkout. What changes is
only what the agent remembers with:

  none      nothing: built-in memory, session search and the Hindsight plugin all off
  rawlog    Hermes' own session search (FTS5, no LLM) over a session store seeded with the history
  default   Hermes as shipped: built-in memory (MEMORY.md / USER.md) and session search, over the history
            Hermes went through itself (replay-default); no instruction added
  inject    Hindsight plugin, memory_mode "context": recall injected for the current message, no tools
  hybrid    Hindsight plugin, memory_mode "hybrid" as shipped: injection plus its recall/reflect tools

The agent runs `hermes -z` with --usage-file, so every test reports its tokens and estimated cost.
Tests never write memory: the plugin is read-only (the fork's guarded line), and the session store /
memory files are fresh copies per test.

Usage:
  uv run python dolphinbench/harness/setups.py seed-rawlog --persona morgan
  uv run python dolphinbench/harness/setups.py test --setup inject --persona morgan --test-id 015 \
      --bank memstudy-dolphin-morgan --model gpt-5.6-luna --out /tmp/015.json
Env: HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY; CLAUDE_CODE_OAUTH_TOKEN for claude-* models.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402  (pinned checkouts + their env)

SETUPS = ("none", "default", "rawlog", "inject", "hybrid")
STUDY = run.CACHE / "memstudy"
PLUGIN = "tools/hindsight-plugin-2.0.0"  # the fork's copy of plugin 2.0.0 (one read-only guard line)
PERSONALITY = "You are Hermes Agent. Be direct, helpful, concise, and use tools to complete requested actions."
# rawlog: the instruction Hatchery's raw-log agent ran with (clavia-labs/agent-memory-benchmarks@69d7a69,
# benchmarks/dolphinbench/sessions.ts SYSTEM_PROMPT), tool names mapped to Hermes' one session_search tool.
# The Hindsight plugin ships its own guidance to search memory when needed; this gives raw log the same.
# Hermes' default deferred-tool list (hermes_cli/config_defaults.py at the pinned commit) minus session_search,
# so the raw log's search sits on the same footing as the memory tool and the plugin's tools (never deferred).
# Same rule in the CL-Bench arms.
DEFER = ["computer_use", "image_generate", "todo_list", "process_manage", "cronjob_manage", "browser_vault",
         "text_to_speech", "manage_connections", "drive_preview", "gui_tour", "desktop_preview", "annotate_preview",
         "manage_catalog", "show_tip", "desktop_project", "close_terminal", "set_theme", "read_terminal",
         "read_window_below", "focus_pane"]
RAWLOG_INSTRUCTION = (
    "You have access to the user's apps and past session logs. Each past session is stored verbatim and searchable.\n"
    "Before acting on the user's request, search the user's past sessions using session_search to check relevant "
    "preferences, contacts, dates, policies, and any updates.\n"
    "Always check whether later sessions updated earlier facts or rules, then complete the request accurately using "
    "the available app tools."
)


def provider_for(model: str) -> dict:
    if model.startswith("claude"):
        return {"provider": "anthropic", "default": model}
    return {"provider": "openai-codex", "default": model, "api_mode": "codex_responses"}


def write_profile(home: Path, setup: str, model: str, bank: str, apps: dict) -> str:
    profile = f"memstudy-{setup}"
    root = home / "profiles" / profile
    root.mkdir(parents=True)
    builtin = setup == "default"
    disabled = [t for t, keep in (("memory", setup in ("default", "inject", "hybrid")),
                                  ("session_search", setup in ("default", "rawlog"))) if not keep]
    toolsets = ["hermes-cli", "dolphinbench-apps"]
    config = {
        "_config_version": 54,
        "model": {**provider_for(model), "context_length": 1050000},
        "memory": {"memory_enabled": builtin, "user_profile_enabled": builtin,
                   **({"provider": "hindsight"} if setup in ("inject", "hybrid") else {})},
        "toolsets": toolsets,
        "platform_toolsets": {"cli": toolsets},
        "tools": {"tool_search": {"defer": DEFER}},
        "mcp_servers": {"dolphinbench-apps": {**apps, "tools": {"resources": False, "prompts": False}}},
        "agent": {
            # As in the fork's driver; "default" is a neutral name in Hermes, so this adds nothing to the prompt.
            "personalities": {"default": PERSONALITY},
            # Hermes' own overlay for user instructions: the raw-log search instruction (see RAWLOG_INSTRUCTION).
            **({"system_prompt": RAWLOG_INSTRUCTION} if setup == "rawlog" else {}),
            "api_max_retries": 8, "retry_rate_limits_until_success": True,
            "reasoning_effort": "high", "max_turns": 60,
            "disabled_toolsets": disabled,
        },
    }
    secrets = []
    if setup in ("inject", "hybrid"):
        # One API key per set-up, so the dev dashboard bills each set-up's reads separately (the shared
        # bank was written with HINDSIGHT_HTTP_KEY, which carries its write cost). In the config, which the
        # plugin reads before any environment variable.
        key = os.environ.get(f"HS_KEY_DOLPHIN_{setup.upper()}") or os.environ["HINDSIGHT_HTTP_KEY"]
        hindsight = {"mode": "local_external", "api_url": os.environ["HINDSIGHT_HTTP_URL"], "api_key": key, "bank_id": bank,
                     "budget": "mid", "memory_mode": "context" if setup == "inject" else "hybrid",
                     "auto_recall": True, "recall_sync": True, "auto_retain": False}
        config["hindsight"] = hindsight
        shutil.copytree(run.CHECKOUT / PLUGIN, root / "plugins" / "hindsight")
        (root / "hindsight").mkdir()
        (root / "hindsight" / "config.json").write_text(json.dumps(hindsight, indent=2))
        secrets.append(f"HINDSIGHT_API_KEY={key}")
    if setup == "rawlog":
        shutil.copy(STUDY / f"rawlog-{apps['env']['DOLPHINBENCH_PERSONA']}" / "state.db", root / "state.db")
    if setup == "default":  # what Hermes kept from going through the history: its notes and its session store
        src = STUDY / f"default-{apps['env']['DOLPHINBENCH_PERSONA']}-{model}" / "profiles" / "replay"
        shutil.copytree(src / "memories", root / "memories", ignore=shutil.ignore_patterns("*.lock"))
        shutil.copy(src / "state.db", root / "state.db")
    if model.startswith("claude"):
        secrets.append(f"CLAUDE_CODE_OAUTH_TOKEN={os.environ['CLAUDE_CODE_OAUTH_TOKEN']}")
    else:  # Codex subscription login, copied so the run never touches the user's own Hermes home
        auth = json.loads((Path.home() / ".hermes" / "auth.json").read_text())
        pool = {"openai-codex": auth["credential_pool"]["openai-codex"]}
        (root / "auth.json").write_text(json.dumps({**auth, "credential_pool": pool, "active_provider": "openai-codex"}))
    (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (root / ".env").write_text("".join(s + "\n" for s in secrets))
    return profile


def run_test(a) -> dict:
    sys.path.insert(0, str(run.CHECKOUT / "tools"))
    sys.path.insert(0, str(run.CHECKOUT))
    import hindsight_smoke as smoke  # the fork's driver: app setup, story clock, gateway cleanup, grading
    from harness.dataset import load_test
    from harness.runner import Runner

    spec = load_test(run.CHECKOUT / "tests" / a.persona / f"{a.test_id}.yaml")
    with tempfile.TemporaryDirectory(prefix=f"memstudy-{a.setup}-{a.test_id}-") as raw:
        runner = Runner.__new__(Runner)
        runner.release, runner.directory, runner.release_root = smoke.RELEASE, Path(raw), run.CHECKOUT
        runner.adapter = type("A", (), {"app_python": os.environ["DOLPHINBENCH_APP_PYTHON"]})()
        apps = runner._apps("tests", a.persona, a.test_id, spec)
        apps["env"].update(smoke.story_clock(spec))
        apps["env"]["DOLPHINBENCH_PERSONA"] = a.persona
        home = Path(raw) / "hermes-home"
        profile = write_profile(home, a.setup, a.model, a.bank, apps)
        usage = Path(raw) / "usage.json"
        env = {**os.environ, "HERMES_HOME": str(home), "DOLPHINBENCH_HINDSIGHT_READ_ONLY": "1", **smoke.story_clock(spec)}
        message = f"[{spec['narrative_anchor_date']}] {spec['test']}"
        t0 = time.perf_counter()
        proc = subprocess.run([str(run.HERMES / ".venv/bin/hermes"), "-p", profile, "-z", message,
                               "--usage-file", str(usage)], env=env, capture_output=True, text=True, timeout=900, cwd=raw)
        seconds = time.perf_counter() - t0
        smoke.stop_gateway(home)
        calls = smoke.load_tool_calls(Path(apps["env"]["DOLPHINBENCH_LOG_PATH"]))
        config = dict(spec["grade"]["config"])
        assertions = config.get("assertions", [])
        config["assertions"] = [x for x in assertions if "judge" not in x["type"]]
        grade = smoke.grade_tool_trace(calls, config, spec["test"])
        used = json.loads(usage.read_text()) if usage.exists() else None
        steps = _steps(home / "profiles" / profile / "state.db", (used or {}).get("session_id", ""))
        if a.keep:  # for inspection; secrets left behind
            shutil.copytree(raw, Path(a.keep) / f"{a.setup}-{a.test_id}", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("auth.json", ".env", "*.lock"))
        return {
            "id": a.test_id, "persona": a.persona, "setup": a.setup, "model": a.model,
            "exit": proc.returncode, "answer": proc.stdout.strip(), "stderr": proc.stderr.strip()[-600:],
            "seconds": round(seconds, 1),
            "usage": used,
            "memory_calls": sum(s in ("memory", "session_search") or s.startswith("hindsight_") for s in steps),
            "agent_tools": steps,
            "tools_called": [c.get("tool") for c in calls],
            "passed_deterministic": grade.get("passed"),
            "passed": grade.get("passed") if len(assertions) == len(config["assertions"]) else (
                False if not grade.get("passed") else None),
            "judge_checks": [x for x in assertions if "judge" in x["type"]],
            "calls": calls,
            "checks": grade.get("checks", grade.get("assertions")),
        }


def _steps(db: Path, session_id: str) -> list[str]:
    """Tool names the agent called in its test session, unwrapping Hermes' deferred tool_call wrapper."""
    import sqlite3
    if not db.exists() or not session_id:
        return []
    rows = sqlite3.connect(db).execute(
        "select tool_calls from messages where session_id=? and role='assistant'", (session_id,)).fetchall()
    names = []
    for (raw,) in rows:
        for tc in json.loads(raw or "[]"):
            fn = tc.get("function") or {}
            name, args = fn.get("name", ""), fn.get("arguments") or "{}"
            if name != "tool_call":
                names.append(name)
                continue
            # deferred tools: the real ones are named in the arguments, one or a batch ("calls")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                args = {}
            entries = args.get("calls") if isinstance(args.get("calls"), list) else [args]
            names += [(e or {}).get("name") or "tool_call" for e in entries]
    return names


def seed_rawlog(persona: str) -> None:
    """A Hermes session store holding the history, one session per message: the user message (with the
    "[date] " prefix Hermes received) and the reply from the published run, the same turns the bank holds."""
    out = STUDY / f"rawlog-{persona}"
    if (out / "state.db").exists():
        print(f"exists: {out / 'state.db'}")
        return
    out.mkdir(parents=True, exist_ok=True)
    import uuid
    root = run.CHECKOUT
    sim = yaml.safe_load((root / f"registry/personas/{persona}/life_sim.yaml").read_text())
    replies = {r["message_number"]: r["response"] for r in json.loads(
        (root / f"results/hermes/gpt-5.6-luna/hindsight/{persona}/ingestion.json").read_text())["responses"]}
    turns, n = [], 0
    for session in sim["sessions"]:
        for index, message in enumerate(session["messages"]):
            n += 1
            sid = "seed-" + str(uuid.uuid5(uuid.NAMESPACE_URL, f"{session['id']}:{index}"))
            turns.append([sid, f"[{session['narrative_date']}] {message.strip()}", replies[n]])
    (out / "turns.json").write_text(json.dumps(turns))
    # Written through Hermes' own store API (its Python), so the search index is maintained as Hermes does it.
    script = f"""
import json, sys
sys.path.insert(0, {str(run.HERMES)!r})
import hermes_bootstrap
from hermes_state import SessionDB
db = SessionDB(db_path={str(out / 'state.db')!r})
turns = json.load(open({str(out / 'turns.json')!r}))
for sid, user, assistant in turns:
    db.create_session(sid, "cli")
    db.append_message(sid, "user", user)
    db.append_message(sid, "assistant", assistant)
    db.end_session(sid, "user_exit")
db.close()
print("seeded", len(turns))
"""
    env = {**os.environ, "HERMES_HOME": str(out)}
    subprocess.run([str(run.HERMES / ".venv/bin/python"), "-c", script], check=True, env=env)


def replay_default(persona: str, model: str, first: int, last: int, workers: int) -> None:
    """Hermes goes through the history as a user's Hermes would, the way the published built-in run did:
    every history message is its own one-shot session with built-in memory on; Hermes decides what to keep
    in MEMORY.md / USER.md, and its session store keeps every session. Only the memory toolset is given
    (no shell: the history asks for nothing else, and nothing runs on the host).
    Sends run in order with a small window of parallel sessions; each turn's usage is appended to
    usage.jsonl, so the write cost of this set-up is measured. Resumable."""
    from concurrent.futures import ThreadPoolExecutor
    home = STUDY / f"default-{persona}-{model}"
    root = home / "profiles" / "replay"
    if not root.exists():
        root.mkdir(parents=True)
        config = {"_config_version": 54, "model": {**provider_for(model), "context_length": 1050000},
                  "memory": {"memory_enabled": True, "user_profile_enabled": True},
                  "toolsets": ["memory"], "platform_toolsets": {"cli": ["memory"]},
                  "agent": {"reasoning_effort": "high", "max_turns": 10, "api_max_retries": 8,
                            "retry_rate_limits_until_success": True}}
        (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        if model.startswith("claude"):
            (root / ".env").write_text(f"CLAUDE_CODE_OAUTH_TOKEN={os.environ['CLAUDE_CODE_OAUTH_TOKEN']}\n")
        else:
            auth = json.loads((Path.home() / ".hermes" / "auth.json").read_text())
            pool = {"openai-codex": auth["credential_pool"]["openai-codex"]}
            (root / "auth.json").write_text(json.dumps({**auth, "credential_pool": pool, "active_provider": "openai-codex"}))
    log = home / "usage.jsonl"
    done = ({r["n"] for r in map(json.loads, log.read_text().splitlines()) if r["exit"] == 0}
            if log.exists() else set())  # failed turns are retried on the next run
    sim = yaml.safe_load((run.CHECKOUT / f"registry/personas/{persona}/life_sim.yaml").read_text())
    jobs, n = [], 0
    for session in sim["sessions"]:
        for message in session["messages"]:
            n += 1
            if first <= n <= last and n not in done:
                jobs.append((n, f"[{session['narrative_date']}] {message.strip()}"))

    def send(job):
        n, text = job
        usage = home / f"u-{n}.json"
        env = {**os.environ, "HERMES_HOME": str(home)}
        t0 = time.perf_counter()
        proc = subprocess.run([str(run.HERMES / ".venv/bin/hermes"), "-p", "replay", "-z", text, "--usage-file", str(usage)],
                              env=env, capture_output=True, text=True, timeout=900, cwd=str(home))
        row = {"n": n, "exit": proc.returncode, "seconds": round(time.perf_counter() - t0, 1),
               "usage": json.loads(usage.read_text()) if usage.exists() else None,
               **({"stderr": proc.stderr[-300:]} if proc.returncode else {})}
        usage.unlink(missing_ok=True)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")

    print(f"{len(jobs)} turns to replay", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(send, jobs))
    for name in ("MEMORY.md", "USER.md"):
        f = root / "memories" / name
        print(name, len(f.read_text()) if f.exists() else 0, "chars")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["test", "seed-rawlog", "replay-default"])
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=10**9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--setup", choices=SETUPS)
    ap.add_argument("--persona", required=True)
    ap.add_argument("--test-id")
    ap.add_argument("--bank", default="")
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--out")
    ap.add_argument("--keep", help="copy the test's Hermes home here for inspection")
    a = ap.parse_args()
    os.environ.update(run.ensure())
    if a.command == "replay-default":
        replay_default(a.persona, a.model, a.first, a.last, a.workers)
        return 0
    if a.command == "seed-rawlog":
        seed_rawlog(a.persona)
        return 0
    result = run_test(a)
    Path(a.out).write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: result.get(k) for k in ("id", "setup", "passed", "seconds", "memory_calls")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
