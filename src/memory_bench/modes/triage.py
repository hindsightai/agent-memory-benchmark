"""Triage mode: one Hermes agent walks a whole triagebench stream; the memory provider's name picks
what carries over between events.

  hermes-none     nothing carries over: memory and session_search off, so a new session sees only its
                  own ticket; announcements and resolutions are not sent (nothing would keep them)
  hermes-default  Hermes as shipped: one home for the stream, built-in memory (MEMORY.md / USER.md)
                  and session_search on, no instruction added
  hermes-rawlog   one home for the stream, session_search over every past session, plus Hatchery's
                  "search before acting" instruction (as in the memory study)

Every set-up keeps one Hermes home for the whole stream (a new home costs ~75 s of start-up), with
its gateway started before the clock runs. Each event is a new `hermes -z` session. A ticket's answer is graded at once; then its resolution
(the right answer and why) is sent in the same session, so the set-ups that keep sessions keep the
ticket, the answer and the fix together. The handbook is the system prompt (`agent.system_prompt`),
never the ticket, so a set-up that saves sessions does not save it again each time.

Hermes runs headless in a throwaway HERMES_HOME (never ~/.hermes) with only the `memory` toolset
(plus `session_search` where the set-up has it): no shell, files or web. Model: Claude Haiku 5.5 on
the Claude subscription (CLAUDE_CODE_OAUTH_TOKEN, written to the home's .env, as the memory study's
setups.py does).

Env: HERMES_BIN (the pinned Hermes, e.g. ~/.cache/amb/dolphinbench-hermes/.venv/bin/hermes),
TRIAGE_MODEL (claude-haiku-5-5), TRIAGE_REASONING (high), TRIAGE_TICKETS (stop after N tickets),
TRIAGE_KEEP_HOMES (keep the homes to inspect; they hold the token in .env).
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from ..dataset import triagebench as tb
from ..memory.base import MemoryProvider
from ..models import AnswerResult
from .base import ResponseMode

# set-up -> (built-in memory, toolsets, raw-log instruction, keeps anything between events)
ARMS = {
    "hermes-none": (False, ("memory",), False, False),
    "hermes-default": (True, ("memory", "session_search"), False, True),
    "hermes-rawlog": (False, ("memory", "session_search"), True, True),
}
# Hatchery's raw-log prompt (clavia-labs/agent-memory-benchmarks, sessions.ts), as the memory study
# uses it, with "the user's apps" -> "the ticket queue" and "app tools" -> "answer format".
RAWLOG_PROMPT = (
    "You have access to the ticket queue and past session logs. Each past session is stored verbatim and searchable.\n"
    "Before acting on the user's request, search the user's past sessions using session_search to check relevant "
    "preferences, contacts, dates, policies, and any updates.\n"
    "Always check whether later sessions updated earlier facts or rules, then complete the request accurately "
    "using the answer format."
)
# Hermes' default deferred tools minus session_search, as in the memory study (setups.py DEFER).
DEFER = ["computer_use", "image_generate", "todo_list", "process_manage", "cronjob_manage", "browser_vault",
         "text_to_speech", "manage_connections", "drive_preview", "gui_tour", "desktop_preview", "annotate_preview",
         "manage_catalog", "show_tip", "desktop_project", "close_terminal", "set_theme", "read_terminal",
         "read_window_below", "focus_pane"]
# $ per 1M tokens, Anthropic list price (base tier, prompts under 100K tokens).
PRICES = {"claude-haiku-5-5": {"input": 0.10, "cache_read": 0.01, "cache_write": 0.125, "output": 0.50}}
MEMORY_TOOLS = ("memory", "session_search")
USAGE_KEYS = ("api_call_count", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
TIMEOUT_S = 600


def ticket_prompt(t: dict) -> str:
    return (f"Ticket {t['id']} (day {t['day']}, {t['time']})\nCustomer: {t['customer']}\nReporter: {t['reporter']}\n"
            f"Subject: {t['subject']}\n\n{t['body']}\n\nTriage this ticket. Reply with only the JSON object.")


def announcement_prompt(a: dict) -> str:
    return f"Announcement from the support lead (day {a['day']}, {a['time']}):\n{a['text']}\n\nReply with: noted."


class _Hermes:
    """One set-up's Hermes homes and turns."""

    def __init__(self, arm: str, model: str, reasoning: str):
        self.builtin, self.toolsets, self.rawlog, self.remembers = ARMS[arm]
        self.model, self.reasoning = model, reasoning
        self.bin = os.environ.get("HERMES_BIN", "hermes")
        self.home: Path | None = None

    def new_home(self) -> None:
        home = Path(tempfile.mkdtemp(prefix="amb-triage-"))
        (home / "work").mkdir()
        system = tb.handbook() + ("\n\n" + RAWLOG_PROMPT if self.rawlog else "")
        mem = "true" if self.builtin else "false"
        (home / "config.yaml").write_text(
            f"model:\n  default: {self.model}\n  provider: anthropic\n"
            f"tools:\n  tool_search:\n    defer: {json.dumps(DEFER)}\n"
            f"memory:\n  memory_enabled: {mem}\n  user_profile_enabled: {mem}\n"
            f"agent:\n  system_prompt: {json.dumps(system)}\n"  # JSON is valid YAML
            "  api_max_retries: 8\n  retry_rate_limits_until_success: true\n")
        env_file = home / ".env"
        env_file.write_text(f"CLAUDE_CODE_OAUTH_TOKEN={os.environ['CLAUDE_CODE_OAUTH_TOKEN']}\n")
        env_file.chmod(0o600)
        self.home = home
        self._start_gateway()

    def _env(self) -> dict:
        return {**os.environ, "HERMES_HOME": str(self.home)}

    def _start_gateway(self, timeout: float = 300) -> None:
        """Start the home's gateway and wait until it answers, so its start-up is not timed."""
        log = open(self.home / "gateway-amb.log", "ab")
        subprocess.Popen([self.bin, "gateway", "run", "--quiet", "--idle-exit"], env=self._env(), stdout=log,
                         stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, cwd=self.home / "work")
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = subprocess.run([self.bin, "gateway", "status"], env=self._env(), capture_output=True, text=True, check=False)
            if "Gateway is running" in r.stdout:
                return
            time.sleep(2)
        raise RuntimeError(f"Hermes gateway did not start in {self.home}")

    def turn(self, prompt: str, sid: str | None = None) -> tuple[str, str]:
        """One `hermes -z` call; returns (reply, session id)."""
        assert self.home is not None
        usage = self.home / f"usage-{uuid.uuid4().hex[:8]}.json"
        cmd = [self.bin, "-z", prompt, "-t", ",".join(self.toolsets), "--reasoning", self.reasoning,
               "--usage-file", str(usage)]
        if sid:
            cmd += ["--resume", sid]
        proc = subprocess.run(cmd, env=self._env(), capture_output=True, text=True, timeout=TIMEOUT_S, cwd=self.home / "work", check=False)
        u = json.loads(usage.read_text()) if usage.exists() else {}
        usage.unlink(missing_ok=True)
        if proc.returncode != 0 or u.get("failed"):
            raise RuntimeError(f"hermes failed (exit {proc.returncode}): {(u.get('failure') or proc.stderr)[-600:]}")
        return proc.stdout.strip(), sid or u.get("session_id", "")

    def session_stats(self, sid: str) -> dict:
        """Tokens, priced cost and memory tool calls of one session, from Hermes' own store."""
        with sqlite3.connect(self.home / "state.db") as db:
            row = db.execute(f"select {', '.join(f'sum({k})' for k in USAGE_KEYS)} from session_model_usage "
                             "where session_id=?", (sid,)).fetchone()
            calls = db.execute("select tool_calls from messages where session_id=? and role='assistant'",
                               (sid,)).fetchall()
        u = {k: int(v or 0) for k, v in zip(USAGE_KEYS, row)}
        p = PRICES[self.model]
        cost = (u["input_tokens"] * p["input"] + u["cache_read_tokens"] * p["cache_read"]
                + u["cache_write_tokens"] * p["cache_write"] + u["output_tokens"] * p["output"]) / 1e6
        names = [(tc.get("function") or {}).get("name", "") for (raw,) in calls for tc in json.loads(raw or "[]")]
        return {**u, "cost_usd": round(cost, 6), "tools": names,
                "memory_calls": sum(n in MEMORY_TOOLS for n in names)}

    def memory_files(self) -> dict:
        mem = self.home / "memories" if self.home else None
        return {p.name: p.read_text() for p in sorted(mem.glob("*.md"))} if mem and mem.exists() else {}

    def close(self) -> None:
        """Stop the home's gateway (one per HERMES_HOME) and remove the home."""
        if self.home is None:
            return
        for name in ("gateway.lock", "gateway.pid"):
            try:
                pid = int(json.loads((self.home / name).read_text())["pid"])
                os.kill(pid, signal.SIGTERM)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            # wait for it to exit: removing the home under a live gateway leaves files (and .env) behind
            deadline = time.time() + 60
            while time.time() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.5)
            else:
                os.kill(pid, signal.SIGKILL)
        if not os.environ.get("TRIAGE_KEEP_HOMES"):
            shutil.rmtree(self.home, ignore_errors=True)
        self.home = None


def run_stream(arm: str, split: str, max_tickets: int | None, model: str, reasoning: str) -> dict:
    events = tb.stream(split)
    agent = _Hermes(arm, model, reasoning)
    rows: list[dict] = []
    other = {"announcements": 0, "cost_usd": 0.0, "seconds": 0.0}
    t_start = time.perf_counter()
    try:
        for e in events:
            if max_tickets is not None and len(rows) >= max_tickets:
                break
            if agent.home is None:
                agent.new_home()
            if e["type"] == "announcement":
                if not agent.remembers:
                    continue  # nothing would keep it
                t0 = time.perf_counter()
                _, sid = agent.turn(announcement_prompt(e))
                other["announcements"] += 1
                other["seconds"] += time.perf_counter() - t0
                other["cost_usd"] += agent.session_stats(sid)["cost_usd"]
                continue
            t0 = time.perf_counter()
            reply, sid = agent.turn(ticket_prompt(e))
            answer = tb.parse_answer(reply)
            if answer is None:  # one repair turn
                reply, _ = agent.turn("Your reply was not a JSON object. Reply with only the JSON object, nothing else.", sid)
                answer = tb.parse_answer(reply)
            seconds = time.perf_counter() - t0
            fields = tb.grade(e, answer, events)
            if agent.remembers:
                agent.turn(tb.resolution(e) + "\n\nReply with: noted.", sid)
            stats = agent.session_stats(sid)
            rows.append({"id": e["id"], "day": e["day"], "kind": e["kind"], "needs": e["needs"],
                         "answer": answer, "raw": None if answer else reply[-400:], "gold": e["gold"],
                         "fields": fields, "correct": all(fields.values()), "seconds": round(seconds, 2),
                         **{k: stats[k] for k in ("cost_usd", "memory_calls", "tools", *USAGE_KEYS)}})
        memory_files = agent.memory_files()
    finally:
        agent.close()
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n if n else 0.0
    return {"arm": arm, "split": split, "model": model, "reasoning": reasoning, "tickets": rows,
            "accuracy": round(acc, 4), "announcements": other["announcements"],
            "cost_usd": round(sum(r["cost_usd"] for r in rows) + other["cost_usd"], 4),
            "wall_s": round(time.perf_counter() - t_start, 1), "memory_files": memory_files}


class TriageMode(ResponseMode):
    name = "triage"
    description = "A Hermes agent triages a whole triagebench stream; the provider name picks its memory set-up."

    def __init__(self) -> None:
        self._model = os.environ.get("TRIAGE_MODEL", "claude-haiku-5-5")
        self._reasoning = os.environ.get("TRIAGE_REASONING", "high")

    @property
    def llm_id(self) -> str | None:
        return f"hermes:{self._model}:{self._reasoning}"

    def answer(self, query: str, memory: MemoryProvider, task_type: str = "triage", user_id: str | None = None) -> AnswerResult:
        raise NotImplementedError("triage needs the query meta (split); the runner calls async_answer")

    def answer_from_context(self, query: str, context: str, task_type: str = "triage") -> AnswerResult:
        raise NotImplementedError("triage runs the agent; --skip-retrieval is not supported")

    async def async_answer(self, query: str, memory: MemoryProvider, task_type: str = "triage",
                           user_id: str | None = None, meta: dict | None = None) -> AnswerResult:
        if memory.name not in ARMS:
            raise ValueError(f"triage has no set-up for memory provider '{memory.name}'. Available: {list(ARMS)}")
        if self._model not in PRICES:
            raise ValueError(f"no price for {self._model}; add it to PRICES")
        limit = os.environ.get("TRIAGE_TICKETS")
        result = await asyncio.to_thread(run_stream, memory.name, (meta or {})["split"],
                                         int(limit) if limit else None, self._model, self._reasoning)
        return AnswerResult(answer=f"accuracy={result['accuracy']:.3f} over {len(result['tickets'])} tickets",
                            reasoning="", context=f"arm={memory.name}",
                            retrieve_time_ms=result["wall_s"] * 1000, raw_response=result)
