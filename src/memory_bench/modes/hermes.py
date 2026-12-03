"""Hermes mode: "deep work" answering. Each question goes to the Hermes agent, which searches the
memory bank through its own Hindsight plugin as many times as it decides to, then answers.

The other modes are "interaction" answering: one retrieval, one answer. This one has no retrieval
budget — the agent loops over the plugin's recall/reflect tools until it is done — so it is the
like-for-like counterpart of agentic search over a raw log.

The runner ingests the dataset into the provider as usual; this mode only points Hermes at the
bank the provider wrote (`HINDSIGHT_BANK_ID`, which the plugin honours over its config file).

Hermes runs in its own home (never ~/.hermes), on the Codex subscription (provider openai-codex),
with only the `memory` toolset — no shell, files or web — and its built-in notes off, so a
question can neither leave anything behind for the next one nor read anything but the bank.
The plugin never writes (auto_retain off) and recalls against the current question (recall_sync).

Env: HERMES_MODEL (default gpt-6-luna), HERMES_REASONING (default high), HERMES_BIN (default
`hermes`), HERMES_PYTHON (Hermes' own interpreter, to import the Codex login), HERMES_AGENT_DIR
(the Hermes checkout, default ~/.hermes/hermes-agent), HERMES_HINDSIGHT_PLUGIN_DIR (plugin to
install, default ~/.hermes/plugins/hindsight), HINDSIGHT_HTTP_URL (the bench's server).
"""
import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from .base import ResponseMode
from ..memory.base import MemoryProvider
from ..models import AnswerResult

_TIMEOUT_S = 900


class HermesMode(ResponseMode):
    name = "hermes"
    description = "Deep work: the Hermes agent answers through its Hindsight plugin, searching the bank as often as it decides to."

    def __init__(self):
        self._model = os.environ.get("HERMES_MODEL", "gpt-6-luna")
        self._reasoning = os.environ.get("HERMES_REASONING", "high")
        self._bin = os.environ.get("HERMES_BIN", "hermes")
        self._home: Path | None = None

    @property
    def llm_id(self) -> str | None:
        return f"hermes:{self._model}:{self._reasoning}"

    def _setup_home(self) -> Path:
        if self._home:
            return self._home
        home = Path(tempfile.mkdtemp(prefix="amb-hermes-"))
        (home / "config.yaml").write_text(
            f"model:\n  default: {self._model}\n  provider: openai-codex\n"
            "memory:\n  provider: hindsight\n  memory_enabled: false\n  user_profile_enabled: false\n"
        )
        plugin = Path(os.path.expanduser(os.environ.get("HERMES_HINDSIGHT_PLUGIN_DIR", "~/.hermes/plugins/hindsight")))
        shutil.copytree(plugin, home / "plugins" / "hindsight", ignore=shutil.ignore_patterns(".venv", "tests", "__pycache__"))
        (home / "hindsight").mkdir()
        (home / "hindsight" / "config.json").write_text(json.dumps({
            "mode": "local_external",
            "api_url": os.environ.get("HINDSIGHT_HTTP_URL", "http://localhost:8888"),
            "api_key": os.environ.get("HINDSIGHT_HTTP_KEY", ""),
            "auto_retain": False,
            "recall_sync": True,
            # The plugin surfaces only observations by default; bench banks are built without
            # them (enable_observations off), so recall would find nothing. Same types as `rag`.
            "recall_types": "observation,world,experience",
        }))
        # The Codex login, imported the way `hermes auth` does it, into this home only.
        agent_dir = os.path.expanduser(os.environ.get("HERMES_AGENT_DIR", "~/.hermes/hermes-agent"))
        python = os.environ.get("HERMES_PYTHON") or _hermes_python(agent_dir)
        subprocess.run(
            [python, "-I", "-c",
             f"import sys; sys.path.insert(0, {agent_dir!r}); import hermes_bootstrap\n"
             "from hermes_cli.auth import _import_codex_cli_tokens as i, _save_codex_tokens as s\n"
             "t = i(); assert t, 'no Codex login'; s(t)"],
            check=True, capture_output=True, text=True, env={**os.environ, "HERMES_HOME": str(home)},
        )
        self._home = home
        return home

    def answer(self, query: str, memory: MemoryProvider, task_type: str = "open", user_id: str | None = None) -> AnswerResult:
        return asyncio.run(self.async_answer(query, memory, task_type=task_type, user_id=user_id))

    def answer_from_context(self, query: str, context: str, task_type: str = "open") -> AnswerResult:
        raise NotImplementedError("hermes mode retrieves inside the agent; --skip-retrieval is not supported")

    async def async_answer(self, query: str, memory: MemoryProvider, task_type: str = "open",
                           user_id: str | None = None, meta: dict | None = None) -> AnswerResult:
        home = await asyncio.to_thread(self._setup_home)
        bank = memory._bank_id_for(user_id)
        usage = home / f"usage-{uuid.uuid4().hex[:8]}.json"
        cmd = [self._bin, "-z", query, "-t", "memory", "--reasoning", self._reasoning, "--usage-file", str(usage)]
        env = {**os.environ, "HERMES_HOME": str(home), "HINDSIGHT_BANK_ID": bank}
        t0 = time.perf_counter()
        proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, cwd=str(home),
                                       env=env, timeout=_TIMEOUT_S)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        u = json.loads(usage.read_text()) if usage.exists() else {}
        if proc.returncode != 0 or u.get("failed"):
            # Fail loudly: a dead agent otherwise reads as a wrong answer about memory.
            raise RuntimeError(f"hermes failed (exit {proc.returncode}): {(u.get('failure') or proc.stderr)[-400:]}")
        steps = _session_steps(home, u.get("session_id") or "")
        tool_outputs = [s["out"] for s in steps if s["k"] == "result" and s["out"]]
        return AnswerResult(
            answer=proc.stdout.strip(),
            # retain_calls: the plugin offers no way to hide hindsight_retain, so a write into the
            # bank (which later questions would read) is counted here rather than prevented.
            reasoning=(f"bank={bank} api_calls={u.get('api_calls')} tool_calls={sum(s['k'] == 'tool' for s in steps)} "
                       f"retain_calls={sum(s['k'] == 'tool' and s['tool'] == 'hindsight_retain' for s in steps)}"),
            # non-empty even with no tool call: the plugin's automatic recall still ran
            context="\n\n---\n\n".join(tool_outputs) or "(no tool calls; automatic recall only)",
            retrieve_time_ms=round(elapsed_ms, 1),
            raw_response={"usage": u, "trajectory": steps},
        )


def _hermes_python(agent_dir: str) -> str:
    """The interpreter Hermes' own launcher execs (its first `exec <python>` line)."""
    launcher = Path(agent_dir) / ".hermes" / "bin" / "hermes"
    for line in launcher.read_text().splitlines():
        if line.startswith("exec "):
            return line.split()[1]
    raise RuntimeError(f"cannot find Hermes' interpreter in {launcher}; set HERMES_PYTHON")


def _session_steps(home: Path, session_id: str) -> list[dict]:
    """The session's tool calls and their results, from Hermes' session store."""
    db = home / "state.db"
    if not session_id or not db.exists():
        return []
    rows = sqlite3.connect(db).execute(
        "select role, content, tool_calls, tool_name from messages where session_id=? order by id", (session_id,)
    ).fetchall()
    steps: list[dict] = []
    for role, content, tool_calls, tool_name in rows:
        if role == "assistant":
            for tc in json.loads(tool_calls or "[]"):
                fn = tc.get("function") or {}
                steps.append({"k": "tool", "tool": fn.get("name", ""), "arg": str(fn.get("arguments", ""))[:300]})
        elif role == "tool":
            steps.append({"k": "result", "tool": tool_name or "", "out": str(content or "")})
    return steps
