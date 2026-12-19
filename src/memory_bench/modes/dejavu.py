"""DejaVuBench mode: one solver walks the whole task stream; the memory provider picks the arm.

The paper's minimal harness (arXiv:2612.10884, Section 3.2): tools ``bash``, ``read_file``,
``write_file`` and ``finish``; the harness compacts the context once it reaches 75% of the window,
with the solver model as summarizer; tool output is capped; turn and time budgets per task. Each
task runs in a fresh sandbox (the Harbor DABStep image: Ubuntu 24.04, pandas, the seven data files in
/app/data) and is graded by the DABStep scorer on /app/answer.txt. The solver never sees its grade.

Arms, by memory provider (as in the paper):
  vanilla    control: every task starts fresh, nothing carries over
  any other  the paper's Mem0 arm, for any AMB provider: after each session the session is ingested
             into the provider; before each task its top-10 memories for the task are retrieved and
             injected into the task prompt. ``hindsight-http`` is Hindsight on this protocol.

Model: Claude Haiku 5.5 (DEJAVU_MODEL), adaptive thinking at medium effort (the paper's setting), on
the Claude subscription: CLAUDE_CODE_OAUTH_TOKEN, or on macOS Claude Code's own login in the
keychain, re-read when it expires. ANTHROPIC_API_KEY bills an API key instead.

Env: DEJAVU_MODEL, DEJAVU_EFFORT (medium), DEJAVU_TASKS (stop after N tasks), DEJAVU_MAX_TURNS (100),
DEJAVU_TASK_TIMEOUT_S (1800, Harbor's agent timeout), DEJAVU_MEMORY_READ (recall | reflect), DEJAVU_CONCURRENCY (control only: tasks at
once, default 1), DEJAVU_OUT (outputs/dejavu: one tasks.jsonl per stream; a rerun with the same
DEJAVU_RUN resumes it, and AMB_RESUME=1 keeps its bank).
"""
from __future__ import annotations

import asyncio
import json
import os
import platform
import subprocess
import time
import uuid
from pathlib import Path

import httpx

from ..dataset import dejavubench as djv
from ..dataset.dejavu.dabstep_scorer import question_scorer
from ..memory.base import MemoryProvider
from ..models import AnswerResult, Document
from .base import ResponseMode

IMAGE = "amb-dejavu-dabstep:1"
BASE_IMAGE = "ghcr.io/laude-institute/t-bench/ubuntu-24-04:20250624"  # Harbor's DABStep base
DOCKERFILE = f"""FROM {BASE_IMAGE}
WORKDIR /app
RUN apt-get update && apt-get install -y python3-pip curl && \\
    pip3 install pandas --break-system-packages && apt-get clean && rm -rf /var/lib/apt/lists/*
COPY . /app/data/
"""
OAUTH_PREFIX = "You are Claude Code, Anthropic's official CLI for Claude."  # the subscription login requires it first
SYSTEM = """You are an autonomous agent working in a Linux sandbox. Solve the task you are given using the tools:
- bash: run a shell command (working directory /app); python3 with pandas is installed.
- read_file / write_file: read or write a file.
- finish: call it once the task is complete.
Work step by step and verify your results. There is no user to ask: decide yourself, then call finish."""
MEMORY_BLOCK = """## Memory
Notes recalled from your memory of EARLIER, DIFFERENT tasks on the same data. They may be incomplete or wrong: use them where they help, verify before relying on them, and answer only the task given after them.

{notes}

---

"""
COMPACT_PROMPT = ("Your context is almost full. Summarize the work so far for yourself: the task, what you found "
                  "(files, columns, rules, intermediate results), what is done and what remains. Be complete and "
                  "precise; this summary replaces the conversation.")
TOOLS = [
    {"name": "bash", "description": "Run a bash command in the sandbox and return its output.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read a text file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write a text file (overwrites).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"]}},
    {"name": "finish", "description": "Call when the task is complete.",
     "input_schema": {"type": "object", "properties": {}}},
]
OUTPUT_CAP = 20_000  # chars of one tool result shown to the model
CONTEXT_WINDOW = 1_000_000  # Haiku 5.5
COMPACT_AT = 0.75
MEMORY_K = 10
# DEJAVU_MEMORY_READ: "recall" injects the provider's top-10 memories for the task (the paper's Mem0
# protocol, any provider); "reflect" injects the provider's own answer to REFLECT_QUERY (providers
# with direct_answer, e.g. Hindsight's reflect).
READ = os.environ.get("DEJAVU_MEMORY_READ", "recall")
REFLECT_QUERY = ("An agent is about to solve the task below on the same data files as earlier tasks. From memory, "
                 "list what will help it: the facts about the data and entities involved (exact values), the rules "
                 "and definitions that apply and how to apply them, working code approaches, and pitfalls seen "
                 "before. Only what memory supports; say nothing about tasks memory has no knowledge for.\n\n"
                 "TASK:\n{task}")
TRANSCRIPT_CAP = 1_500  # chars of one tool result kept in the session handed to memory


# ── model ────────────────────────────────────────────────────────────────────

def _oauth_token(refresh: bool = False) -> str:
    if (t := os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")) and not refresh:
        return t
    if platform.system() == "Darwin":
        raw = subprocess.run(["security", "find-generic-password", "-s", "Claude Code-credentials", "-w"],
                             capture_output=True, text=True, check=False).stdout
        if raw.strip():
            d = json.loads(raw)
            return (d.get("claudeAiOauth") or d)["accessToken"]
    if t := os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return t
    raise RuntimeError("no Claude login: set CLAUDE_CODE_OAUTH_TOKEN (`claude setup-token`) or ANTHROPIC_API_KEY")


class Claude:
    def __init__(self, model: str, effort: str):
        self.model, self.effort = model, effort
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        self.token = None if self.api_key else _oauth_token()
        self.http = httpx.AsyncClient(timeout=600)

    def _headers(self) -> dict:
        h = {"anthropic-version": "2023-06-01", "content-type": "application/json"}
        if self.api_key:
            h["x-api-key"] = self.api_key
        else:
            h["Authorization"] = f"Bearer {self.token}"
            h["anthropic-beta"] = "claude-code-20250219,oauth-2025-04-20"
        return h

    async def create(self, system: str, messages: list, tools: list | None = None) -> dict:
        sys_blocks = ([{"type": "text", "text": OAUTH_PREFIX}] if not self.api_key else []) + [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        body = {"model": self.model, "max_tokens": 32_000, "system": sys_blocks, "messages": _cached(messages),
                "thinking": {"type": "adaptive"}, "output_config": {"effort": self.effort}}
        if tools:
            body["tools"] = tools
        for attempt in range(12):
            try:
                r = await self.http.post("https://api.anthropic.com/v1/messages", headers=self._headers(), json=body)
            except httpx.TransportError:
                await asyncio.sleep(min(120, 5 * 2 ** attempt))
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 401 and not self.api_key:
                self.token = _oauth_token(refresh=True)  # Claude Code refreshed its login
            elif r.status_code not in (408, 429, 500, 502, 503, 504, 529):
                raise RuntimeError(f"anthropic {r.status_code}: {r.text[:500]}")
            await asyncio.sleep(min(300, 5 * 2 ** attempt))
        raise RuntimeError("anthropic: too many retries")


def _cached(messages: list) -> list:
    """Mark the last block for prompt caching, so every turn re-reads the conversation from cache."""
    if not messages:
        return messages
    out = messages[:-1]
    last = dict(messages[-1])
    content = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
    content = [*content[:-1], {**content[-1], "cache_control": {"type": "ephemeral"}}]
    return [*out, {**last, "content": content}]


# ── sandbox ──────────────────────────────────────────────────────────────────

def ensure_image() -> None:
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False).returncode == 0:
        return
    ctx = djv.context_dir()
    subprocess.run(["docker", "build", "-t", IMAGE, "-f", "-", str(ctx)], input=DOCKERFILE.encode(), check=True)


class Sandbox:
    def __init__(self) -> None:
        self.name = f"amb-djv-{uuid.uuid4().hex[:10]}"
        subprocess.run(["docker", "run", "-d", "--rm", "--name", self.name, "--network", "none", "--cpus", "1",
                        "--memory", "4g", IMAGE, "sleep", "infinity"], check=True, capture_output=True)

    async def run(self, command: str, stdin: str | None = None, timeout: float = 600) -> str:
        proc = await asyncio.create_subprocess_exec(
            "docker", "exec", "-i", "-w", "/app", self.name, "bash", "-lc", command,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(stdin.encode() if stdin is not None else None), timeout)
        except TimeoutError:
            proc.kill()
            return f"[command timed out after {timeout:.0f}s]"
        text = out.decode(errors="replace")
        return text if proc.returncode == 0 else f"{text}\n[exit code {proc.returncode}]"

    def close(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, check=False)


async def _tool(box: Sandbox, name: str, args: dict) -> str:
    if name == "bash":
        return await box.run(args.get("command", ""))
    if name == "read_file":
        return await box.run(f"cat -- {json.dumps(args.get('path', ''))}")
    if name == "write_file":
        path = json.dumps(args.get("path", ""))
        out = await box.run(f"mkdir -p \"$(dirname -- {path})\" && cat > {path}", stdin=args.get("content", ""))
        return out or "written"
    return f"unknown tool {name}"


def _cap(text: str, n: int) -> str:
    return text if len(text) <= n else f"{text[:n // 2]}\n[... {len(text) - n} chars cut ...]\n{text[-n // 2:]}"


# ── one task ─────────────────────────────────────────────────────────────────

async def solve(llm: Claude, task: dict, notes: str, max_turns: int, timeout_s: float) -> dict:
    """Run the agent on one task in a fresh sandbox; grade it. Returns the task's row plus its transcript."""
    prompt = (MEMORY_BLOCK.format(notes=notes) if notes else "") + task["instruction"]
    messages: list = [{"role": "user", "content": prompt}]
    # Not the instruction itself: recalled later, "Here is the question you need to answer" would
    # read as the new task's question.
    transcript = [f"EARLIER TASK (already finished): {task.get('question') or task['instruction']}"]
    usage = {"input_tokens": 0, "output_tokens": 0}
    turns, compactions, finished, error = 0, 0, False, None
    box = await asyncio.to_thread(Sandbox)
    t0 = time.monotonic()
    try:
        while turns < max_turns and not finished and time.monotonic() - t0 < timeout_s:
            resp = await llm.create(SYSTEM, messages, TOOLS)
            turns += 1
            u = resp["usage"]
            context = u["input_tokens"] + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
            usage["input_tokens"] += context
            usage["output_tokens"] += u["output_tokens"]
            content = resp["content"]
            messages.append({"role": "assistant", "content": content})
            results = []
            for block in content:
                if block["type"] == "text" and block["text"].strip():
                    transcript.append(f"ASSISTANT: {block['text'].strip()}")
                elif block["type"] == "tool_use":
                    name, args = block["name"], block.get("input") or {}
                    if name == "finish":
                        finished = True
                        out = "finished"
                    else:
                        out = await _tool(box, name, args)
                    transcript.append(f"TOOL CALL {name}: {_cap(json.dumps(args, ensure_ascii=False), 4000)}")
                    if name != "finish":
                        transcript.append(f"TOOL RESULT:\n{_cap(out, TRANSCRIPT_CAP)}")
                    results.append({"type": "tool_result", "tool_use_id": block["id"], "content": _cap(out, OUTPUT_CAP)})
            if not results:
                if resp.get("stop_reason") == "end_turn":
                    break  # answered without tools: the session is over
                results = [{"type": "text", "text": "Continue."}]
            messages.append({"role": "user", "content": results})
            if context > COMPACT_AT * CONTEXT_WINDOW and not finished:
                summary = await llm.create(SYSTEM, [*messages[:-1], {"role": "user", "content": [
                    *results, {"type": "text", "text": COMPACT_PROMPT}]}], TOOLS)
                text = "".join(b.get("text", "") for b in summary["content"] if b["type"] == "text")
                messages = [{"role": "user", "content": f"{prompt}\n\n## Summary of your work so far\n{text}"}]
                compactions += 1
        answer = (await box.run("cat /app/answer.txt 2>/dev/null | head -1")).strip()
    except Exception as e:  # an infrastructure failure scores the task 0, as a timeout would
        error, answer = f"{type(e).__name__}: {str(e)[:300]}", ""
    finally:
        await asyncio.to_thread(box.close)
    reward = 1.0 if question_scorer(answer.strip(), task["answer"]) else 0.0
    transcript.append(f"FINAL ANSWER WRITTEN: {answer or '(none)'}")
    return {"task_id": task["task_id"], "level": task["level"], "answer": answer, "expected": task["answer"],
            "reward": reward, "turns": turns, "finished": finished, "compactions": compactions,
            "wall_s": round(time.monotonic() - t0, 1), "error": error, **usage, "transcript": "\n\n".join(transcript)}


# ── the stream ───────────────────────────────────────────────────────────────

def _question(task: dict) -> str:
    """What memory is searched with: the task's own question, not the instruction around it, which is the
    same for every task and would outweigh it."""
    return f"{task['question']}\n{task['guidelines']}" if task.get("question") else task["instruction"]


async def run_stream(memory: MemoryProvider, seed: int, user_id: str, split: str) -> dict:
    tasks = djv.tasks()
    if n := os.environ.get("DEJAVU_TASKS"):
        tasks = tasks[: int(n)]
    llm = Claude(os.environ.get("DEJAVU_MODEL", "claude-haiku-5-5"), os.environ.get("DEJAVU_EFFORT", "medium"))
    max_turns = int(os.environ.get("DEJAVU_MAX_TURNS", "100"))
    timeout_s = float(os.environ.get("DEJAVU_TASK_TIMEOUT_S", "1800"))
    control = memory.name == "vanilla"
    run = os.environ.get("DEJAVU_RUN") or f"{split}-{memory.name}-s{seed}-{uuid.uuid4().hex[:6]}"
    out = Path(os.environ.get("DEJAVU_OUT", "outputs/dejavu")) / run / "tasks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["task_id"]: json.loads(line) for line in out.read_text().splitlines()} if out.exists() else {}
    await asyncio.to_thread(ensure_image)

    async def one(task: dict) -> dict:
        notes, mem_ms, n_mem = "", 0.0, 0
        if not control:
            t = time.perf_counter()
            if READ == "reflect":  # the memory system answers for itself what helps with this task
                answer, _, _ = await memory.async_direct_answer(REFLECT_QUERY.format(task=_question(task)),
                                                                user_id=user_id)
                notes, n_mem = answer.strip(), int(bool(answer.strip()))
            else:  # the paper's protocol: the top-10 memories for the task
                docs, _ = await memory.async_retrieve(_question(task), k=MEMORY_K, user_id=user_id)
                kept = [d.content.strip() for d in docs[:MEMORY_K] if d.content and d.content.strip()]
                notes, n_mem = "\n\n".join(f"- {c}" for c in kept), len(kept)
            mem_ms = (time.perf_counter() - t) * 1000
        row = await solve(llm, task, notes, max_turns, timeout_s)
        if not control:
            t = time.perf_counter()
            await memory.async_ingest([Document(
                id=f"{run}-{task['task_id']}", content=row["transcript"], user_id=user_id,
                context="A data-analysis agent's working session on one task over the shared /app/data files",
                messages=[{"role": "user", "content": task["instruction"]},
                          {"role": "assistant", "content": row["transcript"]}])])
            row["ingest_s"] = round(time.perf_counter() - t, 1)
        row.update(retrieve_ms=round(mem_ms), memories=n_mem, memory_text=notes)
        row.pop("transcript")
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[dejavu {run}] {len(done) + 1}/{len(tasks)} task {task['task_id']} reward={row['reward']:.0f} "
              f"turns={row['turns']} answer={row['answer'][:40]!r} expected={task['answer'][:40]!r}", flush=True)
        done[task["task_id"]] = row
        return row

    todo = [t for t in tasks if t["task_id"] not in done]
    if control:
        sem = asyncio.Semaphore(int(os.environ.get("DEJAVU_CONCURRENCY", "1")))

        async def gated(t: dict) -> dict:
            async with sem:
                return await one(t)
        await asyncio.gather(*(gated(t) for t in todo))
    else:
        for t in todo:  # memory arms: strictly in order, each task after the previous one is stored
            await one(t)
    rows = [done[t["task_id"]] for t in tasks]
    return {"accuracy": sum(r["reward"] for r in rows) / len(rows), "tasks": rows, "run": run, "model": llm.model,
            "effort": llm.effort, "arm": "control" if control else memory.name}


class DejaVuMode(ResponseMode):
    name = "dejavu"
    description = "One solver walks the DejaVuBench task stream in a sandbox; memory carries over between tasks."

    @property
    def llm_id(self) -> str | None:
        return os.environ.get("DEJAVU_MODEL", "claude-haiku-5-5")

    def answer(self, query: str, memory: MemoryProvider, task_type: str = "dejavu", user_id: str | None = None) -> AnswerResult:
        raise NotImplementedError("dejavu runs async")

    def answer_from_context(self, query: str, context: str, task_type: str = "dejavu") -> AnswerResult:
        raise NotImplementedError("dejavu grades by running the agent; --skip-retrieval is not supported")

    async def async_answer(self, query: str, memory: MemoryProvider, task_type: str = "dejavu",
                           user_id: str | None = None, meta: dict | None = None) -> AnswerResult:
        meta = meta or {}
        result = await run_stream(memory, meta["seed"], user_id or f"s{meta['seed']}", meta["split"])
        return AnswerResult(answer=f"pass rate {result['accuracy']:.4f} over {len(result['tasks'])} tasks",
                            reasoning="", context=f"arm={result['arm']}", retrieve_time_ms=0.0, raw_response=result)
