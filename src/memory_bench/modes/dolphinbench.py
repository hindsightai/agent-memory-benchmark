"""DolphinBench response mode: run one DolphinBench test through `dolphinbench/harness/run.py`.

The agent is Hermes with the Hindsight plugin, as a user installs it, reading the bank that
`run.py load` filled (DOLPHINBENCH_BANK). The memory provider is not called: it only names the arm.

Env: DOLPHINBENCH_BANK (the loaded bank), HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY,
DOLPHINBENCH_MODEL (agent, default gpt-5.6-luna, the model of the published runs).
"""
import asyncio
import json
import os
import subprocess
import tempfile
from pathlib import Path

from ..memory.base import MemoryProvider
from ..models import AnswerResult
from .base import ResponseMode

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RUN_PY = _REPO_ROOT / "dolphinbench" / "harness" / "run.py"


class DolphinBenchMode(ResponseMode):
    name = "dolphinbench"
    description = "Run one DolphinBench test: Hermes acts through simulated apps, reading memory through its plugin."

    @property
    def llm_id(self) -> str | None:
        return f"hermes:{os.environ.get('DOLPHINBENCH_MODEL', 'gpt-5.6-luna')}:high"

    def answer(self, query: str, memory: MemoryProvider, task_type: str = "dolphinbench", user_id: str | None = None) -> AnswerResult:
        raise NotImplementedError("dolphinbench needs the query meta (persona, test id); the runner calls async_answer")

    def answer_from_context(self, query: str, context: str, task_type: str = "dolphinbench") -> AnswerResult:
        raise NotImplementedError("dolphinbench runs the agent; --skip-retrieval is not supported")

    async def async_answer(self, query: str, memory: MemoryProvider, task_type: str = "dolphinbench",
                           user_id: str | None = None, meta: dict | None = None) -> AnswerResult:
        meta = meta or {}
        if memory.name != "hermes-hindsight":
            raise ValueError("dolphinbench runs the Hermes + Hindsight plugin arm: use --memory hermes-hindsight")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = Path(f.name)
        cmd = ["uv", "run", "python", str(_RUN_PY), "test", "--persona", meta["persona"],
               "--test-id", meta["test_id"], "--bank", os.environ["DOLPHINBENCH_BANK"], "--out", str(out)]
        proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, cwd=str(_REPO_ROOT))
        if proc.returncode != 0 or not out.stat().st_size:
            # a crashed test has no verdict; failing loudly keeps it from reading as a fail
            raise RuntimeError(f"DolphinBench test failed to run: {(proc.stderr or proc.stdout)[-1500:]}")
        result = json.loads(out.read_text())
        out.unlink()
        if result.get("error"):
            raise RuntimeError(f"DolphinBench test {meta['test_id']} crashed: {result['error']}")
        return AnswerResult(
            answer=result.get("answer", ""),
            reasoning=json.dumps({"tools_called": result.get("tools_called")}),
            context="arm=hermes-hindsight",
            retrieve_time_ms=0.0,
            raw_response=result,
        )
