"""dejavubench: the stream carries memory from task to task in order, and resumes where it stopped."""
import asyncio
import json

from memory_bench.dataset.dejavu.dabstep_scorer import question_scorer
from memory_bench.memory.base import MemoryProvider
from memory_bench.memory.hindsight import HindsightHTTPMemoryProvider
from memory_bench.models import Document
from memory_bench.modes import dejavu

TASKS = [{"task_id": str(i), "level": "easy", "answer": "1", "instruction": f"task {i}"} for i in range(3)]


class Recorder(MemoryProvider):
    name = "recorder"
    description = kind = ""

    def __init__(self):
        self.log = []

    def ingest(self, documents):
        raise NotImplementedError

    async def async_ingest(self, documents):
        self.log.append(("ingest", documents[0].id.rsplit("-", 1)[1], documents[0].user_id))

    def retrieve(self, query, k=10, user_id=None, query_timestamp=None):
        raise NotImplementedError

    async def async_retrieve(self, query, k=10, user_id=None, query_timestamp=None, filters=None):
        self.log.append(("retrieve", query, user_id))
        return [Document(id="m", content=f"note before {query}")], None


def _stub(monkeypatch, tmp_path):
    seen = []

    async def solve(llm, task, notes, max_turns, timeout_s):
        seen.append((task["task_id"], notes))
        return {"task_id": task["task_id"], "level": "easy", "answer": "1", "reward": 1.0, "turns": 1,
                "input_tokens": 0, "output_tokens": 0, "transcript": "t"}

    monkeypatch.setattr(dejavu.djv, "tasks", lambda: TASKS)
    monkeypatch.setattr(dejavu, "solve", solve)
    monkeypatch.setattr(dejavu, "ensure_image", lambda: None)
    monkeypatch.setattr(dejavu, "_oauth_token", lambda refresh=False: "x")
    monkeypatch.setenv("DEJAVU_OUT", str(tmp_path))
    monkeypatch.setenv("DEJAVU_RUN", "r")
    return seen


def test_memory_arm_reads_before_and_stores_after_each_task_in_order(monkeypatch, tmp_path):
    seen = _stub(monkeypatch, tmp_path)
    mem = Recorder()
    result = asyncio.run(dejavu.run_stream(mem, 42, "s42", "dabstep"))
    assert [e[:2] for e in mem.log] == [("retrieve", "task 0"), ("ingest", "0"), ("retrieve", "task 1"),
                                       ("ingest", "1"), ("retrieve", "task 2"), ("ingest", "2")]
    assert {e[2] for e in mem.log} == {"s42"}
    assert seen[1] == ("1", "- note before task 1")
    assert result["accuracy"] == 1.0 and result["arm"] == "recorder"


def test_resume_skips_tasks_already_done(monkeypatch, tmp_path):
    seen = _stub(monkeypatch, tmp_path)
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "tasks.jsonl").write_text(json.dumps(
        {"task_id": "0", "level": "easy", "reward": 0.0, "turns": 1, "input_tokens": 0, "output_tokens": 0}) + "\n")
    result = asyncio.run(dejavu.run_stream(Recorder(), 42, "s42", "dabstep"))
    assert [s[0] for s in seen] == ["1", "2"]
    assert len(result["tasks"]) == 3 and result["accuracy"] == 2 / 3


def test_hindsight_resets_its_bank_once_per_run(monkeypatch):
    p = HindsightHTTPMemoryProvider()
    created = []

    async def acreate(client, bank_id):
        created.append(bank_id)

    async def await_ingest(client, bank_id):
        pass

    class Client:
        async def aretain_batch(self, **kw):
            return type("R", (), {"var_async": False})()

    monkeypatch.setattr(p, "_acreate_bank", acreate)
    monkeypatch.setattr(p, "_await_bank_ingest", await_ingest)
    monkeypatch.setattr(p, "_get_async_client", lambda: Client())
    for i in range(3):
        asyncio.run(p.async_ingest([Document(id=str(i), content="c", user_id="s42")]))
    assert created == ["bench"]


def test_dabstep_scorer():
    assert question_scorer("36, 51, 65", "65,36,51")
    assert not question_scorer("36, 51", "36,51,65")
    assert question_scorer("12.910", "12.91")
    assert not question_scorer("9.48", "12.91")
