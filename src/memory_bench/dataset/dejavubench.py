"""DejaVuBench (arXiv:2612.10884): does an agent get better over one long stream of tasks?

The paper's cross-task setting runs a solver over a fixed sequence of tasks and lets each memory
system carry what it learned from one task to the next. Of its three cross-task suites only DABStep
is public (PolicyDesk and APIArch are not released yet), so that is the one here:

- ``dabstep``: the 447 DABStep tasks the paper uses — the 450 of the Harbor adapter
  (harbor-framework/adapters, src/dabstep) minus dabstep-2521, -2522 and -2566, whose expected
  answers are empty. Questions and guidelines come from adyen/DABstep, the expected answers from the
  adapter's generated tasks (AdithyaSK/dabstep-harbor, ``<id>/tests/test.sh``), since the dataset
  itself hides them. Order: the order of adyen/DABstep ``all.jsonl``.

A query is one rollout of the whole stream (one seed); ``DEJAVU_SEEDS`` (default ``42``,
comma-separated: the paper uses 42,43,44) adds more. Each seed's memory is scoped by its user id
(``s42``), and its score is the pass rate: tasks whose answer the DABStep scorer accepts.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from ..models import Document, Query
from .base import Dataset, Metric

CACHE = Path(os.path.expanduser(os.environ.get("DEJAVU_CACHE", "~/.cache/amb/dabstep")))
ADYEN = "https://huggingface.co/datasets/adyen/DABstep/resolve/main/data"
HARBOR = "https://huggingface.co/datasets/AdithyaSK/dabstep-harbor/resolve/main"
CONTEXT_FILES = ("payments.csv", "fees.json", "manual.md", "merchant_data.json", "merchant_category_codes.csv",
                 "payments-readme.md", "acquirer_countries.csv")
EXCLUDED = {"2521", "2522", "2566"}  # empty expected answers; excluded by the paper
# The Harbor adapter's instruction.md, verbatim.
INSTRUCTION = """You are an expert data analyst and you will answer factoid questions by referencing files in the data directory: `/app/data/`
Don't forget to reference any documentation in the data dir before answering a question.

Here is the question you need to answer: {question}

Here are the guidelines you MUST follow when answering the question above: {guidelines}

Before answering the question, reference any documentation in the data dir and leverage its information in your reasoning / planning.

When you have computed the final answer, write ONLY the final answer to `/app/answer.txt` (e.g. if the answer is 42, the file should contain just `42`).
"""


def _get(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as r:
            data = r.read()
        dest.with_suffix(dest.suffix + ".part").write_bytes(data)
        dest.with_suffix(dest.suffix + ".part").rename(dest)
    return dest


def context_dir() -> Path:
    """The seven shared data files, as /app/data holds them in every task."""
    for f in CONTEXT_FILES:
        _get(f"{ADYEN}/context/{f}", CACHE / "context" / f)
    return CACHE / "context"


def _answer(tid: str) -> str:
    text = _get(f"{HARBOR}/{tid}/tests/test.sh", CACHE / "harbor-tests" / f"{tid}.sh").read_text()
    m = re.search(r"<<'ANSWER_EOF'\n(.*?)\nANSWER_EOF", text, re.DOTALL)
    if not m:
        raise ValueError(f"no expected answer in harbor test.sh of task {tid}")
    return m.group(1)


@cache
def tasks() -> list[dict]:
    """The 447 tasks, in stream order: task_id, question, guidelines, level, answer, instruction."""
    rows = [json.loads(line) for line in _get(f"{ADYEN}/tasks/all.jsonl", CACHE / "tasks" / "all.jsonl")
            .read_text().splitlines() if line.strip()]
    rows = [r for r in rows if str(r["task_id"]) not in EXCLUDED]
    with ThreadPoolExecutor(16) as pool:
        answers = list(pool.map(lambda r: _answer(str(r["task_id"])), rows))
    return [{"task_id": str(r["task_id"]), "question": r["question"], "guidelines": r["guidelines"],
             "level": r["level"], "answer": a,
             "instruction": INSTRUCTION.format(question=r["question"], guidelines=r["guidelines"])}
            for r, a in zip(rows, answers)]


class DejaVuBenchDataset(Dataset):
    name = "dejavubench"
    display_name = "DejaVuBench"
    description = ("An agent solves one long, fixed sequence of DABStep data-analysis tasks over the same data "
                   "files; memory carries what it learned from task to task (arXiv:2612.10884).")
    splits = ["dabstep"]
    task_type = "dejavu"
    metrics = (Metric("accuracy", "Pass rate"),)
    mode = "dejavu"
    section = "deep-work"
    links = [{"label": "Paper", "url": "https://arxiv.org/abs/2612.10884"},
             {"label": "DABStep", "url": "https://huggingface.co/datasets/adyen/DABstep"}]

    def categories(self, split: str) -> list[str]:
        return ["stream"]

    def load_queries(self, split: str, category: str | None = None, limit: int | None = None) -> list[Query]:
        seeds = [s.strip() for s in os.environ.get("DEJAVU_SEEDS", "42").split(",") if s.strip()]
        queries = [Query(id=f"{split}-s{s}", query=f"dejavubench {split}, seed {s}", gold_ids=[], gold_answers=[],
                         user_id=f"s{s}", meta={"split": split, "seed": int(s), "category": "stream"})
                   for s in seeds]
        return queries[:limit] if limit else queries

    def load_documents(self, split: str, category: str | None = None, limit: int | None = None,
                       ids: set[str] | None = None, user_ids: set[str] | None = None) -> list[Document]:
        return []  # memory is written during the stream, not ingested before it

    def supports_oracle(self) -> bool:
        return False

    def summary_metrics(self, results: list) -> dict:
        rows = [t for r in results for t in (r.meta.get("djv_tasks") or [])]
        if not rows:
            return {}
        out = {"tasks": len(rows), "accuracy": round(sum(t["reward"] for t in rows) / len(rows), 4)}
        for level in ("easy", "hard"):
            lv = [t for t in rows if t["level"] == level]
            if lv:
                out[f"acc_{level}"] = round(sum(t["reward"] for t in lv) / len(lv), 4)
        out["avg_turns"] = round(sum(t["turns"] for t in rows) / len(rows), 2)
        out["avg_input_k_tokens"] = round(sum(t["input_tokens"] for t in rows) / len(rows) / 1000, 1)
        out["avg_output_k_tokens"] = round(sum(t["output_tokens"] for t in rows) / len(rows) / 1000, 1)
        return out
