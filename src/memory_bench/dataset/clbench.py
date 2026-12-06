"""CL-Bench (Continual Learning Bench) — does an agent get better at a task by remembering it?

Unlike the QA datasets there is nothing to ingest up front and no gold answer: memory is
built ONLINE, while the agent works through a sequence of task instances (database
questions, for `database_exploration`), each answered and then told the correct answer.
So one AMB "query" is one whole CL-Bench rollout, and its score is the rollout's mean
per-instance reward, CL-Bench's own number (`task_type = "clbench"`).

- split    = the CL-Bench task (`database_exploration`)
- category = the schedule: `multi_group_30` (30 questions, our reading of Anthropic's
             "components of agent memory" runs) or `default` (20 questions, a database
             migration, 20 more — the CL-Bench paper's schedule)
- query    = one rollout; its index fixes the question order, so every arm answers the
             same questions in the same order at the same index (CLB_RUNS per schedule)

The `clbench` mode runs it through `clbench/harness/run.py`; the memory provider picks the arm.
"""
import os
import statistics

from .base import Dataset, Metric
from ..models import Document, Query

SCHEDULES = {
    "database_exploration": {
        "multi_group_30": "30 questions on the original database (Anthropic article setup)",
        "multi_group_15": "the first 15 questions of multi_group_30 (a cheaper subset)",
        "default": "20 questions, a schema migration, 20 more (CL-Bench paper setup)",
    },
}


class CLBenchDataset(Dataset):
    name = "clbench"
    display_name = "CL-Bench"
    description = "Continual Learning Bench: does memory make an agent better at a task over a run of instances?"
    splits = list(SCHEDULES)
    task_type = "clbench"
    metrics = (Metric("accuracy", "Mean reward", unit="ratio"),)
    mode = "clbench"
    section = "deep-work"
    published = False
    links = [
        {"label": "Paper", "url": "https://arxiv.org/abs/2606.05661"},
        {"label": "Code", "url": "https://github.com/pgasawa/continual-learning-bench"},
    ]

    def categories(self, split: str) -> list[str]:
        return list(SCHEDULES[split])

    def load_queries(self, split: str, category: str | None = None, limit: int | None = None) -> list[Query]:
        runs = int(os.environ.get("CLB_RUNS", "3"))
        queries = [
            Query(
                id=f"{schedule}-run{i}",
                query=f"CL-Bench {split} / {schedule}, rollout {i}",
                gold_ids=[],
                gold_answers=[],
                meta={"task": split, "schedule": schedule, "run_index": i, "category": schedule},
            )
            # a named category may also be one of the extra schedules (e.g. `smoke_3`, a check only)
            for schedule in ([category] if category else SCHEDULES[split])
            for i in range(runs)
        ]
        return queries[:limit] if limit else queries

    def load_documents(self, split: str, category: str | None = None, limit: int | None = None,
                       ids: set[str] | None = None, user_ids: set[str] | None = None) -> list[Document]:
        return []  # memory is built during the rollout, not ingested before it

    def supports_oracle(self) -> bool:
        return False

    def summary_metrics(self, results: list) -> dict:
        """Next to the score (mean reward): how often the answer was right, and how many
        exploratory queries a right answer took — the two things the reward mixes."""
        rows = [r.meta for r in results if r.meta.get("clb_accuracy") is not None]
        if not rows:
            return {}
        qpc = [m["clb_queries_per_correct"] for m in rows if m.get("clb_queries_per_correct") is not None]
        return {
            "clb_accuracy": round(statistics.mean(m["clb_accuracy"] for m in rows), 4),
            "clb_queries_per_correct": round(statistics.mean(qpc), 2) if qpc else None,
        }

    def summarize_run(self, results: list, console) -> None:
        for r in sorted(results, key=lambda r: r.query_id):
            stages = " ".join(f"stage{i + 1}={s['score']:.3f}" for i, s in enumerate(r.meta.get("clb_stages") or []))
            console.print(f"  {r.query_id}: score={r.score:.3f} accuracy={r.meta.get('clb_accuracy')} "
                          f"queries/correct={r.meta.get('clb_queries_per_correct')} {stages}")
