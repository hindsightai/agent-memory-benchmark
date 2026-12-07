"""DolphinBench — does an assistant act on what it remembers? (mem0ai/dolphinbench, Apache-2.0)

A persona's long chat history (3,400+ messages over three years) is loaded into memory; then
each test is one fresh request that can only be done right with a remembered fact ("order
the usual latte"), done through simulated apps (email, CRM, calendar, Discord...). The test
is graded on the app calls the agent made: exact checks, plus an LLM judge for checks a
paraphrase should pass.

- split = the persona (morgan, alex, riley), 200 tests each
- query = one test; nothing is ingested by the runner: memory is loaded beforehand by
          `dolphinbench/harness/run.py load` (see dolphinbench/README.md)

The `dolphinbench` mode runs each test through `dolphinbench/harness/run.py test`.
"""
from importlib import util
from pathlib import Path

import yaml

from ..models import Document, Query
from .base import Dataset, Metric

PERSONAS = ["morgan", "alex", "riley"]
_HARNESS = Path(__file__).resolve().parents[3] / "dolphinbench" / "harness" / "run.py"


def _tests_dir(persona: str) -> Path:
    """The persona's tests, from the fork checkout the harness keeps at the pinned commit."""
    spec = util.spec_from_file_location("dolphinbench_harness", _HARNESS)
    harness = util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    harness.pinned_checkout(harness.CHECKOUT, harness.UPSTREAM_REPO, harness.UPSTREAM_SHA)
    return harness.CHECKOUT / "tests" / persona


class DolphinBenchDataset(Dataset):
    name = "dolphinbench"
    display_name = "DolphinBench"
    description = "DolphinBench: does an assistant act on what it remembers? Graded on the app calls it makes."
    splits = PERSONAS
    task_type = "dolphinbench"
    metrics = (Metric("accuracy", "Passed"),)
    mode = "dolphinbench"
    section = "interaction"
    published = True
    links = [
        {"label": "Code", "url": "https://github.com/mem0ai/dolphinbench"},
        {"label": "Leaderboard", "url": "https://github.com/mem0ai/dolphinbench/tree/main/results"},
    ]

    def load_queries(self, split: str, category: str | None = None, limit: int | None = None) -> list[Query]:
        queries = []
        for path in sorted(_tests_dir(split).glob("[0-9][0-9][0-9].yaml")):
            test = yaml.safe_load(path.read_text())
            queries.append(Query(
                id=f"{split}-{path.stem}",
                query=test["test"],
                gold_ids=[],
                gold_answers=[],
                meta={"persona": split, "test_id": path.stem, "date": str(test["narrative_anchor_date"])},
            ))
        return queries[:limit] if limit else queries

    def load_documents(self, split: str, category: str | None = None, limit: int | None = None,
                       ids: set[str] | None = None, user_ids: set[str] | None = None) -> list[Document]:
        return []  # loaded beforehand by `dolphinbench/harness/run.py load`

    def supports_oracle(self) -> bool:
        return False
