"""triagebench — a background agent triages one long, ordered stream of support tickets.

A cheap model (the `triage` mode runs it in Hermes) sees the tickets of a managed-Nextcloud help desk
one at a time and answers each with four checkable fields: category, priority, team, duplicate_of.
The handbook it works from is in its system prompt; everything else that decides a ticket was said
earlier in the stream and only memory can carry it:

- ``customer_rule`` — a rule for one customer (Enterprise tier, a team override), announced or only
  learned from an earlier resolution;
- ``recurring``     — a hidden root cause whose text points at the wrong team;
- ``duplicate``     — the same customer reported the same problem in the last 7 days;
- ``rule_change``   — a rule that changes partway (a reorg, a tier change);
- ``handbook``      — the control: the handbook alone answers it.

Three kinds of event: tickets, announcements from the support lead, and — after every ticket — its
resolution (the right answer and why), so every set-up sees the same stream.

The streams are written by hand and live in the ``hindsight-datasets`` submodule at
``datasets/triagebench/`` (``git submodule update --init datasets``).

- split    = the stream (``smoke``: 100 tickets over 10 days; ``stream``: 1000 tickets over 20 weeks;
             ``stream-100``, ``stream-500``, ``stream-1000``: its first N tickets, so each size contains the
             smaller ones and the three draw one curve)
- query    = one rollout of the whole stream (TRIAGE_RUNS per split, default 1); its score is the
             share of tickets with all four fields right. ``TRIAGE_TICKETS`` stops after N tickets.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from collections import Counter
from functools import cache
from pathlib import Path

from ..models import Document, Query
from .base import Dataset, Metric

ROOT = Path(__file__).resolve().parents[3] / "datasets" / "triagebench"
SIZES = (100, 500, 1000)  # the stream's sizes: each is the start of the next, so they draw one curve
SPLITS = ("smoke", *(f"{s}{x}" for s in ("stream", "hidden") for x in ("", *(f"-{n}" for n in SIZES))))
FIELDS = ("category", "priority", "team", "duplicate_of")
KINDS = ("handbook", "customer_rule", "recurring", "duplicate", "rule_change", "policy", "hidden")
CATEGORIES = {"outage", "bug", "performance", "data-loss", "access", "how-to", "billing", "feature-request"}
PRIORITIES = {"P1", "P2", "P3", "P4"}
TEAMS = {"Files & Sync", "Sharing", "Collaboration", "Identity", "Infrastructure", "Billing", "Clients", "Partner desk"}
DUP_WINDOW_DAYS = 7


def when(e: dict) -> datetime:
    """An event's date and time (each event has `date` YYYY-MM-DD and `time` HH:MM, Europe/Berlin)."""
    return datetime.fromisoformat(f"{e['date']}T{e['time']}")


def handbook() -> str:
    return (ROOT / "handbook.md").read_text()


@cache
def stream(split: str) -> list[dict]:
    if split.startswith(("stream-", "hidden-")):  # the first N tickets, with the announcements before them
        base, n = split.split("-")
        n, events, out = int(n), stream(base), []
        for e in events:
            if sum(x["type"] == "ticket" for x in out) == n:
                break
            out.append(e)
        return out
    path = ROOT / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `git submodule update --init datasets`")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(events: list[dict]) -> list[str]:
    """The rules a hand-written stream must keep; returns every break found (empty = valid)."""
    errors, seen = [], {}
    last = datetime.min
    for e in events:
        if e["id"] in seen:
            errors.append(f"{e['id']}: id used twice")
        if when(e) < last:
            errors.append(f"{e['id']}: out of order")
        last = when(e)
        seen[e["id"]] = e
        if e["type"] == "announcement":
            continue
        g = e["gold"]
        if g["category"] not in CATEGORIES or g["priority"] not in PRIORITIES or g["team"] not in TEAMS:
            errors.append(f"{e['id']}: label outside the handbook: {g}")
        if e["kind"] not in KINDS:
            errors.append(f"{e['id']}: unknown kind {e['kind']}")
        dup = g["duplicate_of"]
        if (dup is None) == (e["kind"] == "duplicate"):
            errors.append(f"{e['id']}: kind and duplicate_of disagree")
        if dup is None:
            continue
        orig = seen.get(dup)
        if orig is None or orig["type"] != "ticket":
            errors.append(f"{e['id']}: duplicate_of {dup} is not an earlier ticket")
            continue
        if orig["gold"]["duplicate_of"] is not None:
            errors.append(f"{e['id']}: points at {dup}, itself a duplicate (use the first ticket)")
        if orig["customer"] != e["customer"]:
            errors.append(f"{e['id']}: duplicate of another customer's ticket")
        if (date.fromisoformat(e["date"]) - date.fromisoformat(orig["date"])).days > DUP_WINDOW_DAYS:
            errors.append(f"{e['id']}: duplicate of a ticket older than {DUP_WINDOW_DAYS} days")
        if any(orig["gold"][f] != g[f] for f in ("category", "priority", "team")):
            errors.append(f"{e['id']}: labels differ from its original {dup}")
    return errors


def parse_answer(text: str) -> dict | None:
    """The last JSON object in the agent's reply, or None."""
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.DOTALL))):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and "team" in obj:
            return obj
    return None


def _norm(v) -> str | None:
    if v is None or str(v).strip().lower() in ("", "null", "none"):
        return None
    return str(v).strip().lower()


def grade(ticket: dict, answer: dict | None, events: list[dict]) -> dict[str, bool]:
    """Exact match per field. A duplicate answer also counts if it names any earlier ticket of the
    same duplicate cluster (the original, or another duplicate of it)."""
    if answer is None:
        return dict.fromkeys(FIELDS, False)
    g = ticket["gold"]
    out = {f: _norm(answer.get(f)) == _norm(g[f]) for f in ("category", "priority", "team")}
    want = g["duplicate_of"]
    got = _norm(answer.get("duplicate_of"))
    if want is None:
        out["duplicate_of"] = got is None
    else:
        cluster = {want.lower()} | {e["id"].lower() for e in events
                                    if e["type"] == "ticket" and e["gold"]["duplicate_of"] == want
                                    and when(e) < when(ticket)}
        out["duplicate_of"] = got in cluster
    return out


def resolution(ticket: dict) -> str:
    """The note every set-up receives after a ticket: the right answer and why."""
    g = ticket["gold"]
    dup = f"duplicate of {g['duplicate_of']}" if g["duplicate_of"] else "not a duplicate"
    return (f"Resolution of {ticket['id']} from the support lead: category {g['category']}, priority "
            f"{g['priority']}, team {g['team']}, {dup}. Why: {ticket['why']}")


class TriageBenchDataset(Dataset):
    name = "triagebench"
    display_name = "TriageBench"
    description = ("A background agent triages an ordered stream of support tickets; customer rules, recurring "
                   "issues, duplicates and rule changes are only in the stream's past.")
    splits = list(SPLITS)
    task_type = "triage"
    metrics = (Metric("accuracy", "Tickets right"),)
    mode = "triage"
    section = "background"
    published = True

    def categories(self, split: str) -> list[str]:
        return ["stream"]

    def load_queries(self, split: str, category: str | None = None, limit: int | None = None) -> list[Query]:
        runs = int(os.environ.get("TRIAGE_RUNS", "1"))
        queries = [Query(id=f"{split}-run{i}", query=f"triagebench {split}, rollout {i}", gold_ids=[], gold_answers=[],
                         meta={"split": split, "run_index": i, "category": "stream"})
                   for i in range(runs)]
        return queries[:limit] if limit else queries

    def load_documents(self, split: str, category: str | None = None, limit: int | None = None,
                       ids: set[str] | None = None, user_ids: set[str] | None = None) -> list[Document]:
        return []  # memory is written during the stream, not ingested before it

    def supports_oracle(self) -> bool:
        return False

    def summary_metrics(self, results: list) -> dict:
        rows = [t for r in results for t in (r.meta.get("trg_tickets") or [])]
        if not rows:
            return {}
        out = {"tickets": len(rows), "accuracy": round(sum(t["correct"] for t in rows) / len(rows), 3)}
        for f in FIELDS:
            out[f"acc_{f}"] = round(sum(t["fields"][f] for t in rows) / len(rows), 3)
        for k in KINDS:
            ks = [t for t in rows if t["kind"] == k]
            if ks:
                out[f"acc_{k}"] = round(sum(t["correct"] for t in ks) / len(ks), 3)
        return out

    def dataset_stats(self, console) -> None:
        for split in SPLITS:
            ev = stream(split)
            tickets = [e for e in ev if e["type"] == "ticket"]
            console.print(f"[bold]triagebench/{split}[/bold]: {len(tickets)} tickets, "
                          f"{len(ev) - len(tickets)} announcements, {ev[0]['date']} to {ev[-1]['date']}")
            for k, n in Counter(t["kind"] for t in tickets).most_common():
                console.print(f"  {k}: {n}")
