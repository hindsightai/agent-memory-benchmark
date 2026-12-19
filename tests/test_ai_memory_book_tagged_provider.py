"""Synthetic short-note examples. No official benchmark data required."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

AVAILABLE = (importlib.util.find_spec("memory_book") is not None
             and importlib.util.find_spec("memory_bench.memory.ai_memory_book") is not None)
if AVAILABLE:
    from memory_bench.memory.ai_memory_book_tagged import AIMemoryBookTaggedProvider, _predicate
    from memory_bench.models import Document


@unittest.skipUnless(AVAILABLE, "requires AMB with the native AI-Memory-Book provider installed")
class TaggedContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.provider = AIMemoryBookTaggedProvider()
        self.provider.prepare(self.path)
        self.provider.ingest([
            Document("sun", "Solstice (aka Helio) runs the orchard schedule.", "L", tags=["scope:west"]),
            Document("east", "Solstice runs the orchard schedule in another territory.", "L", tags=["scope:east"]),
            Document("old", "Solstice historical schedule for the orchard.", "L", tags=["scope:west"]),
            Document("plan", "Solstice: undecided orchard schedule.", "L", tags=["scope:west"]),
            Document("rain", "Rain_monitor reports to Solstice about the orchard schedule.", "L", tags=["scope:west"]),
            Document("sun", "Solstice has a private orchard schedule.", "R", tags=["scope:east"]),
        ])
        self.filters = {"any": [["scope:west"]], "none": ["state:open_question", "state:historical"],
                        "narrow_any": [{"resolve": "exact", "tags": ["name:solstice"]}]}

    def search(self, filters=None, user="L", limit=10):
        docs, raw = self.provider.retrieve("Solstice orchard schedule", limit, user, filters=filters)
        self.assertEqual([d.id for d in docs], [s["document_id"] for s in raw["selected_source_spans"]])
        self.assertEqual(len(docs), raw["retained_count"])
        self.assertTrue(all(d.user_id == user for d in docs))
        return [d.id for d in docs]

    def test_scope_subject_and_state(self):
        prefix = self.search()
        self.assertEqual(set(prefix), {"sun", "east", "old", "plan", "rain"})
        self.assertEqual(self.search(self.filters), ["sun"])
        self.assertEqual(self.search({"any": [["scope:east"]]}), ["east"])
        self.assertEqual(self.search({"all": ["name:rain monitor"]}), ["rain"])
        self.assertEqual(self.search({"all": ["state:historical"]}), ["old"])
        self.assertEqual(self.search({"all": ["state:open_question"]}), ["plan"])

    def test_alias_and_typo(self):
        self.assertEqual(self.search({"all": ["name:helio"]}), ["sun"])
        self.filters["narrow_any"] = [{"tags": ["name:solstcie"], "resolve": "exact"}]
        self.assertEqual(self.search(self.filters), [])
        self.filters["narrow_any"].append({"tags": ["name:solstcie"], "resolve": "fuzzy"})
        self.assertEqual(self.search(self.filters), ["sun"])

    def test_prefix_and_receipt(self):
        self.assertEqual(self.search(self.filters, limit=1), [i for i in self.search(limit=1) if i == "sun"])
        self.assertEqual(self.search(self.filters, limit=0), [])
        self.search(self.filters)
        last = json.loads((self.path / "ai-memory-book-tagged-retrieval.jsonl").read_text().splitlines()[-1])
        self.assertEqual(last["filters"], self.filters)
        self.assertEqual([d["id"] for d in last["documents"]], ["sun"])
        self.assertEqual(last["provider_raw"]["prefix_count"], 5)

    def test_user_isolation_reload_update_reset(self):
        self.provider.prepare(self.path, reset=False)
        self.assertEqual(self.search(self.filters, user="R"), [])
        self.assertEqual(self.search(self.filters), ["sun"])
        self.provider.ingest([Document("sun", "Solstice orchard schedule", "L", tags=["scope:east"])])
        self.assertEqual(self.search(self.filters), [])
        self.provider.prepare(self.path, reset=True)
        self.assertEqual(self.search(), [])

    def test_invalid_filter_fails_closed(self):
        for error in ({"include": ["a"]}, {"any": ["x"]}, {"narrow_any": [{"resolve":"invalid"}]}):
            with self.assertRaises(ValueError):
                self.search(error)
        self.assertFalse(_predicate({"narrow_any": [{"resolve":"fuzzy", "tags":["scope:easst"]}]})({"scope:east"}))
        self.assertFalse(_predicate({"any":[["x","y"],["p","q"]]})({"x"}))
        self.assertTrue(_predicate({"any":[["x","y"],["p","q"]]})({"x","p"}))
