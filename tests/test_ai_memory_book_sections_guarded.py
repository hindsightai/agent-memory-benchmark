"""Nine mandatory native-provider contracts for the frozen guarded adapter.

Ported from AI-Memory-Book fee80a8d's official-validation provider contracts.
The synthetic golden fixture was generated with the original frozen report
allocator and occurrence guard. Tests import only the installed packages;
they neither load benchmark data nor depend on the source report checkout.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from memory_bench.memory import REGISTRY
from memory_bench.memory import ai_memory_book_sections_guard_core as core
from memory_bench.memory import ai_memory_book_sections_v2 as previous
from memory_bench.memory.ai_memory_book import _memory_book_class
from memory_bench.memory.ai_memory_book_sections_guarded import (
    ADAPTER_VERSION,
    AIMemoryBookSectionsGuardedProvider,
)
from memory_bench.models import Document
from memory_book._text_backend import BACKEND_NAME
from memory_book.token_budget import TokenCounter


LONG_TEXT = "Juniper Archive\n" + "\n\n".join(
    f"Section {i}.1 Audit records. Clause {i} requires retaining accounts and permits inspection. "
    + "Ordinary operations continue under the agreement. " * 40
    for i in range(1, 36)
)
UNICODE_TEXT = "Cedar 🌼 水 register. Auditing records remain until spring at 12.5%. " * 100
FIXTURE_PATH = Path(__file__).with_name("fixtures") / "ai_memory_book_sections_guarded.json"


def _digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class GuardedProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if BACKEND_NAME != "native":
            raise AssertionError("Guarded-provider contracts require the real native backend")
        cls.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        cls.counter = TokenCounter("cl100k_base")

    def provider(self, documents):
        temporary = tempfile.TemporaryDirectory(prefix="amb-guarded-contracts-")
        self.addCleanup(temporary.cleanup)
        instance = AIMemoryBookSectionsGuardedProvider()
        instance.prepare(Path(temporary.name))
        instance.ingest(documents)
        self.assertTrue(instance._path.is_file())
        self.assertTrue(instance._directory.is_file())
        return instance

    def expected_window(self, text, question, k, budget):
        key = _digest([text, question, k, budget])
        self.assertIn(key, self.fixture["windows"], "Synthetic case has no frozen reference")
        return self.fixture["windows"][key]

    def assert_frozen_result(self, spans, receipt, text, question, k, budget):
        expected = self.expected_window(text, question, k, budget)
        self.assertEqual([list(span) for span in spans], expected["spans"])
        self.assertEqual(_digest(receipt), expected["receipt_sha256"])

    def verify(self, instance, documents, query, *, user=None, k=5, budget=4096):
        hits, raw = instance.retrieve(query, user_id=user, k=k, filters={"max_tokens": budget})
        self.assertEqual(raw["adapter_version"], ADAPTER_VERSION)
        self.assertEqual(ADAPTER_VERSION, "session-sections-guarded-v1")
        self.assertEqual(raw["guard_policy"], core.POLICY)
        self.assertEqual(core.POLICY, "guard-frontload-150")
        self.assertEqual(len(hits), len(raw["selected_source_spans"]))
        self.assertLessEqual(len(hits), k)
        self.assertLessEqual(self.counter.count("\n\n".join(hit.content for hit in hits)), budget)
        origins = {(doc.user_id, doc.id): doc.content for doc in documents}
        selected = []
        for hit, record in zip(hits, raw["selected_source_spans"], strict=True):
            self.assertEqual(hit.user_id, user)
            self.assertEqual(hit.source_ids, [hit.id])
            self.assertEqual(record["document_id"], hit.id)
            (left, right), = record["spans"]
            text = origins[user, hit.id]
            self.assertTrue(0 <= left < right <= len(text))
            self.assertEqual(hit.content, text[left:right])
            self.assertFalse(any(left < b and a < right for a, b in selected))
            selected.append((left, right))
        if hits:
            text = origins[user, hits[0].id]
            self.assert_frozen_result(selected, raw["guard"], text, raw["passage_query"], k, budget)
            with _memory_book_class()(instance._path) as book:
                stored = book.get_session(raw["project"], raw["session"])["messages"][0]["content"]
            self.assertEqual(stored, text)
        log_path = instance._path.parent / "ai-memory-book-retrieval.jsonl"
        record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(record["documents"], [hit.__dict__ for hit in hits])
        self.assertEqual(record["provider_raw"], raw)
        return hits, raw

    def test_portable_core_exact_frozen_spans_and_receipts(self):
        cases = [
            (LONG_TEXT, "Which audit records are retained?", 5, 4096),
            (LONG_TEXT, "ordinary operations", 5, 320),
            (LONG_TEXT, "unknownword", 3, 250),
            (LONG_TEXT, "records", 0, 4096),
            (LONG_TEXT, "records", 5, 0),
            (UNICODE_TEXT, "audit 12.5%", 5, 1),
            (UNICODE_TEXT, "audit 12.5%", 5, 31),
            (UNICODE_TEXT, "audit 12.5%", 5, 4096),
            ("Short records policy.", "record", 5, 4096),
        ]
        for text, question, k, budget in cases:
            with self.subTest(question=question, k=k, budget=budget):
                index = previous._index(text, self.counter)
                spans, receipt = core.windows(text, index, question, k, budget, self.counter)
                self.assert_frozen_result(spans, receipt, text, question, k, budget)
        guard_cases = [
            ("alpha filler alpha", "alpha", [(0, 5), (13, 18)], [(0, 5)]),
            ("alpha filler alpha", "alpha", [(0, 5), (13, 18)], [(0, 18)]),
            ("12.5% and 12.5%", "12.5%", [(0, 15)], [(0, 5), (10, 14)]),
            ("retaining source", "ret", [(0, 3)], [(0, 4)]),
            ("retaining source", "retain", [(0, 9)], [(0, 6)]),
            ("records available", "absentword", [(0, 7)], [(0, 17)]),
        ]
        for text, question, baseline, adaptive in guard_cases:
            with self.subTest(text=text, question=question, adaptive=adaptive):
                spans, receipt = core.choose(text, question, baseline, adaptive)
                expected = self.fixture["guards"][_digest([text, question, baseline, adaptive])]
                self.assertEqual([list(span) for span in spans], expected["spans"])
                self.assertEqual(_digest(receipt), expected["receipt_sha256"])

    def test_portable_core_has_no_ids_categories_filenames_gold_policy_switch_or_query_history_inputs(self):
        self.assertEqual(tuple(inspect.signature(core.windows).parameters),
                         ("text", "index", "question", "k", "budget", "counter"))
        self.assertEqual(tuple(inspect.signature(core.choose).parameters),
                         ("text", "question", "baseline_spans", "adaptive_spans"))
        self.assertIs(REGISTRY["ai-memory-book-sections-guarded"], AIMemoryBookSectionsGuardedProvider)
        self.assertIs(REGISTRY["ai-memory-book-sections-v2"], previous.AIMemoryBookSectionsV2Provider)

    def test_real_native_persistence_exact_original_source_slices_five_results_and_joined4096_budget(self):
        document = Document("external-source-id", LONG_TEXT, filename="external-source-id.txt")
        hits, _ = self.verify(self.provider([document]), [document],
                              "Juniper Archive; Which audit records are retained?")
        self.assertEqual(len(hits), 5)

    def test_append_only_provider_log_preserves_returned_documents_and_complete_guard_receipt(self):
        document = Document("external-source-id", LONG_TEXT, filename="external-source-id.txt")
        instance = self.provider([document])
        self.verify(instance, [document], "Juniper Archive; Which audit records are retained?")
        path = instance._path.parent / "ai-memory-book-retrieval.jsonl"
        first = path.read_bytes()
        self.verify(instance, [document], "Juniper Archive; ordinary operations", budget=320)
        updated = path.read_bytes()
        self.assertTrue(updated.startswith(first))
        self.assertEqual(len(updated.splitlines()), len(first.splitlines()) + 1)

    def test_real_native_cross_scope_and_external_id_routing_isolation(self):
        documents = [
            Document("same-external-id", "Willow Ledger\nRecords remain for seven weeks in blue storage.", user_id="blue"),
            Document("same-external-id", "Willow Ledger\nRecords remain for one week in amber storage.", user_id="amber"),
        ]
        instance = self.provider(documents)
        for user, phrase, forbidden in (("blue", "seven weeks", "one week"),
                                        ("amber", "one week", "seven weeks")):
            hits, _ = self.verify(instance, documents, "Willow Ledger; records", user=user)
            self.assertTrue(hits)
            self.assertIn(phrase, hits[0].content)
            self.assertNotIn(forbidden, hits[0].content)
        self.assertEqual(self.verify(instance, documents, "Willow Ledger; records", user="missing")[0], [])
        self.assertEqual(self.verify(instance, documents, "same-external-id; records", user="blue")[0], [])

    def test_external_id_filename_context_and_category_metadata_do_not_change_selection(self):
        document = Document("external-source-id", LONG_TEXT, filename="external-source-id.txt")
        first_hits, first_raw = self.verify(self.provider([document]), [document],
                                           "Juniper Archive; Which audit records are retained?")
        renamed = replace(document, id="another-opaque-id", filename="misleading-filename",
                          context="unrelated context", tags=["unrelated-category"])
        instance = self.provider([renamed])
        hits, raw = self.verify(instance, [renamed], "Juniper Archive; Which audit records are retained?")
        self.assertEqual([hit.content for hit in first_hits], [hit.content for hit in hits])
        self.assertEqual(first_raw["guard"], raw["guard"])
        self.assertEqual([item["spans"] for item in first_raw["selected_source_spans"]],
                         [item["spans"] for item in raw["selected_source_spans"]])
        self.assertEqual(self.verify(instance, [renamed], "misleading-filename; records")[0], [])

    def test_real_provider_unicode_zero_tiny_limits_and_invalid_schema_rejected(self):
        document = Document("unicode-opaque", UNICODE_TEXT)
        instance = self.provider([document])
        for k, budget in ((5, 0), (0, 4096), (5, 1), (5, 2), (5, 9), (5, 42), (5, 4096)):
            with self.subTest(k=k, budget=budget):
                self.verify(instance, [document], "Cedar; audit 12.5% records", k=k, budget=budget)
        for kwargs in ({"k": True}, {"k": -1}, {"k": 51}, {"user_id": 7},
                       {"filters": {"max_tokens": -1}}, {"filters": {"max_tokens": True}},
                       {"filters": {"category": "ignored"}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                instance.retrieve("Cedar; records", **kwargs)

    def test_query_history_cache_reset_and_v2_function_isolation_no_global_monkeypatch(self):
        document = Document("external-source-id", LONG_TEXT, filename="external-source-id.txt")
        instance = self.provider([document])
        first_hits, first_raw = self.verify(instance, [document],
                                           "Juniper Archive; Which audit records are retained?")
        original_function = previous._windows
        self.verify(instance, [document], "Juniper Archive; ordinary operations", budget=320)
        hits, raw = self.verify(instance, [document], "Juniper Archive; Which audit records are retained?")
        self.assertEqual([hit.__dict__ for hit in first_hits], [hit.__dict__ for hit in hits])
        self.assertEqual(first_raw, raw)
        self.assertIs(previous._windows, original_function)
        self.assertIsNotNone(instance._last)
        replacement = Document("external-source-id", "Juniper Archive\nRecords are discarded after one week.")
        temporary = tempfile.TemporaryDirectory(prefix="amb-guarded-reset-")
        self.addCleanup(temporary.cleanup)
        instance.prepare(Path(temporary.name))
        self.assertIsNone(instance._last)
        instance.ingest([replacement])
        hits, _ = self.verify(instance, [replacement], "Juniper Archive; records")
        self.assertIn("one week", hits[0].content)
        self.assertNotIn("Ordinary operations", hits[0].content)
        with self.assertRaises(ValueError):
            instance.prepare(Path(temporary.name), reset=False)

    def test_real_persisted_source_read_and_integrity_mismatch_rejected(self):
        document = Document("integrity-id", "Spruce Charter\nRecords remain in storage.")
        instance = self.provider([document])
        instance._documents[1] = replace(document, content="Different in-memory source")
        with self.assertRaisesRegex(RuntimeError, "^stored source mismatch$"):
            instance.retrieve("Spruce Charter; records")


if __name__ == "__main__":
    unittest.main()
