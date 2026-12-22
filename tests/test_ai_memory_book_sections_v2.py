"""Exact-source and scope contracts for the opt-in section-alias candidate."""
from pathlib import Path
import tempfile
import unittest

from memory_bench.memory.ai_memory_book_sections_v2 import (
    AIMemoryBookSectionsV2Provider, _index, _scores, _windows,
)
from memory_bench.models import Document
from memory_book.token_budget import TokenCounter


class SectionAliasTests(unittest.TestCase):
    def provider(self, documents):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        provider = AIMemoryBookSectionsV2Provider()
        provider.prepare(Path(temporary.name))
        provider.ingest(documents)
        return provider

    def verify(self, provider, documents, query, *, user=None, budget=320, k=3):
        hits, raw = provider.retrieve(query, user_id=user, k=k, filters={"max_tokens": budget})
        self.assertLessEqual(len(hits), k)
        self.assertEqual(len(hits), len(raw["selected_source_spans"]))
        counter = TokenCounter("cl100k_base")
        self.assertLessEqual(counter.count("\n\n".join(hit.content for hit in hits)), budget)
        origins = {(doc.user_id, doc.id): doc.content for doc in documents}
        spans = []
        for hit, record in zip(hits, raw["selected_source_spans"], strict=True):
            self.assertEqual(hit.user_id, user)
            self.assertEqual(hit.source_ids, [hit.id])
            (a, b), = record["spans"]
            self.assertEqual(record["document_id"], hit.id)
            self.assertEqual(hit.content, origins[(user, hit.id)][a:b])
            self.assertFalse(any(a < y and x < b for x, y in spans))
            spans.append((a, b))
        return hits, raw

    def test_alias_retrieves_unquoted_source_wording(self):
        filler = "The ledger lists routine maintenance dates for each workshop. " * 240
        evidence = "Inspectors may examine the warehouse every quarter and read its accounts. " * 8
        docs = [Document("opaque", "Silverbark charter\n" + filler + evidence + filler)]
        provider = self.provider(docs)
        hits, _ = self.verify(provider, docs, "Silverbark; What auditing is permitted?", budget=200, k=1)
        self.assertTrue(any("Inspectors may examine" in hit.content for hit in hits))

    def test_scope_and_external_identity_never_select_source(self):
        docs = [Document("private-id", "Pinebrook manual\nStaff store courier logs for seven weeks.", user_id="A"),
                Document("private-id", "Pinebrook manual\nStaff erase courier logs each dusk.", user_id="B")]
        provider = self.provider(docs)
        for user, phrase in (("A", "seven weeks"), ("B", "each dusk")):
            hits, _ = self.verify(provider, docs, "Pinebrook; Which records are retained?", user=user)
            self.assertTrue(any(phrase in hit.content for hit in hits))
        self.assertFalse(provider.retrieve("Pinebrook; logs", user_id="missing")[0])
        self.assertFalse(provider.retrieve("private-id; logs", user_id="A")[0])

    def test_unicode_and_tiny_budgets_preserve_source_coordinates(self):
        docs = [Document("unicode", "Alder 🌼 水 register. Logs remain until spring. " * 100)]
        provider = self.provider(docs)
        for budget in (0, 1, 2, 9, 42, 190, 4096):
            with self.subTest(budget=budget):
                self.verify(provider, docs, "Alder; Which records remain?", budget=budget)
        hits, _ = self.verify(provider, docs, "Alder", budget=4096)
        self.assertEqual(hits[0].content, docs[0].content)
        self.assertFalse(provider.retrieve("Alder", k=0)[0])
        with self.assertRaises(ValueError):
            provider.retrieve("Alder", k=True)
        with self.assertRaises(ValueError):
            provider.retrieve("Alder", filters={"max_tokens": -1})

    def test_prepare_clears_previous_source_cache(self):
        first = [Document("id", "Foxglove policy\nRecords are kept for eleven weeks.")]
        second = [Document("id", "Foxglove policy\nRecords are discarded after one week.")]
        provider = self.provider(first)
        self.verify(provider, first, "Foxglove; records")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        provider.prepare(Path(temporary.name))
        provider.ingest(second)
        hits, _ = self.verify(provider, second, "Foxglove; records")
        self.assertIn("one week", hits[0].content)
        self.assertNotIn("eleven", hits[0].content)

    def test_repeat_query_keeps_ranking_and_does_not_use_prior_queries(self):
        text = "Rowan policy\n" + ("Routine scheduling observations. " * 250)
        text += "Section 3.1 Review Rights. Inspectors may examine original accounts. " * 15
        counter = TokenCounter("cl100k_base")
        index = _index(text, counter)
        first = _windows(text, index, "Which auditing rights apply?", 3, 250, counter)
        _scores("What is the ordinary course of operations?", index[1])
        self.assertEqual(first, _windows(text, index, "Which auditing rights apply?", 3, 250, counter))


if __name__ == "__main__":
    unittest.main()
