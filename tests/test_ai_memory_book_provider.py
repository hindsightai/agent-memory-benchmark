"""Optional local integration tests. Install AI-Memory-Book and tiktoken to run."""


from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


AMB_AVAILABLE = importlib.util.find_spec("memory_book") is not None
TOKENS_AVAILABLE = importlib.util.find_spec("tiktoken") is not None
if AMB_AVAILABLE and TOKENS_AVAILABLE:
    from memory_bench.memory import ai_memory_book as adapter
    from memory_bench.models import Document
    from memory_book import MemoryBook
    from memory_book.token_budget import TokenCounter


@unittest.skipUnless(AMB_AVAILABLE and TOKENS_AVAILABLE,
                     "requires the pinned AMB checkout and tokens extra")
class AmbProviderContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="amb-provider-contract-")
        self.addCleanup(temporary.cleanup)
        self.store = Path(temporary.name)

    def provider(self, *, knowledge=True, suffix="default"):
        cls = (adapter.AIMemoryBookKnowledgeProvider if knowledge
               else adapter.AIMemoryBookProvider)
        instance = cls()
        instance.initialize()
        instance.prepare(self.store / suffix)
        return instance

    @staticmethod
    def synthetic_hit(provider, document_id, spans, *, page_id="synthetic-page",
                      user_id=None):
        """Supply an upstream coordinate contract, not a retrieval algorithm."""
        project = adapter._project(user_id)
        session = provider._identities[(project, document_id)]
        return {
            "id": page_id,
            "text": "DISPLAY-ONLY TEXT MUST NEVER BECOME SOURCE EVIDENCE …",
            "source_refs": [
                {"project": project, "session_id": session,
                 "turn_index": 0, "message_indices": [0],
                 "start": 6 + start, "end": 6 + end,
                 "turn_start": 6 + start, "turn_end": 6 + end}
                for start, end in spans
            ],
        }

    def assert_sources_match(self, documents, receipt, originals):
        selected = receipt["selected_source_spans"]
        self.assertEqual(len(documents), len(selected))
        for document, selection in zip(documents, selected):
            self.assertEqual(document.id, selection["document_id"])
            spans = selection["spans"]
            self.assertTrue(spans)
            original = originals[document.id]
            for start, end in spans:
                self.assertLessEqual(0, start)
                self.assertLess(start, end)
                self.assertLessEqual(end, len(original))
            self.assertEqual(document.content,
                             "\n\n".join(original[a:b] for a, b in spans))

    def test_exact_prefix_unicode_crlf_and_long_document_spans(self):
        provider = self.provider()
        original = (
            " \n\r\n序言 😃 café é\n\n"
            + "alpha beta gamma delta.\n" * 120
            + "\n\nSAPPHIRE contract obligation has β and 🔑.\n\n"
            + "zeta eta theta.\n" * 120
            + "\n  "
        )
        provider.ingest([Document(id="contract-1", content=original)])
        documents, receipt = provider.retrieve(
            "SAPPHIRE contract obligation", k=5, filters={"max_tokens": 4096})
        self.assertTrue(documents)
        self.assertLessEqual(len(documents), 5)
        self.assertTrue(any("SAPPHIRE" in d.content for d in documents))
        self.assert_sources_match(documents, receipt, {"contract-1": original})
        project, session = next(iter(provider._sources))
        with MemoryBook(provider._path) as book:
            self.assertEqual(book.get_session(project, session)["messages"][0]["content"],
                             original)
            rows = book.db.execute(
                "SELECT content, source_refs FROM pages ORDER BY ordinal").fetchall()
        self.assertGreater(len(rows), 1)
        pieces = []
        for row in rows:
            self.assertLessEqual(len(row["content"]), 900)
            for ref in json.loads(row["source_refs"]):
                start = max(0, ref["turn_start"] - 6)
                end = max(0, ref["turn_end"] - 6)
                pieces.append(original[start:end])
        self.assertEqual("".join(pieces), original)

    def test_short_source_preserves_first_and_last_characters(self):
        provider = self.provider()
        original = "  \r\nSAPPHIRE opening clause — café é and 😃 ending.\n \t"
        provider.ingest([Document(id="short", content=original)])
        documents, receipt = provider.retrieve("SAPPHIRE opening", k=5)
        self.assertEqual([d.content for d in documents], [original])
        self.assert_sources_match(documents, receipt, {"short": original})
        self.assertEqual(receipt["selected_source_spans"][0]["spans"],
                         [[0, len(original)]])

    def test_disjoint_citations_do_not_expand_into_uncited_text(self):
        provider = self.provider()
        first, middle, last = "First exact clause.", "DO NOT RETURN THIS GAP", "Final exact clause."
        original = first + "\n\n" + middle + "\n\n" + last
        provider.ingest([Document(id="disjoint", content=original)])
        spans = [(0, len(first)), (len(original) - len(last), len(original))]
        hit = self.synthetic_hit(provider, "disjoint", spans)
        with patch.object(MemoryBook, "recall", return_value={"results": [hit]}):
            documents, receipt = provider.retrieve("clause", k=1)
        self.assertEqual([d.content for d in documents], [first + "\n\n" + last])
        self.assert_sources_match(documents, receipt, {"disjoint": original})
        self.assertNotIn(middle, documents[0].content)
        self.assertNotIn("DISPLAY-ONLY", documents[0].content)

    def test_knowledge_preserves_two_passages_of_same_source_in_rank_order(self):
        original = "First clause.\n\nSecond clause."
        spans = [(0, 13), (15, len(original))]
        for knowledge, expected_count in ((True, 2), (False, 1)):
            with self.subTest(knowledge=knowledge):
                provider = self.provider(knowledge=knowledge, suffix=str(knowledge))
                provider.ingest([Document(id="same-source", content=original)])
                hits = [self.synthetic_hit(provider, "same-source", [span],
                                           page_id=f"page-{n}")
                        for n, span in enumerate(spans)]
                with patch.object(MemoryBook, "recall", return_value={"results": hits}):
                    documents, receipt = provider.retrieve("clause", k=2)
                self.assertEqual(len(documents), expected_count)
                self.assertEqual([d.id for d in documents],
                                 ["same-source"] * expected_count)
                self.assert_sources_match(documents, receipt, {"same-source": original})
                self.assertEqual([s["page_id"] for s in receipt["selected_source_spans"]],
                                 [f"page-{n}" for n in range(expected_count)])

    def test_final_token_guard_keeps_ranked_prefix_without_backfill(self):
        provider = self.provider()
        originals = {"rank-1": "alpha " * 20,
                     "rank-2": "βeta " * 60,
                     "rank-3": "tiny"}
        provider.ingest([Document(id=key, content=value)
                         for key, value in originals.items()])
        counter = TokenCounter("cl100k_base")
        budget = counter.count(originals["rank-1"] + "\n\n" + originals["rank-3"])
        hits = [self.synthetic_hit(provider, key, [(0, len(value))], page_id=key)
                for key, value in originals.items()]
        with patch.object(MemoryBook, "recall", return_value={"results": hits}):
            documents, receipt = provider.retrieve(
                "contract", k=3, filters={"max_tokens": budget})
        self.assertEqual([d.id for d in documents], ["rank-1"])
        self.assertLessEqual(counter.count("\n\n".join(d.content for d in documents)), budget)
        self.assert_sources_match(documents, receipt, originals)

    def test_live_token_caps_and_empty_fragments(self):
        provider = self.provider()
        originals = {
            f"source-{i}": "SAPPHIRE clause " + ("β🙂漢字🧬 " * 120)
            for i in range(5)
        }
        provider.ingest([Document(id=key, content=value)
                         for key, value in originals.items()])
        counter = TokenCounter("cl100k_base")
        for budget in (0, 1, 32, 4096):
            with self.subTest(budget=budget):
                documents, receipt = provider.retrieve(
                    "SAPPHIRE clause", k=5, filters={"max_tokens": budget})
                self.assertLessEqual(len(documents), 5)
                self.assertTrue(all(d.content.strip() for d in documents))
                self.assertLessEqual(counter.count("\n\n".join(d.content for d in documents)),
                                     budget)
                self.assert_sources_match(documents, receipt, originals)
        white = "\n\n \t"
        provider.ingest([Document(id="whitespace-prefix", content=white + "actual clause")])
        hit = self.synthetic_hit(provider, "whitespace-prefix", [(0, len(white))])
        with patch.object(MemoryBook, "recall", return_value={"results": [hit]}):
            documents, receipt = provider.retrieve("clause", k=1)
        self.assertEqual(documents, [])
        self.assertEqual(receipt["selected_source_spans"], [])

    def test_store_reuse_upsert_and_reset_remove_stale_sources(self):
        provider = self.provider()
        provider.ingest([Document(id="stable", content="SAPPHIRE obsolete clause.")])
        provider.retrieve("SAPPHIRE", k=1)
        replacement = "SAPPHIRE replacement clause."
        provider.ingest([Document(id="stable", content=replacement)])
        restored = adapter.AIMemoryBookKnowledgeProvider()
        restored.prepare(provider._path.parent, reset=False)
        documents, receipt = restored.retrieve("SAPPHIRE", k=1)
        self.assertEqual([d.content for d in documents], [replacement])
        self.assert_sources_match(documents, receipt, {"stable": replacement})
        audit = restored._path.parent / "ai-memory-book-retrieval.jsonl"
        self.assertEqual(len(audit.read_text(encoding="utf-8").splitlines()), 2)
        restored.prepare(restored._path.parent, reset=True)
        self.assertFalse(audit.exists())
        documents, receipt = restored.retrieve("SAPPHIRE", k=1)
        self.assertEqual(documents, [])
        self.assertEqual(receipt["selected_source_spans"], [])
        self.assertEqual(len(audit.read_text(encoding="utf-8").splitlines()), 1)

    def test_async_threads_isolate_exact_user_names_and_ignore_metadata(self):
        provider = self.provider(knowledge=False)
        users = [None, "", "Alice", "alice", " Alice ", "Bob"]
        originals = [f"SAPPHIRE private payload {i}." for i in range(len(users))]
        documents = [Document(id="opaque-SECRET_METADATA", content=content,
                              user_id=user, filename="SECRET_METADATA.txt",
                              tags=["SECRET_METADATA"], context="SECRET_METADATA")
                     for user, content in zip(users, originals)]

        async def exercise():
            await provider.async_ingest(documents)
            return await asyncio.gather(*(
                provider.async_retrieve("SAPPHIRE", k=5, user_id=user)
                for user in users
            ))

        results = asyncio.run(exercise())
        for (found, _), original, user in zip(results, originals, users):
            self.assertEqual([d.content for d in found], [original])
            self.assertEqual([d.user_id for d in found], [user])
            metadata_hits, _ = provider.retrieve("SECRET_METADATA", k=5, user_id=user)
            self.assertEqual(metadata_hits, [])

    def test_unsupported_filters_and_file_inputs_are_explicit_errors(self):
        provider = self.provider()
        for filters in ({"any": ["tag"]}, {"max_tokens": True},
                        {"max_tokens": -1}, {"max_tokens": 100001}):
            with self.subTest(filters=filters), self.assertRaises(ValueError):
                provider.retrieve("query", filters=filters)
        with self.assertRaises(ValueError):
            provider.ingest([Document(id="file", content="plain", path="unread.pdf")])
        memory = self.provider(knowledge=False, suffix="memory")
        with self.assertRaises(ValueError):
            memory.retrieve("query", filters={"any": ["tag"]})


if __name__ == "__main__":
    unittest.main()
