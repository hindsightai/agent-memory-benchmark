"""Native differential contracts for request-local batched occurrence words.

Uses newly authored source text and the frozen implementation as an oracle;
no public benchmark question, answer, annotation or score is needed.
"""
from copy import deepcopy
from importlib.util import find_spec
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

DEPENDENCIES = bool(find_spec("memory_bench") and find_spec("tiktoken"))
if DEPENDENCIES:
    from memory_bench.memory import ai_memory_book_sections_guard_core as frozen
    from memory_bench.memory.ai_memory_book_sections_guarded import AIMemoryBookSectionsGuardedProvider
    from memory_bench.memory import ai_memory_book_sections_batched_core as batched
    from memory_bench.memory.ai_memory_book_sections_batched import AIMemoryBookSectionsBatchedProvider
    from memory_bench.models import Document
    from memory_book.token_budget import TokenCounter


@unittest.skipUnless(DEPENDENCIES, "install AMB with guarded/shared/batched adapters and tokens")
class BatchedAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counter = TokenCounter("cl100k_base")

    def setUp(self):
        self.porter = frozen.previous.baseline.PORTER
        self.saved_cache = self.porter.cache.copy()

    def tearDown(self):
        self.porter.cache.clear()
        self.porter.cache.update(self.saved_cache)

    def with_cache(self, seed, function, *args):
        self.porter.cache.clear()
        self.porter.cache.update(seed)
        return function(*args)

    def compare(self, text, index, question, k, budget):
        expected = frozen.windows(text, index, question, k, budget, self.counter)
        actual = batched.windows(text, index, question, k, budget, self.counter)
        self.assertEqual(expected, actual)
        spans, audit = actual
        self.assertLessEqual(len(spans), k)
        self.assertLessEqual(self.counter.count("\n\n".join(text[a:b] for a, b in spans)), budget)
        ordered = sorted(spans)
        self.assertTrue(all(0 <= a < b <= len(text) for a, b in spans))
        self.assertTrue(all(b <= c for (_, b), (c, _) in zip(ordered, ordered[1:])))
        for item in audit["query_anchor_occurrences"]:
            self.assertEqual(item["retained"], frozen.contained(item["start"], item["end"],
                                                               audit["adaptive_spans"]))
        return actual

    def test_exact_receipts_across_source_and_budget_edges(self):
        texts = [
            "", " \n\t " * 100,
            "Waterlily 🌼 水 café contract. Retain 1,200 logs for 12.5% of inspections. " * 31,
            ('Section 2.1 Archive Operations.\n"Registry" means a dated original record. '
             'Auditors inspect retained ledgers in the ordinary course of operations.\n') * 29,
            "One\nTwo\nThree\nFour\nFive\n" * 45,
        ]
        queries = ("Which records are stored for an auditor?", "Define registry at 12.5% and 1,200.",
                   "Qzxflib unrealisticallyworded terms")
        for text in texts:
            index = frozen.previous._index(text, self.counter)
            before = deepcopy(index)
            for question in queries:
                for k in (0, 1, 3, 5, 50):
                    for budget in (0, 1, 2, 9, 41, 192, 4096):
                        with self.subTest(source=text[:24], question=question, k=k, budget=budget):
                            self.compare(text, index, question, k, budget)
            self.assertEqual(index, before)

    def test_near_ties_duplicates_and_density_boundaries_keep_float_order(self):
        text = "alpha beta gamma. " * 480
        index = frozen.previous._index(text, self.counter)
        scores = [(1.0, 80), (math.nextafter(1.0, 2.0), 160), (1.0, 160),
                  (1e-15, 240), (1e15, 320), (math.nextafter(1e15, 0.0), 400),
                  (0.0, 480), (1.0, 560)]
        with patch.object(frozen.previous, "_scores", return_value=scores):
            for budget in (1, 79, 80, 81, 399, 400, 401, 960, 1200):
                for k in (1, 3, 5):
                    with self.subTest(k=k, budget=budget):
                        self.compare(text, index, "alpha gamma", k, budget)

    def test_ranking_runs_once_only_when_needed(self):
        text = "Fennel workshop\nThe custodian stores dated records. " * 250
        index = frozen.previous._index(text, self.counter)
        with patch.object(frozen.previous, "_scores", wraps=frozen.previous._scores) as score:
            expected = frozen.windows(text, index, "Which logs are kept?", 5, 200, self.counter)
            self.assertEqual(score.call_count, 2)
            score.reset_mock()
            actual = batched.windows(text, index, "Which logs are kept?", 5, 200, self.counter)
            self.assertEqual(score.call_count, 1)
            self.assertEqual(expected, actual)
            score.reset_mock()
            self.compare(text, index, "Which logs are kept?", 0, 200)
            self.compare(text, index, "Which logs are kept?", 5, len(index[0]))
            self.assertEqual(score.call_count, 0)

    def test_query_and_normalizer_history_do_not_change_outputs(self):
        text = "Thyme charter\n" + ("Logs and inspections alternate with ordinary equipment records. " * 240)
        index = frozen.previous._index(text, self.counter)
        query = "What inspection records are kept?"
        expected = self.compare(text, index, query, 5, 230)
        batched.windows(text, index, "Define equipment calibration", 3, 175, self.counter)
        frozen.previous.baseline.PORTER.cache.clear()
        self.assertEqual(expected, batched.windows(text, index, query, 5, 230, self.counter))
        self.assertEqual(expected, self.compare(text, index, query, 5, 230))

    def test_invalid_limits_match_frozen_failures(self):
        text = "Original text."
        index = frozen.previous._index(text, self.counter)
        for k, budget in ((True, 20), (1, True), (-1, 20), (1, -1), (1.0, 20), (1, "20")):
            for implementation in (frozen, batched):
                with self.subTest(implementation=implementation.__name__, k=k, budget=budget):
                    with self.assertRaisesRegex(ValueError, "Nonnegative integer limits required"):
                        implementation.windows(text, index, "original", k, budget, self.counter)

    def test_unicode_full_words_and_cut_boundaries_keep_complete_receipts(self):
        text = ("Straße STRASSE İSTANBUL İstanbul İ ǰ CAFÉ cafe\u0301 "
                "Σίσυφος ὈΔΥΣΣΕΎΣ ﬃ ＡＢＣ 中文 水 Ⅻ ١٢٣ "
                "inspection reinspections re_inspection audit-auditors. "
                "12.5% 12.5% 1,200 01.50 200% retained logs retained logs")
        question = "straße istanbul İSTANBUL café inspect audit 12.5% 1,200 01.50 ١٢٣ 中文 logs"
        spans = [[], [(0, len(text))], [(1, len(text) - 1)]]
        for match in frozen.previous.baseline._WORD.finditer(text):
            a, b = match.span()
            if b - a > 1:
                middle = (a + b) // 2
                spans.extend(([(a, b)], [(a + 1, b)], [(a, b - 1)],
                              [(a, middle), (middle, b)], [(a, b), (a, b)],
                              [(middle, b), (a, b)]))
        seeds = [{}]
        frozen.previous._words(text + " " + question)
        seeds.append(self.porter.cache.copy())
        for seed_index, seed in enumerate(seeds):
            for case, baseline in enumerate(spans):
                with self.subTest(cache=seed_index, case=case):
                    adaptive = [(0, len(text))] if case % 2 else baseline[::-1]
                    expected = self.with_cache(seed, frozen.choose, text, question, baseline, adaptive)
                    actual = self.with_cache(seed, batched.choose, text, question, baseline, adaptive)
                    self.assertEqual(expected, actual)

    def test_occurrences_are_not_deduplicated_by_normalized_word(self):
        text = "Auditor audits audit audited. 12.5% 12.5% Straße STRASSE İSTANBUL İSTANBUL"
        question = "audit auditor 12.5% Straße İSTANBUL"
        spans = [(0, len(text))]
        expected = self.with_cache({}, frozen.anchors, text, question, spans)
        actual = self.with_cache({}, batched.anchors, text, question, spans)
        self.assertEqual(expected, actual)
        numbers = [item for item in actual[0] if item["kind"] == "query_number"]
        self.assertEqual(len(numbers), 2)
        self.assertNotEqual(numbers[0]["start"], numbers[1]["start"])
        terms = [item for item in actual[0] if item["kind"] == "query_term"]
        self.assertGreater(len(terms), len({item["value"] for item in terms}))

    def test_cold_native_normalization_batches_database_connections(self):
        text = "Retained audited records " + " ".join(f"ledger{i}" for i in range(96)) + " Straße İSTANBUL 12.5%"
        question = "retained audited records 12.5% Straße"
        spans = [(0, len(text))]
        database = frozen.previous.baseline.sqlite3
        real_connect = database.connect
        with patch.object(database, "connect", wraps=real_connect) as connect:
            expected = self.with_cache({}, frozen.anchors, text, question, spans)
            original_calls = connect.call_count
            connect.reset_mock()
            actual = self.with_cache({}, batched.anchors, text, question, spans)
            batched_calls = connect.call_count
        self.assertEqual(expected, actual)
        self.assertGreater(original_calls, 32)
        self.assertLessEqual(batched_calls, 2)
        self.assertGreater(original_calls, batched_calls * 8)

    def test_batch_boundary_preserves_words_and_receipts(self):
        words = [f"zzledger{i}" for i in range(batched._BATCH_WORDS + 17)]
        text = " ".join(words)
        question = " ".join(words[i] for i in (0, batched._BATCH_WORDS - 1,
                                               batched._BATCH_WORDS, len(words) - 1))
        spans = [(0, len(text))]
        expected = self.with_cache({}, frozen.anchors, text, question, spans)
        database = frozen.previous.baseline.sqlite3
        with patch.object(database, "connect", wraps=database.connect) as connect:
            actual = self.with_cache({}, batched.anchors, text, question, spans)
        self.assertEqual(expected, actual)
        self.assertEqual(len(actual[0]), 4)
        self.assertLessEqual(connect.call_count, 3)

    def test_dictionary_capacity_boundaries_preserve_output_history(self):
        text = "records retained audited " + " ".join(f"ledger{i}" for i in range(48))
        spans = [(0, len(text))]
        queries = ("records", "retained ledger17", "audited ledger47", "records ledger0")
        for size in (65534, 65535, 65536):
            # These unrelated keys influence eviction only; none is queried or
            # used as an anchor. All actual words still use native SQLite.
            seed = {f"unrelated_capacity_key_{i}": "unused" for i in range(size)}
            results = []
            for implementation in (frozen, batched):
                self.porter.cache.clear()
                self.porter.cache.update(seed)
                results.append([implementation.choose(text, query, spans, spans)
                                for query in queries])
            with self.subTest(initial_dictionary_entries=size):
                self.assertEqual(*results)

    def test_no_anchors_and_empty_spans_keep_query_metadata(self):
        for text in ("", "  \n\t", "singleletter a 5 _ Ⅻ"):
            for question in ("", "a", "None present 12.5%", "İ ﬃ ١٢٣"):
                for spans in ([], [(0, len(text))]):
                    expected = self.with_cache({}, frozen.choose, text, question, spans, [])
                    actual = self.with_cache({}, batched.choose, text, question, spans, [])
                    self.assertEqual(expected, actual)

    def providers(self, documents):
        providers = []
        for cls in (AIMemoryBookSectionsGuardedProvider, AIMemoryBookSectionsBatchedProvider):
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            provider = cls()
            provider.prepare(Path(directory.name))
            provider.ingest(documents)
            providers.append(provider)
        return providers

    def compare_providers(self, providers, query, **options):
        expected_hits, expected_raw = providers[0].retrieve(query, **options)
        actual_hits, actual_raw = providers[1].retrieve(query, **options)
        self.assertEqual(expected_hits, actual_hits)
        expected_raw.pop("adapter_version")
        actual_raw.pop("adapter_version")
        self.assertEqual(expected_raw, actual_raw)
        return actual_hits, actual_raw

    def test_actual_provider_scopes_sources_and_preserves_repeated_queries(self):
        documents = [
            Document("opaque", "Lavender register\n" + "Staff retain dated ledgers for seven weeks. " * 200, user_id="A"),
            Document("opaque", "Lavender register\n" + "Staff discard dated ledgers every dusk. " * 200, user_id="B"),
        ]
        providers = self.providers(documents)
        for user in ("A", "B", "missing", None):
            for k, budget in ((0, 192), (1, 1), (3, 250), (5, 4096)):
                with self.subTest(user=user, k=k, budget=budget):
                    hits, _ = self.compare_providers(providers, "Lavender; What records are kept?", user_id=user,
                                                     k=k, filters={"max_tokens": budget})
                    self.assertTrue(all(hit.user_id == user for hit in hits))
        self.compare_providers(providers, "opaque; records", user_id="A")
        self.compare_providers(providers, "Lavender; When are records discarded?", user_id="B")
        self.compare_providers(providers, "Lavender; What records are kept?", user_id="A")
        self.assertFalse(self.compare_providers(providers, "NoSuchSource; retained logs", user_id="A")[0])

    def test_actual_provider_prepare_discards_old_source_index(self):
        providers = self.providers([Document("x", "Rosemary notebook\nLogs are kept for eleven winters.")])
        self.compare_providers(providers, "Rosemary; logs")
        for provider in providers:
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            provider.prepare(Path(directory.name))
            provider.ingest([Document("x", "Rosemary notebook\nLogs are erased after one day.")])
        hits, _ = self.compare_providers(providers, "Rosemary; logs")
        self.assertIn("one day", hits[0].content)
        self.assertNotIn("winters", hits[0].content)


if __name__ == "__main__":
    unittest.main()
