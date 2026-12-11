"""Synthetic named-source regression tests with opaque document addresses."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

if find_spec("memory_bench") and find_spec("tiktoken"):
    from memory_bench.models import Document
    from memory_bench.memory.ai_memory_book_passage import AIMemoryBookPassageProvider
    from memory_bench.utils import count_tokens


@unittest.skipUnless(find_spec("memory_bench") and find_spec("tiktoken"), "install AMB and tokens")
class PassageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = AIMemoryBookPassageProvider()
        self.p.prepare(Path(temp.name))

    def test_definition_and_scoped_disjoint_windows(self):
        background = "Routine inspection of greenhouses is recorded daily. " * 190
        source = ("Willow Grove\n" + background + '“Blue Lantern” means the second beacon.' +
                  background + " Winter rainfall is recorded separately." + background)
        self.p.ingest([Document("x", source, user_id="a"),
                       Document("x", "Willow Grove Blue Lantern decoy", user_id="b"),
                       Document("y", "Willow catalog", user_id="a", filename="Willow Grove")])
        ask = 'In "Willow Grove"; What is the definition of Blue Lantern?'
        hits, raw = self.p.retrieve(ask, k=3, user_id="a", filters={"max_tokens": 900})
        self.assertIn("second beacon", hits[0].content)
        self.assertIn("Blue Lantern", raw["passage_query"])
        self.assertEqual(len(hits), 3)
        self.assertLessEqual(count_tokens("\n\n".join(h.content for h in hits)), 900)
        taken = []
        for h, citation in zip(hits, raw["selected_source_spans"], strict=True):
            (a, b), = citation["spans"]
            self.assertEqual((h.id, h.user_id, h.content), ("x", "a", source[a:b]))
            self.assertFalse(any(x < b and y > a for x, y in taken))
            taken.append((a, b))
        self.assertIn("decoy", self.p.retrieve(ask, user_id="b")[0][0].content)
        self.assertFalse(self.p.retrieve(ask, user_id="c")[0])

    def test_acronym_and_address_independence(self):
        self.p.ingest([Document("ZZZ", "Travel guide " * 8),
                       Document("other", "Rainwater Science Foundation\nTravel guide")])
        hits, _ = self.p.retrieve("RSF Travel guide; What is covered?", k=1)
        self.assertEqual([d.id for d in hits], ["other"])
        self.assertFalse(self.p.retrieve("ZZZ; Travel guide")[0])

    def test_small_budgets_and_caller_options(self):
        text = "Magnolia 🌸 摘要 " * 120
        self.p.ingest([Document("x", text)])
        for n in (0, 1, 2, 15, 63, 190, 4096):
            hits, _ = self.p.retrieve("Magnolia", k=5, filters={"max_tokens": n})
            self.assertLessEqual(count_tokens("\n\n".join(h.content for h in hits)), n)
            self.assertTrue(all(h.content in text for h in hits))
        self.assertFalse(self.p.retrieve("Magnolia", k=0)[0])
        for options in ({"k": -1}, {"filters": {"other": 1}}, {"filters": {"max_tokens": True}}):
            with self.assertRaises(ValueError):
                self.p.retrieve("Magnolia", **options)
