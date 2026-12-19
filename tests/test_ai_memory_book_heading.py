"""Synthetic tests. No benchmark corpus, model or network is used."""
from pathlib import Path
import sqlite3
import tempfile
import unittest

from memory_bench.memory.ai_memory_book_heading import AIMemoryBookHeadingProvider, _Router
from memory_bench.models import Document


def router(texts):
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE works(heading, scope)")
        db.executemany("INSERT INTO works VALUES (?,?)", [(s, "local") for s in texts])
        db.execute("INSERT INTO works VALUES (?,?)", ("AmberWorks editorial", "other"))
        return _Router(db, "local")


class TestHeadings(unittest.TestCase):
    def test_scoped_literal(self):
        index = router(["Unrelated corporate text", "Oak Bay Forest Management Cooperative Agreement"])
        self.assertEqual(index.prefer("Oak Bay Forest Management Cooperative Agreement", 1), 2)
        self.assertEqual(index.prefer("Oak Bay", 1), 1)
        self.assertEqual(index.prefer("Oak Bay " * 300, 1), 1)
        self.assertIsNone(index.prefer("Oak Bay", None))

    def test_compound(self):
        index = router(["Editor duties", "AmberDesign editorial standards"])
        self.assertEqual(index.prefer("AmberEdit", 1), 2)
        self.assertEqual(index.prefer("AmberEdit StudioWorks", 1), 1)
        self.assertEqual(index.prefer("AmberTools", 1), 1)

    def test_ambiguous_or_literal(self):
        for other in ["AmberEdit registry", "AmberHill editors", "AmberDesign editorial standards"]:
            index = router([other, "AmberDesign editorial standards"])
            self.assertEqual(index.prefer("AmberEdit", 1), 1)

    def test_numbered_heading(self):
        index = router(["Revision No 1 Mountain Forestry Operations", "Revision No 4 Mountain Forestry Operations"])
        self.assertEqual(index.prefer("Revision No 4 Mountain Forestry Operations", 1), 2)
        self.assertEqual(index.prefer("Revision No 3 Mountain Forestry Operations", 1), 1)

    def test_real_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = "River Commons Lake Project. Access to the lake is open daily. ☀"
            agent = AIMemoryBookHeadingProvider()
            agent.initialize()
            agent.prepare(Path(tmp))
            agent.ingest([Document(id="a", content=source, user_id="north"),
                          Document(id="b", content="River Commons Lake Project. South only.", user_id="south")])
            query = "River Commons Lake Project; what about access?"
            docs, meta = agent.retrieve(query, k=1, user_id="north")
            self.assertEqual([doc.content for doc in docs], [source])
            self.assertEqual(meta["selected_source_spans"], [{"document_id": "a", "spans": [[0, len(source)]]}])
            self.assertFalse(agent.retrieve(query, user_id="south", filters={"max_tokens": 0})[0])
            self.assertFalse(agent.retrieve(query, user_id="absent")[0])
            self.assertTrue(agent._routers)
            agent.ingest([Document(id="c", content="Peak trail access", user_id="north")])
            self.assertFalse(agent._routers)
            with self.assertRaises(ValueError):
                agent.retrieve(query, k=False)
