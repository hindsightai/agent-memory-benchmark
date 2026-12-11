"""Small synthetic named-document development suite, independent of AMB inputs."""
from importlib.util import find_spec
import json
import tempfile
from pathlib import Path
import unittest

if find_spec("memory_book") and find_spec("tiktoken"):
    from memory_bench.models import Document
    from memory_bench.memory.ai_memory_book import AIMemoryBookKnowledgeProvider
    from memory_bench.memory.ai_memory_book_routed import AIMemoryBookRoutedProvider
    from memory_bench.utils import count_tokens


@unittest.skipUnless(find_spec("memory_book") and find_spec("tiktoken"), "install AMB and tokens")
class DirectoryTest(unittest.TestCase):
    @staticmethod
    def corpus():
        for n, name in enumerate(["Saffron", "Beryl", "Tundra", "Rime", "Lichen", "Indigo"]):
            body = (f"{name} field handbook.\n\n" + "Routine monitoring assessment.\n" * 98
                    + f"Emergency rainfall measurements are stored in vault {100+n}. "
                    + "Source logs contain a separate entry for every sample. " * 17
                    + f"Curator code {90-n} must sign each export.\n"
                    + "Routine monitoring assessment.\n" * 91)
            yield Document(id=str(n), content=body, user_id="field")
            yield Document(id=str(n), content=f"{name} emergency rainfall curator confidential",
                           user_id="lab")

    def test_named_source_and_windows(self):
        documents = list(self.corpus())
        totals = {}
        for cls in (AIMemoryBookKnowledgeProvider, AIMemoryBookRoutedProvider):
            hits = complete = 0
            with tempfile.TemporaryDirectory() as tmp:
                provider = cls()
                provider.prepare(Path(tmp))
                provider.ingest(documents)
                for n, doc in enumerate(documents[::2]):
                    title = doc.content.split()[0]
                    query = f"In {title}, where are emergency rainfall measurements stored?"
                    found, raw = provider.retrieve(query, k=5, user_id="field", filters={"max_tokens": 4096})
                    self.assertLessEqual(len(found), 5)
                    self.assertLessEqual(count_tokens("\n\n".join(d.content for d in found)), 4096)
                    self.assertEqual(len(found), len(raw["selected_source_spans"]))
                    combined = []
                    for d, rec in zip(found, raw["selected_source_spans"]):
                        self.assertEqual(d.user_id, "field")
                        origin = documents[int(d.id)*2].content
                        self.assertEqual(d.content, "\n\n".join(origin[a:b] for a,b in rec["spans"]))
                        if d.id == doc.id:
                            combined.append(d.content)
                    hits += int(any(f"vault {100+n}" in x for x in combined))
                    complete += int(any(f"vault {100+n}" in x and f"code {90-n}" in x for x in combined))
                self.assertFalse(provider.retrieve("Saffron rainfall", user_id="absent")[0])
                self.assertFalse(provider.retrieve("Saffron rainfall", user_id="field",
                                                   filters={"max_tokens": 0})[0])
                totals[cls.name] = {"hits": hits, "connected_context": complete}
        print(json.dumps(totals, sort_keys=True))
        self.assertEqual(totals["ai-memory-book-routed"], {"hits": 6, "connected_context": 6})

    def test_tiny_budget_and_repeated_phrases(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = AIMemoryBookRoutedProvider()
            provider.prepare(Path(tmp))
            original = "航海🌱 Celandine\n" + "passage number seven " * 1000
            provider.ingest([Document("z", original)])
            docs, _ = provider.retrieve("Celandine passage", k=1, filters={"max_tokens": 16})
            self.assertEqual(len(docs), 1)
            self.assertIn(docs[0].content, original)
            self.assertLessEqual(count_tokens(docs[0].content), 16)
            with self.assertRaises(ValueError):
                provider.retrieve("Celandine", filters={"unimplemented": 1})
