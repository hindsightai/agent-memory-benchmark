"""Synthetic checks for optional short subject headings."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

AVAILABLE = (importlib.util.find_spec("memory_book") is not None
             and importlib.util.find_spec("memory_bench.memory.ai_memory_book_tagged") is not None)
if AVAILABLE:
    from memory_bench.memory.ai_memory_book_subject import AIMemoryBookSubjectProvider, _heading_names
    from memory_bench.models import Document


@unittest.skipUnless(AVAILABLE, "requires AMB with AI-Memory-Book tagged installed")
class HeadingContracts(unittest.TestCase):
    def test_structured_alias_runs(self):
        self.assertIn("name:orange gate", _heading_names("loom_pilot Orange Gate runs packaging."))
        self.assertIn("name:torch", _heading_names("loom_pilot torch Loom Pilot is used daily."))
        self.assertIn("name:salt path", _heading_names("loom_pilot zen / salt-path: packaging."))

    def test_mentions_after_clause_boundaries(self):
        self.assertFalse(_heading_names("loom_pilot requires Orange Gate for packaging."))
        self.assertFalse(_heading_names("loom_pilot: linked to salt-path."))
        # An ambiguous heading may infer a false alias before a predicate.
        self.assertIn("name:blue", _heading_names("loom_pilot blue is the color of the latch."))

    def test_caller_overrides_and_scope(self):
        provider = AIMemoryBookSubjectProvider()
        with TemporaryDirectory() as folder:
            provider.prepare(Path(folder))
            provider.ingest([
                Document("1", "loom_pilot torch Loom Pilot is active.", tags=["scope:a"]),
                Document("2", "loom_pilot torch Loom Pilot is active.", tags=["scope:b"]),
                Document("3", "loom_pilot torch Loom Pilot is active.", tags=["scope:a", "name:coil"]),
                Document("4", "loom_pilot torch Loom Pilot was replaced.", tags=["scope:a"]),
            ])
            provider.prepare(Path(folder), reset=False)
            docs, raw = provider.retrieve("torch", filters={"all":["name:torch", "scope:a"],
                                                            "none":["state:historical"]})
            self.assertEqual([d.id for d in docs], ["1"])
            self.assertEqual(raw["retained_count"], 1)
