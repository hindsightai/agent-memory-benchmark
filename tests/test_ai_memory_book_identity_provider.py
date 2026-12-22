"""Synthetic identifier-first export contracts. No benchmark inputs."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

AVAILABLE = (importlib.util.find_spec("memory_book") is not None
             and importlib.util.find_spec("memory_bench.memory.ai_memory_book_identity") is not None)
if AVAILABLE:
    from memory_bench.memory.ai_memory_book_identity import AIMemoryBookIdentityProvider, _aliases
    from memory_bench.models import Document


@unittest.skipUnless(AVAILABLE, "requires AMB with the AI-Memory-Book identity provider")
class IdentityContracts(unittest.TestCase):
    def test_dense_header(self):
        tags = _aliases("orchard_measurements survey harvest count ripe apples Uses a portable scale.")
        self.assertTrue({"name:orchard measurements", "name:survey", "name:harvest count",
                         "name:ripe apples"} <= tags)
        self.assertFalse({"name:uses", "name:portable scale"} & tags)

    def test_mixed_case_header(self):
        tags = _aliases("drone_charging SkyRing SR charger Uses the greenhouse.")
        self.assertTrue({"name:skyring", "name:sr", "name:charger"} <= tags)

    def test_relation_and_facet(self):
        relay = _aliases("loft_depends_on_battery loft battery night supply Loft requires battery.")
        self.assertIn("name:night supply", relay)
        self.assertNotIn("name:battery", relay)
        grain = _aliases("grain_yield_forecast grain yield grain output Uses last season.")
        self.assertIn("name:grain output", grain)
        self.assertNotIn("name:grain", grain)

    def test_filter_contract(self):
        with TemporaryDirectory() as folder:
            engine = AIMemoryBookIdentityProvider()
            engine.prepare(Path(folder))
            engine.ingest([
                Document("1", "barn_entry GateBolt latch access Uses the west door.", "A", tags=["scope:g"]),
                Document("2", "barn_entry GateBolt latch access Uses the east door.", "A", tags=["scope:e"]),
                Document("3", "barn_entry GateBolt latch access Historical record.", "A", tags=["scope:g"]),
                Document("4", "barn_entry GateBolt latch access Uses the sun roof.", "B", tags=["scope:g"]),
                Document("5", "barn_entry GateBolt latch access Uses another door.", "A",
                         tags=["scope:g", "name:hinge"]),
            ])
            engine.prepare(Path(folder), reset=False)
            filters = {"all": ["scope:g"], "none": ["state:historical"],
                       "narrow_any": [{"resolve": "exact", "tags": ["name:latch access"]}]}
            docs, raw = engine.retrieve("latch access", user_id="A", filters=filters)
            self.assertEqual([d.id for d in docs], ["1"])
            self.assertEqual(raw["selected_source_spans"][0]["document_id"], "1")

    def test_resolve_fuzzy_inside_scope_and_exclude_other_users(self):
        with TemporaryDirectory() as folder:
            engine = AIMemoryBookIdentityProvider()
            engine.prepare(Path(folder))
            engine.ingest([
                Document("1", "Barnaby runs the greenhouse.", "A", tags=["scope:g"]),
                Document("2", "Barnabyx sings.", "A", tags=["scope:b"]),
                Document("3", "Barnaba moves the box.", "B", tags=["scope:g"]),
                Document("4", "Barnabo sings.", "A", tags=["scope:g", "state:historical"]),
            ])
            filters = {"any": [["scope:g"]], "none": ["state:historical"],
                       "narrow_any": [{"resolve": "fuzzy", "tags": ["name:barnab"]}]}
            docs, raw = engine.retrieve("Barnab", user_id="A", filters=filters)
            self.assertEqual([d.id for d in docs], ["1"])
            self.assertEqual(raw["search_query"], "barnaby")
            filters["narrow_any"][0]["resolve"] = "exact"
            docs, raw = engine.retrieve("Barnab", user_id="A", filters=filters)
            self.assertFalse(docs)
            self.assertEqual(raw["search_query"], "Barnab")

    def test_repeated_title_and_grammatical_connector(self):
        self.assertIn("name:atlas", _aliases("atlas_model Atlas Atlas uses a wide spread."))
        tags = _aliases("trail_sign EO edge of woods landmarks Indicates the path.")
        self.assertNotIn("name:of", tags)
        self.assertIn("name:edge of woods", tags)

    def test_numbered_nouns_and_relation_fragments(self):
        tags = _aliases("north_exit NK cobalt platform 12 Platform is outside.")
        self.assertIn("name:platform 12", tags)
        self.assertFalse({"name:platform", "name:12"} & tags)
        relay = _aliases("loft_depends_on_battery loft battery night supply Loft requires battery.")
        self.assertFalse({"name:supply", "name:night", "name:battery"} & relay)

    def test_spelling_resolution(self):
        from memory_bench.memory.ai_memory_book_identity import _one_edit
        self.assertTrue(_one_edit("shelf", "shlef"))
        self.assertTrue(_one_edit("grain", "grains"))
        self.assertTrue(_one_edit("windnow", "window"))
        self.assertTrue(_one_edit("lampshade", "lampshade"))
        self.assertTrue(_one_edit("cobalt", "cobolt"))
        self.assertFalse(_one_edit("cart", "card"))
        self.assertFalse(_one_edit("brake", "brace"))
        self.assertFalse(_one_edit("bee", "bees"))

    def test_multi_subject_limit_and_source_budget(self):
        with TemporaryDirectory() as folder:
            engine = AIMemoryBookIdentityProvider()
            engine.prepare(Path(folder))
            labels = "ruby saffron amber olive jade cobalt violet silver pearl".split()
            engine.ingest([Document(str(i), f"{label} is a tone. " + "Paint. " * 34)
                           for i, label in enumerate(labels)])
            filters = {"narrow_any": [{"tags": ["name:" + label for label in labels]}]}
            docs, raw = engine.retrieve(" ".join(labels), k=10, filters=filters)
            self.assertEqual({d.id for d in docs}, {str(i) for i in range(len(labels))})
            self.assertEqual(raw["native"]["budget_chars"], 8192)
            self.assertGreater(raw["native"]["context_chars"], 2400)
            limited, _ = engine.retrieve(" ".join(labels), k=3, filters=filters)
            self.assertEqual(len(limited), 3)

    def test_compound_relationship_requires_more_than_one_component(self):
        tags = _aliases("kiln_vent_requires_motor vent motor forced draft kiln vent runs at noon.")
        self.assertFalse({"name:vent", "name:kiln", "name:motor"} & tags)
        self.assertIn("name:kiln vent", tags)
        self.assertIn("name:forced draft", tags)
