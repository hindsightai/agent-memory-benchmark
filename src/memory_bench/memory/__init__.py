from .base import MemoryProvider
from .ai_memory_book_identity import AIMemoryBookIdentityProvider
from .ai_memory_book_passage import AIMemoryBookPassageProvider
from .ai_memory_book_sections import AIMemoryBookSectionsProvider
from .ai_memory_book_sections_v2 import AIMemoryBookSectionsV2Provider
from .ai_memory_book_sections_guarded import AIMemoryBookSectionsGuardedProvider
from .ai_memory_book_heading import AIMemoryBookHeadingProvider
from .ai_memory_book_sections_batched import AIMemoryBookSectionsBatchedProvider
from .ai_memory_book_subject import AIMemoryBookSubjectProvider
from .ai_memory_book_routed import AIMemoryBookRoutedProvider
from .ai_memory_book_tagged import AIMemoryBookTaggedProvider
from .ai_memory_book import AIMemoryBookProvider, AIMemoryBookKnowledgeProvider
from .bm25 import BM25MemoryProvider
from .cognee import CogneeMemoryProvider
from .hindsight import HindsightCloudMemoryProvider, HindsightHTTPMemoryProvider, HindsightMemoryProvider
from .hindsight_knowledge import HindsightKnowledgeMemoryProvider
from .hindsight_support import HindsightSupportKnowledgeProvider, HindsightSupportLinkedProvider, HindsightSupportMemoryProvider
from .mastra import MastraMemoryProvider
from .mastra_om import MastraOMMemoryProvider
from .mem0 import Mem0MemoryProvider
from .mem0_cloud import Mem0CloudMemoryProvider
from .hybrid_search import HybridSearchMemoryProvider
from .ogham import OghamMemoryProvider
from .supermemory import SupermemoryMemoryProvider
from .none import NoMemoryProvider
from .hscoding import HsCodingProvider
from .claude_memory import (ClaudeStockHindsightProvider, ClaudeStockProvider, HermesHindsightProvider,
                            HermesHindsightLookupProvider, HermesHindsightRecall2kProvider,
                            HermesHindsightSyncRetainProvider, HermesHindsightTunedProvider, HermesHybridProvider,
                            HermesInjectProvider, HermesDefaultProvider, HermesNoneProvider,
                            HermesRawlogHsProvider, HermesRawlogLogProvider, HermesRawlogProvider)

REGISTRY: dict[str, type[MemoryProvider]] = {
    "ai-memory-book-tagged": AIMemoryBookTaggedProvider,
    "ai-memory-book-routed": AIMemoryBookRoutedProvider,
    "ai-memory-book-passage": AIMemoryBookPassageProvider,
    "ai-memory-book-sections": AIMemoryBookSectionsProvider,
    "ai-memory-book-sections-v2": AIMemoryBookSectionsV2Provider,
    "ai-memory-book-sections-guarded": AIMemoryBookSectionsGuardedProvider,
    "ai-memory-book-heading": AIMemoryBookHeadingProvider,
    "ai-memory-book-sections-batched": AIMemoryBookSectionsBatchedProvider,
    "ai-memory-book-subject": AIMemoryBookSubjectProvider,
    "ai-memory-book-identity": AIMemoryBookIdentityProvider,
    "ai-memory-book": AIMemoryBookProvider,
    "ai-memory-book-knowledge": AIMemoryBookKnowledgeProvider,
    "vanilla": NoMemoryProvider,
    "hindsight-coding": HsCodingProvider,
    "claude-stock": ClaudeStockProvider,
    "claude-stock-hindsight": ClaudeStockHindsightProvider,
    "hermes-hindsight": HermesHindsightProvider,
    "hermes-none": HermesNoneProvider,
    "hermes-rawlog": HermesRawlogProvider,
    "hermes-rawlog-log": HermesRawlogLogProvider,
    "hermes-rawlog-hs": HermesRawlogHsProvider,
    "hermes-default": HermesDefaultProvider,
    "hermes-inject": HermesInjectProvider,
    "hermes-hybrid": HermesHybridProvider,
    "hermes-hindsight-tuned": HermesHindsightTunedProvider,
    "hermes-hindsight-lookup": HermesHindsightLookupProvider,
    "hermes-hindsight-syncretain": HermesHindsightSyncRetainProvider,
    "hermes-hindsight-recall2k": HermesHindsightRecall2kProvider,
    "bm25": BM25MemoryProvider,
    "cognee": CogneeMemoryProvider,
    "hindsight": HindsightMemoryProvider,
    "hindsight-cloud": HindsightCloudMemoryProvider,
    "hindsight-http": HindsightHTTPMemoryProvider,
    "hindsight-knowledge": HindsightKnowledgeMemoryProvider,
    "hindsight-support-memory": HindsightSupportMemoryProvider,
    "hindsight-support-knowledge": HindsightSupportKnowledgeProvider,
    "hindsight-support-linked": HindsightSupportLinkedProvider,

    "mastra": MastraMemoryProvider,
    "mastra-om": MastraOMMemoryProvider,
    "mem0": Mem0MemoryProvider,
    "mem0-cloud": Mem0CloudMemoryProvider,
    "ogham": OghamMemoryProvider,
    "qdrant": HybridSearchMemoryProvider,
    "supermemory": SupermemoryMemoryProvider,
}
# legacy aliases (docs/scripts used these); canonical names above
REGISTRY["none"] = NoMemoryProvider
REGISTRY["hscoding"] = HsCodingProvider


def get_memory_provider(name: str) -> MemoryProvider:
    if name not in REGISTRY:
        raise ValueError(f"Unknown memory provider: '{name}'. Available: {list(REGISTRY)}")
    return REGISTRY[name]()
