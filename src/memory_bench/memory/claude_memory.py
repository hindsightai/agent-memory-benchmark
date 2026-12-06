"""Claude Code's own memory, as an AMB arm. Agent-side: the memory is files the agent
writes in its container (or the conversation it keeps), so there is nothing to ingest or
retrieve here — the mode that runs the agent picks the arm by provider name. Used by the
`clbench` mode (see `modes/clbench.py`)."""
from .base import MemoryProvider
from ..models import Document


class _AgentSideMemory(MemoryProvider):
    kind = "local"
    provider = "claude-code"
    link = "https://code.claude.com/docs/en/memory"
    concurrency = 3

    def ingest(self, documents: list[Document]) -> None:
        pass

    def retrieve(self, query: str, k: int = 10, user_id: str | None = None,
                 query_timestamp: str | None = None) -> tuple[list[Document], dict | None]:
        return [], None


class ClaudeStockProvider(_AgentSideMemory):
    name = "claude-stock"
    variant = "stock"
    description = "Claude Code as shipped: auto memory on, told each result, nothing added to the prompt."


class ClaudeStockHindsightProvider(_AgentSideMemory):
    name = "claude-stock-hindsight"
    variant = "stock+hindsight-plugin"
    description = "claude-stock plus the Hindsight coding-agents plugin, installed as a user installs it."

class HermesHindsightProvider(_AgentSideMemory):
    name = "hermes-hindsight"
    provider = "hermes"
    link = "https://hindsight.ai/sdks/integrations/hermes"
    variant = "stock-plugin"
    description = "Hermes with the Hindsight plugin, installed and configured as a user does (dolphinbench)."


class HermesHindsightTunedProvider(_AgentSideMemory):
    name = "hermes-hindsight-tuned"
    provider = "hermes"
    variant = "stock-plugin+missions"
    description = "hermes-hindsight with the bank's retain and observations missions set for a help desk."


class HermesHindsightLookupProvider(_AgentSideMemory):
    name = "hermes-hindsight-lookup"
    provider = "hermes"
    variant = "stock-plugin+lookup-preamble"
    description = "hermes-hindsight whose note over recalled memories asks the agent to look up the customer and later updates, as raw log's does."


# Hermes' memory set-ups for the `triage` mode (modes/triage.py), which runs the agent.
class HermesNoneProvider(_AgentSideMemory):
    name = "hermes-none"
    provider = "hermes"
    variant = "none"
    description = "Hermes with no memory: a fresh home for every event."


class HermesDefaultProvider(_AgentSideMemory):
    name = "hermes-default"
    provider = "hermes"
    variant = "builtin"
    description = "Hermes as shipped: built-in notes (MEMORY.md / USER.md) and session search."


class HermesRawlogProvider(_AgentSideMemory):
    name = "hermes-rawlog"
    provider = "hermes"
    variant = "rawlog"
    description = "Hermes searching its raw past sessions, told to search before acting."
