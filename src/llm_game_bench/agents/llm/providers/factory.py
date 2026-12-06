"""Factory for instantiating a `DecisionProvider` by provider name."""

from __future__ import annotations

from llm_game_bench.agents.llm.config import SUPPORTED_PROVIDERS
from llm_game_bench.agents.llm.providers.base import DecisionProvider
from llm_game_bench.agents.llm.providers.gemini_decisions import GeminiDecisionProvider
from llm_game_bench.agents.llm.providers.openai_decisions import OpenAIDecisionProvider


def build_decision_provider(provider: str = "bifrost") -> DecisionProvider:
    """Construct a lazy `DecisionProvider` for `'bifrost'`, `'openai'`, `'azure'`, or `'gemini'`."""
    name = provider.strip().lower()
    if name in ("bifrost", "openai", "azure"):
        return OpenAIDecisionProvider.for_provider(name)
    if name == "gemini":
        return GeminiDecisionProvider()
    supported = ", ".join(SUPPORTED_PROVIDERS)
    raise ValueError(f"Unknown decision provider '{provider}'. Supported: {supported}")
