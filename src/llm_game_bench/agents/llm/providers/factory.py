"""Factories for instantiating Decision and LLM providers by provider name."""

from __future__ import annotations

from llm_game_bench.agents.llm.config import SUPPORTED_LLM_PROVIDERS, SUPPORTED_PROVIDERS
from llm_game_bench.agents.llm.providers.base import DecisionProvider, LLMProvider
from llm_game_bench.agents.llm.providers.gemini_decisions import GeminiDecisionProvider
from llm_game_bench.agents.llm.providers.openai_decisions import OpenAIDecisionProvider
from llm_game_bench.agents.llm.providers.openai_responses import OpenAIResponsesProvider


def build_decision_provider(provider: str = "bifrost") -> DecisionProvider:
    """Construct a lazy `DecisionProvider` for `'bifrost'`, `'openai'`, `'azure'`, or `'gemini'`."""
    name = provider.strip().lower()
    if name in ("bifrost", "openai", "azure"):
        return OpenAIDecisionProvider.for_provider(name)
    if name == "gemini":
        return GeminiDecisionProvider()
    supported = ", ".join(SUPPORTED_PROVIDERS)
    raise ValueError(f"Unknown decision provider '{provider}'. Supported: {supported}")


def build_llm_provider(provider: str = "bifrost") -> LLMProvider:
    """Construct a lazy `/v1/responses` `LLMProvider` for `'bifrost'`, `'openai'`, or `'azure'`."""
    name = provider.strip().lower()
    if name in ("bifrost", "openai", "azure"):
        return OpenAIResponsesProvider.for_provider(name)
    supported = ", ".join(SUPPORTED_LLM_PROVIDERS)
    raise ValueError(f"Unknown LLM responses provider '{provider}'. Supported: {supported}")
