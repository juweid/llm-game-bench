"""Factories for instantiating Decision and LLM providers by configured protocol adapter."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from llm_game_bench.agents.llm.config import (
    get_provider_definition,
    load_provider_config,
)
from llm_game_bench.agents.llm.providers.azure_decisions import AzureDecisionProvider
from llm_game_bench.agents.llm.providers.base import DecisionProvider, LLMProvider
from llm_game_bench.agents.llm.providers.gemini_decisions import GeminiDecisionProvider
from llm_game_bench.agents.llm.providers.openai_decisions import OpenAIDecisionProvider
from llm_game_bench.agents.llm.providers.openai_responses import OpenAIResponsesProvider
from llm_game_bench.agents.llm.providers.openrouter_decisions import (
    OpenRouterDecisionProvider,
)


def build_decision_provider(
    provider: str = "bifrost",
    *,
    models_file: str | Path | None = None,
) -> DecisionProvider:
    """Construct a lazy `DecisionProvider` from any built-in or `models.toml` provider."""
    defn = get_provider_definition(provider, models_file=models_file)
    loader = partial(load_provider_config, defn.name, models_file=models_file)

    if defn.decision_api == "openai-decisions":
        return OpenAIDecisionProvider(config_loader=loader)
    if defn.decision_api == "azure-decisions":
        return AzureDecisionProvider(config_loader=loader)
    if defn.decision_api == "gemini-decisions":
        return GeminiDecisionProvider(config_loader=loader)
    if defn.decision_api == "openrouter-decisions":
        return OpenRouterDecisionProvider(config_loader=loader)

    raise ValueError(
        f"Provider '{defn.name}' does not define a `decision_api` adapter. "
        "Configure `decision_api` ('openai-decisions', 'azure-decisions', "
        "'gemini-decisions', or 'openrouter-decisions') in models.toml."
    )


def build_llm_provider(
    provider: str = "bifrost",
    *,
    models_file: str | Path | None = None,
) -> LLMProvider:
    """Construct a lazy `/v1/responses` `LLMProvider` from any built-in or `models.toml` provider."""
    defn = get_provider_definition(provider, models_file=models_file)
    loader = partial(load_provider_config, defn.name, models_file=models_file)

    if defn.llm_api == "openai-responses":
        return OpenAIResponsesProvider(config_loader=loader)

    raise ValueError(
        f"Provider '{defn.name}' does not define an `llm_api` adapter. "
        "Configure `llm_api = \"openai-responses\"` in models.toml."
    )
