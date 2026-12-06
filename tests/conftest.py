"""Pytest configuration isolating tests with a self-contained provider fixture."""

from __future__ import annotations

from pathlib import Path

import pytest

_TEST_MODELS_TOML = """
[providers.bifrost]
display_name = "Bifrost Gateway"
decision_api = "openai-decisions"
llm_api = "openai-responses"
base_url_env = "BIFROST_BASE_URL"
base_url_required = true
api_key_env = "BIFROST_API_KEY"
allow_dummy_api_key = true
default_decision_model = "gemini/gemini-decision-1"

[providers.openai]
display_name = "OpenAI"
decision_api = "openai-decisions"
llm_api = "openai-responses"
base_url_env = "OPENAI_BASE_URL"
api_key_env = "OPENAI_API_KEY"

[providers.azure]
display_name = "Azure AI Foundry"
decision_api = "openai-decisions"
llm_api = "openai-responses"
base_url_env = "AZURE_OPENAI_BASE_URL"
base_url_required = true
api_key_env = "AZURE_OPENAI_API_KEY"

[providers.azure-systemone]
display_name = "Azure SystemOne"
decision_api = "azure-decisions"
base_url_env = "AZURE_SYSTEMONE_URL"
base_url_required = true
api_key_env = "AZURE_SYSTEMONE_API_KEY"
default_decision_model = "Microsoft-Decision-1.1"

[providers.gemini]
display_name = "Google Gemini"
decision_api = "gemini-decisions"
api_key_env = "GEMINI_API_KEY"
default_decision_model = "gemini-decision-1"
""".strip()


@pytest.fixture(autouse=True)
def _isolate_models_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point tests at a deterministic temporary `models.toml` unless overridden."""
    models_file = tmp_path / "_test_models.toml"
    models_file.write_text(_TEST_MODELS_TOML, encoding="utf-8")
    monkeypatch.setenv("LLM_GAME_BENCH_MODELS_FILE", str(models_file))
