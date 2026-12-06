"""Configuration, `.env` / `models.toml` loading, and multi-provider model presets."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

SUPPORTED_PROVIDERS: tuple[str, ...] = ("bifrost", "openai", "azure", "gemini")
SUPPORTED_LLM_PROVIDERS: tuple[str, ...] = ("bifrost", "openai", "azure")
DEFAULT_DECISION_PROVIDER = "bifrost"
DEFAULT_DECISION_MODEL = "gemini/gemini-decision-1"
DEFAULT_LLM_PROVIDER = "bifrost"
DEFAULT_LLM_MODEL = ""
DEFAULT_MODELS_FILENAME = "models.toml"


def load_env_if_available() -> None:
    """Load `.env` via python-dotenv when installed (safe no-op otherwise)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


class ProviderConfig(BaseModel):
    """Normalized connection settings for any decision/LLM provider."""

    provider: str
    base_url: str | None = None
    api_key: str
    timeout_s: float = Field(default=30.0, gt=0.0)


def _read_timeout(env_var: str, default: float = 30.0) -> float:
    raw = os.getenv(env_var, "").strip()
    return float(raw) if raw else default


def load_provider_config(provider: str) -> ProviderConfig:
    """Resolve endpoint & credentials for `provider` from environment / `.env`."""
    load_env_if_available()
    name = provider.strip().lower()

    if name == "bifrost":
        base_url = os.getenv("BIFROST_BASE_URL", "").strip()
        if not base_url or "your-bifrost-server" in base_url:
            raise ValueError(
                "BIFROST_BASE_URL is not configured. Set it in `.env` or your environment "
                "(e.g., BIFROST_BASE_URL=http://localhost:8080/v1)."
            )
        api_key = os.getenv("BIFROST_API_KEY", "").strip() or "dummy"
        return ProviderConfig(
            provider="bifrost",
            base_url=base_url,
            api_key=api_key,
            timeout_s=_read_timeout("BIFROST_TIMEOUT_S"),
        )

    if name == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not configured. Set it in `.env` or your environment.")
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        return ProviderConfig(
            provider="openai",
            base_url=base_url,
            api_key=api_key,
            timeout_s=_read_timeout("OPENAI_TIMEOUT_S"),
        )

    if name == "azure":
        base_url = os.getenv("AZURE_OPENAI_BASE_URL", "").strip()
        if not base_url or "your-resource" in base_url:
            raise ValueError(
                "AZURE_OPENAI_BASE_URL is not configured. Set it in `.env` "
                "(e.g., https://<resource>.openai.azure.com/openai/v1/)."
            )
        api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "AZURE_OPENAI_API_KEY is not configured. Set it in `.env` or your environment."
            )
        return ProviderConfig(
            provider="azure",
            base_url=base_url,
            api_key=api_key,
            timeout_s=_read_timeout("AZURE_OPENAI_TIMEOUT_S"),
        )

    if name == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured. Set it in `.env` or your environment.")
        base_url = os.getenv("GEMINI_BASE_URL", "").strip() or None
        return ProviderConfig(
            provider="gemini",
            base_url=base_url,
            api_key=api_key,
            timeout_s=_read_timeout("GEMINI_TIMEOUT_S"),
        )

    supported = ", ".join(SUPPORTED_PROVIDERS)
    raise ValueError(f"Unknown decision provider '{provider}'. Supported: {supported}")


@dataclass(frozen=True)
class DecisionModelPreset:
    """Named preset mapping a short CLI alias to a `(provider, model)` pair."""

    alias: str
    display_name: str
    provider: str
    model: str
    description: str = ""
    supports_images: bool | None = None


BUILTIN_DECISION_PRESETS: tuple[DecisionModelPreset, ...] = (
    DecisionModelPreset(
        alias="decision-gemini",
        display_name="Decision (gemini-decision-1 via Bifrost)",
        provider="bifrost",
        model="gemini/gemini-decision-1",
        description="Google Gemini Decision 1 via Bifrost /v1/decisions.",
        supports_images=True,
    ),
    DecisionModelPreset(
        alias="decision-gemini-direct",
        display_name="Decision (gemini-decision-1 direct)",
        provider="gemini",
        model="gemini-decision-1",
        description="Google Gemini Decision 1 directly via google-genai /v1beta/decisions.",
        supports_images=True,
    ),
)


def default_decision_provider() -> str:
    """Return the default decision provider from `.env` or `'bifrost'`."""
    load_env_if_available()
    raw = os.getenv("DEFAULT_DECISION_PROVIDER", "").strip().lower()
    return raw if raw in SUPPORTED_PROVIDERS else DEFAULT_DECISION_PROVIDER


def default_decision_model(provider: str | None = None) -> str:
    """Return a sensible default model for `provider`."""
    load_env_if_available()
    prov = (provider or default_decision_provider()).strip().lower()
    if prov == "bifrost":
        return os.getenv("BIFROST_DECISION_MODEL", "").strip() or DEFAULT_DECISION_MODEL
    if prov == "gemini":
        return "gemini-decision-1"
    if prov == "openai":
        return os.getenv("OPENAI_DECISION_MODEL", "").strip()
    if prov == "azure":
        return os.getenv("AZURE_DECISION_MODEL", "").strip()
    return DEFAULT_DECISION_MODEL


def _load_toml_presets(path: Path) -> list[DecisionModelPreset]:
    if not path.is_file():
        return []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    section = data.get("decision")
    if not isinstance(section, dict):
        return []

    loaded: list[DecisionModelPreset] = []
    for alias, cfg in section.items():
        if not isinstance(cfg, dict):
            continue
        model = str(cfg.get("model", "")).strip()
        if not model:
            continue
        provider = str(cfg.get("provider", DEFAULT_DECISION_PROVIDER)).strip().lower()
        short_label = model.split("/")[-1]
        display_name = str(cfg.get("display_name", "")).strip() or (
            f"Decision ({short_label} via {provider})"
        )
        description = str(cfg.get("description", "")).strip() or (
            f"Decision model '{model}' via {provider}."
        )
        raw_supports_images = cfg.get("supports_images")
        supports_images = (
            raw_supports_images if isinstance(raw_supports_images, bool) else None
        )
        loaded.append(
            DecisionModelPreset(
                alias=str(alias).strip(),
                display_name=display_name,
                provider=provider,
                model=model,
                description=description,
                supports_images=supports_images,
            )
        )
    return loaded


def load_decision_presets(models_file: str | Path | None = None) -> list[DecisionModelPreset]:
    """Build ordered decision model presets from built-ins, `models.toml`, and `.env`."""
    load_env_if_available()
    presets_by_alias: dict[str, DecisionModelPreset] = {
        p.alias: p for p in BUILTIN_DECISION_PRESETS
    }

    # 1. Optional models.toml (explicit path, env var, or ./models.toml)
    toml_path = (
        Path(models_file)
        if models_file is not None
        else Path(os.getenv("LLM_GAME_BENCH_MODELS_FILE", DEFAULT_MODELS_FILENAME))
    )
    for preset in _load_toml_presets(toml_path):
        existing = presets_by_alias.get(preset.alias)
        if (
            preset.supports_images is None
            and existing is not None
            and existing.provider == preset.provider
            and existing.model == preset.model
            and existing.supports_images is not None
        ):
            preset = DecisionModelPreset(
                alias=preset.alias,
                display_name=preset.display_name,
                provider=preset.provider,
                model=preset.model,
                description=preset.description,
                supports_images=existing.supports_images,
            )
        presets_by_alias[preset.alias] = preset

    # 2. Optional Bifrost comma-separated shorthand in `.env`
    raw = os.getenv("BIFROST_DECISION_MODELS", "").strip()
    if raw:
        for idx, entry in enumerate(item.strip() for item in raw.split(",") if item.strip()):
            if "=" in entry:
                alias, model = (part.strip() for part in entry.split("=", 1))
            else:
                model = entry
                slug = model.split("/")[-1].lower().replace("_", "-").replace(" ", "-")
                alias = f"decision-{slug}" if slug else f"decision-{idx + 1}"
            if not alias or not model:
                continue
            short_label = model.split("/")[-1]
            presets_by_alias[alias] = DecisionModelPreset(
                alias=alias,
                display_name=f"Decision ({short_label} via bifrost)",
                provider="bifrost",
                model=model,
                description=f"Decision model '{model}' via Bifrost /v1/decisions.",
            )

    # Ensure configured BIFROST_DECISION_MODEL is always present for Bifrost selection
    bifrost_default = default_decision_model("bifrost")
    if not any(
        p.provider == "bifrost" and p.model == bifrost_default
        for p in presets_by_alias.values()
    ):
        short_label = bifrost_default.split("/")[-1]
        presets_by_alias["decision-default"] = DecisionModelPreset(
            alias="decision-default",
            display_name=f"Decision ({short_label} via bifrost)",
            provider="bifrost",
            model=bifrost_default,
            description=f"Default decision model '{bifrost_default}' from BIFROST_DECISION_MODEL.",
        )

    return list(presets_by_alias.values())


@dataclass(frozen=True)
class LLMModelPreset:
    """Named preset for a generative/reasoning `/v1/responses` LLM."""

    alias: str
    display_name: str
    provider: str
    model: str
    description: str = ""
    supports_images: bool | None = None
    supports_reasoning: bool | None = None
    reasoning_efforts: tuple[str, ...] = ()
    supports_structured_output: bool = True


def default_llm_provider() -> str:
    """Return the default LLM provider from `.env` or `'bifrost'`."""
    load_env_if_available()
    raw = os.getenv("DEFAULT_LLM_PROVIDER", "").strip().lower()
    return raw if raw in SUPPORTED_LLM_PROVIDERS else DEFAULT_LLM_PROVIDER


def default_llm_model(provider: str | None = None) -> str:
    """Return a sensible default `/v1/responses` model for `provider`."""
    load_env_if_available()
    prov = (provider or default_llm_provider()).strip().lower()
    if prov == "bifrost":
        return os.getenv("BIFROST_LLM_MODEL", "").strip() or DEFAULT_LLM_MODEL
    if prov == "openai":
        return os.getenv("OPENAI_LLM_MODEL", "").strip()
    if prov == "azure":
        return os.getenv("AZURE_LLM_MODEL", "").strip()
    return DEFAULT_LLM_MODEL


def _load_toml_llm_presets(path: Path) -> list[LLMModelPreset]:
    if not path.is_file():
        return []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    section = data.get("llm")
    if not isinstance(section, dict):
        return []

    loaded: list[LLMModelPreset] = []
    for alias, cfg in section.items():
        if not isinstance(cfg, dict):
            continue
        model = str(cfg.get("model", "")).strip()
        if not model:
            continue
        provider = str(cfg.get("provider", DEFAULT_LLM_PROVIDER)).strip().lower()
        short_label = model.split("/")[-1]
        display_name = str(cfg.get("display_name", "")).strip() or (
            f"LLM ({short_label} via {provider})"
        )
        description = str(cfg.get("description", "")).strip() or (
            f"Generative/reasoning LLM '{model}' via {provider}."
        )
        raw_images = cfg.get("supports_images")
        supports_images = raw_images if isinstance(raw_images, bool) else None
        raw_reasoning = cfg.get("supports_reasoning")
        supports_reasoning = raw_reasoning if isinstance(raw_reasoning, bool) else None
        raw_efforts = cfg.get("reasoning_efforts")
        efforts = (
            tuple(str(e).strip().lower() for e in raw_efforts if str(e).strip())
            if isinstance(raw_efforts, list)
            else ()
        )
        raw_struct = cfg.get("supports_structured_output")
        supports_structured_output = (
            raw_struct if isinstance(raw_struct, bool) else True
        )
        loaded.append(
            LLMModelPreset(
                alias=str(alias).strip(),
                display_name=display_name,
                provider=provider,
                model=model,
                description=description,
                supports_images=supports_images,
                supports_reasoning=supports_reasoning,
                reasoning_efforts=efforts,
                supports_structured_output=supports_structured_output,
            )
        )
    return loaded


def load_llm_presets(models_file: str | Path | None = None) -> list[LLMModelPreset]:
    """Build ordered `/v1/responses` LLM presets from `models.toml` and `.env`."""
    load_env_if_available()
    presets_by_alias: dict[str, LLMModelPreset] = {}

    toml_path = (
        Path(models_file)
        if models_file is not None
        else Path(os.getenv("LLM_GAME_BENCH_MODELS_FILE", DEFAULT_MODELS_FILENAME))
    )
    for preset in _load_toml_llm_presets(toml_path):
        presets_by_alias[preset.alias] = preset

    raw = os.getenv("BIFROST_LLM_MODELS", "").strip()
    if raw:
        for idx, entry in enumerate(item.strip() for item in raw.split(",") if item.strip()):
            if "=" in entry:
                alias, model = (part.strip() for part in entry.split("=", 1))
            else:
                model = entry
                slug = model.split("/")[-1].lower().replace("_", "-").replace(" ", "-")
                alias = f"llm-{slug}" if slug else f"llm-{idx + 1}"
            if not alias or not model:
                continue
            short_label = model.split("/")[-1]
            presets_by_alias[alias] = LLMModelPreset(
                alias=alias,
                display_name=f"LLM ({short_label} via bifrost)",
                provider="bifrost",
                model=model,
                description=f"LLM '{model}' via Bifrost /v1/responses.",
            )

    bifrost_default = default_llm_model("bifrost")
    if bifrost_default and not any(
        p.provider == "bifrost" and p.model == bifrost_default
        for p in presets_by_alias.values()
    ):
        short_label = bifrost_default.split("/")[-1]
        presets_by_alias["llm-default"] = LLMModelPreset(
            alias="llm-default",
            display_name=f"LLM ({short_label} via bifrost)",
            provider="bifrost",
            model=bifrost_default,
            description=f"Default LLM '{bifrost_default}' from BIFROST_LLM_MODEL.",
        )

    return list(presets_by_alias.values())


def resolve_llm_preset(
    presets: list[LLMModelPreset],
    provider: str,
    model: str,
) -> LLMModelPreset | None:
    """Return the matching `LLMModelPreset` for `(provider, model)`, or `None`."""
    prov = provider.strip().lower()
    mod = model.strip()
    for preset in presets:
        if preset.provider == prov and preset.model == mod:
            return preset
    return None


def resolve_preset_supports_images(
    presets: list[DecisionModelPreset] | list[LLMModelPreset],
    provider: str,
    model: str,
) -> bool | None:
    """Return configured `supports_images` flag for `(provider, model)`, or `None` if unknown."""
    prov = provider.strip().lower()
    mod = model.strip()
    for preset in presets:
        if preset.provider == prov and preset.model == mod:
            return preset.supports_images
    return None


def parse_agent_spec(raw_spec: str) -> tuple[str, dict[str, Any]]:
    """Parse an agent spec string into `(registered_agent_name, extra_kwargs)`.

    Supported forms:
      - `'expectimax-2048'` -> `('expectimax-2048', {})`
      - `'decision-gemini'` -> `('decision-gemini', {})`
      - `'decision:gemini/gemini-decision-1'` -> `('decision', {'model': 'gemini/gemini-decision-1'})`
      - `'decision:openai:gpt-6-luna'` -> `('decision', {'provider_name': 'openai', 'model': 'gpt-6-luna'})`
    """
    if ":" not in raw_spec:
        return raw_spec, {}
    agent_name, rest = raw_spec.split(":", 1)
    agent_name = agent_name.strip()
    rest = rest.strip()
    if not agent_name or not rest:
        raise ValueError(
            f"Invalid parameterized agent spec '{raw_spec}'. "
            "Expected '<agent>:<model>' or '<agent>:<provider>:<model>'."
        )

    if ":" in rest:
        maybe_provider, maybe_model = rest.split(":", 1)
        if maybe_provider.strip().lower() in SUPPORTED_PROVIDERS and maybe_model.strip():
            return agent_name, {
                "provider_name": maybe_provider.strip().lower(),
                "model": maybe_model.strip(),
            }

    return agent_name, {"model": rest}
