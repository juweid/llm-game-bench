"""Configuration, `.env` / `models.toml` loading, configurable providers, and model presets."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

type DecisionAPIKind = Literal[
    "openai-decisions",
    "azure-decisions",
    "gemini-decisions",
    "openrouter-decisions",
]
type LLMAPIKind = Literal["openai-responses"]

DECISION_API_KINDS: tuple[DecisionAPIKind, ...] = (
    "openai-decisions",
    "azure-decisions",
    "gemini-decisions",
    "openrouter-decisions",
)
LLM_API_KINDS: tuple[LLMAPIKind, ...] = ("openai-responses",)

DEFAULT_DECISION_PROVIDER = "bifrost"
DEFAULT_DECISION_MODEL = "gemini/gemini-decision-1"
DEFAULT_LLM_PROVIDER = "bifrost"
DEFAULT_LLM_MODEL = ""
DEFAULT_MODELS_FILENAME = "models.toml"
EXAMPLE_MODELS_FILENAME = "models.example.toml"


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


@dataclass(frozen=True)
class ProviderDefinition:
    """Declarative provider instance mapping a name to protocol adapters and env settings."""

    name: str
    display_name: str
    decision_api: DecisionAPIKind | None = None
    llm_api: LLMAPIKind | None = None
    base_url: str | None = None
    base_url_env: str | None = None
    fallback_base_url_env: str | None = None
    fallback_base_url_contains: str | None = None
    base_url_required: bool = False
    api_key_env: str | None = None
    fallback_api_key_env: str | None = None
    allow_dummy_api_key: bool = False
    timeout_env: str | None = None
    fallback_timeout_env: str | None = None
    timeout_s: float = 30.0
    default_decision_model: str = ""
    default_decision_model_env: str | None = None
    default_llm_model: str = ""
    default_llm_model_env: str | None = None
    enabled: bool = True


def _resolve_models_path(models_file: str | Path | None = None) -> Path:
    if models_file is not None:
        return Path(models_file)
    env_path = os.getenv("LLM_GAME_BENCH_MODELS_FILE", "").strip()
    if env_path:
        return Path(env_path)
    primary = Path(DEFAULT_MODELS_FILENAME)
    if primary.is_file():
        return primary
    example = Path(EXAMPLE_MODELS_FILENAME)
    if example.is_file():
        return example
    return primary


def _read_timeout(env_var: str | None, default: float = 30.0) -> float:
    if not env_var:
        return default
    raw = os.getenv(env_var, "").strip()
    return float(raw) if raw else default


def _optional_str(cfg: dict[str, Any], key: str, current: str | None = None) -> str | None:
    if key not in cfg:
        return current
    raw = str(cfg[key]).strip()
    return raw or None


def _parse_provider_entry(
    name: str,
    cfg: dict[str, Any],
    existing: ProviderDefinition | None,
) -> ProviderDefinition:
    norm_name = name.strip().lower()
    base = existing or ProviderDefinition(
        name=norm_name,
        display_name=norm_name.replace("-", " ").replace("_", " ").title(),
    )

    decision_api = base.decision_api
    if "decision_api" in cfg:
        raw_dec = str(cfg["decision_api"]).strip().lower()
        if not raw_dec or raw_dec == "none":
            decision_api = None
        elif raw_dec in DECISION_API_KINDS:
            decision_api = raw_dec  # type: ignore[assignment]
        else:
            allowed = ", ".join(DECISION_API_KINDS)
            raise ValueError(
                f"Provider '{norm_name}' has invalid decision_api={raw_dec!r}. Allowed: {allowed}"
            )

    llm_api = base.llm_api
    if "llm_api" in cfg:
        raw_llm = str(cfg["llm_api"]).strip().lower()
        if not raw_llm or raw_llm == "none":
            llm_api = None
        elif raw_llm in LLM_API_KINDS:
            llm_api = raw_llm  # type: ignore[assignment]
        else:
            allowed = ", ".join(LLM_API_KINDS)
            raise ValueError(
                f"Provider '{norm_name}' has invalid llm_api={raw_llm!r}. Allowed: {allowed}"
            )

    base_url = _optional_str(cfg, "base_url", base.base_url)
    base_url_env = _optional_str(cfg, "base_url_env", base.base_url_env)
    fallback_base_url_env = _optional_str(
        cfg, "fallback_base_url_env", base.fallback_base_url_env
    )
    fallback_base_url_contains = _optional_str(
        cfg, "fallback_base_url_contains", base.fallback_base_url_contains
    )
    api_key_env = _optional_str(cfg, "api_key_env", base.api_key_env)
    fallback_api_key_env = _optional_str(
        cfg, "fallback_api_key_env", base.fallback_api_key_env
    )
    timeout_env = _optional_str(cfg, "timeout_env", base.timeout_env)
    fallback_timeout_env = _optional_str(
        cfg, "fallback_timeout_env", base.fallback_timeout_env
    )

    # Custom providers with base_url_env (and no static base_url) require the URL by default
    base_url_required = base.base_url_required
    if "base_url_required" in cfg and isinstance(cfg["base_url_required"], bool):
        base_url_required = cfg["base_url_required"]

    timeout_s = base.timeout_s
    if "timeout_s" in cfg and isinstance(cfg["timeout_s"], (int, float)):
        timeout_s = float(cfg["timeout_s"])

    enabled = base.enabled
    if "enabled" in cfg and isinstance(cfg["enabled"], bool):
        enabled = cfg["enabled"]

    allow_dummy = base.allow_dummy_api_key
    if "allow_dummy_api_key" in cfg and isinstance(cfg["allow_dummy_api_key"], bool):
        allow_dummy = cfg["allow_dummy_api_key"]

    display_name = (
        str(cfg["display_name"]).strip()
        if "display_name" in cfg and str(cfg["display_name"]).strip()
        else base.display_name
    )

    return replace(
        base,
        name=norm_name,
        display_name=display_name,
        decision_api=decision_api,
        llm_api=llm_api,
        base_url=base_url,
        base_url_env=base_url_env,
        fallback_base_url_env=fallback_base_url_env,
        fallback_base_url_contains=fallback_base_url_contains,
        base_url_required=base_url_required,
        api_key_env=api_key_env,
        fallback_api_key_env=fallback_api_key_env,
        allow_dummy_api_key=allow_dummy,
        timeout_env=timeout_env,
        fallback_timeout_env=fallback_timeout_env,
        timeout_s=timeout_s,
        default_decision_model=(
            str(cfg["default_decision_model"]).strip()
            if "default_decision_model" in cfg
            else base.default_decision_model
        ),
        default_decision_model_env=_optional_str(
            cfg, "default_decision_model_env", base.default_decision_model_env
        ),
        default_llm_model=(
            str(cfg["default_llm_model"]).strip()
            if "default_llm_model" in cfg
            else base.default_llm_model
        ),
        default_llm_model_env=_optional_str(
            cfg, "default_llm_model_env", base.default_llm_model_env
        ),
        enabled=enabled,
    )


def load_providers(
    models_file: str | Path | None = None,
    *,
    include_disabled: bool = False,
) -> list[ProviderDefinition]:
    """Load `[providers.*]` definitions from `models.toml` (or `models.example.toml` fallback)."""
    load_env_if_available()
    providers_by_name: dict[str, ProviderDefinition] = {}

    toml_path = _resolve_models_path(models_file)
    if toml_path.is_file():
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        section = data.get("providers")
        if isinstance(section, dict):
            for raw_name, cfg in section.items():
                if not isinstance(cfg, dict):
                    continue
                norm = str(raw_name).strip().lower()
                if not norm:
                    continue
                providers_by_name[norm] = _parse_provider_entry(
                    norm, cfg, providers_by_name.get(norm)
                )

    result = list(providers_by_name.values())
    return result if include_disabled else [p for p in result if p.enabled]


def get_provider_definition(
    provider: str,
    *,
    models_file: str | Path | None = None,
) -> ProviderDefinition:
    """Look up a `ProviderDefinition` by name (including disabled built-ins if named)."""
    name = provider.strip().lower()
    providers = load_providers(models_file=models_file, include_disabled=True)
    for defn in providers:
        if defn.name == name:
            return defn
    known = ", ".join(p.name for p in providers)
    raise ValueError(f"Unknown provider '{provider}'. Configured providers: {known}")


def _is_placeholder_url(url: str) -> bool:
    lower = url.lower()
    return "your-bifrost-server" in lower or "your-resource" in lower


def load_provider_config(
    provider: str,
    *,
    models_file: str | Path | None = None,
) -> ProviderConfig:
    """Resolve endpoint & credentials for `provider` from `models.toml` + `.env`."""
    load_env_if_available()
    defn = get_provider_definition(provider, models_file=models_file)

    # Resolve base URL (env var takes precedence over static base_url, then optional fallback env)
    base_url = ""
    if defn.base_url_env:
        base_url = os.getenv(defn.base_url_env, "").strip()
    if not base_url and defn.base_url:
        base_url = defn.base_url.strip()
    if not base_url and defn.fallback_base_url_env:
        fb = os.getenv(defn.fallback_base_url_env, "").strip()
        if fb and (
            not defn.fallback_base_url_contains
            or defn.fallback_base_url_contains.lower() in fb.lower()
        ):
            base_url = fb

    if defn.base_url_required and (not base_url or _is_placeholder_url(base_url)):
        env_hint = defn.base_url_env or f"{defn.name.upper().replace('-', '_')}_BASE_URL"
        raise ValueError(
            f"{env_hint} is not configured for provider '{defn.name}'. "
            "Set it in `.env` or set `base_url` in `models.toml`."
        )

    # Resolve API key from env vars
    api_key = ""
    if defn.api_key_env:
        api_key = os.getenv(defn.api_key_env, "").strip()
    if not api_key and defn.fallback_api_key_env:
        api_key = os.getenv(defn.fallback_api_key_env, "").strip()
    if not api_key:
        if defn.allow_dummy_api_key:
            api_key = "dummy"
        elif defn.api_key_env:
            fb_part = (
                f" (or {defn.fallback_api_key_env})" if defn.fallback_api_key_env else ""
            )
            raise ValueError(
                f"{defn.api_key_env}{fb_part} is not configured for provider '{defn.name}'. "
                "Set it in `.env` or your environment."
            )

    fallback_timeout = _read_timeout(defn.fallback_timeout_env, default=defn.timeout_s)
    timeout_s = _read_timeout(defn.timeout_env, default=fallback_timeout)

    return ProviderConfig(
        provider=defn.name,
        base_url=base_url or None,
        api_key=api_key,
        timeout_s=timeout_s,
    )


def _optional_float(cfg: dict[str, Any], key: str) -> float | None:
    raw = cfg.get(key)
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val >= 0.0 else None
    return None


@dataclass(frozen=True)
class DecisionModelPreset:
    """Named preset mapping a short CLI alias to a `(provider, model)` pair."""

    alias: str
    display_name: str
    provider: str
    model: str
    description: str = ""
    supports_images: bool | None = None
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None


def default_decision_provider(models_file: str | Path | None = None) -> str:
    """Return the default decision provider from `.env` or first enabled decision provider."""
    load_env_if_available()
    enabled = [p.name for p in load_providers(models_file=models_file) if p.decision_api]
    raw = os.getenv("DEFAULT_DECISION_PROVIDER", "").strip().lower()
    if raw and raw in enabled:
        return raw
    if DEFAULT_DECISION_PROVIDER in enabled:
        return DEFAULT_DECISION_PROVIDER
    return enabled[0] if enabled else DEFAULT_DECISION_PROVIDER


def default_decision_model(
    provider: str | None = None,
    *,
    models_file: str | Path | None = None,
) -> str:
    """Return a sensible default decision model for `provider`."""
    load_env_if_available()
    prov = (provider or default_decision_provider(models_file)).strip().lower()
    try:
        defn = get_provider_definition(prov, models_file=models_file)
    except ValueError:
        return DEFAULT_DECISION_MODEL
    if defn.default_decision_model_env:
        env_val = os.getenv(defn.default_decision_model_env, "").strip()
        if env_val:
            return env_val
    return defn.default_decision_model


def _iter_toml_preset_entries(
    section: dict[str, Any],
    prefix: str = "",
) -> list[tuple[str, dict[str, Any]]]:
    """Flatten preset tables, recovering aliases split by unquoted dots (e.g. `[decision.v1.3]`)."""
    entries: list[tuple[str, dict[str, Any]]] = []
    for raw_key, value in section.items():
        if not isinstance(value, dict):
            continue
        key = str(raw_key).strip()
        if not key:
            continue
        alias = f"{prefix}.{key}" if prefix else key
        if "model" in value and not isinstance(value["model"], dict):
            entries.append((alias, value))
        entries.extend(_iter_toml_preset_entries(value, prefix=alias))
    return entries


def _load_toml_presets(path: Path) -> list[DecisionModelPreset]:
    if not path.is_file():
        return []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    section = data.get("decision")
    if not isinstance(section, dict):
        return []

    loaded: list[DecisionModelPreset] = []
    for alias, cfg in _iter_toml_preset_entries(section):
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
        input_cost_per_1m = _optional_float(cfg, "input_cost_per_1m")
        output_cost_per_1m = _optional_float(cfg, "output_cost_per_1m")
        loaded.append(
            DecisionModelPreset(
                alias=str(alias).strip(),
                display_name=display_name,
                provider=provider,
                model=model,
                description=description,
                supports_images=supports_images,
                input_cost_per_1m=input_cost_per_1m,
                output_cost_per_1m=output_cost_per_1m,
            )
        )
    return loaded


def load_decision_presets(models_file: str | Path | None = None) -> list[DecisionModelPreset]:
    """Build ordered decision model presets from `models.toml` and `.env`."""
    load_env_if_available()
    presets_by_alias: dict[str, DecisionModelPreset] = {}

    toml_path = _resolve_models_path(models_file)
    for preset in _load_toml_presets(toml_path):
        presets_by_alias[preset.alias] = preset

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

    bifrost_default = default_decision_model("bifrost", models_file=models_file)
    if bifrost_default and not any(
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
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None


def default_llm_provider(models_file: str | Path | None = None) -> str:
    """Return the default LLM provider from `.env` or first enabled LLM provider."""
    load_env_if_available()
    enabled = [p.name for p in load_providers(models_file=models_file) if p.llm_api]
    raw = os.getenv("DEFAULT_LLM_PROVIDER", "").strip().lower()
    if raw and raw in enabled:
        return raw
    if DEFAULT_LLM_PROVIDER in enabled:
        return DEFAULT_LLM_PROVIDER
    return enabled[0] if enabled else DEFAULT_LLM_PROVIDER


def default_llm_model(
    provider: str | None = None,
    *,
    models_file: str | Path | None = None,
) -> str:
    """Return a sensible default `/v1/responses` model for `provider`."""
    load_env_if_available()
    prov = (provider or default_llm_provider(models_file)).strip().lower()
    try:
        defn = get_provider_definition(prov, models_file=models_file)
    except ValueError:
        return DEFAULT_LLM_MODEL
    if defn.default_llm_model_env:
        env_val = os.getenv(defn.default_llm_model_env, "").strip()
        if env_val:
            return env_val
    return defn.default_llm_model


def _load_toml_llm_presets(path: Path) -> list[LLMModelPreset]:
    if not path.is_file():
        return []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    section = data.get("llm")
    if not isinstance(section, dict):
        return []

    loaded: list[LLMModelPreset] = []
    for alias, cfg in _iter_toml_preset_entries(section):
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
        input_cost_per_1m = _optional_float(cfg, "input_cost_per_1m")
        output_cost_per_1m = _optional_float(cfg, "output_cost_per_1m")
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
                input_cost_per_1m=input_cost_per_1m,
                output_cost_per_1m=output_cost_per_1m,
            )
        )
    return loaded


def load_llm_presets(models_file: str | Path | None = None) -> list[LLMModelPreset]:
    """Build ordered `/v1/responses` LLM presets from `models.toml` and `.env`."""
    load_env_if_available()
    presets_by_alias: dict[str, LLMModelPreset] = {}

    toml_path = _resolve_models_path(models_file)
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

    bifrost_default = default_llm_model("bifrost", models_file=models_file)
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


def resolve_decision_preset(
    presets: list[DecisionModelPreset],
    provider: str,
    model: str,
) -> DecisionModelPreset | None:
    """Return the matching `DecisionModelPreset` for `(provider, model)`, or `None`."""
    prov = provider.strip().lower()
    mod = model.strip()
    for preset in presets:
        if preset.provider == prov and preset.model == mod:
            return preset
    return None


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


def parse_agent_spec(
    raw_spec: str,
    *,
    known_providers: set[str] | frozenset[str] | tuple[str, ...] | None = None,
    models_file: str | Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Parse an agent spec string into `(registered_agent_name, extra_kwargs)`.

    Supported forms:
      - `'expectimax-2048'` -> `('expectimax-2048', {})`
      - `'decision-gemini'` -> `('decision-gemini', {})`
      - `'decision:gemini/gemini-decision-1'` -> `('decision', {'model': 'gemini/gemini-decision-1'})`
      - `'decision:openai:gpt-6-luna'` -> `('decision', {'provider_name': 'openai', 'model': 'gpt-6-luna'})`
      - `'llm:openrouter:openai/gpt-5.4-mini'` -> `('llm', {'provider_name': 'openrouter', 'model': 'openai/gpt-5.4-mini'})`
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
        provider_set = (
            {p.strip().lower() for p in known_providers}
            if known_providers is not None
            else {
                p.name
                for p in load_providers(models_file=models_file, include_disabled=True)
            }
        )
        if maybe_provider.strip().lower() in provider_set and maybe_model.strip():
            return agent_name, {
                "provider_name": maybe_provider.strip().lower(),
                "model": maybe_model.strip(),
            }

    return agent_name, {"model": rest}
