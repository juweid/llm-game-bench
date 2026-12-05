"""Configuration, `.env` loading, and model presets for Bifrost LLM / Decision agents."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_DECISION_MODEL = "gemini/gemini-decision-1"


def load_env_if_available() -> None:
    """Load `.env` via python-dotenv when installed (safe no-op otherwise)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


class BifrostConfig(BaseModel):
    """Connection settings for a Bifrost OpenAI-compatible gateway."""

    base_url: str
    api_key: str = "dummy"
    timeout_s: float = Field(default=30.0, gt=0.0)

    @classmethod
    def from_env(cls) -> BifrostConfig:
        load_env_if_available()
        base_url = os.getenv("BIFROST_BASE_URL", "").strip()
        if not base_url or "your-bifrost-server" in base_url:
            raise ValueError(
                "BIFROST_BASE_URL is not configured. Set it in `.env` or your environment "
                "(e.g., BIFROST_BASE_URL=http://localhost:8080/v1)."
            )
        api_key = os.getenv("BIFROST_API_KEY", "").strip() or "dummy"
        timeout_raw = os.getenv("BIFROST_TIMEOUT_S", "30.0").strip()
        timeout_s = float(timeout_raw) if timeout_raw else 30.0
        return cls(base_url=base_url, api_key=api_key, timeout_s=timeout_s)


@dataclass(frozen=True)
class DecisionModelPreset:
    """Named preset mapping a short CLI alias to a Bifrost decision model string."""

    alias: str
    display_name: str
    model: str
    description: str = ""


BUILTIN_DECISION_PRESETS: tuple[DecisionModelPreset, ...] = (
    DecisionModelPreset(
        alias="decision-gemini",
        display_name="Decision (gemini-decision-1)",
        model="gemini/gemini-decision-1",
        description="Google Gemini Decision 1 via Bifrost /v1/decisions.",
    ),
)


def default_decision_model() -> str:
    """Return the default Bifrost decision model from `.env` or fallback."""
    load_env_if_available()
    return os.getenv("BIFROST_DECISION_MODEL", "").strip() or DEFAULT_DECISION_MODEL


def load_decision_presets() -> list[DecisionModelPreset]:
    """Build the ordered list of decision model presets from built-ins + `.env`.

    Users can add or override presets via `BIFROST_DECISION_MODELS` in `.env`, using
    comma-separated `alias=model` or plain `model` entries, e.g.:
        BIFROST_DECISION_MODELS=decision-gemini=gemini/gemini-decision-1,decision-luna=azure/gpt-6-luna
    """
    load_env_if_available()
    presets_by_alias: dict[str, DecisionModelPreset] = {
        p.alias: p for p in BUILTIN_DECISION_PRESETS
    }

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
                display_name=f"Decision ({short_label})",
                model=model,
                description=f"Decision model '{model}' via Bifrost /v1/decisions.",
            )

    # Ensure the user's configured BIFROST_DECISION_MODEL is also easy to pick in UI lists
    configured_default = default_decision_model()
    if not any(p.model == configured_default for p in presets_by_alias.values()):
        short_label = configured_default.split("/")[-1]
        presets_by_alias["decision-default"] = DecisionModelPreset(
            alias="decision-default",
            display_name=f"Decision ({short_label})",
            model=configured_default,
            description=f"Default decision model '{configured_default}' from BIFROST_DECISION_MODEL.",
        )

    return list(presets_by_alias.values())


def parse_agent_spec(raw_spec: str) -> tuple[str, dict[str, Any]]:
    """Parse an agent spec string such as `'decision:gemini/gemini-decision-1'`.

    Returns `(registered_agent_name, extra_kwargs)`.
    Plain agent names like `'expectimax-2048'` or `'decision-gemini'` pass through unchanged.
    """
    if ":" not in raw_spec:
        return raw_spec, {}
    agent_name, model = raw_spec.split(":", 1)
    agent_name = agent_name.strip()
    model = model.strip()
    if not agent_name or not model:
        raise ValueError(
            f"Invalid parameterized agent spec '{raw_spec}'. Expected '<agent>:<model>'."
        )
    return agent_name, {"model": model}
