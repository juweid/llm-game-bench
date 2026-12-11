"""OpenAI-compatible Responses API provider (Bifrost, direct OpenAI, and Azure)."""

from __future__ import annotations

import time
from functools import partial
from typing import Any, Callable

from pydantic import JsonValue

from llm_game_bench.agents.llm.config import ProviderConfig, load_provider_config
from llm_game_bench.agents.llm.providers.base import (
    ImagePart,
    LLMRequest,
    LLMResult,
)
from llm_game_bench.agents.llm.providers.openai_decisions import _serialize_openai_input

DEFAULT_RESPONSES_TIMEOUT_S = 120.0


def _read_attr_or_key(obj: object, *names: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return None
    extra: dict[str, Any] = getattr(obj, "model_extra", None) or {}
    for name in names:
        val = getattr(obj, name, None)
        if val is None and name in extra:
            val = extra[name]
        if val is not None:
            return val
    return None


def _read_int(obj: object, *names: str) -> int:
    val = _read_attr_or_key(obj, *names)
    return int(val) if isinstance(val, (int, float)) else 0


def extract_responses_usage(usage: object | None) -> tuple[int, int, int, int]:
    """Extract `(input_tokens, output_tokens, reasoning_tokens, cached_tokens)`."""
    if usage is None:
        return 0, 0, 0, 0

    input_tokens = _read_int(usage, "input_tokens", "prompt_tokens")
    output_tokens = _read_int(usage, "output_tokens", "completion_tokens")

    out_details = _read_attr_or_key(
        usage, "output_tokens_details", "completion_tokens_details"
    )
    reasoning_tokens = _read_int(out_details, "reasoning_tokens")

    in_details = _read_attr_or_key(
        usage, "input_tokens_details", "prompt_tokens_details"
    )
    cached_tokens = _read_int(in_details, "cached_tokens")
    return input_tokens, output_tokens, reasoning_tokens, cached_tokens


def extract_response_text_and_summary(response: object) -> tuple[str, str | None]:
    """Extract output text and optional reasoning summary from an OpenAI `Response`."""
    text = getattr(response, "output_text", None)
    text_parts: list[str] = []
    summary_parts: list[str] = []

    for item in getattr(response, "output", None) or []:
        item_type = _read_attr_or_key(item, "type")
        if item_type == "reasoning":
            for block in _read_attr_or_key(item, "summary") or []:
                s_text = _read_attr_or_key(block, "text")
                if isinstance(s_text, str) and s_text.strip():
                    summary_parts.append(s_text.strip())
        elif item_type == "message" and not text:
            for block in _read_attr_or_key(item, "content") or []:
                b_type = _read_attr_or_key(block, "type")
                if b_type in ("output_text", "text"):
                    b_text = _read_attr_or_key(block, "text")
                    if isinstance(b_text, str) and b_text:
                        text_parts.append(b_text)

    final_text = text if isinstance(text, str) and text else "\n".join(text_parts)
    summary = " ".join(summary_parts).strip() or None
    return final_text, summary


def build_responses_create_kwargs(request: LLMRequest) -> dict[str, Any]:
    """Build keyword arguments for `client.responses.with_raw_response.create(...)`."""
    kwargs: dict[str, Any] = {
        "model": request.model,
        "input": _serialize_openai_input(request.input),
    }
    if request.instructions:
        kwargs["instructions"] = request.instructions

    if request.reasoning_effort is not None or request.reasoning_summary is not None:
        reasoning_cfg: dict[str, Any] = {}
        if request.reasoning_effort is not None:
            reasoning_cfg["effort"] = request.reasoning_effort
        if (
            request.reasoning_summary is not None
            and request.reasoning_effort != "none"
        ):
            reasoning_cfg["summary"] = request.reasoning_summary
        if reasoning_cfg:
            kwargs["reasoning"] = reasoning_cfg

    if request.json_schema is not None:
        kwargs["text"] = {
            "format": {
                "type": "json_schema",
                "name": request.json_schema_name,
                "schema": request.json_schema,
                "strict": True,
            }
        }

    if request.max_output_tokens is not None:
        kwargs["max_output_tokens"] = request.max_output_tokens

    # Reasoning models reject `temperature` when reasoning effort is active
    if request.temperature is not None and request.reasoning_effort in (None, "none"):
        kwargs["temperature"] = request.temperature

    return kwargs


class OpenAIResponsesProvider:
    """Calls `client.responses.create(...)` via the official `openai` SDK.

    Supports Bifrost (`/v1/responses`), direct OpenAI (`OPENAI_API_KEY`),
    and Azure OpenAI / Microsoft Foundry OpenAI-compatible v1 endpoints.
    """

    def __init__(
        self,
        *,
        config: ProviderConfig | None = None,
        config_loader: Callable[[], ProviderConfig] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_RESPONSES_TIMEOUT_S,
    ) -> None:
        self._explicit_config = config
        self._config_loader = config_loader
        self._base_url = base_url
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._client: Any | None = None

    @classmethod
    def for_provider(cls, provider: str = "bifrost") -> OpenAIResponsesProvider:
        """Create a lazy provider that loads settings for `provider` on first call."""
        return cls(config_loader=partial(load_provider_config, provider))

    def _resolve_config(self) -> ProviderConfig:
        if self._explicit_config is not None:
            return self._explicit_config
        if self._config_loader is not None:
            cfg = self._config_loader()
            # Reasoning calls can take >30s; ensure a safe floor unless explicitly raised
            if cfg.timeout_s < self._timeout_s:
                return cfg.model_copy(update={"timeout_s": self._timeout_s})
            return cfg
        if self._base_url is not None or self._api_key is not None:
            return ProviderConfig(
                provider="custom",
                base_url=self._base_url,
                api_key=self._api_key or "dummy",
                timeout_s=self._timeout_s,
            )
        cfg = load_provider_config("bifrost")
        if cfg.timeout_s < self._timeout_s:
            return cfg.model_copy(update={"timeout_s": self._timeout_s})
        return cfg

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The `openai` package is required for OpenAIResponsesProvider. "
                "Install it with: uv sync --extra llm-openai"
            ) from exc

        cfg = self._resolve_config()
        client_kwargs: dict[str, Any] = {
            "api_key": cfg.api_key,
            "timeout": cfg.timeout_s,
        }
        if cfg.base_url:
            client_kwargs["base_url"] = cfg.base_url

        self._client = OpenAI(**client_kwargs)
        return self._client

    def generate(self, request: LLMRequest) -> LLMResult:
        client = self._ensure_client()
        kwargs = build_responses_create_kwargs(request)
        has_image = isinstance(request.input, list) and any(
            isinstance(part, ImagePart) for part in request.input
        )

        t0 = time.perf_counter()
        try:
            raw_resp = client.responses.with_raw_response.create(**kwargs)
        except Exception as exc:
            if has_image and getattr(exc, "status_code", None) in (400, 422):
                raise RuntimeError(
                    f"Model '{request.model}' rejected the multimodal image request ({exc}). "
                    "If this model is text-only, use observation_mode='text' or set "
                    "`supports_images = false` for this preset in models.toml."
                ) from exc
            raise
        latency_ms = (time.perf_counter() - t0) * 1000.0
        response = raw_resp.parse()

        text, summary = extract_response_text_and_summary(response)
        input_tokens, output_tokens, reasoning_tokens, cached_tokens = (
            extract_responses_usage(getattr(response, "usage", None))
        )

        metadata: dict[str, JsonValue] = {}
        usage_obj = getattr(response, "usage", None)
        if usage_obj is not None:
            usage_extra: dict[str, Any] = getattr(usage_obj, "model_extra", None) or {}
            raw_cost = getattr(usage_obj, "cost", None)
            if raw_cost is None:
                raw_cost = usage_extra.get("cost")
            if isinstance(raw_cost, (int, float)):
                metadata["cost"] = float(raw_cost)
        status = getattr(response, "status", None)
        if isinstance(status, str):
            metadata["status"] = status
        if reasoning_tokens > 0:
            metadata["reasoning_tokens"] = reasoning_tokens
        if cached_tokens > 0:
            metadata["cached_tokens"] = cached_tokens

        return LLMResult(
            text=text,
            reasoning_summary=summary,
            model=getattr(response, "model", None) or request.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
            latency_ms=round(latency_ms, 3),
            raw_output=raw_resp.text,
            metadata=metadata,
        )
