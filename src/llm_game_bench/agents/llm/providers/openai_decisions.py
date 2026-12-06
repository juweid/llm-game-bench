"""OpenAI-compatible Decisions API provider (Bifrost, direct OpenAI, and Azure)."""

from __future__ import annotations

import time
from functools import partial
from typing import Any, Callable

from pydantic import JsonValue

from llm_game_bench.agents.llm.config import ProviderConfig, load_provider_config
from llm_game_bench.agents.llm.providers.base import DecisionRequest, DecisionResult


def extract_decision_usage(usage: object | None) -> tuple[int, int]:
    """Normalize token usage across OpenAI (`input_tokens`) and Bifrost (`prompt_tokens`)."""
    if usage is None:
        return 0, 0

    def _read_int(obj: object, *names: str) -> int:
        extra: dict[str, Any] = getattr(obj, "model_extra", None) or {}
        for name in names:
            val = getattr(obj, name, None)
            if val is None and name in extra:
                val = extra[name]
            if isinstance(val, (int, float)):
                return int(val)
        return 0

    input_tokens = _read_int(usage, "input_tokens", "prompt_tokens", "total_tokens")
    output_tokens = _read_int(usage, "output_tokens", "completion_tokens")
    return input_tokens, output_tokens


class OpenAIDecisionProvider:
    """Calls `client.decisions.create(...)` via the official `openai` SDK.

    Supports Bifrost (`/v1/decisions`), direct OpenAI (`OPENAI_API_KEY`),
    and Azure OpenAI / Microsoft Foundry OpenAI-compatible v1 endpoints.
    """

    def __init__(
        self,
        *,
        config: ProviderConfig | None = None,
        config_loader: Callable[[], ProviderConfig] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._explicit_config = config
        self._config_loader = config_loader
        self._base_url = base_url
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._client: Any | None = None

    @classmethod
    def for_provider(cls, provider: str = "bifrost") -> OpenAIDecisionProvider:
        """Create a lazy provider that loads settings for `provider` on first call."""
        return cls(config_loader=partial(load_provider_config, provider))

    def _resolve_config(self) -> ProviderConfig:
        if self._explicit_config is not None:
            return self._explicit_config
        if self._config_loader is not None:
            return self._config_loader()
        if self._base_url is not None or self._api_key is not None:
            return ProviderConfig(
                provider="custom",
                base_url=self._base_url,
                api_key=self._api_key or "dummy",
                timeout_s=self._timeout_s,
            )
        return load_provider_config("bifrost")

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The `openai` package is required for OpenAIDecisionProvider. "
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

    def decide(self, request: DecisionRequest) -> DecisionResult:
        client = self._ensure_client()

        choices_payload = [
            (
                {"value": opt.value, "description": opt.description}
                if opt.description
                else {"value": opt.value}
            )
            for opt in request.choices
        ]

        t0 = time.perf_counter()
        raw_resp = client.decisions.with_raw_response.create(
            model=request.model,
            input=request.input_text,
            questions=[
                {
                    "type": "choice",
                    "name": request.question_name,
                    "instructions": request.instructions,
                    "choices": choices_payload,
                }
            ],
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision = raw_resp.parse()

        input_tokens, output_tokens = extract_decision_usage(decision.usage)

        answer = None
        for ans in decision.answers:
            if getattr(ans, "name", None) == request.question_name:
                answer = ans
                break
        if answer is None and decision.answers:
            answer = decision.answers[0]

        metadata: dict[str, JsonValue] = {}
        extra_fields = getattr(decision, "extra_fields", None)
        if isinstance(extra_fields, dict):
            upstream = extra_fields.get("upstream_latency")
            if isinstance(upstream, (int, float)):
                metadata["upstream_latency_ms"] = float(upstream)
            provider_name = extra_fields.get("provider")
            if isinstance(provider_name, str):
                metadata["gateway_provider"] = provider_name

        if answer is None or answer.type == "refusal":
            return DecisionResult(
                choice=None,
                refused=True,
                model=decision.model or request.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=round(latency_ms, 3),
                raw_output=raw_resp.text,
                metadata=metadata,
            )

        if answer.type != "choice":
            raise ValueError(
                f"Expected a 'choice' answer for '{request.question_name}', got '{answer.type}'."
            )

        probabilities = {str(p.value): float(p.probability) for p in answer.probabilities}
        return DecisionResult(
            choice=str(answer.choice),
            confidence=float(answer.confidence),
            probabilities=probabilities,
            refused=False,
            model=decision.model or request.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 3),
            raw_output=raw_resp.text,
            metadata=metadata,
        )
