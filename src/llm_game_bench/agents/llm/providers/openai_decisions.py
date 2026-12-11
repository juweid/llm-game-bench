"""OpenAI-compatible Decisions API provider (Bifrost, direct OpenAI, and Azure)."""

from __future__ import annotations

import time
from functools import partial
from typing import Any, Callable

from pydantic import JsonValue

from llm_game_bench.agents.llm.config import ProviderConfig, load_provider_config
from llm_game_bench.agents.llm.providers.base import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionInput,
    DecisionQuestion,
    DecisionRequest,
    DecisionResult,
    ImagePart,
    PredicateAnswer,
    PredicateQuestion,
    RefusalAnswer,
    ScoreAnswer,
    ScoreQuestion,
    TextPart,
)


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


def _serialize_openai_input(decision_input: DecisionInput) -> Any:
    """Convert normalized `DecisionInput` to OpenAI `/v1/decisions` `input` payload."""
    if isinstance(decision_input, str):
        return decision_input

    content_parts: list[dict[str, Any]] = []
    for part in decision_input:
        if isinstance(part, TextPart):
            content_parts.append({"type": "input_text", "text": part.text})
        elif isinstance(part, ImagePart):
            img_payload: dict[str, Any] = {
                "type": "input_image",
                "image_url": part.to_data_url(),
            }
            if part.detail is not None:
                img_payload["detail"] = part.detail
            content_parts.append(img_payload)
    return [{"type": "message", "role": "user", "content": content_parts}]


def _serialize_openai_question(question: DecisionQuestion) -> dict[str, Any]:
    """Convert a normalized `DecisionQuestion` to OpenAI `/v1/decisions` wire format."""
    if isinstance(question, ChoiceQuestion):
        choices_payload = [
            (
                {"value": opt.value, "description": opt.description}
                if opt.description
                else {"value": opt.value}
            )
            for opt in question.choices
        ]
        return {
            "type": "choice",
            "name": question.name,
            "instructions": question.instructions,
            "choices": choices_payload,
        }

    if isinstance(question, PredicateQuestion):
        return {
            "type": "predicate",
            "name": question.name,
            "instructions": question.instructions,
        }

    if isinstance(question, ScoreQuestion):
        levels_payload = [
            (
                {"label": lvl.label, "description": lvl.description}
                if lvl.description
                else {"label": lvl.label}
            )
            for lvl in question.levels
        ]
        return {
            "type": "score",
            "name": question.name,
            "instructions": question.instructions,
            "levels": levels_payload,
        }

    raise TypeError(f"Unsupported DecisionQuestion type: {type(question).__name__}")


def _parse_openai_answer(raw_answer: Any, fallback_name: str) -> DecisionAnswer:
    """Convert a parsed OpenAI SDK `Answer` object into a normalized `DecisionAnswer`."""
    name = str(getattr(raw_answer, "name", None) or fallback_name)
    ans_type = getattr(raw_answer, "type", None)

    if ans_type == "choice":
        probabilities = {
            str(p.value): float(p.probability)
            for p in (getattr(raw_answer, "probabilities", None) or [])
        }
        return ChoiceAnswer(
            name=name,
            choice=str(raw_answer.choice),
            confidence=float(getattr(raw_answer, "confidence", 0.0) or 0.0),
            probabilities=probabilities,
        )

    if ans_type == "predicate":
        prob = float(getattr(raw_answer, "probability", 0.0) or 0.0)
        return PredicateAnswer(
            name=name,
            probability=prob,
            confidence=max(prob, 1.0 - prob),
        )

    if ans_type == "score":
        probabilities = {
            str(getattr(p, "label", getattr(p, "value", idx))): float(p.probability)
            for idx, p in enumerate(getattr(raw_answer, "probabilities", None) or [])
        }
        return ScoreAnswer(
            name=name,
            score=float(getattr(raw_answer, "score", 0.0) or 0.0),
            confidence=float(getattr(raw_answer, "confidence", 0.0) or 0.0),
            probabilities=probabilities,
        )

    return RefusalAnswer(name=name)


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

        input_payload = _serialize_openai_input(request.input)
        questions_payload = [_serialize_openai_question(q) for q in request.questions]

        has_image = isinstance(request.input, list) and any(
            isinstance(part, ImagePart) for part in request.input
        )

        t0 = time.perf_counter()
        try:
            raw_resp = client.decisions.with_raw_response.create(
                model=request.model,
                input=input_payload,
                questions=questions_payload,
            )
        except Exception as exc:
            if has_image and getattr(exc, "status_code", None) in (400, 422):
                raise RuntimeError(
                    f"Model '{request.model}' rejected the multimodal image request ({exc}). "
                    "If this model is text-only, use observation_mode='text' or set "
                    "`supports_images = false` for this preset in models.toml."
                ) from exc
            raise
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision = raw_resp.parse()

        input_tokens, output_tokens = extract_decision_usage(decision.usage)

        metadata: dict[str, JsonValue] = {}
        usage_obj = getattr(decision, "usage", None)
        if usage_obj is not None:
            usage_extra: dict[str, Any] = getattr(usage_obj, "model_extra", None) or {}
            raw_cost = getattr(usage_obj, "cost", None)
            if raw_cost is None:
                raw_cost = usage_extra.get("cost")
            if isinstance(raw_cost, (int, float)):
                metadata["cost"] = float(raw_cost)
        extra_fields = getattr(decision, "extra_fields", None)
        if isinstance(extra_fields, dict):
            upstream = extra_fields.get("upstream_latency")
            if isinstance(upstream, (int, float)):
                metadata["upstream_latency_ms"] = float(upstream)
            provider_name = extra_fields.get("provider")
            if isinstance(provider_name, str):
                metadata["gateway_provider"] = provider_name
            extra_cost = extra_fields.get("cost")
            if "cost" not in metadata and isinstance(extra_cost, (int, float)):
                metadata["cost"] = float(extra_cost)

        answers: dict[str, DecisionAnswer] = {}
        raw_answers = list(getattr(decision, "answers", None) or [])
        for idx, raw_answer in enumerate(raw_answers):
            fallback_name = (
                request.questions[idx].name
                if idx < len(request.questions)
                else f"question_{idx}"
            )
            parsed = _parse_openai_answer(raw_answer, fallback_name=fallback_name)
            answers[parsed.name] = parsed

        # Ensure every requested question has an entry (refusal if omitted by backend)
        for question in request.questions:
            if question.name not in answers:
                answers[question.name] = RefusalAnswer(name=question.name)

        return DecisionResult(
            answers=answers,
            model=decision.model or request.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 3),
            raw_output=raw_resp.text,
            metadata=metadata,
        )
