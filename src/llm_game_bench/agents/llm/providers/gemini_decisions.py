"""Direct Google Gemini Decisions API provider (`google-genai` SDK)."""

from __future__ import annotations

import json
import time
from functools import partial
from typing import Any, Callable

from llm_game_bench.agents.llm.config import ProviderConfig, load_provider_config
from llm_game_bench.agents.llm.providers.base import DecisionRequest, DecisionResult


class GeminiDecisionProvider:
    """Calls `client.decisions.create(...)` directly via the `google-genai` SDK."""

    def __init__(
        self,
        *,
        config: ProviderConfig | None = None,
        config_loader: Callable[[], ProviderConfig] | None = None,
    ) -> None:
        self._explicit_config = config
        self._config_loader = config_loader or partial(load_provider_config, "gemini")
        self._client: Any | None = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "The `google-genai` package is required for direct Gemini decisions. "
                "Install it with: uv sync --extra llm-gemini"
            ) from exc

        cfg = self._explicit_config or self._config_loader()
        http_options: dict[str, Any] = {"api_version": "v1beta"}
        if cfg.base_url:
            http_options["base_url"] = cfg.base_url

        self._client = genai.Client(api_key=cfg.api_key, http_options=http_options)
        return self._client

    def decide(self, request: DecisionRequest) -> DecisionResult:
        client = self._ensure_client()
        criteria = {opt.value: opt.description for opt in request.choices}

        t0 = time.perf_counter()
        result = client.decisions.create(
            model=request.model,
            input=request.input_text,
            questions={
                request.question_name: {
                    "type": "choice",
                    "instructions": request.instructions,
                    "criteria": criteria,
                }
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        answers = getattr(result, "answers", None) or {}
        answer = answers.get(request.question_name)
        usage = getattr(result, "usage", None) or getattr(result, "usage_metadata", None)
        input_tokens = 0
        if usage is not None:
            for attr in ("input_tokens", "prompt_token_count", "total_tokens"):
                val = getattr(usage, attr, None)
                if isinstance(val, (int, float)):
                    input_tokens = int(val)
                    break

        raw_output: str | None = None
        if hasattr(result, "model_dump"):
            raw_output = json.dumps(result.model_dump(mode="json"))

        if answer is None:
            return DecisionResult(
                choice=None,
                refused=True,
                model=request.model,
                input_tokens=input_tokens,
                output_tokens=0,
                latency_ms=round(latency_ms, 3),
                raw_output=raw_output,
            )

        raw_probs = getattr(answer, "probabilities", None) or {}
        probabilities = {str(k): float(v) for k, v in raw_probs.items()}
        choice = getattr(answer, "choice", None)
        confidence = float(getattr(answer, "confidence", 0.0) or 0.0)

        return DecisionResult(
            choice=str(choice) if choice is not None else None,
            confidence=confidence,
            probabilities=probabilities,
            refused=(choice is None),
            model=request.model,
            input_tokens=input_tokens,
            output_tokens=0,
            latency_ms=round(latency_ms, 3),
            raw_output=raw_output,
        )
