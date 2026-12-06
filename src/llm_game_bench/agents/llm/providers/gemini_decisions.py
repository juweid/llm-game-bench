"""Direct Google Gemini Decisions API provider (`google-genai` SDK)."""

from __future__ import annotations

import json
import time
from functools import partial
from typing import Any, Callable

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


_GEMINI_RESOLUTION_MAP: dict[str, str] = {
    "low": "low",
    "high": "high",
    "original": "ultra_high",
}


def _serialize_gemini_input(decision_input: DecisionInput) -> Any:
    """Convert normalized `DecisionInput` to `google-genai` Decisions `input` payload."""
    if isinstance(decision_input, str):
        return decision_input

    blocks: list[dict[str, Any]] = []
    for part in decision_input:
        if isinstance(part, TextPart):
            blocks.append({"type": "text", "text": part.text})
        elif isinstance(part, ImagePart):
            img_block: dict[str, Any] = {
                "type": "image",
                "mime_type": part.mime_type,
            }
            if part.data_base64:
                img_block["data"] = part.data_base64
            elif part.url:
                img_block["uri"] = part.url
            if part.detail and part.detail in _GEMINI_RESOLUTION_MAP:
                img_block["resolution"] = _GEMINI_RESOLUTION_MAP[part.detail]
            blocks.append(img_block)
    return blocks


def _serialize_gemini_question(question: DecisionQuestion) -> dict[str, Any]:
    """Convert a normalized `DecisionQuestion` to `google-genai` `QuestionParam` dict."""
    if isinstance(question, ChoiceQuestion):
        return {
            "type": "choice",
            "instructions": question.instructions,
            "criteria": {opt.value: opt.description for opt in question.choices},
        }

    if isinstance(question, PredicateQuestion):
        payload: dict[str, Any] = {
            "type": "noul",
            "instructions": question.instructions,
        }
        criteria: dict[str, str] = {}
        if question.true_description:
            criteria["true_description"] = question.true_description
        if question.false_description:
            criteria["false_description"] = question.false_description
        if criteria:
            payload["criteria"] = criteria
        return payload

    if isinstance(question, ScoreQuestion):
        return {
            "type": "score",
            "instructions": question.instructions,
            "criteria": [lvl.description or lvl.label for lvl in question.levels],
        }

    raise TypeError(f"Unsupported DecisionQuestion type: {type(question).__name__}")


def _parse_gemini_answer(
    name: str,
    raw_answer: Any,
    question: DecisionQuestion | None,
) -> DecisionAnswer:
    """Convert a `google-genai` answer object into a normalized `DecisionAnswer`."""
    if raw_answer is None:
        return RefusalAnswer(name=name)

    ans_type = getattr(raw_answer, "type", None)

    if ans_type == "choice" or getattr(raw_answer, "choice", None) is not None:
        choice = getattr(raw_answer, "choice", None)
        if choice is None:
            return RefusalAnswer(name=name)
        raw_probs = getattr(raw_answer, "probabilities", None) or {}
        probabilities = {str(k): float(v) for k, v in raw_probs.items()}
        confidence = float(getattr(raw_answer, "confidence", 0.0) or 0.0)
        return ChoiceAnswer(
            name=name,
            choice=str(choice),
            confidence=confidence,
            probabilities=probabilities,
        )

    if ans_type == "noul" or getattr(raw_answer, "noul", None) is not None:
        prob = float(getattr(raw_answer, "noul", 0.0) or 0.0)
        confidence = float(
            getattr(raw_answer, "confidence", max(prob, 1.0 - prob)) or max(prob, 1.0 - prob)
        )
        return PredicateAnswer(
            name=name,
            probability=prob,
            confidence=confidence,
        )

    if ans_type == "score" or getattr(raw_answer, "score", None) is not None:
        raw_probs = getattr(raw_answer, "probabilities", None) or {}
        levels = question.levels if isinstance(question, ScoreQuestion) else []
        probabilities: dict[str, float] = {}
        for key, prob_val in raw_probs.items():
            label = str(key)
            if label.isdigit():
                idx = int(label)
                if 0 <= idx < len(levels):
                    label = levels[idx].label
            probabilities[label] = float(prob_val)
        return ScoreAnswer(
            name=name,
            score=float(getattr(raw_answer, "score", 0.0) or 0.0),
            confidence=float(getattr(raw_answer, "confidence", 0.0) or 0.0),
            probabilities=probabilities,
        )

    return RefusalAnswer(name=name)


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
        input_payload = _serialize_gemini_input(request.input)
        questions_payload = {
            q.name: _serialize_gemini_question(q) for q in request.questions
        }

        t0 = time.perf_counter()
        result = client.decisions.create(
            model=request.model,
            input=input_payload,
            questions=questions_payload,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_answers = getattr(result, "answers", None) or {}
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

        answers: dict[str, DecisionAnswer] = {}
        for question in request.questions:
            raw_answer = raw_answers.get(question.name)
            answers[question.name] = _parse_gemini_answer(question.name, raw_answer, question)

        return DecisionResult(
            answers=answers,
            model=request.model,
            input_tokens=input_tokens,
            output_tokens=0,
            latency_ms=round(latency_ms, 3),
            raw_output=raw_output,
        )
