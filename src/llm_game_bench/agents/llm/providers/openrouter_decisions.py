"""OpenRouter Decisions API provider (`POST /api/alpha/decisions`)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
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

OPENROUTER_DECISIONS_DEFAULT_URL = "https://openrouter.ai/api/alpha/decisions"


def normalize_openrouter_decisions_url(base_url: str | None) -> str:
    """Resolve an OpenRouter root, `/api/v1`, or full `/api/alpha/decisions` URL."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return OPENROUTER_DECISIONS_DEFAULT_URL
    lower = cleaned.lower()
    if lower.endswith("/decisions"):
        return cleaned
    if lower.endswith("/api/alpha"):
        return f"{cleaned}/decisions"
    if lower.endswith("/api/v1"):
        return f"{cleaned[:-3]}/alpha/decisions"
    if lower.endswith("/api"):
        return f"{cleaned}/alpha/decisions"
    if lower.endswith("/v1"):
        return f"{cleaned[:-3]}/alpha/decisions"
    return f"{cleaned}/api/alpha/decisions"


def serialize_openrouter_input(decision_input: DecisionInput) -> Any:
    """Convert normalized `DecisionInput` to OpenRouter `/api/alpha/decisions` `state`."""
    if isinstance(decision_input, str):
        return decision_input

    has_image = any(isinstance(part, ImagePart) for part in decision_input)
    if not has_image:
        return "\n\n".join(
            part.text for part in decision_input if isinstance(part, TextPart) and part.text
        )

    parts: list[Any] = []
    for part in decision_input:
        if isinstance(part, TextPart):
            if part.text:
                parts.append(part.text)
        elif isinstance(part, ImagePart):
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": part.to_data_url(),
                    },
                }
            )
    return parts


def serialize_openrouter_question(question: DecisionQuestion) -> dict[str, Any]:
    """Convert a normalized `DecisionQuestion` to OpenRouter `/api/alpha/decisions` format."""
    if isinstance(question, ChoiceQuestion):
        return {
            "type": "choice",
            "instructions": question.instructions,
            "criteria": {
                opt.value: opt.description or opt.value for opt in question.choices
            },
        }

    if isinstance(question, PredicateQuestion):
        payload: dict[str, Any] = {
            "type": "noul",
            "instructions": question.instructions,
        }
        criteria: dict[str, str] = {}
        if question.true_description:
            criteria["true"] = question.true_description
        if question.false_description:
            criteria["false"] = question.false_description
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


def build_openrouter_decisions_payload(request: DecisionRequest) -> dict[str, Any]:
    """Build the JSON request body for `POST /api/alpha/decisions`."""
    return {
        "model": request.model,
        "state": serialize_openrouter_input(request.input),
        "questions": {
            q.name: serialize_openrouter_question(q) for q in request.questions
        },
    }


def _parse_probabilities_map(
    raw_probs: Any,
    *,
    score_levels: list[str] | None = None,
) -> dict[str, float]:
    probabilities: dict[str, float] = {}
    if isinstance(raw_probs, dict):
        for key, prob_val in raw_probs.items():
            if not isinstance(prob_val, (int, float)):
                continue
            label = str(key)
            if score_levels and label.isdigit():
                idx = int(label)
                if 0 <= idx < len(score_levels):
                    label = score_levels[idx]
            probabilities[label] = float(prob_val)
    elif isinstance(raw_probs, list):
        for idx, entry in enumerate(raw_probs):
            if not isinstance(entry, dict):
                continue
            prob_val = entry.get("probability")
            if not isinstance(prob_val, (int, float)):
                continue
            raw_label = entry.get("value", entry.get("label", idx))
            label = str(raw_label)
            if score_levels and label.isdigit():
                pos = int(label)
                if 0 <= pos < len(score_levels):
                    label = score_levels[pos]
            probabilities[label] = float(prob_val)
    return probabilities


def parse_openrouter_answer(
    name: str,
    raw_answer: Any,
    question: DecisionQuestion | None,
) -> DecisionAnswer:
    """Convert an OpenRouter Decisions answer dict into a normalized `DecisionAnswer`."""
    if not isinstance(raw_answer, dict):
        return RefusalAnswer(name=name)

    ans_type = str(raw_answer.get("type") or "").lower()
    if ans_type == "refusal":
        return RefusalAnswer(name=name)

    if ans_type == "choice" or raw_answer.get("choice") is not None:
        choice = raw_answer.get("choice")
        if choice is None:
            choice = raw_answer.get("value")
        if choice is None:
            return RefusalAnswer(name=name)
        probabilities = _parse_probabilities_map(raw_answer.get("probabilities"))
        raw_conf = raw_answer.get("confidence")
        if isinstance(raw_conf, (int, float)):
            confidence = float(raw_conf)
        elif probabilities:
            confidence = max(probabilities.values())
        else:
            confidence = 0.0
        return ChoiceAnswer(
            name=name,
            choice=str(choice),
            confidence=confidence,
            probabilities=probabilities,
        )

    if ans_type == "noul" or raw_answer.get("noul") is not None:
        raw_prob = raw_answer.get("noul")
        if not isinstance(raw_prob, (int, float)):
            raw_prob = raw_answer.get("probability", 0.0)
        prob = float(raw_prob or 0.0)
        raw_conf = raw_answer.get("confidence")
        confidence = (
            float(raw_conf)
            if isinstance(raw_conf, (int, float))
            else max(prob, 1.0 - prob)
        )
        return PredicateAnswer(
            name=name,
            probability=prob,
            confidence=confidence,
        )

    if ans_type == "score" or raw_answer.get("score") is not None:
        levels = (
            [lvl.label for lvl in question.levels]
            if isinstance(question, ScoreQuestion)
            else None
        )
        probabilities = _parse_probabilities_map(
            raw_answer.get("probabilities"),
            score_levels=levels,
        )
        raw_conf = raw_answer.get("confidence")
        confidence = (
            float(raw_conf)
            if isinstance(raw_conf, (int, float))
            else (max(probabilities.values()) if probabilities else 0.0)
        )
        return ScoreAnswer(
            name=name,
            score=float(raw_answer.get("score") or 0.0),
            confidence=confidence,
            probabilities=probabilities,
        )

    return RefusalAnswer(name=name)


def _extract_openrouter_usage(usage: Any) -> tuple[int, int]:
    if not isinstance(usage, dict):
        return 0, 0
    in_tok = 0
    for key in ("input_tokens", "prompt_tokens", "total_tokens"):
        val = usage.get(key)
        if isinstance(val, (int, float)):
            in_tok = int(val)
            break
    out_tok = 0
    for key in ("output_tokens", "completion_tokens"):
        val = usage.get(key)
        if isinstance(val, (int, float)):
            out_tok = int(val)
            break
    return in_tok, out_tok


class OpenRouterDecisionProvider:
    """Calls OpenRouter `POST /api/alpha/decisions` over HTTPS."""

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
        self._config_loader = config_loader or partial(load_provider_config, "openrouter")
        self._base_url = base_url
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._http_client: Any | None = None

    def _resolve_config(self) -> ProviderConfig:
        if self._explicit_config is not None:
            return self._explicit_config
        if self._base_url is not None or self._api_key is not None:
            return ProviderConfig(
                provider="openrouter",
                base_url=self._base_url,
                api_key=self._api_key or "",
                timeout_s=self._timeout_s,
            )
        return self._config_loader()

    def _ensure_http_client(self, timeout_s: float) -> Any | None:
        if self._http_client is not None:
            return self._http_client
        for mod_name in ("httpx2", "httpx"):
            try:
                mod = __import__(mod_name)
                self._http_client = mod.Client(timeout=timeout_s)
                return self._http_client
            except ImportError:
                continue
        return None

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, str]:
        client = self._ensure_http_client(timeout_s)
        if client is not None:
            resp = client.post(url, json=payload, headers=headers)
            return int(resp.status_code), resp.text

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            return int(exc.code), err_body

    def decide(self, request: DecisionRequest) -> DecisionResult:
        cfg = self._resolve_config()
        endpoint = normalize_openrouter_decisions_url(cfg.base_url)
        payload = build_openrouter_decisions_payload(request)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {cfg.api_key}",
        }

        t0 = time.perf_counter()
        status_code, raw_text = self._post_json(endpoint, payload, headers, cfg.timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if status_code >= 400:
            raise RuntimeError(
                f"OpenRouter Decisions request to {endpoint} failed with HTTP {status_code}: "
                f"{raw_text[:400]}"
            )

        data = json.loads(raw_text)
        raw_answers = data.get("answers") if isinstance(data, dict) else {}
        if not isinstance(raw_answers, dict):
            raw_answers = {}

        answers: dict[str, DecisionAnswer] = {}
        for question in request.questions:
            answers[question.name] = parse_openrouter_answer(
                question.name, raw_answers.get(question.name), question
            )

        usage = data.get("usage") if isinstance(data, dict) else None
        input_tokens, output_tokens = _extract_openrouter_usage(usage)

        metadata: dict[str, JsonValue] = {}
        if isinstance(data, dict):
            provider_name = data.get("provider")
            if isinstance(provider_name, str):
                metadata["gateway_provider"] = provider_name
        if isinstance(usage, dict):
            cost = usage.get("cost")
            if isinstance(cost, (int, float)):
                metadata["cost"] = float(cost)

        model_name = (
            str(data.get("model"))
            if isinstance(data, dict) and data.get("model")
            else request.model
        )

        return DecisionResult(
            answers=answers,
            model=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 3),
            raw_output=raw_text,
            metadata=metadata,
        )
