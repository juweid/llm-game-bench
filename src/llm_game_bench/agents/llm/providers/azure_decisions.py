"""Direct Microsoft Foundry SystemOne Decision API provider (`/providers/microsoft/v1/systemone`)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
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

SYSTEMONE_PATH_SUFFIX = "/providers/microsoft/v1/systemone"


def normalize_systemone_url(base_url: str) -> str:
    """Resolve either a full `/providers/microsoft/v1/systemone` URL or a Foundry root URL."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.lower().endswith("/systemone"):
        return cleaned
    return f"{cleaned}{SYSTEMONE_PATH_SUFFIX}"


def _mime_to_format(mime_type: str) -> str:
    lower = mime_type.strip().lower()
    if "/" in lower:
        fmt = lower.split("/", 1)[1]
        if fmt == "jpg":
            return "jpeg"
        return fmt
    return "png"


def serialize_systemone_input(
    decision_input: DecisionInput,
) -> tuple[str, dict[str, dict[str, str]]]:
    """Convert normalized `DecisionInput` to SystemOne `(state, assets)`."""
    if isinstance(decision_input, str):
        return decision_input, {}

    state_chunks: list[str] = []
    assets: dict[str, dict[str, str]] = {}
    img_idx = 0

    for part in decision_input:
        if isinstance(part, TextPart):
            if part.text:
                state_chunks.append(part.text)
        elif isinstance(part, ImagePart):
            if not part.data_base64:
                raise ValueError(
                    "Azure SystemOne image assets require inline base64 image data (`data_base64`)."
                )
            fmt = _mime_to_format(part.mime_type)
            asset_name = f"board_{img_idx}.{fmt}"
            img_idx += 1
            assets[asset_name] = {
                "type": "image",
                "format": fmt,
                "data_base64": part.data_base64,
            }
            state_chunks.append(f"image:{asset_name}")

    return "\n\n".join(state_chunks), assets


def serialize_systemone_question(question: DecisionQuestion) -> dict[str, Any]:
    """Convert a normalized `DecisionQuestion` to SystemOne wire format."""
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


def build_systemone_payload(request: DecisionRequest) -> dict[str, Any]:
    """Build the full JSON request body for `/providers/microsoft/v1/systemone`."""
    state_text, assets = serialize_systemone_input(request.input)
    payload: dict[str, Any] = {
        "model": request.model,
        "state": state_text,
        "questions": {
            q.name: serialize_systemone_question(q) for q in request.questions
        },
    }
    if assets:
        payload["assets"] = assets
    return payload


def parse_systemone_answer(
    name: str,
    raw_answer: Any,
    question: DecisionQuestion | None,
) -> DecisionAnswer:
    """Convert a raw SystemOne JSON answer dict into a normalized `DecisionAnswer`."""
    if not isinstance(raw_answer, dict):
        return RefusalAnswer(name=name)

    ans_type = str(raw_answer.get("type") or "").lower()

    if ans_type == "choice" or raw_answer.get("choice") is not None:
        choice = raw_answer.get("choice")
        if choice is None:
            return RefusalAnswer(name=name)
        raw_probs = raw_answer.get("probabilities") or {}
        probabilities = (
            {str(k): float(v) for k, v in raw_probs.items()}
            if isinstance(raw_probs, dict)
            else {}
        )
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
        prob = float(raw_answer.get("noul") or 0.0)
        raw_conf = raw_answer.get("confidence")
        confidence = (
            float(raw_conf) if isinstance(raw_conf, (int, float)) else max(prob, 1.0 - prob)
        )
        return PredicateAnswer(
            name=name,
            probability=prob,
            confidence=confidence,
        )

    if ans_type == "score" or raw_answer.get("score") is not None:
        raw_probs = raw_answer.get("probabilities") or {}
        levels = question.levels if isinstance(question, ScoreQuestion) else []
        probabilities: dict[str, float] = {}
        if isinstance(raw_probs, dict):
            for key, prob_val in raw_probs.items():
                label = str(key)
                if label.isdigit():
                    idx = int(label)
                    if 0 <= idx < len(levels):
                        label = levels[idx].label
                probabilities[label] = float(prob_val)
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


def _extract_systemone_usage(usage: Any) -> tuple[int, int]:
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


class AzureDecisionProvider:
    """Calls Microsoft Foundry `/providers/microsoft/v1/systemone` directly over HTTPS.

    Supports both text/JSON `state` and native multimodal image `assets`, using
    keep-alive HTTP connections when `httpx2` or `httpx` is available (with stdlib
    `urllib.request` fallback).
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
        self._config_loader = config_loader or partial(
            load_provider_config, "azure-systemone"
        )
        self._base_url = base_url
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._http_client: Any | None = None

    def _resolve_config(self) -> ProviderConfig:
        if self._explicit_config is not None:
            return self._explicit_config
        if self._base_url is not None or self._api_key is not None:
            return ProviderConfig(
                provider="azure-systemone",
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
        if not cfg.base_url:
            raise ValueError(
                "AZURE_SYSTEMONE_URL is not configured. Set it in `.env` "
                "(e.g., https://<resource>.services.ai.azure.com/providers/microsoft/v1/systemone)."
            )
        endpoint = normalize_systemone_url(cfg.base_url)
        payload = build_systemone_payload(request)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "api-key": cfg.api_key,
        }

        t0 = time.perf_counter()
        status_code, raw_text = self._post_json(endpoint, payload, headers, cfg.timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if status_code >= 400:
            raise RuntimeError(
                f"Azure SystemOne request to {endpoint} failed with HTTP {status_code}: "
                f"{raw_text[:400]}"
            )

        data = json.loads(raw_text)
        raw_answers = data.get("answers") if isinstance(data, dict) else {}
        if not isinstance(raw_answers, dict):
            raw_answers = {}

        answers: dict[str, DecisionAnswer] = {}
        for question in request.questions:
            answers[question.name] = parse_systemone_answer(
                question.name, raw_answers.get(question.name), question
            )

        input_tokens, output_tokens = _extract_systemone_usage(
            data.get("usage") if isinstance(data, dict) else None
        )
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
        )
