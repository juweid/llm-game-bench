"""Generative & Reasoning LLM agent using `/v1/responses`."""

from __future__ import annotations

import json
import random
import re
from typing import Literal

from pydantic import JsonValue

from llm_game_bench.agents.llm.config import default_llm_model, default_llm_provider
from llm_game_bench.agents.llm.context import (
    IMAGE_OBSERVATION_MODES,
    ContextBuilder,
    ObservationMode,
    StatelessContext,
)
from llm_game_bench.agents.llm.decision_agent import ActionSpaceMode
from llm_game_bench.agents.llm.prompts.base import GamePromptSpec, PromptRegistry
from llm_game_bench.agents.llm.providers.base import (
    LLMProvider,
    LLMRequest,
    LLMResult,
    ReasoningEffort,
)
from llm_game_bench.agents.llm.providers.factory import build_llm_provider
from llm_game_bench.agents.llm.renderers.base import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    ImageDetail,
    RendererRegistry,
)
from llm_game_bench.agents.llm.retry import call_with_retry, estimate_cost_usd
from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse, MetricValue

type LLMInvalidPolicy = Literal["forfeit", "random_fallback"]

_ACTION_LINE_RE = re.compile(r"(?:action|move)\s*[:=]\s*[\"']?([A-Za-z0-9_\-]+)[\"']?", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def build_action_json_schema(candidate_actions: list[str]) -> dict[str, JsonValue]:
    """Build a strict JSON Schema constraining output to `{"action": <candidate>}`."""
    return {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(candidate_actions),
            }
        },
        "required": ["action"],
        "additionalProperties": False,
    }


def extract_raw_action_candidate(
    raw_text: str,
    game: Game,
    candidate_actions: list[str],
) -> str | None:
    """Parse an action string from structured JSON or plain text output."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    unwrapped = _FENCE_RE.sub("", cleaned).strip()

    # 1. Try JSON object parsing (direct or embedded {...})
    json_candidates = [unwrapped]
    start = unwrapped.find("{")
    end = unwrapped.rfind("}")
    if 0 <= start < end:
        json_candidates.append(unwrapped[start : end + 1])

    for blob in json_candidates:
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            for key in ("action", "move", "next_move"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()

    # 2. Direct exact/case-insensitive match on whole response
    matched = game.resolve_action(unwrapped, candidate_actions)
    if matched is not None:
        return matched

    # 3. `ACTION: <move>` pattern
    match = _ACTION_LINE_RE.search(unwrapped)
    if match:
        return match.group(1).strip()

    # 4. Last non-empty line or final token fallback
    lines = [ln.strip() for ln in unwrapped.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1].strip(" .,:;\"'`")
        matched = game.resolve_action(last_line, candidate_actions)
        if matched is not None:
            return matched
        tokens = re.findall(r"[A-Za-z0-9_\-]+", last_line)
        for tok in reversed(tokens):
            matched = game.resolve_action(tok, candidate_actions)
            if matched is not None:
                return matched

    return None


def _format_llm_reasoning(
    result: LLMResult,
    *,
    reasoning_effort: ReasoningEffort | None,
) -> str:
    parts: list[str] = []
    if reasoning_effort is not None:
        parts.append(f"effort={reasoning_effort}")
    if result.reasoning_tokens > 0:
        parts.append(f"rtok={result.reasoning_tokens}")
    if result.cached_tokens > 0:
        parts.append(f"cached={result.cached_tokens}")
    if result.reasoning_summary:
        snippet = " ".join(result.reasoning_summary.split())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        parts.append(snippet)
    return " | ".join(parts) if parts else "ok"


class LLMAgent(Agent):
    """Plays discrete-action games using a generative or reasoning `/v1/responses` LLM."""

    def __init__(
        self,
        *,
        model: str | None = None,
        provider_name: str | None = None,
        provider: LLMProvider | None = None,
        context_builder: ContextBuilder | None = None,
        prompt_registry: PromptRegistry | None = None,
        prompt_variant: str = "default",
        prompt_override: GamePromptSpec | None = None,
        renderer_registry: RendererRegistry | None = None,
        action_space: ActionSpaceMode = "legal",
        max_retries: int = 3,
        on_invalid_exhausted: LLMInvalidPolicy = "forfeit",
        observation_mode: ObservationMode = "text",
        image_size: int = DEFAULT_IMAGE_SIZE,
        image_detail: ImageDetail = DEFAULT_IMAGE_DETAIL,
        reasoning_effort: ReasoningEffort | None = None,
        reasoning_summary: Literal["auto", "concise", "detailed"] | None = None,
        structured_output: bool = True,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        supports_images: bool | None = None,
        supports_reasoning: bool | None = None,
        allowed_reasoning_efforts: tuple[str, ...] = (),
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
        api_max_retries: int = 5,
        api_retry_base_s: float = 2.0,
        api_retry_max_s: float = 60.0,
        seed: int | None = None,
        agent_name: str = "llm",
        display_name: str | None = None,
    ) -> None:
        resolved_provider = (provider_name or "").strip().lower() or default_llm_provider()
        resolved_model = (model or "").strip() or default_llm_model(resolved_provider)
        if not resolved_model:
            raise ValueError(
                f"No LLM model configured for provider '{resolved_provider}'. "
                "Specify one in models.toml under [llm.<alias>] or via `llm:<provider>:<model>`."
            )

        effective_obs_mode = getattr(context_builder, "observation_mode", observation_mode)
        if effective_obs_mode in IMAGE_OBSERVATION_MODES and supports_images is False:
            raise ValueError(
                f"Model '{resolved_model}' ({resolved_provider}) is configured with "
                f"`supports_images = false` and cannot run with "
                f"observation_mode={effective_obs_mode!r}. Use 'text' or 'json', or enable "
                "`supports_images = true` in models.toml."
            )
        if reasoning_effort is not None and supports_reasoning is False:
            raise ValueError(
                f"Model '{resolved_model}' ({resolved_provider}) is configured with "
                f"`supports_reasoning = false` and cannot use reasoning_effort={reasoning_effort!r}."
            )
        if (
            reasoning_effort is not None
            and allowed_reasoning_efforts
            and reasoning_effort not in allowed_reasoning_efforts
        ):
            allowed = ", ".join(allowed_reasoning_efforts)
            raise ValueError(
                f"Model '{resolved_model}' does not allow reasoning_effort={reasoning_effort!r}. "
                f"Allowed values: {allowed}."
            )

        self.name = agent_name
        self.provider_name = resolved_provider
        self.model_name = resolved_model
        self.supports_images = supports_images
        self.supports_reasoning = supports_reasoning
        self.allowed_reasoning_efforts = tuple(allowed_reasoning_efforts)
        short_model = resolved_model.split("/")[-1]
        self.display_name = display_name or f"LLM ({short_model})"

        self.provider: LLMProvider = provider or build_llm_provider(resolved_provider)
        self.context_builder: ContextBuilder = context_builder or StatelessContext(
            observation_mode=observation_mode,
            prompt_registry=prompt_registry,
            prompt_variant=prompt_variant,
            prompt_override=prompt_override,
            renderer_registry=renderer_registry,
            image_size=image_size,
            image_detail=image_detail,
        )
        self.action_space: ActionSpaceMode = action_space
        self.max_retries = max(0, max_retries)
        self.on_invalid_exhausted: LLMInvalidPolicy = on_invalid_exhausted
        self.reasoning_effort: ReasoningEffort | None = reasoning_effort
        self.reasoning_summary = reasoning_summary
        self.structured_output = structured_output
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.api_max_retries = max(0, int(api_max_retries))
        self.api_retry_base_s = max(0.0, float(api_retry_base_s))
        self.api_retry_max_s = max(self.api_retry_base_s, float(api_retry_max_s))
        self._base_seed = seed
        self._rng = random.Random(seed)

    def get_config(self) -> dict[str, MetricValue]:
        cfg: dict[str, MetricValue] = {
            "provider": self.provider_name,
            "action_space": self.action_space,
            "invalid_policy": self.on_invalid_exhausted,
            "max_retries": self.max_retries,
            "structured_output": self.structured_output,
            "reasoning_effort": self.reasoning_effort or "default",
        }
        if self.max_output_tokens is not None:
            cfg["max_output_tokens"] = self.max_output_tokens
        prompt_variant = getattr(self.context_builder, "prompt_variant", None)
        if isinstance(prompt_variant, str):
            cfg["prompt_variant"] = prompt_variant
        observation_mode = getattr(self.context_builder, "observation_mode", None)
        if isinstance(observation_mode, str):
            cfg["observation_mode"] = observation_mode
            if observation_mode in IMAGE_OBSERVATION_MODES:
                img_size = getattr(self.context_builder, "image_size", None)
                if isinstance(img_size, int):
                    cfg["image_size"] = img_size
                img_detail = getattr(self.context_builder, "image_detail", None)
                if isinstance(img_detail, str):
                    cfg["image_detail"] = img_detail
        return cfg

    def on_game_start(self, game_name: str, seed: int | None) -> None:
        self.context_builder.reset()
        rng_seed = self._base_seed if self._base_seed is not None else seed
        self._rng = random.Random(rng_seed)

    def _candidate_actions(self, game: Game, legal_actions: list[str]) -> list[str]:
        if self.action_space == "legal":
            return list(legal_actions)
        if game.action_space:
            return list(game.action_space)
        return list(legal_actions)

    def select_action(self, game: Game) -> AgentResponse:
        legal = game.legal_actions()
        if not legal:
            return AgentResponse(
                action=None,
                forfeit=True,
                reasoning="No legal actions available.",
            )

        if self.action_space == "legal" and len(legal) == 1:
            forced = legal[0]
            self.context_builder.record_turn(game.get_state(), forced)
            return AgentResponse(
                action=forced,
                latency_ms=0.0,
                reasoning="Forced move (only 1 legal action)",
                metadata={
                    "forced": True,
                    "provider": self.provider_name,
                    "action_space": self.action_space,
                },
            )

        candidates = self._candidate_actions(game, legal)
        schema = build_action_json_schema(candidates) if self.structured_output else None

        feedback: list[str] = []
        total_latency_ms = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        total_reasoning_tokens = 0
        total_cost_usd = 0.0
        invalid_attempts = 0
        last_result: LLMResult | None = None

        for _attempt in range(self.max_retries + 1):
            turn_ctx = self.context_builder.build_llm_context(
                game,
                candidate_actions=candidates,
                include_legal_actions=(self.action_space == "legal"),
                structured_output=self.structured_output,
                feedback=feedback or None,
            )
            request = LLMRequest(
                model=self.model_name,
                input=turn_ctx.input,
                instructions=turn_ctx.instructions,
                reasoning_effort=self.reasoning_effort,
                reasoning_summary=self.reasoning_summary,
                json_schema=schema,
                max_output_tokens=self.max_output_tokens,
                temperature=self.temperature,
            )
            result = call_with_retry(
                lambda req=request: self.provider.generate(req),
                max_retries=self.api_max_retries,
                base_delay_s=self.api_retry_base_s,
                max_delay_s=self.api_retry_max_s,
            )
            last_result = result
            total_latency_ms += result.latency_ms
            total_input_tokens += result.input_tokens
            total_output_tokens += result.output_tokens
            total_reasoning_tokens += result.reasoning_tokens
            raw_reported_cost = result.metadata.get("cost")
            total_cost_usd += estimate_cost_usd(
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                input_cost_per_1m=self.input_cost_per_1m,
                output_cost_per_1m=self.output_cost_per_1m,
                reported_cost=(
                    float(raw_reported_cost)
                    if isinstance(raw_reported_cost, (int, float))
                    else None
                ),
            )

            raw_action = extract_raw_action_candidate(result.text, game, candidates)
            canonical = (
                game.resolve_action(raw_action, legal)
                if raw_action is not None
                else None
            )

            if canonical is not None:
                self.context_builder.record_turn(game.get_state(), canonical)
                meta: dict[str, JsonValue] = {
                    "provider": self.provider_name,
                    "model": result.model or self.model_name,
                    "action_space": self.action_space,
                    "reasoning_effort": self.reasoning_effort or "default",
                    "structured_output": self.structured_output,
                    **result.metadata,
                }
                return AgentResponse(
                    action=canonical,
                    latency_ms=round(total_latency_ms, 3),
                    reasoning=_format_llm_reasoning(
                        result, reasoning_effort=self.reasoning_effort
                    ),
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    reasoning_tokens=total_reasoning_tokens,
                    cost_usd=round(total_cost_usd, 8),
                    invalid_attempts=invalid_attempts,
                    used_fallback=False,
                    forfeit=False,
                    raw_output=result.raw_output,
                    metadata=meta,
                )

            invalid_attempts += 1
            if raw_action is not None:
                feedback.append(game.explain_illegal_action(raw_action))
            else:
                feedback.append(
                    f"Could not parse a valid action from your reply ({result.text[:80]!r}). "
                    f"Return a valid move from: {', '.join(candidates)}."
                )

        base_meta: dict[str, JsonValue] = {
            "provider": self.provider_name,
            "model": (last_result.model if last_result else None) or self.model_name,
            "action_space": self.action_space,
            "invalid_policy": self.on_invalid_exhausted,
            "reasoning_effort": self.reasoning_effort or "default",
        }
        if last_result is not None:
            base_meta.update(last_result.metadata)

        if self.on_invalid_exhausted == "random_fallback":
            fallback_action = self._rng.choice(legal)
            self.context_builder.record_turn(game.get_state(), fallback_action)
            return AgentResponse(
                action=fallback_action,
                latency_ms=round(total_latency_ms, 3),
                reasoning=(
                    f"Random fallback ({fallback_action}) after "
                    f"{invalid_attempts} invalid attempt(s)"
                ),
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                reasoning_tokens=total_reasoning_tokens,
                cost_usd=round(total_cost_usd, 8),
                invalid_attempts=invalid_attempts,
                used_fallback=True,
                forfeit=False,
                raw_output=last_result.raw_output if last_result else None,
                metadata=base_meta,
            )

        self.context_builder.record_turn(game.get_state(), None)
        return AgentResponse(
            action=None,
            latency_ms=round(total_latency_ms, 3),
            reasoning=f"Forfeited after {invalid_attempts} invalid attempt(s)",
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            reasoning_tokens=total_reasoning_tokens,
            cost_usd=round(total_cost_usd, 8),
            invalid_attempts=invalid_attempts,
            used_fallback=False,
            forfeit=True,
            raw_output=last_result.raw_output if last_result else None,
            metadata=base_meta,
        )
