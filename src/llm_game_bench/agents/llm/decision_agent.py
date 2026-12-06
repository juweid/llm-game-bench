"""Decision Model agent using calibrated `/v1/decisions` choice queries."""

from __future__ import annotations

import random
from typing import Literal

from pydantic import JsonValue

from llm_game_bench.agents.llm.config import (
    default_decision_model,
    default_decision_provider,
)
from llm_game_bench.agents.llm.context import (
    IMAGE_OBSERVATION_MODES,
    ContextBuilder,
    ObservationMode,
    StatelessContext,
)
from llm_game_bench.agents.llm.prompts.base import GamePromptSpec, PromptRegistry
from llm_game_bench.agents.llm.providers.base import (
    MAX_DECISION_CHOICES,
    ChoiceAnswer,
    DecisionProvider,
    DecisionRequest,
    DecisionResult,
    PredicateAnswer,
    ScoreAnswer,
)
from llm_game_bench.agents.llm.providers.factory import build_decision_provider
from llm_game_bench.agents.llm.renderers.base import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    ImageDetail,
    RendererRegistry,
)
from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse, MetricValue

type ActionSpaceMode = Literal["legal", "all"]
type InvalidExhaustedPolicy = Literal["forfeit", "random_fallback", "prob_fallback"]


def _format_prob_summary(answer: ChoiceAnswer) -> str:
    if not answer.probabilities:
        return f"conf={answer.confidence:.2f}"
    ordered = sorted(answer.probabilities.items(), key=lambda kv: kv[1], reverse=True)
    probs_str = " ".join(f"{k}:{v:.2f}" for k, v in ordered)
    return f"conf={answer.confidence:.2f} | {probs_str}"


def _best_legal_from_probabilities(
    game: Game,
    probabilities: dict[str, float],
    legal_actions: list[str],
) -> str | None:
    best_action: str | None = None
    best_prob = -1.0
    for raw_action, prob in probabilities.items():
        canonical = game.resolve_action(raw_action, legal_actions)
        if canonical is not None and prob > best_prob:
            best_prob = prob
            best_action = canonical
    return best_action


def _extract_extra_answers(
    result: DecisionResult,
    primary_question_name: str,
) -> dict[str, JsonValue]:
    extras: dict[str, JsonValue] = {}
    for name, ans in result.answers.items():
        if name == primary_question_name:
            continue
        if isinstance(ans, ChoiceAnswer):
            extras[name] = {
                "type": "choice",
                "choice": ans.choice,
                "confidence": ans.confidence,
                "probabilities": dict(ans.probabilities),
            }
        elif isinstance(ans, PredicateAnswer):
            extras[name] = {
                "type": "predicate",
                "probability": ans.probability,
                "confidence": ans.confidence,
            }
        elif isinstance(ans, ScoreAnswer):
            extras[name] = {
                "type": "score",
                "score": ans.score,
                "confidence": ans.confidence,
                "probabilities": dict(ans.probabilities),
            }
        else:
            extras[name] = {"type": "refusal"}
    return extras


class DecisionAgent(Agent):
    """Plays discrete-choice games by querying a calibrated `DecisionProvider`."""

    def __init__(
        self,
        *,
        model: str | None = None,
        provider_name: str | None = None,
        provider: DecisionProvider | None = None,
        context_builder: ContextBuilder | None = None,
        prompt_registry: PromptRegistry | None = None,
        prompt_variant: str = "default",
        prompt_override: GamePromptSpec | None = None,
        renderer_registry: RendererRegistry | None = None,
        action_space: ActionSpaceMode = "legal",
        max_retries: int = 3,
        on_invalid_exhausted: InvalidExhaustedPolicy = "forfeit",
        observation_mode: ObservationMode = "text",
        image_size: int = DEFAULT_IMAGE_SIZE,
        image_detail: ImageDetail = DEFAULT_IMAGE_DETAIL,
        supports_images: bool | None = None,
        seed: int | None = None,
        agent_name: str = "decision",
        display_name: str | None = None,
    ) -> None:
        resolved_provider = (provider_name or "").strip().lower() or default_decision_provider()
        resolved_model = (model or "").strip() or default_decision_model(resolved_provider)
        effective_obs_mode = getattr(context_builder, "observation_mode", observation_mode)
        if effective_obs_mode in IMAGE_OBSERVATION_MODES and supports_images is False:
            raise ValueError(
                f"Model '{resolved_model}' ({resolved_provider}) is configured with "
                f"`supports_images = false` and cannot run with "
                f"observation_mode={effective_obs_mode!r}. Use 'text' or 'json', or enable "
                "`supports_images = true` in models.toml."
            )

        self.name = agent_name
        self.provider_name = resolved_provider
        self.model_name = resolved_model
        self.supports_images = supports_images
        short_model = resolved_model.split("/")[-1]
        self.display_name = display_name or f"Decision ({short_model})"

        self.provider: DecisionProvider = provider or build_decision_provider(resolved_provider)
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
        self.on_invalid_exhausted: InvalidExhaustedPolicy = on_invalid_exhausted
        self._base_seed = seed
        self._rng = random.Random(seed)

    def get_config(self) -> dict[str, MetricValue]:
        cfg: dict[str, MetricValue] = {
            "provider": self.provider_name,
            "action_space": self.action_space,
            "invalid_policy": self.on_invalid_exhausted,
            "max_retries": self.max_retries,
        }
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

        # Decisions API requires >= 2 choices; also nothing to decide on a forced move.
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
        if len(candidates) < 2:
            forced = legal[0]
            self.context_builder.record_turn(game.get_state(), forced)
            return AgentResponse(
                action=forced,
                latency_ms=0.0,
                reasoning="Forced move (<2 candidate actions)",
                metadata={
                    "forced": True,
                    "provider": self.provider_name,
                    "action_space": self.action_space,
                },
            )

        if len(candidates) > MAX_DECISION_CHOICES:
            raise ValueError(
                f"Game '{game.name}' has {len(candidates)} candidate actions in "
                f"action_space={self.action_space!r}, exceeding the Decisions API limit of "
                f"{MAX_DECISION_CHOICES}. Use action_space='legal' or a generative LLM agent."
            )

        feedback: list[str] = []
        total_latency_ms = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        invalid_attempts = 0
        last_result: DecisionResult | None = None
        last_primary: ChoiceAnswer | None = None
        last_primary_name = "next_move"

        for _attempt in range(self.max_retries + 1):
            turn_ctx = self.context_builder.build_decision_context(
                game,
                candidate_actions=candidates,
                include_legal_actions=(self.action_space == "legal"),
                feedback=feedback or None,
            )
            last_primary_name = turn_ctx.primary_question_name
            request = DecisionRequest(
                model=self.model_name,
                input=turn_ctx.input,
                questions=turn_ctx.questions,
            )
            result = self.provider.decide(request)
            last_result = result
            total_latency_ms += result.latency_ms
            total_input_tokens += result.input_tokens
            total_output_tokens += result.output_tokens

            primary_choice = result.get_choice(turn_ctx.primary_question_name)
            last_primary = primary_choice

            canonical: str | None = None
            if primary_choice is not None:
                canonical = game.resolve_action(primary_choice.choice, legal)

            if canonical is not None and primary_choice is not None:
                self.context_builder.record_turn(game.get_state(), canonical)
                meta: dict[str, JsonValue] = {
                    "provider": self.provider_name,
                    "model": result.model or self.model_name,
                    "action_space": self.action_space,
                    "confidence": primary_choice.confidence,
                    "probabilities": dict(primary_choice.probabilities),
                    **result.metadata,
                }
                extras = _extract_extra_answers(result, turn_ctx.primary_question_name)
                if extras:
                    meta["extra_answers"] = extras
                return AgentResponse(
                    action=canonical,
                    latency_ms=round(total_latency_ms, 3),
                    reasoning=_format_prob_summary(primary_choice),
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    invalid_attempts=invalid_attempts,
                    used_fallback=False,
                    forfeit=False,
                    raw_output=result.raw_output,
                    metadata=meta,
                )

            invalid_attempts += 1
            if primary_choice is None:
                feedback.append(
                    "Previous attempt returned a refusal. You must select one of the provided actions."
                )
            else:
                feedback.append(game.explain_illegal_action(primary_choice.choice))

        # Retries exhausted — apply configured policy
        base_meta: dict[str, JsonValue] = {
            "provider": self.provider_name,
            "model": (last_result.model if last_result else None) or self.model_name,
            "action_space": self.action_space,
            "invalid_policy": self.on_invalid_exhausted,
        }
        if last_primary is not None:
            base_meta["confidence"] = last_primary.confidence
            base_meta["probabilities"] = dict(last_primary.probabilities)
        if last_result is not None:
            base_meta.update(last_result.metadata)
            extras = _extract_extra_answers(last_result, last_primary_name)
            if extras:
                base_meta["extra_answers"] = extras

        if self.on_invalid_exhausted == "prob_fallback":
            fallback_action = (
                _best_legal_from_probabilities(game, last_primary.probabilities, legal)
                if last_primary is not None
                else None
            )
            used_prob_rank = fallback_action is not None
            if fallback_action is None:
                fallback_action = self._rng.choice(legal)
            self.context_builder.record_turn(game.get_state(), fallback_action)
            reason = (
                f"Prob fallback ({fallback_action}) after {invalid_attempts} invalid attempt(s)"
                if used_prob_rank
                else f"Random fallback ({fallback_action}) after {invalid_attempts} invalid attempt(s)"
            )
            return AgentResponse(
                action=fallback_action,
                latency_ms=round(total_latency_ms, 3),
                reasoning=reason,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                invalid_attempts=invalid_attempts,
                used_fallback=True,
                forfeit=False,
                raw_output=last_result.raw_output if last_result else None,
                metadata=base_meta,
            )

        if self.on_invalid_exhausted == "random_fallback":
            fallback_action = self._rng.choice(legal)
            self.context_builder.record_turn(game.get_state(), fallback_action)
            return AgentResponse(
                action=fallback_action,
                latency_ms=round(total_latency_ms, 3),
                reasoning=f"Random fallback ({fallback_action}) after {invalid_attempts} invalid attempt(s)",
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                invalid_attempts=invalid_attempts,
                used_fallback=True,
                forfeit=False,
                raw_output=last_result.raw_output if last_result else None,
                metadata=base_meta,
            )

        # Default: "forfeit"
        self.context_builder.record_turn(game.get_state(), None)
        return AgentResponse(
            action=None,
            latency_ms=round(total_latency_ms, 3),
            reasoning=f"Forfeited after {invalid_attempts} invalid attempt(s)",
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            invalid_attempts=invalid_attempts,
            used_fallback=False,
            forfeit=True,
            raw_output=last_result.raw_output if last_result else None,
            metadata=base_meta,
        )
