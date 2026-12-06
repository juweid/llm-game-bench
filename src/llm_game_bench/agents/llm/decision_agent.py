"""Decision Model agent using calibrated `/v1/decisions` choice queries."""

from __future__ import annotations

import random
from typing import Literal

from pydantic import JsonValue

from llm_game_bench.agents.llm.config import (
    default_decision_model,
    default_decision_provider,
)
from llm_game_bench.agents.llm.context import ContextBuilder, StatelessContext
from llm_game_bench.agents.llm.providers.base import (
    DecisionProvider,
    DecisionRequest,
    DecisionResult,
)
from llm_game_bench.agents.llm.providers.factory import build_decision_provider
from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse

type ActionSpaceMode = Literal["legal", "all"]
type InvalidExhaustedPolicy = Literal["forfeit", "random_fallback", "prob_fallback"]


def _format_prob_summary(result: DecisionResult) -> str:
    if not result.probabilities:
        return f"conf={result.confidence:.2f}"
    ordered = sorted(result.probabilities.items(), key=lambda kv: kv[1], reverse=True)
    probs_str = " ".join(f"{k}:{v:.2f}" for k, v in ordered)
    return f"conf={result.confidence:.2f} | {probs_str}"


def _best_legal_from_probabilities(
    probabilities: dict[str, float], legal_actions: list[str]
) -> str | None:
    best_action: str | None = None
    best_prob = -1.0
    legal_set = {a.upper(): a for a in legal_actions}
    for raw_action, prob in probabilities.items():
        canonical = legal_set.get(raw_action.strip().upper())
        if canonical is not None and prob > best_prob:
            best_prob = prob
            best_action = canonical
    return best_action


class DecisionAgent(Agent):
    """Plays games by querying a calibrated Decision Model via `DecisionProvider`."""

    def __init__(
        self,
        *,
        model: str | None = None,
        provider_name: str | None = None,
        provider: DecisionProvider | None = None,
        context_builder: ContextBuilder | None = None,
        action_space: ActionSpaceMode = "legal",
        max_retries: int = 3,
        on_invalid_exhausted: InvalidExhaustedPolicy = "forfeit",
        observation_mode: Literal["text", "json"] = "text",
        seed: int | None = None,
        agent_name: str = "decision",
        display_name: str | None = None,
    ) -> None:
        resolved_provider = (provider_name or "").strip().lower() or default_decision_provider()
        resolved_model = (model or "").strip() or default_decision_model(resolved_provider)
        self.name = agent_name
        self.provider_name = resolved_provider
        self.model_name = resolved_model
        short_model = resolved_model.split("/")[-1]
        self.display_name = display_name or f"Decision ({short_model})"

        self.provider: DecisionProvider = provider or build_decision_provider(resolved_provider)
        self.context_builder: ContextBuilder = context_builder or StatelessContext(
            observation_mode=observation_mode
        )
        self.action_space: ActionSpaceMode = action_space
        self.max_retries = max(0, max_retries)
        self.on_invalid_exhausted: InvalidExhaustedPolicy = on_invalid_exhausted
        self._base_seed = seed
        self._rng = random.Random(seed)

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

        # OpenAI-compatible Decisions API requires >= 2 choices; also nothing to decide.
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

        legal_lookup = {a.upper(): a for a in legal}
        feedback: list[str] = []
        total_latency_ms = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        invalid_attempts = 0
        last_result: DecisionResult | None = None

        for _attempt in range(self.max_retries + 1):
            turn_ctx = self.context_builder.build_decision_context(
                game,
                candidate_actions=candidates,
                include_legal_actions=(self.action_space == "legal"),
                feedback=feedback or None,
            )
            request = DecisionRequest(
                model=self.model_name,
                input_text=turn_ctx.input_text,
                instructions=turn_ctx.instructions,
                choices=turn_ctx.choices,
            )
            result = self.provider.decide(request)
            last_result = result
            total_latency_ms += result.latency_ms
            total_input_tokens += result.input_tokens
            total_output_tokens += result.output_tokens

            canonical: str | None = None
            if not result.refused and result.choice is not None:
                canonical = legal_lookup.get(result.choice.strip().upper())

            if canonical is not None:
                self.context_builder.record_turn(game.get_state(), canonical)
                meta: dict[str, JsonValue] = {
                    "provider": self.provider_name,
                    "model": result.model or self.model_name,
                    "action_space": self.action_space,
                    "confidence": result.confidence,
                    "probabilities": dict(result.probabilities),
                    **result.metadata,
                }
                return AgentResponse(
                    action=canonical,
                    latency_ms=round(total_latency_ms, 3),
                    reasoning=_format_prob_summary(result),
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    invalid_attempts=invalid_attempts,
                    used_fallback=False,
                    forfeit=False,
                    raw_output=result.raw_output,
                    metadata=meta,
                )

            invalid_attempts += 1
            if result.refused:
                feedback.append(
                    "Previous attempt returned a refusal. You must select one of the provided actions."
                )
            else:
                feedback.append(
                    f"Action '{result.choice}' is ILLEGAL on this board (it does not change the state). "
                    f"Do NOT choose '{result.choice}'. Pick a different direction that moves or merges at least one tile."
                )

        # Retries exhausted — apply configured policy
        base_meta: dict[str, JsonValue] = {
            "provider": self.provider_name,
            "model": (last_result.model if last_result else None) or self.model_name,
            "action_space": self.action_space,
            "invalid_policy": self.on_invalid_exhausted,
        }
        if last_result is not None:
            base_meta["confidence"] = last_result.confidence
            base_meta["probabilities"] = dict(last_result.probabilities)
            base_meta.update(last_result.metadata)

        if self.on_invalid_exhausted == "prob_fallback":
            fallback_action = (
                _best_legal_from_probabilities(last_result.probabilities, legal)
                if last_result is not None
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
