"""Pluggable context builders for stateless System-1 and future history/vision agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field

from llm_game_bench.agents.llm.prompts.base import (
    GamePromptSpec,
    PromptRegistry,
    default_prompt_spec,
)
from llm_game_bench.agents.llm.providers.base import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionInput,
    DecisionQuestion,
)
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import GameState


class TurnContext(BaseModel):
    """Rendered multimodal input + decision questions for a single turn."""

    input: DecisionInput
    questions: list[DecisionQuestion] = Field(min_length=1)
    primary_question_name: str = "next_move"


class ContextBuilder(ABC):
    """Base strategy for constructing per-turn context (stateless, history, or multimodal)."""

    def reset(self) -> None:
        """Optional hook called at the start of each match to clear turn memory."""

    @abstractmethod
    def build_decision_context(
        self,
        game: Game,
        *,
        candidate_actions: list[str],
        include_legal_actions: bool = True,
        feedback: list[str] | None = None,
    ) -> TurnContext:
        """Construct the input payload and decision questions for the current turn."""

    def record_turn(self, state: GameState, action: str | None) -> None:
        """Optional hook called after each turn so stateful builders can record history."""


class StatelessContext(ContextBuilder):
    """System-1 stateless context: current observation + prompt spec, zero turn history."""

    def __init__(
        self,
        *,
        observation_mode: Literal["text", "json"] = "text",
        prompt_registry: PromptRegistry | None = None,
        prompt_variant: str = "default",
        prompt_override: GamePromptSpec | None = None,
    ) -> None:
        self.observation_mode = observation_mode
        self.prompt_registry = prompt_registry
        self.prompt_variant = prompt_variant
        self.prompt_override = prompt_override

    def _resolve_prompt_spec(self, game: Game) -> GamePromptSpec:
        if self.prompt_override is not None:
            return self.prompt_override
        if self.prompt_registry is not None:
            return self.prompt_registry.resolve(game, variant=self.prompt_variant)
        return default_prompt_spec(game)

    def build_decision_context(
        self,
        game: Game,
        *,
        candidate_actions: list[str],
        include_legal_actions: bool = True,
        feedback: list[str] | None = None,
    ) -> TurnContext:
        spec = self._resolve_prompt_spec(game)

        parts = [
            spec.system_rules,
            "",
            spec.observation_header,
            game.format_observation(
                mode=self.observation_mode,
                include_legal_actions=include_legal_actions,
            ),
        ]
        if feedback:
            parts.append("")
            parts.append("Corrections from previous attempt(s) on this exact turn:")
            for line in feedback:
                parts.append(f"- {line}")

        choices = [
            ChoiceOption(value=act, description=spec.action_descriptions.get(act, ""))
            for act in candidate_actions
        ]
        primary_question = ChoiceQuestion(
            name=spec.action_question_name,
            instructions=spec.action_instructions,
            choices=choices,
        )
        questions: list[DecisionQuestion] = [primary_question, *spec.extra_questions]

        return TurnContext(
            input="\n".join(parts),
            questions=questions,
            primary_question_name=spec.action_question_name,
        )
