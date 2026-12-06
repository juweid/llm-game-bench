"""Pluggable context builders for stateless System-1 and future history/vision agents."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field

from llm_game_bench.agents.llm.decision_plan import (
    DEFAULT_QUESTION_PLANNER,
    DecisionQuestionPlanner,
    DecodedDecision,
)
from llm_game_bench.agents.llm.prompts.base import (
    GamePromptSpec,
    PromptRegistry,
    default_prompt_spec,
)
from llm_game_bench.agents.llm.providers.base import (
    DecisionAnswer,
    DecisionInput,
    DecisionQuestion,
    ImagePart,
    TextPart,
)
from llm_game_bench.agents.llm.renderers.base import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    ImageDetail,
    RendererRegistry,
)
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import GameState

type ObservationMode = Literal["text", "json", "image"]
SUPPORTED_OBSERVATION_MODES: tuple[ObservationMode, ...] = (
    "text",
    "json",
    "image",
)
IMAGE_OBSERVATION_MODES: frozenset[str] = frozenset({"image"})


class TurnContext(BaseModel):
    """Rendered multimodal input + uniform list of decision questions for a single turn."""

    input: DecisionInput
    questions: list[DecisionQuestion] = Field(min_length=1)


class TurnLLMContext(BaseModel):
    """Rendered system instructions + multimodal user input for `/v1/responses` LLMs."""

    instructions: str
    input: DecisionInput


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

    def build_llm_context(
        self,
        game: Game,
        *,
        candidate_actions: list[str],
        include_legal_actions: bool = True,
        structured_output: bool = True,
        feedback: list[str] | None = None,
    ) -> TurnLLMContext:
        """Construct instructions and user input for a generative/reasoning LLM."""
        turn = self.build_decision_context(
            game,
            candidate_actions=candidate_actions,
            include_legal_actions=include_legal_actions,
            feedback=feedback,
        )
        candidates_str = ", ".join(candidate_actions)
        fmt = (
            f'Respond with JSON matching {{"action": "<move>"}} choosing from: {candidates_str}.'
            if structured_output
            else f"Respond with ONLY the chosen action name from: {candidates_str}."
        )
        return TurnLLMContext(instructions=fmt, input=turn.input)

    def decode_decision_answers(
        self,
        game: Game,
        answers: dict[str, DecisionAnswer],
        *,
        legal_actions: list[str],
        candidate_actions: list[str],
    ) -> DecodedDecision:
        """Decode the returned `answers` dict into a `DecodedDecision`."""
        return DEFAULT_QUESTION_PLANNER.decode_answers(
            answers,
            game,
            default_prompt_spec(game),
            legal_actions=legal_actions,
            candidate_actions=candidate_actions,
        )

    def record_turn(self, state: GameState, action: str | None) -> None:
        """Optional hook called after each turn so stateful builders can record history."""


class StatelessContext(ContextBuilder):
    """System-1 stateless context supporting text, JSON, and image observations."""

    def __init__(
        self,
        *,
        observation_mode: ObservationMode = "text",
        prompt_registry: PromptRegistry | None = None,
        prompt_variant: str = "default",
        prompt_override: GamePromptSpec | None = None,
        renderer_registry: RendererRegistry | None = None,
        image_size: int = DEFAULT_IMAGE_SIZE,
        image_detail: ImageDetail = DEFAULT_IMAGE_DETAIL,
    ) -> None:
        self.observation_mode: ObservationMode = observation_mode
        self.prompt_registry = prompt_registry
        self.prompt_variant = prompt_variant
        self.prompt_override = prompt_override
        self.renderer_registry = renderer_registry
        self.image_size = max(96, int(image_size))
        self.image_detail: ImageDetail = image_detail
        self._cached_image_key: tuple[str, int, int, str, int, str] | None = None
        self._cached_image: ImagePart | None = None

    def reset(self) -> None:
        self._cached_image_key = None
        self._cached_image = None

    def _resolve_prompt_spec(self, game: Game) -> GamePromptSpec:
        if self.prompt_override is not None:
            return self.prompt_override
        if self.prompt_registry is not None:
            return self.prompt_registry.resolve(game, variant=self.prompt_variant)
        return default_prompt_spec(game)

    def _render_image(self, game: Game, state: GameState) -> ImagePart:
        renderer = (
            self.renderer_registry.get(game.name)
            if self.renderer_registry is not None
            else None
        )
        if renderer is None:
            raise ValueError(
                f"Game '{game.name}' does not have an image renderer registered for "
                f"observation_mode={self.observation_mode!r}. Use 'text' or 'json'."
            )
        board_sig = json.dumps(state.board, sort_keys=True, separators=(",", ":"))
        cache_key = (
            game.name,
            state.turn,
            state.score,
            board_sig,
            self.image_size,
            self.image_detail,
        )
        if self._cached_image is not None and self._cached_image_key == cache_key:
            return self._cached_image

        image_part = renderer(state, size=self.image_size, detail=self.image_detail)
        self._cached_image_key = cache_key
        self._cached_image = image_part
        return image_part

    def _resolve_planner(self, spec: GamePromptSpec) -> DecisionQuestionPlanner:
        return spec.question_planner or DEFAULT_QUESTION_PLANNER

    def decode_decision_answers(
        self,
        game: Game,
        answers: dict[str, DecisionAnswer],
        *,
        legal_actions: list[str],
        candidate_actions: list[str],
    ) -> DecodedDecision:
        spec = self._resolve_prompt_spec(game)
        planner = self._resolve_planner(spec)
        return planner.decode_answers(
            answers,
            game,
            spec,
            legal_actions=legal_actions,
            candidate_actions=candidate_actions,
        )

    def build_decision_context(
        self,
        game: Game,
        *,
        candidate_actions: list[str],
        include_legal_actions: bool = True,
        feedback: list[str] | None = None,
    ) -> TurnContext:
        spec = self._resolve_prompt_spec(game)
        planner = self._resolve_planner(spec)
        questions = planner.build_questions(
            game,
            spec,
            candidate_actions=candidate_actions,
        )

        if self.observation_mode in IMAGE_OBSERVATION_MODES:
            state = game.get_state()
            image_part = self._render_image(game, state)
            rules = spec.visual_system_rules or spec.system_rules
            status_fields = [f"Score: {state.score}", f"Turn: {state.turn}"]
            if include_legal_actions:
                legal_str = ", ".join(game.legal_actions())
                status_fields.append(f"Legal Actions: {legal_str}")
            text_parts = [rules, "", " | ".join(status_fields)]
            if feedback:
                text_parts.append("")
                text_parts.append("Corrections from previous attempt(s) on this exact turn:")
                for line in feedback:
                    text_parts.append(f"- {line}")

            return TurnContext(
                input=[TextPart(text="\n".join(text_parts)), image_part],
                questions=questions,
            )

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

        return TurnContext(
            input="\n".join(parts),
            questions=questions,
        )

    def build_llm_context(
        self,
        game: Game,
        *,
        candidate_actions: list[str],
        include_legal_actions: bool = True,
        structured_output: bool = True,
        feedback: list[str] | None = None,
    ) -> TurnLLMContext:
        spec = self._resolve_prompt_spec(game)
        is_image = self.observation_mode in IMAGE_OBSERVATION_MODES
        rules = (spec.visual_system_rules or spec.system_rules) if is_image else spec.system_rules

        candidates_str = ", ".join(candidate_actions)
        if structured_output:
            output_rule = (
                f'Return a JSON object {{"action": "<move>"}} where <move> is one of: '
                f"{candidates_str}."
            )
        else:
            output_rule = f"Reply with ONLY one action name from: {candidates_str}."

        instructions = "\n\n".join([rules, spec.action_instructions, output_rule])

        if is_image:
            state = game.get_state()
            image_part = self._render_image(game, state)
            status_fields = [f"Score: {state.score}", f"Turn: {state.turn}"]
            if include_legal_actions:
                status_fields.append(f"Legal Actions: {', '.join(game.legal_actions())}")
            user_parts = [" | ".join(status_fields)]
            if feedback:
                user_parts.append("")
                user_parts.append("Corrections from previous attempt(s) on this exact turn:")
                for line in feedback:
                    user_parts.append(f"- {line}")
            return TurnLLMContext(
                instructions=instructions,
                input=[TextPart(text="\n".join(user_parts)), image_part],
            )

        user_parts = [
            spec.observation_header,
            game.format_observation(
                mode=self.observation_mode,
                include_legal_actions=include_legal_actions,
            ),
        ]
        if feedback:
            user_parts.append("")
            user_parts.append("Corrections from previous attempt(s) on this exact turn:")
            for line in feedback:
                user_parts.append(f"- {line}")

        return TurnLLMContext(
            instructions=instructions,
            input="\n".join(user_parts),
        )
