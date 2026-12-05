"""Pluggable context builders for stateless System-1 and future history-aware agents."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

from llm_game_bench.agents.llm.providers.base import ChoiceOption
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import GameState
from llm_game_bench.games.game_2048.prompts import (
    DECISION_INSTRUCTIONS_2048,
    build_2048_choice_options,
    format_2048_decision_input,
)


class TurnContext(BaseModel):
    """Rendered input + question instructions + choices for one decision turn."""

    input_text: str
    instructions: str
    choices: list[ChoiceOption]


class ContextBuilder(Protocol):
    """Strategy interface for constructing per-turn context (stateless or stateful)."""

    def reset(self) -> None: ...

    def build_decision_context(
        self,
        game: Game,
        *,
        candidate_actions: list[str],
        include_legal_actions: bool = True,
        feedback: list[str] | None = None,
    ) -> TurnContext: ...

    def record_turn(self, state: GameState, action: str | None) -> None: ...


class StatelessContext:
    """System-1 stateless context: current observation + rules, zero turn history."""

    def __init__(self, *, observation_mode: Literal["text", "json"] = "text") -> None:
        self.observation_mode = observation_mode

    def reset(self) -> None:
        # Stateless builder keeps no turn history.
        return

    def build_decision_context(
        self,
        game: Game,
        *,
        candidate_actions: list[str],
        include_legal_actions: bool = True,
        feedback: list[str] | None = None,
    ) -> TurnContext:
        if game.name == "2048":
            return TurnContext(
                input_text=format_2048_decision_input(
                    game,
                    observation_mode=self.observation_mode,
                    include_legal_actions=include_legal_actions,
                    feedback=feedback,
                ),
                instructions=DECISION_INSTRUCTIONS_2048,
                choices=build_2048_choice_options(candidate_actions),
            )

        # Generic game-agnostic fallback for future games
        parts = [
            f"You are playing {game.display_name}. Choose the strongest legal move.",
            "",
            game.format_observation(
                mode=self.observation_mode,
                include_legal_actions=include_legal_actions,
            ),
        ]
        if feedback:
            parts.append("")
            parts.extend(f"- {line}" for line in feedback)
        return TurnContext(
            input_text="\n".join(parts),
            instructions=f"Choose the single best next action for {game.display_name}.",
            choices=[ChoiceOption(value=act) for act in candidate_actions],
        )

    def record_turn(self, state: GameState, action: str | None) -> None:
        # Hook reserved for future WindowedHistoryContext / ChatHistoryContext.
        return
