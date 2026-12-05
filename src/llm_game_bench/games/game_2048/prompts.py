"""2048 prompt and choice formatting for Decision Models and future LLM agents."""

from __future__ import annotations

from llm_game_bench.agents.llm.providers.base import ChoiceOption
from llm_game_bench.core.game import Game
from llm_game_bench.games.game_2048.engine import ACTIONS

ALL_ACTIONS_2048: tuple[str, ...] = ACTIONS

ACTION_DESCRIPTIONS: dict[str, str] = {
    "UP": "Slide all tiles upward and merge equal adjacent tiles.",
    "DOWN": "Slide all tiles downward and merge equal adjacent tiles.",
    "LEFT": "Slide all tiles left and merge equal adjacent tiles.",
    "RIGHT": "Slide all tiles right and merge equal adjacent tiles.",
}

SYSTEM_RULES_2048 = (
    "You are playing 2048 on a 4x4 grid. Empty cells are shown as '.' (or 0 in JSON). "
    "Choosing a direction slides all tiles that way and merges equal adjacent tiles once per move, "
    "adding the merged value to the score; a new 2 or 4 tile then spawns in an empty cell. "
    "Goal: reach 2048 and maximize score by keeping the largest tile anchored in a corner, "
    "building monotonic tile chains, preserving empty cells, and avoiding deadlocks."
)

DECISION_INSTRUCTIONS_2048 = (
    "Choose the single best next move for this 2048 board to maximize long-term score and survival."
)


def build_2048_choice_options(actions: list[str]) -> list[ChoiceOption]:
    """Build typed `ChoiceOption` items for the candidate 2048 actions."""
    return [
        ChoiceOption(value=act, description=ACTION_DESCRIPTIONS.get(act, ""))
        for act in actions
    ]


def format_2048_decision_input(
    game: Game,
    *,
    observation_mode: str = "text",
    include_legal_actions: bool = True,
    feedback: list[str] | None = None,
) -> str:
    """Format the stateless System-1 input text for a 2048 decision query."""
    parts = [
        SYSTEM_RULES_2048,
        "",
        "Current board state:",
        game.format_observation(
            mode=observation_mode,
            include_legal_actions=include_legal_actions,
        ),
    ]
    if feedback:
        parts.append("")
        parts.append("Corrections from previous attempt(s) on this exact turn:")
        for line in feedback:
            parts.append(f"- {line}")
    return "\n".join(parts)
