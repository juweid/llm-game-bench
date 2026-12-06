"""Prompt specifications and named variants for 2048 Decision Model and LLM agents."""

from __future__ import annotations

from llm_game_bench.agents.llm.decision_plan import SingleChoicePlanner
from llm_game_bench.agents.llm.prompts.base import GamePromptSpec

ACTION_DESCRIPTIONS_2048: dict[str, str] = {
    "UP": "Slide all tiles upward and merge equal adjacent tiles.",
    "DOWN": "Slide all tiles downward and merge equal adjacent tiles.",
    "LEFT": "Slide all tiles left and merge equal adjacent tiles.",
    "RIGHT": "Slide all tiles right and merge equal adjacent tiles.",
}

BASE_RULES_2048 = (
    "You are playing 2048 on a 4x4 grid. Empty cells are shown as '.' (or 0 in JSON). "
    "Choosing a direction slides all tiles that way and merges equal adjacent tiles once per move, "
    "adding the merged value to the score; a new 2 or 4 tile then spawns in an empty cell. "
)

BASE_VISUAL_RULES_2048 = (
    "You are playing 2048 on a 4x4 grid shown in the image (dark blank squares are empty cells). "
    "Choosing a direction slides all tiles that way and merges equal adjacent tiles once per move, "
    "adding the merged value to the score; a new 2 or 4 tile then spawns in an empty cell. "
)

ACTION_INSTRUCTIONS_2048 = (
    "Choose the single best next move for this 2048 board to maximize long-term score and survival."
)

_MINIMAL_GOAL = "Goal: reach 2048 and maximize score."
_STRATEGY_GOAL = (
    "Goal: reach 2048 and maximize score by keeping the largest tile anchored in a corner, "
    "building monotonic tile chains, preserving empty cells, and avoiding deadlocks."
)
_CORNER_TL_GOAL = (
    "Goal: reach 2048 and maximize score. Keep your highest tile locked in the TOP-LEFT "
    "corner by strongly preferring LEFT and UP moves and avoiding RIGHT/DOWN unless forced."
)

PROMPT_SPEC_2048_MINIMAL = GamePromptSpec(
    system_rules=BASE_RULES_2048 + _MINIMAL_GOAL,
    visual_system_rules=BASE_VISUAL_RULES_2048 + _MINIMAL_GOAL,
    action_question_name="next_move",
    action_instructions=ACTION_INSTRUCTIONS_2048,
    action_descriptions=ACTION_DESCRIPTIONS_2048,
    observation_header="Current board state:",
    question_planner=SingleChoicePlanner(),
)

PROMPT_SPEC_2048_STRATEGY = PROMPT_SPEC_2048_MINIMAL.model_copy(
    update={
        "system_rules": BASE_RULES_2048 + _STRATEGY_GOAL,
        "visual_system_rules": BASE_VISUAL_RULES_2048 + _STRATEGY_GOAL,
    }
)

PROMPT_SPEC_2048_CORNER_TL = PROMPT_SPEC_2048_MINIMAL.model_copy(
    update={
        "system_rules": BASE_RULES_2048 + _CORNER_TL_GOAL,
        "visual_system_rules": BASE_VISUAL_RULES_2048 + _CORNER_TL_GOAL,
    }
)

# Default + named variants for reproducible prompt A/B benchmarks
SYSTEM_RULES_2048 = PROMPT_SPEC_2048_MINIMAL.system_rules
PROMPT_SPEC_2048 = PROMPT_SPEC_2048_MINIMAL

PROMPT_VARIANTS_2048: dict[str, GamePromptSpec] = {
    "default": PROMPT_SPEC_2048_MINIMAL,
    "minimal": PROMPT_SPEC_2048_MINIMAL,
    "strategy": PROMPT_SPEC_2048_STRATEGY,
    "corner-tl": PROMPT_SPEC_2048_CORNER_TL,
}
