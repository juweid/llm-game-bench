"""Prompt specifications and named variants for Snake Decision Model and LLM agents."""

from __future__ import annotations

from llm_game_bench.agents.llm.decision_plan import SingleChoicePlanner
from llm_game_bench.agents.llm.prompts.base import GamePromptSpec

ACTION_DESCRIPTIONS_SNAKE: dict[str, str] = {
    "UP": "Move the snake head one cell upward (row - 1).",
    "DOWN": "Move the snake head one cell downward (row + 1).",
    "LEFT": "Move the snake head one cell left (col - 1).",
    "RIGHT": "Move the snake head one cell right (col + 1).",
}

BASE_RULES_SNAKE = (
    "You are playing Snake on a grid. Symbols: 'H' is the snake head, 'o' is the body, "
    "'T' is the tail, 'F' is the food apple, and '.' is empty space. "
    "Each turn the snake moves 1 cell in the chosen direction. Eating 'F' grows the snake by 1 "
    "and adds +10 score. Hitting a wall or your own body immediately ends the game "
    "(moving onto the current tail cell 'T' is safe if you are not eating food on that move). "
    "Going 100 consecutive turns without eating an apple also ends the game. "
    "Reversing 180 degrees directly into your neck is illegal. "
)

BASE_VISUAL_RULES_SNAKE = (
    "You are playing Snake on the grid shown in the image. The bright green square with eyes is "
    "the snake head (eyes point in its current direction), the green segments fading darker lead "
    "to the tail, and the red circle is the food apple. "
    "Each turn the snake moves 1 cell in the chosen direction. Eating the apple grows the snake "
    "by 1 and adds +10 score. Hitting the outer wall or your own body ends the game. "
    "Going 100 consecutive turns without eating an apple also ends the game. "
    "Reversing 180 degrees directly into your neck is illegal. "
)

ACTION_INSTRUCTIONS_SNAKE = (
    "Choose the single best next direction for the snake to eat apples safely and maximize score."
)

_MINIMAL_GOAL = "Goal: eat apples, survive, and maximize snake length and score."
_STRATEGY_GOAL = (
    "Goal: eat apples, survive, and fill the board. Never move into a wall or your own body, "
    "avoid trapping yourself inside enclosed pockets with no path to your tail, and leave open "
    "corridors when steering toward the apple."
)

PROMPT_SPEC_SNAKE_MINIMAL = GamePromptSpec(
    system_rules=BASE_RULES_SNAKE + _MINIMAL_GOAL,
    visual_system_rules=BASE_VISUAL_RULES_SNAKE + _MINIMAL_GOAL,
    action_question_name="next_move",
    action_instructions=ACTION_INSTRUCTIONS_SNAKE,
    action_descriptions=ACTION_DESCRIPTIONS_SNAKE,
    observation_header="Current board state:",
    question_planner=SingleChoicePlanner(),
)

PROMPT_SPEC_SNAKE_STRATEGY = PROMPT_SPEC_SNAKE_MINIMAL.model_copy(
    update={
        "system_rules": BASE_RULES_SNAKE + _STRATEGY_GOAL,
        "visual_system_rules": BASE_VISUAL_RULES_SNAKE + _STRATEGY_GOAL,
    }
)

PROMPT_SPEC_SNAKE = PROMPT_SPEC_SNAKE_MINIMAL

PROMPT_VARIANTS_SNAKE: dict[str, GamePromptSpec] = {
    "default": PROMPT_SPEC_SNAKE_MINIMAL,
    "minimal": PROMPT_SPEC_SNAKE_MINIMAL,
    "strategy": PROMPT_SPEC_SNAKE_STRATEGY,
}
