"""Prompt specifications and multi-planner variants for Match-3 agents."""

from __future__ import annotations

from llm_game_bench.agents.llm.decision_plan import (
    ChoiceFactor,
    FactoredChoicePlanner,
    ScoredCandidatePlanner,
    SingleChoicePlanner,
)
from llm_game_bench.agents.llm.prompts.base import GamePromptSpec
from llm_game_bench.agents.llm.providers.base import ScoreLevel
from llm_game_bench.games.match3.engine import (
    combine_swap_factors,
    split_swap_factors,
)

BASE_RULES_MATCH3 = (
    "You are playing Match-3 on a grid with column letters (A, B, ...) across the top "
    "and row numbers (1, 2, ...) down the left. Each cell holds a colored gem letter "
    "(R=Red, G=Green, B=Blue, Y=Yellow, P=Purple). "
    "A move swaps two orthogonally adjacent tiles, written as 'A1-B1' (horizontal) or "
    "'A1-A2' (vertical). Only swaps that create at least one horizontal or vertical run of "
    "3 or more identical tiles are legal. Matched tiles clear, tiles above fall down by "
    "gravity, and new tiles drop in from the top. Chain cascades automatically clear with "
    "increasing multipliers (wave 1 = 1x, wave 2 = 2x, wave 3 = 3x, ...). "
    "Scoring per wave: (10 * tiles_cleared + bonus) * wave_number, where a 4-match gives "
    "+20 bonus and a 5+ or L/T-shaped match gives +50 bonus. The game lasts 25 moves. "
)

BASE_VISUAL_RULES_MATCH3 = (
    "You are playing Match-3 on the grid shown in the image. Column letters (A, B, ...) "
    "are labeled along the top and row numbers (1, 2, ...) along the left. "
    "Each gem type has a unique color and shape: Red Circle (R), Green Triangle (G), "
    "Blue Diamond (B), Yellow Square (Y), and Purple Hexagon (P). "
    "A move swaps two orthogonally adjacent tiles, written as 'A1-B1' (horizontal) or "
    "'A1-A2' (vertical). Only swaps that create at least one horizontal or vertical line of "
    "3 or more matching gems are legal. Matched gems clear, gems above fall down, and "
    "chain cascades multiply points (1x, 2x, 3x, ...). Scoring per wave: "
    "(10 * tiles_cleared + bonus) * wave_number (+20 for 4-match, +50 for 5+ or L/T match). "
    "The game lasts 25 moves. "
)

ACTION_INSTRUCTIONS_MATCH3 = (
    "Choose the highest-value adjacent swap (e.g. 'A1-B1' or 'C3-C4') to play next."
)

_MINIMAL_GOAL = "Goal: maximize total score over the available moves."
_STRATEGY_GOAL = (
    "Goal: maximize total score over the available moves. "
    "Prioritize swaps that create 5-in-a-row, L/T intersections (+50 bonus), or 4-in-a-row "
    "(+20 bonus) over plain 3-matches. When two swaps score similarly, prefer swaps that "
    "trigger a guaranteed gravity cascade (2x+ wave multiplier) or clear tiles lower on the "
    "board (higher row numbers), which shifts more columns and creates more cascade chances."
)

FACTORED_PLANNER_MATCH3 = FactoredChoicePlanner(
    factors=[
        ChoiceFactor(
            name="anchor_cell",
            instructions=(
                "Choose the top-left anchor cell coordinate (e.g. A1, C4) of the best "
                "adjacent swap. Horizontal swaps use the left cell; vertical swaps use the top cell."
            ),
            extract=lambda action: split_swap_factors(action)[0],
        ),
        ChoiceFactor(
            name="swap_dir",
            instructions=(
                "Choose whether to swap that anchor cell with its neighbor to the RIGHT "
                "or DOWN."
            ),
            extract=lambda action: split_swap_factors(action)[1],
            descriptions={
                "RIGHT": "Swap anchor cell horizontally with the cell to its right.",
                "DOWN": "Swap anchor cell vertically with the cell directly below it.",
            },
        ),
    ],
    combine=lambda vals: combine_swap_factors(vals["anchor_cell"], vals["swap_dir"]),
)

MATCH3_SCORE_LEVELS: tuple[ScoreLevel, ...] = (
    ScoreLevel(
        label="invalid",
        description="Illegal swap: does not create a 3-in-a-row match.",
    ),
    ScoreLevel(
        label="basic_3",
        description="Valid plain 3-match near the top with low cascade potential.",
    ),
    ScoreLevel(
        label="good_3_cascade",
        description="Strong 3-match lower on the board or likely to trigger a follow-up cascade.",
    ),
    ScoreLevel(
        label="great_4plus",
        description="High-value 4-match, 5-match, L/T intersection, or guaranteed multi-wave cascade.",
    ),
)

SCORED_PLANNER_MATCH3 = ScoredCandidatePlanner(
    question_type="score",
    levels=MATCH3_SCORE_LEVELS,
    instructions_template="Rate the move quality of adjacent swap '{action}' in the current board.",
    pick="max",
)

PROMPT_SPEC_MATCH3_MINIMAL = GamePromptSpec(
    system_rules=BASE_RULES_MATCH3 + _MINIMAL_GOAL,
    visual_system_rules=BASE_VISUAL_RULES_MATCH3 + _MINIMAL_GOAL,
    action_question_name="next_move",
    action_instructions=ACTION_INSTRUCTIONS_MATCH3,
    observation_header="Current board state:",
    question_planner=SingleChoicePlanner(),
)

PROMPT_SPEC_MATCH3_STRATEGY = PROMPT_SPEC_MATCH3_MINIMAL.model_copy(
    update={
        "system_rules": BASE_RULES_MATCH3 + _STRATEGY_GOAL,
        "visual_system_rules": BASE_VISUAL_RULES_MATCH3 + _STRATEGY_GOAL,
    }
)

PROMPT_SPEC_MATCH3_FACTORED = PROMPT_SPEC_MATCH3_STRATEGY.model_copy(
    update={
        "question_planner": FACTORED_PLANNER_MATCH3,
    }
)

PROMPT_SPEC_MATCH3_SCORED = PROMPT_SPEC_MATCH3_STRATEGY.model_copy(
    update={
        "question_planner": SCORED_PLANNER_MATCH3,
    }
)

PROMPT_SPEC_MATCH3 = PROMPT_SPEC_MATCH3_MINIMAL

PROMPT_VARIANTS_MATCH3: dict[str, GamePromptSpec] = {
    "default": PROMPT_SPEC_MATCH3_MINIMAL,
    "minimal": PROMPT_SPEC_MATCH3_MINIMAL,
    "strategy": PROMPT_SPEC_MATCH3_STRATEGY,
    "factored": PROMPT_SPEC_MATCH3_FACTORED,
    "scored": PROMPT_SPEC_MATCH3_SCORED,
}
