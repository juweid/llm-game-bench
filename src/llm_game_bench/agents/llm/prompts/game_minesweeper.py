"""Prompt specifications and multi-planner variants for Minesweeper agents."""

from __future__ import annotations

from llm_game_bench.agents.llm.decision_plan import (
    ChoiceFactor,
    FactoredChoicePlanner,
    ScoredCandidatePlanner,
    SingleChoicePlanner,
)
from llm_game_bench.agents.llm.prompts.base import GamePromptSpec
from llm_game_bench.core.game import Game
from llm_game_bench.games.minesweeper.deduction import neighbors
from llm_game_bench.games.minesweeper.engine import (
    GameMinesweeper,
    coord_to_label,
    parse_coord_label,
    split_coord_factors,
)


def minesweeper_frontier_candidates(
    game: Game,
    candidate_actions: list[str],
) -> list[str]:
    """Filter candidate actions to unrevealed cells touching at least one revealed clue.

    On turn 1 (no cells revealed yet), returns a compact symmetric set of opening
    candidates (center + quadrants + corners) so scoring stays token-efficient
    even on larger boards. Falls back to `candidate_actions` if no frontier exists.
    """
    if not isinstance(game, GameMinesweeper):
        return candidate_actions

    revealed = game.revealed_clues
    if not revealed:
        mid_r, mid_c = game.height // 2, game.width // 2
        q_r, q_c = max(0, game.height // 4), max(0, game.width // 4)
        opening_coords = dict.fromkeys(
            [
                (mid_r, mid_c),
                (q_r, q_c),
                (q_r, game.width - 1 - q_c),
                (game.height - 1 - q_r, q_c),
                (game.height - 1 - q_r, game.width - 1 - q_c),
                (0, 0),
                (0, game.width - 1),
                (game.height - 1, 0),
                (game.height - 1, game.width - 1),
            ]
        )
        opening_labels = {coord_to_label(r, c) for (r, c) in opening_coords}
        filtered = [
            act
            for act in candidate_actions
            if (act.split("_", 1)[1] if "_" in act else act).upper() in opening_labels
        ]
        return filtered if len(filtered) >= 2 else candidate_actions

    frontier_coords = {
        nb
        for clue_coord, clue_val in revealed.items()
        if clue_val > 0
        for nb in neighbors(clue_coord, game.width, game.height)
        if nb not in revealed
    }
    if not frontier_coords:
        return candidate_actions

    filtered_frontier: list[str] = []
    for act in candidate_actions:
        token = act.split("_", 1)[1] if "_" in act else act
        coord = parse_coord_label(token)
        if coord is not None and coord in frontier_coords:
            filtered_frontier.append(act)
    return filtered_frontier if filtered_frontier else candidate_actions

BASE_RULES_MINESWEEPER = (
    "You are playing Minesweeper on a grid with column letters (A, B, ...) across the top "
    "and row numbers (1, 2, ...) down the left. Symbols: '#' is an unrevealed cell, "
    "'.' is a revealed 0 (no adjacent mines), '1'-'8' shows how many of the 8 surrounding "
    "neighbors contain a mine, and 'F' (if present) is a flagged cell. "
    "The opening area is already revealed and every board is logically solvable without guessing. "
    "Choosing an unrevealed cell reveals it (and flood-fills connected zeros). "
    "Revealing a mine immediately ends the game; revealing every safe cell wins. "
)

BASE_VISUAL_RULES_MINESWEEPER = (
    "You are playing Minesweeper on the grid shown in the image. Column letters (A, B, ...) "
    "are labeled along the top and row numbers (1, 2, ...) along the left. "
    "Raised slate tiles are unrevealed cells; flat dark tiles are revealed safe cells "
    "(blank = 0 adjacent mines, colored numbers 1-8 = count of mines in the 8 surrounding "
    "neighbors). The opening area is already revealed and every board is logically solvable "
    "without guessing. Revealing a mine loses immediately; revealing all safe cells wins. "
)

ACTION_INSTRUCTIONS_MINESWEEPER = (
    "Choose the safest unrevealed cell coordinate (e.g. E5) to reveal next."
)

_MINIMAL_GOAL = "Goal: reveal every safe cell without hitting a mine."
_STRATEGY_GOAL = (
    "Goal: reveal every safe cell without hitting a mine. "
    "Inspect revealed numbers along the frontier: if a number N touches exactly N "
    "hidden cells, all of them are mines; if all N mines adjacent to a number are already "
    "identified, every other hidden neighbor of that number is 100% safe to reveal. "
    "Every board is solvable by logic alone — always choose a logically guaranteed safe cell."
)

FACTORED_PLANNER_MINESWEEPER = FactoredChoicePlanner(
    factors=[
        ChoiceFactor(
            name="col",
            instructions="Choose the column letter (A, B, ...) of the safest unrevealed cell to reveal.",
            extract=lambda action: split_coord_factors(action)[0],
        ),
        ChoiceFactor(
            name="row",
            instructions="Choose the row number (1, 2, ...) of the safest unrevealed cell to reveal.",
            extract=lambda action: split_coord_factors(action)[1],
        ),
    ],
    combine=lambda vals: f"{vals['col']}{vals['row']}",
)

SCORED_PLANNER_MINESWEEPER = ScoredCandidatePlanner(
    question_type="predicate",
    instructions_template="Is unrevealed cell '{action}' safe to reveal (not a mine)?",
    true_description="Safe to reveal (not a mine).",
    false_description="Likely a mine (unsafe to reveal).",
)

SCORED_FRONTIER_PLANNER_MINESWEEPER = ScoredCandidatePlanner(
    question_type="predicate",
    instructions_template="Is frontier cell '{action}' safe to reveal (not a mine)?",
    true_description="Safe to reveal (not a mine).",
    false_description="Likely a mine (unsafe to reveal).",
    candidate_filter=minesweeper_frontier_candidates,
    pick="max",
)

SCORED_FRONTIER_MINE_PLANNER_MINESWEEPER = ScoredCandidatePlanner(
    question_type="predicate",
    instructions_template="Does frontier cell '{action}' contain a mine?",
    true_description="Contains a mine.",
    false_description="Safe cell (no mine).",
    candidate_filter=minesweeper_frontier_candidates,
    pick="min",
)

PROMPT_SPEC_MINESWEEPER_MINIMAL = GamePromptSpec(
    system_rules=BASE_RULES_MINESWEEPER + _MINIMAL_GOAL,
    visual_system_rules=BASE_VISUAL_RULES_MINESWEEPER + _MINIMAL_GOAL,
    action_question_name="next_move",
    action_instructions=ACTION_INSTRUCTIONS_MINESWEEPER,
    observation_header="Current board state:",
    question_planner=SingleChoicePlanner(),
)

PROMPT_SPEC_MINESWEEPER_STRATEGY = PROMPT_SPEC_MINESWEEPER_MINIMAL.model_copy(
    update={
        "system_rules": BASE_RULES_MINESWEEPER + _STRATEGY_GOAL,
        "visual_system_rules": BASE_VISUAL_RULES_MINESWEEPER + _STRATEGY_GOAL,
    }
)

PROMPT_SPEC_MINESWEEPER_FACTORED = PROMPT_SPEC_MINESWEEPER_STRATEGY.model_copy(
    update={
        "question_planner": FACTORED_PLANNER_MINESWEEPER,
    }
)

PROMPT_SPEC_MINESWEEPER_SCORED = PROMPT_SPEC_MINESWEEPER_STRATEGY.model_copy(
    update={
        "question_planner": SCORED_PLANNER_MINESWEEPER,
    }
)

PROMPT_SPEC_MINESWEEPER_SCORED_FRONTIER = PROMPT_SPEC_MINESWEEPER_STRATEGY.model_copy(
    update={
        "question_planner": SCORED_FRONTIER_PLANNER_MINESWEEPER,
    }
)

PROMPT_SPEC_MINESWEEPER_SCORED_FRONTIER_MINE = PROMPT_SPEC_MINESWEEPER_STRATEGY.model_copy(
    update={
        "question_planner": SCORED_FRONTIER_MINE_PLANNER_MINESWEEPER,
    }
)

PROMPT_SPEC_MINESWEEPER = PROMPT_SPEC_MINESWEEPER_MINIMAL

PROMPT_VARIANTS_MINESWEEPER: dict[str, GamePromptSpec] = {
    "default": PROMPT_SPEC_MINESWEEPER_MINIMAL,
    "minimal": PROMPT_SPEC_MINESWEEPER_MINIMAL,
    "strategy": PROMPT_SPEC_MINESWEEPER_STRATEGY,
    "factored": PROMPT_SPEC_MINESWEEPER_FACTORED,
    "scored": PROMPT_SPEC_MINESWEEPER_SCORED,
    "scored-frontier": PROMPT_SPEC_MINESWEEPER_SCORED_FRONTIER,
    "scored-frontier-mine": PROMPT_SPEC_MINESWEEPER_SCORED_FRONTIER_MINE,
}
