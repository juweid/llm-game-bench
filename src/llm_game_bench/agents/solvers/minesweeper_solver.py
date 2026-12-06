"""Classical constraint-satisfaction + probability solver for Minesweeper."""

from __future__ import annotations

import time

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse
from llm_game_bench.games.minesweeper import (
    Coord,
    GameMinesweeper,
    analyze_minesweeper,
    coord_to_label,
)
from llm_game_bench.games.minesweeper.deduction import neighbors


def _format_reveal_action(game: GameMinesweeper, coord: Coord) -> str:
    label = coord_to_label(coord[0], coord[1])
    return f"REVEAL_{label}" if game.allow_flags else label


class ConstraintMinesweeperAgent(Agent):
    """Strong classical Minesweeper solver using coupled-subset deduction + exact probabilities."""

    name = "constraint-minesweeper"
    display_name = "Constraint Solver (Minesweeper)"

    def select_action(self, game: Game) -> AgentResponse:
        if not isinstance(game, GameMinesweeper):
            raise TypeError(
                f"ConstraintMinesweeperAgent only supports GameMinesweeper, got {type(game).__name__}."
            )

        t0 = time.perf_counter()
        legal = game.legal_actions()
        if not legal:
            return AgentResponse(action=None, forfeit=True, reasoning="No legal actions.")

        revealed = game.revealed_clues
        flagged = game.flagged

        # Opening move: pick the center cell to maximize first-click flood-fill
        if not revealed:
            center: Coord = (game.height // 2, game.width // 2)
            action = _format_reveal_action(game, center)
            if action not in legal:
                action = legal[0]
            elapsed = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                action=action,
                latency_ms=round(elapsed, 3),
                reasoning=f"opening_center({action})",
            )

        analysis = analyze_minesweeper(
            width=game.width,
            height=game.height,
            num_mines=game.num_mines,
            revealed_clues=revealed,
        )

        # 1. Pick a guaranteed-safe cell if one exists (prefer cells with most revealed neighbors)
        safe_candidates = [
            cell
            for cell in analysis.safe_cells
            if (not game.allow_flags or cell not in flagged)
        ]
        if safe_candidates:
            best_safe = max(
                safe_candidates,
                key=lambda cell: (
                    sum(1 for nb in neighbors(cell, game.width, game.height) if nb in revealed),
                    -cell[0],
                    -cell[1],
                ),
            )
            action = _format_reveal_action(game, best_safe)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                action=action,
                latency_ms=round(elapsed, 3),
                reasoning=f"deduced_safe({len(safe_candidates)} available)",
            )

        # 2. Forced guess: pick the unrevealed cell with minimum estimated mine probability
        guess_pool = [
            (cell, prob)
            for cell, prob in analysis.mine_probabilities.items()
            if (not game.allow_flags or cell not in flagged)
        ]
        if guess_pool:
            # Break probability ties by preferring corners/edges (fewer neighbors)
            best_cell, best_prob = min(
                guess_pool,
                key=lambda item: (
                    round(item[1], 6),
                    len(neighbors(item[0], game.width, game.height)),
                    item[0][0],
                    item[0][1],
                ),
            )
            action = _format_reveal_action(game, best_cell)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                action=action,
                latency_ms=round(elapsed, 3),
                reasoning=f"min_risk_guess(p_mine={best_prob:.2f})",
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(
            action=legal[0],
            latency_ms=round(elapsed, 3),
            reasoning="fallback_first_legal",
        )
