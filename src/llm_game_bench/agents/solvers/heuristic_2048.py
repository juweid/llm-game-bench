"""1-ply heuristic lookahead solver for 2048."""

from __future__ import annotations

import time

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse
from llm_game_bench.games.game_2048.engine import ACTIONS, Game2048
from llm_game_bench.games.game_2048.heuristics import (
    board_to_bitboard,
    evaluate_bitboard,
    move_bitboard,
)


class Heuristic2048Agent(Agent):
    """Evaluates all immediate moves using the 2048 board heuristic (1-ply)."""

    name = "heuristic-2048"
    display_name = "Heuristic (1-ply)"

    def select_action(self, game: Game) -> AgentResponse:
        if not isinstance(game, Game2048):
            raise TypeError(f"{self.name} only supports Game2048, got {type(game).__name__}")

        t0 = time.perf_counter()
        bb = board_to_bitboard(game.board)
        scored: list[tuple[float, str]] = []

        for action in ACTIONS:
            moved = move_bitboard(bb, action)
            if moved != bb:
                scored.append((evaluate_bitboard(moved), action))

        if not scored:
            return AgentResponse(action=None, forfeit=True)

        scored.sort(reverse=True)
        best_score, best_action = scored[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        summary = " | ".join(f"{act}: {val:,.0f}" for val, act in scored)
        return AgentResponse(
            action=best_action,
            latency_ms=round(latency_ms, 3),
            reasoning=f"1-ply heuristic -> {summary}",
            metadata={"best_eval": best_score},
        )
