"""Fair deterministic lookahead solver for Match-3 (no peeking at unseen RNG refills)."""

from __future__ import annotations

import time

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse, MetricValue
from llm_game_bench.games.match3.engine import (
    GameMatch3,
    find_legal_swaps,
    format_swap_action,
    parse_swap_action,
    simulate_swap_no_refill,
)


class LookaheadMatch3Agent(Agent):
    """Evaluates legal Match-3 swaps using exact visible-tile gravity & 2-ply lookahead.

    Never peeks at future random refill tiles: empty spaces above dropped tiles
    remain `None`, so only guaranteed matches, guaranteed cascades from existing
    falling tiles, guaranteed follow-up moves, and lower-row disruption potential
    influence move selection.
    """

    name = "lookahead-match3"
    display_name = "Lookahead Solver (Match-3)"

    def __init__(
        self,
        *,
        depth: int = 2,
        second_ply_discount: float = 0.45,
        bottom_row_weight: float = 4.0,
    ) -> None:
        self.depth = max(1, min(2, int(depth)))
        self.second_ply_discount = float(second_ply_discount)
        self.bottom_row_weight = float(bottom_row_weight)

    def get_config(self) -> dict[str, MetricValue]:
        return {
            "depth": self.depth,
            "second_ply_discount": self.second_ply_discount,
            "bottom_row_weight": self.bottom_row_weight,
        }

    def select_action(self, game: Game) -> AgentResponse:
        if not isinstance(game, GameMatch3):
            raise TypeError(
                f"LookaheadMatch3Agent only supports GameMatch3, got {type(game).__name__}."
            )

        t0 = time.perf_counter()
        legal = game.legal_actions()
        if not legal:
            return AgentResponse(
                action=None,
                forfeit=True,
                reasoning="No legal Match-3 swaps available.",
            )

        if len(legal) == 1:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                action=legal[0],
                latency_ms=round(elapsed, 3),
                reasoning="Forced move (only 1 legal swap)",
            )

        best_action = legal[0]
        best_value = float("-inf")
        best_points = 0
        best_waves = 1
        best_followup = 0
        height_denom = max(1.0, float(game.height - 1))

        for action in legal:
            parsed = parse_swap_action(action)
            if parsed is None:
                continue
            ev = simulate_swap_no_refill(game.board, parsed[0], parsed[1])
            if not ev.valid:
                continue

            # Slight preference for clearing lower rows (disrupts more tiles -> higher cascade odds)
            bottom_bonus = (ev.avg_cleared_row / height_denom) * self.bottom_row_weight
            followup_points = 0

            if self.depth >= 2 and game.moves_left > 1:
                next_swaps = find_legal_swaps(ev.resulting_board)
                for np1, np2 in next_swaps:
                    ev2 = simulate_swap_no_refill(ev.resulting_board, np1, np2)
                    if ev2.valid and ev2.points > followup_points:
                        followup_points = ev2.points

            value = (
                float(ev.points)
                + self.second_ply_discount * float(followup_points)
                + bottom_bonus
            )
            if value > best_value:
                best_value = value
                best_action = action
                best_points = ev.points
                best_waves = ev.waves
                best_followup = followup_points

        elapsed = (time.perf_counter() - t0) * 1000.0
        reason = (
            f"expected>={best_points}pts ({best_waves}w)"
            + (f" + next>={best_followup}pts" if best_followup > 0 else "")
            + f" | val={best_value:.1f}"
        )
        return AgentResponse(
            action=best_action,
            latency_ms=round(elapsed, 3),
            reasoning=reason,
            metadata={
                "guaranteed_points": best_points,
                "guaranteed_waves": best_waves,
                "followup_points": best_followup,
                "eval_value": round(best_value, 2),
                "legal_swaps": len(legal),
            },
        )
