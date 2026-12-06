"""Expectimax search solver for 2048 using 64-bit bitboards.

Uses adaptive search depth, probability-cutoff pruning on chance nodes,
inlined bitboard lookup tables, and a per-move transposition table for
fast, high-scoring play (routinely 2048–4096+ at ~3–25 ms/move in pure Python).
"""

from __future__ import annotations

import time

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse, MetricValue
from llm_game_bench.games.game_2048.engine import Game2048
from llm_game_bench.games.game_2048.heuristics import (
    ROW_MASK,
    board_to_bitboard,
    count_empty_bitboard,
    get_tables,
)

CPROB_THRESH_DEFAULT = 0.001
CACHE_DEPTH_LIMIT = 15


class Expectimax2048Agent(Agent):
    """Fast Expectimax solver for 2048."""

    name = "expectimax-2048"
    display_name = "Expectimax (Optimal Solver)"

    def __init__(
        self,
        *,
        depth: int | None = None,
        min_depth: int = 3,
        max_depth: int = 4,
        cprob_thresh: float = CPROB_THRESH_DEFAULT,
    ) -> None:
        self.fixed_depth = depth
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.cprob_thresh = cprob_thresh
        self._nodes = 0
        self._cache: dict[int, tuple[int, float]] = {}

    def get_config(self) -> dict[str, MetricValue]:
        return {
            "depth": self.fixed_depth if self.fixed_depth is not None else f"adaptive({self.min_depth}-{self.max_depth})",
        }

    def _choose_depth(self, bb: int) -> int:
        if self.fixed_depth is not None:
            return self.fixed_depth
        empty = count_empty_bitboard(bb)
        # Depth 3 is very fast (~3-10ms); deepen to 4 only when the board gets tight
        if empty <= 4:
            return self.max_depth
        return self.min_depth

    def select_action(self, game: Game) -> AgentResponse:
        if not isinstance(game, Game2048):
            raise TypeError(f"{self.name} only supports Game2048, got {type(game).__name__}")

        row_left, row_right, col_up, col_down, heur = get_tables()
        t0 = time.perf_counter()
        bb = board_to_bitboard(game.board)
        depth_limit = self._choose_depth(bb)
        cprob_thresh = self.cprob_thresh
        cache = self._cache
        cache.clear()
        nodes = 0
        mask = ROW_MASK

        def eval_bb(b: int) -> float:
            a1 = b & 0xF0F00F0FF0F00F0F
            a2 = b & 0x0000F0F00000F0F0
            a3 = b & 0x0F0F00000F0F0000
            a = a1 | (a2 << 12) | (a3 >> 12)
            t = (
                (a & 0xFF00FF0000FF00FF)
                | ((a & 0x00FF00FF00000000) >> 24)
                | ((a & 0x00000000FF00FF00) << 24)
            )
            return (
                heur[b & mask]
                + heur[(b >> 16) & mask]
                + heur[(b >> 32) & mask]
                + heur[(b >> 48) & mask]
                + heur[t & mask]
                + heur[(t >> 16) & mask]
                + heur[(t >> 32) & mask]
                + heur[(t >> 48) & mask]
            )

        def score_tile_choose(b: int, depth: int, cprob: float) -> float:
            nonlocal nodes
            if cprob < cprob_thresh or depth >= depth_limit:
                nodes += 1
                return eval_bb(b)

            if depth < CACHE_DEPTH_LIMIT:
                cached = cache.get(b)
                if cached is not None and cached[0] <= depth:
                    return cached[1]

            x = b
            x |= (x >> 2) & 0x3333333333333333
            x |= x >> 1
            num_empty = (~x & 0x1111111111111111).bit_count()
            if num_empty == 0:
                nodes += 1
                return eval_bb(b)

            step_cprob = cprob / num_empty
            p2 = step_cprob * 0.9
            p4 = step_cprob * 0.1
            total = 0.0
            tmp = b
            tile_2 = 1
            while tile_2 < (1 << 64):
                if (tmp & 0xF) == 0:
                    total += 0.9 * score_move(b | tile_2, depth, p2)
                    total += 0.1 * score_move(b | (tile_2 << 1), depth, p4)
                tmp >>= 4
                tile_2 <<= 4

            result = total / num_empty
            if depth < CACHE_DEPTH_LIMIT:
                cache[b] = (depth, result)
            return result

        def score_move(b: int, depth: int, cprob: float) -> float:
            best = 0.0
            next_depth = depth + 1

            # LEFT
            nb = (
                b
                ^ row_left[b & mask]
                ^ (row_left[(b >> 16) & mask] << 16)
                ^ (row_left[(b >> 32) & mask] << 32)
                ^ (row_left[(b >> 48) & mask] << 48)
            )
            if nb != b:
                v = score_tile_choose(nb, next_depth, cprob)
                if v > best:
                    best = v

            # RIGHT
            nb = (
                b
                ^ row_right[b & mask]
                ^ (row_right[(b >> 16) & mask] << 16)
                ^ (row_right[(b >> 32) & mask] << 32)
                ^ (row_right[(b >> 48) & mask] << 48)
            )
            if nb != b:
                v = score_tile_choose(nb, next_depth, cprob)
                if v > best:
                    best = v

            # Transpose once for UP & DOWN
            a1 = b & 0xF0F00F0FF0F00F0F
            a2 = b & 0x0000F0F00000F0F0
            a3 = b & 0x0F0F00000F0F0000
            a = a1 | (a2 << 12) | (a3 >> 12)
            t = (
                (a & 0xFF00FF0000FF00FF)
                | ((a & 0x00FF00FF00000000) >> 24)
                | ((a & 0x00000000FF00FF00) << 24)
            )

            # UP
            nb = (
                b
                ^ col_up[t & mask]
                ^ (col_up[(t >> 16) & mask] << 4)
                ^ (col_up[(t >> 32) & mask] << 8)
                ^ (col_up[(t >> 48) & mask] << 12)
            )
            if nb != b:
                v = score_tile_choose(nb, next_depth, cprob)
                if v > best:
                    best = v

            # DOWN
            nb = (
                b
                ^ col_down[t & mask]
                ^ (col_down[(t >> 16) & mask] << 4)
                ^ (col_down[(t >> 32) & mask] << 8)
                ^ (col_down[(t >> 48) & mask] << 12)
            )
            if nb != b:
                v = score_tile_choose(nb, next_depth, cprob)
                if v > best:
                    best = v

            return best

        # Evaluate each root action
        a1 = bb & 0xF0F00F0FF0F00F0F
        a2 = bb & 0x0000F0F00000F0F0
        a3 = bb & 0x0F0F00000F0F0000
        a = a1 | (a2 << 12) | (a3 >> 12)
        t_root = (
            (a & 0xFF00FF0000FF00FF)
            | ((a & 0x00FF00FF00000000) >> 24)
            | ((a & 0x00000000FF00FF00) << 24)
        )
        root_moves = (
            (
                "UP",
                bb
                ^ col_up[t_root & mask]
                ^ (col_up[(t_root >> 16) & mask] << 4)
                ^ (col_up[(t_root >> 32) & mask] << 8)
                ^ (col_up[(t_root >> 48) & mask] << 12),
            ),
            (
                "DOWN",
                bb
                ^ col_down[t_root & mask]
                ^ (col_down[(t_root >> 16) & mask] << 4)
                ^ (col_down[(t_root >> 32) & mask] << 8)
                ^ (col_down[(t_root >> 48) & mask] << 12),
            ),
            (
                "LEFT",
                bb
                ^ row_left[bb & mask]
                ^ (row_left[(bb >> 16) & mask] << 16)
                ^ (row_left[(bb >> 32) & mask] << 32)
                ^ (row_left[(bb >> 48) & mask] << 48),
            ),
            (
                "RIGHT",
                bb
                ^ row_right[bb & mask]
                ^ (row_right[(bb >> 16) & mask] << 16)
                ^ (row_right[(bb >> 32) & mask] << 32)
                ^ (row_right[(bb >> 48) & mask] << 48),
            ),
        )

        scored: list[tuple[float, str]] = []
        for action, new_bb in root_moves:
            if new_bb != bb:
                val = score_tile_choose(new_bb, 1, 1.0)
                scored.append((val, action))

        if not scored:
            return AgentResponse(action=None, forfeit=True)

        self._nodes = nodes
        scored.sort(reverse=True)
        best_val, best_action = scored[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        summary = " | ".join(f"{act}: {val:,.0f}" for val, act in scored)
        return AgentResponse(
            action=best_action,
            latency_ms=round(latency_ms, 3),
            reasoning=f"Expectimax d={depth_limit} ({nodes:,} evals) -> {summary}",
            metadata={
                "depth": depth_limit,
                "nodes": nodes,
                "best_eval": best_val,
            },
        )
