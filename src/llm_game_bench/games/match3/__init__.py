"""Match-3 tile-swapping puzzle game."""

from llm_game_bench.games.match3.engine import (
    DEFAULT_COLORS,
    Coord,
    GameMatch3,
    Match3Board,
    SwapEvaluation,
    col_to_label,
    combine_swap_factors,
    coord_to_label,
    format_swap_action,
    parse_coord_label,
    parse_swap_action,
    simulate_swap_no_refill,
    split_swap_factors,
)

__all__ = [
    "Coord",
    "DEFAULT_COLORS",
    "GameMatch3",
    "Match3Board",
    "SwapEvaluation",
    "col_to_label",
    "combine_swap_factors",
    "coord_to_label",
    "format_swap_action",
    "parse_coord_label",
    "parse_swap_action",
    "simulate_swap_no_refill",
    "split_swap_factors",
]
