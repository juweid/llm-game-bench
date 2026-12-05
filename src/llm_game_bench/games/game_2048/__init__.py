"""2048 game package."""

from llm_game_bench.games.game_2048.engine import (
    ACTIONS,
    Board,
    Game2048,
    compress_and_merge_line,
    simulate_move,
)
from llm_game_bench.games.game_2048.heuristics import (
    bitboard_to_board,
    board_to_bitboard,
    evaluate_bitboard,
    evaluate_board,
    move_bitboard,
)

__all__ = [
    "ACTIONS",
    "Board",
    "Game2048",
    "bitboard_to_board",
    "board_to_bitboard",
    "compress_and_merge_line",
    "evaluate_bitboard",
    "evaluate_board",
    "move_bitboard",
    "simulate_move",
]
