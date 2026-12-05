"""Fast 64-bit bitboard representation and heuristics for 4x4 2048 solvers.

Each cell is stored as a 4-bit exponent (0 = empty, 1 = 2, 2 = 4, ..., 15 = 32768).
Precomputing all 65,536 possible 4-cell rows allows O(1) row slides and O(1) heuristic
evaluation so Expectimax can search deeply in pure Python.
"""

from __future__ import annotations

from llm_game_bench.games.game_2048.engine import Board

ROW_MASK = 0xFFFF
COL_MASK = 0x000F000F000F000F

# Heuristic weights tuned for strong 2048/4096+ play
SCORE_LOST_PENALTY = 200_000.0
SCORE_MONOTONICITY_POWER = 4.0
SCORE_MONOTONICITY_WEIGHT = 47.0
SCORE_SUM_POWER = 3.5
SCORE_SUM_WEIGHT = 11.0
SCORE_MERGES_WEIGHT = 700.0
SCORE_EMPTY_WEIGHT = 270.0

# Precomputed lookup tables over all 65,536 16-bit rows (built lazily on first use)
_TABLES_READY = False
_ROW_LEFT_TABLE: list[int] = []
_ROW_RIGHT_TABLE: list[int] = []
_COL_UP_TABLE: list[int] = []
_COL_DOWN_TABLE: list[int] = []
_HEUR_SCORE_TABLE: list[float] = []


def _reverse_row(row: int) -> int:
    return (
        ((row & 0x000F) << 12)
        | ((row & 0x00F0) << 4)
        | ((row & 0x0F00) >> 4)
        | ((row & 0xF000) >> 12)
    )


def _unpack_col(row: int) -> int:
    tmp = row
    return (
        (tmp & 0x000F)
        | ((tmp & 0x00F0) << 12)
        | ((tmp & 0x0F00) << 24)
        | ((tmp & 0xF000) << 36)
    )


def _init_tables() -> None:
    global _TABLES_READY
    global _ROW_LEFT_TABLE, _ROW_RIGHT_TABLE, _COL_UP_TABLE, _COL_DOWN_TABLE
    global _HEUR_SCORE_TABLE

    if _TABLES_READY:
        return

    row_left = [0] * 65536
    row_right = [0] * 65536
    col_up = [0] * 65536
    col_down = [0] * 65536
    heur = [0.0] * 65536

    for row in range(65536):
        line = [
            (row >> 0) & 0xF,
            (row >> 4) & 0xF,
            (row >> 8) & 0xF,
            (row >> 12) & 0xF,
        ]

        # Heuristic score for this row
        sum_val = 0.0
        empty = 0
        merges = 0
        prev = 0
        counter = 0
        for rank in line:
            sum_val += rank**SCORE_SUM_POWER
            if rank == 0:
                empty += 1
            else:
                if prev == rank:
                    counter += 1
                elif counter > 0:
                    merges += 1 + counter
                    counter = 0
                prev = rank
        if counter > 0:
            merges += 1 + counter

        mono_left = 0.0
        mono_right = 0.0
        for i in range(1, 4):
            if line[i - 1] > line[i]:
                mono_left += (line[i - 1] ** SCORE_MONOTONICITY_POWER) - (
                    line[i] ** SCORE_MONOTONICITY_POWER
                )
            else:
                mono_right += (line[i] ** SCORE_MONOTONICITY_POWER) - (
                    line[i - 1] ** SCORE_MONOTONICITY_POWER
                )

        heur[row] = (
            SCORE_LOST_PENALTY
            + SCORE_EMPTY_WEIGHT * empty
            + SCORE_MERGES_WEIGHT * merges
            - SCORE_MONOTONICITY_WEIGHT * min(mono_left, mono_right)
            - SCORE_SUM_WEIGHT * sum_val
        )

        # Slide line toward index 0 (left)
        vals = [v for v in line if v != 0]
        res: list[int] = []
        i = 0
        while i < len(vals):
            if i + 1 < len(vals) and vals[i] == vals[i + 1]:
                # Cap exponent at 15 (32768) to stay within 4 bits
                res.append(min(vals[i] + 1, 15))
                i += 2
            else:
                res.append(vals[i])
                i += 1
        while len(res) < 4:
            res.append(0)

        result = res[0] | (res[1] << 4) | (res[2] << 8) | (res[3] << 12)
        rev_row = _reverse_row(row)
        rev_result = _reverse_row(result)

        row_left[row] = row ^ result
        row_right[rev_row] = rev_row ^ rev_result
        col_up[row] = _unpack_col(row) ^ _unpack_col(result)
        col_down[rev_row] = _unpack_col(rev_row) ^ _unpack_col(rev_result)

    _ROW_LEFT_TABLE = row_left
    _ROW_RIGHT_TABLE = row_right
    _COL_UP_TABLE = col_up
    _COL_DOWN_TABLE = col_down
    _HEUR_SCORE_TABLE = heur
    _TABLES_READY = True


def ensure_tables() -> None:
    if not _TABLES_READY:
        _init_tables()


def get_tables() -> tuple[list[int], list[int], list[int], list[int], list[float]]:
    """Return `(row_left, row_right, col_up, col_down, heur_score)` lookup tables."""
    ensure_tables()
    return (
        _ROW_LEFT_TABLE,
        _ROW_RIGHT_TABLE,
        _COL_UP_TABLE,
        _COL_DOWN_TABLE,
        _HEUR_SCORE_TABLE,
    )


def board_to_bitboard(board: Board) -> int:
    """Convert a 4x4 list-of-lists board into a 64-bit nibble bitboard."""
    bb = 0
    for r in range(4):
        row = board[r]
        for c in range(4):
            val = row[c]
            if val > 0:
                exp = val.bit_length() - 1
                bb |= (min(exp, 15)) << ((r * 4 + c) * 4)
    return bb


def bitboard_to_board(bb: int) -> Board:
    """Convert a 64-bit nibble bitboard back into a 4x4 list-of-lists board."""
    board: Board = [[0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            exp = (bb >> ((r * 4 + c) * 4)) & 0xF
            board[r][c] = (1 << exp) if exp > 0 else 0
    return board


def transpose_bitboard(bb: int) -> int:
    a1 = bb & 0xF0F00F0FF0F00F0F
    a2 = bb & 0x0000F0F00000F0F0
    a3 = bb & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def move_bitboard(bb: int, action: str) -> int:
    """Apply a move on a 64-bit bitboard in O(1) time."""
    ensure_tables()
    if action == "LEFT":
        return (
            bb
            ^ _ROW_LEFT_TABLE[bb & ROW_MASK]
            ^ (_ROW_LEFT_TABLE[(bb >> 16) & ROW_MASK] << 16)
            ^ (_ROW_LEFT_TABLE[(bb >> 32) & ROW_MASK] << 32)
            ^ (_ROW_LEFT_TABLE[(bb >> 48) & ROW_MASK] << 48)
        )
    if action == "RIGHT":
        return (
            bb
            ^ _ROW_RIGHT_TABLE[bb & ROW_MASK]
            ^ (_ROW_RIGHT_TABLE[(bb >> 16) & ROW_MASK] << 16)
            ^ (_ROW_RIGHT_TABLE[(bb >> 32) & ROW_MASK] << 32)
            ^ (_ROW_RIGHT_TABLE[(bb >> 48) & ROW_MASK] << 48)
        )
    t = transpose_bitboard(bb)
    if action == "UP":
        return (
            bb
            ^ _COL_UP_TABLE[t & ROW_MASK]
            ^ (_COL_UP_TABLE[(t >> 16) & ROW_MASK] << 4)
            ^ (_COL_UP_TABLE[(t >> 32) & ROW_MASK] << 8)
            ^ (_COL_UP_TABLE[(t >> 48) & ROW_MASK] << 12)
        )
    if action == "DOWN":
        return (
            bb
            ^ _COL_DOWN_TABLE[t & ROW_MASK]
            ^ (_COL_DOWN_TABLE[(t >> 16) & ROW_MASK] << 4)
            ^ (_COL_DOWN_TABLE[(t >> 32) & ROW_MASK] << 8)
            ^ (_COL_DOWN_TABLE[(t >> 48) & ROW_MASK] << 12)
        )
    raise ValueError(f"Unknown action: {action!r}")


def count_empty_bitboard(bb: int) -> int:
    x = bb
    x |= (x >> 2) & 0x3333333333333333
    x |= x >> 1
    x = ~x & 0x1111111111111111
    return x.bit_count()


def count_distinct_tiles(bb: int) -> int:
    bitset = 0
    tmp = bb
    while tmp:
        bitset |= 1 << (tmp & 0xF)
        tmp >>= 4
    bitset >>= 1  # exclude empty tile 0
    return bitset.bit_count()


def evaluate_bitboard(bb: int) -> float:
    """Fast heuristic score of a 4x4 bitboard (higher is better)."""
    ensure_tables()
    t = transpose_bitboard(bb)
    return (
        _HEUR_SCORE_TABLE[bb & ROW_MASK]
        + _HEUR_SCORE_TABLE[(bb >> 16) & ROW_MASK]
        + _HEUR_SCORE_TABLE[(bb >> 32) & ROW_MASK]
        + _HEUR_SCORE_TABLE[(bb >> 48) & ROW_MASK]
        + _HEUR_SCORE_TABLE[t & ROW_MASK]
        + _HEUR_SCORE_TABLE[(t >> 16) & ROW_MASK]
        + _HEUR_SCORE_TABLE[(t >> 32) & ROW_MASK]
        + _HEUR_SCORE_TABLE[(t >> 48) & ROW_MASK]
    )


def evaluate_board(board: Board) -> float:
    """Evaluate a 4x4 list-of-lists board using the fast bitboard heuristic."""
    return evaluate_bitboard(board_to_bitboard(board))
