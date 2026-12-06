"""Pure Python 2048 game engine with isolated deterministic RNG."""

from __future__ import annotations

import json
import random

from pydantic import JsonValue

from llm_game_bench.core.game import Game
from llm_game_bench.core.types import GameState, MetricValue, StepResult

ACTIONS: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT")
type Board = list[list[int]]


def compress_and_merge_line(line: list[int]) -> tuple[list[int], int, list[int]]:
    """Slide a single row/column toward index 0 and merge equal adjacent tiles once.

    Returns `(new_line, reward, merged_indices)`.
    """
    non_zero = [v for v in line if v != 0]
    merged: list[int] = []
    merged_indices: list[int] = []
    reward = 0
    i = 0
    while i < len(non_zero):
        if i + 1 < len(non_zero) and non_zero[i] == non_zero[i + 1]:
            val = non_zero[i] * 2
            merged.append(val)
            merged_indices.append(len(merged) - 1)
            reward += val
            i += 2
        else:
            merged.append(non_zero[i])
            i += 1
    merged.extend([0] * (len(line) - len(merged)))
    return merged, reward, merged_indices


def simulate_move(
    board: Board, action: str
) -> tuple[Board, int, bool, list[tuple[int, int]]]:
    """Apply a move without spawning a random tile.

    Returns `(new_board, reward, changed, merged_positions)`.
    """
    size = len(board)
    new_board: Board = [[0] * size for _ in range(size)]
    total_reward = 0
    merged_positions: list[tuple[int, int]] = []

    if action == "LEFT":
        for r in range(size):
            new_row, reward, m_idx = compress_and_merge_line(board[r])
            new_board[r] = new_row
            total_reward += reward
            merged_positions.extend((r, c) for c in m_idx)
    elif action == "RIGHT":
        for r in range(size):
            rev = list(reversed(board[r]))
            new_row, reward, m_idx = compress_and_merge_line(rev)
            new_board[r] = list(reversed(new_row))
            total_reward += reward
            merged_positions.extend((r, size - 1 - c) for c in m_idx)
    elif action == "UP":
        for c in range(size):
            col = [board[r][c] for r in range(size)]
            new_col, reward, m_idx = compress_and_merge_line(col)
            for r in range(size):
                new_board[r][c] = new_col[r]
            total_reward += reward
            merged_positions.extend((r, c) for r in m_idx)
    elif action == "DOWN":
        for c in range(size):
            col = [board[r][c] for r in range(size - 1, -1, -1)]
            new_col, reward, m_idx = compress_and_merge_line(col)
            for idx, val in enumerate(new_col):
                new_board[size - 1 - idx][c] = val
            total_reward += reward
            merged_positions.extend((size - 1 - r, c) for r in m_idx)
    else:
        raise ValueError(f"Unknown 2048 action: {action!r}. Expected one of {ACTIONS}.")

    changed = new_board != board
    return new_board, total_reward, changed, merged_positions


class Game2048(Game[Board]):
    """Standard 4x4 2048 engine with deterministic per-instance RNG."""

    name = "2048"
    display_name = "2048"
    action_space = ACTIONS

    def __init__(
        self,
        *,
        size: int = 4,
        win_tile: int = 2048,
        prob_four: float = 0.1,
    ) -> None:
        self.size = size
        self.win_tile = win_tile
        self.prob_four = prob_four
        self._rng = random.Random()
        self._seed: int | None = None
        self._board: Board = [[0] * size for _ in range(size)]
        self._score: int = 0
        self._turn: int = 0
        self._last_spawn: tuple[int, int] | None = None
        self._last_merged: list[tuple[int, int]] = []
        self._last_action: str | None = None
        self.reset(seed=None)

    @property
    def board(self) -> Board:
        return [row[:] for row in self._board]

    @property
    def score(self) -> int:
        return self._score

    @property
    def turn(self) -> int:
        return self._turn

    @property
    def seed(self) -> int | None:
        return self._seed

    def reset(self, seed: int | None = None) -> GameState[Board]:
        self._seed = seed
        self._rng = random.Random(seed)
        self._board = [[0] * self.size for _ in range(self.size)]
        self._score = 0
        self._turn = 0
        self._last_spawn = None
        self._last_merged = []
        self._last_action = None
        self._spawn_tile()
        self._spawn_tile()
        return self.get_state()

    def load_board(
        self,
        board: Board,
        *,
        score: int = 0,
        turn: int = 0,
        seed: int | None = None,
    ) -> GameState[Board]:
        """Load an explicit board configuration (useful for tests and replays)."""
        if len(board) != self.size or any(len(row) != self.size for row in board):
            raise ValueError(f"Expected {self.size}x{self.size} board.")
        self._seed = seed
        self._rng = random.Random(seed)
        self._board = [row[:] for row in board]
        self._score = score
        self._turn = turn
        self._last_spawn = None
        self._last_merged = []
        self._last_action = None
        return self.get_state()

    def _empty_cells(self) -> list[tuple[int, int]]:
        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if self._board[r][c] == 0
        ]

    def _spawn_tile(self) -> tuple[int, int] | None:
        empty = self._empty_cells()
        if not empty:
            return None
        r, c = self._rng.choice(empty)
        self._board[r][c] = 4 if self._rng.random() < self.prob_four else 2
        self._last_spawn = (r, c)
        return (r, c)

    def legal_actions(self) -> list[str]:
        legal: list[str] = []
        for action in ACTIONS:
            _, _, changed, _ = simulate_move(self._board, action)
            if changed:
                legal.append(action)
        return legal

    def max_tile(self) -> int:
        return max(max(row) for row in self._board)

    def has_won(self) -> bool:
        return self.max_tile() >= self.win_tile

    def is_over(self) -> bool:
        return len(self.legal_actions()) == 0

    def get_metrics(self) -> dict[str, MetricValue]:
        flat = [v for row in self._board for v in row]
        return {
            "max_tile": max(flat) if flat else 0,
            "tile_sum": sum(flat),
            "empty_cells": sum(1 for v in flat if v == 0),
        }

    def get_state(self) -> GameState[Board]:
        legal = self.legal_actions()
        return GameState[Board](
            game=self.name,
            turn=self._turn,
            score=self._score,
            is_over=len(legal) == 0,
            won=self.has_won(),
            legal_actions=legal,
            board=self.board,
            metadata={
                "max_tile": self.max_tile(),
                "empty_cells": len(self._empty_cells()),
                "last_spawn": list(self._last_spawn) if self._last_spawn else None,
                "last_merged": [list(pos) for pos in self._last_merged],
                "last_action": self._last_action,
            },
        )

    def step(self, action: str) -> StepResult[Board]:
        normalized = action.strip().upper()
        new_board, reward, changed, merged_positions = simulate_move(
            self._board, normalized
        )
        if not changed:
            raise ValueError(
                f"Illegal action '{normalized}': board does not change. "
                f"Legal actions: {self.legal_actions()}"
            )

        self._board = new_board
        self._score += reward
        self._turn += 1
        self._last_merged = merged_positions
        self._last_action = normalized
        spawned = self._spawn_tile()

        state = self.get_state()
        return StepResult[Board](
            state=state,
            reward=float(reward),
            done=state.is_over,
            info={
                "action": normalized,
                "spawned": list(spawned) if spawned is not None else None,
                "merged": [list(pos) for pos in merged_positions],
            },
        )

    def format_observation(
        self,
        mode: str = "text",
        *,
        include_legal_actions: bool = True,
    ) -> str:
        if mode == "json":
            payload: dict[str, JsonValue] = {
                "board": self._board,
                "score": self._score,
                "turn": self._turn,
                "max_tile": self.max_tile(),
            }
            if include_legal_actions:
                payload["legal_actions"] = self.legal_actions()
            return json.dumps(payload)
        width = max(4, len(str(self.max_tile())))
        sep = "+" + "+".join(["-" * (width + 2)] * self.size) + "+"
        lines = [sep]
        for row in self._board:
            cells = [
                f" {('.' if val == 0 else str(val)).rjust(width)} " for val in row
            ]
            lines.append("|" + "|".join(cells) + "|")
            lines.append(sep)
        lines.append(
            f"Score: {self._score} | Turn: {self._turn} | Max Tile: {self.max_tile()}"
        )
        if include_legal_actions:
            lines.append(f"Legal Actions: {', '.join(self.legal_actions())}")
        return "\n".join(lines)

    def explain_illegal_action(self, action: str) -> str:
        return (
            f"Action '{action}' is ILLEGAL on this board (it does not change the state). "
            f"Do NOT choose '{action}'. Pick a different direction that moves or merges at least one tile."
        )

    def clone(self) -> Game2048:
        copy = Game2048.__new__(Game2048)
        copy.size = self.size
        copy.win_tile = self.win_tile
        copy.prob_four = self.prob_four
        copy._seed = self._seed
        copy._rng = random.Random()
        copy._rng.setstate(self._rng.getstate())
        copy._board = [row[:] for row in self._board]
        copy._score = self._score
        copy._turn = self._turn
        copy._last_spawn = self._last_spawn
        copy._last_merged = list(self._last_merged)
        copy._last_action = self._last_action
        return copy
