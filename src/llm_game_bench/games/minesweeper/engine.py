"""Pure Python Minesweeper engine with deterministic seeded mine placement."""

from __future__ import annotations

import json
import random
import re
from collections import deque

from pydantic import JsonValue

from llm_game_bench.core.game import Game
from llm_game_bench.core.types import GameState, MetricValue, StepResult
from llm_game_bench.games.minesweeper.deduction import (
    Coord,
    analyze_minesweeper,
    is_minesweeper_solvable,
    neighbors,
)

type MinesweeperBoard = list[list[str]]

_COORD_RE = re.compile(r"^([A-Z]+)(\d+)$")


def col_to_label(col: int) -> str:
    """Convert 0-based column index to Excel-style letters (`0->A`, `25->Z`, `26->AA`)."""
    if col < 0:
        raise ValueError(f"Column index must be non-negative, got {col}.")
    chars: list[str] = []
    n = col + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def label_to_col(label: str) -> int:
    """Convert Excel-style column letters (`A->0`, `Z->25`, `AA->26`) to 0-based index."""
    cleaned = label.strip().upper()
    if not cleaned or not cleaned.isalpha():
        raise ValueError(f"Invalid column label: {label!r}.")
    col = 0
    for ch in cleaned:
        col = col * 26 + (ord(ch) - ord("A") + 1)
    return col - 1


def coord_to_label(row: int, col: int) -> str:
    """Format `(row, col)` as chess-style coordinate (e.g. `(0, 0) -> 'A1'`)."""
    return f"{col_to_label(col)}{row + 1}"


def parse_coord_label(label: str) -> Coord | None:
    """Parse chess-style coordinate (e.g. `'E5'`) into 0-based `(row, col)`."""
    match = _COORD_RE.match(label.strip().upper())
    if not match:
        return None
    col_str, row_str = match.group(1), match.group(2)
    row = int(row_str) - 1
    if row < 0:
        return None
    return (row, label_to_col(col_str))


def split_coord_factors(label: str) -> tuple[str, str]:
    """Split a cell label like `'E5'` or `'REVEAL_E5'` into `(col_label, row_label)`."""
    token = label.strip().upper()
    if "_" in token:
        token = token.split("_", 1)[1]
    match = _COORD_RE.match(token)
    if not match:
        raise ValueError(f"Cannot extract column/row factors from {label!r}.")
    return match.group(1), match.group(2)


class GameMinesweeper(Game[MinesweeperBoard]):
    """Classic Minesweeper engine (default 9x9 Beginner with 10 mines).

    Design features:
    - **Deterministic pre-opened no-guess boards**: on `reset(seed=...)`, mines are
      placed deterministically avoiding the 3x3 neighborhood of `opening_cell`
      (center cell `E5` on 9x9), verified logically solvable with zero forced
      guesses (`guarantee_solvable=True`), and the opening flood-fill is applied
      before turn 1 so every agent starts on the exact same board.
    - **Reveal-only by default (`allow_flags=False`)**: actions are `A1`..`I9`.
      Setting `allow_flags=True` exposes `REVEAL_<coord>` and `FLAG_<coord>`
      without changing any core engine logic.
    - **Deduction metrics**: tracks `safe_left`, `forced_guesses`,
      `missed_safe_moves`, and `mine_blunder` using only visible board clues.
    """

    name = "minesweeper"
    display_name = "Minesweeper"

    def __init__(
        self,
        *,
        width: int = 9,
        height: int = 9,
        num_mines: int = 10,
        allow_flags: bool = False,
        safe_cell_points: int = 10,
        opening_cell: Coord | None = None,
        guarantee_solvable: bool = True,
        max_generation_attempts: int = 256,
    ) -> None:
        if width < 3 or height < 3:
            raise ValueError("Minesweeper board must be at least 3x3.")
        if not (1 <= num_mines < width * height):
            raise ValueError(
                f"num_mines must be in [1, {width * height - 1}], got {num_mines}."
            )
        resolved_opening: Coord = (
            (int(opening_cell[0]), int(opening_cell[1]))
            if opening_cell is not None
            else (height // 2, width // 2)
        )
        if not (0 <= resolved_opening[0] < height and 0 <= resolved_opening[1] < width):
            raise ValueError(
                f"opening_cell {resolved_opening} is out of bounds for {width}x{height} board."
            )
        if max_generation_attempts < 1:
            raise ValueError("max_generation_attempts must be at least 1.")
        self.width = width
        self.height = height
        self.num_mines = num_mines
        self.allow_flags = allow_flags
        self.safe_cell_points = safe_cell_points
        self.opening_cell: Coord = resolved_opening
        self.guarantee_solvable = guarantee_solvable
        self._max_generation_attempts = max_generation_attempts

        coords = [coord_to_label(r, c) for r in range(height) for c in range(width)]
        if allow_flags:
            self.action_space: tuple[str, ...] = tuple(
                [f"REVEAL_{lbl}" for lbl in coords] + [f"FLAG_{lbl}" for lbl in coords]
            )
        else:
            self.action_space = tuple(coords)

        self._rng = random.Random()
        self._seed: int | None = None
        self._mines: set[Coord] = set()
        self._mines_placed: bool = False
        self._revealed: dict[Coord, int] = {}
        self._flagged: set[Coord] = set()
        self._exploded: Coord | None = None
        self._score: int = 0
        self._turn: int = 0
        self._is_over: bool = False
        self._won: bool = False
        self._last_action: str | None = None
        self._last_revealed: list[Coord] = []
        self._forced_guesses: int = 0
        self._missed_safe_moves: int = 0
        self._mine_blunder: bool = False
        self.reset(seed=None)

    @property
    def safe_total(self) -> int:
        return self.width * self.height - self.num_mines

    @property
    def safe_revealed(self) -> int:
        return len(self._revealed)

    @property
    def safe_left(self) -> int:
        return max(0, self.safe_total - len(self._revealed))

    @property
    def score(self) -> int:
        return self._score

    @property
    def turn(self) -> int:
        return self._turn

    @property
    def revealed_clues(self) -> dict[Coord, int]:
        """Public map of revealed `(row, col) -> adjacent mine count`."""
        return dict(self._revealed)

    @property
    def flagged(self) -> set[Coord]:
        return set(self._flagged)

    def _adjacent_mine_count(self, coord: Coord) -> int:
        return sum(1 for nb in neighbors(coord, self.width, self.height) if nb in self._mines)

    def _place_mines_avoiding(self, first_click: Coord) -> None:
        all_cells = [
            (r, c) for r in range(self.height) for c in range(self.width)
        ]
        safe_zone = {first_click, *neighbors(first_click, self.width, self.height)}
        candidates = [cell for cell in all_cells if cell not in safe_zone]
        if len(candidates) < self.num_mines:
            # Fallback for very small/dense boards: guarantee only first_click itself is safe
            candidates = [cell for cell in all_cells if cell != first_click]

        if not self.guarantee_solvable:
            self._mines = set(self._rng.sample(candidates, self.num_mines))
            self._mines_placed = True
            return

        first_sample: set[Coord] | None = None
        for _ in range(self._max_generation_attempts):
            sample = set(self._rng.sample(candidates, self.num_mines))
            if first_sample is None:
                first_sample = sample
            if is_minesweeper_solvable(
                width=self.width,
                height=self.height,
                mines=sample,
                opening=first_click,
                require_non_trivial=True,
            ):
                self._mines = sample
                self._mines_placed = True
                return

        self._mines = first_sample if first_sample is not None else set()
        self._mines_placed = True

    def _build_grid(self) -> MinesweeperBoard:
        grid: MinesweeperBoard = [
            ["#" for _ in range(self.width)] for _ in range(self.height)
        ]
        for (r, c), clue in self._revealed.items():
            grid[r][c] = "." if clue == 0 else str(clue)
        for r, c in self._flagged:
            if (r, c) not in self._revealed:
                grid[r][c] = "F"
        if self._is_over and self._exploded is not None:
            for r, c in self._mines:
                if (r, c) == self._exploded:
                    grid[r][c] = "X"
                elif (r, c) not in self._flagged:
                    grid[r][c] = "*"
        return grid

    def reset(self, seed: int | None = None) -> GameState[MinesweeperBoard]:
        self._seed = seed
        self._rng = random.Random(seed)
        self._mines = set()
        self._mines_placed = False
        self._revealed = {}
        self._flagged = set()
        self._exploded = None
        self._score = 0
        self._turn = 0
        self._is_over = False
        self._won = False
        self._last_action = None
        self._last_revealed = []
        self._forced_guesses = 0
        self._missed_safe_moves = 0
        self._mine_blunder = False

        # Deterministically generate a solvable board and pre-open the fixed starting cell
        self._place_mines_avoiding(self.opening_cell)
        self._flood_reveal(self.opening_cell)
        self._won = len(self._revealed) >= self.safe_total
        self._is_over = self._won
        return self.get_state()

    def load_board(
        self,
        *,
        mines: set[Coord] | list[Coord],
        revealed: set[Coord] | list[Coord] = (),
        flagged: set[Coord] | list[Coord] = (),
        turn: int = 0,
        seed: int | None = None,
    ) -> GameState[MinesweeperBoard]:
        """Load a deterministic mine layout and revealed set for testing/scenarios."""
        self._seed = seed
        self._rng = random.Random(seed)
        self._mines = {tuple(m) for m in mines}
        self._mines_placed = True
        self.num_mines = len(self._mines)
        self._flagged = {tuple(f) for f in flagged}
        self._revealed = {}
        for coord in revealed:
            rc = (int(coord[0]), int(coord[1]))
            if rc in self._mines:
                raise ValueError(f"Cannot pre-reveal a mine cell: {rc}.")
            self._revealed[rc] = self._adjacent_mine_count(rc)
        self._exploded = None
        self._turn = turn
        self._score = len(self._revealed) * self.safe_cell_points
        self._won = len(self._revealed) >= self.safe_total
        self._is_over = self._won
        self._last_action = None
        self._last_revealed = []
        self._forced_guesses = 0
        self._missed_safe_moves = 0
        self._mine_blunder = False
        return self.get_state()

    def legal_actions(self) -> list[str]:
        if self._is_over:
            return []
        if not self.allow_flags:
            return [
                coord_to_label(r, c)
                for r in range(self.height)
                for c in range(self.width)
                if (r, c) not in self._revealed
            ]

        reveals: list[str] = []
        flags: list[str] = []
        for r in range(self.height):
            for c in range(self.width):
                if (r, c) in self._revealed:
                    continue
                lbl = coord_to_label(r, c)
                if (r, c) not in self._flagged:
                    reveals.append(f"REVEAL_{lbl}")
                flags.append(f"FLAG_{lbl}")
        return reveals + flags

    def _parse_action(self, raw_action: str) -> tuple[str, Coord]:
        cleaned = raw_action.strip().upper()
        if self.allow_flags:
            if cleaned.startswith("REVEAL_"):
                kind = "REVEAL"
                coord_str = cleaned[len("REVEAL_") :]
            elif cleaned.startswith("FLAG_"):
                kind = "FLAG"
                coord_str = cleaned[len("FLAG_") :]
            else:
                raise ValueError(
                    f"Unknown Minesweeper action {raw_action!r}. "
                    "Expected 'REVEAL_<coord>' or 'FLAG_<coord>'."
                )
        else:
            kind = "REVEAL"
            coord_str = cleaned[len("REVEAL_") :] if cleaned.startswith("REVEAL_") else cleaned

        coord = parse_coord_label(coord_str)
        if coord is None or not (0 <= coord[0] < self.height and 0 <= coord[1] < self.width):
            raise ValueError(f"Unknown or out-of-bounds Minesweeper coordinate: {raw_action!r}.")
        return kind, coord

    def is_over(self) -> bool:
        return self._is_over

    def has_won(self) -> bool:
        return self._won

    def get_metrics(self) -> dict[str, MetricValue]:
        progress = (len(self._revealed) / self.safe_total) if self.safe_total else 1.0
        return {
            "safe_revealed": len(self._revealed),
            "safe_total": self.safe_total,
            "safe_left": self.safe_left,
            "progress_pct": round(progress * 100.0, 1),
            "mines": self.num_mines,
            "hit_mine": self._exploded is not None,
            "forced_guesses": self._forced_guesses,
            "missed_safe_moves": self._missed_safe_moves,
            "mine_blunder": self._mine_blunder,
        }

    def get_state(self) -> GameState[MinesweeperBoard]:
        metadata: dict[str, JsonValue] = {
            "width": self.width,
            "height": self.height,
            "num_mines": self.num_mines,
            "allow_flags": self.allow_flags,
            "opening_cell": [self.opening_cell[0], self.opening_cell[1]],
            "guarantee_solvable": self.guarantee_solvable,
            "safe_revealed": len(self._revealed),
            "safe_total": self.safe_total,
            "safe_left": self.safe_left,
            "flagged": [[r, c] for (r, c) in sorted(self._flagged)],
            "exploded": [self._exploded[0], self._exploded[1]] if self._exploded else None,
            "last_action": self._last_action,
            "last_revealed": [[r, c] for (r, c) in self._last_revealed],
            "forced_guesses": self._forced_guesses,
            "missed_safe_moves": self._missed_safe_moves,
            "mine_blunder": self._mine_blunder,
            "seed": self._seed,
        }
        return GameState(
            game=self.name,
            turn=self._turn,
            score=self._score,
            is_over=self._is_over,
            won=self._won,
            legal_actions=self.legal_actions(),
            board=self._build_grid(),
            metadata=metadata,
        )

    def _flood_reveal(self, start: Coord) -> list[Coord]:
        newly_revealed: list[Coord] = []
        queue: deque[Coord] = deque([start])
        while queue:
            curr = queue.popleft()
            if curr in self._revealed or curr in self._mines:
                continue
            clue = self._adjacent_mine_count(curr)
            self._revealed[curr] = clue
            self._flagged.discard(curr)
            newly_revealed.append(curr)
            if clue == 0:
                for nb in neighbors(curr, self.width, self.height):
                    if nb not in self._revealed and nb not in self._mines:
                        queue.append(nb)
        return newly_revealed

    def step(self, action: str) -> StepResult[MinesweeperBoard]:
        if self._is_over:
            raise ValueError("Cannot step a finished Minesweeper game.")

        kind, coord = self._parse_action(action)
        if coord in self._revealed:
            raise ValueError(
                f"Cell {coord_to_label(coord[0], coord[1])} is already revealed."
            )

        self._turn += 1
        self._last_action = (
            f"{kind}_{coord_to_label(coord[0], coord[1])}"
            if self.allow_flags
            else coord_to_label(coord[0], coord[1])
        )
        self._last_revealed = []

        if kind == "FLAG":
            if coord in self._flagged:
                self._flagged.remove(coord)
                toggled = "unflagged"
            else:
                self._flagged.add(coord)
                toggled = "flagged"
            return StepResult(
                state=self.get_state(),
                reward=0.0,
                done=False,
                info={"flag_action": toggled},
            )

        if self.allow_flags and coord in self._flagged:
            raise ValueError(
                f"Cell {coord_to_label(coord[0], coord[1])} is flagged. Unflag it before revealing."
            )

        # Evaluate deduction quality before applying reveal (turns after opening click)
        had_guaranteed_safe = False
        was_guaranteed_safe = False
        if self._mines_placed and self._revealed:
            analysis = analyze_minesweeper(
                width=self.width,
                height=self.height,
                num_mines=self.num_mines,
                revealed_clues=self._revealed,
            )
            had_guaranteed_safe = bool(analysis.safe_cells)
            was_guaranteed_safe = coord in analysis.safe_cells
            if had_guaranteed_safe and not was_guaranteed_safe:
                self._missed_safe_moves += 1
            elif not had_guaranteed_safe:
                self._forced_guesses += 1

        if not self._mines_placed:
            self._place_mines_avoiding(coord)

        if coord in self._mines:
            self._exploded = coord
            self._is_over = True
            self._won = False
            self._mine_blunder = had_guaranteed_safe
            return StepResult(
                state=self.get_state(),
                reward=0.0,
                done=True,
                info={"hit_mine": True, "mine_blunder": self._mine_blunder},
            )

        newly_revealed = self._flood_reveal(coord)
        self._last_revealed = newly_revealed
        reward = float(len(newly_revealed) * self.safe_cell_points)
        self._score += int(reward)

        if len(self._revealed) >= self.safe_total:
            self._won = True
            self._is_over = True

        return StepResult(
            state=self.get_state(),
            reward=reward,
            done=self._is_over,
            info={"newly_revealed": len(newly_revealed), "hit_mine": False},
        )

    def explain_illegal_action(self, action: str) -> str:
        return (
            f"Action '{action}' is ILLEGAL right now (cell is already revealed, flagged, "
            f"or out of bounds). Choose a valid unrevealed cell."
        )

    def format_observation(
        self,
        mode: str = "text",
        *,
        include_legal_actions: bool = True,
    ) -> str:
        state = self.get_state()
        col_labels = [col_to_label(c) for c in range(self.width)]
        if mode == "json":
            payload: dict[str, JsonValue] = {
                "game": self.name,
                "width": self.width,
                "height": self.height,
                "num_mines": self.num_mines,
                "turn": state.turn,
                "score": state.score,
                "safe_revealed": len(self._revealed),
                "safe_total": self.safe_total,
                "safe_left": self.safe_left,
                "columns": col_labels,
                "rows": [str(r + 1) for r in range(self.height)],
                "grid": state.board,
            }
            if self.allow_flags:
                payload["flagged"] = [coord_to_label(r, c) for (r, c) in sorted(self._flagged)]
            if include_legal_actions:
                payload["legal_actions"] = state.legal_actions
            return json.dumps(payload, separators=(",", ":"))

        col_w = max(1, max(len(lbl) for lbl in col_labels))
        row_w = max(2, len(str(self.height)))
        header = " " * (row_w + 2) + " ".join(lbl.rjust(col_w) for lbl in col_labels)
        border = " " * row_w + "+-" + "-" * (len(col_labels) * (col_w + 1)) + "+"
        lines = [
            f"Score: {state.score} | Safe Revealed: {len(self._revealed)}/{self.safe_total} "
            f"| Safe Left: {self.safe_left} | Mines: {self.num_mines} | Turn: {state.turn}",
            header,
            border,
        ]
        for r, row in enumerate(state.board):
            row_str = " ".join(cell.rjust(col_w) for cell in row)
            lines.append(f"{r + 1:>{row_w}}| {row_str} |")
        lines.append(border)
        if include_legal_actions:
            lines.append(f"Legal Actions ({len(state.legal_actions)}): {', '.join(state.legal_actions)}")
        return "\n".join(lines)

    def clone(self) -> GameMinesweeper:
        copy_game = GameMinesweeper.__new__(GameMinesweeper)
        copy_game.width = self.width
        copy_game.height = self.height
        copy_game.num_mines = self.num_mines
        copy_game.allow_flags = self.allow_flags
        copy_game.safe_cell_points = self.safe_cell_points
        copy_game.opening_cell = self.opening_cell
        copy_game.guarantee_solvable = self.guarantee_solvable
        copy_game._max_generation_attempts = self._max_generation_attempts
        copy_game.action_space = self.action_space
        copy_game._seed = self._seed
        copy_game._rng = random.Random()
        copy_game._rng.setstate(self._rng.getstate())
        copy_game._mines = set(self._mines)
        copy_game._mines_placed = self._mines_placed
        copy_game._revealed = dict(self._revealed)
        copy_game._flagged = set(self._flagged)
        copy_game._exploded = self._exploded
        copy_game._score = self._score
        copy_game._turn = self._turn
        copy_game._is_over = self._is_over
        copy_game._won = self._won
        copy_game._last_action = self._last_action
        copy_game._last_revealed = list(self._last_revealed)
        copy_game._forced_guesses = self._forced_guesses
        copy_game._missed_safe_moves = self._missed_safe_moves
        copy_game._mine_blunder = self._mine_blunder
        return copy_game
