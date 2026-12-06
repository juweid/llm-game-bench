"""Deterministic Match-3 puzzle engine with gravity, cascades, and auto-reshuffle."""

from __future__ import annotations

import json
import random
import re
from collections import deque
from dataclasses import dataclass
from typing import Self

from llm_game_bench.core.game import Game
from llm_game_bench.core.types import GameState, MetricValue, StepResult
from pydantic import JsonValue

type Coord = tuple[int, int]  # (row, col) 0-indexed from top-left
type Match3Board = list[list[str]]
type NullableBoard = list[list[str | None]]

ALL_COLORS: tuple[str, ...] = ("R", "G", "B", "Y", "P", "O", "C")
DEFAULT_COLORS: tuple[str, ...] = ("R", "G", "B", "Y", "P")

COLOR_NAMES: dict[str, str] = {
    "R": "Red Circle",
    "G": "Green Triangle",
    "B": "Blue Diamond",
    "Y": "Yellow Square",
    "P": "Purple Hexagon",
    "O": "Orange Star",
    "C": "Cyan Octagon",
}

_COORD_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
_SWAP_SPLIT_RE = re.compile(r"^(?:SWAP[_\s]*)?([A-Za-z]+\d+)\s*(?:<->|->|[-_:,/\s])\s*([A-Za-z]+\d+)$", re.IGNORECASE)


def col_to_label(col: int) -> str:
    """Convert 0-based column index to Excel-style letters (0->A, 25->Z, 26->AA)."""
    if col < 0:
        raise ValueError(f"Column index must be non-negative, got {col}.")
    chars: list[str] = []
    n = col
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def label_to_col(label: str) -> int | None:
    """Convert Excel-style column letters to 0-based column index."""
    cleaned = label.strip().upper()
    if not cleaned or not cleaned.isalpha():
        return None
    val = 0
    for ch in cleaned:
        val = val * 26 + (ord(ch) - ord("A") + 1)
    return val - 1


def coord_to_label(row: int, col: int) -> str:
    """Convert `(row, col)` to human coordinate like `'A1'`."""
    return f"{col_to_label(col)}{row + 1}"


def parse_coord_label(token: str) -> Coord | None:
    """Parse `'A1'` into 0-based `(row, col)` or return `None`."""
    match = _COORD_RE.match(token.strip())
    if not match:
        return None
    col = label_to_col(match.group(1))
    row_num = int(match.group(2))
    if col is None or row_num < 1:
        return None
    return (row_num - 1, col)


def format_swap_action(p1: Coord, p2: Coord) -> str:
    """Format an adjacent pair as canonical `'A1-B1'` or `'A1-A2'` (row-major order)."""
    a, b = (p1, p2) if p1 <= p2 else (p2, p1)
    return f"{coord_to_label(a[0], a[1])}-{coord_to_label(b[0], b[1])}"


def parse_swap_action(raw: str) -> tuple[Coord, Coord] | None:
    """Parse any adjacent swap string (`A1-B1`, `B1-A1`, `a1 b1`) into canonical `(p1, p2)`."""
    match = _SWAP_SPLIT_RE.match(raw.strip())
    if not match:
        return None
    c1 = parse_coord_label(match.group(1))
    c2 = parse_coord_label(match.group(2))
    if c1 is None or c2 is None:
        return None
    if abs(c1[0] - c2[0]) + abs(c1[1] - c2[1]) != 1:
        return None
    return (c1, c2) if c1 <= c2 else (c2, c1)


def split_swap_factors(action: str) -> tuple[str, str]:
    """Split canonical swap `'A1-B1'` -> `('A1', 'RIGHT')`, `'A1-A2'` -> `('A1', 'DOWN')`."""
    parsed = parse_swap_action(action)
    if parsed is None:
        return (action.strip().upper(), "RIGHT")
    (r1, c1), (r2, c2) = parsed
    anchor = coord_to_label(r1, c1)
    direction = "RIGHT" if r1 == r2 and c2 == c1 + 1 else "DOWN"
    return (anchor, direction)


def combine_swap_factors(anchor: str, direction: str) -> str:
    """Recombine `(anchor_cell, swap_dir)` into canonical swap string like `'A1-B1'`."""
    coord = parse_coord_label(anchor)
    if coord is None:
        return f"{anchor.strip().upper()}-{direction.strip().upper()}"
    r, c = coord
    d = direction.strip().upper()
    if d == "RIGHT":
        return format_swap_action((r, c), (r, c + 1))
    if d == "DOWN":
        return format_swap_action((r, c), (r + 1, c))
    return f"{anchor.strip().upper()}-{d}"


@dataclass(frozen=True, slots=True)
class MatchGroup:
    """A connected group of matched same-color cells cleared in a single wave."""

    color: str
    cells: frozenset[Coord]
    is_lt_shape: bool

    @property
    def size(self) -> int:
        return len(self.cells)

    @property
    def is_big(self) -> bool:
        return self.size >= 4 or self.is_lt_shape

    @property
    def base_points(self) -> int:
        bonus = 0
        if self.size >= 5 or self.is_lt_shape:
            bonus = 50
        elif self.size == 4:
            bonus = 20
        return 10 * self.size + bonus


@dataclass(frozen=True, slots=True)
class SwapEvaluation:
    """Result of simulating a swap without peeking at unknown random refills."""

    valid: bool
    points: int
    tiles_cleared: int
    waves: int
    big_matches: int
    avg_cleared_row: float
    resulting_board: NullableBoard


def find_match_groups(board: NullableBoard | Match3Board) -> list[MatchGroup]:
    """Find all connected horizontal/vertical 3+ match groups on the board."""
    height = len(board)
    width = len(board[0]) if height else 0

    h_cells: set[Coord] = set()
    v_cells: set[Coord] = set()

    # Horizontal runs
    for r in range(height):
        c = 0
        while c < width:
            val = board[r][c]
            if val is None:
                c += 1
                continue
            end = c + 1
            while end < width and board[r][end] == val:
                end += 1
            if end - c >= 3:
                for cc in range(c, end):
                    h_cells.add((r, cc))
            c = end

    # Vertical runs
    for c in range(width):
        r = 0
        while r < height:
            val = board[r][c]
            if val is None:
                r += 1
                continue
            end = r + 1
            while end < height and board[end][c] == val:
                end += 1
            if end - r >= 3:
                for rr in range(r, end):
                    v_cells.add((rr, c))
            r = end

    all_matched = h_cells | v_cells
    if not all_matched:
        return []

    # Merge touching matched cells of the same color into L/T/line groups
    visited: set[Coord] = set()
    groups: list[MatchGroup] = []
    for start in sorted(all_matched):
        if start in visited:
            continue
        color = board[start[0]][start[1]]
        if color is None:
            continue
        queue: deque[Coord] = deque([start])
        visited.add(start)
        comp: set[Coord] = {start}
        has_h = start in h_cells
        has_v = start in v_cells
        while queue:
            r, c = queue.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                nb = (nr, nc)
                if nb in all_matched and nb not in visited and board[nr][nc] == color:
                    visited.add(nb)
                    comp.add(nb)
                    if nb in h_cells:
                        has_h = True
                    if nb in v_cells:
                        has_v = True
                    queue.append(nb)
        groups.append(
            MatchGroup(
                color=color,
                cells=frozenset(comp),
                is_lt_shape=(has_h and has_v),
            )
        )
    return groups


def _has_match_at(board: NullableBoard | Match3Board, r: int, c: int) -> bool:
    """Fast local check whether cell `(r, c)` belongs to a 3+ horizontal or vertical run."""
    val = board[r][c]
    if val is None:
        return False
    height = len(board)
    width = len(board[0])

    # Horizontal count
    count = 1
    cc = c - 1
    while cc >= 0 and board[r][cc] == val:
        count += 1
        cc -= 1
    cc = c + 1
    while cc < width and board[r][cc] == val:
        count += 1
        cc += 1
    if count >= 3:
        return True

    # Vertical count
    count = 1
    rr = r - 1
    while rr >= 0 and board[rr][c] == val:
        count += 1
        rr -= 1
    rr = r + 1
    while rr < height and board[rr][c] == val:
        count += 1
        rr += 1
    return count >= 3


def _swap_creates_match(board: NullableBoard | Match3Board, p1: Coord, p2: Coord) -> bool:
    """Return True if swapping `p1` and `p2` immediately forms a 3+ match."""
    r1, c1 = p1
    r2, c2 = p2
    v1 = board[r1][c1]
    v2 = board[r2][c2]
    if v1 is None or v2 is None or v1 == v2:
        return False
    board[r1][c1], board[r2][c2] = v2, v1  # type: ignore[assignment]
    matched = _has_match_at(board, r1, c1) or _has_match_at(board, r2, c2)
    board[r1][c1], board[r2][c2] = v1, v2  # type: ignore[assignment]
    return matched


def _apply_gravity_no_refill(board: NullableBoard) -> None:
    """Drop existing tiles downward in-place, leaving newly vacated top cells as `None`."""
    height = len(board)
    width = len(board[0]) if height else 0
    for c in range(width):
        write_r = height - 1
        for r in range(height - 1, -1, -1):
            val = board[r][c]
            if val is not None:
                board[write_r][c] = val
                if write_r != r:
                    board[r][c] = None
                write_r -= 1
        for r in range(write_r, -1, -1):
            board[r][c] = None


def simulate_swap_no_refill(
    board: NullableBoard | Match3Board,
    p1: Coord,
    p2: Coord,
) -> SwapEvaluation:
    """Simulate a swap using only visible board tiles (no peeking at future RNG spawns).

    Empty cells created at the top stay `None` so only guaranteed initial clears
    and guaranteed cascades from existing falling tiles are scored.
    """
    sim: NullableBoard = [list(row) for row in board]
    r1, c1 = p1
    r2, c2 = p2
    if sim[r1][c1] is None or sim[r2][c2] is None or sim[r1][c1] == sim[r2][c2]:
        return SwapEvaluation(
            valid=False,
            points=0,
            tiles_cleared=0,
            waves=0,
            big_matches=0,
            avg_cleared_row=0.0,
            resulting_board=sim,
        )

    sim[r1][c1], sim[r2][c2] = sim[r2][c2], sim[r1][c1]
    groups = find_match_groups(sim)
    if not groups:
        sim[r1][c1], sim[r2][c2] = sim[r2][c2], sim[r1][c1]
        return SwapEvaluation(
            valid=False,
            points=0,
            tiles_cleared=0,
            waves=0,
            big_matches=0,
            avg_cleared_row=0.0,
            resulting_board=sim,
        )

    total_points = 0
    total_cleared = 0
    total_big = 0
    cleared_row_sum = 0
    wave = 0

    while groups:
        wave += 1
        wave_base = 0
        for g in groups:
            wave_base += g.base_points
            if g.is_big:
                total_big += 1
            for rr, cc in g.cells:
                sim[rr][cc] = None
                total_cleared += 1
                cleared_row_sum += rr
        total_points += wave_base * wave
        _apply_gravity_no_refill(sim)
        groups = find_match_groups(sim)

    avg_row = (cleared_row_sum / total_cleared) if total_cleared > 0 else 0.0
    return SwapEvaluation(
        valid=True,
        points=total_points,
        tiles_cleared=total_cleared,
        waves=wave,
        big_matches=total_big,
        avg_cleared_row=avg_row,
        resulting_board=sim,
    )


def find_legal_swaps(board: NullableBoard | Match3Board) -> list[tuple[Coord, Coord]]:
    """Return all adjacent coordinate pairs whose swap creates a 3+ match."""
    height = len(board)
    width = len(board[0]) if height else 0
    swaps: list[tuple[Coord, Coord]] = []
    for r in range(height):
        for c in range(width):
            if c + 1 < width and _swap_creates_match(board, (r, c), (r, c + 1)):
                swaps.append(((r, c), (r, c + 1)))
            if r + 1 < height and _swap_creates_match(board, (r, c), (r + 1, c)):
                swaps.append(((r, c), (r + 1, c)))
    return swaps


class GameMatch3(Game[Match3Board]):
    """Pure classic Match-3 game with deterministic RNG, gravity, and chain cascades."""

    name = "match3"
    display_name = "Match-3"
    case_sensitive_actions = False

    def __init__(
        self,
        width: int = 6,
        height: int = 6,
        num_colors: int = 5,
        max_moves: int = 25,
        target_score: int | None = None,
        seed: int | None = None,
    ) -> None:
        if width < 3 or height < 3:
            raise ValueError(f"Board must be at least 3x3, got {width}x{height}.")
        if not (3 <= num_colors <= len(ALL_COLORS)):
            raise ValueError(
                f"num_colors must be between 3 and {len(ALL_COLORS)}, got {num_colors}."
            )
        if max_moves < 1:
            raise ValueError(f"max_moves must be >= 1, got {max_moves}.")

        self.width = width
        self.height = height
        self.num_colors = num_colors
        self.colors: tuple[str, ...] = ALL_COLORS[:num_colors]
        self.max_moves = max_moves
        self.target_score = target_score

        # Full adjacent swap action space in canonical row-major order
        all_swaps: list[str] = []
        for r in range(self.height):
            for c in range(self.width):
                if c + 1 < self.width:
                    all_swaps.append(format_swap_action((r, c), (r, c + 1)))
                if r + 1 < self.height:
                    all_swaps.append(format_swap_action((r, c), (r + 1, c)))
        self.action_space = tuple(all_swaps)

        self._seed: int | None = seed
        self._rng = random.Random(seed)
        self.board: Match3Board = []
        self.score: int = 0
        self.turn: int = 0
        self.moves_left: int = max_moves
        self.tiles_cleared: int = 0
        self.best_cascade: int = 0
        self.total_cascades: int = 0
        self.big_matches: int = 0
        self.reshuffles: int = 0
        self.last_swap: tuple[Coord, Coord] | None = None
        self.last_wave_count: int = 0
        self.last_points_gained: int = 0
        self.last_animation: dict[str, JsonValue] | None = None
        self._cached_legal: list[str] | None = None

        self.reset(seed=seed)

    def _generate_playable_board(self) -> Match3Board:
        """Generate a board with zero initial 3-in-a-rows and at least 1 valid swap."""
        for _attempt in range(200):
            grid: Match3Board = [[""] * self.width for _ in range(self.height)]
            for r in range(self.height):
                for c in range(self.width):
                    forbidden: set[str] = set()
                    if c >= 2 and grid[r][c - 1] == grid[r][c - 2]:
                        forbidden.add(grid[r][c - 1])
                    if r >= 2 and grid[r - 1][c] == grid[r - 2][c]:
                        forbidden.add(grid[r - 1][c])
                    choices = [col for col in self.colors if col not in forbidden]
                    grid[r][c] = self._rng.choice(choices)
            if find_legal_swaps(grid):
                return grid

        # Deterministic fallback: construct a clean checkerboard-like board + guaranteed swap
        grid = [
            [self.colors[(r * 2 + c) % self.num_colors] for c in range(self.width)]
            for r in range(self.height)
        ]
        # Force a guaranteed valid swap at (0,0)-(0,1) without creating an initial match
        target = grid[0][0]
        alt = next(col for col in self.colors if col != target and col != grid[1][0] and col != grid[2][0])
        grid[0][1] = alt
        grid[1][1] = target
        grid[2][1] = target
        return grid

    def reset(self, seed: int | None = None) -> GameState[Match3Board]:
        if seed is not None:
            self._seed = seed
        self._rng = random.Random(self._seed)
        self.score = 0
        self.turn = 0
        self.moves_left = self.max_moves
        self.tiles_cleared = 0
        self.best_cascade = 0
        self.total_cascades = 0
        self.big_matches = 0
        self.reshuffles = 0
        self.last_swap = None
        self.last_wave_count = 0
        self.last_points_gained = 0
        self.last_animation = None
        self.board = self._generate_playable_board()
        self._cached_legal = None
        return self.get_state()

    def legal_actions(self) -> list[str]:
        if self.is_over():
            return []
        if self._cached_legal is None:
            self._cached_legal = [
                format_swap_action(p1, p2) for (p1, p2) in find_legal_swaps(self.board)
            ]
        return list(self._cached_legal)

    def resolve_action(self, raw_action: str, legal_actions: list[str]) -> str | None:
        direct = super().resolve_action(raw_action, legal_actions)
        if direct is not None:
            return direct
        parsed = parse_swap_action(raw_action)
        if parsed is None:
            return None
        canonical = format_swap_action(parsed[0], parsed[1])
        if canonical in legal_actions:
            return canonical
        return None

    def explain_illegal_action(self, action: str) -> str:
        parsed = parse_swap_action(action)
        if parsed is None:
            return (
                f"Action '{action}' is not a valid adjacent swap coordinate pair "
                "(expected format like 'A1-B1' or 'A1-A2'). Choose a legal swap."
            )
        (r1, c1), (r2, c2) = parsed
        if not (
            0 <= r1 < self.height
            and 0 <= c1 < self.width
            and 0 <= r2 < self.height
            and 0 <= c2 < self.width
        ):
            return (
                f"Swap '{action}' is out of bounds for this {self.width}x{self.height} board. "
                "Choose a different legal swap."
            )
        return (
            f"Swap '{format_swap_action((r1, c1), (r2, c2))}' does NOT create a 3-in-a-row match. "
            "Choose a different swap that creates a match of 3 or more identical tiles."
        )

    def _apply_gravity_and_refill_with_trace(
        self,
        grid: NullableBoard,
    ) -> tuple[Match3Board, list[dict[str, JsonValue]]]:
        """Drop surviving tiles down, refill top slots with isolated RNG, and record fall paths."""
        # Record surviving tiles per column BEFORE compacting so we know exact orig_r -> to_r
        survivors_by_col: list[list[tuple[int, str]]] = []
        for c in range(self.width):
            col_surv: list[tuple[int, str]] = []
            for r in range(self.height):
                val = grid[r][c]
                if val is not None:
                    col_surv.append((r, val))
            survivors_by_col.append(col_surv)

        _apply_gravity_no_refill(grid)
        filled: Match3Board = [[""] * self.width for _ in range(self.height)]
        falls: list[dict[str, JsonValue]] = []

        for c in range(self.width):
            col_surv = survivors_by_col[c]
            missing = self.height - len(col_surv)
            for r in range(self.height):
                val = grid[r][c]
                if val is None:
                    token = self._rng.choice(self.colors)
                    filled[r][c] = token
                    falls.append(
                        {
                            "token": token,
                            "col": c,
                            "from_row": r - missing,
                            "to_row": r,
                        }
                    )
                else:
                    filled[r][c] = val
                    orig_r, _orig_tok = col_surv[r - missing]
                    falls.append(
                        {
                            "token": val,
                            "col": c,
                            "from_row": orig_r,
                            "to_row": r,
                        }
                    )
        return filled, falls

    def step(self, action: str) -> StepResult[Match3Board]:
        if self.is_over():
            raise ValueError("Cannot step a finished Match-3 game.")

        legal = self.legal_actions()
        canonical = self.resolve_action(action, legal)
        if canonical is None:
            raise ValueError(f"Illegal Match-3 action {action!r}. Legal: {legal}")

        parsed = parse_swap_action(canonical)
        assert parsed is not None
        (r1, c1), (r2, c2) = parsed

        before_swap_board: Match3Board = [list(row) for row in self.board]

        # Perform swap
        self.board[r1][c1], self.board[r2][c2] = self.board[r2][c2], self.board[r1][c1]
        self.turn += 1
        self.moves_left -= 1
        self.last_swap = ((r1, c1), (r2, c2))

        total_reward = 0
        wave = 0
        turn_cleared = 0
        turn_big = 0
        wave_traces: list[dict[str, JsonValue]] = []

        groups = find_match_groups(self.board)
        while groups:
            wave += 1
            board_before_wave: Match3Board = [list(row) for row in self.board]
            wave_base = 0
            cleared_coords: list[list[int]] = []
            nullable: NullableBoard = [list(row) for row in self.board]
            for g in groups:
                wave_base += g.base_points
                if g.is_big:
                    turn_big += 1
                for rr, cc in sorted(g.cells):
                    nullable[rr][cc] = None
                    cleared_coords.append([rr, cc])
                    turn_cleared += 1
            wave_points = wave_base * wave
            total_reward += wave_points
            self.board, falls = self._apply_gravity_and_refill_with_trace(nullable)
            wave_traces.append(
                {
                    "wave": wave,
                    "board_before": board_before_wave,
                    "cleared": cleared_coords,
                    "falls": falls,
                    "points": wave_points,
                }
            )
            groups = find_match_groups(self.board)

        self.score += total_reward
        self.tiles_cleared += turn_cleared
        self.big_matches += turn_big
        if wave > self.best_cascade:
            self.best_cascade = wave
        if wave >= 2:
            self.total_cascades += wave - 1
        self.last_wave_count = wave
        self.last_points_gained = total_reward
        self._cached_legal = None

        # Auto-reshuffle if deadlocked while moves remain
        reshuffled_now = False
        if self.moves_left > 0 and not find_legal_swaps(self.board):
            self.board = self._generate_playable_board()
            self.reshuffles += 1
            reshuffled_now = True
            self._cached_legal = None

        self.last_animation = {
            "before_board": before_swap_board,
            "swap": [[r1, c1], [r2, c2]],
            "waves": wave_traces,
            "reshuffled": reshuffled_now,
        }

        state = self.get_state()
        return StepResult(
            state=state,
            reward=float(total_reward),
            done=state.is_over,
            info={
                "action": canonical,
                "waves": wave,
                "tiles_cleared": turn_cleared,
                "big_matches": turn_big,
                "reshuffled": reshuffled_now,
            },
        )

    def is_over(self) -> bool:
        return self.moves_left <= 0

    def has_won(self) -> bool:
        if self.target_score is None:
            return False
        return self.score >= self.target_score

    def get_metrics(self) -> dict[str, MetricValue]:
        return {
            "moves_left": self.moves_left,
            "tiles_cleared": self.tiles_cleared,
            "best_cascade": self.best_cascade,
            "total_cascades": self.total_cascades,
            "big_matches": self.big_matches,
            "reshuffles": self.reshuffles,
            "legal_swaps": len(self.legal_actions()),
        }

    def get_state(self) -> GameState[Match3Board]:
        return GameState(
            game=self.name,
            turn=self.turn,
            score=self.score,
            board=[list(row) for row in self.board],
            is_over=self.is_over(),
            won=self.has_won(),
            legal_actions=self.legal_actions(),
            metadata={
                "width": self.width,
                "height": self.height,
                "colors": list(self.colors),
                "max_moves": self.max_moves,
                "moves_left": self.moves_left,
                "tiles_cleared": self.tiles_cleared,
                "best_cascade": self.best_cascade,
                "total_cascades": self.total_cascades,
                "big_matches": self.big_matches,
                "reshuffles": self.reshuffles,
                "last_swap": (
                    [[self.last_swap[0][0], self.last_swap[0][1]], [self.last_swap[1][0], self.last_swap[1][1]]]
                    if self.last_swap is not None
                    else None
                ),
                "last_wave_count": self.last_wave_count,
                "last_points_gained": self.last_points_gained,
                "animation": self.last_animation,
            },
        )

    def format_observation(
        self,
        mode: str = "text",
        *,
        include_legal_actions: bool = True,
    ) -> str:
        legal = self.legal_actions()
        if mode == "json":
            payload: dict[str, object] = {
                "width": self.width,
                "height": self.height,
                "colors": list(self.colors),
                "turn": self.turn,
                "score": self.score,
                "moves_left": self.moves_left,
                "max_moves": self.max_moves,
                "best_cascade": self.best_cascade,
                "tiles_cleared": self.tiles_cleared,
                "big_matches": self.big_matches,
                "board": [list(row) for row in self.board],
            }
            if include_legal_actions:
                payload["legal_actions"] = legal
            return json.dumps(payload, separators=(",", ":"))

        col_labels = [col_to_label(c) for c in range(self.width)]
        col_w = max(1, max(len(lbl) for lbl in col_labels))
        row_w = len(str(self.height))
        header_cells = " ".join(lbl.rjust(col_w) for lbl in col_labels)
        border = "-" * (len(header_cells) + 2)
        lines = [
            f"{' ' * (row_w + 3)}{header_cells}",
            f"{' ' * (row_w + 1)}+{border}+",
        ]
        for r in range(self.height):
            row_cells = " ".join(self.board[r][c].rjust(col_w) for c in range(self.width))
            lines.append(f"{str(r + 1).rjust(row_w)} | {row_cells} |")
        lines.append(f"{' ' * (row_w + 1)}+{border}+")
        lines.append(
            f"Score: {self.score} | Moves Left: {self.moves_left}/{self.max_moves} | "
            f"Best Cascade: {self.best_cascade}x | Turn: {self.turn}"
        )
        if include_legal_actions:
            lines.append(f"Legal Swaps ({len(legal)}): {', '.join(legal)}")
        return "\n".join(lines)

    def clone(self) -> Self:
        cls = type(self)
        copy = cls.__new__(cls)
        copy.width = self.width
        copy.height = self.height
        copy.num_colors = self.num_colors
        copy.colors = self.colors
        copy.max_moves = self.max_moves
        copy.target_score = self.target_score
        copy.action_space = self.action_space
        copy._seed = self._seed
        copy._rng = random.Random()
        copy._rng.setstate(self._rng.getstate())
        copy.board = [list(row) for row in self.board]
        copy.score = self.score
        copy.turn = self.turn
        copy.moves_left = self.moves_left
        copy.tiles_cleared = self.tiles_cleared
        copy.best_cascade = self.best_cascade
        copy.total_cascades = self.total_cascades
        copy.big_matches = self.big_matches
        copy.reshuffles = self.reshuffles
        copy.last_swap = self.last_swap
        copy.last_wave_count = self.last_wave_count
        copy.last_points_gained = self.last_points_gained
        copy.last_animation = None
        copy._cached_legal = list(self._cached_legal) if self._cached_legal is not None else None
        return copy
