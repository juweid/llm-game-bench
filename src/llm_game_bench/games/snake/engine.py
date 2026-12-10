"""Pure Python Snake game engine with isolated deterministic RNG."""

from __future__ import annotations

import json
import random
from collections import deque

from pydantic import JsonValue

from llm_game_bench.core.game import Game
from llm_game_bench.core.types import GameState, MetricValue, StepResult

ACTIONS: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT")
DEFAULT_MAX_STEPS_WITHOUT_FOOD: int = 100
DELTAS: dict[str, tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}
OPPOSITE: dict[str, str] = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}

type SnakeBoard = list[list[str]]
type Coord = tuple[int, int]


class GameSnake(Game[SnakeBoard]):
    """Classic grid Snake with deterministic spawns and configurable dimensions.

    Legality design for AI benchmarking:
    - Reversing 180 degrees directly into the neck is illegal (3 legal moves).
    - Moving into a wall or own body is a legal action that ends the game,
      so `action_space="legal"` still tests genuine spatial perception.
    - Moving into the current tail cell is safe when not eating food on that
      turn, because the tail vacates simultaneously.
    """

    name = "snake"
    display_name = "Snake"
    action_space = ACTIONS

    def __init__(
        self,
        *,
        width: int = 8,
        height: int = 8,
        apple_points: int = 10,
        max_steps_without_food: int | None = DEFAULT_MAX_STEPS_WITHOUT_FOOD,
    ) -> None:
        if width < 4 or height < 4:
            raise ValueError("Snake board must be at least 4x4.")
        resolved_max_steps = (
            DEFAULT_MAX_STEPS_WITHOUT_FOOD
            if max_steps_without_food is None
            else max_steps_without_food
        )
        if resolved_max_steps < 1:
            raise ValueError("max_steps_without_food must be at least 1.")
        self.width = width
        self.height = height
        self.apple_points = apple_points
        self.max_steps_without_food = resolved_max_steps
        self._rng = random.Random()
        self._seed: int | None = None
        self._snake: deque[Coord] = deque()
        self._occupied: set[Coord] = set()
        self._direction: str = "RIGHT"
        self._food: Coord | None = None
        self._score: int = 0
        self._turn: int = 0
        self._apples_eaten: int = 0
        self._steps_since_food: int = 0
        self._is_over: bool = False
        self._won: bool = False
        self._death_reason: str | None = None
        self._last_action: str | None = None
        self.reset(seed=None)

    @property
    def snake(self) -> list[Coord]:
        """Head-to-tail list of `(row, col)` coordinates."""
        return list(self._snake)

    @property
    def direction(self) -> str:
        return self._direction

    @property
    def food(self) -> Coord | None:
        return self._food

    @property
    def score(self) -> int:
        return self._score

    @property
    def turn(self) -> int:
        return self._turn

    @property
    def death_reason(self) -> str | None:
        return self._death_reason

    def _spawn_food(self) -> Coord | None:
        empty = [
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if (r, c) not in self._occupied
        ]
        if not empty:
            return None
        return self._rng.choice(empty)

    def _build_grid(self) -> SnakeBoard:
        grid: SnakeBoard = [["." for _ in range(self.width)] for _ in range(self.height)]
        if self._food is not None:
            fr, fc = self._food
            grid[fr][fc] = "F"
        segments = list(self._snake)
        for idx, (r, c) in enumerate(segments):
            if idx == 0:
                grid[r][c] = "H"
            elif idx == len(segments) - 1:
                grid[r][c] = "T"
            else:
                grid[r][c] = "o"
        return grid

    def reset(self, seed: int | None = None) -> GameState[SnakeBoard]:
        self._seed = seed
        self._rng = random.Random(seed)
        mid_r = self.height // 2
        head_c = max(2, self.width // 2)
        initial: list[Coord] = [(mid_r, head_c), (mid_r, head_c - 1), (mid_r, head_c - 2)]
        self._snake = deque(initial)
        self._occupied = set(initial)
        self._direction = "RIGHT"
        self._score = 0
        self._turn = 0
        self._apples_eaten = 0
        self._steps_since_food = 0
        self._is_over = False
        self._won = False
        self._death_reason = None
        self._last_action = None
        self._food = self._spawn_food()
        return self.get_state()

    def load_state(
        self,
        *,
        snake: list[Coord],
        direction: str,
        food: Coord | None,
        score: int = 0,
        turn: int = 0,
        apples_eaten: int = 0,
        steps_since_food: int = 0,
        seed: int | None = None,
    ) -> GameState[SnakeBoard]:
        """Load a custom Snake state for deterministic unit tests and scenarios."""
        if not snake:
            raise ValueError("Snake must have at least 1 segment.")
        if direction not in DELTAS:
            raise ValueError(f"Unknown Snake direction: {direction!r}.")
        self._seed = seed
        self._rng = random.Random(seed)
        self._snake = deque(snake)
        self._occupied = set(snake)
        self._direction = direction
        self._food = food
        self._score = score
        self._turn = turn
        self._apples_eaten = apples_eaten
        self._steps_since_food = steps_since_food
        self._is_over = False
        self._won = len(self._snake) >= self.width * self.height
        if self._won:
            self._is_over = True
        self._death_reason = None
        self._last_action = None
        return self.get_state()

    def legal_actions(self) -> list[str]:
        if self._is_over:
            return []
        if len(self._snake) <= 1:
            return list(ACTIONS)
        blocked = OPPOSITE[self._direction]
        return [act for act in ACTIONS if act != blocked]

    def is_over(self) -> bool:
        return self._is_over

    def has_won(self) -> bool:
        return self._won

    def get_metrics(self) -> dict[str, MetricValue]:
        total_cells = self.width * self.height
        metrics: dict[str, MetricValue] = {
            "length": len(self._snake),
            "apples_eaten": self._apples_eaten,
            "fill_ratio": round(len(self._snake) / total_cells, 4),
            "steps_since_food": self._steps_since_food,
            "direction": self._direction,
        }
        if self._death_reason is not None:
            metrics["death_reason"] = self._death_reason
        return metrics

    def get_state(self) -> GameState[SnakeBoard]:
        metadata: dict[str, JsonValue] = {
            "width": self.width,
            "height": self.height,
            "snake": [[r, c] for (r, c) in self._snake],
            "food": [self._food[0], self._food[1]] if self._food is not None else None,
            "direction": self._direction,
            "length": len(self._snake),
            "apples_eaten": self._apples_eaten,
            "steps_since_food": self._steps_since_food,
            "max_steps_without_food": self.max_steps_without_food,
            "death_reason": self._death_reason,
            "last_action": self._last_action,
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

    def step(self, action: str) -> StepResult[SnakeBoard]:
        if self._is_over:
            raise ValueError("Cannot step a finished Snake game.")
        norm = action.strip().upper()
        if norm not in DELTAS:
            raise ValueError(f"Unknown Snake action: {action!r}. Expected one of {ACTIONS}.")
        if norm not in self.legal_actions():
            raise ValueError(
                f"Illegal 180-degree reversal '{norm}' while moving '{self._direction}'."
            )

        self._turn += 1
        self._last_action = norm
        dr, dc = DELTAS[norm]
        hr, hc = self._snake[0]
        next_head: Coord = (hr + dr, hc + dc)
        nr, nc = next_head

        # Wall collision check
        if not (0 <= nr < self.height and 0 <= nc < self.width):
            self._direction = norm
            self._is_over = True
            self._death_reason = "wall"
            return StepResult(
                state=self.get_state(),
                reward=0.0,
                done=True,
                info={"death_reason": "wall"},
            )

        ate_food = self._food is not None and next_head == self._food
        tail = self._snake[-1]

        # Self collision check (moving onto the vacating tail cell is legal when not eating)
        hits_body = next_head in self._occupied and (ate_food or next_head != tail)
        if hits_body:
            self._direction = norm
            self._is_over = True
            self._death_reason = "self"
            return StepResult(
                state=self.get_state(),
                reward=0.0,
                done=True,
                info={"death_reason": "self"},
            )

        # Advance snake
        self._direction = norm
        if not ate_food:
            popped = self._snake.pop()
            self._occupied.discard(popped)
        self._snake.appendleft(next_head)
        self._occupied.add(next_head)

        reward = 0.0
        if ate_food:
            self._apples_eaten += 1
            self._score += self.apple_points
            self._steps_since_food = 0
            reward = float(self.apple_points)
            if len(self._snake) >= self.width * self.height:
                self._food = None
                self._won = True
                self._is_over = True
            else:
                self._food = self._spawn_food()
        else:
            self._steps_since_food += 1
            if self._steps_since_food >= self.max_steps_without_food:
                self._is_over = True
                self._death_reason = "starvation"

        state = self.get_state()
        info: dict[str, JsonValue] = {"ate_food": ate_food}
        if self._death_reason is not None:
            info["death_reason"] = self._death_reason
        return StepResult(
            state=state,
            reward=reward,
            done=self._is_over,
            info=info,
        )

    def explain_illegal_action(self, action: str) -> str:
        return (
            f"Action '{action}' is ILLEGAL right now: the snake is moving {self._direction} "
            f"and cannot reverse 180 degrees directly into its neck. "
            f"Choose a different direction."
        )

    def format_observation(
        self,
        mode: str = "text",
        *,
        include_legal_actions: bool = True,
    ) -> str:
        state = self.get_state()
        if mode == "json":
            payload: dict[str, JsonValue] = {
                "game": self.name,
                "width": self.width,
                "height": self.height,
                "turn": state.turn,
                "score": state.score,
                "length": len(self._snake),
                "direction": self._direction,
                "head": [self._snake[0][0], self._snake[0][1]],
                "snake": [[r, c] for (r, c) in self._snake],
                "food": [self._food[0], self._food[1]] if self._food is not None else None,
                "steps_since_food": self._steps_since_food,
                "max_steps_without_food": self.max_steps_without_food,
                "grid": state.board,
            }
            if include_legal_actions:
                payload["legal_actions"] = state.legal_actions
            return json.dumps(payload, separators=(",", ":"))

        grid = state.board
        col_header = "   " + " ".join(str(c) for c in range(self.width))
        border = "  +" + "-" * (self.width * 2 + 1) + "+"
        lines = [
            f"Score: {state.score} | Length: {len(self._snake)}/{self.width * self.height} "
            f"| Direction: {self._direction} | Turn: {state.turn}",
            f"Head: ({self._snake[0][0]}, {self._snake[0][1]}) | "
            f"Food: {self._food if self._food is not None else 'None'} | "
            f"Hunger: {self._steps_since_food}/{self.max_steps_without_food}",
            col_header,
            border,
        ]
        for r, row in enumerate(grid):
            lines.append(f"{r:2d}| " + " ".join(row) + " |")
        lines.append(border)
        if include_legal_actions:
            lines.append(f"Legal Actions: {', '.join(state.legal_actions)}")
        return "\n".join(lines)

    def clone(self) -> GameSnake:
        copy_game = GameSnake.__new__(GameSnake)
        copy_game.width = self.width
        copy_game.height = self.height
        copy_game.apple_points = self.apple_points
        copy_game.max_steps_without_food = self.max_steps_without_food
        copy_game._seed = self._seed
        copy_game._rng = random.Random()
        copy_game._rng.setstate(self._rng.getstate())
        copy_game._snake = deque(self._snake)
        copy_game._occupied = set(self._occupied)
        copy_game._direction = self._direction
        copy_game._food = self._food
        copy_game._score = self._score
        copy_game._turn = self._turn
        copy_game._apples_eaten = self._apples_eaten
        copy_game._steps_since_food = self._steps_since_food
        copy_game._is_over = self._is_over
        copy_game._won = self._won
        copy_game._death_reason = self._death_reason
        copy_game._last_action = self._last_action
        return copy_game
