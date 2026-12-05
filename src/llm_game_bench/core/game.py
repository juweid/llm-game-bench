"""Abstract base contract for all games in llm-game-bench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

from pydantic import JsonValue

from llm_game_bench.core.types import GameState, MetricValue, StepResult


class Game[BoardT = JsonValue](ABC):
    """Game-agnostic interface implemented by every game in `games/`."""

    name: str
    display_name: str
    action_space: tuple[str, ...]

    @abstractmethod
    def reset(self, seed: int | None = None) -> GameState[BoardT]:
        """Reset the game to an initial state using an isolated RNG seed."""

    @abstractmethod
    def get_state(self) -> GameState[BoardT]:
        """Return a serializable snapshot of the current game state."""

    @abstractmethod
    def legal_actions(self) -> list[str]:
        """Return all valid actions in the current state."""

    @abstractmethod
    def step(self, action: str) -> StepResult[BoardT]:
        """Apply a legal action and advance the game by one turn."""

    @abstractmethod
    def is_over(self) -> bool:
        """Return True when no legal moves remain or a terminal condition is hit."""

    @abstractmethod
    def has_won(self) -> bool:
        """Return True if the game's win condition has been reached."""

    @abstractmethod
    def get_metrics(self) -> dict[str, MetricValue]:
        """Return game-specific metrics (e.g. max_tile, empty_cells for 2048)."""

    @abstractmethod
    def format_observation(
        self,
        mode: str = "text",
        *,
        include_legal_actions: bool = True,
    ) -> str:
        """Format the current state for display or LLM prompting."""

    @abstractmethod
    def clone(self) -> Self:
        """Return an independent copy of this game state for search/lookahead."""
