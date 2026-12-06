"""Abstract base contract for all players/agents in llm-game-bench."""

from __future__ import annotations

from abc import ABC, abstractmethod

from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse, MetricValue, RunSummary


class Agent(ABC):
    """Base class for Human, Random, Classical Solver, and LLM agents."""

    name: str
    display_name: str
    is_human: bool = False
    model_name: str | None = None

    def on_game_start(self, game_name: str, seed: int | None) -> None:
        """Optional hook called before turn 1 of each match."""

    @abstractmethod
    def select_action(self, game: Game) -> AgentResponse:
        """Choose the next action given the current game instance."""

    def get_config(self) -> dict[str, MetricValue]:
        """Return serializable agent configuration parameters saved in `summary.json`."""
        return {}

    def on_game_end(self, summary: RunSummary) -> None:
        """Optional hook called once a match concludes."""
