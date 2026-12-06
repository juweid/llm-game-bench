"""Registries for games and agents so new games/agents plug in cleanly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game


@dataclass(frozen=True)
class GameSpec:
    name: str
    display_name: str
    factory: Callable[..., Game]
    description: str = ""


@dataclass(frozen=True)
class AgentSpec:
    name: str
    display_name: str
    factory: Callable[..., Agent]
    compatible_games: tuple[str, ...] | None = None  # None = works with all games
    is_human: bool = False
    is_preset: bool = False
    kind: str = "classical"  # e.g. "human", "classical", "decision", "llm"
    description: str = ""


class Registry:
    """Central registry for discoverable games and agents."""

    def __init__(self) -> None:
        self._games: dict[str, GameSpec] = {}
        self._agents: dict[str, AgentSpec] = {}

    def register_game(self, spec: GameSpec) -> None:
        self._games[spec.name] = spec

    def register_agent(self, spec: AgentSpec) -> None:
        self._agents[spec.name] = spec

    def list_games(self) -> list[GameSpec]:
        return list(self._games.values())

    def list_agents(
        self,
        game_name: str | None = None,
        *,
        include_presets: bool = True,
    ) -> list[AgentSpec]:
        specs = list(self._agents.values())
        if not include_presets:
            specs = [spec for spec in specs if not spec.is_preset]
        if game_name is None:
            return specs
        return [
            spec
            for spec in specs
            if spec.compatible_games is None or game_name in spec.compatible_games
        ]

    def get_game_spec(self, name: str) -> GameSpec:
        if name not in self._games:
            available = ", ".join(sorted(self._games)) or "<none>"
            raise KeyError(f"Unknown game '{name}'. Available: {available}")
        return self._games[name]

    def get_agent_spec(self, name: str) -> AgentSpec:
        if name not in self._agents:
            available = ", ".join(sorted(self._agents)) or "<none>"
            raise KeyError(f"Unknown agent '{name}'. Available: {available}")
        return self._agents[name]

    def create_game(self, name: str, **kwargs: Any) -> Game:
        return self.get_game_spec(name).factory(**kwargs)

    def create_agent(self, name: str, **kwargs: Any) -> Agent:
        return self.get_agent_spec(name).factory(**kwargs)
