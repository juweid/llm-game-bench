"""Seeded uniform-random baseline agent (works on any Game)."""

from __future__ import annotations

import random
import time

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse


class RandomAgent(Agent):
    """Selects uniformly at random among legal actions."""

    name = "random"
    display_name = "Random Baseline"

    def __init__(self, *, seed: int | None = None) -> None:
        self._fixed_seed = seed
        self._rng = random.Random(seed)

    def on_game_start(self, game_name: str, seed: int | None) -> None:
        effective_seed = self._fixed_seed if self._fixed_seed is not None else seed
        self._rng = random.Random(effective_seed)

    def select_action(self, game: Game) -> AgentResponse:
        t0 = time.perf_counter()
        legal = game.legal_actions()
        if not legal:
            return AgentResponse(action=None, forfeit=True)
        choice = self._rng.choice(legal)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(
            action=choice,
            latency_ms=round(latency_ms, 3),
            reasoning=f"Uniform random choice from {len(legal)} legal moves.",
        )
