"""Composition root: builds the default Registry of built-in games and agents."""

from __future__ import annotations

from llm_game_bench.agents import (
    Expectimax2048Agent,
    Heuristic2048Agent,
    HumanAgent,
    RandomAgent,
)
from llm_game_bench.core.registry import AgentSpec, GameSpec, Registry
from llm_game_bench.games import Game2048


def build_default_registry() -> Registry:
    """Create a fresh Registry populated with all built-in games and agents."""
    reg = Registry()

    # ---- Built-in Games ----
    reg.register_game(
        GameSpec(
            name="2048",
            display_name="2048",
            factory=Game2048,
            description="Classic 4x4 sliding-tile puzzle with deterministic seeded spawns.",
        )
    )

    # ---- Built-in Agents ----
    reg.register_agent(
        AgentSpec(
            name="human",
            display_name="Human Player",
            factory=HumanAgent,
            compatible_games=None,
            is_human=True,
            description="Play interactively using Arrow keys or WASD.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="random",
            display_name="Random Baseline",
            factory=RandomAgent,
            compatible_games=None,
            description="Selects uniformly at random among legal moves.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="heuristic-2048",
            display_name="Heuristic (1-ply)",
            factory=Heuristic2048Agent,
            compatible_games=("2048",),
            description="Fast 1-ply lookahead using 2048 monotonicity, empty-cell, and merge heuristics.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="expectimax-2048",
            display_name="Expectimax (Optimal Solver)",
            factory=Expectimax2048Agent,
            compatible_games=("2048",),
            description="Depth-limited Expectimax search with probability pruning and transposition caching.",
        )
    )

    return reg
