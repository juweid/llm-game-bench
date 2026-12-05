"""Core game-agnostic interfaces and match orchestration."""

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.registry import AgentSpec, GameSpec, Registry
from llm_game_bench.core.runner import (
    MatchRunner,
    apply_turn,
    build_run_summary,
    make_run_id,
)
from llm_game_bench.core.types import (
    AgentResponse,
    GameState,
    MetricValue,
    RunSummary,
    StepResult,
    TurnRecord,
)

__all__ = [
    "Agent",
    "AgentResponse",
    "AgentSpec",
    "Game",
    "GameSpec",
    "GameState",
    "MatchRunner",
    "MetricValue",
    "Registry",
    "RunSummary",
    "StepResult",
    "TurnRecord",
    "apply_turn",
    "build_run_summary",
    "make_run_id",
]
