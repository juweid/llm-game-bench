"""Core data contracts for games, agents, turn logs, and benchmark summaries."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, JsonValue

type MetricValue = int | float | bool | str
type RunStatus = Literal["ok", "unsupported", "error"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GameState[BoardT = JsonValue](BaseModel):
    """Serializable snapshot of a game's current state."""

    game: str
    turn: int
    score: int
    is_over: bool
    won: bool = False
    legal_actions: list[str] = Field(default_factory=list)
    board: BoardT
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class StepResult[BoardT = JsonValue](BaseModel):
    """Result returned by `Game.step(action)`."""

    state: GameState[BoardT]
    reward: float = 0.0
    done: bool = False
    info: dict[str, JsonValue] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Decision and telemetry returned by `Agent.select_action(game)`."""

    action: str | None
    latency_ms: float = 0.0
    reasoning: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    invalid_attempts: int = 0
    used_fallback: bool = False
    forfeit: bool = False
    raw_output: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class TurnRecord(BaseModel):
    """One line in `events.jsonl`, capturing a complete turn."""

    turn: int
    seed: int | None
    board_before: JsonValue
    legal_actions: list[str]
    action: str | None
    reward: float
    score: int
    is_over: bool
    won: bool
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    invalid_attempts: int = 0
    used_fallback: bool = False
    forfeit: bool = False
    reasoning: str | None = None
    game_metrics: dict[str, MetricValue] = Field(default_factory=dict)


class RunSummary(BaseModel):
    """Run-level summary saved to `summary.json` and aggregated in benchmarks."""

    run_id: str
    game: str
    agent: str
    model: str | None = None
    seed: int | None = None
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str = Field(default_factory=utc_now_iso)
    final_score: int = 0
    total_turns: int = 0
    won: bool = False
    forfeited: bool = False
    invalid_move_attempts: int = 0
    invalid_move_rate: float = 0.0
    fallback_moves: int = 0
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_cost_usd: float = 0.0
    status: RunStatus = "ok"
    error: str | None = None
    agent_config: dict[str, MetricValue] = Field(default_factory=dict)
    game_metrics: dict[str, MetricValue] = Field(default_factory=dict)
