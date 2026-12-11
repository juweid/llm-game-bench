"""Headless match execution and summary computation."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Callable, Protocol

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import (
    AgentResponse,
    GameState,
    RunSummary,
    TurnRecord,
    utc_now_iso,
)


class RunLoggerProtocol(Protocol):
    def start_run(self, run_id: str, game: str, agent: str, seed: int | None) -> None: ...
    def log_turn(self, record: TurnRecord) -> None: ...
    def finish_run(self, summary: RunSummary) -> None: ...


def make_run_id(
    game_name: str,
    agent_name: str,
    seed: int | None,
    *,
    model_name: str | None = None,
    tag: str | None = None,
) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:19]
    seed_part = f"seed{seed}" if seed is not None else "rand"
    safe_agent = agent_name.replace("/", "_").replace(":", "_").replace(" ", "_")
    if model_name:
        short_model = model_name.split("/")[-1].replace(":", "_").replace(" ", "_")
        if short_model and short_model not in safe_agent:
            safe_agent = f"{safe_agent}_{short_model}"
    tag_part = f"_{tag.replace('/', '_').replace(' ', '_')}" if tag else ""
    return f"{ts}_{game_name}_{safe_agent}{tag_part}_{seed_part}"


def compute_percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[idx]


def apply_turn(
    game: Game,
    response: AgentResponse,
    *,
    turn_number: int,
    seed: int | None,
    measured_latency_ms: float = 0.0,
) -> tuple[TurnRecord, GameState]:
    """Apply an `AgentResponse` to `game` and build the canonical `TurnRecord`.

    Shared by both `MatchRunner` (headless) and `WorkbenchWindow` (GUI) so turn
    logging and forfeit handling live in one place.
    """
    before = game.get_state()
    latency_ms = response.latency_ms if response.latency_ms > 0 else measured_latency_ms
    is_forfeit = response.forfeit or response.action is None

    if is_forfeit:
        after = before
        action = None
        reward = 0.0
        done = True
    else:
        assert response.action is not None
        step_result = game.step(response.action)
        after = step_result.state
        action = response.action
        reward = step_result.reward
        done = step_result.done

    record = TurnRecord(
        turn=turn_number,
        seed=seed,
        board_before=before.board,
        legal_actions=before.legal_actions,
        action=action,
        reward=reward,
        score=after.score,
        is_over=done,
        won=after.won,
        latency_ms=round(latency_ms, 3),
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        reasoning_tokens=response.reasoning_tokens,
        cost_usd=round(response.cost_usd, 8),
        invalid_attempts=response.invalid_attempts,
        used_fallback=response.used_fallback,
        forfeit=is_forfeit,
        reasoning=response.reasoning,
        game_metrics=game.get_metrics(),
    )
    return record, after


def build_run_summary(
    *,
    run_id: str,
    game: Game,
    agent: Agent,
    seed: int | None,
    started_at: str,
    turns: list[TurnRecord],
    forfeited: bool = False,
) -> RunSummary:
    state = game.get_state()
    latencies = [t.latency_ms for t in turns]
    total_latency = sum(latencies)
    invalid_attempts = sum(t.invalid_attempts for t in turns)
    fallback_moves = sum(1 for t in turns if t.used_fallback)
    total_attempts = len(turns) + invalid_attempts

    return RunSummary(
        run_id=run_id,
        game=game.name,
        agent=agent.name,
        model=agent.model_name,
        seed=seed,
        started_at=started_at,
        finished_at=utc_now_iso(),
        final_score=state.score,
        total_turns=len(turns),
        won=state.won,
        forfeited=forfeited,
        invalid_move_attempts=invalid_attempts,
        invalid_move_rate=(invalid_attempts / total_attempts) if total_attempts else 0.0,
        fallback_moves=fallback_moves,
        total_latency_ms=round(total_latency, 3),
        avg_latency_ms=round(total_latency / len(turns), 3) if turns else 0.0,
        p95_latency_ms=round(compute_percentile(latencies, 95.0), 3),
        total_input_tokens=sum(t.input_tokens for t in turns),
        total_output_tokens=sum(t.output_tokens for t in turns),
        total_reasoning_tokens=sum(t.reasoning_tokens for t in turns),
        total_cost_usd=round(sum(t.cost_usd for t in turns), 8),
        agent_config=agent.get_config(),
        game_metrics=game.get_metrics(),
    )


class MatchRunner:
    """Executes a complete match between a Game and an Agent."""

    def __init__(
        self,
        *,
        logger: RunLoggerProtocol | None = None,
        max_turns: int | None = None,
        on_turn: Callable[[TurnRecord], None] | None = None,
    ) -> None:
        self.logger = logger
        self.max_turns = max_turns
        self.on_turn = on_turn

    def run(self, game: Game, agent: Agent, seed: int | None = None) -> RunSummary:
        started_at = utc_now_iso()
        game.reset(seed=seed)
        agent_cfg = agent.get_config()
        obs_mode = agent_cfg.get("observation_mode")
        effort = agent_cfg.get("reasoning_effort")
        tag_parts: list[str] = []
        if isinstance(obs_mode, str) and obs_mode:
            tag_parts.append(obs_mode)
        if isinstance(effort, str) and effort and effort != "default":
            tag_parts.append(effort)
        run_id = make_run_id(
            game.name,
            agent.name,
            seed,
            model_name=agent.model_name,
            tag="_".join(tag_parts) if tag_parts else None,
        )

        if self.logger is not None:
            self.logger.start_run(run_id, game.name, agent.name, seed)

        agent.on_game_start(game.name, seed)
        turns: list[TurnRecord] = []
        forfeited = False

        while not game.is_over():
            if self.max_turns is not None and len(turns) >= self.max_turns:
                break

            t0 = time.perf_counter()
            response: AgentResponse = agent.select_action(game)
            measured_ms = (time.perf_counter() - t0) * 1000.0

            record, _ = apply_turn(
                game,
                response,
                turn_number=len(turns) + 1,
                seed=seed,
                measured_latency_ms=measured_ms,
            )
            turns.append(record)
            if self.logger is not None:
                self.logger.log_turn(record)
            if self.on_turn is not None:
                self.on_turn(record)

            if record.forfeit:
                forfeited = True
                break

        summary = build_run_summary(
            run_id=run_id,
            game=game,
            agent=agent,
            seed=seed,
            started_at=started_at,
            turns=turns,
            forfeited=forfeited,
        )
        agent.on_game_end(summary)
        if self.logger is not None:
            self.logger.finish_run(summary)
        return summary
