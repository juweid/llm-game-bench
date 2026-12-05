"""Multi-seed, multi-agent headless benchmark runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from llm_game_bench.benchmark.logger import JSONLRunLogger
from llm_game_bench.benchmark.metrics import AgentBenchmarkAggregate, aggregate_summaries
from llm_game_bench.bootstrap import build_default_registry
from llm_game_bench.core.registry import Registry
from llm_game_bench.core.runner import MatchRunner
from llm_game_bench.core.types import RunSummary


def run_benchmark_suite(
    *,
    game_name: str,
    agent_names: list[str],
    seeds: list[int],
    output_dir: str | Path = "runs",
    save_logs: bool = True,
    max_turns: int | None = None,
    agent_kwargs: dict[str, dict[str, Any]] | None = None,
    on_run_complete: Callable[[RunSummary], None] | None = None,
    registry: Registry | None = None,
) -> tuple[list[RunSummary], list[AgentBenchmarkAggregate]]:
    """Run all `(agent, seed)` combinations and return summaries + aggregates."""
    reg = registry or build_default_registry()
    summaries: list[RunSummary] = []
    kwargs_map = agent_kwargs or {}

    for agent_name in agent_names:
        spec = reg.get_agent_spec(agent_name)
        if spec.is_human:
            raise ValueError(f"Agent '{agent_name}' is human-only and cannot run in batch bench mode.")

        for seed in seeds:
            game = reg.create_game(game_name)
            agent = reg.create_agent(agent_name, **kwargs_map.get(agent_name, {}))
            logger = JSONLRunLogger(output_dir) if save_logs else None
            runner = MatchRunner(logger=logger, max_turns=max_turns)
            summary = runner.run(game, agent, seed=seed)
            summaries.append(summary)
            if on_run_complete is not None:
                on_run_complete(summary)

    return summaries, aggregate_summaries(summaries)
