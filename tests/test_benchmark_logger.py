"""Tests for JSONL run logging and benchmark aggregation."""

from __future__ import annotations

import json
from pathlib import Path

from llm_game_bench.agents import Heuristic2048Agent, RandomAgent
from llm_game_bench.benchmark import (
    JSONLRunLogger,
    aggregate_summaries,
    format_summary_table,
    run_benchmark_suite,
)
from llm_game_bench.core.runner import MatchRunner
from llm_game_bench.games.game_2048 import Game2048


def test_jsonl_logger_writes_events_and_summary(tmp_path: Path):
    logger = JSONLRunLogger(tmp_path)
    runner = MatchRunner(logger=logger, max_turns=25)
    summary = runner.run(Game2048(), RandomAgent(), seed=12)

    assert logger.run_dir is not None
    events_path = logger.run_dir / "events.jsonl"
    summary_path = logger.run_dir / "summary.json"
    assert events_path.exists()
    assert summary_path.exists()

    lines = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == summary.total_turns
    assert lines[0]["turn"] == 1
    assert lines[0]["seed"] == 12

    saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved_summary["run_id"] == summary.run_id
    assert saved_summary["final_score"] == summary.final_score


def test_benchmark_suite_and_aggregation(tmp_path: Path):
    summaries, aggregates = run_benchmark_suite(
        game_name="2048",
        agent_names=["random", "heuristic-2048"],
        seeds=[0, 1],
        output_dir=tmp_path,
        save_logs=True,
        max_turns=60,
    )
    assert len(summaries) == 4
    assert len(aggregates) == 2
    recomputed = aggregate_summaries(summaries)
    assert len(recomputed) == 2
    table = format_summary_table(aggregates)
    assert "random" in table
    assert "heuristic-2048" in table
