"""Sanity and determinism tests for Random, Heuristic, and Expectimax agents."""

from __future__ import annotations

from llm_game_bench.agents import Expectimax2048Agent, Heuristic2048Agent, RandomAgent
from llm_game_bench.core.runner import MatchRunner
from llm_game_bench.games.game_2048 import Game2048


def test_random_agent_deterministic_run():
    runner = MatchRunner()
    s1 = runner.run(Game2048(), RandomAgent(), seed=42)
    s2 = runner.run(Game2048(), RandomAgent(), seed=42)
    assert s1.final_score == s2.final_score
    assert s1.total_turns == s2.total_turns
    assert s1.game_metrics["max_tile"] == s2.game_metrics["max_tile"]
    assert s1.total_turns > 10


def test_heuristic_beats_random_on_fixed_seed():
    runner = MatchRunner()
    rand_summary = runner.run(Game2048(), RandomAgent(), seed=101)
    heur_summary = runner.run(Game2048(), Heuristic2048Agent(), seed=101)
    assert heur_summary.final_score > rand_summary.final_score
    assert heur_summary.game_metrics["max_tile"] >= 256


def test_expectimax_reaches_high_tile():
    runner = MatchRunner()
    # Fixed depth=3 keeps test fast (~0.5-1s) while consistently outperforming heuristics
    summary = runner.run(Game2048(), Expectimax2048Agent(depth=3), seed=7)
    assert summary.final_score >= 5000
    assert summary.game_metrics["max_tile"] >= 512
    assert not summary.forfeited
