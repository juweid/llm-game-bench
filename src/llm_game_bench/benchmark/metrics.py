"""Benchmark metric aggregation and tabular formatting."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from pydantic import BaseModel

from llm_game_bench.core.types import RunSummary


class AgentBenchmarkAggregate(BaseModel):
    agent: str
    model: str | None = None
    runs: int
    win_rate: float
    avg_score: float
    best_score: int
    avg_turns: float
    best_max_tile: int = 0
    avg_latency_ms: float
    invalid_move_rate: float
    total_tokens: int


def aggregate_summaries(summaries: list[RunSummary]) -> list[AgentBenchmarkAggregate]:
    grouped: dict[tuple[str, str | None], list[RunSummary]] = defaultdict(list)
    for s in summaries:
        grouped[(s.agent, s.model)].append(s)

    results: list[AgentBenchmarkAggregate] = []
    for (agent, model), items in grouped.items():
        n = len(items)
        max_tiles = [
            int(s.game_metrics["max_tile"])
            for s in items
            if isinstance(s.game_metrics.get("max_tile"), (int, float))
        ]
        total_turns = sum(s.total_turns for s in items)
        total_invalid = sum(s.invalid_move_attempts for s in items)
        total_attempts = total_turns + total_invalid
        results.append(
            AgentBenchmarkAggregate(
                agent=agent,
                model=model,
                runs=n,
                win_rate=sum(1 for s in items if s.won) / n,
                avg_score=round(mean(s.final_score for s in items), 1),
                best_score=max(s.final_score for s in items),
                avg_turns=round(mean(s.total_turns for s in items), 1),
                best_max_tile=max(max_tiles) if max_tiles else 0,
                avg_latency_ms=round(mean(s.avg_latency_ms for s in items), 2),
                invalid_move_rate=(total_invalid / total_attempts) if total_attempts else 0.0,
                total_tokens=sum(s.total_input_tokens + s.total_output_tokens for s in items),
            )
        )
    results.sort(key=lambda r: r.avg_score, reverse=True)
    return results


def format_summary_table(aggregates: list[AgentBenchmarkAggregate]) -> str:
    show_best_tile = any(a.best_max_tile > 0 for a in aggregates)
    headers = [
        "Agent",
        "Runs",
        "Win%",
        "Avg Score",
        "Best Score",
        *(["Best Tile"] if show_best_tile else []),
        "Avg Turns",
        "Avg ms",
        "Invalid%",
        "Tokens",
    ]
    rows: list[list[str]] = []
    for a in aggregates:
        label = f"{a.agent} ({a.model})" if a.model else a.agent
        rows.append(
            [
                label,
                str(a.runs),
                f"{a.win_rate * 100:.0f}%",
                f"{a.avg_score:,.1f}",
                f"{a.best_score:,}",
                *([str(a.best_max_tile)] if show_best_tile else []),
                f"{a.avg_turns:.1f}",
                f"{a.avg_latency_ms:.2f}",
                f"{a.invalid_move_rate * 100:.1f}%",
                f"{a.total_tokens:,}",
            ]
        )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    lines = [sep, header_line, sep]
    for r in rows:
        cells = [
            r[i].ljust(widths[i]) if i == 0 else r[i].rjust(widths[i])
            for i in range(len(headers))
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(sep)
    return "\n".join(lines)
