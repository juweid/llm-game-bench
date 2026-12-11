"""Benchmark metric aggregation, disk loading, and table/Markdown/CSV reporting."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

from pydantic import BaseModel

from llm_game_bench.core.types import RunSummary

_STATUS_PRIORITY: dict[str, int] = {
    "ok": 3,
    "unsupported": 2,
    "error": 1,
}


def run_identity_key(
    summary: RunSummary,
) -> tuple[str, str, str | None, str | None, str | None, str | None, int | None]:
    """Canonical identity for deduplicating / resuming runs in an experiment folder."""
    cfg = summary.agent_config or {}
    obs_mode = cfg.get("observation_mode")
    prompt_variant = cfg.get("prompt_variant")
    reasoning_effort = cfg.get("reasoning_effort")
    return (
        summary.game,
        summary.agent,
        summary.model,
        str(obs_mode) if isinstance(obs_mode, str) and obs_mode else None,
        str(prompt_variant) if isinstance(prompt_variant, str) and prompt_variant else None,
        str(reasoning_effort) if isinstance(reasoning_effort, str) and reasoning_effort else None,
        summary.seed,
    )


def load_run_summaries(
    output_dir: str | Path,
    *,
    game: str | None = None,
    deduplicate: bool = True,
) -> list[RunSummary]:
    """Load all `summary.json` files under `output_dir`.

    When `deduplicate=True`, keeps one entry per `(game, agent, model, mode, prompt, effort, seed)`,
    preferring `"ok"` over `"unsupported"` over `"error"`, and breaking ties by latest timestamp.
    """
    root = Path(output_dir)
    if not root.is_dir():
        return []

    loaded: list[RunSummary] = []
    for summary_path in sorted(root.glob("*/summary.json")):
        try:
            raw = json.loads(summary_path.read_text(encoding="utf-8"))
            summary = RunSummary.model_validate(raw)
        except Exception:
            continue
        if game is not None and summary.game != game:
            continue
        loaded.append(summary)

    if not deduplicate:
        return loaded

    best_by_key: dict[
        tuple[str, str, str | None, str | None, str | None, str | None, int | None],
        RunSummary,
    ] = {}
    for summary in loaded:
        key = run_identity_key(summary)
        prev = best_by_key.get(key)
        if prev is None:
            best_by_key[key] = summary
            continue
        prev_rank = (_STATUS_PRIORITY.get(prev.status, 0), prev.finished_at, prev.run_id)
        cur_rank = (_STATUS_PRIORITY.get(summary.status, 0), summary.finished_at, summary.run_id)
        if cur_rank >= prev_rank:
            best_by_key[key] = summary

    return list(best_by_key.values())


class AgentBenchmarkAggregate(BaseModel):
    agent: str
    model: str | None = None
    observation_mode: str | None = None
    prompt_variant: str | None = None
    reasoning_effort: str | None = None
    runs: int = 0
    error_runs: int = 0
    status: str = "ok"
    error_note: str | None = None
    win_rate: float = 0.0
    forfeit_rate: float = 0.0
    avg_score: float = 0.0
    std_score: float = 0.0
    median_score: float = 0.0
    best_score: int = 0
    avg_turns: float = 0.0
    best_max_tile: int = 0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    invalid_move_rate: float = 0.0
    total_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_cost_usd: float = 0.0
    cost_per_100_turns_usd: float = 0.0
    score_per_dollar: float | None = None


def aggregate_summaries(summaries: list[RunSummary]) -> list[AgentBenchmarkAggregate]:
    grouped: dict[
        tuple[str, str | None, str | None, str | None, str | None],
        list[RunSummary],
    ] = defaultdict(list)
    for s in summaries:
        cfg = s.agent_config or {}
        obs_mode = cfg.get("observation_mode")
        prompt_variant = cfg.get("prompt_variant")
        reasoning_effort = cfg.get("reasoning_effort")
        key = (
            s.agent,
            s.model,
            str(obs_mode) if isinstance(obs_mode, str) and obs_mode else None,
            str(prompt_variant) if isinstance(prompt_variant, str) and prompt_variant else None,
            str(reasoning_effort)
            if isinstance(reasoning_effort, str) and reasoning_effort
            else None,
        )
        grouped[key].append(s)

    results: list[AgentBenchmarkAggregate] = []
    for (agent, model, obs_mode, prompt_variant, reasoning_effort), items in grouped.items():
        ok_items = [s for s in items if s.status == "ok"]
        unsupported_items = [s for s in items if s.status == "unsupported"]
        error_items = [s for s in items if s.status == "error"]

        if ok_items:
            n = len(ok_items)
            scores = [s.final_score for s in ok_items]
            max_tiles = [
                int(s.game_metrics["max_tile"])
                for s in ok_items
                if isinstance(s.game_metrics.get("max_tile"), (int, float))
            ]
            total_turns = sum(s.total_turns for s in ok_items)
            total_invalid = sum(s.invalid_move_attempts for s in ok_items)
            total_attempts = total_turns + total_invalid
            total_in = sum(s.total_input_tokens for s in ok_items)
            total_out = sum(s.total_output_tokens for s in ok_items)
            total_cost = sum(s.total_cost_usd for s in ok_items)
            avg_score = round(mean(scores), 1)
            avg_cost = total_cost / n
            cost_per_100 = (total_cost / total_turns * 100.0) if total_turns > 0 else 0.0
            score_per_dollar = (
                round(sum(scores) / total_cost, 1) if total_cost > 0.0 else None
            )
            group_status = "partial" if error_items else "ok"
            error_note = error_items[-1].error if error_items else None
            results.append(
                AgentBenchmarkAggregate(
                    agent=agent,
                    model=model,
                    observation_mode=obs_mode,
                    prompt_variant=prompt_variant,
                    reasoning_effort=reasoning_effort,
                    runs=n,
                    error_runs=len(error_items),
                    status=group_status,
                    error_note=error_note,
                    win_rate=sum(1 for s in ok_items if s.won) / n,
                    forfeit_rate=sum(1 for s in ok_items if s.forfeited) / n,
                    avg_score=avg_score,
                    std_score=round(stdev(scores), 1) if n >= 2 else 0.0,
                    median_score=round(float(median(scores)), 1),
                    best_score=max(scores),
                    avg_turns=round(mean(s.total_turns for s in ok_items), 1),
                    best_max_tile=max(max_tiles) if max_tiles else 0,
                    avg_latency_ms=round(mean(s.avg_latency_ms for s in ok_items), 2),
                    p95_latency_ms=round(mean(s.p95_latency_ms for s in ok_items), 2),
                    invalid_move_rate=(total_invalid / total_attempts) if total_attempts else 0.0,
                    total_tokens=total_in + total_out,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cost_usd=round(total_cost, 6),
                    avg_cost_usd=round(avg_cost, 6),
                    cost_per_100_turns_usd=round(cost_per_100, 6),
                    score_per_dollar=score_per_dollar,
                )
            )
        elif unsupported_items:
            results.append(
                AgentBenchmarkAggregate(
                    agent=agent,
                    model=model,
                    observation_mode=obs_mode,
                    prompt_variant=prompt_variant,
                    reasoning_effort=reasoning_effort,
                    runs=0,
                    error_runs=0,
                    status="unsupported",
                    error_note=unsupported_items[-1].error,
                )
            )
        else:
            results.append(
                AgentBenchmarkAggregate(
                    agent=agent,
                    model=model,
                    observation_mode=obs_mode,
                    prompt_variant=prompt_variant,
                    reasoning_effort=reasoning_effort,
                    runs=0,
                    error_runs=len(error_items),
                    status="error",
                    error_note=error_items[-1].error if error_items else None,
                )
            )

    results.sort(
        key=lambda r: (
            1 if r.runs > 0 else 0,
            r.avg_score,
            -r.avg_latency_ms,
        ),
        reverse=True,
    )
    return results


def _format_usd(val: float) -> str:
    if val <= 0.0:
        return "$0.0000"
    if val < 0.01:
        return f"${val:.5f}"
    return f"${val:.4f}"


def _agent_display_label(a: AgentBenchmarkAggregate) -> str:
    return f"{a.agent} ({a.model})" if a.model else a.agent


def format_summary_table(aggregates: list[AgentBenchmarkAggregate]) -> str:
    show_mode = any(a.observation_mode is not None for a in aggregates)
    show_effort = any(a.reasoning_effort is not None for a in aggregates)
    show_best_tile = any(a.best_max_tile > 0 for a in aggregates)
    show_cost = any(a.total_cost_usd > 0.0 or a.total_tokens > 0 for a in aggregates)
    show_status = any(a.status != "ok" for a in aggregates)

    headers = [
        "Agent",
        *(["Mode"] if show_mode else []),
        *(["Effort"] if show_effort else []),
        "Runs",
        *(["Status"] if show_status else []),
        "Avg Score",
        "Median",
        "Best",
        *(["Tile"] if show_best_tile else []),
        "Turns",
        "Avg ms",
        "P95 ms",
        *(["$/Game", "$/100t"] if show_cost else []),
        "Inv%",
    ]
    rows: list[list[str]] = []
    for a in aggregates:
        label = _agent_display_label(a)
        if a.runs == 0:
            row = [
                label,
                *([a.observation_mode or "-"] if show_mode else []),
                *([a.reasoning_effort or "-"] if show_effort else []),
                f"0/{a.error_runs}" if a.error_runs else "0",
                *([a.status] if show_status else []),
                "-",
                "-",
                "-",
                *(["-"] if show_best_tile else []),
                "-",
                "-",
                "-",
                *(["-", "-"] if show_cost else []),
                "-",
            ]
        else:
            runs_str = f"{a.runs} ({a.error_runs} err)" if a.error_runs else str(a.runs)
            avg_score_str = (
                f"{a.avg_score:,.1f} ± {a.std_score:,.1f}"
                if a.runs >= 2
                else f"{a.avg_score:,.1f}"
            )
            row = [
                label,
                *([a.observation_mode or "-"] if show_mode else []),
                *([a.reasoning_effort or "-"] if show_effort else []),
                runs_str,
                *([a.status] if show_status else []),
                avg_score_str,
                f"{a.median_score:,.1f}",
                f"{a.best_score:,}",
                *([str(a.best_max_tile)] if show_best_tile else []),
                f"{a.avg_turns:.1f}",
                f"{a.avg_latency_ms:.1f}",
                f"{a.p95_latency_ms:.1f}",
                *(
                    [_format_usd(a.avg_cost_usd), _format_usd(a.cost_per_100_turns_usd)]
                    if show_cost
                    else []
                ),
                f"{a.invalid_move_rate * 100:.1f}%",
            ]
        rows.append(row)

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    lines = [sep, header_line, sep]
    left_cols = {0}
    if show_mode:
        left_cols.add(headers.index("Mode"))
    if show_effort:
        left_cols.add(headers.index("Effort"))
    if show_status:
        left_cols.add(headers.index("Status"))
    for r in rows:
        cells = [
            r[i].ljust(widths[i]) if i in left_cols else r[i].rjust(widths[i])
            for i in range(len(headers))
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(sep)
    return "\n".join(lines)


def format_markdown_report(
    aggregates: list[AgentBenchmarkAggregate],
    *,
    game: str | None = None,
    chart_paths: list[Path] | None = None,
    base_dir: Path | None = None,
) -> str:
    title = f"# Benchmark Report — {game}" if game else "# Benchmark Report"
    show_effort = any(a.reasoning_effort is not None for a in aggregates)
    if show_effort:
        header = "| Agent | Model | Mode | Effort | Prompt | Runs | Status | Avg Score (±Std) | Median | Best | Best Tile | Avg Turns | Avg ms | P95 ms | Avg $/Game | $/100 Turns | Score/$ | Invalid% | Forfeit% |"
        divider = "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    else:
        header = "| Agent | Model | Mode | Prompt | Runs | Status | Avg Score (±Std) | Median | Best | Best Tile | Avg Turns | Avg ms | P95 ms | Avg $/Game | $/100 Turns | Score/$ | Invalid% | Forfeit% |"
        divider = "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [title, "", header, divider]
    notes: list[str] = []
    for a in aggregates:
        effort_cell = f" `{a.reasoning_effort or '-'}` |" if show_effort else ""
        if a.runs == 0:
            lines.append(
                f"| `{a.agent}` | `{a.model or '-'}` | `{a.observation_mode or '-'}` |{effort_cell} "
                f"`{a.prompt_variant or '-'}` | 0 | `{a.status}` | - | - | - | - | - | - | - | - | - | - | - | - |"
            )
        else:
            score_cell = (
                f"{a.avg_score:,.1f} ± {a.std_score:,.1f}"
                if a.runs >= 2
                else f"{a.avg_score:,.1f}"
            )
            spd_cell = f"{a.score_per_dollar:,.0f}" if a.score_per_dollar is not None else "∞ / free"
            lines.append(
                f"| `{a.agent}` | `{a.model or '-'}` | `{a.observation_mode or '-'}` |{effort_cell} "
                f"`{a.prompt_variant or '-'}` | {a.runs} | `{a.status}` | {score_cell} | "
                f"{a.median_score:,.1f} | {a.best_score:,} | {a.best_max_tile or '-'} | "
                f"{a.avg_turns:.1f} | {a.avg_latency_ms:.1f} | {a.p95_latency_ms:.1f} | "
                f"{_format_usd(a.avg_cost_usd)} | {_format_usd(a.cost_per_100_turns_usd)} | "
                f"{spd_cell} | {a.invalid_move_rate * 100:.1f}% | {a.forfeit_rate * 100:.1f}% |"
            )
        if a.error_note:
            clean_note = " ".join(a.error_note.splitlines()).strip()
            if len(clean_note) > 200:
                clean_note = clean_note[:197] + "..."
            notes.append(f"- **`{a.agent}` ({a.observation_mode or '-'})** [{a.status}]: {clean_note}")

    if notes:
        lines.extend(["", "## Notes (Unsupported / Errors)", "", *notes])

    if chart_paths:
        chart_titles = {
            "score_by_mode": "Score by Model & Observation Mode",
            "score_vs_cost": "Score vs. Cost Pareto Frontier",
            "score_vs_latency": "Score vs. Latency Pareto Frontier",
            "modality_heatmap": "Modality Comparison Heatmap",
        }
        lines.extend(["", "## Charts", ""])
        for path in chart_paths:
            rel = path.relative_to(base_dir).as_posix() if base_dir is not None else path.as_posix()
            heading = chart_titles.get(path.stem, path.stem.replace("_", " ").title())
            lines.extend([f"### {heading}", "", f"![{heading}]({rel})", ""])

    lines.append("")
    return "\n".join(lines)


def write_benchmark_reports(
    summaries: list[RunSummary],
    output_dir: str | Path,
    *,
    game: str | None = None,
    include_charts: bool = True,
) -> tuple[Path, Path]:
    """Write `report.md`, `results.csv`, and `charts/*.png`+`.svg` into `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    aggregates = aggregate_summaries(summaries)
    resolved_game = game or (summaries[0].game if summaries else None)

    chart_paths: list[Path] = []
    if include_charts and summaries:
        from llm_game_bench.benchmark.charts import generate_benchmark_charts

        chart_paths = generate_benchmark_charts(summaries, out, game=resolved_game)

    md_path = out / "report.md"
    md_path.write_text(
        format_markdown_report(
            aggregates,
            game=resolved_game,
            chart_paths=chart_paths or None,
            base_dir=out,
        ),
        encoding="utf-8",
    )

    csv_path = out / "results.csv"
    fieldnames = [
        "agent",
        "model",
        "observation_mode",
        "prompt_variant",
        "reasoning_effort",
        "runs",
        "error_runs",
        "status",
        "win_rate",
        "forfeit_rate",
        "avg_score",
        "std_score",
        "median_score",
        "best_score",
        "best_max_tile",
        "avg_turns",
        "avg_latency_ms",
        "p95_latency_ms",
        "invalid_move_rate",
        "total_tokens",
        "total_input_tokens",
        "total_output_tokens",
        "total_cost_usd",
        "avg_cost_usd",
        "cost_per_100_turns_usd",
        "score_per_dollar",
        "error_note",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for agg in aggregates:
            writer.writerow(agg.model_dump())

    return md_path, csv_path
