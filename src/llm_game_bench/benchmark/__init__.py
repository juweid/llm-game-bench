"""Headless benchmarking, JSONL logging, metric aggregation, and report export."""

from llm_game_bench.benchmark.charts import generate_benchmark_charts
from llm_game_bench.benchmark.logger import JSONLRunLogger
from llm_game_bench.benchmark.metrics import (
    AgentBenchmarkAggregate,
    aggregate_summaries,
    format_markdown_report,
    format_summary_table,
    load_run_summaries,
    run_identity_key,
    write_benchmark_reports,
)
from llm_game_bench.benchmark.replay import export_run_gif
from llm_game_bench.benchmark.suite import run_benchmark_suite

__all__ = [
    "AgentBenchmarkAggregate",
    "JSONLRunLogger",
    "aggregate_summaries",
    "export_run_gif",
    "format_markdown_report",
    "format_summary_table",
    "generate_benchmark_charts",
    "load_run_summaries",
    "run_benchmark_suite",
    "run_identity_key",
    "write_benchmark_reports",
]
