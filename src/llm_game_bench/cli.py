"""Command-line interface for llm-game-bench (`gui`, `bench`, `list`)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from llm_game_bench.benchmark import format_summary_table, run_benchmark_suite
from llm_game_bench.bootstrap import build_default_registry
from llm_game_bench.core.registry import Registry


def _cmd_list(reg: Registry) -> int:
    print("Registered Games:")
    for g in reg.list_games():
        print(f"  - {g.name:18s} {g.display_name} — {g.description}")
    print("\nRegistered Agents:")
    for a in reg.list_agents():
        compat = ", ".join(a.compatible_games) if a.compatible_games else "all games"
        print(f"  - {a.name:18s} {a.display_name} [{compat}] — {a.description}")
    return 0


def _cmd_bench(args: argparse.Namespace, reg: Registry) -> int:
    seeds = args.seed_list if args.seed_list else list(range(args.seeds))
    agent_kwargs: dict[str, dict[str, Any]] = {}
    if args.expectimax_depth is not None:
        agent_kwargs["expectimax-2048"] = {"depth": args.expectimax_depth}

    print(
        f"Running benchmark | game={args.game} | agents={args.agents} | "
        f"seeds={seeds} | save_logs={not args.no_logs}"
    )

    def _on_done(summary):
        max_tile = summary.game_metrics.get("max_tile", "-")
        print(
            f"  [{summary.agent:16s} | seed={summary.seed}] "
            f"score={summary.final_score:6,} | max_tile={max_tile!s:4s} | "
            f"turns={summary.total_turns:4d} | avg={summary.avg_latency_ms:6.2f}ms"
        )

    _, aggregates = run_benchmark_suite(
        game_name=args.game,
        agent_names=args.agents,
        seeds=seeds,
        output_dir=args.output_dir,
        save_logs=not args.no_logs,
        max_turns=args.max_turns,
        agent_kwargs=agent_kwargs,
        on_run_complete=_on_done,
        registry=reg,
    )
    print("\nSummary:")
    print(format_summary_table(aggregates))
    return 0


def _cmd_gui(args: argparse.Namespace, reg: Registry) -> int:
    from llm_game_bench.gui.app import launch_gui

    return launch_gui(
        game_name=args.game,
        agent_name=args.agent,
        seed=args.seed,
        runs_dir=args.output_dir,
        registry=reg,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-game-bench",
        description="Multi-game benchmark workbench for classical solvers and LLM agents.",
    )
    sub = parser.add_subparsers(dest="command")

    gui_p = sub.add_parser("gui", help="Launch the PySide6 desktop workbench (default).")
    gui_p.add_argument("--game", default="2048", help="Initial game name (default: 2048).")
    gui_p.add_argument("--agent", default="human", help="Initial agent name (default: human).")
    gui_p.add_argument("--seed", type=int, default=42, help="Initial RNG seed (default: 42).")
    gui_p.add_argument("--output-dir", default="runs", help="Directory for JSONL logs.")

    bench_p = sub.add_parser("bench", help="Run headless multi-seed benchmarks.")
    bench_p.add_argument("--game", default="2048", help="Game name (default: 2048).")
    bench_p.add_argument(
        "--agents",
        nargs="+",
        default=["random", "heuristic-2048", "expectimax-2048"],
        help="Agent names to benchmark.",
    )
    bench_p.add_argument("--seeds", type=int, default=3, help="Number of seeds 0..N-1 (default: 3).")
    bench_p.add_argument("--seed-list", type=int, nargs="+", default=None, help="Explicit seed list.")
    bench_p.add_argument("--max-turns", type=int, default=None, help="Optional max turn cap.")
    bench_p.add_argument(
        "--expectimax-depth",
        type=int,
        default=None,
        help="Optional fixed depth for expectimax-2048 (default: adaptive 3-4).",
    )
    bench_p.add_argument("--output-dir", default="runs", help="Directory for JSONL logs.")
    bench_p.add_argument("--no-logs", action="store_true", help="Disable writing runs/ JSONL files.")

    sub.add_parser("list", help="List all registered games and agents.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        # Default to launching the GUI when called with no arguments
        args = parser.parse_args(["gui"])

    reg = build_default_registry()
    if args.command == "list":
        return _cmd_list(reg)
    if args.command == "bench":
        return _cmd_bench(args, reg)
    if args.command == "gui":
        return _cmd_gui(args, reg)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
