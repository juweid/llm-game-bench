"""Command-line interface for llm-game-bench (`gui`, `bench`, `list`)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from llm_game_bench.agents.llm.config import (
    SUPPORTED_PROVIDERS,
    load_decision_presets,
    parse_agent_spec,
    resolve_preset_supports_images,
)
from llm_game_bench.agents.llm.context import SUPPORTED_OBSERVATION_MODES
from llm_game_bench.agents.llm.renderers import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    SUPPORTED_IMAGE_DETAILS,
)
from llm_game_bench.benchmark import format_summary_table, run_benchmark_suite
from llm_game_bench.bootstrap import build_default_registry
from llm_game_bench.core.registry import Registry


def _cmd_list(reg: Registry) -> int:
    print("Registered Games:")
    for g in reg.list_games():
        print(f"  - {g.name:22s} {g.display_name} — {g.description}")

    print("\nRegistered Agents:")
    for a in reg.list_agents(include_presets=False):
        compat = ", ".join(a.compatible_games) if a.compatible_games else "all games"
        print(f"  - {a.name:22s} {a.display_name} [{compat}] — {a.description}")

    presets = [a for a in reg.list_agents(include_presets=True) if a.is_preset]
    if presets:
        print("\nDecision Model Presets (built-ins + models.toml + .env):")
        for p in presets:
            print(f"  - {p.name:22s} {p.display_name} — {p.description}")
        print("\nTip: Benchmark any ad-hoc model with `decision:<model>` (default provider)")
        print("     or `decision:<provider>:<model>`, e.g.:")
        print("     llm-game-bench bench --agents decision:bifrost:gemini/gemini-decision-1 decision:openai:gpt-6-luna --seeds 1 --max-turns 10")
    return 0


def _is_decision_agent(spec_name: str, reg: Registry) -> bool:
    try:
        spec = reg.get_agent_spec(spec_name)
    except KeyError:
        return False
    return spec.kind == "decision"


def _cmd_bench(args: argparse.Namespace, reg: Registry) -> int:
    seeds = args.seed_list if args.seed_list else list(range(args.seeds))
    agent_kwargs: dict[str, dict[str, Any]] = {}
    if args.expectimax_depth is not None:
        agent_kwargs["expectimax-2048"] = {"depth": args.expectimax_depth}

    base_decision_opts: dict[str, Any] = {
        "action_space": args.action_space,
        "on_invalid_exhausted": args.invalid_policy,
        "max_retries": args.max_retries,
        "prompt_variant": args.prompt_variant,
        "observation_mode": args.observation_mode,
        "image_detail": args.image_detail,
        "image_size": args.image_size,
    }
    presets = load_decision_presets()
    for raw_spec in args.agents:
        base_name, parsed_kwargs = parse_agent_spec(raw_spec)
        if _is_decision_agent(base_name, reg):
            opts = dict(base_decision_opts)
            if args.provider is not None and base_name == "decision":
                opts["provider_name"] = args.provider
            if base_name == "decision":
                prov = parsed_kwargs.get("provider_name") or args.provider or "bifrost"
                mod = parsed_kwargs.get("model") or ""
                if mod:
                    supports = resolve_preset_supports_images(presets, prov, mod)
                    if supports is not None:
                        opts["supports_images"] = supports
            agent_kwargs[base_name] = opts

    print(
        f"Running benchmark | game={args.game} | agents={args.agents} | "
        f"seeds={seeds} | save_logs={not args.no_logs}"
    )

    def _on_done(summary):
        max_tile = summary.game_metrics.get("max_tile", "-")
        label = f"{summary.agent} ({summary.model})" if summary.model else summary.agent
        tokens = summary.total_input_tokens + summary.total_output_tokens
        tok_part = f" | tok={tokens:,}" if tokens > 0 else ""
        print(
            f"  [{label:30s} | seed={summary.seed}] "
            f"score={summary.final_score:6,} | max_tile={max_tile!s:4s} | "
            f"turns={summary.total_turns:4d} | avg={summary.avg_latency_ms:6.2f}ms{tok_part}"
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
        provider=args.provider,
        model=args.model,
        prompt_variant=args.prompt_variant,
        observation_mode=args.observation_mode,
        image_detail=args.image_detail,
        image_size=args.image_size,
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
    gui_p.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default=None,
        help="Initial decision provider (bifrost, openai, azure, gemini).",
    )
    gui_p.add_argument("--model", default=None, help="Initial model for the Decision Agent.")
    gui_p.add_argument(
        "--prompt-variant",
        default="default",
        help="Initial prompt variant for Decision/LLM agents (e.g. default, minimal, strategy, corner-tl).",
    )
    gui_p.add_argument(
        "--observation-mode",
        choices=list(SUPPORTED_OBSERVATION_MODES),
        default="text",
        help="Initial observation modality for Decision/LLM agents (default: text).",
    )
    gui_p.add_argument(
        "--image-detail",
        choices=list(SUPPORTED_IMAGE_DETAILS),
        default=DEFAULT_IMAGE_DETAIL,
        help="Image detail/resolution level for vision modes (default: low).",
    )
    gui_p.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Square PNG size in pixels for vision modes (default: {DEFAULT_IMAGE_SIZE}).",
    )
    gui_p.add_argument("--seed", type=int, default=42, help="Initial RNG seed (default: 42).")
    gui_p.add_argument("--output-dir", default="runs", help="Directory for JSONL logs.")

    bench_p = sub.add_parser("bench", help="Run headless multi-seed benchmarks.")
    bench_p.add_argument("--game", default="2048", help="Game name (default: 2048).")
    bench_p.add_argument(
        "--agents",
        nargs="+",
        default=["random", "heuristic-2048", "expectimax-2048"],
        help=(
            "Agent names, presets (e.g. decision-gemini), or parameterized specs "
            "(e.g. decision:azure/gpt-6-luna or decision:openai:gpt-6-luna)."
        ),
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
    bench_p.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default=None,
        help="Default provider for unprefixed `decision:<model>` specs.",
    )
    bench_p.add_argument(
        "--action-space",
        choices=["legal", "all"],
        default="legal",
        help="Candidate actions sent to Decision Agents: 'legal' (default) or 'all'.",
    )
    bench_p.add_argument(
        "--invalid-policy",
        choices=["forfeit", "random_fallback", "prob_fallback"],
        default="forfeit",
        help="Fallback behavior when a Decision Agent exhausts retries on illegal moves.",
    )
    bench_p.add_argument(
        "--prompt-variant",
        default="default",
        help="Prompt variant for Decision/LLM agents (e.g. default, minimal, strategy, corner-tl).",
    )
    bench_p.add_argument(
        "--observation-mode",
        choices=list(SUPPORTED_OBSERVATION_MODES),
        default="text",
        help="Observation modality for Decision/LLM agents: text, json, or image (default: text).",
    )
    bench_p.add_argument(
        "--image-detail",
        choices=list(SUPPORTED_IMAGE_DETAILS),
        default=DEFAULT_IMAGE_DETAIL,
        help="Image detail/resolution level for vision modes (default: low).",
    )
    bench_p.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Square PNG size in pixels for vision modes (default: {DEFAULT_IMAGE_SIZE}).",
    )
    bench_p.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max corrective retries on illegal/refused decision answers (default: 3).",
    )
    bench_p.add_argument("--output-dir", default="runs", help="Directory for JSONL logs.")
    bench_p.add_argument("--no-logs", action="store_true", help="Disable writing runs/ JSONL files.")

    sub.add_parser("list", help="List all registered games, agents, and decision presets.")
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
