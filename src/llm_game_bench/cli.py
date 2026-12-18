"""Command-line interface for llm-game-bench (`gui`, `bench`, `report`, `list`)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from llm_game_bench.agents.llm.config import (
    load_decision_presets,
    load_llm_presets,
    load_providers,
    parse_agent_spec,
    resolve_decision_preset,
    resolve_llm_preset,
    resolve_preset_supports_images,
)
from llm_game_bench.agents.llm.context import SUPPORTED_OBSERVATION_MODES
from llm_game_bench.agents.llm.providers import SUPPORTED_REASONING_EFFORTS
from llm_game_bench.agents.llm.renderers import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    SUPPORTED_IMAGE_DETAILS,
)
from llm_game_bench.benchmark import (
    aggregate_summaries,
    export_run_gif,
    format_summary_table,
    load_run_summaries,
    run_benchmark_suite,
    write_benchmark_reports,
)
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

    providers = load_providers()
    if providers:
        print("\nConfigured Providers (models.toml `[providers.*]`):")
        for prov in providers:
            apis = [a for a in (prov.decision_api, prov.llm_api) if a]
            api_str = ", ".join(apis) if apis else "none"
            print(f"  - {prov.name:22s} {prov.display_name} [{api_str}]")

    decision_presets = [
        a for a in reg.list_agents(include_presets=True) if a.is_preset and a.kind == "decision"
    ]
    if decision_presets:
        print("\nDecision Model Presets (models.toml + .env):")
        for p in decision_presets:
            print(f"  - {p.name:22s} {p.display_name} — {p.description}")

    llm_presets = [
        a for a in reg.list_agents(include_presets=True) if a.is_preset and a.kind == "llm"
    ]
    if llm_presets:
        print("\nReasoning / Generative LLM Presets (models.toml + .env):")
        for p in llm_presets:
            print(f"  - {p.name:22s} {p.display_name} — {p.description}")

    print("\nTip: Benchmark ad-hoc models with `<agent>:<provider>:<model>`, e.g.:")
    print("     llm-game-bench bench --agents decision:bifrost:gemini/gemini-decision-1 llm:bifrost:openai/gpt-5.4-mini --seeds 1")
    return 0


def _agent_kind(spec_name: str, reg: Registry) -> str:
    try:
        spec = reg.get_agent_spec(spec_name)
    except KeyError:
        return ""
    return spec.kind


def _expand_agent_specs(raw_agents: list[str], reg: Registry) -> list[str]:
    expanded: list[str] = []
    for item in raw_agents:
        if item == "all-decision":
            expanded.extend(
                spec.name
                for spec in reg.list_agents(include_presets=True)
                if spec.is_preset and spec.kind == "decision"
            )
        elif item == "all-llm":
            expanded.extend(
                spec.name
                for spec in reg.list_agents(include_presets=True)
                if spec.is_preset and spec.kind == "llm"
            )
        else:
            expanded.append(item)
    return list(dict.fromkeys(expanded))


def _cmd_bench(args: argparse.Namespace, reg: Registry) -> int:
    seeds = args.seed_list if args.seed_list else list(range(args.seeds))
    resolved_agents = _expand_agent_specs(args.agents, reg)
    if not resolved_agents:
        print("No agents matched the requested --agents selection.", file=sys.stderr)
        return 1

    obs_modes = (
        list(dict.fromkeys(args.observation_modes))
        if args.observation_modes
        else [args.observation_mode]
    )
    efforts = (
        list(dict.fromkeys(args.reasoning_efforts))
        if args.reasoning_efforts
        else ([args.reasoning_effort] if args.reasoning_effort != "default" else None)
    )

    agent_kwargs: dict[str, dict[str, Any]] = {}
    if args.expectimax_depth is not None:
        agent_kwargs["expectimax-2048"] = {"depth": args.expectimax_depth}

    base_shared_opts: dict[str, Any] = {
        "action_space": args.action_space,
        "max_retries": args.max_retries,
        "api_max_retries": args.api_max_retries,
        "prompt_variant": args.prompt_variant,
        "observation_mode": obs_modes[0],
        "image_detail": args.image_detail,
        "image_size": args.image_size,
    }
    decision_presets = load_decision_presets()
    llm_presets = load_llm_presets()
    for raw_spec in resolved_agents:
        base_name, parsed_kwargs = parse_agent_spec(raw_spec)
        kind = _agent_kind(base_name, reg)
        if kind == "decision":
            opts = dict(base_shared_opts)
            opts["on_invalid_exhausted"] = args.invalid_policy
            if args.provider is not None and base_name == "decision":
                opts["provider_name"] = args.provider
            if base_name == "decision":
                prov = parsed_kwargs.get("provider_name") or args.provider or "bifrost"
                mod = parsed_kwargs.get("model") or ""
                if mod:
                    preset = resolve_decision_preset(decision_presets, prov, mod)
                    if preset is not None:
                        if preset.supports_images is not None:
                            opts["supports_images"] = preset.supports_images
                        if preset.input_cost_per_1m is not None:
                            opts["input_cost_per_1m"] = preset.input_cost_per_1m
                        if preset.output_cost_per_1m is not None:
                            opts["output_cost_per_1m"] = preset.output_cost_per_1m
                    else:
                        supports = resolve_preset_supports_images(decision_presets, prov, mod)
                        if supports is not None:
                            opts["supports_images"] = supports
            agent_kwargs[raw_spec] = opts
        elif kind == "llm":
            opts = dict(base_shared_opts)
            opts["on_invalid_exhausted"] = (
                "random_fallback" if args.invalid_policy == "random_fallback" else "forfeit"
            )
            if args.reasoning_effort != "default":
                opts["reasoning_effort"] = args.reasoning_effort
            if args.max_output_tokens is not None:
                opts["max_output_tokens"] = args.max_output_tokens
            if args.provider is not None and base_name == "llm":
                opts["provider_name"] = args.provider
            if base_name == "llm":
                prov = parsed_kwargs.get("provider_name") or args.provider or "bifrost"
                mod = parsed_kwargs.get("model") or ""
                preset = resolve_llm_preset(llm_presets, prov, mod) if mod else None
                if preset is not None:
                    if preset.supports_images is not None:
                        opts["supports_images"] = preset.supports_images
                    if preset.supports_reasoning is not None:
                        opts["supports_reasoning"] = preset.supports_reasoning
                    if preset.reasoning_efforts:
                        opts["allowed_reasoning_efforts"] = preset.reasoning_efforts
                    opts["structured_output"] = preset.supports_structured_output
                    if preset.input_cost_per_1m is not None:
                        opts["input_cost_per_1m"] = preset.input_cost_per_1m
                    if preset.output_cost_per_1m is not None:
                        opts["output_cost_per_1m"] = preset.output_cost_per_1m
            agent_kwargs[raw_spec] = opts

    effort_banner = f" | efforts={efforts}" if efforts else ""
    print(
        f"Running benchmark | game={args.game} | agents={resolved_agents} | "
        f"modes={obs_modes}{effort_banner} | seeds={seeds} | workers={args.workers} | "
        f"resume={args.resume} | save_logs={not args.no_logs}",
        flush=True,
    )

    def _on_done(summary):
        label = f"{summary.agent} ({summary.model})" if summary.model else summary.agent
        mode = summary.agent_config.get("observation_mode")
        effort = summary.agent_config.get("reasoning_effort")
        mode_part = f" | {mode}" if isinstance(mode, str) and mode else ""
        if isinstance(effort, str) and effort and effort != "default":
            mode_part += f"/{effort}"
        if summary.status != "ok":
            seed_part = f"seed={summary.seed}" if summary.seed is not None else "all seeds"
            err = " ".join((summary.error or "").splitlines())[:120]
            print(
                f"  [{label:30s}{mode_part} | {seed_part}] {summary.status.upper()}: {err}",
                flush=True,
            )
            return

        tokens = summary.total_input_tokens + summary.total_output_tokens
        rtok = summary.total_reasoning_tokens
        tok_part = f" | tok={tokens:,}" if tokens > 0 else ""
        if rtok > 0:
            tok_part += f" (rtok={rtok:,})"
        cost_part = f" | ${summary.total_cost_usd:.5f}" if summary.total_cost_usd > 0 else ""
        metric_part = ""
        if "max_tile" in summary.game_metrics:
            metric_part = f" | max_tile={summary.game_metrics['max_tile']!s:4s}"
        elif summary.game_metrics:
            first_key, first_val = next(iter(summary.game_metrics.items()))
            metric_part = f" | {first_key}={first_val}"
        print(
            f"  [{label:30s}{mode_part} | seed={summary.seed}] "
            f"score={summary.final_score:6,}{metric_part} | "
            f"turns={summary.total_turns:4d} | avg={summary.avg_latency_ms:6.1f}ms{tok_part}{cost_part}",
            flush=True,
        )

    def _on_skip(summary):
        label = f"{summary.agent} ({summary.model})" if summary.model else summary.agent
        mode = summary.agent_config.get("observation_mode")
        effort = summary.agent_config.get("reasoning_effort")
        mode_part = f" | {mode}" if isinstance(mode, str) and mode else ""
        if isinstance(effort, str) and effort and effort != "default":
            mode_part += f"/{effort}"
        seed_part = f"seed={summary.seed}" if summary.seed is not None else "all seeds"
        print(
            f"  [{label:30s}{mode_part} | {seed_part}] SKIPPED (resumed {summary.status})",
            flush=True,
        )

    _, aggregates = run_benchmark_suite(
        game_name=args.game,
        agent_names=resolved_agents,
        seeds=seeds,
        output_dir=args.output_dir,
        save_logs=not args.no_logs,
        max_turns=args.max_turns,
        agent_kwargs=agent_kwargs,
        observation_modes=obs_modes,
        reasoning_efforts=efforts,
        workers=args.workers,
        resume=args.resume,
        continue_on_error=not args.fail_fast,
        use_process_pool_for_classical=True,
        on_run_complete=_on_done,
        on_run_skipped=_on_skip,
        registry=reg,
    )
    print("\nSummary (this run):")
    print(format_summary_table(aggregates))

    if not args.no_logs:
        all_summaries = load_run_summaries(args.output_dir, game=args.game, deduplicate=True)
        if all_summaries:
            md_path, csv_path = write_benchmark_reports(
                all_summaries,
                args.output_dir,
                game=args.game,
            )
            print(
                f"\nUpdated combined reports in {args.output_dir}: "
                f"{md_path.name}, {csv_path.name}, charts/*.png"
            )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    summaries = load_run_summaries(args.input_dir, game=args.game, deduplicate=True)
    if not summaries:
        print(f"No summary.json files found in {args.input_dir}.", file=sys.stderr)
        return 1
    aggregates = aggregate_summaries(summaries)
    print(format_summary_table(aggregates))
    if not args.no_write:
        md_path, csv_path = write_benchmark_reports(
            summaries,
            args.input_dir,
            game=args.game,
        )
        print(f"\nWrote {md_path}, {csv_path}, and charts/*.png")
    return 0


def _cmd_gif(args: argparse.Namespace, reg: Registry) -> int:
    out_path = export_run_gif(
        args.run_dir,
        output_path=args.out,
        fps=args.fps,
        size=args.size,
        registry=reg,
    )
    print(f"Wrote animated replay GIF: {out_path}")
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
        reasoning_effort=None if args.reasoning_effort == "default" else args.reasoning_effort,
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
        default=None,
        help="Initial provider name (built-in or configured under `[providers.*]` in models.toml).",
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
    gui_p.add_argument(
        "--reasoning-effort",
        choices=["default", *SUPPORTED_REASONING_EFFORTS],
        default="default",
        help="Initial reasoning effort for LLM Agent (default: model default).",
    )
    gui_p.add_argument("--seed", type=int, default=42, help="Initial RNG seed (default: 42).")
    gui_p.add_argument(
        "--output-dir", default="runs/gui", help="Directory for JSONL logs (default: runs/gui)."
    )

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
        default=None,
        help="Default provider for unprefixed `decision:<model>` or `llm:<model>` specs.",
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
        help="Single observation modality for Decision/LLM agents: text, json, or image (default: text).",
    )
    bench_p.add_argument(
        "--observation-modes",
        nargs="+",
        choices=list(SUPPORTED_OBSERVATION_MODES),
        default=None,
        help="Sweep multiple observation modalities (e.g. --observation-modes text json image).",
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
        "--reasoning-effort",
        choices=["default", *SUPPORTED_REASONING_EFFORTS],
        default="default",
        help="Reasoning effort for `/v1/responses` LLM agents (default: model default).",
    )
    bench_p.add_argument(
        "--reasoning-efforts",
        nargs="+",
        choices=["default", *SUPPORTED_REASONING_EFFORTS],
        default=None,
        help="Sweep multiple reasoning efforts for `/v1/responses` LLM agents (e.g. --reasoning-efforts minimal low).",
    )
    bench_p.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Optional max output tokens cap for `/v1/responses` LLM agents.",
    )
    bench_p.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max corrective retries on illegal/refused decision answers (default: 3).",
    )
    bench_p.add_argument(
        "--api-max-retries",
        type=int,
        default=5,
        help="Max exponential-backoff retries on transient API errors / HTTP 429 rate limits (default: 5).",
    )
    bench_p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel seed/job worker threads (default: 1).",
    )
    bench_p.add_argument(
        "--resume",
        action="store_true",
        help="Skip (agent, mode, seed) runs already completed in --output-dir; retry prior errors.",
    )
    bench_p.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort the benchmark immediately on the first error instead of recording and continuing.",
    )
    bench_p.add_argument("--output-dir", default="runs", help="Directory for JSONL logs.")
    bench_p.add_argument("--no-logs", action="store_true", help="Disable writing runs/ JSONL files.")

    report_p = sub.add_parser(
        "report",
        help="Aggregate all saved summary.json runs in a directory into a table, report.md, and results.csv.",
    )
    report_p.add_argument("input_dir", help="Experiment runs directory containing */summary.json.")
    report_p.add_argument("--game", default=None, help="Optional game filter (e.g. 2048).")
    report_p.add_argument(
        "--no-write",
        action="store_true",
        help="Print table to stdout without writing report.md / results.csv.",
    )

    gif_p = sub.add_parser(
        "gif",
        help="Export a logged run directory (summary.json + events.jsonl) as an animated replay GIF.",
    )
    gif_p.add_argument("run_dir", help="Run directory containing summary.json and events.jsonl.")
    gif_p.add_argument("--out", default=None, help="Output .gif path (default: <run_dir>/replay.gif).")
    gif_p.add_argument("--fps", type=float, default=10.0, help="Playback frames per second (default: 10).")
    gif_p.add_argument("--size", type=int, default=384, help="Square board render size in px (default: 384).")

    sub.add_parser("list", help="List all registered games, agents, and decision presets.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        # Default to launching the GUI when called with no arguments
        args = parser.parse_args(["gui"])

    if args.command == "report":
        return _cmd_report(args)

    reg = build_default_registry()
    if args.command == "list":
        return _cmd_list(reg)
    if args.command == "gif":
        return _cmd_gif(args, reg)
    if args.command == "bench":
        return _cmd_bench(args, reg)
    if args.command == "gui":
        return _cmd_gui(args, reg)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
