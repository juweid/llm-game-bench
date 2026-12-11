"""Tests for JSONL run logging, benchmark suite upgrades, retries, cost tracking, and reporting."""

from __future__ import annotations

import csv
import json
from functools import partial
from pathlib import Path

import pytest

from llm_game_bench.agents import Heuristic2048Agent, RandomAgent
from llm_game_bench.agents.llm import DecisionAgent
from llm_game_bench.agents.llm.config import load_decision_presets
from llm_game_bench.agents.llm.providers.base import (
    ChoiceAnswer,
    DecisionRequest,
    DecisionResult,
    ImagePart,
)
from llm_game_bench.agents.llm.retry import (
    call_with_retry,
    estimate_cost_usd,
    is_transient_api_error,
    is_unsupported_image_error,
)
from llm_game_bench.benchmark import (
    JSONLRunLogger,
    aggregate_summaries,
    format_markdown_report,
    format_summary_table,
    load_run_summaries,
    run_benchmark_suite,
    write_benchmark_reports,
)
from llm_game_bench.bootstrap import (
    build_default_prompt_registry,
    build_default_registry,
    build_default_renderer_registry,
)
from llm_game_bench.cli import main as cli_main
from llm_game_bench.core.registry import AgentSpec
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


class _FakeHttpError(RuntimeError):
    def __init__(self, message: str, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        if retry_after is not None:
            self.response = type("Resp", (), {"status_code": status_code, "headers": {"Retry-After": retry_after}})()


def test_retry_backoff_on_429_and_fast_fail_on_400():
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise _FakeHttpError("HTTP 429 Too Many Requests", status_code=429, retry_after="3")
        return "ok"

    result = call_with_retry(flaky, max_retries=4, base_delay_s=1.0, sleep_fn=sleeps.append)
    assert result == "ok"
    assert attempts["count"] == 3
    assert sleeps == [3.0, 3.0]

    # Non-retryable 400 fails immediately with zero sleep
    bad_sleeps: list[float] = []
    bad_attempts = {"count": 0}

    def bad_request() -> str:
        bad_attempts["count"] += 1
        raise _FakeHttpError("HTTP 400 Bad Request: image not supported", status_code=400)

    with pytest.raises(_FakeHttpError):
        call_with_retry(bad_request, max_retries=4, base_delay_s=1.0, sleep_fn=bad_sleeps.append)
    assert bad_attempts["count"] == 1
    assert bad_sleeps == []
    assert is_transient_api_error(_FakeHttpError("rate limit", status_code=429)) is True
    assert is_transient_api_error(_FakeHttpError("bad image", status_code=400)) is False
    assert is_unsupported_image_error(_FakeHttpError("HTTP 400 image not supported", status_code=400)) is True


def test_pricing_config_and_cost_tracking_in_decision_agent(tmp_path: Path):
    toml_file = tmp_path / "models.toml"
    toml_file.write_text(
        """
[providers.bifrost]
display_name = "Bifrost"
decision_api = "openai-decisions"

[decision.cheap-model]
provider = "bifrost"
model = "openrouter/respan/span-02"
supports_images = true
input_cost_per_1m = 0.01
output_cost_per_1m = 0.0
""",
        encoding="utf-8",
    )
    presets = load_decision_presets(models_file=toml_file)
    preset = next(p for p in presets if p.alias == "cheap-model")
    assert preset.input_cost_per_1m == pytest.approx(0.01)
    assert preset.output_cost_per_1m == pytest.approx(0.0)

    assert estimate_cost_usd(input_tokens=1_000_000, output_tokens=0, input_cost_per_1m=0.01) == pytest.approx(0.01)
    assert estimate_cost_usd(
        input_tokens=1_000_000, output_tokens=0, input_cost_per_1m=0.01, reported_cost=0.0123
    ) == pytest.approx(0.0123)

    class _DummyProvider:
        def __init__(self) -> None:
            self.calls = 0

        def decide(self, request: DecisionRequest) -> DecisionResult:
            self.calls += 1
            first_choice = request.questions[0].choices[0].value  # type: ignore[union-attr]
            return DecisionResult(
                answers={
                    request.questions[0].name: ChoiceAnswer(
                        name=request.questions[0].name,
                        choice=first_choice,
                        confidence=0.9,
                        probabilities={first_choice: 0.9},
                    )
                },
                model=request.model,
                input_tokens=1000,
                output_tokens=0,
                latency_ms=12.5,
            )

    agent = DecisionAgent(
        model="openrouter/respan/span-02",
        provider=_DummyProvider(),
        input_cost_per_1m=0.01,
        output_cost_per_1m=0.0,
    )
    summary = MatchRunner(max_turns=5).run(Game2048(), agent, seed=0)
    assert summary.total_input_tokens == 5000
    assert summary.total_cost_usd == pytest.approx(0.00005)


def test_multimode_suite_crashproof_image_resume_parallel_and_reports(tmp_path: Path):
    reg = build_default_registry()

    class _ModeAwareProvider:
        def __init__(self, *, reject_images: bool = False, fail_once_seed: set[int] | None = None) -> None:
            self.reject_images = reject_images
            self.fail_once_seed = fail_once_seed if fail_once_seed is not None else set()
            self.image_calls = 0

        def decide(self, request: DecisionRequest) -> DecisionResult:
            has_image = isinstance(request.input, list) and any(
                isinstance(p, ImagePart) for p in request.input
            )
            if has_image:
                self.image_calls += 1
                if self.reject_images:
                    raise RuntimeError(
                        "Model rejected the multimodal image request (HTTP 400: images not supported)."
                    )
            if self.fail_once_seed:
                self.fail_once_seed.pop()
                raise RuntimeError("Transient backend failure")

            first_choice = request.questions[0].choices[0].value  # type: ignore[union-attr]
            return DecisionResult(
                answers={
                    request.questions[0].name: ChoiceAnswer(
                        name=request.questions[0].name,
                        choice=first_choice,
                        confidence=0.8,
                        probabilities={first_choice: 0.8},
                    )
                },
                model=request.model,
                input_tokens=500,
                output_tokens=0,
                latency_ms=20.0,
            )

    text_only_provider = _ModeAwareProvider()
    runtime_reject_provider = _ModeAwareProvider(reject_images=True)
    flaky_seeds = {0}
    flaky_provider = _ModeAwareProvider(fail_once_seed=flaky_seeds)

    prompts = build_default_prompt_registry()
    renderers = build_default_renderer_registry()

    reg.register_agent(
        AgentSpec(
            name="mock-text-only",
            display_name="Mock Text Only",
            factory=partial(
                DecisionAgent,
                provider_name="bifrost",
                model="mock/text-only",
                provider=text_only_provider,
                prompt_registry=prompts,
                renderer_registry=renderers,
                supports_images=False,
                input_cost_per_1m=0.10,
                output_cost_per_1m=0.0,
                api_max_retries=0,
                agent_name="mock-text-only",
            ),
            kind="decision",
            is_preset=True,
        )
    )
    reg.register_agent(
        AgentSpec(
            name="mock-runtime-reject",
            display_name="Mock Runtime Image Reject",
            factory=partial(
                DecisionAgent,
                provider_name="bifrost",
                model="mock/runtime-reject",
                provider=runtime_reject_provider,
                prompt_registry=prompts,
                renderer_registry=renderers,
                supports_images=True,
                input_cost_per_1m=0.02,
                output_cost_per_1m=0.0,
                api_max_retries=0,
                agent_name="mock-runtime-reject",
            ),
            kind="decision",
            is_preset=True,
        )
    )
    reg.register_agent(
        AgentSpec(
            name="mock-flaky",
            display_name="Mock Flaky",
            factory=partial(
                DecisionAgent,
                provider_name="bifrost",
                model="mock/flaky",
                provider=flaky_provider,
                prompt_registry=prompts,
                renderer_registry=renderers,
                supports_images=True,
                input_cost_per_1m=0.01,
                output_cost_per_1m=0.0,
                api_max_retries=0,
                agent_name="mock-flaky",
            ),
            kind="decision",
            is_preset=True,
        )
    )

    out_dir = tmp_path / "exp_2048"
    summaries, aggregates = run_benchmark_suite(
        game_name="2048",
        agent_names=["random", "mock-text-only", "mock-runtime-reject", "mock-flaky"],
        seeds=[0, 1],
        output_dir=out_dir,
        save_logs=True,
        max_turns=8,
        agent_kwargs={
            "mock-text-only": {"prompt_variant": "minimal"},
            "mock-runtime-reject": {"prompt_variant": "minimal"},
            "mock-flaky": {"prompt_variant": "minimal"},
        },
        observation_modes=["text", "json", "image"],
        workers=3,
        resume=False,
        registry=reg,
    )

    # Random only runs once per seed (2 runs, not 6)
    random_runs = [s for s in summaries if s.agent == "random"]
    assert len(random_runs) == 2

    # mock-text-only: text (2 ok), json (2 ok), image (1 unsupported, 0 image API calls)
    assert text_only_provider.image_calls == 0
    text_only_aggs = {a.observation_mode: a for a in aggregates if a.agent == "mock-text-only"}
    assert text_only_aggs["text"].runs == 2
    assert text_only_aggs["json"].runs == 2
    assert text_only_aggs["image"].status == "unsupported"
    assert text_only_aggs["image"].runs == 0

    # mock-runtime-reject: image rejected at runtime -> marked unsupported without crashing
    reject_aggs = {a.observation_mode: a for a in aggregates if a.agent == "mock-runtime-reject"}
    assert reject_aggs["text"].runs == 2
    assert reject_aggs["image"].status == "unsupported"

    # mock-flaky had 1 error run; resuming should skip all completed runs and fix the 1 error
    skipped: list[str] = []
    executed: list[str] = []
    resumed_summaries, resumed_aggs = run_benchmark_suite(
        game_name="2048",
        agent_names=["mock-text-only", "mock-flaky"],
        seeds=[0, 1],
        output_dir=out_dir,
        save_logs=True,
        max_turns=8,
        agent_kwargs={
            "mock-text-only": {"prompt_variant": "minimal"},
            "mock-flaky": {"prompt_variant": "minimal"},
        },
        observation_modes=["text", "json", "image"],
        workers=2,
        resume=True,
        on_run_complete=lambda s: executed.append(f"{s.agent}:{s.seed}"),
        on_run_skipped=lambda s: skipped.append(f"{s.agent}:{s.seed}"),
        registry=reg,
    )
    assert len(executed) == 1  # only the 1 previously failed mock-flaky run re-executed
    assert len(skipped) >= 9
    flaky_aggs = [a for a in resumed_aggs if a.agent == "mock-flaky"]
    assert all(a.status == "ok" and a.runs == 2 for a in flaky_aggs)

    # Offline loader + report writer + CLI `report` command
    all_loaded = load_run_summaries(out_dir, game="2048", deduplicate=True)
    md_path, csv_path = write_benchmark_reports(all_loaded, out_dir, game="2048")
    assert md_path.is_file()
    assert csv_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "mock-text-only" in md_text
    assert "`unsupported`" in md_text
    assert (out_dir / "charts" / "score_by_mode.svg").is_file()
    assert (out_dir / "charts" / "score_by_mode.png").is_file()
    assert "charts/score_by_mode." in md_text
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert any(r["agent"] == "mock-text-only" and r["observation_mode"] == "image" and r["status"] == "unsupported" for r in rows)
    assert any(r["agent"] == "mock-text-only" and r["observation_mode"] == "text" and float(r["avg_cost_usd"]) > 0 for r in rows)

    assert cli_main(["report", str(out_dir), "--game", "2048"]) == 0
    assert "Benchmark Report" in format_markdown_report(resumed_aggs, game="2048")


def test_export_run_gif_for_logged_snake_run(tmp_path: Path):
    from PIL import Image

    out_dir = tmp_path / "snake_gif_runs"
    summaries, _ = run_benchmark_suite(
        game_name="snake",
        agent_names=["random"],
        seeds=[0],
        output_dir=out_dir,
        save_logs=True,
        max_turns=6,
    )
    assert len(summaries) == 1
    run_dir = out_dir / summaries[0].run_id
    gif_path = run_dir / "replay.gif"
    assert cli_main(["gif", str(run_dir), "--fps", "8", "--size", "224"]) == 0
    assert gif_path.is_file()
    with Image.open(gif_path) as img:
        assert getattr(img, "is_animated", False) is True
        assert getattr(img, "n_frames", 0) == summaries[0].total_turns + 1
