"""Unit tests for DecisionAgent, Bifrost usage normalization, and Option C multi-model bench."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_game_bench.agents.llm import (
    ContextBuilder,
    DecisionAgent,
    DecisionRequest,
    DecisionResult,
    GeminiDecisionProvider,
    OpenAIDecisionProvider,
    StatelessContext,
    build_decision_provider,
    load_decision_presets,
    parse_agent_spec,
)
from llm_game_bench.agents.llm.providers import extract_decision_usage
from llm_game_bench.benchmark import run_benchmark_suite
from llm_game_bench.core.registry import AgentSpec, GameSpec, Registry
from llm_game_bench.games.game_2048 import Game2048


class FakeDecisionProvider:
    """Deterministic fake `DecisionProvider` returning scripted responses."""

    def __init__(self, responses: list[DecisionResult]) -> None:
        self._responses = list(responses)
        self.requests: list[DecisionRequest] = []

    def decide(self, request: DecisionRequest) -> DecisionResult:
        self.requests.append(request)
        if not self._responses:
            # Default to picking the first offered choice so multi-turn suites finish cleanly
            first = request.choices[0].value
            return DecisionResult(
                choice=first,
                confidence=0.9,
                probabilities={opt.value: (0.9 if opt.value == first else 0.1) for opt in request.choices},
                model=request.model,
                input_tokens=150,
                output_tokens=0,
                latency_ms=42.0,
            )
        return self._responses.pop(0)


def test_legal_mode_valid_move_and_telemetry():
    game = Game2048()
    game.load_board(
        [
            [2, 4, 8, 16],
            [0, 2, 4, 8],
            [0, 0, 2, 2],
            [0, 0, 0, 0],
        ]
    )
    provider = FakeDecisionProvider(
        [
            DecisionResult(
                choice="RIGHT",
                confidence=0.83,
                probabilities={"RIGHT": 0.83, "UP": 0.08, "LEFT": 0.06, "DOWN": 0.03},
                model="gemini-decision-1",
                input_tokens=228,
                output_tokens=0,
                latency_ms=222.0,
            )
        ]
    )
    agent = DecisionAgent(
        model="gemini/gemini-decision-1",
        provider=provider,
        action_space="legal",
    )
    resp = agent.select_action(game)

    assert resp.action == "RIGHT"
    assert resp.forfeit is False
    assert resp.used_fallback is False
    assert resp.invalid_attempts == 0
    assert resp.input_tokens == 228
    assert resp.output_tokens == 0
    assert resp.latency_ms == 222.0
    assert resp.reasoning is not None and "RIGHT:0.83" in resp.reasoning
    assert resp.metadata["confidence"] == 0.83
    assert len(provider.requests) == 1
    assert [c.value for c in provider.requests[0].choices] == game.legal_actions()
    assert "Legal Actions:" in provider.requests[0].input_text


def test_legal_mode_short_circuits_forced_single_move():
    # Board where ONLY "DOWN" is legal:
    # Row 0-2 full with no horizontal merges, row 3 all zeros -> only DOWN changes the board!
    game = Game2048()
    game.load_board(
        [
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 1024, 2, 4],
            [0, 0, 0, 0],
        ]
    )
    assert game.legal_actions() == ["DOWN"]

    provider = FakeDecisionProvider([])
    agent = DecisionAgent(model="gemini/gemini-decision-1", provider=provider, action_space="legal")
    resp = agent.select_action(game)

    assert resp.action == "DOWN"
    assert resp.latency_ms == 0.0
    assert resp.input_tokens == 0
    assert resp.metadata.get("forced") is True
    assert len(provider.requests) == 0  # Never calls API with <2 choices


def test_all_mode_retries_with_feedback_then_succeeds():
    # Board where UP is illegal, DOWN is legal
    game = Game2048()
    game.load_board(
        [
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 1024, 2, 4],
            [0, 0, 0, 0],
        ]
    )
    provider = FakeDecisionProvider(
        [
            DecisionResult(
                choice="UP",
                confidence=0.70,
                probabilities={"UP": 0.70, "DOWN": 0.20, "LEFT": 0.05, "RIGHT": 0.05},
                input_tokens=200,
                latency_ms=100.0,
            ),
            DecisionResult(
                choice="DOWN",
                confidence=0.95,
                probabilities={"DOWN": 0.95, "UP": 0.02, "LEFT": 0.02, "RIGHT": 0.01},
                input_tokens=230,
                latency_ms=110.0,
            ),
        ]
    )
    agent = DecisionAgent(
        model="gemini/gemini-decision-1",
        provider=provider,
        action_space="all",
        max_retries=2,
        on_invalid_exhausted="forfeit",
    )
    resp = agent.select_action(game)

    assert resp.action == "DOWN"
    assert resp.forfeit is False
    assert resp.used_fallback is False
    assert resp.invalid_attempts == 1
    assert resp.input_tokens == 430
    assert resp.latency_ms == 210.0
    assert len(provider.requests) == 2
    assert "Legal Actions:" not in provider.requests[0].input_text
    assert "Legal Actions:" not in provider.requests[1].input_text
    assert "ILLEGAL" in provider.requests[1].input_text
    assert [c.value for c in provider.requests[0].choices] == ["UP", "DOWN", "LEFT", "RIGHT"]


def test_retries_exhausted_policies():
    # Board where ONLY DOWN and RIGHT are legal (UP and LEFT are illegal)
    game = Game2048()
    game.load_board(
        [
            [2, 4, 8, 0],
            [16, 32, 64, 0],
            [128, 256, 512, 0],
            [0, 0, 0, 0],
        ]
    )
    assert set(game.legal_actions()) == {"DOWN", "RIGHT"}

    bad_result = DecisionResult(
        choice="UP",
        confidence=0.55,
        probabilities={"UP": 0.55, "RIGHT": 0.30, "DOWN": 0.10, "LEFT": 0.05},
        input_tokens=100,
        latency_ms=50.0,
    )

    # 1. Forfeit policy
    forfeit_agent = DecisionAgent(
        model="test-model",
        provider=FakeDecisionProvider([bad_result, bad_result]),
        action_space="all",
        max_retries=1,
        on_invalid_exhausted="forfeit",
    )
    r_forfeit = forfeit_agent.select_action(game)
    assert r_forfeit.forfeit is True
    assert r_forfeit.action is None
    assert r_forfeit.invalid_attempts == 2
    assert r_forfeit.input_tokens == 200

    # 2. Prob fallback policy (should pick RIGHT because 0.30 > 0.10)
    prob_agent = DecisionAgent(
        model="test-model",
        provider=FakeDecisionProvider([bad_result, bad_result]),
        action_space="all",
        max_retries=1,
        on_invalid_exhausted="prob_fallback",
    )
    r_prob = prob_agent.select_action(game)
    assert r_prob.forfeit is False
    assert r_prob.used_fallback is True
    assert r_prob.action == "RIGHT"
    assert r_prob.invalid_attempts == 2

    # 3. Random fallback policy
    rand_agent = DecisionAgent(
        model="test-model",
        provider=FakeDecisionProvider([bad_result, bad_result]),
        action_space="all",
        max_retries=1,
        on_invalid_exhausted="random_fallback",
        seed=7,
    )
    r_rand = rand_agent.select_action(game)
    assert r_rand.forfeit is False
    assert r_rand.used_fallback is True
    assert r_rand.action in {"DOWN", "RIGHT"}
    assert r_rand.invalid_attempts == 2


def test_extract_decision_usage_handles_bifrost_and_openai_shapes():
    # Bifrost shape (input_tokens=None, prompt_tokens in model_extra)
    bifrost_usage = SimpleNamespace(
        input_tokens=None,
        output_tokens=None,
        total_tokens=228,
        model_extra={"prompt_tokens": 228},
    )
    assert extract_decision_usage(bifrost_usage) == (228, 0)

    # Direct OpenAI shape
    openai_usage = SimpleNamespace(
        input_tokens=310,
        output_tokens=0,
        total_tokens=310,
        model_extra={},
    )
    assert extract_decision_usage(openai_usage) == (310, 0)


def test_parse_agent_spec_and_multi_model_benchmark_suite(tmp_path: Path):
    assert parse_agent_spec("random") == ("random", {})
    assert parse_agent_spec("decision:azure/gpt-6-luna") == (
        "decision",
        {"model": "azure/gpt-6-luna"},
    )
    assert parse_agent_spec("decision:openai:gpt-6-luna") == (
        "decision",
        {"provider_name": "openai", "model": "gpt-6-luna"},
    )
    assert parse_agent_spec("decision:gemini:gemini-decision-1") == (
        "decision",
        {"provider_name": "gemini", "model": "gemini-decision-1"},
    )
    # Non-provider prefix with colon in model tag falls back to model string
    assert parse_agent_spec("decision:ollama/qwen:7b") == (
        "decision",
        {"model": "ollama/qwen:7b"},
    )

    reg = Registry()
    reg.register_game(GameSpec(name="2048", display_name="2048", factory=Game2048))
    reg.register_agent(
        AgentSpec(
            name="decision",
            display_name="Decision Agent",
            factory=lambda **kw: DecisionAgent(provider=FakeDecisionProvider([]), **kw),
            kind="decision",
        )
    )

    summaries, aggregates = run_benchmark_suite(
        game_name="2048",
        agent_names=[
            "decision:bifrost:gemini/gemini-decision-1",
            "decision:openai:gpt-6-luna",
        ],
        seeds=[0],
        output_dir=tmp_path,
        save_logs=True,
        max_turns=5,
        registry=reg,
    )
    assert len(summaries) == 2
    assert len(aggregates) == 2
    models = {agg.model for agg in aggregates}
    assert models == {"gemini/gemini-decision-1", "gpt-6-luna"}
    assert all(agg.total_tokens > 0 for agg in aggregates)


def test_models_toml_presets_provider_factory_and_context_abc(tmp_path: Path):
    assert issubclass(StatelessContext, ContextBuilder)

    models_toml = tmp_path / "models.toml"
    models_toml.write_text(
        """
[decision.luna]
provider = "azure"
model = "gpt-6-luna"
display_name = "Azure Luna"
""".strip(),
        encoding="utf-8",
    )
    presets = load_decision_presets(models_file=models_toml)
    by_alias = {p.alias: p for p in presets}
    assert "luna" in by_alias
    assert by_alias["luna"].provider == "azure"
    assert by_alias["luna"].model == "gpt-6-luna"
    assert by_alias["luna"].display_name == "Azure Luna"

    assert isinstance(build_decision_provider("bifrost"), OpenAIDecisionProvider)
    assert isinstance(build_decision_provider("openai"), OpenAIDecisionProvider)
    assert isinstance(build_decision_provider("azure"), OpenAIDecisionProvider)
    assert isinstance(build_decision_provider("gemini"), GeminiDecisionProvider)
    with pytest.raises(ValueError):
        build_decision_provider("unknown-provider")
