"""Unit tests for DecisionAgent, multimodal/multi-question providers, PromptRegistry, and CLI specs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_game_bench.agents.llm import (
    AzureDecisionProvider,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    ContextBuilder,
    DecisionAgent,
    DecisionRequest,
    DecisionResult,
    GamePromptSpec,
    GeminiDecisionProvider,
    ImagePart,
    OpenAIDecisionProvider,
    PredicateAnswer,
    PredicateQuestion,
    PromptRegistry,
    RefusalAnswer,
    ScoreAnswer,
    ScoreLevel,
    ScoreQuestion,
    StatelessContext,
    TextPart,
    build_decision_provider,
    load_decision_presets,
    parse_agent_spec,
)
from llm_game_bench.agents.llm.prompts import PROMPT_SPEC_2048
from llm_game_bench.agents.llm.providers import extract_decision_usage
from llm_game_bench.agents.llm.providers.gemini_decisions import (
    _parse_gemini_answer,
    _serialize_gemini_input,
    _serialize_gemini_question,
)
from llm_game_bench.agents.llm.providers.openai_decisions import (
    _parse_openai_answer,
    _serialize_openai_input,
    _serialize_openai_question,
)
from llm_game_bench.benchmark import run_benchmark_suite
from llm_game_bench.bootstrap import build_default_prompt_registry
from llm_game_bench.core.game import Game
from llm_game_bench.core.registry import AgentSpec, GameSpec, Registry
from llm_game_bench.core.types import GameState, MetricValue, StepResult
from llm_game_bench.games.game_2048 import Game2048


class FakeDecisionProvider:
    """Deterministic fake `DecisionProvider` returning scripted multi-question responses."""

    def __init__(self, responses: list[DecisionResult]) -> None:
        self._responses = list(responses)
        self.requests: list[DecisionRequest] = []

    def decide(self, request: DecisionRequest) -> DecisionResult:
        self.requests.append(request)
        if not self._responses:
            primary = request.questions[0]
            assert isinstance(primary, ChoiceQuestion)
            first = primary.choices[0].value
            return DecisionResult(
                answers={
                    primary.name: ChoiceAnswer(
                        name=primary.name,
                        choice=first,
                        confidence=0.9,
                        probabilities={
                            opt.value: (0.9 if opt.value == first else 0.1)
                            for opt in primary.choices
                        },
                    )
                },
                model=request.model,
                input_tokens=150,
                output_tokens=0,
                latency_ms=42.0,
            )
        return self._responses.pop(0)


def _choice_result(
    choice: str,
    *,
    confidence: float = 0.8,
    probabilities: dict[str, float] | None = None,
    question_name: str = "next_move",
    model: str = "gemini-decision-1",
    input_tokens: int = 200,
    output_tokens: int = 0,
    latency_ms: float = 100.0,
) -> DecisionResult:
    return DecisionResult(
        answers={
            question_name: ChoiceAnswer(
                name=question_name,
                choice=choice,
                confidence=confidence,
                probabilities=probabilities or {choice: confidence},
            )
        },
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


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
            _choice_result(
                "RIGHT",
                confidence=0.83,
                probabilities={"RIGHT": 0.83, "UP": 0.08, "LEFT": 0.06, "DOWN": 0.03},
                input_tokens=228,
                latency_ms=222.0,
            )
        ]
    )
    agent = DecisionAgent(
        model="gemini/gemini-decision-1",
        provider=provider,
        prompt_registry=build_default_prompt_registry(),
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
    primary_q = provider.requests[0].questions[0]
    assert isinstance(primary_q, ChoiceQuestion)
    assert [c.value for c in primary_q.choices] == game.legal_actions()
    assert isinstance(provider.requests[0].input, str)
    assert "Legal Actions:" in provider.requests[0].input
    assert "2048 on a 4x4 grid" in provider.requests[0].input


def test_legal_mode_short_circuits_forced_single_move():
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
    assert len(provider.requests) == 0


def test_all_mode_retries_with_feedback_then_succeeds():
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
            _choice_result(
                "UP",
                confidence=0.70,
                probabilities={"UP": 0.70, "DOWN": 0.20, "LEFT": 0.05, "RIGHT": 0.05},
                input_tokens=200,
                latency_ms=100.0,
            ),
            _choice_result(
                "DOWN",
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
        prompt_registry=build_default_prompt_registry(),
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
    assert isinstance(provider.requests[0].input, str)
    assert isinstance(provider.requests[1].input, str)
    assert "Legal Actions:" not in provider.requests[0].input
    assert "Legal Actions:" not in provider.requests[1].input
    assert "ILLEGAL" in provider.requests[1].input
    primary_q = provider.requests[0].questions[0]
    assert isinstance(primary_q, ChoiceQuestion)
    assert [c.value for c in primary_q.choices] == ["UP", "DOWN", "LEFT", "RIGHT"]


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

    bad_result = _choice_result(
        "UP",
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


def test_multi_question_extra_answers_logged_in_metadata():
    game = Game2048()
    game.reset(seed=42)

    spec_with_extras = GamePromptSpec(
        system_rules=PROMPT_SPEC_2048.system_rules,
        action_question_name="next_move",
        action_instructions=PROMPT_SPEC_2048.action_instructions,
        action_descriptions=PROMPT_SPEC_2048.action_descriptions,
        extra_questions=[
            PredicateQuestion(
                name="is_danger",
                instructions="Is the board close to deadlock?",
                true_description="Very few empty cells or trapped high tile.",
                false_description="Plenty of room and merges available.",
            ),
            ScoreQuestion(
                name="board_health",
                instructions="Rate the strategic health of the board.",
                levels=[
                    ScoreLevel(label="poor", description="Disorganized"),
                    ScoreLevel(label="good", description="Monotonic corner build"),
                ],
            ),
        ],
    )

    provider = FakeDecisionProvider(
        [
            DecisionResult(
                answers={
                    "next_move": ChoiceAnswer(
                        name="next_move",
                        choice="LEFT",
                        confidence=0.65,
                        probabilities={"LEFT": 0.65, "UP": 0.35},
                    ),
                    "is_danger": PredicateAnswer(
                        name="is_danger",
                        probability=0.12,
                        confidence=0.88,
                    ),
                    "board_health": ScoreAnswer(
                        name="board_health",
                        score=0.82,
                        confidence=0.82,
                        probabilities={"poor": 0.18, "good": 0.82},
                    ),
                },
                model="test-model",
                input_tokens=300,
                latency_ms=90.0,
            )
        ]
    )

    agent = DecisionAgent(
        model="test-model",
        provider=provider,
        prompt_override=spec_with_extras,
        action_space="legal",
    )
    resp = agent.select_action(game)

    assert resp.action == "LEFT"
    assert len(provider.requests[0].questions) == 3
    extras = resp.metadata["extra_answers"]
    assert isinstance(extras, dict)
    assert extras["is_danger"]["probability"] == 0.12
    assert extras["board_health"]["score"] == 0.82


def test_multimodal_and_multi_question_provider_serialization():
    img = ImagePart(data_base64="AAAA", mime_type="image/png", detail="high")
    parts = [TextPart(text="Board rules"), img]

    # OpenAI input serialization
    oai_input = _serialize_openai_input(parts)
    assert oai_input == [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Board rules"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,AAAA",
                    "detail": "high",
                },
            ],
        }
    ]

    # Gemini input serialization
    gem_input = _serialize_gemini_input(parts)
    assert gem_input == [
        {"type": "text", "text": "Board rules"},
        {"type": "image", "mime_type": "image/png", "data": "AAAA", "resolution": "high"},
    ]

    # Question serialization across all 3 question types
    pred_q = PredicateQuestion(
        name="in_check",
        instructions="Is the king in danger?",
        true_description="Yes",
        false_description="No",
    )
    score_q = ScoreQuestion(
        name="eval",
        instructions="Rate position.",
        levels=[ScoreLevel(label="bad", description="Losing"), ScoreLevel(label="good", description="Winning")],
    )
    assert _serialize_openai_question(pred_q) == {
        "type": "predicate",
        "name": "in_check",
        "instructions": "Is the king in danger?",
    }
    assert _serialize_gemini_question(pred_q) == {
        "type": "noul",
        "instructions": "Is the king in danger?",
        "criteria": {"true_description": "Yes", "false_description": "No"},
    }
    assert _serialize_openai_question(score_q)["type"] == "score"
    assert _serialize_gemini_question(score_q) == {
        "type": "score",
        "instructions": "Rate position.",
        "criteria": ["Losing", "Winning"],
    }

    # Answer parsing for both OpenAI and Gemini
    oai_pred = _parse_openai_answer(SimpleNamespace(type="predicate", name="in_check", probability=0.2), "in_check")
    assert isinstance(oai_pred, PredicateAnswer) and oai_pred.probability == 0.2
    oai_refusal = _parse_openai_answer(SimpleNamespace(type="refusal", name="q"), "q")
    assert isinstance(oai_refusal, RefusalAnswer)

    gem_noul = _parse_gemini_answer("in_check", SimpleNamespace(type="noul", noul=0.75, confidence=0.75), pred_q)
    assert isinstance(gem_noul, PredicateAnswer) and gem_noul.probability == 0.75
    gem_score = _parse_gemini_answer(
        "eval",
        SimpleNamespace(type="score", score=0.8, confidence=0.8, probabilities={"0": 0.2, "1": 0.8}),
        score_q,
    )
    assert isinstance(gem_score, ScoreAnswer)
    assert gem_score.probabilities == {"bad": 0.2, "good": 0.8}


def test_case_sensitive_game_and_max_choice_guard():
    class TinyCaseGame(Game[int]):
        name = "tiny-case"
        display_name = "Tiny Case Game"
        action_space = ("Bxc4", "bxc4")
        case_sensitive_actions = True

        def reset(self, seed: int | None = None) -> GameState[int]:
            return GameState(
                game=self.name,
                board=0,
                score=0,
                turn=0,
                is_over=False,
                legal_actions=list(self.action_space),
            )

        def get_state(self) -> GameState[int]:
            return GameState(
                game=self.name,
                board=0,
                score=0,
                turn=0,
                is_over=False,
                legal_actions=list(self.action_space),
            )

        def legal_actions(self) -> list[str]:
            return ["Bxc4", "bxc4"]

        def step(self, action: str) -> StepResult[int]:
            return StepResult(state=self.get_state(), reward=0.0, done=True)

        def is_over(self) -> bool:
            return False

        def has_won(self) -> bool:
            return False

        def get_metrics(self) -> dict[str, MetricValue]:
            return {}

        def format_observation(self, mode: str = "text", *, include_legal_actions: bool = True) -> str:
            return "state=0"

        def clone(self) -> TinyCaseGame:
            return TinyCaseGame()

    g = TinyCaseGame()
    assert g.resolve_action("bxc4", g.legal_actions()) == "bxc4"
    assert g.resolve_action("Bxc4", g.legal_actions()) == "Bxc4"
    assert g.resolve_action("BXC4", g.legal_actions()) is None

    provider = FakeDecisionProvider([_choice_result("bxc4", probabilities={"bxc4": 0.7, "Bxc4": 0.3})])
    agent = DecisionAgent(model="test-model", provider=provider, action_space="legal")
    resp = agent.select_action(g)
    assert resp.action == "bxc4"

    # >255 candidate actions raises a clear ValueError
    class HugeActionGame(TinyCaseGame):
        name = "huge-game"
        action_space = tuple(f"M{i}" for i in range(300))

        def legal_actions(self) -> list[str]:
            return list(self.action_space)

    with pytest.raises(ValueError, match="255"):
        agent.select_action(HugeActionGame())


def test_extract_decision_usage_handles_bifrost_and_openai_shapes():
    bifrost_usage = SimpleNamespace(
        input_tokens=None,
        output_tokens=None,
        total_tokens=228,
        model_extra={"prompt_tokens": 228},
    )
    assert extract_decision_usage(bifrost_usage) == (228, 0)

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
    assert parse_agent_spec("decision:ollama/qwen:7b") == (
        "decision",
        {"model": "ollama/qwen:7b"},
    )

    prompts = build_default_prompt_registry()
    reg = Registry()
    reg.register_game(GameSpec(name=Game2048.name, display_name=Game2048.display_name, factory=Game2048))
    reg.register_agent(
        AgentSpec(
            name="decision",
            display_name="Decision Agent",
            factory=lambda **kw: DecisionAgent(
                provider=FakeDecisionProvider([]),
                prompt_registry=prompts,
                **kw,
            ),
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
        agent_kwargs={"decision": {"prompt_variant": "corner-tl"}},
        registry=reg,
    )
    assert len(summaries) == 2
    assert len(aggregates) == 2
    models = {agg.model for agg in aggregates}
    assert models == {"gemini/gemini-decision-1", "gpt-6-luna"}
    assert all(agg.total_tokens > 0 for agg in aggregates)
    assert all(s.agent_config.get("prompt_variant") == "corner-tl" for s in summaries)
    assert {s.agent_config.get("provider") for s in summaries} == {"bifrost", "openai"}


def test_models_toml_presets_provider_factory_and_prompt_registry(tmp_path: Path):
    assert issubclass(StatelessContext, ContextBuilder)

    preg = PromptRegistry()
    preg.register("2048", PROMPT_SPEC_2048)
    alt = PROMPT_SPEC_2048.model_copy(update={"system_rules": "Pin top-left corner."})
    preg.register("2048", alt, variant="corner")
    assert preg.list_variants("2048") == ["corner", "default"]
    assert preg.resolve(Game2048(), variant="corner").system_rules == "Pin top-left corner."
    assert preg.resolve(Game2048(), variant="missing").system_rules == PROMPT_SPEC_2048.system_rules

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
    assert isinstance(build_decision_provider("azure-systemone"), AzureDecisionProvider)
    assert isinstance(build_decision_provider("gemini"), GeminiDecisionProvider)
    with pytest.raises(ValueError):
        build_decision_provider("unknown-provider")


def test_azure_systemone_multimodal_payload_and_response_parsing():
    import json
    from llm_game_bench.agents.llm.providers.azure_decisions import (
        AzureDecisionProvider,
        build_systemone_payload,
        normalize_systemone_url,
        parse_systemone_answer,
    )

    assert (
        normalize_systemone_url("https://example.services.ai.azure.com")
        == "https://example.services.ai.azure.com/providers/microsoft/v1/systemone"
    )
    assert (
        normalize_systemone_url(
            "https://example.services.ai.azure.com/providers/microsoft/v1/systemone/"
        )
        == "https://example.services.ai.azure.com/providers/microsoft/v1/systemone"
    )

    req = DecisionRequest(
        model="Microsoft-Decision-1.1",
        input=[
            TextPart(text="Score: 120 | Turn: 10"),
            ImagePart(data_base64="AAAA", mime_type="image/png", detail="low"),
        ],
        questions=[
            ChoiceQuestion(
                name="next_move",
                instructions="Pick best move",
                choices=[
                    ChoiceOption(value="UP", description="Slide up"),
                    ChoiceOption(value="LEFT", description="Slide left"),
                ],
            ),
            PredicateQuestion(name="is_danger", instructions="Danger?"),
            ScoreQuestion(
                name="board_quality",
                instructions="Rate board",
                levels=[ScoreLevel(label="bad"), ScoreLevel(label="good")],
            ),
        ],
    )
    payload = build_systemone_payload(req)
    assert payload["model"] == "Microsoft-Decision-1.1"
    assert "Score: 120 | Turn: 10" in payload["state"]
    assert "image:board_0.png" in payload["state"]
    assert payload["assets"] == {
        "board_0.png": {"type": "image", "format": "png", "data_base64": "AAAA"}
    }
    assert payload["questions"]["next_move"]["type"] == "choice"
    assert payload["questions"]["next_move"]["criteria"] == {
        "UP": "Slide up",
        "LEFT": "Slide left",
    }
    assert payload["questions"]["is_danger"]["type"] == "noul"
    assert payload["questions"]["board_quality"]["criteria"] == ["bad", "good"]

    # End-to-end decide() with mocked HTTP transport
    provider = AzureDecisionProvider(
        base_url="https://example.services.ai.azure.com/providers/microsoft/v1/systemone",
        api_key="test-key",
    )
    captured: dict[str, object] = {}

    def fake_post(url, body, headers, timeout_s):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        return (
            200,
            json.dumps(
                {
                    "model": "Microsoft-Decision-1.1",
                    "answers": {
                        "next_move": {
                            "type": "choice",
                            "choice": "LEFT",
                            "probabilities": {"LEFT": 0.82, "UP": 0.18},
                        },
                        "is_danger": {"type": "noul", "noul": 0.15},
                        "board_quality": {
                            "type": "score",
                            "score": 1.0,
                            "probabilities": {"0": 0.2, "1": 0.8},
                        },
                    },
                    "usage": {"input_tokens": 312, "output_tokens": 0},
                }
            ),
        )

    provider._post_json = fake_post  # type: ignore[method-assign]
    result = provider.decide(req)

    assert captured["url"] == "https://example.services.ai.azure.com/providers/microsoft/v1/systemone"
    assert captured["headers"]["api-key"] == "test-key"  # type: ignore[index]
    assert result.input_tokens == 312
    assert result.output_tokens == 0
    choice_ans = result.get_choice("next_move")
    assert choice_ans is not None
    assert choice_ans.choice == "LEFT"
    assert choice_ans.confidence == pytest.approx(0.82)
    assert isinstance(result.answers["is_danger"], PredicateAnswer)
    assert result.answers["is_danger"].probability == pytest.approx(0.15)
    assert isinstance(result.answers["board_quality"], ScoreAnswer)
    assert result.answers["board_quality"].probabilities == {"bad": 0.2, "good": 0.8}
    assert isinstance(parse_systemone_answer("missing", None, None), RefusalAnswer)


def test_configurable_providers_in_models_toml(tmp_path: Path, monkeypatch):
    from llm_game_bench.agents.llm import (
        OpenAIResponsesProvider,
        build_llm_provider,
        load_provider_config,
        load_providers,
    )

    toml_file = tmp_path / "models.toml"
    toml_file.write_text(
        """
[providers.foundry-eu]
display_name = "Foundry EU (SystemOne)"
decision_api = "azure-decisions"
base_url_env = "FOUNDRY_EU_URL"
api_key_env = "FOUNDRY_EU_KEY"
timeout_s = 45.0

[providers.openrouter]
display_name = "OpenRouter"
llm_api = "openai-responses"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[providers.disabled-one]
display_name = "Disabled Provider"
llm_api = "openai-responses"
enabled = false
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("FOUNDRY_EU_URL", "https://eu.services.ai.azure.com")
    monkeypatch.setenv("FOUNDRY_EU_KEY", "eu-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")

    enabled_providers = load_providers(models_file=toml_file)
    enabled_names = {p.name for p in enabled_providers}
    # No hardcoded providers sneak in — ONLY enabled providers from models.toml
    assert enabled_names == {"foundry-eu", "openrouter"}

    # Config resolution from env vars + static base_url
    eu_cfg = load_provider_config("foundry-eu", models_file=toml_file)
    assert eu_cfg.base_url == "https://eu.services.ai.azure.com"
    assert eu_cfg.api_key == "eu-secret"
    assert eu_cfg.timeout_s == 45.0

    or_cfg = load_provider_config("openrouter", models_file=toml_file)
    assert or_cfg.base_url == "https://openrouter.ai/api/v1"
    assert or_cfg.api_key == "or-secret"

    # Built-in example providers like gemini & openai must NOT require a base_url
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "oai-secret")
    gem_cfg = load_provider_config("gemini")
    assert gem_cfg.base_url is None
    assert gem_cfg.api_key == "gem-secret"
    oai_cfg = load_provider_config("openai")
    assert oai_cfg.base_url is None
    assert oai_cfg.api_key == "oai-secret"

    # Factory routes by configured protocol adapter
    assert isinstance(
        build_decision_provider("foundry-eu", models_file=toml_file),
        AzureDecisionProvider,
    )
    assert isinstance(
        build_llm_provider("openrouter", models_file=toml_file),
        OpenAIResponsesProvider,
    )
    with pytest.raises(ValueError, match="does not define a `decision_api`"):
        build_decision_provider("openrouter", models_file=toml_file)
    with pytest.raises(ValueError, match="does not define an `llm_api`"):
        build_llm_provider("foundry-eu", models_file=toml_file)

    # parse_agent_spec recognizes custom providers from models.toml
    assert parse_agent_spec(
        "decision:foundry-eu:Microsoft-Decision-1.1", models_file=toml_file
    ) == ("decision", {"provider_name": "foundry-eu", "model": "Microsoft-Decision-1.1"})
    assert parse_agent_spec(
        "llm:openrouter:openai/gpt-5.4-mini", models_file=toml_file
    ) == ("llm", {"provider_name": "openrouter", "model": "openai/gpt-5.4-mini"})
