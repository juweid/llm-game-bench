"""Unit tests for `/v1/responses` LLMAgent, OpenAIResponsesProvider, and `[llm.*]` config."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_game_bench.agents.llm.config import load_llm_presets, resolve_llm_preset
from llm_game_bench.agents.llm.llm_agent import LLMAgent, extract_raw_action_candidate
from llm_game_bench.agents.llm.providers.base import (
    ImagePart,
    LLMRequest,
    LLMResult,
    TextPart,
)
from llm_game_bench.agents.llm.providers.openai_responses import (
    build_responses_create_kwargs,
    extract_response_text_and_summary,
    extract_responses_usage,
)
from llm_game_bench.bootstrap import (
    build_default_prompt_registry,
    build_default_renderer_registry,
)
from llm_game_bench.core.runner import MatchRunner
from llm_game_bench.games.game_2048.engine import Game2048


class _FakeLLMProvider:
    """Deterministic fake `/v1/responses` provider for testing LLMAgent."""

    def __init__(self, responses: list[LLMResult]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResult:
        self.requests.append(request)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]


def test_build_responses_create_kwargs_reasoning_schema_and_temp_guard():
    req = LLMRequest(
        model="azure/test-reasoning-model",
        instructions="Play 2048.",
        input=[
            TextPart(text="Score: 100"),
            ImagePart(data_base64="AAAA", mime_type="image/png", detail="low"),
        ],
        reasoning_effort="medium",
        reasoning_summary="auto",
        json_schema={
            "type": "object",
            "properties": {"action": {"type": "string", "enum": ["UP", "LEFT"]}},
            "required": ["action"],
            "additionalProperties": False,
        },
        max_output_tokens=1024,
        temperature=0.5,  # must be omitted when reasoning_effort is active
    )
    kwargs = build_responses_create_kwargs(req)
    assert kwargs["model"] == "azure/test-reasoning-model"
    assert kwargs["instructions"] == "Play 2048."
    assert kwargs["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert kwargs["text"]["format"]["type"] == "json_schema"
    assert kwargs["text"]["format"]["strict"] is True
    assert kwargs["max_output_tokens"] == 1024
    assert "temperature" not in kwargs
    assert kwargs["input"][0]["content"][1]["type"] == "input_image"

    # When effort is "none", temperature is allowed and summary is omitted
    req_none = req.model_copy(update={"reasoning_effort": "none", "json_schema": None})
    kwargs_none = build_responses_create_kwargs(req_none)
    assert kwargs_none["reasoning"] == {"effort": "none"}
    assert kwargs_none["temperature"] == 0.5
    assert "text" not in kwargs_none


def test_extract_responses_usage_and_summary():
    usage = SimpleNamespace(
        input_tokens=420,
        output_tokens=180,
        input_tokens_details=SimpleNamespace(cached_tokens=128),
        output_tokens_details=SimpleNamespace(reasoning_tokens=150),
    )
    assert extract_responses_usage(usage) == (420, 180, 150, 128)

    resp = SimpleNamespace(
        output_text='{"action":"LEFT"}',
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[
                    SimpleNamespace(text="Merging the top row opens space."),
                    SimpleNamespace(text="LEFT keeps 128 anchored."),
                ],
            ),
            SimpleNamespace(type="message", content=[]),
        ],
    )
    text, summary = extract_response_text_and_summary(resp)
    assert text == '{"action":"LEFT"}'
    assert summary == "Merging the top row opens space. LEFT keeps 128 anchored."


def test_extract_raw_action_candidate_formats():
    game = Game2048()
    candidates = ["UP", "DOWN", "LEFT", "RIGHT"]

    assert extract_raw_action_candidate('{"action": "LEFT"}', game, candidates) == "LEFT"
    assert (
        extract_raw_action_candidate('```json\n{"action": "up"}\n```', game, candidates)
        == "up"
    )
    assert extract_raw_action_candidate("Best move -> ACTION: right", game, candidates) == "right"
    assert extract_raw_action_candidate("I think the best move is\nDOWN.", game, candidates) == "DOWN"
    assert extract_raw_action_candidate("nonsense with no move", game, candidates) is None


def test_llm_agent_structured_output_reasoning_telemetry_and_summary():
    game = Game2048()
    game.reset(seed=42)
    legal = game.legal_actions()
    chosen = legal[0]

    provider = _FakeLLMProvider(
        [
            LLMResult(
                text=f'{{"action": "{chosen}"}}',
                reasoning_summary="Merges tiles cleanly.",
                model="test-reasoning",
                input_tokens=300,
                output_tokens=120,
                reasoning_tokens=105,
                cached_tokens=64,
                latency_ms=410.0,
            )
        ]
    )
    agent = LLMAgent(
        provider_name="bifrost",
        model="test-reasoning",
        provider=provider,
        prompt_registry=build_default_prompt_registry(),
        renderer_registry=build_default_renderer_registry(),
        observation_mode="image",
        image_detail="low",
        reasoning_effort="low",
        supports_images=True,
        supports_reasoning=True,
        allowed_reasoning_efforts=("none", "low", "medium", "high"),
    )

    runner = MatchRunner(max_turns=1)
    summary = runner.run(game, agent, seed=42)

    assert summary.total_turns == 1
    assert summary.total_input_tokens == 300
    assert summary.total_output_tokens == 120
    assert summary.total_reasoning_tokens == 105
    assert summary.agent_config["reasoning_effort"] == "low"
    assert summary.agent_config["observation_mode"] == "image"
    assert summary.agent_config["image_detail"] == "low"
    assert summary.agent_config["structured_output"] is True

    # Verify request sent multimodal image + strict JSON schema + reasoning effort
    req = provider.requests[0]
    assert req.reasoning_effort == "low"
    assert req.json_schema is not None
    assert isinstance(req.input, list)
    assert any(isinstance(p, ImagePart) for p in req.input)


def test_llm_agent_retry_on_illegal_move_and_fallback():
    game = Game2048()
    game.reset(seed=42)
    # Build a board where UP is illegal, DOWN is legal
    game._board = [
        [2, 4, 8, 16],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    assert "UP" not in game.legal_actions()
    assert "DOWN" in game.legal_actions()

    provider = _FakeLLMProvider(
        [
            LLMResult(text='{"action": "UP"}', input_tokens=100, output_tokens=10),
            LLMResult(text='{"action": "DOWN"}', input_tokens=120, output_tokens=10),
        ]
    )
    agent = LLMAgent(
        provider_name="bifrost",
        model="test-model",
        provider=provider,
        action_space="all",
        max_retries=2,
    )
    resp = agent.select_action(game)
    assert resp.action == "DOWN"
    assert resp.invalid_attempts == 1
    assert resp.input_tokens == 220
    assert len(provider.requests) == 2
    assert "UP" in str(provider.requests[1].input)

    # Exhausted retries -> random_fallback
    bad_provider = _FakeLLMProvider([LLMResult(text="not a move")])
    fb_agent = LLMAgent(
        provider_name="bifrost",
        model="test-model",
        provider=bad_provider,
        action_space="all",
        max_retries=1,
        on_invalid_exhausted="random_fallback",
        structured_output=False,
        seed=7,
    )
    fb_resp = fb_agent.select_action(game)
    assert fb_resp.action in game.legal_actions()
    assert fb_resp.used_fallback is True
    assert fb_resp.invalid_attempts == 2


def test_llm_agent_capability_guards_and_toml_presets(tmp_path: Path):
    toml_file = tmp_path / "models.toml"
    toml_file.write_text(
        """
[llm.llm-fast]
provider = "bifrost"
model = "acme/fast-llm"
supports_images = false
supports_reasoning = true
reasoning_efforts = ["none", "low", "medium"]
supports_structured_output = false
""".strip(),
        encoding="utf-8",
    )
    presets = load_llm_presets(models_file=toml_file)
    preset = resolve_llm_preset(presets, "bifrost", "acme/fast-llm")
    assert preset is not None
    assert preset.supports_images is False
    assert preset.supports_reasoning is True
    assert preset.reasoning_efforts == ("none", "low", "medium")
    assert preset.supports_structured_output is False

    # Text-only guard
    with pytest.raises(ValueError, match="supports_images = false"):
        LLMAgent(
            provider_name="bifrost",
            model="acme/fast-llm",
            provider=_FakeLLMProvider([LLMResult(text="LEFT")]),
            observation_mode="image",
            supports_images=False,
        )

    # Disallowed effort guard
    with pytest.raises(ValueError, match="does not allow reasoning_effort"):
        LLMAgent(
            provider_name="bifrost",
            model="acme/fast-llm",
            provider=_FakeLLMProvider([LLMResult(text="LEFT")]),
            reasoning_effort="high",
            allowed_reasoning_efforts=("none", "low", "medium"),
        )

    # Non-reasoning guard
    with pytest.raises(ValueError, match="supports_reasoning = false"):
        LLMAgent(
            provider_name="bifrost",
            model="acme/plain-llm",
            provider=_FakeLLMProvider([LLMResult(text="LEFT")]),
            reasoning_effort="low",
            supports_reasoning=False,
        )
