"""Unit tests for multimodal image rendering, token-efficient context, and capability gating."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
from PIL import Image

from llm_game_bench.agents.llm.config import (
    DecisionModelPreset,
    load_decision_presets,
    resolve_preset_supports_images,
)
from llm_game_bench.agents.llm.context import StatelessContext
from llm_game_bench.agents.llm.decision_agent import DecisionAgent
from llm_game_bench.agents.llm.providers.base import (
    ChoiceAnswer,
    DecisionRequest,
    DecisionResult,
    ImagePart,
    TextPart,
)
from llm_game_bench.agents.llm.providers.gemini_decisions import _serialize_gemini_input
from llm_game_bench.agents.llm.providers.openai_decisions import _serialize_openai_input
from llm_game_bench.agents.llm.renderers import (
    RendererRegistry,
    render_2048_board_image,
    render_2048_board_png,
)
from llm_game_bench.bootstrap import (
    build_default_prompt_registry,
    build_default_renderer_registry,
)
from llm_game_bench.core.types import GameState
from llm_game_bench.games.game_2048.engine import Game2048


class _CaptureProvider:
    """Fake DecisionProvider that records every DecisionRequest and returns a legal move."""

    def __init__(self, choices: list[str] | None = None) -> None:
        self.requests: list[DecisionRequest] = []
        self._choices = list(choices or ["LEFT"])

    def decide(self, request: DecisionRequest) -> DecisionResult:
        self.requests.append(request)
        chosen = self._choices.pop(0) if len(self._choices) > 1 else self._choices[0]
        return DecisionResult(
            answers={
                request.questions[0].name: ChoiceAnswer(
                    name=request.questions[0].name,
                    choice=chosen,
                    confidence=0.9,
                    probabilities={chosen: 0.9},
                )
            },
            model=request.model,
            input_tokens=150,
            output_tokens=1,
            latency_ms=10.0,
        )


def test_render_2048_board_png_size_and_compactness():
    state = GameState(
        game="2048",
        turn=42,
        score=12340,
        board=[
            [2048, 1024, 512, 256],
            [128, 64, 32, 16],
            [8, 4, 2, 0],
            [0, 0, 0, 0],
        ],
        legal_actions=["UP", "DOWN", "LEFT", "RIGHT"],
        is_over=False,
        won=True,
    )

    png_bytes = render_2048_board_png(state, size=288)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    # Flat-color 288x288 board PNG should stay compact (< 20 KB)
    assert len(png_bytes) < 20_000

    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == (288, 288)
        assert img.mode == "RGB"

    part = render_2048_board_image(state, size=288, detail="low")
    assert part.mime_type == "image/png"
    assert part.detail == "low"
    assert part.data_base64 is not None
    assert base64.b64decode(part.data_base64) == png_bytes


def test_stateless_context_image_mode_is_token_efficient_and_cached():
    game = Game2048()
    game.reset(seed=42)
    render_calls = 0

    def counting_renderer(state, *, size=256, detail="low"):
        nonlocal render_calls
        render_calls += 1
        return render_2048_board_image(state, size=size, detail=detail)

    renderers = RendererRegistry()
    renderers.register("2048", counting_renderer)

    ctx_builder = StatelessContext(
        observation_mode="image",
        prompt_registry=build_default_prompt_registry(),
        renderer_registry=renderers,
        image_size=256,
        image_detail="low",
    )

    turn1 = ctx_builder.build_decision_context(
        game, candidate_actions=game.legal_actions(), include_legal_actions=True
    )
    assert isinstance(turn1.input, list)
    assert len(turn1.input) == 2
    assert isinstance(turn1.input[0], TextPart)
    assert isinstance(turn1.input[1], ImagePart)
    # Pure image mode must NOT send ASCII grid or '.' text-board phrasing
    assert "Empty cells are shown as '.'" not in turn1.input[0].text
    assert "|----" not in turn1.input[0].text
    assert "Score:" in turn1.input[0].text
    assert "Legal Actions:" in turn1.input[0].text
    assert turn1.input[1].detail == "low"
    assert render_calls == 1

    # Same board state with retry feedback reuses cached PNG instead of re-rendering
    turn1_retry = ctx_builder.build_decision_context(
        game,
        candidate_actions=game.legal_actions(),
        include_legal_actions=True,
        feedback=["UP was illegal."],
    )
    assert render_calls == 1
    assert isinstance(turn1_retry.input, list)
    assert turn1_retry.input[1] is turn1.input[1]
    assert "UP was illegal." in turn1_retry.input[0].text


def test_missing_renderer_raises_clear_error():
    game = Game2048()
    game.reset(seed=42)
    ctx_builder = StatelessContext(
        observation_mode="image",
        renderer_registry=RendererRegistry(),  # empty
    )
    with pytest.raises(ValueError, match="does not have an image renderer"):
        ctx_builder.build_decision_context(game, candidate_actions=game.legal_actions())


def test_decision_agent_blocks_image_mode_when_model_is_text_only():
    with pytest.raises(ValueError, match="supports_images = false"):
        DecisionAgent(
            provider_name="bifrost",
            model="azure/text-only-model",
            provider=_CaptureProvider(),
            renderer_registry=build_default_renderer_registry(),
            observation_mode="image",
            supports_images=False,
        )


def test_decision_agent_image_mode_end_to_end_and_config_logging():
    game = Game2048()
    game.reset(seed=42)
    legal = game.legal_actions()
    provider = _CaptureProvider(choices=[legal[0]])

    agent = DecisionAgent(
        provider_name="bifrost",
        model="gemini/gemini-decision-1",
        provider=provider,
        prompt_registry=build_default_prompt_registry(),
        renderer_registry=build_default_renderer_registry(),
        observation_mode="image",
        image_size=288,
        image_detail="low",
        supports_images=True,
    )
    resp = agent.select_action(game)
    assert resp.action == legal[0]
    assert len(provider.requests) == 1
    assert isinstance(provider.requests[0].input, list)
    assert any(isinstance(p, ImagePart) for p in provider.requests[0].input)

    cfg = agent.get_config()
    assert cfg["observation_mode"] == "image"
    assert cfg["image_size"] == 288
    assert cfg["image_detail"] == "low"


def test_provider_image_detail_serialization():
    parts = [
        TextPart(text="Board"),
        ImagePart(data_base64="AAAA", mime_type="image/png", detail="low"),
    ]
    openai_payload = _serialize_openai_input(parts)
    assert openai_payload[0]["content"][1]["detail"] == "low"
    assert openai_payload[0]["content"][1]["image_url"].startswith("data:image/png;base64,")

    gemini_payload = _serialize_gemini_input(parts)
    assert gemini_payload[1]["resolution"] == "low"
    assert gemini_payload[1]["data"] == "AAAA"

    auto_parts = [ImagePart(data_base64="AAAA", mime_type="image/png", detail="auto")]
    assert "resolution" not in _serialize_gemini_input(auto_parts)[0]


def test_models_toml_supports_images_flag(tmp_path: Path):
    toml_file = tmp_path / "models.toml"
    toml_file.write_text(
        """
[decision.vision-m]
provider = "bifrost"
model = "acme/vision-1"
supports_images = true

[decision.text-m]
provider = "bifrost"
model = "acme/text-only-1"
supports_images = false
""".strip(),
        encoding="utf-8",
    )
    presets = load_decision_presets(models_file=toml_file)
    assert resolve_preset_supports_images(presets, "bifrost", "acme/vision-1") is True
    assert resolve_preset_supports_images(presets, "bifrost", "acme/text-only-1") is False
    assert resolve_preset_supports_images(presets, "bifrost", "acme/unknown") is None
    # No hardcoded built-in presets sneak in when using a custom models.toml
    assert {p.alias for p in presets} >= {"vision-m", "text-m"}
    assert "decision-gemini-direct" not in {p.alias for p in presets}
