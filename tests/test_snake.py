"""Unit, solver, multimodal, and GUI tests for Snake."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from llm_game_bench.agents.llm import (
    ChoiceAnswer,
    DecisionAgent,
    DecisionRequest,
    DecisionResult,
    ImagePart,
)
from llm_game_bench.agents.llm.renderers import (
    render_snake_board_image,
    render_snake_board_png,
)
from llm_game_bench.agents.solvers import SafeBFSSnakeAgent
from llm_game_bench.bootstrap import (
    build_default_prompt_registry,
    build_default_renderer_registry,
)
from llm_game_bench.core.runner import MatchRunner
from llm_game_bench.games.snake import GameSnake
from llm_game_bench.gui.main_window import WorkbenchWindow
from llm_game_bench.gui.widgets import BoardSnakeWidget


def _wait_until(app: QApplication, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_snake_seeded_determinism_and_legal_actions():
    g1 = GameSnake(width=8, height=8)
    g2 = GameSnake(width=8, height=8)
    s1 = g1.reset(seed=123)
    s2 = g2.reset(seed=123)

    assert s1.board == s2.board
    assert s1.metadata == s2.metadata
    assert g1.direction == "RIGHT"
    # 180-degree reversal LEFT is illegal; UP, DOWN, RIGHT are legal
    assert g1.legal_actions() == ["UP", "DOWN", "RIGHT"]
    with pytest.raises(ValueError, match="reversal"):
        g1.step("LEFT")


def test_snake_eat_grow_tail_vacate_and_deaths():
    # 1. Eating food grows snake and awards +10 points
    game = GameSnake(width=6, height=6)
    game.load_state(
        snake=[(2, 2), (2, 1), (2, 0)],
        direction="RIGHT",
        food=(2, 3),
        seed=7,
    )
    res = game.step("RIGHT")
    assert res.done is False
    assert res.reward == 10.0
    assert game.score == 10
    assert len(game.snake) == 4
    assert game.snake[0] == (2, 3)
    assert game.food is not None and game.food not in set(game.snake)

    # 2. Moving onto the current tail cell is SAFE when not eating food (2x2 loop)
    game.load_state(
        snake=[(1, 1), (1, 2), (2, 2), (2, 1)],
        direction="LEFT",
        food=(0, 0),
    )
    res_tail = game.step("DOWN")
    assert res_tail.done is False
    assert game.snake == [(2, 1), (1, 1), (1, 2), (2, 2)]

    # 3. Wall collision ends game with death_reason="wall"
    game.load_state(snake=[(0, 2), (1, 2), (2, 2)], direction="UP", food=(5, 5))
    res_wall = game.step("UP")
    assert res_wall.done is True
    assert game.is_over() is True
    assert game.has_won() is False
    assert game.death_reason == "wall"

    # 4. Self collision ends game with death_reason="self"
    game.load_state(
        snake=[(2, 2), (2, 3), (3, 3), (3, 2), (3, 1), (2, 1)],
        direction="LEFT",
        food=(0, 0),
    )
    res_self = game.step("DOWN")
    assert res_self.done is True
    assert game.death_reason == "self"

    # 5. Starvation ends game after max_steps_without_food turns
    starve_game = GameSnake(width=6, height=6, max_steps_without_food=2)
    starve_game.load_state(snake=[(2, 2), (2, 1), (2, 0)], direction="RIGHT", food=(5, 5))
    assert starve_game.step("RIGHT").done is False
    r2 = starve_game.step("RIGHT")
    assert r2.done is True
    assert starve_game.death_reason == "starvation"


def test_snake_default_100_turn_starvation_prevents_infinite_loops():
    game = GameSnake(width=8, height=8)
    assert game.max_steps_without_food == 100

    # Loop in a 2x2 square in the top-left corner while food sits far away at (7, 7)
    game.load_state(
        snake=[(1, 1), (1, 2), (2, 2), (2, 1)],
        direction="LEFT",
        food=(7, 7),
        seed=99,
    )
    loop_moves = ("DOWN", "RIGHT", "UP", "LEFT")
    for turn in range(1, 100):
        res = game.step(loop_moves[(turn - 1) % 4])
        assert res.done is False
        assert game.get_metrics()["steps_since_food"] == turn

    final_res = game.step(loop_moves[99 % 4])
    assert final_res.done is True
    assert game.is_over() is True
    assert game.has_won() is False
    assert game.death_reason == "starvation"
    assert final_res.info["death_reason"] == "starvation"

    # Eating an apple resets the starvation counter to 0
    game.load_state(
        snake=[(1, 1), (1, 2), (2, 2), (2, 1)],
        direction="LEFT",
        food=(2, 0),
        steps_since_food=98,
        seed=99,
    )
    assert game.step("DOWN").done is False  # steps_since_food -> 99, head at (2, 1)
    eat_res = game.step("LEFT")  # eats food at (2, 0)
    assert eat_res.done is False
    assert eat_res.info["ate_food"] is True
    assert game.get_metrics()["steps_since_food"] == 0


def test_snake_board_clear_victory_and_clone_isolation():
    game = GameSnake(width=4, height=4)
    # 15 segments occupying all cells except (0, 3) where the final apple sits
    path = [
        (0, 2), (0, 1), (0, 0),
        (1, 0), (1, 1), (1, 2), (1, 3),
        (2, 3), (2, 2), (2, 1), (2, 0),
        (3, 0), (3, 1), (3, 2), (3, 3),
    ]
    game.load_state(snake=path, direction="RIGHT", food=(0, 3))
    cloned = game.clone()

    res = game.step("RIGHT")
    assert res.done is True
    assert game.has_won() is True
    assert game.food is None
    assert len(game.snake) == 16
    # Clone remained untouched
    assert cloned.is_over() is False
    assert len(cloned.snake) == 15


def test_snake_bfs_solver_reaches_high_length():
    runner = MatchRunner(max_turns=2500)
    game = GameSnake(width=8, height=8)
    solver = SafeBFSSnakeAgent()
    summary = runner.run(game, solver, seed=42)

    assert summary.total_turns > 20
    assert summary.final_score >= 200
    assert int(summary.game_metrics["length"]) >= 23


def test_snake_png_renderer_and_decision_agent_text_and_image_modes():
    game = GameSnake(width=8, height=8)
    state = game.reset(seed=42)

    png_bytes = render_snake_board_png(state, size=288)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) < 20_000
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == (288, 288)
        assert img.mode == "RGB"

    part = render_snake_board_image(state, size=288, detail="low")
    assert isinstance(part, ImagePart)
    assert part.data_base64 is not None

    class _CaptureProvider:
        def __init__(self) -> None:
            self.requests: list[DecisionRequest] = []

        def decide(self, request: DecisionRequest) -> DecisionResult:
            self.requests.append(request)
            q = request.questions[0]
            return DecisionResult(
                answers={
                    q.name: ChoiceAnswer(
                        name=q.name,
                        choice="UP",
                        confidence=0.85,
                        probabilities={"UP": 0.85, "RIGHT": 0.10, "DOWN": 0.05},
                    )
                },
                model=request.model,
                input_tokens=140,
                latency_ms=25.0,
            )

    for obs_mode in ("text", "image"):
        provider = _CaptureProvider()
        agent = DecisionAgent(
            provider_name="bifrost",
            model="gemini/gemini-decision-1",
            provider=provider,
            prompt_registry=build_default_prompt_registry(),
            renderer_registry=build_default_renderer_registry(),
            observation_mode=obs_mode,
            supports_images=True,
        )
        resp = agent.select_action(game)
        assert resp.action == "UP"
        assert len(provider.requests) == 1
        if obs_mode == "image":
            assert isinstance(provider.requests[0].input, list)
            assert any(isinstance(p, ImagePart) for p in provider.requests[0].input)
        else:
            assert isinstance(provider.requests[0].input, str)
            assert "Direction: RIGHT" in provider.requests[0].input


def test_snake_gui_realtime_human_and_ai_solver(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="snake",
        initial_agent="human",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    assert isinstance(win.board_widget, BoardSnakeWidget)
    assert win.highlight_title.text() == "LENGTH"
    assert win.highlight_val.text() == "3"
    assert win.agent_combo.findData("bfs-snake") >= 0
    assert win.agent_combo.findData("expectimax-2048") == -1

    # Speed up tick interval for deterministic fast test
    win.board_widget._tick_timer.setInterval(25)

    # First arrow key moves immediately and starts real-time ticking
    assert win.board_widget.handle_key_press(Qt.Key.Key_Up) is True
    assert win._game is not None and win._game.turn == 1
    assert win.board_widget._tick_timer.isActive()

    # Queue a turn and verify real-time ticks advance the game automatically
    assert win.board_widget.handle_key_press(Qt.Key.Key_Left) is True
    assert _wait_until(app, lambda: win._game is not None and win._game.turn >= 3, timeout_s=2.0)

    # Space pauses real-time movement
    assert win.board_widget.handle_key_press(Qt.Key.Key_Space) is True
    assert not win.board_widget._tick_timer.isActive()

    # Switching to bfs-snake stops real-time timer and runs turn-based AI steps cleanly
    bfs_idx = win.agent_combo.findData("bfs-snake")
    win.agent_combo.setCurrentIndex(bfs_idx)
    assert not win.board_widget._tick_timer.isActive()
    win.step_once()
    assert _wait_until(app, lambda: win._game is not None and win._game.turn == 1, timeout_s=2.0)

    win.close()
