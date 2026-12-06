"""Unit, cascade, solver, multi-planner, multimodal, and GUI tests for Match-3."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from llm_game_bench.agents import RandomAgent
from llm_game_bench.agents.llm import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAgent,
    DecisionRequest,
    DecisionResult,
    ImagePart,
    ScoreAnswer,
    ScoreQuestion,
)
from llm_game_bench.agents.llm.renderers import (
    render_match3_board_image,
    render_match3_board_png,
)
from llm_game_bench.agents.solvers import LookaheadMatch3Agent
from llm_game_bench.bootstrap import (
    build_default_prompt_registry,
    build_default_renderer_registry,
)
from llm_game_bench.core.runner import MatchRunner
from llm_game_bench.games.match3 import (
    GameMatch3,
    combine_swap_factors,
    format_swap_action,
    parse_swap_action,
    simulate_swap_no_refill,
    split_swap_factors,
)
from llm_game_bench.games.match3.engine import find_match_groups
from llm_game_bench.gui.main_window import WorkbenchWindow
from llm_game_bench.gui.widgets import BoardMatch3Widget


def _wait_until(app: QApplication, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_match3_swap_parsing_and_factors():
    assert format_swap_action((0, 0), (0, 1)) == "A1-B1"
    assert format_swap_action((0, 1), (0, 0)) == "A1-B1"
    assert format_swap_action((1, 2), (2, 2)) == "C2-C3"

    assert parse_swap_action("B1-A1") == ((0, 0), (0, 1))
    assert parse_swap_action("a1 b1") == ((0, 0), (0, 1))
    assert parse_swap_action("C3-C2") == ((1, 2), (2, 2))
    assert parse_swap_action("A1-C1") is None  # non-adjacent
    assert parse_swap_action("A1-B2") is None  # diagonal

    assert split_swap_factors("A1-B1") == ("A1", "RIGHT")
    assert split_swap_factors("C2-C3") == ("C2", "DOWN")
    assert combine_swap_factors("A1", "RIGHT") == "A1-B1"
    assert combine_swap_factors("C2", "DOWN") == "C2-C3"


def test_match3_initial_board_invariants_and_determinism():
    g1 = GameMatch3()
    g2 = GameMatch3()
    g1.reset(seed=42)
    g2.reset(seed=42)

    assert g1.width == 6 and g1.height == 6 and g1.max_moves == 25
    assert len(g1.action_space) == 60  # 6*5 + 5*6 adjacent pairs
    assert g1.board == g2.board
    assert find_match_groups(g1.board) == []
    legal = g1.legal_actions()
    assert len(legal) >= 1

    # Reversed swap notation resolves cleanly
    first = legal[0]
    left, right = first.split("-")
    assert g1.resolve_action(f"{right}-{left}", legal) == first

    r1 = g1.step(first)
    r2 = g2.step(f"{right}-{left}")
    assert r1.state.board == r2.state.board
    assert r1.reward == r2.reward and r1.reward >= 30.0
    assert g1.moves_left == 24


def test_match3_scoring_4match_cascade_and_no_refill_simulation():
    # Craft a 4x4 board where swapping B4-C4 creates:
    # Wave 1: 4-match of R on row 4 -> 4*10 + 20 = 60 pts (1x = 60)
    # After gravity drops row 3 into row 4, wait—let's trigger an exact 2-wave cascade!
    # Row 0: Y P B G
    # Row 1: G Y P B
    # Row 2: B G B Y
    # Row 3: R R G R
    # Swapping C3-C4 (row 2 col 2 = B, row 3 col 2 = G):
    # Actually let's set:
    # Row 0: P Y G P
    # Row 1: Y G P Y
    # Row 2: B B G B   <- swapping C3-C4 (G at (2,2) with B at (3,2)) creates B B B B on row 2?
    # Even simpler:
    # Row 0: P Y G P
    # Row 1: Y P B Y
    # Row 2: B B G B
    # Row 3: R R B R
    # Swap C3-C4 ((2,2)=G <-> (3,2)=B):
    # - Row 2 becomes B B B B (4-match! +60)
    # - Row 3 becomes R R G R (no match yet)
    # Better: make Wave 1 clear row 3 (3x R), causing a B at (2,0) to fall into row 3 next to B B!
    # Let's build a clean guaranteed 2-wave cascade:
    # Row 0: Y P Y G
    # Row 1: P G P Y
    # Row 2: G R R B   <- (2,1)=R, (2,2)=R
    # Row 3: R B B R   <- swap A4-A3 ((2,0)=G <-> (3,0)=R):
    #   Row 2 becomes R R R B -> Wave 1 clears (2,0),(2,1),(2,2) = 3 tiles (+30 pts)
    #   Above (2,0),(2,1),(2,2) fall down by 1:
    #     (2,0)<-P, (2,1)<-G, (2,2)<-P
    #   Wait, make row 1 have B B B? No, row 1 can't already have B B B!
    #   Make column 0 have B at (1,0), column 1 have B at (1,1), and column 2 already has B at (2,2) (not cleared)!
    #   Let's verify:
    #   Row 0: Y P G Y
    #   Row 1: P B B P
    #   Row 2: R R G B   <- (2,0)=R, (2,1)=R, (2,2)=G, (2,3)=B
    #   Row 3: G Y R P   <- swap C3-C4 ((2,2)=G <-> (3,2)=R)
    #     Row 2 becomes R R R B -> Wave 1 clears (2,0),(2,1),(2,2) (+30 pts)
    #     Column 0 falls: (2,0)<-P, (1,0)<-Y
    #     Column 1 falls: (2,1)<-B, (1,1)<-P
    #     Column 2 falls: (2,2)<-B, (1,2)<-G
    #     Column 3 stays: (2,3)=B!
    #     Row 2 is now: P B B B -> Wave 2 clears (2,1),(2,2),(2,3) (+30 * 2 = +60 pts)!
    #   Total guaranteed points = 30 + 60 = 90 pts across 2 waves!
    board = [
        ["Y", "P", "G", "Y"],
        ["P", "B", "B", "P"],
        ["R", "R", "G", "B"],
        ["G", "Y", "R", "P"],
    ]
    assert find_match_groups(board) == []

    # Fair no-refill simulation catches the exact 2-wave cascade without peeking at RNG
    ev = simulate_swap_no_refill(board, (2, 2), (3, 2))
    assert ev.valid is True
    assert ev.waves == 2
    assert ev.tiles_cleared == 6
    assert ev.points == 90

    # 4-match test: 4*10 + 20 = 60 pts, big_matches == 1
    board_4 = [
        ["Y", "P", "G", "Y"],
        ["P", "G", "Y", "P"],
        ["G", "Y", "R", "G"],
        ["R", "R", "B", "R"],
    ]
    ev4 = simulate_swap_no_refill(board_4, (2, 2), (3, 2))
    assert ev4.valid is True
    assert ev4.tiles_cleared == 4
    assert ev4.big_matches == 1
    assert ev4.points == 60

    # Run actual step on GameMatch3
    game = GameMatch3(width=4, height=4, num_colors=5, max_moves=5, seed=1)
    game.board = [list(r) for r in board]
    game._cached_legal = None
    res = game.step("C3-C4")
    assert res.reward >= 90.0  # >=90 because random top refills may create bonus waves
    assert game.best_cascade >= 2
    assert game.total_cascades >= 1


def test_lookahead_solver_beats_random_across_seeds():
    runner = MatchRunner(max_turns=50)
    solver = LookaheadMatch3Agent()
    rand_agent = RandomAgent(seed=0)

    solver_scores: list[int] = []
    random_scores: list[int] = []

    for seed in range(10):
        s_sum = runner.run(GameMatch3(), solver, seed=seed)
        r_sum = runner.run(GameMatch3(), rand_agent, seed=seed)
        assert s_sum.forfeited is False
        assert s_sum.total_turns == 25
        assert s_sum.game_metrics["moves_left"] == 0
        solver_scores.append(s_sum.final_score)
        random_scores.append(r_sum.final_score)

    avg_solver = sum(solver_scores) / len(solver_scores)
    avg_random = sum(random_scores) / len(random_scores)
    assert avg_solver > avg_random * 1.25


def test_match3_all_prompt_variants_and_png_renderer():
    game = GameMatch3()
    game.reset(seed=42)
    state = game.get_state()

    # 1. PNG renderer produces compact labeled 288x288 PNG
    png_bytes = render_match3_board_png(state, size=288)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) < 25_000
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == (288, 288)
        assert img.mode == "RGB"
    img_part = render_match3_board_image(state, size=288, detail="low")
    assert isinstance(img_part, ImagePart)

    prompts = build_default_prompt_registry()
    renderers = build_default_renderer_registry()
    legal = game.legal_actions()
    target = legal[0]

    # 2. default & strategy (SingleChoicePlanner) in text & image modes
    for variant, obs_mode in (("default", "text"), ("strategy", "image")):
        captured: list[DecisionRequest] = []

        class _SingleProvider:
            def decide(self, request: DecisionRequest) -> DecisionResult:
                captured.append(request)
                q = request.questions[0]
                return DecisionResult(
                    answers={
                        q.name: ChoiceAnswer(
                            name=q.name, choice=target, confidence=0.9, probabilities={target: 0.9}
                        )
                    },
                    model=request.model,
                    input_tokens=150,
                    latency_ms=20.0,
                )

        agent = DecisionAgent(
            provider_name="bifrost",
            model="gemini/gemini-decision-1",
            provider=_SingleProvider(),
            prompt_registry=prompts,
            prompt_variant=variant,
            renderer_registry=renderers,
            observation_mode=obs_mode,
            supports_images=True,
        )
        resp = agent.select_action(game)
        assert resp.action == target
        assert len(captured[0].questions) == 1
        assert isinstance(captured[0].questions[0], ChoiceQuestion)

    # 3. factored (FactoredChoicePlanner: anchor_cell + swap_dir) works even on 12x12 = 264 swaps (>255)!
    big_game = GameMatch3(width=12, height=12, num_colors=5, max_moves=10, seed=7)
    assert len(big_game.action_space) == 264
    big_legal = big_game.legal_actions()
    big_target = big_legal[0]
    anchor, swap_dir = split_swap_factors(big_target)
    factored_reqs: list[DecisionRequest] = []

    class _FactoredProvider:
        def decide(self, request: DecisionRequest) -> DecisionResult:
            factored_reqs.append(request)
            return DecisionResult(
                answers={
                    "anchor_cell": ChoiceAnswer(
                        name="anchor_cell",
                        choice=anchor,
                        confidence=0.85,
                        probabilities={anchor: 0.85},
                    ),
                    "swap_dir": ChoiceAnswer(
                        name="swap_dir",
                        choice=swap_dir,
                        confidence=0.9,
                        probabilities={swap_dir: 0.9},
                    ),
                },
                model=request.model,
                input_tokens=200,
                latency_ms=25.0,
            )

    factored_agent = DecisionAgent(
        provider_name="bifrost",
        model="gemini/gemini-decision-1",
        provider=_FactoredProvider(),
        prompt_registry=prompts,
        prompt_variant="factored",
        action_space="all",
    )
    resp_f = factored_agent.select_action(big_game)
    assert resp_f.action == big_target
    assert [q.name for q in factored_reqs[0].questions] == ["anchor_cell", "swap_dir"]
    assert all(isinstance(q, ChoiceQuestion) for q in factored_reqs[0].questions)

    # 4. scored (ScoredCandidatePlanner using 4-level ScoreQuestion rubric)
    scored_reqs: list[DecisionRequest] = []
    pick_idx = min(1, len(legal) - 1)

    class _ScoredProvider:
        def decide(self, request: DecisionRequest) -> DecisionResult:
            scored_reqs.append(request)
            answers = {
                q.name: ScoreAnswer(
                    name=q.name,
                    score=(3.0 if idx == pick_idx else 1.0),
                    confidence=0.9,
                )
                for idx, q in enumerate(request.questions)
            }
            return DecisionResult(
                answers=answers,
                model=request.model,
                input_tokens=260,
                latency_ms=35.0,
            )

    scored_agent = DecisionAgent(
        provider_name="bifrost",
        model="gemini/gemini-decision-1",
        provider=_ScoredProvider(),
        prompt_registry=prompts,
        prompt_variant="scored",
        action_space="legal",
    )
    resp_s = scored_agent.select_action(game)
    assert resp_s.action == legal[pick_idx]
    assert len(scored_reqs[0].questions) == len(legal)
    assert all(
        isinstance(q, ScoreQuestion) and len(q.levels) == 4
        for q in scored_reqs[0].questions
    )


def test_match3_gui_two_click_swap_and_solver(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="match3",
        initial_agent="human",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    assert isinstance(win.board_widget, BoardMatch3Widget)
    assert win.highlight_title.text() == "MOVES LEFT"
    assert win.highlight_val.text() == "25"
    assert win.agent_combo.findData("lookahead-match3") >= 0
    assert win.agent_combo.findData("constraint-minesweeper") == -1
    assert win.prompt_variant_combo.findData("factored") >= 0
    assert win.prompt_variant_combo.findData("scored") >= 0

    assert win._game is not None
    legal = win._game.legal_actions()
    parsed = parse_swap_action(legal[0])
    assert parsed is not None
    (r1, c1), (r2, c2) = parsed

    win.board_widget.resize(420, 420)
    ox, oy, cell, _w, _h, _rect, _axis = win.board_widget._compute_layout()
    pt1 = QPointF(ox + (c1 + 0.5) * cell, oy + (r1 + 0.5) * cell)
    pt2 = QPointF(ox + (c2 + 0.5) * cell, oy + (r2 + 0.5) * cell)

    def _left_click(pt: QPointF) -> QMouseEvent:
        return QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            pt,
            pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )

    def _right_click(pt: QPointF) -> QMouseEvent:
        return QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            pt,
            pt,
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )

    # First click selects tile 1; right-click cancels selection
    win.board_widget.mousePressEvent(_left_click(pt1))
    assert win.board_widget._selected == (r1, c1)
    win.board_widget.mousePressEvent(_right_click(pt1))
    assert win.board_widget._selected is None

    # 2-click adjacent swap triggers a move and starts the swap/pop/fall animation
    win.board_widget.mousePressEvent(_left_click(pt1))
    win.board_widget.mousePressEvent(_left_click(pt2))
    assert win._game.turn == 1
    assert win.highlight_val.text() == "24"
    assert win._game.score >= 30
    assert win.board_widget.is_animating is True
    assert any(p.kind == "swap" for p in win.board_widget._phases)
    assert any(p.kind == "pop" for p in win.board_widget._phases)
    assert any(p.kind == "fall" for p in win.board_widget._phases)
    # Paint across every phase and wait for animation to settle
    win.board_widget.grab()
    assert _wait_until(app, lambda: not win.board_widget.is_animating, timeout_s=3.0)

    # Verify animation trace structure on engine state
    anim = win._game.get_state().metadata.get("animation")
    assert isinstance(anim, dict)
    assert isinstance(anim.get("waves"), list) and len(anim["waves"]) >= 1
    first_wave = anim["waves"][0]
    assert len(first_wave["cleared"]) >= 3
    assert any(item["from_row"] < 0 for item in first_wave["falls"])

    # Switch to lookahead-match3 and step once
    solver_idx = win.agent_combo.findData("lookahead-match3")
    win.agent_combo.setCurrentIndex(solver_idx)
    win.step_once()
    assert _wait_until(app, lambda: win._game is not None and win._game.turn == 1, timeout_s=2.0)

    # Verify Game Over overlay paints cleanly without errors
    end_game = GameMatch3(max_moves=1, seed=42)
    end_state = end_game.step(end_game.legal_actions()[0]).state
    assert end_state.is_over is True
    assert end_state.legal_actions == []
    win.board_widget.set_state(end_state)
    win.board_widget._finish_animation()
    win.board_widget.grab()

    win.close()
