"""Unit, deduction, solver, multi-planner, multimodal, and GUI tests for Minesweeper."""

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

from llm_game_bench.agents.llm import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAgent,
    DecisionRequest,
    DecisionResult,
    ImagePart,
    PredicateAnswer,
    PredicateQuestion,
)
from llm_game_bench.agents.llm.renderers import (
    render_minesweeper_board_image,
    render_minesweeper_board_png,
)
from llm_game_bench.agents.solvers import ConstraintMinesweeperAgent
from llm_game_bench.bootstrap import (
    build_default_prompt_registry,
    build_default_renderer_registry,
)
from llm_game_bench.core.runner import MatchRunner
from llm_game_bench.games.minesweeper import (
    GameMinesweeper,
    analyze_minesweeper,
    col_to_label,
    coord_to_label,
    label_to_col,
    parse_coord_label,
    split_coord_factors,
)
from llm_game_bench.gui.main_window import WorkbenchWindow
from llm_game_bench.gui.widgets import BoardMinesweeperWidget


def _wait_until(app: QApplication, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_minesweeper_coordinates_scale_beyond_26_columns():
    assert col_to_label(0) == "A"
    assert col_to_label(8) == "I"
    assert col_to_label(25) == "Z"
    assert col_to_label(26) == "AA"
    assert col_to_label(29) == "AD"
    assert label_to_col("AA") == 26
    assert label_to_col("AD") == 29
    assert coord_to_label(4, 4) == "E5"
    assert parse_coord_label("E5") == (4, 4)
    assert parse_coord_label("AD16") == (15, 29)
    assert split_coord_factors("E5") == ("E", "5")
    assert split_coord_factors("REVEAL_AD16") == ("AD", "16")


def test_minesweeper_preopened_deterministic_solvable_opening():
    g1 = GameMinesweeper()
    g2 = GameMinesweeper()
    s1 = g1.reset(seed=42)
    s2 = g2.reset(seed=42)

    assert g1.width == 9 and g1.height == 9 and g1.num_mines == 10
    assert s1.board == s2.board
    assert s1.metadata == s2.metadata
    # Opening move at E5 (4,4) is already revealed before turn 1; score & turn start at 0
    assert g1.turn == 0
    assert g1.score == 0
    assert g1.is_over() is False
    assert g1.revealed_clues[(4, 4)] == 0
    assert g1.safe_revealed >= 9
    assert g1.safe_left == g1.safe_total - g1.safe_revealed
    assert "E5" not in g1.legal_actions()
    assert len(g1.legal_actions()) == 81 - g1.safe_revealed

    # Turn 0 already has at least one logically guaranteed safe cell (no guessing needed)
    analysis = analyze_minesweeper(
        width=g1.width,
        height=g1.height,
        num_mines=g1.num_mines,
        revealed_clues=g1.revealed_clues,
    )
    assert analysis.safe_cells
    safe_coord = min(analysis.safe_cells)
    safe_label = coord_to_label(safe_coord[0], safe_coord[1])
    r1 = g1.step(safe_label)
    r2 = g2.step(safe_label)
    assert r1.state.board == r2.state.board
    assert r1.reward >= 10.0
    assert g1.score == int(r1.reward)
    assert g1.turn == 1
    assert safe_label not in g1.legal_actions()


def test_minesweeper_win_mine_death_blunder_and_allow_flags():
    # 1. Reveal-only win & blunder tracking
    game = GameMinesweeper(width=4, height=4, num_mines=1)
    # Single mine at D4 (3,3); pre-reveal everything except A1 (0,0) and D4 (3,3)
    pre_revealed = [
        (r, c)
        for r in range(4)
        for c in range(4)
        if (r, c) not in {(0, 0), (3, 3)}
    ]
    game.load_board(mines={(3, 3)}, revealed=pre_revealed)
    cloned = game.clone()

    # Winning move
    win_res = game.step("A1")
    assert win_res.done is True
    assert game.has_won() is True
    assert game.safe_left == 0

    # Hitting the mine on clone while A1 was guaranteed safe -> mine_blunder=True
    boom_res = cloned.step("D4")
    assert boom_res.done is True
    assert cloned.has_won() is False
    assert cloned.get_metrics()["hit_mine"] is True
    assert cloned.get_metrics()["mine_blunder"] is True
    assert boom_res.state.board[3][3] == "X"

    # 2. allow_flags=True exposes REVEAL_* and FLAG_* without changing core rules
    flag_game = GameMinesweeper(width=4, height=4, num_mines=1, allow_flags=True)
    flag_game.load_board(mines={(3, 3)}, revealed=[(0, 0)])
    assert "FLAG_D4" in flag_game.legal_actions()
    assert "REVEAL_D4" in flag_game.legal_actions()
    flag_game.step("FLAG_D4")
    assert (3, 3) in flag_game.flagged
    assert "REVEAL_D4" not in flag_game.legal_actions()
    with pytest.raises(ValueError, match="flagged"):
        flag_game.step("REVEAL_D4")
    flag_game.step("FLAG_D4")  # toggle off
    assert (3, 3) not in flag_game.flagged
    assert "REVEAL_D4" in flag_game.legal_actions()


def test_coupled_subset_deduction_and_constraint_solver():
    # Classic 1-2-1 coupled subset on row 1 (revealed row 1, hidden row 0):
    # Mines at (0,0) and (0,2), safe at (0,1) and (0,3)
    # Clues on row 1: (1,0)=1, (1,1)=2, (1,2)=1, (1,3)=1 -> actually let's test direct subset:
    # A = {(0,0), (0,1)} has 1 mine (from clue 1 at (1,0))
    # B = {(0,0), (0,1), (0,2)} has 1 mine (from clue 1 at (1,1)) -> (0,2) MUST be 100% safe!
    analysis = analyze_minesweeper(
        width=4,
        height=3,
        num_mines=1,
        revealed_clues={
            (1, 0): 1,
            (1, 1): 1,
            (2, 0): 0,
            (2, 1): 0,
            (2, 2): 0,
            (2, 3): 0,
            (1, 2): 0,
            (1, 3): 0,
            (0, 3): 0,
        },
    )
    assert (0, 2) in analysis.safe_cells
    assert analysis.mine_probabilities[(0, 2)] == 0.0

    # Every generated 9x9 (10 mines) board must be 100% logically solvable with zero forced guesses
    runner = MatchRunner(max_turns=100)
    solver = ConstraintMinesweeperAgent()
    for seed in range(20):
        summary = runner.run(GameMinesweeper(), solver, seed=seed)
        assert summary.won is True
        assert summary.game_metrics["forced_guesses"] == 0
        assert summary.game_metrics["mine_blunder"] is False
        assert summary.game_metrics["missed_safe_moves"] == 0


def test_minesweeper_all_four_prompt_variants_and_png_renderer():
    game = GameMinesweeper()
    state = game.reset(seed=42)

    # 1. PNG renderer produces compact labeled 288x288 PNG
    png_bytes = render_minesweeper_board_png(state, size=288)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) < 25_000
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == (288, 288)
        assert img.mode == "RGB"
    img_part = render_minesweeper_board_image(state, size=288, detail="low")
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

    # 3. factored (FactoredChoicePlanner: col + row) works even on 16x16 = 256 cells (>255)!
    big_game = GameMinesweeper(width=16, height=16, num_mines=40)
    big_game.reset(seed=7)
    assert len(big_game.action_space) == 256
    big_target = big_game.legal_actions()[0]
    big_col, big_row = split_coord_factors(big_target)
    factored_reqs: list[DecisionRequest] = []

    class _FactoredProvider:
        def decide(self, request: DecisionRequest) -> DecisionResult:
            factored_reqs.append(request)
            return DecisionResult(
                answers={
                    "col": ChoiceAnswer(
                        name="col",
                        choice=big_col,
                        confidence=0.8,
                        probabilities={big_col: 0.8, "H": 0.2},
                    ),
                    "row": ChoiceAnswer(
                        name="row",
                        choice=big_row,
                        confidence=0.9,
                        probabilities={big_row: 0.9, "8": 0.1},
                    ),
                },
                model=request.model,
                input_tokens=180,
                latency_ms=30.0,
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
    assert [q.name for q in factored_reqs[0].questions] == ["col", "row"]
    assert all(isinstance(q, ChoiceQuestion) and len(q.choices) == 16 for q in factored_reqs[0].questions)

    # 4. scored (ScoredCandidatePlanner: PredicateQuestion per candidate cell)
    scored_reqs: list[DecisionRequest] = []

    class _ScoredProvider:
        def decide(self, request: DecisionRequest) -> DecisionResult:
            scored_reqs.append(request)
            answers = {
                q.name: PredicateAnswer(
                    name=q.name,
                    probability=(0.95 if idx == 1 else 0.15),
                    confidence=0.95 if idx == 1 else 0.85,
                )
                for idx, q in enumerate(request.questions)
            }
            return DecisionResult(
                answers=answers,
                model=request.model,
                input_tokens=300,
                latency_ms=45.0,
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
    assert resp_s.action == legal[1]
    assert len(scored_reqs[0].questions) == len(legal)
    assert all(isinstance(q, PredicateQuestion) for q in scored_reqs[0].questions)

    # 5. scored-frontier (max P(safe)) & scored-frontier-mine (min P(mine))
    from llm_game_bench.agents.llm.prompts import minesweeper_frontier_candidates

    # Custom unrevealed board fallback still yields compact 9-cell opening set
    unopened = GameMinesweeper()
    unopened.load_board(mines={(0, 0)}, revealed=[])
    opening_cands = minesweeper_frontier_candidates(unopened, unopened.legal_actions())
    assert len(opening_cands) == 9
    assert "E5" in opening_cands

    # Standard reset board is already pre-opened -> frontier narrows immediately on turn 0
    frontier = minesweeper_frontier_candidates(game, legal)
    assert 0 < len(frontier) < len(legal)  # strictly narrows to frontier cells

    mine_reqs: list[DecisionRequest] = []

    class _MinMineProvider:
        def decide(self, request: DecisionRequest) -> DecisionResult:
            mine_reqs.append(request)
            answers = {
                q.name: PredicateAnswer(
                    name=q.name,
                    probability=(0.04 if idx == 2 else 0.85),
                    confidence=(0.96 if idx == 2 else 0.85),
                )
                for idx, q in enumerate(request.questions)
            }
            return DecisionResult(
                answers=answers,
                model=request.model,
                input_tokens=200,
                latency_ms=30.0,
            )

    mine_agent = DecisionAgent(
        provider_name="bifrost",
        model="gemini/gemini-decision-1",
        provider=_MinMineProvider(),
        prompt_registry=prompts,
        prompt_variant="scored-frontier-mine",
        action_space="legal",
    )
    resp_mine = mine_agent.select_action(game)
    assert resp_mine.action == frontier[2]
    assert len(mine_reqs[0].questions) == len(frontier)
    assert "contain a mine" in mine_reqs[0].questions[0].instructions
    assert resp_mine.reasoning is not None and resp_mine.reasoning.startswith("min |")


def test_minesweeper_gui_mouse_clicks_flags_and_solver(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="minesweeper",
        initial_agent="human",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    assert isinstance(win.board_widget, BoardMinesweeperWidget)
    assert win.highlight_title.text() == "SAFE LEFT"
    initial_safe_left = int(win.highlight_val.text())
    assert 0 < initial_safe_left < 71  # opening area is pre-revealed on reset
    assert win._game is not None and win._game.turn == 0 and win._game.score == 0
    assert win.agent_combo.findData("constraint-minesweeper") >= 0
    assert win.agent_combo.findData("expectimax-2048") == -1
    assert win.prompt_variant_combo.findData("factored") >= 0
    assert win.prompt_variant_combo.findData("scored") >= 0

    win.board_widget.resize(420, 420)
    ox, oy, cell, _w, _h, _rect, _axis = win.board_widget._compute_layout()
    # Pick a guaranteed-safe unrevealed cell on the pre-opened board
    assert isinstance(win._game, GameMinesweeper)
    analysis = analyze_minesweeper(
        width=win._game.width,
        height=win._game.height,
        num_mines=win._game.num_mines,
        revealed_clues=win._game.revealed_clues,
    )
    assert analysis.safe_cells
    target_r, target_c = min(analysis.safe_cells)
    center_target = QPointF(ox + (target_c + 0.5) * cell, oy + (target_r + 0.5) * cell)

    # Right-click places local visual flag on target -> left-click is safely ignored
    r_click = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        center_target,
        center_target,
        Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.board_widget.mousePressEvent(r_click)
    assert (target_r, target_c) in win.board_widget._local_flags

    l_click = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        center_target,
        center_target,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.board_widget.mousePressEvent(l_click)
    assert win._game is not None and win._game.turn == 0  # protected by local flag

    # Right-click again unflags target -> left-click reveals it cleanly
    win.board_widget.mousePressEvent(r_click)
    assert (target_r, target_c) not in win.board_widget._local_flags
    win.board_widget.mousePressEvent(l_click)
    assert win._game.turn == 1
    assert int(win.highlight_val.text()) < initial_safe_left

    # Switch to constraint-minesweeper and step once
    solver_idx = win.agent_combo.findData("constraint-minesweeper")
    win.agent_combo.setCurrentIndex(solver_idx)
    win.step_once()
    assert _wait_until(app, lambda: win._game is not None and win._game.turn == 1, timeout_s=2.0)

    win.close()
