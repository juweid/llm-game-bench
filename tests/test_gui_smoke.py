"""Headless offscreen smoke & regression tests for the PySide6 WorkbenchWindow."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QApplication

from llm_game_bench.agents.llm.config import DecisionModelPreset, LLMModelPreset
from llm_game_bench.gui.app import DARK_STYLESHEET
from llm_game_bench.gui.main_window import WorkbenchWindow


def _wait_until(app: QApplication, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_workbench_window_human_and_step(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="human",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    assert win._game is not None
    legal = win._game.legal_actions()
    assert legal

    # Simulate a human move
    win._handle_human_move(legal[0])
    assert win._game.turn == 1

    # Switch to Heuristic solver and verify single step runs cleanly
    idx = win.agent_combo.findData("heuristic-2048")
    assert idx >= 0
    win.agent_combo.setCurrentIndex(idx)
    win.step_once()
    assert _wait_until(app, lambda: win._game is not None and win._game.turn == 1)

    win.close()


def test_zero_delay_autoplay_does_not_stall(tmp_path: Path):
    """Regression test: delay=0 auto-play must never stall on QThread.isRunning()."""
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="expectimax-2048",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    win.save_logs_chk.setChecked(False)
    win.delay_slider.setValue(0)
    win.toggle_play_pause()

    assert _wait_until(
        app,
        lambda: win._game is not None and win._game.turn >= 15,
        timeout_s=5.0,
    )
    win.close()


def test_decision_agent_controls_and_model_selection(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="decision:openai:gpt-6-luna",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    assert win.agent_combo.currentData() == "decision"
    assert not win.provider_combo.isHidden()
    assert not win.model_combo.isHidden()
    assert not win.model_combo.isEditable()
    assert not win.action_space_combo.isHidden()
    assert not win.invalid_policy_combo.isHidden()
    assert not win.prompt_variant_combo.isHidden()
    assert win.prompt_variant_combo.findData("default") == -1
    assert win.prompt_variant_combo.currentData() == "minimal"
    assert win.prompt_variant_combo.findData("strategy") >= 0
    assert win.provider_combo.currentData() == "openai"
    assert win._agent is not None
    assert getattr(win._agent, "provider_name", None) == "openai"
    assert win._agent.model_name == "gpt-6-luna"

    # Switching prompt variant updates the active DecisionAgent's ContextBuilder
    strat_idx = win.prompt_variant_combo.findData("strategy")
    win.prompt_variant_combo.setCurrentIndex(strat_idx)
    assert getattr(win._agent.context_builder, "prompt_variant", None) == "strategy"

    # Switching provider to gemini refreshes the model dropdown to Gemini defaults
    gem_idx = win.provider_combo.findData("gemini")
    assert gem_idx >= 0
    win.provider_combo.setCurrentIndex(gem_idx)
    assert win.model_combo.currentText() == "gemini-decision-1"
    assert getattr(win._agent, "provider_name", None) == "gemini"

    # Switching back to human hides Decision Agent controls
    human_idx = win.agent_combo.findData("human")
    assert human_idx >= 0
    win.agent_combo.setCurrentIndex(human_idx)
    assert win.provider_combo.isHidden()
    assert win.model_combo.isHidden()
    assert win.prompt_variant_combo.isHidden()
    assert win._decision_obs_widget.isHidden()
    win.close()


def test_gui_disables_image_modes_for_text_only_model(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    presets = [
        DecisionModelPreset(
            alias="vision-model",
            display_name="Vision Model",
            provider="bifrost",
            model="acme/vision-1",
            supports_images=True,
        ),
        DecisionModelPreset(
            alias="text-only-model",
            display_name="Text-Only Model",
            provider="bifrost",
            model="acme/text-only-1",
            supports_images=False,
        ),
    ]
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="decision",
        initial_provider="bifrost",
        initial_model="acme/vision-1",
        initial_observation_mode="image",
        initial_image_detail="low",
        runs_dir=tmp_path,
        decision_presets=presets,
    )
    assert win.obs_mode_combo.currentData() == "image"
    assert win.image_detail_combo.isEnabled()
    assert win.image_detail_combo.currentData() == "low"
    assert getattr(win._agent.context_builder, "observation_mode", None) == "image"

    # Switch to the text-only model -> image modes disabled & selection snaps back to text
    text_model_idx = win.model_combo.findData("acme/text-only-1")
    assert text_model_idx >= 0
    win.model_combo.setCurrentIndex(text_model_idx)
    app.processEvents()

    assert win.obs_mode_combo.currentData() == "text"
    assert not win.image_detail_combo.isEnabled()
    assert getattr(win._agent.context_builder, "observation_mode", None) == "text"

    model_obj = win.obs_mode_combo.model()
    assert isinstance(model_obj, QStandardItemModel)
    img_idx = win.obs_mode_combo.findData("image")
    assert img_idx >= 0
    assert not model_obj.item(img_idx).isEnabled()
    assert "text-only" in win.obs_mode_combo.toolTip()
    win.close()


def test_switching_agents_does_not_resize_window(tmp_path: Path):
    """Regression test: revealing Decision Agent controls must not grow the window."""
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(DARK_STYLESHEET)
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="human",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    win.show()
    app.processEvents()
    initial_size = win.size()

    for agent_id in ("expectimax-2048", "decision", "llm", "human"):
        idx = win.agent_combo.findData(agent_id)
        assert idx >= 0
        win.agent_combo.setCurrentIndex(idx)
        app.processEvents()
        assert win.minimumSizeHint().width() <= 960
        assert win.minimumSizeHint().height() <= 660
        assert win.size() == initial_size

    # Also cycle all providers inside Decision Agent
    win.agent_combo.setCurrentIndex(win.agent_combo.findData("decision"))
    for p_idx in range(win.provider_combo.count()):
        win.provider_combo.setCurrentIndex(p_idx)
        app.processEvents()
        assert win.size() == initial_size

    win.close()


def test_gui_llm_agent_controls_and_reasoning_gating(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    llm_presets = [
        LLMModelPreset(
            alias="llm-reasoner",
            display_name="LLM (Reasoner)",
            provider="bifrost",
            model="acme/reasoner-1",
            supports_images=True,
            supports_reasoning=True,
            reasoning_efforts=("none", "low", "medium"),
        ),
        LLMModelPreset(
            alias="llm-plain",
            display_name="LLM (Plain)",
            provider="bifrost",
            model="acme/plain-1",
            supports_images=False,
            supports_reasoning=False,
        ),
    ]
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="llm",
        initial_provider="bifrost",
        initial_model="acme/reasoner-1",
        initial_reasoning_effort="low",
        initial_observation_mode="image",
        runs_dir=tmp_path,
        llm_presets=llm_presets,
    )
    assert win.agent_combo.currentData() == "llm"
    assert not win.reasoning_effort_combo.isHidden()
    assert win.reasoning_effort_combo.isEnabled()
    assert win.reasoning_effort_combo.currentData() == "low"
    assert win._agent is not None
    assert getattr(win._agent, "reasoning_effort", None) == "low"

    # Disallowed efforts (e.g. high, max) and ambiguous "Default" are omitted from the dropdown
    assert win.reasoning_effort_combo.findText("Default") == -1
    assert win.reasoning_effort_combo.findData(None) == -1
    assert win.reasoning_effort_combo.findData("low") >= 0
    assert win.reasoning_effort_combo.findData("high") == -1
    assert win.reasoning_effort_combo.findData("max") == -1

    # Switching to non-reasoning text-only LLM disables Effort and snaps Obs back to text
    plain_idx = win.model_combo.findData("acme/plain-1")
    assert plain_idx >= 0
    win.model_combo.setCurrentIndex(plain_idx)
    app.processEvents()

    assert not win.reasoning_effort_combo.isEnabled()
    assert win.reasoning_effort_combo.currentText() == "Not Supported"
    assert win.reasoning_effort_combo.currentData() is None
    assert win.obs_mode_combo.currentData() == "text"
    assert getattr(win._agent, "reasoning_effort", None) is None
    win.close()


def test_gui_loads_custom_and_disabled_providers_from_models_toml(tmp_path: Path, monkeypatch):
    toml_file = tmp_path / "models.toml"
    toml_file.write_text(
        """
[providers.foundry-eu]
display_name = "Foundry EU"
decision_api = "azure-decisions"
base_url_env = "FOUNDRY_EU_URL"
api_key_env = "FOUNDRY_EU_KEY"

[providers.openrouter]
display_name = "OpenRouter"
llm_api = "openai-responses"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[providers.openai]
enabled = false

[decision.eu-dec]
provider = "foundry-eu"
model = "Microsoft-Decision-1.1"
supports_images = true

[llm.or-llm]
provider = "openrouter"
model = "openai/gpt-5.4-mini"
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_GAME_BENCH_MODELS_FILE", str(toml_file))

    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="decision",
        initial_provider="foundry-eu",
        runs_dir=tmp_path,
    )
    dec_providers = [
        win.provider_combo.itemData(i) for i in range(win.provider_combo.count())
    ]
    assert dec_providers == ["foundry-eu"]
    assert win.provider_combo.currentData() == "foundry-eu"
    assert win.model_combo.currentData() == "Microsoft-Decision-1.1"

    # Switch to LLM Agent -> shows OpenRouter only, hides Decision-only Foundry EU & disabled openai
    llm_idx = win.agent_combo.findData("llm")
    assert llm_idx >= 0
    win.agent_combo.setCurrentIndex(llm_idx)
    app.processEvents()
    llm_providers = [
        win.provider_combo.itemData(i) for i in range(win.provider_combo.count())
    ]
    assert llm_providers == ["openrouter"]
    win.close()


def test_gui_switches_between_2048_and_generic_game_cleanly(tmp_path: Path):
    """Any new game works immediately in the GUI via GenericBoardWidget & GameUISpec."""
    from llm_game_bench.bootstrap import build_default_registry
    from llm_game_bench.core.game import Game
    from llm_game_bench.core.registry import GameSpec
    from llm_game_bench.core.types import GameState, MetricValue, StepResult
    from llm_game_bench.gui.widgets import Board2048Widget, GenericBoardWidget

    class CounterGame(Game[list[list[str]]]):
        name = "mini-counter"
        display_name = "Mini Counter"
        action_space = ("INC", "DOUBLE")

        def __init__(self) -> None:
            self._value = 1
            self._turn = 0

        def reset(self, seed: int | None = None) -> GameState[list[list[str]]]:
            self._value = 1
            self._turn = 0
            return self.get_state()

        def get_state(self) -> GameState[list[list[str]]]:
            done = self._turn >= 3
            return GameState(
                game=self.name,
                turn=self._turn,
                score=self._value,
                is_over=done,
                won=self._value >= 4,
                legal_actions=[] if done else list(self.action_space),
                board=[[f"v={self._value}", f"t={self._turn}"]],
                metadata={"value": self._value},
            )

        def legal_actions(self) -> list[str]:
            return [] if self._turn >= 3 else list(self.action_space)

        def step(self, action: str) -> StepResult[list[list[str]]]:
            prev = self._value
            self._value = self._value + 1 if action == "INC" else self._value * 2
            self._turn += 1
            state = self.get_state()
            return StepResult(state=state, reward=float(self._value - prev), done=state.is_over)

        def is_over(self) -> bool:
            return self._turn >= 3

        def has_won(self) -> bool:
            return self._value >= 4

        def get_metrics(self) -> dict[str, MetricValue]:
            return {"value": self._value}

        def format_observation(self, mode: str = "text", *, include_legal_actions: bool = True) -> str:
            return f"value={self._value}"

        def clone(self) -> CounterGame:
            c = CounterGame()
            c._value = self._value
            c._turn = self._turn
            return c

    reg = build_default_registry()
    reg.register_game(
        GameSpec(
            name=CounterGame.name,
            display_name=CounterGame.display_name,
            factory=CounterGame,
            description="Minimal test game without custom widget.",
        )
    )

    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="human",
        initial_seed=42,
        runs_dir=tmp_path,
        registry=reg,
    )
    assert isinstance(win.board_widget, Board2048Widget)
    assert win.highlight_title.text() == "MAX TILE"

    # Switch to the new game -> swaps to GenericBoardWidget, hides 2048-only agents, updates metric card
    counter_idx = win.game_combo.findData("mini-counter")
    assert counter_idx >= 0
    win.game_combo.setCurrentIndex(counter_idx)
    app.processEvents()

    assert isinstance(win.board_widget, GenericBoardWidget)
    assert win.highlight_title.text() == "LEGAL MOVES"
    assert win.highlight_val.text() == "2"
    assert win.agent_combo.findData("expectimax-2048") == -1
    assert win.agent_combo.findData("random") >= 0

    # Play human moves through the generic widget's move_requested signal
    win.board_widget.move_requested.emit("DOUBLE")
    assert win._game is not None and win._game.get_state().score == 2
    assert win.score_val.text() == "2"

    # Switch back to 2048 -> restores Board2048Widget & 2048-specific agents
    idx_2048 = win.game_combo.findData("2048")
    win.game_combo.setCurrentIndex(idx_2048)
    app.processEvents()
    assert isinstance(win.board_widget, Board2048Widget)
    assert win.highlight_title.text() == "MAX TILE"
    assert win.agent_combo.findData("expectimax-2048") >= 0
    win.close()


def test_gui_forfeit_closes_logger_and_play_starts_fresh_run(tmp_path: Path):
    from llm_game_bench.core.types import AgentResponse

    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="match3",
        initial_agent="random",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    assert win._logger is not None

    # Simulate an agent forfeit arriving from a worker
    win._on_worker_move_ready(
        win._generation_id,
        AgentResponse(action=None, forfeit=True, reasoning="Forfeited"),
    )
    assert win._run_finalized is True
    assert win._logger is None
    assert win.status_badge.text() == "Forfeited"
    assert win.status_badge.property("statusKind") == "error"
    assert not win.alert_banner.isHidden()
    assert "FORFEITED" in win.alert_banner.text()
    assert not win.step_btn.isEnabled()
    assert win.play_pause_btn.text() == "Restart"

    # Stepping a forfeited run is a safe no-op (never writes to a closed logger)
    prev_gen = win._generation_id
    win.step_once()
    assert win._move_in_flight is False
    assert win._generation_id == prev_gen

    # Pressing Play/Restart after a forfeit cleanly starts a new game with a fresh logger
    win.toggle_play_pause()
    assert win._generation_id == prev_gen + 1
    assert win._run_finalized is False
    assert win._logger is not None
    assert win.alert_banner.isHidden()
    assert win.step_btn.isEnabled()
    win._stop_ai()
    assert _wait_until(app, lambda: not win._move_in_flight, timeout_s=3.0)
    win.close()


def test_gui_move_delay_supports_up_to_5000ms_and_syncs_spinbox(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="random",
        initial_seed=42,
        runs_dir=tmp_path,
    )
    assert win.delay_slider.maximum() == 5000
    assert win.delay_spin.maximum() == 5000
    assert win.delay_slider.isEnabled()
    assert win.delay_spin.isEnabled()

    win.delay_slider.setValue(5000)
    assert win.delay_spin.value() == 5000

    win.delay_spin.setValue(3000)
    assert win.delay_slider.value() == 3000

    # Switching to human disables both delay controls
    human_idx = win.agent_combo.findData("human")
    assert human_idx >= 0
    win.agent_combo.setCurrentIndex(human_idx)
    assert not win.delay_slider.isEnabled()
    assert not win.delay_spin.isEnabled()
    win.close()


def test_gui_clears_error_banner_on_play_and_step(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = WorkbenchWindow(
        initial_game="2048",
        initial_agent="random",
        initial_seed=42,
        runs_dir=tmp_path,
    )

    # Simulate an agent error banner, then click Step -> banner clears immediately
    win._on_worker_failed(win._generation_id, "RateLimitError: 429")
    assert not win.alert_banner.isHidden()
    assert "429" in win.alert_banner.text()

    win.step_once()
    assert win.alert_banner.isHidden()
    assert win.alert_banner.text() == ""
    assert _wait_until(app, lambda: not win._move_in_flight, timeout_s=3.0)

    # Simulate another agent error banner, then click Play -> banner clears immediately
    win._on_worker_failed(win._generation_id, "RateLimitError: 429")
    assert not win.alert_banner.isHidden()

    win.toggle_play_pause()
    assert win.alert_banner.isHidden()
    assert win.alert_banner.text() == ""
    win._stop_ai()
    assert _wait_until(app, lambda: not win._move_in_flight, timeout_s=3.0)
    win.close()
