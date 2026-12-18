"""PySide6 desktop workbench window for playing and watching agents."""

from __future__ import annotations

import random
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeyEvent, QStandardItemModel
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from llm_game_bench.agents.llm.config import (
    DecisionModelPreset,
    LLMModelPreset,
    ProviderDefinition,
    default_decision_model,
    default_decision_provider,
    default_llm_model,
    default_llm_provider,
    load_decision_presets,
    load_llm_presets,
    load_providers,
    parse_agent_spec,
    resolve_llm_preset,
    resolve_preset_supports_images,
)
from llm_game_bench.agents.llm.context import IMAGE_OBSERVATION_MODES
from llm_game_bench.agents.llm.prompts import PromptRegistry
from llm_game_bench.agents.llm.providers import SUPPORTED_REASONING_EFFORTS
from llm_game_bench.agents.llm.renderers import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    RendererRegistry,
)

from llm_game_bench.benchmark.logger import JSONLRunLogger
from llm_game_bench.bootstrap import (
    build_default_prompt_registry,
    build_default_registry,
    build_default_renderer_registry,
)
from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.registry import Registry
from llm_game_bench.core.runner import apply_turn, build_run_summary, make_run_id
from llm_game_bench.core.types import AgentResponse, TurnRecord, utc_now_iso
from llm_game_bench.gui.widgets import (
    DEFAULT_GAME_UI_SPEC,
    BoardWidgetRegistry,
    GameBoardWidget,
    GameUISpec,
    build_default_ui_registry,
)
from llm_game_bench.gui.worker import AgentMoveWorker


def _configure_sidebar_combo(combo: QComboBox) -> QComboBox:
    """Prevent long item text in sidebar dropdowns from widening the window."""
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    combo.setMinimumContentsLength(14)
    combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    return combo


def _make_metric_card(title: str, initial: str = "0") -> tuple[QFrame, QLabel, QLabel]:
    card = QFrame()
    card.setObjectName("MetricCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(12, 8, 12, 8)
    layout.setSpacing(2)

    lbl_title = QLabel(title.upper())
    lbl_title.setObjectName("MetricTitle")
    lbl_value = QLabel(initial)
    lbl_value.setObjectName("MetricValue")
    layout.addWidget(lbl_title)
    layout.addWidget(lbl_value)
    return card, lbl_title, lbl_value


class WorkbenchWindow(QMainWindow):
    """Main desktop workbench for llm-game-bench."""

    def __init__(
        self,
        *,
        initial_game: str = "2048",
        initial_agent: str = "human",
        initial_seed: int = 42,
        initial_provider: str | None = None,
        initial_model: str | None = None,
        initial_prompt_variant: str = "minimal",
        initial_observation_mode: str = "text",
        initial_image_detail: str = DEFAULT_IMAGE_DETAIL,
        initial_image_size: int = DEFAULT_IMAGE_SIZE,
        initial_reasoning_effort: str | None = None,
        runs_dir: str | Path = "runs/gui",
        registry: Registry | None = None,
        ui_registry: BoardWidgetRegistry | None = None,
        prompt_registry: PromptRegistry | None = None,
        renderer_registry: RendererRegistry | None = None,
        decision_presets: list[DecisionModelPreset] | None = None,
        llm_presets: list[LLMModelPreset] | None = None,
        providers: list[ProviderDefinition] | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("llm-game-bench — Desktop Workbench")
        target_w, target_h = 1080, 720
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() > 0 and avail.height() > 0:
                target_w = min(target_w, max(820, avail.width() - 40))
                target_h = min(target_h, max(620, avail.height() - 60))
        self.resize(target_w, target_h)

        self._registry = registry or build_default_registry()
        self._runs_dir = Path(runs_dir)
        self._game: Game | None = None
        self._agent: Agent | None = None
        self._seed: int = initial_seed
        self._run_id: str = ""
        self._started_at: str = ""
        self._turns: list[TurnRecord] = []
        self._logger: JSONLRunLogger | None = None
        self._run_finalized: bool = False

        self._generation_id: int = 0
        self._move_in_flight: bool = False
        self._active_workers: set[AgentMoveWorker] = set()
        self._auto_playing: bool = False
        self._step_pending: bool = False
        self._human_turn_start: float = time.perf_counter()

        self._step_timer = QTimer(self)
        self._step_timer.setSingleShot(True)
        self._step_timer.timeout.connect(self._request_ai_move)

        self._thinking_started_at: float = 0.0
        self._thinking_timer = QTimer(self)
        self._thinking_timer.setInterval(500)
        self._thinking_timer.timeout.connect(self._update_thinking_elapsed)

        self._decision_presets: list[DecisionModelPreset] = (
            list(decision_presets)
            if decision_presets is not None
            else load_decision_presets()
        )
        self._llm_presets: list[LLMModelPreset] = (
            list(llm_presets) if llm_presets is not None else load_llm_presets()
        )
        self._providers: list[ProviderDefinition] = (
            list(providers) if providers is not None else load_providers()
        )
        self._prompt_registry = prompt_registry or build_default_prompt_registry()
        self._renderer_registry = renderer_registry or build_default_renderer_registry()
        self._ui_registry = ui_registry or build_default_ui_registry()
        self._ui_spec: GameUISpec = DEFAULT_GAME_UI_SPEC
        self._board_widgets: dict[str, GameBoardWidget] = {}
        self.board_widget: GameBoardWidget | None = None
        self._image_size: int = max(96, int(initial_image_size))
        self._build_ui()
        self._populate_selectors(
            initial_game=initial_game,
            initial_agent=initial_agent,
            initial_provider=initial_provider,
            initial_model=initial_model,
            initial_prompt_variant=initial_prompt_variant,
            initial_observation_mode=initial_observation_mode,
            initial_image_detail=initial_image_detail,
            initial_reasoning_effort=initial_reasoning_effort,
        )
        self.seed_spin.setValue(initial_seed)
        self.start_new_game()

    # ------------------------------------------------------------------ UI setup

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)

        # ---- Left Column: Header + Metrics + Board + Shortcuts ----
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        header_row = QHBoxLayout()
        self.title_label = QLabel("llm-game-bench")
        self.title_label.setObjectName("GameTitle")
        self.title_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.status_badge = QLabel("Ready")
        self.status_badge.setObjectName("StatusBadge")
        header_row.addWidget(self.title_label, stretch=1)
        header_row.addWidget(self.status_badge)
        left_col.addLayout(header_row)

        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(10)
        c_score, _, self.score_val = _make_metric_card("Score", "0")
        c_highlight, self.highlight_title, self.highlight_val = _make_metric_card("Legal Moves", "0")
        c_turn, _, self.turn_val = _make_metric_card("Turns", "0")
        c_lat, _, self.latency_val = _make_metric_card("Avg Latency", "0.0 ms")
        for card in (c_score, c_highlight, c_turn, c_lat):
            metrics_row.addWidget(card)
        left_col.addLayout(metrics_row)

        self.alert_banner = QLabel("")
        self.alert_banner.setObjectName("AlertBanner")
        self.alert_banner.setWordWrap(True)
        self.alert_banner.setVisible(False)
        left_col.addWidget(self.alert_banner)

        self._board_stack = QStackedWidget()
        self._board_stack.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        left_col.addWidget(self._board_stack, stretch=1)

        self.hint_label = QLabel(
            "Space: Play/Pause  •  N: Step  •  R: New Game"
        )
        self.hint_label.setObjectName("HintLabel")
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        left_col.addWidget(self.hint_label)

        main_layout.addLayout(left_col, stretch=3)

        # ---- Right Column: Match Config + Playback + Telemetry + Log ----
        right_panel = QWidget()
        right_col = QVBoxLayout(right_panel)
        right_col.setContentsMargins(0, 0, 2, 0)
        right_col.setSpacing(6)

        # Match Configuration
        cfg_box = QGroupBox("Match Setup")
        cfg_grid = QGridLayout(cfg_box)
        cfg_grid.setContentsMargins(8, 6, 8, 6)
        cfg_grid.setSpacing(5)
        cfg_grid.setColumnStretch(1, 1)

        cfg_grid.addWidget(QLabel("Game:"), 0, 0)
        self.game_combo = _configure_sidebar_combo(QComboBox())
        self.game_combo.currentIndexChanged.connect(self._on_game_changed)
        cfg_grid.addWidget(self.game_combo, 0, 1, 1, 2)

        cfg_grid.addWidget(QLabel("Agent:"), 1, 0)
        self.agent_combo = _configure_sidebar_combo(QComboBox())
        self.agent_combo.currentIndexChanged.connect(self._on_agent_changed)
        cfg_grid.addWidget(self.agent_combo, 1, 1, 1, 2)

        self.depth_label = QLabel("Solver Depth:")
        self.depth_combo = _configure_sidebar_combo(QComboBox())
        self.depth_combo.addItem("Auto (3–4)", userData=None)
        self.depth_combo.addItem("2 (Ultra Fast)", userData=2)
        self.depth_combo.addItem("3 (Fast)", userData=3)
        self.depth_combo.addItem("4 (Strong)", userData=4)
        self.depth_combo.addItem("5 (Deep)", userData=5)
        self.depth_combo.currentIndexChanged.connect(self._on_depth_changed)
        cfg_grid.addWidget(self.depth_label, 2, 0)
        cfg_grid.addWidget(self.depth_combo, 2, 1, 1, 2)

        # Model-based Agent controls (shared by Decision Agent & LLM Agent)
        self.provider_label = QLabel("Provider:")
        self.provider_combo = _configure_sidebar_combo(QComboBox())
        self.provider_combo.currentIndexChanged.connect(self._on_decision_provider_changed)
        cfg_grid.addWidget(self.provider_label, 3, 0)
        cfg_grid.addWidget(self.provider_combo, 3, 1, 1, 2)

        self.model_label = QLabel("Model:")
        self.model_combo = _configure_sidebar_combo(QComboBox())
        self.model_combo.setEditable(False)
        self.model_combo.currentIndexChanged.connect(self._on_decision_config_changed)
        cfg_grid.addWidget(self.model_label, 4, 0)
        cfg_grid.addWidget(self.model_combo, 4, 1, 1, 2)

        self.action_space_label = QLabel("Rules:")
        self.action_space_combo = _configure_sidebar_combo(QComboBox())
        self.action_space_combo.setMinimumContentsLength(9)
        self.action_space_combo.addItem("Legal Only", userData="legal")
        self.action_space_combo.addItem("All Moves", userData="all")
        self.action_space_combo.currentIndexChanged.connect(self._on_decision_config_changed)

        self.invalid_policy_label = QLabel("Invalid:")
        self.invalid_policy_combo = _configure_sidebar_combo(QComboBox())
        self.invalid_policy_combo.setMinimumContentsLength(9)
        self.invalid_policy_combo.addItem("Forfeit", userData="forfeit")
        self.invalid_policy_combo.addItem("Prob Fallback", userData="prob_fallback")
        self.invalid_policy_combo.addItem("Random Fallback", userData="random_fallback")
        self.invalid_policy_combo.currentIndexChanged.connect(self._on_decision_config_changed)

        rules_row = QHBoxLayout()
        rules_row.setContentsMargins(0, 0, 0, 0)
        rules_row.setSpacing(6)
        rules_row.addWidget(self.action_space_combo, stretch=1)
        rules_row.addWidget(self.invalid_policy_label)
        rules_row.addWidget(self.invalid_policy_combo, stretch=1)
        self._decision_rules_widget = QWidget()
        self._decision_rules_widget.setLayout(rules_row)
        cfg_grid.addWidget(self.action_space_label, 5, 0)
        cfg_grid.addWidget(self._decision_rules_widget, 5, 1, 1, 2)

        self.prompt_variant_label = QLabel("Prompt:")
        self.prompt_variant_combo = _configure_sidebar_combo(QComboBox())
        self.prompt_variant_combo.currentIndexChanged.connect(self._on_decision_config_changed)
        cfg_grid.addWidget(self.prompt_variant_label, 6, 0)
        cfg_grid.addWidget(self.prompt_variant_combo, 6, 1, 1, 2)

        self.obs_mode_label = QLabel("Obs:")
        self.obs_mode_combo = _configure_sidebar_combo(QComboBox())
        self.obs_mode_combo.setMinimumContentsLength(9)
        self.obs_mode_combo.addItem("Text", userData="text")
        self.obs_mode_combo.addItem("JSON", userData="json")
        self.obs_mode_combo.addItem("Image", userData="image")
        self.obs_mode_combo.currentIndexChanged.connect(self._on_obs_mode_changed)

        self.image_detail_label = QLabel("Detail:")
        self.image_detail_combo = _configure_sidebar_combo(QComboBox())
        self.image_detail_combo.setMinimumContentsLength(5)
        self.image_detail_combo.addItem("Low", userData="low")
        self.image_detail_combo.addItem("Auto", userData="auto")
        self.image_detail_combo.addItem("High", userData="high")
        self.image_detail_combo.currentIndexChanged.connect(self._on_decision_config_changed)

        obs_row = QHBoxLayout()
        obs_row.setContentsMargins(0, 0, 0, 0)
        obs_row.setSpacing(6)
        obs_row.addWidget(self.obs_mode_combo, stretch=1)
        obs_row.addWidget(self.image_detail_label)
        obs_row.addWidget(self.image_detail_combo, stretch=1)
        self._decision_obs_widget = QWidget()
        self._decision_obs_widget.setLayout(obs_row)
        cfg_grid.addWidget(self.obs_mode_label, 7, 0)
        cfg_grid.addWidget(self._decision_obs_widget, 7, 1, 1, 2)

        self.reasoning_effort_label = QLabel("Effort:")
        self.reasoning_effort_combo = _configure_sidebar_combo(QComboBox())
        effort_labels = {
            "none": "None",
            "minimal": "Minimal",
            "low": "Low",
            "medium": "Medium",
            "high": "High",
            "xhigh": "XHigh",
            "max": "Max",
        }
        for effort in SUPPORTED_REASONING_EFFORTS:
            self.reasoning_effort_combo.addItem(
                effort_labels.get(effort, effort.title()), userData=effort
            )
        self.reasoning_effort_combo.currentIndexChanged.connect(
            self._on_decision_config_changed
        )
        cfg_grid.addWidget(self.reasoning_effort_label, 8, 0)
        cfg_grid.addWidget(self.reasoning_effort_combo, 8, 1, 1, 2)

        cfg_grid.addWidget(QLabel("Seed:"), 9, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999_999_999)
        cfg_grid.addWidget(self.seed_spin, 9, 1)

        self.rand_seed_btn = QPushButton("Random")
        self.rand_seed_btn.clicked.connect(self._randomize_seed)
        cfg_grid.addWidget(self.rand_seed_btn, 9, 2)

        self.save_logs_chk = QCheckBox("Save JSONL logs to runs/gui/")
        self.save_logs_chk.setChecked(True)
        cfg_grid.addWidget(self.save_logs_chk, 10, 0, 1, 3)

        self.new_game_btn = QPushButton("New Game")
        self.new_game_btn.setObjectName("PrimaryButton")
        self.new_game_btn.clicked.connect(self.start_new_game)
        cfg_grid.addWidget(self.new_game_btn, 11, 0, 1, 3)

        right_col.addWidget(cfg_box)

        # AI Playback Controls
        play_box = QGroupBox("Agent Playback")
        play_layout = QVBoxLayout(play_box)
        play_layout.setContentsMargins(8, 8, 8, 8)
        play_layout.setSpacing(6)

        btn_row = QHBoxLayout()
        self.play_pause_btn = QPushButton("Play")
        self.play_pause_btn.setObjectName("AccentButton")
        self.play_pause_btn.clicked.connect(self.toggle_play_pause)
        self.step_btn = QPushButton("Step")
        self.step_btn.clicked.connect(self.step_once)
        btn_row.addWidget(self.play_pause_btn)
        btn_row.addWidget(self.step_btn)
        play_layout.addLayout(btn_row)

        speed_row = QHBoxLayout()
        self.delay_label = QLabel("Move Delay:")
        self.delay_slider = QSlider(Qt.Orientation.Horizontal)
        self.delay_slider.setRange(0, 5000)
        self.delay_slider.setSingleStep(50)
        self.delay_slider.setPageStep(250)
        self.delay_slider.setValue(120)

        self.delay_spin = QSpinBox()
        self.delay_spin.setRange(0, 5000)
        self.delay_spin.setSingleStep(100)
        self.delay_spin.setSuffix(" ms")
        self.delay_spin.setValue(120)
        self.delay_spin.setMinimumWidth(88)

        self.delay_slider.valueChanged.connect(self.delay_spin.setValue)
        self.delay_spin.valueChanged.connect(self.delay_slider.setValue)

        speed_row.addWidget(self.delay_label)
        speed_row.addWidget(self.delay_slider, stretch=1)
        speed_row.addWidget(self.delay_spin)
        play_layout.addLayout(speed_row)

        right_col.addWidget(play_box)

        # Telemetry Panel
        tel_box = QGroupBox("Live Telemetry")
        tel_grid = QGridLayout(tel_box)
        tel_grid.setContentsMargins(8, 8, 8, 8)
        tel_grid.setSpacing(4)
        tel_grid.setColumnStretch(1, 1)

        self.tel_last_move = QLabel("—")
        self.tel_last_move.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.tel_tokens = QLabel("0 in / 0 out")
        self.tel_invalid = QLabel("0")
        self.tel_run_dir = QLabel("—")
        self.tel_run_dir.setWordWrap(False)
        self.tel_run_dir.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.tel_run_dir.setObjectName("MutedLabel")

        tel_grid.addWidget(QLabel("Last Move:"), 0, 0)
        tel_grid.addWidget(self.tel_last_move, 0, 1)
        tel_grid.addWidget(QLabel("Tokens:"), 1, 0)
        tel_grid.addWidget(self.tel_tokens, 1, 1)
        tel_grid.addWidget(QLabel("Invalid Moves:"), 2, 0)
        tel_grid.addWidget(self.tel_invalid, 2, 1)
        tel_grid.addWidget(QLabel("Log Path:"), 3, 0)
        tel_grid.addWidget(self.tel_run_dir, 3, 1)

        right_col.addWidget(tel_box)

        # Turn & Reasoning Log
        log_box = QGroupBox("Turn & Agent Reasoning Log")
        log_layout = QVBoxLayout(log_box)
        log_layout.setContentsMargins(8, 8, 8, 8)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        self.log_view.setMinimumHeight(72)
        self.log_view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self.log_view.setObjectName("LogView")
        log_layout.addWidget(self.log_view)
        right_col.addWidget(log_box, stretch=1)

        # Frameless scroll container ensures the sidebar never forces the window
        # taller than the user's screen when switching to agents with extra options.
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(360)
        right_scroll.setMaximumWidth(450)
        right_scroll.setWidget(right_panel)
        main_layout.addWidget(right_scroll)

    def _populate_providers_for_agent(
        self, agent_name: str, *, selected_provider: str | None = None
    ) -> None:
        is_llm = agent_name == "llm"
        available = [
            p
            for p in self._providers
            if (p.llm_api is not None if is_llm else p.decision_api is not None)
        ]
        available_names = [p.name for p in available]
        current = selected_provider or self.provider_combo.currentData()
        default_prov = default_llm_provider() if is_llm else default_decision_provider()
        if current in available_names:
            target = current
        elif default_prov in available_names:
            target = default_prov
        else:
            target = available_names[0] if available_names else ""

        self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        for prov in available:
            self.provider_combo.addItem(prov.display_name, userData=prov.name)
        if target:
            idx = self.provider_combo.findData(target)
            if idx >= 0:
                self.provider_combo.setCurrentIndex(idx)
        self.provider_combo.blockSignals(False)

    def _populate_models_for_provider(
        self,
        provider: str,
        *,
        agent_name: str | None = None,
        selected_model: str | None = None,
    ) -> None:
        active_agent = agent_name or self.agent_combo.currentData() or "decision"
        is_llm = active_agent == "llm"
        presets = self._llm_presets if is_llm else self._decision_presets

        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        seen_models: list[str] = []
        for preset in presets:
            if preset.provider == provider and preset.model not in seen_models:
                self.model_combo.addItem(preset.model, userData=preset.model)
                seen_models.append(preset.model)
        fallback_default = (
            default_llm_model(provider) if is_llm else default_decision_model(provider)
        )
        target = selected_model or fallback_default
        if target:
            if target not in seen_models:
                self.model_combo.addItem(target, userData=target)
                seen_models.append(target)
            idx = self.model_combo.findData(target)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        if not seen_models:
            section = "[llm.<alias>]" if is_llm else "[decision.<alias>]"
            self.model_combo.addItem(f"(No models configured — add {section} in models.toml)", userData="")
            self.model_combo.setEnabled(False)
        else:
            self.model_combo.setEnabled(True)
        self.model_combo.blockSignals(False)

    def _populate_prompt_variants_for_game(
        self,
        game_name: str,
        *,
        selected_variant: str | None = None,
    ) -> None:
        self.prompt_variant_combo.blockSignals(True)
        self.prompt_variant_combo.clear()
        variants = self._prompt_registry.list_variants(game_name)
        named = [v for v in variants if v != "default"]
        display_variants = named if named else ["minimal"]
        # Put "minimal" first for clean UX, followed by other named variants alphabetically
        ordered = (["minimal"] if "minimal" in display_variants else []) + [
            v for v in display_variants if v != "minimal"
        ]
        for variant in ordered:
            self.prompt_variant_combo.addItem(variant, userData=variant)
        target = "minimal" if selected_variant == "default" else selected_variant
        if target:
            idx = self.prompt_variant_combo.findData(target)
            if idx >= 0:
                self.prompt_variant_combo.setCurrentIndex(idx)
        self.prompt_variant_combo.blockSignals(False)

    def _current_game_name(self) -> str:
        data = self.game_combo.currentData()
        if isinstance(data, str) and data:
            return data
        games = self._registry.list_games()
        return games[0].name if games else "2048"

    def _activate_game_ui(self, game_name: str) -> GameBoardWidget:
        spec = self._ui_registry.get(game_name)
        self._ui_spec = spec

        widget = self._board_widgets.get(game_name)
        if widget is None:
            widget = spec.widget_factory()
            widget.move_requested.connect(self._handle_human_move)
            self._board_widgets[game_name] = widget
            self._board_stack.addWidget(widget)

        self._board_stack.setCurrentWidget(widget)
        self.board_widget = widget

        if spec.highlight_metric is not None:
            self.highlight_title.setText(spec.highlight_metric[1].upper())
        else:
            self.highlight_title.setText("LEGAL MOVES")

        self.hint_label.setText(
            f"{spec.controls_hint}  •  Space: Play/Pause  •  N: Step  •  R: New Game"
        )
        return widget

    def _format_highlight_metric(self, state, *, metrics: dict | None = None) -> str:
        if self._ui_spec.highlight_metric is None:
            return str(len(state.legal_actions))
        key, _label = self._ui_spec.highlight_metric
        source = metrics if metrics is not None else (
            self._game.get_metrics() if self._game is not None else {}
        )
        if key in source:
            return str(source[key])
        if state.metadata and key in state.metadata:
            return str(state.metadata[key])
        return "—"

    def _sync_observation_capabilities(self, *, agent_name: str | None = None) -> None:
        """Enable/disable image, invalid-policy, and reasoning controls per active model."""
        active_agent = agent_name or self.agent_combo.currentData() or "decision"
        is_llm = active_agent == "llm"
        game_name = self._current_game_name()
        default_prov = default_llm_provider() if is_llm else default_decision_provider()
        provider_name = self.provider_combo.currentData() or default_prov
        selected_model = str(self.model_combo.currentData() or "").strip()
        model_text = selected_model or (
            default_llm_model(provider_name) if is_llm else default_decision_model(provider_name)
        )

        # 1. Image observation capability gating
        game_supports_images = self._renderer_registry.supports(game_name)
        presets = self._llm_presets if is_llm else self._decision_presets
        model_supports_images = (
            resolve_preset_supports_images(presets, provider_name, model_text)
            if model_text
            else None
        )
        images_allowed = game_supports_images and (model_supports_images is not False)

        obs_model_obj = self.obs_mode_combo.model()
        if isinstance(obs_model_obj, QStandardItemModel):
            for idx in range(self.obs_mode_combo.count()):
                mode = self.obs_mode_combo.itemData(idx)
                item = obs_model_obj.item(idx)
                if item is not None:
                    item.setEnabled(
                        images_allowed if mode in IMAGE_OBSERVATION_MODES else True
                    )

        if not images_allowed and self.obs_mode_combo.currentData() in IMAGE_OBSERVATION_MODES:
            self.obs_mode_combo.blockSignals(True)
            text_idx = self.obs_mode_combo.findData("text")
            if text_idx >= 0:
                self.obs_mode_combo.setCurrentIndex(text_idx)
            self.obs_mode_combo.blockSignals(False)

        if not game_supports_images:
            self.obs_mode_combo.setToolTip(
                f"Game '{game_name}' does not have an image renderer registered."
            )
        elif model_supports_images is False:
            self.obs_mode_combo.setToolTip(
                f"Model '{model_text}' is marked text-only "
                "(supports_images = false in models.toml)."
            )
        else:
            self.obs_mode_combo.setToolTip("")

        is_image_mode = self.obs_mode_combo.currentData() in IMAGE_OBSERVATION_MODES
        self.image_detail_combo.setEnabled(is_image_mode)

        # 2. Invalid fallback policy gating (`prob_fallback` applies only to Decision Models)
        inv_model_obj = self.invalid_policy_combo.model()
        if isinstance(inv_model_obj, QStandardItemModel):
            for idx in range(self.invalid_policy_combo.count()):
                policy = self.invalid_policy_combo.itemData(idx)
                item = inv_model_obj.item(idx)
                if item is not None:
                    item.setEnabled(not is_llm if policy == "prob_fallback" else True)
        if is_llm and self.invalid_policy_combo.currentData() == "prob_fallback":
            self.invalid_policy_combo.blockSignals(True)
            forfeit_idx = self.invalid_policy_combo.findData("forfeit")
            if forfeit_idx >= 0:
                self.invalid_policy_combo.setCurrentIndex(forfeit_idx)
            self.invalid_policy_combo.blockSignals(False)

        # 3. Reasoning effort capability gating (LLM Agent only)
        if is_llm:
            llm_preset = (
                resolve_llm_preset(self._llm_presets, provider_name, model_text)
                if model_text
                else None
            )
            supports_reasoning = (
                llm_preset.supports_reasoning if llm_preset is not None else None
            )
            allowed_efforts = (
                llm_preset.reasoning_efforts
                if llm_preset is not None and llm_preset.reasoning_efforts
                else SUPPORTED_REASONING_EFFORTS
            )
            effort_labels = {
                "none": "None",
                "minimal": "Minimal",
                "low": "Low",
                "medium": "Medium",
                "high": "High",
                "xhigh": "XHigh",
                "max": "Max",
            }
            cur_effort = self.reasoning_effort_combo.currentData()
            self.reasoning_effort_combo.blockSignals(True)
            self.reasoning_effort_combo.clear()
            if supports_reasoning is False:
                self.reasoning_effort_combo.addItem("Not Supported", userData=None)
                self.reasoning_effort_combo.setCurrentIndex(0)
                self.reasoning_effort_combo.setEnabled(False)
                self.reasoning_effort_combo.setToolTip(
                    f"Model '{model_text}' is configured without reasoning effort "
                    "(supports_reasoning = false in models.toml)."
                )
            else:
                for effort_val in allowed_efforts:
                    self.reasoning_effort_combo.addItem(
                        effort_labels.get(effort_val, effort_val.title()),
                        userData=effort_val,
                    )
                restore_idx = self.reasoning_effort_combo.findData(cur_effort)
                self.reasoning_effort_combo.setCurrentIndex(
                    restore_idx if restore_idx >= 0 else 0
                )
                self.reasoning_effort_combo.setEnabled(True)
                self.reasoning_effort_combo.setToolTip("")
            self.reasoning_effort_combo.blockSignals(False)

    def _populate_selectors(
        self,
        *,
        initial_game: str,
        initial_agent: str,
        initial_provider: str | None = None,
        initial_model: str | None = None,
        initial_prompt_variant: str = "minimal",
        initial_observation_mode: str = "text",
        initial_image_detail: str = DEFAULT_IMAGE_DETAIL,
        initial_reasoning_effort: str | None = None,
    ) -> None:
        self.game_combo.blockSignals(True)
        self.game_combo.clear()
        for spec in self._registry.list_games():
            self.game_combo.addItem(spec.display_name, userData=spec.name)
        idx = self.game_combo.findData(initial_game)
        if idx >= 0:
            self.game_combo.setCurrentIndex(idx)
        self.game_combo.blockSignals(False)

        # Populate Decision / LLM Provider + Model presets from CLI spec or defaults
        resolved_agent, parsed_kwargs = parse_agent_spec(initial_agent)
        selected_provider = initial_provider or parsed_kwargs.get("provider_name")
        selected_model = initial_model or parsed_kwargs.get("model")
        if resolved_agent not in ("decision", "llm"):
            for preset in self._decision_presets:
                if preset.alias == resolved_agent:
                    resolved_agent = "decision"
                    selected_provider = selected_provider or preset.provider
                    selected_model = selected_model or preset.model
                    break
        if resolved_agent not in ("decision", "llm"):
            for preset in self._llm_presets:
                if preset.alias == resolved_agent:
                    resolved_agent = "llm"
                    selected_provider = selected_provider or preset.provider
                    selected_model = selected_model or preset.model
                    break

        target_kind = "llm" if resolved_agent == "llm" else "decision"
        self._populate_providers_for_agent(target_kind, selected_provider=selected_provider)
        resolved_provider = self.provider_combo.currentData() or (
            default_llm_provider() if target_kind == "llm" else default_decision_provider()
        )

        self._populate_models_for_provider(
            resolved_provider,
            agent_name=target_kind,
            selected_model=selected_model,
        )
        self._populate_prompt_variants_for_game(
            self.game_combo.currentData() or initial_game,
            selected_variant=initial_prompt_variant,
        )
        self.obs_mode_combo.blockSignals(True)
        obs_idx = self.obs_mode_combo.findData(initial_observation_mode)
        if obs_idx >= 0:
            self.obs_mode_combo.setCurrentIndex(obs_idx)
        self.obs_mode_combo.blockSignals(False)

        self.image_detail_combo.blockSignals(True)
        det_idx = self.image_detail_combo.findData(initial_image_detail)
        if det_idx >= 0:
            self.image_detail_combo.setCurrentIndex(det_idx)
        self.image_detail_combo.blockSignals(False)

        self.reasoning_effort_combo.blockSignals(True)
        eff_idx = (
            self.reasoning_effort_combo.findData(initial_reasoning_effort)
            if initial_reasoning_effort is not None
            else -1
        )
        self.reasoning_effort_combo.setCurrentIndex(eff_idx if eff_idx >= 0 else 0)
        self.reasoning_effort_combo.blockSignals(False)

        self._refresh_agents_for_game(preferred_agent=resolved_agent)
        self._sync_observation_capabilities(agent_name=target_kind)

    def _refresh_agents_for_game(self, preferred_agent: str | None = None) -> None:
        game_name = self.game_combo.currentData()
        self.agent_combo.blockSignals(True)
        self.agent_combo.clear()
        for spec in self._registry.list_agents(game_name, include_presets=False):
            self.agent_combo.addItem(spec.display_name, userData=spec.name)
        if preferred_agent is not None:
            idx = self.agent_combo.findData(preferred_agent)
            if idx >= 0:
                self.agent_combo.setCurrentIndex(idx)
        self.agent_combo.blockSignals(False)

    # ------------------------------------------------------------------ Match lifecycle

    def _on_game_changed(self) -> None:
        game_name = self._current_game_name()
        self._populate_prompt_variants_for_game(game_name)
        self._refresh_agents_for_game()
        self._sync_observation_capabilities()
        self.start_new_game()

    def _on_agent_changed(self) -> None:
        agent_name = self.agent_combo.currentData() or "human"
        if agent_name in ("decision", "llm"):
            self._populate_providers_for_agent(agent_name)
            provider = self.provider_combo.currentData() or (
                default_llm_provider() if agent_name == "llm" else default_decision_provider()
            )
            self._populate_models_for_provider(provider, agent_name=agent_name)
            self._sync_observation_capabilities(agent_name=agent_name)
        self.start_new_game()

    def _on_depth_changed(self) -> None:
        if self._agent is not None and hasattr(self._agent, "fixed_depth"):
            self._agent.fixed_depth = self.depth_combo.currentData()

    def _on_decision_provider_changed(self) -> None:
        agent_name = self.agent_combo.currentData() or "decision"
        default_prov = (
            default_llm_provider() if agent_name == "llm" else default_decision_provider()
        )
        provider = self.provider_combo.currentData() or default_prov
        self._populate_models_for_provider(provider, agent_name=agent_name)
        self._sync_observation_capabilities(agent_name=agent_name)
        if agent_name in ("decision", "llm"):
            self.start_new_game()

    def _on_obs_mode_changed(self) -> None:
        self._sync_observation_capabilities()
        if self.agent_combo.currentData() in ("decision", "llm"):
            self.start_new_game()

    def _on_decision_config_changed(self) -> None:
        self._sync_observation_capabilities()
        if self.agent_combo.currentData() in ("decision", "llm"):
            self.start_new_game()

    def _randomize_seed(self) -> None:
        self.seed_spin.setValue(random.randint(0, 999_999))
        self.start_new_game()

    def _stop_ai(self) -> None:
        self._auto_playing = False
        self._step_pending = False
        self._step_timer.stop()
        self._thinking_timer.stop()
        if not self._run_finalized:
            self.play_pause_btn.setText("Play")

    def _close_logger(self) -> None:
        if self._logger is not None:
            self._logger.close()
            self._logger = None

    def start_new_game(self) -> None:
        self._stop_ai()
        self._close_logger()
        self._generation_id += 1
        self._move_in_flight = False
        self._run_finalized = False
        self._clear_alert()
        self.play_pause_btn.setText("Play")

        game_name = self._current_game_name()
        agent_name = self.agent_combo.currentData() or "human"
        self._seed = self.seed_spin.value()

        self._activate_game_ui(game_name)
        if self.board_widget is not None:
            self.board_widget.on_new_game()
        self._game = self._registry.create_game(game_name)
        state = self._game.reset(seed=self._seed)

        is_expectimax = agent_name == "expectimax-2048"
        self.depth_label.setVisible(is_expectimax)
        self.depth_combo.setVisible(is_expectimax)

        is_decision = agent_name == "decision"
        is_llm = agent_name == "llm"
        is_model_agent = is_decision or is_llm
        for widget in (
            self.provider_label,
            self.provider_combo,
            self.model_label,
            self.model_combo,
            self.action_space_label,
            self._decision_rules_widget,
            self.prompt_variant_label,
            self.prompt_variant_combo,
            self.obs_mode_label,
            self._decision_obs_widget,
        ):
            widget.setVisible(is_model_agent)
        self.reasoning_effort_label.setVisible(is_llm)
        self.reasoning_effort_combo.setVisible(is_llm)

        agent_kwargs = {}
        missing_model = False
        if is_expectimax:
            agent_kwargs["depth"] = self.depth_combo.currentData()
        elif is_decision:
            self._sync_observation_capabilities(agent_name="decision")
            provider_name = self.provider_combo.currentData() or default_decision_provider()
            selected_model = str(self.model_combo.currentData() or "").strip()
            model_text = selected_model or default_decision_model(provider_name)
            supports_images = resolve_preset_supports_images(
                self._decision_presets, provider_name, model_text
            )
            agent_kwargs["provider_name"] = provider_name
            agent_kwargs["model"] = model_text
            agent_kwargs["action_space"] = self.action_space_combo.currentData() or "legal"
            agent_kwargs["on_invalid_exhausted"] = (
                self.invalid_policy_combo.currentData() or "forfeit"
            )
            agent_kwargs["prompt_variant"] = (
                self.prompt_variant_combo.currentData() or "minimal"
            )
            agent_kwargs["observation_mode"] = self.obs_mode_combo.currentData() or "text"
            agent_kwargs["image_detail"] = (
                self.image_detail_combo.currentData() or DEFAULT_IMAGE_DETAIL
            )
            agent_kwargs["image_size"] = self._image_size
            agent_kwargs["supports_images"] = supports_images
        elif is_llm:
            self._sync_observation_capabilities(agent_name="llm")
            provider_name = self.provider_combo.currentData() or default_llm_provider()
            selected_model = str(self.model_combo.currentData() or "").strip()
            model_text = selected_model or default_llm_model(provider_name)
            if not model_text:
                missing_model = True
            else:
                llm_preset = resolve_llm_preset(
                    self._llm_presets, provider_name, model_text
                )
                agent_kwargs["provider_name"] = provider_name
                agent_kwargs["model"] = model_text
                agent_kwargs["action_space"] = (
                    self.action_space_combo.currentData() or "legal"
                )
                inv_policy = self.invalid_policy_combo.currentData() or "forfeit"
                agent_kwargs["on_invalid_exhausted"] = (
                    "random_fallback" if inv_policy == "random_fallback" else "forfeit"
                )
                agent_kwargs["prompt_variant"] = (
                    self.prompt_variant_combo.currentData() or "minimal"
                )
                agent_kwargs["observation_mode"] = self.obs_mode_combo.currentData() or "text"
                agent_kwargs["image_detail"] = (
                    self.image_detail_combo.currentData() or DEFAULT_IMAGE_DETAIL
                )
                agent_kwargs["image_size"] = self._image_size
                agent_kwargs["reasoning_effort"] = self.reasoning_effort_combo.currentData()
                if llm_preset is not None:
                    agent_kwargs["supports_images"] = llm_preset.supports_images
                    agent_kwargs["supports_reasoning"] = llm_preset.supports_reasoning
                    agent_kwargs["allowed_reasoning_efforts"] = llm_preset.reasoning_efforts
                    agent_kwargs["structured_output"] = llm_preset.supports_structured_output

        if missing_model:
            self._agent = None
            self._turns = []
            self._run_finalized = False
            self.title_label.setText(f"{self._game.display_name} — LLM Agent (No Model)")
            self.log_view.clear()
            self.log_view.appendPlainText(
                "No LLM model configured for this provider. Add a `[llm.<alias>]` entry in models.toml."
            )
            self.play_pause_btn.setEnabled(False)
            self.step_btn.setEnabled(False)
            self.delay_slider.setEnabled(False)
            self.delay_spin.setEnabled(False)
            self.tel_last_move.setText("—")
            self.tel_tokens.setText("0 in / 0 out")
            self.tel_invalid.setText("0")
            self.tel_run_dir.setText("—")
            self._set_status("No LLM Model Configured", kind="error")
            if self.board_widget is not None:
                self.board_widget.set_human_mode(False)
            self._update_display(state)
            return

        self._agent = self._registry.create_agent(agent_name, **agent_kwargs)
        self._agent.on_game_start(self._game.name, self._seed)

        self._run_id = make_run_id(
            self._game.name,
            self._agent.name,
            self._seed,
            model_name=self._agent.model_name,
        )
        self._started_at = utc_now_iso()
        self._turns = []
        self._run_finalized = False
        self._human_turn_start = time.perf_counter()

        if self.save_logs_chk.isChecked():
            self._logger = JSONLRunLogger(self._runs_dir)
            self._logger.start_run(self._run_id, self._game.name, self._agent.name, self._seed)
            run_dir_str = str(self._logger.run_dir)
            self.tel_run_dir.setText(self._logger.run_dir.name)
            self.tel_run_dir.setToolTip(run_dir_str)
        else:
            self._logger = None
            self.tel_run_dir.setText("Logging disabled")
            self.tel_run_dir.setToolTip("")

        self.title_label.setText(f"{self._game.display_name} — {self._agent.display_name}")
        self.log_view.clear()
        provider_attr = getattr(self._agent, "provider_name", None)
        provider_part = f" | provider={provider_attr}" if provider_attr else ""
        model_part = f" | model={self._agent.model_name}" if self._agent.model_name else ""
        self.log_view.appendPlainText(
            f"Started {self._game.name} | agent={self._agent.name}{provider_part}{model_part} | seed={self._seed}"
        )

        is_human = self._agent.is_human
        self.play_pause_btn.setEnabled(not is_human)
        self.step_btn.setEnabled(not is_human)
        self.delay_slider.setEnabled(not is_human)
        self.delay_spin.setEnabled(not is_human)

        self.tel_last_move.setText("—")
        self.tel_tokens.setText("0 in / 0 out")
        self.tel_invalid.setText("0")
        self._set_status(
            self._ui_spec.human_turn_status if is_human else "Paused (Press Play or Step)",
            kind="idle",
        )
        if self.board_widget is not None:
            self.board_widget.set_human_mode(is_human)
        self._update_display(state)
        if self.board_widget is not None:
            self.board_widget.setFocus()

    def _set_status(self, text: str, *, kind: str = "idle") -> None:
        self.status_badge.setText(text)
        if self.status_badge.property("statusKind") != kind:
            self.status_badge.setProperty("statusKind", kind)
            style = self.status_badge.style()
            if style is not None:
                style.unpolish(self.status_badge)
                style.polish(self.status_badge)
            self.status_badge.update()

    def _show_alert(self, text: str) -> None:
        self.alert_banner.setText(text)
        self.alert_banner.setVisible(True)

    def _clear_alert(self) -> None:
        self.alert_banner.setVisible(False)
        self.alert_banner.setText("")

    def _update_thinking_elapsed(self) -> None:
        if not self._move_in_flight:
            self._thinking_timer.stop()
            return
        elapsed_s = int(time.perf_counter() - self._thinking_started_at)
        if elapsed_s >= 1:
            self._set_status(f"Thinking... ({elapsed_s}s)", kind="thinking")

    def _update_display(self, state) -> None:
        if self.board_widget is not None:
            self.board_widget.set_state(state)
        self.score_val.setText(f"{state.score:,}")
        self.highlight_val.setText(self._format_highlight_metric(state))
        self.turn_val.setText(str(state.turn))
        if self._turns:
            avg_ms = sum(t.latency_ms for t in self._turns) / len(self._turns)
            self.latency_val.setText(f"{avg_ms:.1f} ms")
        else:
            self.latency_val.setText("0.0 ms")

        in_tok = sum(t.input_tokens for t in self._turns)
        out_tok = sum(t.output_tokens for t in self._turns)
        r_tok = sum(t.reasoning_tokens for t in self._turns)
        inv = sum(t.invalid_attempts for t in self._turns)
        tok_text = f"{in_tok:,} in / {out_tok:,} out"
        if r_tok > 0:
            tok_text += f" ({r_tok:,} rtok)"
        self.tel_tokens.setText(tok_text)
        self.tel_invalid.setText(str(inv))

    def _finalize_run(
        self,
        *,
        forfeited: bool = False,
        reason: str | None = None,
    ) -> None:
        if self._run_finalized or self._game is None or self._agent is None:
            return
        self._run_finalized = True
        self._stop_ai()

        summary = build_run_summary(
            run_id=self._run_id,
            game=self._game,
            agent=self._agent,
            seed=self._seed,
            started_at=self._started_at,
            turns=self._turns,
            forfeited=forfeited,
        )
        self._agent.on_game_end(summary)
        if self._logger is not None:
            self._logger.finish_run(summary)
            self._logger = None

        if summary.won:
            status = f"{self._ui_spec.win_status} — Done"
            status_kind = "won"
        elif forfeited:
            status = "Forfeited"
            status_kind = "error"
            detail = f" — {reason}" if reason else ""
            self._show_alert(
                f"RUN FORFEITED{detail}. Press Restart or R to start a new game."
            )
        else:
            status = "Game Over"
            status_kind = "gameover"

        self._set_status(status, kind=status_kind)
        if not self._agent.is_human:
            self.step_btn.setEnabled(False)
            self.play_pause_btn.setText("Restart")
        extra_metric = ""
        if self._ui_spec.highlight_metric is not None:
            key, label = self._ui_spec.highlight_metric
            if key in summary.game_metrics:
                extra_metric = f" | {label}: {summary.game_metrics[key]}"
        reason_detail = ""
        death_reason = summary.game_metrics.get("death_reason")
        if death_reason and not summary.won and not forfeited:
            reason_detail = f" | Reason: {death_reason}"
        self.log_view.appendPlainText(
            f"=== {status} | Final Score: {summary.final_score:,}"
            f"{extra_metric}{reason_detail} | Turns: {summary.total_turns} | "
            f"Avg: {summary.avg_latency_ms:.2f} ms ==="
        )

    def _is_run_finished(self) -> bool:
        return self._game is None or self._game.is_over() or self._run_finalized

    def _apply_agent_response(self, response: AgentResponse) -> None:
        if self._is_run_finished():
            return
        assert self._game is not None

        record, after_state = apply_turn(
            self._game,
            response,
            turn_number=len(self._turns) + 1,
            seed=self._seed,
        )
        self._turns.append(record)
        if self._logger is not None:
            self._logger.log_turn(record)

        if record.forfeit:
            self._update_display(after_state)
            self._finalize_run(forfeited=True, reason=record.reasoning)
            return

        self.tel_last_move.setText(f"{record.action} ({record.latency_ms:.1f} ms)")
        reason_part = f" | {record.reasoning}" if record.reasoning else ""
        highlight_part = ""
        if self._ui_spec.highlight_metric is not None:
            key, _label = self._ui_spec.highlight_metric
            val = record.game_metrics.get(key, after_state.metadata.get(key))
            if val is not None:
                highlight_part = f" {key}={val:<4}"
        self.log_view.appendPlainText(
            f"#{record.turn:04d} {record.action or '':5s} +{int(record.reward):<4d} "
            f"score={record.score:<6d}{highlight_part} "
            f"{record.latency_ms:5.1f}ms{reason_part}"
        )

        self._update_display(after_state)
        if record.is_over:
            self._finalize_run(forfeited=False)
        elif after_state.won:
            self._set_status(f"{self._ui_spec.win_status} Continuing...", kind="won")

    # ------------------------------------------------------------------ Human & AI control

    def _handle_human_move(self, action: str) -> None:
        if self._game is None or self._agent is None or not self._agent.is_human:
            return
        if self._is_run_finished():
            return
        if action not in self._game.legal_actions():
            self._set_status(f"Illegal Move: {action}", kind="error")
            return
        latency_ms = (time.perf_counter() - self._human_turn_start) * 1000.0
        self._human_turn_start = time.perf_counter()
        self._set_status(self._ui_spec.human_turn_status, kind="idle")
        self._apply_agent_response(AgentResponse(action=action, latency_ms=round(latency_ms, 3)))

    def toggle_play_pause(self) -> None:
        if self._game is None or self._agent is None or self._agent.is_human:
            return
        self._clear_alert()
        if self._is_run_finished():
            self.start_new_game()
        if self._auto_playing:
            self._stop_ai()
            self._set_status("Paused", kind="idle")
        else:
            self._auto_playing = True
            self.play_pause_btn.setText("Pause")
            self._set_status("Thinking...", kind="thinking")
            if not self._move_in_flight:
                self._request_ai_move()

    def step_once(self) -> None:
        if self._game is None or self._agent is None or self._agent.is_human:
            return
        if self._is_run_finished():
            return
        if self._move_in_flight:
            return
        self._clear_alert()
        self._auto_playing = False
        self.play_pause_btn.setText("Play")
        self._step_pending = True
        self._set_status("Thinking...", kind="thinking")
        self._request_ai_move()

    def _cleanup_worker(self, worker: AgentMoveWorker) -> None:
        self._active_workers.discard(worker)
        worker.deleteLater()

    def _request_ai_move(self) -> None:
        if self._game is None or self._agent is None or self._agent.is_human:
            return
        if self._is_run_finished():
            self._finalize_run(forfeited=False)
            return
        if self._move_in_flight:
            return

        self._move_in_flight = True
        self._thinking_started_at = time.perf_counter()
        self._set_status("Thinking...", kind="thinking")
        self._thinking_timer.start()
        worker = AgentMoveWorker(
            generation_id=self._generation_id,
            agent=self._agent,
            game_snapshot=self._game.clone(),
            parent=None,
        )
        self._active_workers.add(worker)
        worker.move_ready.connect(self._on_worker_move_ready)
        worker.worker_failed.connect(self._on_worker_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        worker.start()

    def _on_worker_move_ready(self, generation_id: int, response: AgentResponse) -> None:
        if generation_id != self._generation_id:
            return
        self._move_in_flight = False
        self._thinking_timer.stop()
        self._apply_agent_response(response)
        self._step_pending = False

        if not self._is_run_finished():
            if self._auto_playing:
                delay = self.delay_slider.value()
                self._set_status("Running...", kind="active")
                # Always schedule via QTimer (even at 0 ms) so Qt processes repaints
                # cleanly and never races with the retiring QThread's isRunning() state.
                self._step_timer.start(max(0, delay))
            else:
                self._set_status("Paused", kind="idle")

    def _on_worker_failed(self, generation_id: int, error_message: str) -> None:
        if generation_id != self._generation_id:
            return
        self._move_in_flight = False
        self._thinking_timer.stop()
        self._stop_ai()
        self._set_status("Agent Error", kind="error")
        self._show_alert(f"AGENT ERROR — {error_message}")
        self.log_view.appendPlainText(f"[ERROR] {error_message}")

    # ------------------------------------------------------------------ Keyboard shortcuts

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if isinstance(self.focusWidget(), (QLineEdit, QSpinBox)):
            super().keyPressEvent(event)
            return
        key = event.key()
        if key == Qt.Key.Key_R:
            self.start_new_game()
            event.accept()
            return
        if key == Qt.Key.Key_Space and self._agent and not self._agent.is_human:
            self.toggle_play_pause()
            event.accept()
            return
        if key == Qt.Key.Key_N and self._agent and not self._agent.is_human:
            self.step_once()
            event.accept()
            return
        if (
            self._agent
            and self._agent.is_human
            and self.board_widget is not None
            and self.board_widget.handle_key_press(key)
        ):
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._stop_ai()
        self._generation_id += 1
        self._move_in_flight = False
        self._run_finalized = False
        self._clear_alert()
        self.play_pause_btn.setText("Play")
        for worker in list(self._active_workers):
            if worker.isRunning():
                worker.wait(1500)
        self._close_logger()
        super().closeEvent(event)
