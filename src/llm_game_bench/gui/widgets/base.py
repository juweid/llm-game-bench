"""Game-agnostic Qt board widget contract, generic fallback widget, and UI registry."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from llm_game_bench.core.types import GameState


class GameBoardWidget(QWidget):
    """Base widget implemented by every game board in `gui/widgets/`.

    Subclasses emit `move_requested(action)` from keyboard or mouse interaction
    and render the latest `GameState` inside `set_state(state)`.
    """

    move_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._human_mode: bool = True

    def set_state(self, state: GameState) -> None:  # pragma: no cover - overridden
        """Update the rendered board to match `state`."""
        raise NotImplementedError

    def action_for_key(self, key: int) -> str | None:
        """Map a Qt key code to a game action string, or `None` if unhandled."""
        return None

    def set_human_mode(self, is_human: bool) -> None:
        """Notify the board whether interactive human input is currently active."""
        self._human_mode = is_human

    def on_new_game(self) -> None:
        """Optional hook called whenever a fresh match starts on this widget."""

    def handle_key_press(self, key: int) -> bool:
        """Handle a Qt key code in human mode; return True if consumed."""
        if not self._human_mode:
            return False
        action = self.action_for_key(key)
        if action is not None:
            self.move_requested.emit(action)
            return True
        return False

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.handle_key_press(event.key()):
            event.accept()
            return
        super().keyPressEvent(event)


def _format_generic_board(state: GameState) -> str:
    """Format an arbitrary `GameState.board` cleanly for the fallback widget."""
    board = state.board
    if isinstance(board, str):
        return board
    if isinstance(board, list) and board and all(isinstance(row, list) for row in board):
        str_rows = [[str(cell) for cell in row] for row in board]
        col_w = max((len(cell) for row in str_rows for cell in row), default=1)
        col_w = max(col_w, 2)
        lines = [" ".join(cell.rjust(col_w) for cell in row) for row in str_rows]
        return "\n".join(lines)
    try:
        return json.dumps(board, indent=2, ensure_ascii=False)
    except TypeError:
        return str(board)


class GenericBoardWidget(GameBoardWidget):
    """Fallback board widget for any game without a custom QPainter view yet.

    Displays a monospace rendering of `state.board` plus clickable buttons for
    legal actions when playing in human mode.
    """

    MAX_BUTTONS = 36

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: GameState | None = None
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self._banner = QLabel("")
        self._banner.setObjectName("StatusBadge")
        self._banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._banner.setVisible(False)
        layout.addWidget(self._banner)

        self._board_view = QPlainTextEdit()
        self._board_view.setReadOnly(True)
        self._board_view.setObjectName("LogView")
        self._board_view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self._board_view, stretch=1)

        self._actions_frame = QFrame()
        self._actions_grid = QGridLayout(self._actions_frame)
        self._actions_grid.setContentsMargins(0, 0, 0, 0)
        self._actions_grid.setSpacing(6)
        layout.addWidget(self._actions_frame)

    def set_human_mode(self, is_human: bool) -> None:
        super().set_human_mode(is_human)
        self._rebuild_action_buttons()

    def set_state(self, state: GameState) -> None:
        self._state = state
        self._board_view.setPlainText(_format_generic_board(state))
        if state.is_over:
            banner = f"Victory! Score: {state.score:,}" if state.won else f"Game Over — Score: {state.score:,}"
            self._banner.setText(banner)
            self._banner.setVisible(True)
        else:
            self._banner.setVisible(False)
        self._rebuild_action_buttons()

    def _clear_action_buttons(self) -> None:
        while self._actions_grid.count():
            item = self._actions_grid.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()

    def _rebuild_action_buttons(self) -> None:
        self._clear_action_buttons()
        if self._state is None or self._state.is_over or not self._human_mode:
            self._actions_frame.setVisible(False)
            return

        legal = list(self._state.legal_actions)
        if not legal:
            self._actions_frame.setVisible(False)
            return

        self._actions_frame.setVisible(True)
        visible_actions = legal[: self.MAX_BUTTONS]
        cols = min(6, max(1, len(visible_actions)))
        for idx, action in enumerate(visible_actions):
            btn = QPushButton(action)
            btn.clicked.connect(lambda _checked=False, a=action: self.move_requested.emit(a))
            self._actions_grid.addWidget(btn, idx // cols, idx % cols)

        if len(legal) > self.MAX_BUTTONS:
            note = QLabel(f"Showing first {self.MAX_BUTTONS} of {len(legal)} legal actions.")
            note.setObjectName("MutedLabel")
            self._actions_grid.addWidget(
                note, (len(visible_actions) + cols - 1) // cols, 0, 1, cols
            )


@dataclass(frozen=True)
class GameUISpec:
    """Declarative GUI presentation metadata for a registered game."""

    widget_factory: Callable[[], GameBoardWidget] = GenericBoardWidget
    controls_hint: str = "Click board / actions to move"
    human_turn_status: str = "Your Turn"
    win_status: str = "Victory!"
    highlight_metric: tuple[str, str] | None = None  # (metric_key, display_label)


DEFAULT_GAME_UI_SPEC = GameUISpec()


class BoardWidgetRegistry:
    """Registry mapping `game_name` -> `GameUISpec` for the PySide6 workbench."""

    def __init__(self) -> None:
        self._specs: dict[str, GameUISpec] = {}

    def register(self, game_name: str, spec: GameUISpec) -> None:
        self._specs[game_name] = spec

    def get(self, game_name: str) -> GameUISpec:
        return self._specs.get(game_name, DEFAULT_GAME_UI_SPEC)

    def has_custom_widget(self, game_name: str) -> bool:
        return game_name in self._specs

    def list_games(self) -> list[str]:
        return sorted(self._specs)
