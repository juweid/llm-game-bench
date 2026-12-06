"""Custom QPainter widget for rendering a crisp 4x4 2048 board."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from llm_game_bench.core.types import GameState
from llm_game_bench.games.game_2048.engine import Board
from llm_game_bench.gui.widgets.base import GameBoardWidget, GameUISpec

# Palette: tile value -> (background_hex, text_hex)
TILE_COLORS: dict[int, tuple[str, str]] = {
    0: ("#27303F", "#64748B"),
    2: ("#EEE4DA", "#1E293B"),
    4: ("#EDE0C8", "#1E293B"),
    8: ("#F2B179", "#FFFFFF"),
    16: ("#F59563", "#FFFFFF"),
    32: ("#F67C5F", "#FFFFFF"),
    64: ("#F65E3B", "#FFFFFF"),
    128: ("#EDCF72", "#FFFFFF"),
    256: ("#EDCC61", "#FFFFFF"),
    512: ("#EDC850", "#FFFFFF"),
    1024: ("#EDC53F", "#FFFFFF"),
    2048: ("#EDC22E", "#FFFFFF"),
    4096: ("#3B82F6", "#FFFFFF"),
    8192: ("#8B5CF6", "#FFFFFF"),
}

KEY_TO_ACTION: dict[int, str] = {
    Qt.Key.Key_Up: "UP",
    Qt.Key.Key_W: "UP",
    Qt.Key.Key_Down: "DOWN",
    Qt.Key.Key_S: "DOWN",
    Qt.Key.Key_Left: "LEFT",
    Qt.Key.Key_A: "LEFT",
    Qt.Key.Key_Right: "RIGHT",
    Qt.Key.Key_D: "RIGHT",
}


class Board2048Widget(GameBoardWidget):
    """High-DPI QPainter 2048 board with spawn/merge highlights and keyboard capture."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: GameState[Board] | None = None
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_state(self, state: GameState[Board]) -> None:
        self._state = state
        self.update()

    def action_for_key(self, key: int) -> str | None:
        return KEY_TO_ACTION.get(key)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ARG002
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        side = min(self.width(), self.height()) - 16
        side = max(side, 120)
        ox = (self.width() - side) / 2.0
        oy = (self.height() - side) / 2.0
        board_rect = QRectF(ox, oy, side, side)

        # Board frame
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1A2230"))
        painter.drawRoundedRect(board_rect, 14, 14)

        board = self._state.board if self._state else [[0] * 4 for _ in range(4)]
        size = len(board)
        gap = max(8.0, side * 0.028)
        cell_size = (side - gap * (size + 1)) / size

        last_spawn: tuple[int, int] | None = None
        last_merged: set[tuple[int, int]] = set()
        if self._state and self._state.metadata:
            sp = self._state.metadata.get("last_spawn")
            if isinstance(sp, (list, tuple)) and len(sp) == 2:
                last_spawn = (int(sp[0]), int(sp[1]))
            merged = self._state.metadata.get("last_merged") or []
            for pos in merged:
                if isinstance(pos, (list, tuple)) and len(pos) == 2:
                    last_merged.add((int(pos[0]), int(pos[1])))

        for r in range(size):
            for c in range(size):
                val = board[r][c]
                x = ox + gap + c * (cell_size + gap)
                y = oy + gap + r * (cell_size + gap)
                rect = QRectF(x, y, cell_size, cell_size)

                bg_hex, fg_hex = TILE_COLORS.get(val, ("#EC4899", "#FFFFFF"))
                painter.setBrush(QColor(bg_hex))

                if (r, c) in last_merged:
                    painter.setPen(QPen(QColor("#FBBF24"), 3.0))
                elif last_spawn == (r, c):
                    painter.setPen(QPen(QColor("#38BDF8"), 2.5))
                else:
                    painter.setPen(Qt.PenStyle.NoPen)

                painter.drawRoundedRect(rect, 10, 10)

                if val != 0:
                    text = str(val)
                    digits = len(text)
                    scale = 0.48 if digits <= 2 else (0.39 if digits == 3 else (0.31 if digits == 4 else 0.25))
                    font = QFont("Segoe UI")
                    font.setPixelSize(max(12, int(cell_size * scale)))
                    font.setBold(True)
                    painter.setFont(font)
                    painter.setPen(QColor(fg_hex))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

        # Clean centered Game Over overlay card
        if self._state and self._state.is_over:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 195))
            painter.drawRoundedRect(board_rect, 14, 14)

            card_w = side * 0.84
            card_h = side * 0.36
            card_x = ox + (side - card_w) / 2.0
            card_y = oy + (side - card_h) / 2.0
            card_rect = QRectF(card_x, card_y, card_w, card_h)
            painter.setBrush(QColor(15, 23, 42, 235))
            painter.setPen(QPen(QColor("#334155"), 1.5))
            painter.drawRoundedRect(card_rect, 12, 12)

            pad_x = card_w * 0.08
            inner_w = card_w - 2 * pad_x

            def _fitted_font(text: str, target_px: int, *, bold: bool = False) -> QFont:
                px = max(10, target_px)
                f = QFont("Segoe UI")
                f.setBold(bold)
                f.setPixelSize(px)
                while px > 10 and QFontMetricsF(f).horizontalAdvance(text) > inner_w:
                    px -= 1
                    f.setPixelSize(px)
                return f

            title = "2048 Reached!" if self._state.won else "Game Over"
            max_tile = self._state.metadata.get("max_tile", 0)
            stats_line = f"Score: {self._state.score:,}  •  Max Tile: {max_tile}"
            hint_line = "Press R to restart"

            painter.setFont(_fitted_font(title, int(side * 0.085), bold=True))
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.12, inner_w, card_h * 0.34),
                Qt.AlignmentFlag.AlignCenter,
                title,
            )

            painter.setFont(_fitted_font(stats_line, int(side * 0.044), bold=True))
            painter.setPen(QColor("#E2E8F0"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.47, inner_w, card_h * 0.24),
                Qt.AlignmentFlag.AlignCenter,
                stats_line,
            )

            painter.setFont(_fitted_font(hint_line, int(side * 0.034), bold=False))
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.72, inner_w, card_h * 0.20),
                Qt.AlignmentFlag.AlignCenter,
                hint_line,
            )

        painter.end()


UI_SPEC_2048 = GameUISpec(
    widget_factory=Board2048Widget,
    controls_hint="Arrows / WASD: Move",
    human_turn_status="Your Turn (Arrows / WASD)",
    win_status="2048 Reached!",
    highlight_metric=("max_tile", "Max Tile"),
)
