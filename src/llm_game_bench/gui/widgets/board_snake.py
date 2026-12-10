"""Custom QPainter Snake widget with real-time human steering and turn-based AI view."""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QHideEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from llm_game_bench.core.types import GameState
from llm_game_bench.games.snake.engine import OPPOSITE, SnakeBoard
from llm_game_bench.gui.widgets.base import GameBoardWidget, GameUISpec

KEY_TO_SNAKE_ACTION: dict[int, str] = {
    Qt.Key.Key_Up: "UP",
    Qt.Key.Key_W: "UP",
    Qt.Key.Key_Down: "DOWN",
    Qt.Key.Key_S: "DOWN",
    Qt.Key.Key_Left: "LEFT",
    Qt.Key.Key_A: "LEFT",
    Qt.Key.Key_Right: "RIGHT",
    Qt.Key.Key_D: "RIGHT",
}


def _lerp_qcolor(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> QColor:
    clamped = max(0.0, min(1.0, t))
    return QColor(
        round(c1[0] + (c2[0] - c1[0]) * clamped),
        round(c1[1] + (c2[1] - c1[1]) * clamped),
        round(c1[2] + (c2[2] - c1[2]) * clamped),
    )


class BoardSnakeWidget(GameBoardWidget):
    """High-DPI QPainter Snake board with classic real-time steering in human mode."""

    DEFAULT_TICK_MS = 200

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        tick_ms: int = DEFAULT_TICK_MS,
    ) -> None:
        super().__init__(parent)
        self._state: GameState[SnakeBoard] | None = None
        self._tick_ms = max(40, int(tick_ms))
        self._turn_queue: deque[str] = deque(maxlen=2)
        self._started: bool = False
        self._paused: bool = False

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(self._tick_ms)
        self._tick_timer.timeout.connect(self._on_tick)

        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _current_direction(self) -> str:
        if self._state and self._state.metadata:
            return str(self._state.metadata.get("direction", "RIGHT")).upper()
        return "RIGHT"

    def _stop_realtime(self) -> None:
        self._tick_timer.stop()
        self._turn_queue.clear()
        self._started = False
        self._paused = False

    def on_new_game(self) -> None:
        self._stop_realtime()
        self.update()

    def set_human_mode(self, is_human: bool) -> None:
        super().set_human_mode(is_human)
        if not is_human:
            self._stop_realtime()
            self.update()

    def hideEvent(self, event: QHideEvent) -> None:
        if self._tick_timer.isActive():
            self._tick_timer.stop()
            self._paused = True
        super().hideEvent(event)

    def set_state(self, state: GameState[SnakeBoard]) -> None:
        self._state = state
        if state.is_over:
            self._stop_realtime()
        self.update()

    def action_for_key(self, key: int) -> str | None:
        return KEY_TO_SNAKE_ACTION.get(key)

    def handle_key_press(self, key: int) -> bool:
        if not self._human_mode:
            return False
        if self._state is None or self._state.is_over:
            return False

        if key == Qt.Key.Key_Space:
            if not self._started:
                self._started = True
                self._paused = False
                self._tick_timer.start()
            elif self._paused:
                self._paused = False
                self._tick_timer.start()
            else:
                self._paused = True
                self._tick_timer.stop()
            self.update()
            return True

        direction = KEY_TO_SNAKE_ACTION.get(key)
        if direction is None:
            return False

        reference_dir = self._turn_queue[-1] if self._turn_queue else self._current_direction()
        snake_len = (
            int(self._state.metadata.get("length", 3))
            if self._state.metadata
            else 3
        )
        # Ignore illegal 180-degree neck reversals during real-time play
        if snake_len > 1 and direction == OPPOSITE.get(reference_dir):
            return True

        if not self._started:
            # Immediate responsive first move, then keep ticking in real time
            self._started = True
            self._paused = False
            self.move_requested.emit(direction)
            if self._state is not None and not self._state.is_over and self._human_mode:
                self._tick_timer.start()
            return True

        if self._paused:
            self._paused = False
            self._tick_timer.start()

        if direction != reference_dir and len(self._turn_queue) < self._turn_queue.maxlen:
            self._turn_queue.append(direction)
        return True

    def _on_tick(self) -> None:
        if not self._human_mode or self._paused or self._state is None or self._state.is_over:
            self._tick_timer.stop()
            return
        next_dir = self._turn_queue.popleft() if self._turn_queue else self._current_direction()
        self.move_requested.emit(next_dir)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ARG002
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        side = max(120.0, float(min(self.width(), self.height()) - 16))
        ox = (self.width() - side) / 2.0
        oy = (self.height() - side) / 2.0
        board_rect = QRectF(ox, oy, side, side)

        # Outer board frame
        painter.setPen(QPen(QColor("#334155"), 2.0))
        painter.setBrush(QColor("#1A2230"))
        painter.drawRoundedRect(board_rect, 14, 14)

        meta = self._state.metadata if self._state else {}
        board = self._state.board if self._state else [["."] * 8 for _ in range(8)]
        height = len(board) if board else int(meta.get("height", 8))
        width = len(board[0]) if (board and board[0]) else int(meta.get("width", 8))

        pad = max(10.0, side * 0.035)
        inner = side - 2.0 * pad
        cell = inner / max(width, height)
        grid_ox = ox + (side - cell * width) / 2.0
        grid_oy = oy + (side - cell * height) / 2.0

        # Checkerboard tiles
        painter.setPen(Qt.PenStyle.NoPen)
        for r in range(height):
            for c in range(width):
                rect = QRectF(grid_ox + c * cell + 1.0, grid_oy + r * cell + 1.0, cell - 2.0, cell - 2.0)
                painter.setBrush(QColor("#1E293B" if (r + c) % 2 == 0 else "#243247"))
                painter.drawRoundedRect(rect, 4, 4)

        # Parse snake segments & food from metadata
        snake: list[tuple[int, int]] = []
        raw_snake = meta.get("snake") if isinstance(meta, dict) else None
        if isinstance(raw_snake, list):
            for seg in raw_snake:
                if isinstance(seg, (list, tuple)) and len(seg) == 2:
                    snake.append((int(seg[0]), int(seg[1])))

        food: tuple[int, int] | None = None
        raw_food = meta.get("food") if isinstance(meta, dict) else None
        if isinstance(raw_food, (list, tuple)) and len(raw_food) == 2:
            food = (int(raw_food[0]), int(raw_food[1]))

        direction = self._current_direction()

        # Food apple
        if food is not None:
            fr, fc = food
            cx = grid_ox + (fc + 0.5) * cell
            cy = grid_oy + (fr + 0.5) * cell
            rad = cell * 0.34
            painter.setBrush(QColor(239, 68, 68, 55))
            painter.drawEllipse(QPointF(cx, cy), rad * 1.25, rad * 1.25)
            painter.setPen(QPen(QColor("#FCA5A5"), 1.5))
            painter.setBrush(QColor("#EF4444"))
            painter.drawEllipse(QPointF(cx, cy), rad, rad)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#4ADE80"))
            leaf_r = max(2.5, cell * 0.11)
            painter.drawEllipse(QRectF(cx - leaf_r * 0.3, cy - rad - leaf_r * 0.7, leaf_r * 1.6, leaf_r * 1.1))

        # Connected snake body with head-to-tail gradient
        head_rgb = (34, 197, 94)
        neck_rgb = (22, 163, 74)
        tail_rgb = (21, 101, 52)
        seg_inset = cell * 0.10
        seg_radius = max(4.0, cell * 0.25)
        n = len(snake)

        painter.setPen(Qt.PenStyle.NoPen)
        for idx in range(n - 1, 0, -1):
            r1, c1 = snake[idx]
            r2, c2 = snake[idx - 1]
            t = idx / max(1, n - 1)
            painter.setBrush(_lerp_qcolor(neck_rgb, tail_rgb, t))
            x0 = grid_ox + min(c1, c2) * cell + seg_inset
            y0 = grid_oy + min(r1, r2) * cell + seg_inset
            w = (abs(c2 - c1) + 1) * cell - 2.0 * seg_inset
            h = (abs(r2 - r1) + 1) * cell - 2.0 * seg_inset
            painter.drawRoundedRect(QRectF(x0, y0, w, h), seg_radius, seg_radius)

        for idx in range(n - 1, -1, -1):
            r, c = snake[idx]
            inset = cell * (0.06 if idx == 0 else (0.16 if idx == n - 1 and n > 1 else 0.10))
            rect = QRectF(
                grid_ox + c * cell + inset,
                grid_oy + r * cell + inset,
                cell - 2.0 * inset,
                cell - 2.0 * inset,
            )
            if idx == 0:
                painter.setBrush(QColor(*head_rgb))
                painter.setPen(QPen(QColor("#86EFAC"), 1.5))
            else:
                t = idx / max(1, n - 1)
                painter.setBrush(_lerp_qcolor(neck_rgb, tail_rgb, t))
                painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(rect, seg_radius, seg_radius)

        # Directional eyes on the head
        if snake:
            hr, hc = snake[0]
            hx = grid_ox + hc * cell
            hy = grid_oy + hr * cell
            if direction == "RIGHT":
                eyes = [(hx + cell * 0.72, hy + cell * 0.32), (hx + cell * 0.72, hy + cell * 0.68)]
            elif direction == "LEFT":
                eyes = [(hx + cell * 0.28, hy + cell * 0.32), (hx + cell * 0.28, hy + cell * 0.68)]
            elif direction == "UP":
                eyes = [(hx + cell * 0.32, hy + cell * 0.28), (hx + cell * 0.68, hy + cell * 0.28)]
            else:
                eyes = [(hx + cell * 0.32, hy + cell * 0.72), (hx + cell * 0.68, hy + cell * 0.72)]

            eye_r = max(2.5, cell * 0.11)
            pupil_r = max(1.3, cell * 0.055)
            painter.setPen(Qt.PenStyle.NoPen)
            for ex, ey in eyes:
                painter.setBrush(QColor("#F8FAFC"))
                painter.drawEllipse(QPointF(ex, ey), eye_r, eye_r)
                painter.setBrush(QColor("#0F172A"))
                painter.drawEllipse(QPointF(ex, ey), pupil_r, pupil_r)

        # Overlay cards (Paused or Game Over / Victory)
        if self._state and self._state.is_over:
            death = meta.get("death_reason") if isinstance(meta, dict) else None
            title = "Board Cleared!" if self._state.won else "Game Over"
            length = meta.get("length", len(snake)) if isinstance(meta, dict) else len(snake)
            reason_suffix = ""
            if death and not self._state.won:
                if death == "starvation":
                    max_hunger = (
                        meta.get("max_steps_without_food", 100)
                        if isinstance(meta, dict)
                        else 100
                    )
                    reason_suffix = f"  •  Starved ({max_hunger} turns without apple)"
                else:
                    reason_suffix = f"  •  Hit {death}"
            stats_line = f"Score: {self._state.score:,}  •  Length: {length}{reason_suffix}"
            self._draw_overlay(painter, board_rect, side, title, stats_line, "Press R to restart")
        elif self._human_mode and self._paused and self._started:
            self._draw_overlay(painter, board_rect, side, "Paused", "Press Space or Arrow key to resume", "")

        painter.end()

    def _draw_overlay(
        self,
        painter: QPainter,
        board_rect: QRectF,
        side: float,
        title: str,
        subtitle: str,
        hint: str,
    ) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 185))
        painter.drawRoundedRect(board_rect, 14, 14)

        card_w = side * 0.84
        card_h = side * 0.34
        card_x = board_rect.x() + (side - card_w) / 2.0
        card_y = board_rect.y() + (side - card_h) / 2.0
        card_rect = QRectF(card_x, card_y, card_w, card_h)
        painter.setBrush(QColor(15, 23, 42, 235))
        painter.setPen(QPen(QColor("#334155"), 1.5))
        painter.drawRoundedRect(card_rect, 12, 12)

        pad_x = card_w * 0.08
        inner_w = card_w - 2 * pad_x

        def _fitted(text: str, target_px: int, *, bold: bool = False) -> QFont:
            px = max(10, target_px)
            f = QFont("Segoe UI")
            f.setBold(bold)
            f.setPixelSize(px)
            while px > 10 and QFontMetricsF(f).horizontalAdvance(text) > inner_w:
                px -= 1
                f.setPixelSize(px)
            return f

        painter.setFont(_fitted(title, int(side * 0.082), bold=True))
        painter.setPen(QColor("#F8FAFC"))
        painter.drawText(
            QRectF(card_x + pad_x, card_y + card_h * 0.12, inner_w, card_h * 0.34),
            Qt.AlignmentFlag.AlignCenter,
            title,
        )

        if subtitle:
            painter.setFont(_fitted(subtitle, int(side * 0.043), bold=True))
            painter.setPen(QColor("#E2E8F0"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.48, inner_w, card_h * 0.24),
                Qt.AlignmentFlag.AlignCenter,
                subtitle,
            )

        if hint:
            painter.setFont(_fitted(hint, int(side * 0.034), bold=False))
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.72, inner_w, card_h * 0.20),
                Qt.AlignmentFlag.AlignCenter,
                hint,
            )


UI_SPEC_SNAKE = GameUISpec(
    widget_factory=BoardSnakeWidget,
    controls_hint="Arrows / WASD: Steer  •  Space: Pause",
    human_turn_status="Arrows / WASD to Start (Real-Time)",
    win_status="Board Cleared!",
    highlight_metric=("length", "Length"),
)
