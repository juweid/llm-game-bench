"""Custom QPainter Minesweeper widget with left-click reveal and right-click flags."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from llm_game_bench.core.types import GameState
from llm_game_bench.games.minesweeper.engine import (
    Coord,
    MinesweeperBoard,
    col_to_label,
    coord_to_label,
)
from llm_game_bench.gui.widgets.base import GameBoardWidget, GameUISpec

CLUE_COLORS: dict[str, str] = {
    "1": "#60A5FA",
    "2": "#4ADE80",
    "3": "#F87171",
    "4": "#A78BFA",
    "5": "#FBBF24",
    "6": "#22D3EE",
    "7": "#F472B6",
    "8": "#E2E8F0",
}


class BoardMinesweeperWidget(GameBoardWidget):
    """High-DPI QPainter Minesweeper board with coordinate labels & mouse interaction.

    In human mode:
    - Left-click reveals an unrevealed (unflagged) cell.
    - Right-click toggles a local visual flag when `allow_flags=False` (protecting
      humans from accidental clicks without changing AI action space), or emits
      `FLAG_<coord>` when `allow_flags=True`.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: GameState[MinesweeperBoard] | None = None
        self._local_flags: set[Coord] = set()
        self._hovered: Coord | None = None
        self._grid_origin: tuple[float, float] = (0.0, 0.0)
        self._cell_size: float = 32.0
        self._grid_dims: tuple[int, int] = (9, 9)  # (width, height)

        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    def _allow_engine_flags(self) -> bool:
        if self._state and self._state.metadata:
            return bool(self._state.metadata.get("allow_flags", False))
        return False

    def on_new_game(self) -> None:
        self._local_flags.clear()
        self._hovered = None
        self.update()

    def set_human_mode(self, is_human: bool) -> None:
        super().set_human_mode(is_human)
        if not is_human:
            self._local_flags.clear()
            self._hovered = None
            self.update()

    def set_state(self, state: GameState[MinesweeperBoard]) -> None:
        self._state = state
        # Drop any local visual flags on cells that have now been revealed
        if state.board:
            for coord in list(self._local_flags):
                r, c = coord
                if 0 <= r < len(state.board) and 0 <= c < len(state.board[r]):
                    if state.board[r][c] != "#":
                        self._local_flags.discard(coord)
        self.update()

    def _compute_layout(self) -> tuple[float, float, float, int, int, QRectF, float]:
        board = self._state.board if self._state else [["#"] * 9 for _ in range(9)]
        height = len(board) if board else 9
        width = len(board[0]) if (board and board[0]) else 9

        side = max(160.0, float(min(self.width(), self.height()) - 16))
        bx = (self.width() - side) / 2.0
        by = (self.height() - side) / 2.0
        board_rect = QRectF(bx, by, side, side)

        pad = max(10.0, side * 0.03)
        axis_space = max(20.0, side * 0.075)
        avail_w = side - axis_space - pad * 2.0
        avail_h = side - axis_space - pad * 2.0
        cell = min(avail_w / width, avail_h / height)
        grid_w = cell * width
        grid_h = cell * height
        ox = bx + pad + axis_space + (avail_w - grid_w) / 2.0
        oy = by + pad + axis_space + (avail_h - grid_h) / 2.0
        return ox, oy, cell, width, height, board_rect, axis_space

    def _cell_at_pos(self, x: float, y: float) -> Coord | None:
        ox, oy, cell, width, height, _rect, _axis = self._compute_layout()
        if cell <= 0:
            return None
        c = int((x - ox) // cell)
        r = int((y - oy) // cell)
        if 0 <= r < height and 0 <= c < width:
            return (r, c)
        return None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._human_mode and self._state and not self._state.is_over:
            pos = event.position()
            hovered = self._cell_at_pos(pos.x(), pos.y())
            if hovered != self._hovered:
                self._hovered = hovered
                self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if self._hovered is not None:
            self._hovered = None
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._human_mode or self._state is None or self._state.is_over:
            super().mousePressEvent(event)
            return

        pos = event.position()
        coord = self._cell_at_pos(pos.x(), pos.y())
        if coord is None:
            super().mousePressEvent(event)
            return

        r, c = coord
        token = self._state.board[r][c]
        label = coord_to_label(r, c)

        if event.button() == Qt.MouseButton.RightButton:
            if token in ("#", "F"):
                if self._allow_engine_flags():
                    self.move_requested.emit(f"FLAG_{label}")
                else:
                    if coord in self._local_flags:
                        self._local_flags.remove(coord)
                    else:
                        self._local_flags.add(coord)
                    self.update()
                event.accept()
                return

        if event.button() == Qt.MouseButton.LeftButton:
            if token == "#":
                if not self._allow_engine_flags() and coord in self._local_flags:
                    # Protect locally flagged cells from accidental left-click
                    event.accept()
                    return
                action = f"REVEAL_{label}" if self._allow_engine_flags() else label
                self.move_requested.emit(action)
                event.accept()
                return

        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ARG002
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        ox, oy, cell, width, height, board_rect, axis_space = self._compute_layout()
        self._grid_origin = (ox, oy)
        self._cell_size = cell
        self._grid_dims = (width, height)

        # Outer card frame
        painter.setPen(QPen(QColor("#334155"), 2.0))
        painter.setBrush(QColor("#1A2230"))
        painter.drawRoundedRect(board_rect, 14, 14)

        board = self._state.board if self._state else [["#"] * width for _ in range(height)]
        meta = self._state.metadata if self._state else {}
        last_revealed: set[Coord] = set()
        if isinstance(meta, dict):
            for pos in meta.get("last_revealed") or []:
                if isinstance(pos, (list, tuple)) and len(pos) == 2:
                    last_revealed.add((int(pos[0]), int(pos[1])))

        # Axis labels (A..I and 1..9)
        axis_font = QFont("Segoe UI")
        axis_font.setBold(True)
        axis_font.setPixelSize(max(10, int(min(axis_space * 0.56, cell * 0.44))))
        painter.setFont(axis_font)
        painter.setPen(QColor("#94A3B8"))
        for c in range(width):
            rect = QRectF(ox + c * cell, oy - axis_space, cell, axis_space)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, col_to_label(c))
        for r in range(height):
            rect = QRectF(ox - axis_space, oy + r * cell, axis_space, cell)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(r + 1))

        clue_font = QFont("Segoe UI")
        clue_font.setBold(True)
        clue_font.setPixelSize(max(11, int(cell * 0.56)))

        gap = max(1.5, cell * 0.06)
        rad = max(3.0, cell * 0.14)

        for r in range(height):
            for c in range(width):
                token = board[r][c]
                is_local_flag = (
                    token == "#"
                    and not self._allow_engine_flags()
                    and (r, c) in self._local_flags
                )
                rect = QRectF(
                    ox + c * cell + gap,
                    oy + r * cell + gap,
                    cell - 2.0 * gap,
                    cell - 2.0 * gap,
                )
                cx = rect.center().x()
                cy = rect.center().y()

                if token == "#" and not is_local_flag:
                    is_hover = self._hovered == (r, c) and self._human_mode
                    painter.setBrush(QColor("#475B7A" if is_hover else "#334155"))
                    painter.setPen(QPen(QColor("#64748B" if is_hover else "#475569"), 1.2))
                    painter.drawRoundedRect(rect, rad, rad)
                elif token == "F" or is_local_flag:
                    painter.setBrush(QColor("#334155"))
                    painter.setPen(QPen(QColor("#F59E0B"), 1.5))
                    painter.drawRoundedRect(rect, rad, rad)
                    # Draw flag icon
                    pole_x = cx - cell * 0.10
                    painter.setPen(QPen(QColor("#E2E8F0"), max(1.5, cell * 0.06)))
                    painter.drawLine(
                        QPointF(pole_x, cy - cell * 0.23),
                        QPointF(pole_x, cy + cell * 0.23),
                    )
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor("#F97316"))
                    flag_poly = QPolygonF(
                        [
                            QPointF(pole_x, cy - cell * 0.24),
                            QPointF(pole_x + cell * 0.28, cy - cell * 0.10),
                            QPointF(pole_x, cy + cell * 0.04),
                        ]
                    )
                    painter.drawPolygon(flag_poly)
                elif token in ("*", "X"):
                    painter.setBrush(QColor("#DC2626" if token == "X" else "#1E293B"))
                    painter.setPen(
                        QPen(QColor("#FCA5A5" if token == "X" else "#475569"), 1.2)
                    )
                    painter.drawRoundedRect(rect, rad, rad)
                    mr = cell * 0.23
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor("#0F172A" if token == "X" else "#EF4444"))
                    painter.drawEllipse(QPointF(cx, cy), mr, mr)
                else:
                    painter.setBrush(QColor("#162032"))
                    if (r, c) in last_revealed:
                        painter.setPen(QPen(QColor("#38BDF8"), 1.4))
                    else:
                        painter.setPen(QPen(QColor("#1E293B"), 1.0))
                    painter.drawRoundedRect(rect, rad, rad)
                    if token in CLUE_COLORS:
                        painter.setFont(clue_font)
                        painter.setPen(QColor(CLUE_COLORS[token]))
                        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, token)

        # Clean centered Game Over / Victory overlay
        if self._state and self._state.is_over:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 180))
            painter.drawRoundedRect(board_rect, 14, 14)

            side = board_rect.width()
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

            title = "Board Cleared!" if self._state.won else "Boom — Hit a Mine"
            safe_rev = meta.get("safe_revealed", 0) if isinstance(meta, dict) else 0
            safe_tot = meta.get("safe_total", 0) if isinstance(meta, dict) else 0
            stats_line = f"Score: {self._state.score:,}  •  Cleared: {safe_rev}/{safe_tot}"
            hint_line = "Press R to restart"

            painter.setFont(_fitted(title, int(side * 0.078), bold=True))
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.12, inner_w, card_h * 0.34),
                Qt.AlignmentFlag.AlignCenter,
                title,
            )

            painter.setFont(_fitted(stats_line, int(side * 0.043), bold=True))
            painter.setPen(QColor("#E2E8F0"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.48, inner_w, card_h * 0.24),
                Qt.AlignmentFlag.AlignCenter,
                stats_line,
            )

            painter.setFont(_fitted(hint_line, int(side * 0.034), bold=False))
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(
                QRectF(card_x + pad_x, card_y + card_h * 0.72, inner_w, card_h * 0.20),
                Qt.AlignmentFlag.AlignCenter,
                hint_line,
            )

        painter.end()


UI_SPEC_MINESWEEPER = GameUISpec(
    widget_factory=BoardMinesweeperWidget,
    controls_hint="Left-Click: Reveal  •  Right-Click: Flag",
    human_turn_status="Click a tile to reveal",
    win_status="Board Cleared!",
    highlight_metric=("safe_left", "Safe Left"),
)
