"""Custom QPainter Match-3 widget with 2-click swaps and smooth cascade animations."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from llm_game_bench.core.types import GameState
from llm_game_bench.games.match3.engine import (
    Coord,
    Match3Board,
    col_to_label,
    format_swap_action,
)
from llm_game_bench.gui.widgets.base import GameBoardWidget, GameUISpec

GEM_COLORS: dict[str, tuple[str, str]] = {
    "R": ("#EF4444", "#FCA5A5"),  # Red Circle
    "G": ("#22C55E", "#86EFAC"),  # Green Triangle
    "B": ("#3B82F6", "#93C5FD"),  # Blue Diamond
    "Y": ("#EAB308", "#FEF08A"),  # Yellow Square
    "P": ("#A855F7", "#D8B4FE"),  # Purple Hexagon
    "O": ("#F97316", "#FDBA74"),  # Orange Star
    "C": ("#06B6D4", "#67E8F9"),  # Cyan Octagon
}

_SWAP_DURATION_S = 0.125
_POP_DURATION_S = 0.175
_FALL_BASE_DURATION_S = 0.185
_FALL_PER_ROW_S = 0.022
_FALL_MAX_DURATION_S = 0.300


@dataclass(slots=True)
class _FallPiece:
    token: str
    col: int
    from_row: float
    to_row: float


@dataclass(slots=True)
class _AnimPhase:
    kind: Literal["swap", "pop", "fall"]
    duration_s: float
    board: Match3Board = field(default_factory=list)
    swap: tuple[Coord, Coord] | None = None
    cleared: set[Coord] = field(default_factory=set)
    falls: list[_FallPiece] = field(default_factory=list)
    wave: int = 1
    points: int = 0


def _ease_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - u) ** 3


def _ease_in_quad(t: float) -> float:
    u = max(0.0, min(1.0, t))
    return u * u


def _ease_gravity_drop(t: float) -> float:
    """Gravity-like acceleration with a crisp, subtle settle at the landing row."""
    u = max(0.0, min(1.0, t))
    if u < 0.85:
        s = u / 0.85
        return s * s
    # Subtle micro-settle over the final 15% (1.0 -> 0.985 -> 1.0)
    s = (u - 0.85) / 0.15
    return 1.0 - 0.025 * math.sin(s * math.pi)


def _qt_regular_polygon(
    cx: float,
    cy: float,
    radius: float,
    sides: int,
    *,
    angle_offset_deg: float = -90.0,
) -> QPolygonF:
    pts: list[QPointF] = []
    for i in range(sides):
        ang = math.radians(angle_offset_deg + i * (360.0 / sides))
        pts.append(QPointF(cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    return QPolygonF(pts)


def _qt_star_polygon(
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    points: int = 5,
) -> QPolygonF:
    pts: list[QPointF] = []
    for i in range(points * 2):
        r = outer_r if i % 2 == 0 else inner_r
        ang = math.radians(-90.0 + i * (180.0 / points))
        pts.append(QPointF(cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return QPolygonF(pts)


class BoardMatch3Widget(GameBoardWidget):
    """High-DPI QPainter Match-3 board with 2-click swaps & smooth swap/pop/fall animations."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: GameState[Match3Board] | None = None
        self._last_turn_seen: int = 0
        self._selected: Coord | None = None
        self._hovered: Coord | None = None

        # Animation state (60 fps staged playback: swap -> pop -> fall per wave)
        self._phases: list[_AnimPhase] = []
        self._phase_index: int = 0
        self._phase_started_at: float = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._on_anim_tick)

        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    @property
    def is_animating(self) -> bool:
        return bool(self._phases) and self._phase_index < len(self._phases)

    def _finish_animation(self) -> None:
        if self._anim_timer.isActive():
            self._anim_timer.stop()
        self._phases.clear()
        self._phase_index = 0

    def _build_phases_from_metadata(self, anim_meta: object) -> list[_AnimPhase]:
        if not isinstance(anim_meta, dict):
            return []
        before_board = anim_meta.get("before_board")
        raw_swap = anim_meta.get("swap")
        raw_waves = anim_meta.get("waves")
        if not isinstance(before_board, list) or not isinstance(raw_waves, list) or not raw_waves:
            return []

        phases: list[_AnimPhase] = []
        if (
            isinstance(raw_swap, list)
            and len(raw_swap) == 2
            and isinstance(raw_swap[0], list)
            and isinstance(raw_swap[1], list)
        ):
            p1 = (int(raw_swap[0][0]), int(raw_swap[0][1]))
            p2 = (int(raw_swap[1][0]), int(raw_swap[1][1]))
            phases.append(
                _AnimPhase(
                    kind="swap",
                    duration_s=_SWAP_DURATION_S,
                    board=[[str(cell) for cell in row] for row in before_board],
                    swap=(p1, p2),
                )
            )

        for raw_w in raw_waves:
            if not isinstance(raw_w, dict):
                continue
            w_board = raw_w.get("board_before")
            w_cleared = raw_w.get("cleared")
            w_falls = raw_w.get("falls")
            w_num = int(raw_w.get("wave", 1))
            w_pts = int(raw_w.get("points", 0))

            if isinstance(w_board, list) and isinstance(w_cleared, list):
                cleared_set = {
                    (int(pos[0]), int(pos[1]))
                    for pos in w_cleared
                    if isinstance(pos, (list, tuple)) and len(pos) == 2
                }
                phases.append(
                    _AnimPhase(
                        kind="pop",
                        duration_s=_POP_DURATION_S,
                        board=[[str(cell) for cell in row] for row in w_board],
                        cleared=cleared_set,
                        wave=w_num,
                        points=w_pts,
                    )
                )

            if isinstance(w_falls, list) and w_falls:
                pieces: list[_FallPiece] = []
                max_drop = 0.0
                for item in w_falls:
                    if not isinstance(item, dict):
                        continue
                    from_r = float(item.get("from_row", 0))
                    to_r = float(item.get("to_row", 0))
                    max_drop = max(max_drop, abs(to_r - from_r))
                    pieces.append(
                        _FallPiece(
                            token=str(item.get("token", "R")),
                            col=int(item.get("col", 0)),
                            from_row=from_r,
                            to_row=to_r,
                        )
                    )
                if pieces and max_drop > 0.0:
                    fall_dur = min(
                        _FALL_MAX_DURATION_S,
                        _FALL_BASE_DURATION_S + max_drop * _FALL_PER_ROW_S,
                    )
                    phases.append(
                        _AnimPhase(
                            kind="fall",
                            duration_s=fall_dur,
                            falls=pieces,
                            wave=w_num,
                        )
                    )
        return phases

    def _start_animation(self, phases: list[_AnimPhase]) -> None:
        self._finish_animation()
        if not phases:
            return
        self._phases = phases
        self._phase_index = 0
        self._phase_started_at = time.perf_counter()
        self._anim_timer.start()

    def _on_anim_tick(self) -> None:
        if not self.is_animating:
            self._finish_animation()
            self.update()
            return

        now = time.perf_counter()
        while self._phase_index < len(self._phases):
            phase = self._phases[self._phase_index]
            elapsed = now - self._phase_started_at
            if elapsed >= phase.duration_s:
                self._phase_started_at += phase.duration_s
                self._phase_index += 1
            else:
                break

        if self._phase_index >= len(self._phases):
            self._finish_animation()
        self.update()

    def on_new_game(self) -> None:
        self._finish_animation()
        self._last_turn_seen = 0
        self._selected = None
        self._hovered = None
        self.update()

    def set_human_mode(self, is_human: bool) -> None:
        super().set_human_mode(is_human)
        if not is_human:
            self._selected = None
            self._hovered = None
            self.update()

    def set_state(self, state: GameState[Match3Board]) -> None:
        prev_turn = self._last_turn_seen
        self._state = state
        self._last_turn_seen = state.turn
        self._selected = None

        if state.turn > prev_turn and isinstance(state.metadata, dict):
            phases = self._build_phases_from_metadata(state.metadata.get("animation"))
            if phases:
                self._start_animation(phases)
                self.update()
                return

        self._finish_animation()
        self.update()

    def handle_key_press(self, event: QKeyEvent) -> bool:
        if event.key() == Qt.Key.Key_Escape and self._selected is not None:
            self._selected = None
            self.update()
            return True
        return False

    def _compute_layout(self) -> tuple[float, float, float, int, int, QRectF, float]:
        board = self._state.board if self._state else [["R"] * 6 for _ in range(6)]
        height = len(board) if board else 6
        width = len(board[0]) if (board and board[0]) else 6

        side = max(160.0, float(min(self.width(), self.height()) - 16))
        bx = (self.width() - side) / 2.0
        by = (self.height() - side) / 2.0
        board_rect = QRectF(bx, by, side, side)

        pad = max(10.0, side * 0.03)
        axis_space = max(22.0, side * 0.08)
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

        # Snap any in-progress cascade animation immediately when the human clicks
        if self.is_animating:
            self._finish_animation()
            self.update()

        if event.button() == Qt.MouseButton.RightButton:
            if self._selected is not None:
                self._selected = None
                self.update()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            coord = self._cell_at_pos(pos.x(), pos.y())
            if coord is None:
                if self._selected is not None:
                    self._selected = None
                    self.update()
                super().mousePressEvent(event)
                return

            if self._selected is None:
                self._selected = coord
                self.update()
            elif self._selected == coord:
                self._selected = None
                self.update()
            elif abs(self._selected[0] - coord[0]) + abs(self._selected[1] - coord[1]) == 1:
                action = format_swap_action(self._selected, coord)
                self._selected = None
                self.update()
                self.move_requested.emit(action)
            else:
                self._selected = coord
                self.update()
            event.accept()
            return

        super().mousePressEvent(event)

    def _draw_gem(
        self,
        painter: QPainter,
        token: str,
        cx: float,
        cy: float,
        radius: float,
        *,
        alpha: float = 1.0,
    ) -> None:
        if radius <= 1.0 or alpha <= 0.01:
            return
        fill_hex, outline_hex = GEM_COLORS.get(token, ("#94A3B8", "#E2E8F0"))
        fill_color = QColor(fill_hex)
        outline_color = QColor(outline_hex)
        fill_color.setAlphaF(max(0.0, min(1.0, alpha)))
        outline_color.setAlphaF(max(0.0, min(1.0, alpha)))

        painter.setBrush(fill_color)
        painter.setPen(QPen(outline_color, max(1.6, radius * 0.12)))

        if token == "R":
            r = radius * 0.90
            painter.drawEllipse(QPointF(cx, cy), r, r)
        elif token == "G":
            poly = QPolygonF(
                [
                    QPointF(cx, cy - radius * 0.96),
                    QPointF(cx + radius * 0.94, cy + radius * 0.78),
                    QPointF(cx - radius * 0.94, cy + radius * 0.78),
                ]
            )
            painter.drawPolygon(poly)
        elif token == "B":
            r = radius * 1.00
            poly = QPolygonF(
                [
                    QPointF(cx, cy - r),
                    QPointF(cx + r, cy),
                    QPointF(cx, cy + r),
                    QPointF(cx - r, cy),
                ]
            )
            painter.drawPolygon(poly)
        elif token == "Y":
            r = radius * 0.80
            painter.drawRoundedRect(
                QRectF(cx - r, cy - r, 2.0 * r, 2.0 * r),
                radius * 0.24,
                radius * 0.24,
            )
        elif token == "P":
            painter.drawPolygon(
                _qt_regular_polygon(cx, cy, radius * 0.96, 6, angle_offset_deg=-30.0)
            )
        elif token == "O":
            painter.drawPolygon(
                _qt_star_polygon(cx, cy, radius * 1.00, radius * 0.46, points=5)
            )
        else:
            painter.drawPolygon(
                _qt_regular_polygon(cx, cy, radius * 0.94, 8, angle_offset_deg=-22.5)
            )

    def _draw_cell_backgrounds(
        self,
        painter: QPainter,
        *,
        ox: float,
        oy: float,
        cell: float,
        width: int,
        height: int,
        gap: float,
        rad: float,
        last_swap_cells: set[Coord],
        highlight_cleared: set[Coord],
        animating: bool,
    ) -> None:
        for r in range(height):
            for c in range(width):
                rect = QRectF(
                    ox + c * cell + gap,
                    oy + r * cell + gap,
                    cell - 2.0 * gap,
                    cell - 2.0 * gap,
                )
                base_bg = "#162032" if (r + c) % 2 == 0 else "#1B283D"

                if (r, c) in highlight_cleared:
                    painter.setBrush(QColor("#2E3B56"))
                    painter.setPen(QPen(QColor("#FBBF24"), 2.0))
                elif not animating and self._selected == (r, c):
                    painter.setBrush(QColor("#243652"))
                    painter.setPen(QPen(QColor("#FBBF24"), 2.4))
                elif (
                    not animating
                    and self._hovered == (r, c)
                    and self._human_mode
                    and self._selected is not None
                    and abs(self._selected[0] - r) + abs(self._selected[1] - c) == 1
                ):
                    painter.setBrush(QColor("#22344D"))
                    painter.setPen(QPen(QColor("#38BDF8"), 2.0))
                elif not animating and self._hovered == (r, c) and self._human_mode:
                    painter.setBrush(QColor("#22324A"))
                    painter.setPen(QPen(QColor("#64748B"), 1.4))
                elif not animating and (r, c) in last_swap_cells:
                    painter.setBrush(QColor(base_bg))
                    painter.setPen(QPen(QColor("#38BDF8"), 1.5))
                else:
                    painter.setBrush(QColor(base_bg))
                    painter.setPen(QPen(QColor("#263449"), 1.0))

                painter.drawRoundedRect(rect, rad, rad)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ARG002
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        ox, oy, cell, width, height, board_rect, axis_space = self._compute_layout()

        # Outer card frame
        painter.setPen(QPen(QColor("#334155"), 2.0))
        painter.setBrush(QColor("#1A2230"))
        painter.drawRoundedRect(board_rect, 14, 14)

        board = self._state.board if self._state else [["R"] * width for _ in range(height)]
        meta = self._state.metadata if self._state else {}
        last_swap_cells: set[Coord] = set()
        if isinstance(meta, dict):
            raw_last = meta.get("last_swap")
            if isinstance(raw_last, (list, tuple)):
                for pos in raw_last:
                    if isinstance(pos, (list, tuple)) and len(pos) == 2:
                        last_swap_cells.add((int(pos[0]), int(pos[1])))

        # Axis labels (A..F and 1..6)
        axis_font = QFont("Segoe UI")
        axis_font.setBold(True)
        axis_font.setPixelSize(max(11, int(min(axis_space * 0.56, cell * 0.38))))
        painter.setFont(axis_font)
        painter.setPen(QColor("#94A3B8"))
        for c in range(width):
            rect = QRectF(ox + c * cell, oy - axis_space, cell, axis_space)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, col_to_label(c))
        for r in range(height):
            rect = QRectF(ox - axis_space, oy + r * cell, axis_space, cell)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(r + 1))

        gap = max(2.0, cell * 0.055)
        rad = max(5.0, cell * 0.16)
        gem_radius = cell * 0.33

        active_phase: _AnimPhase | None = (
            self._phases[self._phase_index] if self.is_animating else None
        )
        phase_t = 0.0
        if active_phase is not None and active_phase.duration_s > 0.0:
            phase_t = max(
                0.0,
                min(1.0, (time.perf_counter() - self._phase_started_at) / active_phase.duration_s),
            )

        highlight_cleared = (
            active_phase.cleared if (active_phase is not None and active_phase.kind == "pop") else set()
        )
        self._draw_cell_backgrounds(
            painter,
            ox=ox,
            oy=oy,
            cell=cell,
            width=width,
            height=height,
            gap=gap,
            rad=rad,
            last_swap_cells=last_swap_cells,
            highlight_cleared=highlight_cleared,
            animating=active_phase is not None,
        )

        # Clip gems strictly to the board grid so newly spawned falling tiles enter cleanly from top
        grid_clip = QRectF(ox, oy, cell * width, cell * height)
        painter.save()
        painter.setClipRect(grid_clip)

        if active_phase is None:
            # Settled board
            for r in range(height):
                for c in range(width):
                    cx = ox + (c + 0.5) * cell
                    cy = oy + (r + 0.5) * cell
                    self._draw_gem(painter, board[r][c], cx, cy, gem_radius)

        elif active_phase.kind == "swap" and active_phase.swap is not None:
            eased = _ease_out_cubic(phase_t)
            p1, p2 = active_phase.swap
            src_board = active_phase.board
            for r in range(height):
                for c in range(width):
                    if (r, c) in (p1, p2):
                        continue
                    cx = ox + (c + 0.5) * cell
                    cy = oy + (r + 0.5) * cell
                    self._draw_gem(painter, src_board[r][c], cx, cy, gem_radius)

            # Draw the two sliding gems on top
            (r1, c1), (r2, c2) = p1, p2
            cx1 = ox + (c1 + (c2 - c1) * eased + 0.5) * cell
            cy1 = oy + (r1 + (r2 - r1) * eased + 0.5) * cell
            cx2 = ox + (c2 + (c1 - c2) * eased + 0.5) * cell
            cy2 = oy + (r2 + (r1 - r2) * eased + 0.5) * cell
            self._draw_gem(painter, src_board[r2][c2], cx2, cy2, gem_radius * 1.04)
            self._draw_gem(painter, src_board[r1][c1], cx1, cy1, gem_radius * 1.08)

        elif active_phase.kind == "pop":
            shrink_t = _ease_in_quad(phase_t)
            pop_scale = max(0.05, 1.0 - 0.92 * shrink_t)
            pop_alpha = max(0.0, 1.0 - shrink_t)
            src_board = active_phase.board
            for r in range(height):
                for c in range(width):
                    cx = ox + (c + 0.5) * cell
                    cy = oy + (r + 0.5) * cell
                    if (r, c) in active_phase.cleared:
                        self._draw_gem(
                            painter,
                            src_board[r][c],
                            cx,
                            cy,
                            gem_radius * pop_scale,
                            alpha=pop_alpha,
                        )
                    else:
                        self._draw_gem(painter, src_board[r][c], cx, cy, gem_radius)

            # Floating score / cascade callout over cleared cluster
            if active_phase.cleared and active_phase.points > 0:
                avg_r = sum(pos[0] for pos in active_phase.cleared) / len(active_phase.cleared)
                avg_c = sum(pos[1] for pos in active_phase.cleared) / len(active_phase.cleared)
                fx = ox + (avg_c + 0.5) * cell
                fy = oy + (avg_r + 0.5 - 0.35 * phase_t) * cell
                label = (
                    f"{active_phase.wave}x +{active_phase.points}"
                    if active_phase.wave >= 2
                    else f"+{active_phase.points}"
                )
                badge_font = QFont("Segoe UI")
                badge_font.setBold(True)
                badge_font.setPixelSize(max(13, int(cell * 0.34)))
                painter.setFont(badge_font)
                badge_color = QColor("#FDE047" if active_phase.wave >= 2 else "#F8FAFC")
                badge_color.setAlphaF(max(0.0, min(1.0, 1.15 - phase_t)))
                shadow = QColor(15, 23, 42)
                shadow.setAlphaF(badge_color.alphaF() * 0.85)
                text_rect = QRectF(fx - cell * 1.4, fy - cell * 0.4, cell * 2.8, cell * 0.8)
                painter.setPen(shadow)
                painter.drawText(
                    text_rect.translated(1.5, 1.5),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )
                painter.setPen(badge_color)
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, label)

        elif active_phase.kind == "fall":
            drop_t = _ease_gravity_drop(phase_t)
            for piece in active_phase.falls:
                cur_row = piece.from_row + (piece.to_row - piece.from_row) * drop_t
                cx = ox + (piece.col + 0.5) * cell
                cy = oy + (cur_row + 0.5) * cell
                self._draw_gem(painter, piece.token, cx, cy, gem_radius)

        painter.restore()

        # Clean centered Game Over overlay (wait until final cascade animation lands)
        if self._state and self._state.is_over and not self.is_animating:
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

            title = "Target Reached!" if self._state.won else "Out of Moves!"
            cleared = int(meta.get("tiles_cleared", 0)) if isinstance(meta, dict) else 0
            best_chain = int(meta.get("best_cascade", 0)) if isinstance(meta, dict) else 0
            stats_line = (
                f"Score: {self._state.score:,}  •  Cleared: {cleared}  •  Best: {best_chain}x"
            )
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


UI_SPEC_MATCH3 = GameUISpec(
    widget_factory=BoardMatch3Widget,
    controls_hint="Click 2 adjacent gems to swap  •  Right-Click: Cancel",
    human_turn_status="Click two adjacent gems to swap",
    win_status="Target Reached!",
    highlight_metric=("moves_left", "Moves Left"),
)
