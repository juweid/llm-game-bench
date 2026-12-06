"""Token-efficient Pillow PNG renderer for Match-3 with distinct color + shape gems."""

from __future__ import annotations

import base64
import io
import math

from PIL import Image, ImageDraw

from llm_game_bench.agents.llm.providers.base import ImagePart
from llm_game_bench.agents.llm.renderers.base import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    ImageDetail,
)
from llm_game_bench.agents.llm.renderers.game_2048 import _load_bold_font
from llm_game_bench.core.types import GameState
from llm_game_bench.games.match3.engine import col_to_label

# High-contrast (fill, outline) palette paired with distinct geometric shapes
GEM_PALETTE: dict[str, tuple[str, str]] = {
    "R": ("#EF4444", "#FCA5A5"),  # Red Circle
    "G": ("#22C55E", "#86EFAC"),  # Green Triangle
    "B": ("#3B82F6", "#93C5FD"),  # Blue Diamond
    "Y": ("#EAB308", "#FEF08A"),  # Yellow Square
    "P": ("#A855F7", "#D8B4FE"),  # Purple Hexagon
    "O": ("#F97316", "#FDBA74"),  # Orange Star
    "C": ("#06B6D4", "#67E8F9"),  # Cyan Octagon
}


def _extract_grid(state: GameState) -> list[list[str]]:
    raw = state.board
    if not isinstance(raw, list) or not raw or not isinstance(raw[0], list):
        raise ValueError(f"Expected 2D list for Match-3 board, got {type(raw).__name__}.")
    return [[str(cell) for cell in row] for row in raw]


def _regular_polygon(
    cx: float,
    cy: float,
    radius: float,
    sides: int,
    *,
    angle_offset_deg: float = -90.0,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(sides):
        ang = math.radians(angle_offset_deg + i * (360.0 / sides))
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    return pts


def _star_polygon(
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    points: int = 5,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(points * 2):
        r = outer_r if i % 2 == 0 else inner_r
        ang = math.radians(-90.0 + i * (180.0 / points))
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _draw_gem(
    draw: ImageDraw.ImageDraw,
    token: str,
    cx: float,
    cy: float,
    radius: float,
    outline_w: int,
) -> None:
    fill, outline = GEM_PALETTE.get(token, ("#94A3B8", "#E2E8F0"))

    if token == "R":
        # Red Circle
        r = radius * 0.92
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=outline_w)
    elif token == "G":
        # Green Upward Triangle
        pts = [
            (cx, cy - radius * 0.98),
            (cx + radius * 0.96, cy + radius * 0.80),
            (cx - radius * 0.96, cy + radius * 0.80),
        ]
        draw.polygon(pts, fill=fill, outline=outline, width=outline_w)
    elif token == "B":
        # Blue Diamond
        r = radius * 1.02
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        draw.polygon(pts, fill=fill, outline=outline, width=outline_w)
    elif token == "Y":
        # Yellow Rounded Square
        r = radius * 0.82
        draw.rounded_rectangle(
            (cx - r, cy - r, cx + r, cy + r),
            radius=max(2, round(radius * 0.22)),
            fill=fill,
            outline=outline,
            width=outline_w,
        )
    elif token == "P":
        # Purple Hexagon
        pts = _regular_polygon(cx, cy, radius * 0.98, 6, angle_offset_deg=-30.0)
        draw.polygon(pts, fill=fill, outline=outline, width=outline_w)
    elif token == "O":
        # Orange 5-point Star
        pts = _star_polygon(cx, cy, radius * 1.02, radius * 0.48, points=5)
        draw.polygon(pts, fill=fill, outline=outline, width=outline_w)
    else:
        # Cyan Octagon (or fallback)
        pts = _regular_polygon(cx, cy, radius * 0.95, 8, angle_offset_deg=-22.5)
        draw.polygon(pts, fill=fill, outline=outline, width=outline_w)


def render_match3_board_png(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
) -> bytes:
    """Render a crisp `size x size` PNG of Match-3 with A..F / 1..6 axis labels."""
    side = max(128, int(size))
    grid = _extract_grid(state)
    height = len(grid)
    width = len(grid[0])

    img = Image.new("RGB", (side, side), "#0F172A")
    draw = ImageDraw.Draw(img)

    pad = max(4, round(side * 0.02))
    axis_space = max(18, round(side * 0.09))
    avail_w = side - axis_space - pad * 2
    avail_h = side - axis_space - pad * 2
    cell = min(avail_w / width, avail_h / height)
    grid_w = cell * width
    grid_h = cell * height
    ox = pad + axis_space + (avail_w - grid_w) / 2.0
    oy = pad + axis_space + (avail_h - grid_h) / 2.0

    axis_font = _load_bold_font(max(10, round(min(axis_space * 0.62, cell * 0.42))))

    # Column labels along top
    for c in range(width):
        cx = ox + (c + 0.5) * cell
        cy = oy - axis_space * 0.5
        draw.text((cx, cy), col_to_label(c), fill="#94A3B8", font=axis_font, anchor="mm")

    # Row labels along left
    for r in range(height):
        rx = ox - axis_space * 0.5
        ry = oy + (r + 0.5) * cell
        draw.text((rx, ry), str(r + 1), fill="#94A3B8", font=axis_font, anchor="mm")

    # Board frame
    draw.rounded_rectangle(
        (round(ox - 2), round(oy - 2), round(ox + grid_w + 2), round(oy + grid_h + 2)),
        radius=6,
        fill="#1E293B",
        outline="#334155",
        width=1,
    )

    gap = max(1.5, cell * 0.05)
    rad = max(3, round(cell * 0.14))
    gem_radius = cell * 0.34
    outline_w = max(1, round(cell * 0.045))

    for r in range(height):
        for c in range(width):
            token = grid[r][c]
            x0 = ox + c * cell + gap
            y0 = oy + r * cell + gap
            x1 = ox + (c + 1) * cell - gap
            y1 = oy + (r + 1) * cell - gap
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0

            # Subtle checkerboard cell backing for fast visual row/col alignment
            cell_bg = "#162032" if (r + c) % 2 == 0 else "#1B283D"
            draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=cell_bg)
            _draw_gem(draw, token, cx, cy, gem_radius, outline_w)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_match3_board_image(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
    detail: ImageDetail | None = DEFAULT_IMAGE_DETAIL,
) -> ImagePart:
    """Render a Match-3 `GameState` to a base64 PNG `ImagePart`."""
    png_bytes = render_match3_board_png(state, size=size)
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return ImagePart(
        data_base64=encoded,
        mime_type="image/png",
        detail=detail,
    )
