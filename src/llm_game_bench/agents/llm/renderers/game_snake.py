"""Token-efficient Pillow PNG renderer for Snake game states."""

from __future__ import annotations

import base64
import io

from PIL import Image, ImageDraw

from llm_game_bench.agents.llm.providers.base import ImagePart
from llm_game_bench.agents.llm.renderers.base import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    ImageDetail,
)
from llm_game_bench.core.types import GameState


def _lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    clamped = max(0.0, min(1.0, t))
    return (
        round(c1[0] + (c2[0] - c1[0]) * clamped),
        round(c1[1] + (c2[1] - c1[1]) * clamped),
        round(c1[2] + (c2[2] - c1[2]) * clamped),
    )


def _extract_snake_layout(
    state: GameState,
) -> tuple[int, int, list[tuple[int, int]], tuple[int, int] | None, str]:
    meta = state.metadata or {}
    board = state.board
    if isinstance(board, list) and board and isinstance(board[0], list):
        height = len(board)
        width = len(board[0])
    else:
        height = int(meta.get("height", 8))  # type: ignore[arg-type]
        width = int(meta.get("width", 8))  # type: ignore[arg-type]

    snake: list[tuple[int, int]] = []
    raw_snake = meta.get("snake")
    if isinstance(raw_snake, list):
        for seg in raw_snake:
            if isinstance(seg, (list, tuple)) and len(seg) == 2:
                snake.append((int(seg[0]), int(seg[1])))

    food: tuple[int, int] | None = None
    raw_food = meta.get("food")
    if isinstance(raw_food, (list, tuple)) and len(raw_food) == 2:
        food = (int(raw_food[0]), int(raw_food[1]))

    direction = str(meta.get("direction", "RIGHT")).upper()
    return width, height, snake, food, direction


def render_snake_board_png(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
) -> bytes:
    """Render a crisp `size x size` PNG of a Snake board with directional eyes & gradient."""
    side = max(96, int(size))
    width, height, snake, food, direction = _extract_snake_layout(state)

    img = Image.new("RGB", (side, side), "#111827")
    draw = ImageDraw.Draw(img)

    pad = max(6, round(side * 0.03))
    inner = side - 2 * pad
    cell = inner / max(width, height)
    ox = (side - cell * width) / 2.0
    oy = (side - cell * height) / 2.0

    # Board frame & checkerboard grid cells
    draw.rounded_rectangle(
        (round(ox - 2), round(oy - 2), round(ox + cell * width + 2), round(oy + cell * height + 2)),
        radius=6,
        fill="#1E293B",
        outline="#334155",
        width=2,
    )
    for r in range(height):
        for c in range(width):
            x0 = ox + c * cell
            y0 = oy + r * cell
            fill = "#1E293B" if (r + c) % 2 == 0 else "#243247"
            draw.rectangle((x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1), fill=fill)

    # Food apple
    if food is not None:
        fr, fc = food
        fx = ox + (fc + 0.5) * cell
        fy = oy + (fr + 0.5) * cell
        rad = cell * 0.34
        draw.ellipse((fx - rad, fy - rad, fx + rad, fy + rad), fill="#EF4444", outline="#FCA5A5", width=1)
        # Small green leaf highlight on top
        leaf_r = max(2.0, cell * 0.10)
        draw.ellipse(
            (fx - leaf_r * 0.4, fy - rad - leaf_r * 0.7, fx + leaf_r * 1.4, fy - rad + leaf_r * 0.8),
            fill="#4ADE80",
        )

    # Connected snake segments (drawn tail-to-head so head always sits on top)
    head_rgb = (34, 197, 94)    # #22C55E bright emerald
    neck_rgb = (22, 163, 74)    # #16A34A
    tail_rgb = (21, 101, 52)    # #156534 deep forest green
    seg_inset = cell * 0.10
    radius = max(3, round(cell * 0.24))
    n = len(snake)

    # Connectors between consecutive segments
    for idx in range(n - 1, 0, -1):
        r1, c1 = snake[idx]
        r2, c2 = snake[idx - 1]
        t = idx / max(1, n - 1)
        color = _lerp_color(neck_rgb, tail_rgb, t)
        x0 = ox + min(c1, c2) * cell + seg_inset
        y0 = oy + min(r1, r2) * cell + seg_inset
        x1 = ox + (max(c1, c2) + 1) * cell - seg_inset
        y1 = oy + (max(r1, r2) + 1) * cell - seg_inset
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=color)

    # Individual segment cells
    for idx in range(n - 1, -1, -1):
        r, c = snake[idx]
        inset = cell * (0.06 if idx == 0 else (0.16 if idx == n - 1 and n > 1 else 0.10))
        x0 = ox + c * cell + inset
        y0 = oy + r * cell + inset
        x1 = ox + (c + 1) * cell - inset
        y1 = oy + (r + 1) * cell - inset
        if idx == 0:
            color = head_rgb
        else:
            t = idx / max(1, n - 1)
            color = _lerp_color(neck_rgb, tail_rgb, t)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=color)

    # Directional eyes on the head so heading is unambiguous in a single frame
    if snake:
        hr, hc = snake[0]
        hx = ox + hc * cell
        hy = oy + hr * cell
        if direction == "RIGHT":
            eye_centers = [(hx + cell * 0.72, hy + cell * 0.32), (hx + cell * 0.72, hy + cell * 0.68)]
        elif direction == "LEFT":
            eye_centers = [(hx + cell * 0.28, hy + cell * 0.32), (hx + cell * 0.28, hy + cell * 0.68)]
        elif direction == "UP":
            eye_centers = [(hx + cell * 0.32, hy + cell * 0.28), (hx + cell * 0.68, hy + cell * 0.28)]
        else:  # DOWN
            eye_centers = [(hx + cell * 0.32, hy + cell * 0.72), (hx + cell * 0.68, hy + cell * 0.72)]

        eye_r = max(2.2, cell * 0.11)
        pupil_r = max(1.1, cell * 0.055)
        for ex, ey in eye_centers:
            draw.ellipse((ex - eye_r, ey - eye_r, ex + eye_r, ey + eye_r), fill="#F8FAFC")
            draw.ellipse((ex - pupil_r, ey - pupil_r, ex + pupil_r, ey + pupil_r), fill="#0F172A")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_snake_board_image(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
    detail: ImageDetail | None = DEFAULT_IMAGE_DETAIL,
) -> ImagePart:
    """Render a Snake `GameState` to a base64 PNG `ImagePart`."""
    png_bytes = render_snake_board_png(state, size=size)
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return ImagePart(
        data_base64=encoded,
        mime_type="image/png",
        detail=detail,
    )
