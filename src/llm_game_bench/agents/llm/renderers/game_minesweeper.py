"""Token-efficient Pillow PNG renderer for Minesweeper with coordinate labels."""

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
from llm_game_bench.agents.llm.renderers.game_2048 import _load_bold_font
from llm_game_bench.core.types import GameState
from llm_game_bench.games.minesweeper.engine import col_to_label

# High-contrast clue number palette on dark revealed cells
CLUE_COLORS: dict[str, str] = {
    "1": "#60A5FA",  # bright blue
    "2": "#4ADE80",  # green
    "3": "#F87171",  # coral red
    "4": "#A78BFA",  # violet
    "5": "#FBBF24",  # amber
    "6": "#22D3EE",  # cyan
    "7": "#F472B6",  # pink
    "8": "#E2E8F0",  # light slate
}


def _extract_grid(state: GameState) -> list[list[str]]:
    raw = state.board
    if not isinstance(raw, list) or not raw or not isinstance(raw[0], list):
        raise ValueError(f"Expected 2D list for Minesweeper board, got {type(raw).__name__}.")
    return [[str(cell) for cell in row] for row in raw]


def render_minesweeper_board_png(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
) -> bytes:
    """Render a crisp `size x size` PNG of Minesweeper with A..I / 1..9 axis labels."""
    side = max(128, int(size))
    grid = _extract_grid(state)
    height = len(grid)
    width = len(grid[0])

    img = Image.new("RGB", (side, side), "#0F172A")
    draw = ImageDraw.Draw(img)

    pad = max(4, round(side * 0.02))
    # Reserve crisp axis label gutter on top and left
    axis_space = max(16, round(side * 0.085))
    avail_w = side - axis_space - pad * 2
    avail_h = side - axis_space - pad * 2
    cell = min(avail_w / width, avail_h / height)
    grid_w = cell * width
    grid_h = cell * height
    ox = pad + axis_space + (avail_w - grid_w) / 2.0
    oy = pad + axis_space + (avail_h - grid_h) / 2.0

    axis_font = _load_bold_font(max(9, round(min(axis_space * 0.62, cell * 0.48))))
    clue_font = _load_bold_font(max(10, round(cell * 0.62)))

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
        radius=5,
        fill="#1E293B",
        outline="#334155",
        width=1,
    )

    gap = max(1.0, cell * 0.06)
    rad = max(2, round(cell * 0.12))

    for r in range(height):
        for c in range(width):
            token = grid[r][c]
            x0 = ox + c * cell + gap
            y0 = oy + r * cell + gap
            x1 = ox + (c + 1) * cell - gap
            y1 = oy + (r + 1) * cell - gap
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0

            if token == "#":
                # Raised unrevealed tile
                draw.rounded_rectangle(
                    (x0, y0, x1, y1),
                    radius=rad,
                    fill="#3B4C66",
                    outline="#5B6E8C",
                    width=1,
                )
            elif token == "F":
                # Flagged tile
                draw.rounded_rectangle(
                    (x0, y0, x1, y1),
                    radius=rad,
                    fill="#3B4C66",
                    outline="#F59E0B",
                    width=1,
                )
                pole_x = cx - cell * 0.10
                draw.line(
                    (pole_x, cy - cell * 0.24, pole_x, cy + cell * 0.24),
                    fill="#E2E8F0",
                    width=max(1, round(cell * 0.07)),
                )
                draw.polygon(
                    [
                        (pole_x, cy - cell * 0.24),
                        (pole_x + cell * 0.28, cy - cell * 0.10),
                        (pole_x, cy + cell * 0.04),
                    ],
                    fill="#F97316",
                )
            elif token in ("*", "X"):
                bg = "#DC2626" if token == "X" else "#1E293B"
                draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=bg)
                mr = cell * 0.24
                draw.ellipse((cx - mr, cy - mr, cx + mr, cy + mr), fill="#0F172A" if token == "X" else "#EF4444")
            else:
                # Revealed safe cell ('.' or '1'..'8')
                draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill="#162032")
                if token in CLUE_COLORS:
                    draw.text((cx, cy), token, fill=CLUE_COLORS[token], font=clue_font, anchor="mm")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_minesweeper_board_image(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
    detail: ImageDetail | None = DEFAULT_IMAGE_DETAIL,
) -> ImagePart:
    """Render a Minesweeper `GameState` to a base64 PNG `ImagePart`."""
    png_bytes = render_minesweeper_board_png(state, size=size)
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return ImagePart(
        data_base64=encoded,
        mime_type="image/png",
        detail=detail,
    )
