"""Token-efficient Pillow PNG renderer for 2048 game states."""

from __future__ import annotations

import base64
import io
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from llm_game_bench.agents.llm.providers.base import ImagePart
from llm_game_bench.agents.llm.renderers.base import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    ImageDetail,
)
from llm_game_bench.core.types import GameState

# High-contrast 2048 tile palette: value -> (background_hex, text_hex)
TILE_COLORS_2048: dict[int, tuple[str, str]] = {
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

_FONT_CANDIDATES: tuple[str, ...] = (
    "segoeuib.ttf",
    "arialbd.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
    "segoeui.ttf",
    "arial.ttf",
)


@lru_cache(maxsize=64)
def _load_bold_font(pixel_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(10, int(pixel_size))
    for font_name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font_name, size=px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def _extract_grid(state: GameState) -> list[list[int]]:
    raw = state.board
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected a 2D list for 2048 board, got {type(raw).__name__}.")
    grid: list[list[int]] = []
    for row in raw:
        if not isinstance(row, list):
            raise ValueError("Expected each row in 2048 board to be a list of integers.")
        grid.append([int(cell) for cell in row])
    return grid


def render_2048_board_png(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
) -> bytes:
    """Render a crisp, high-contrast `size x size` PNG of a 2048 board."""
    side = max(96, int(size))
    grid = _extract_grid(state)
    n = len(grid)

    img = Image.new("RGB", (side, side), "#1A2230")
    draw = ImageDraw.Draw(img)

    gap = max(4, round(side * 0.032))
    cell = (side - gap * (n + 1)) / n
    radius = max(3, round(cell * 0.14))

    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            x0 = round(gap + c * (cell + gap))
            y0 = round(gap + r * (cell + gap))
            x1 = round(x0 + cell)
            y1 = round(y0 + cell)

            bg_hex, fg_hex = TILE_COLORS_2048.get(val, ("#EC4899", "#FFFFFF"))
            draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=bg_hex)

            if val != 0:
                text = str(val)
                digits = len(text)
                scale = (
                    0.50
                    if digits <= 2
                    else (0.40 if digits == 3 else (0.32 if digits == 4 else 0.25))
                )
                font = _load_bold_font(max(10, round(cell * scale)))
                cx = (x0 + x1) / 2.0
                cy = (y0 + y1) / 2.0
                draw.text((cx, cy), text, fill=fg_hex, font=font, anchor="mm")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_2048_board_image(
    state: GameState,
    *,
    size: int = DEFAULT_IMAGE_SIZE,
    detail: ImageDetail | None = DEFAULT_IMAGE_DETAIL,
) -> ImagePart:
    """Render a 2048 `GameState` to a base64 PNG `ImagePart`."""
    png_bytes = render_2048_board_png(state, size=size)
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return ImagePart(
        data_base64=encoded,
        mime_type="image/png",
        detail=detail,
    )
