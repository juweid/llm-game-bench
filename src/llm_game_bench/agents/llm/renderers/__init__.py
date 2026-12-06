"""Observation image renderers and registry for multimodal agents."""

from llm_game_bench.agents.llm.renderers.base import (
    DEFAULT_IMAGE_DETAIL,
    DEFAULT_IMAGE_SIZE,
    SUPPORTED_IMAGE_DETAILS,
    BoardImageRenderer,
    ImageDetail,
    RendererRegistry,
)
from llm_game_bench.agents.llm.renderers.game_2048 import (
    render_2048_board_image,
    render_2048_board_png,
)
from llm_game_bench.agents.llm.renderers.game_match3 import (
    render_match3_board_image,
    render_match3_board_png,
)
from llm_game_bench.agents.llm.renderers.game_minesweeper import (
    render_minesweeper_board_image,
    render_minesweeper_board_png,
)
from llm_game_bench.agents.llm.renderers.game_snake import (
    render_snake_board_image,
    render_snake_board_png,
)

__all__ = [
    "BoardImageRenderer",
    "DEFAULT_IMAGE_DETAIL",
    "DEFAULT_IMAGE_SIZE",
    "ImageDetail",
    "RendererRegistry",
    "SUPPORTED_IMAGE_DETAILS",
    "render_2048_board_image",
    "render_2048_board_png",
    "render_match3_board_image",
    "render_match3_board_png",
    "render_minesweeper_board_image",
    "render_minesweeper_board_png",
    "render_snake_board_image",
    "render_snake_board_png",
]
