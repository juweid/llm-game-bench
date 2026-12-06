"""Custom Qt board widgets and UI registry for registered games."""

from __future__ import annotations

from llm_game_bench.games.game_2048 import Game2048
from llm_game_bench.games.minesweeper import GameMinesweeper
from llm_game_bench.games.snake import GameSnake
from llm_game_bench.gui.widgets.base import (
    DEFAULT_GAME_UI_SPEC,
    BoardWidgetRegistry,
    GameBoardWidget,
    GameUISpec,
    GenericBoardWidget,
)
from llm_game_bench.gui.widgets.board_2048 import UI_SPEC_2048, Board2048Widget
from llm_game_bench.gui.widgets.board_minesweeper import (
    UI_SPEC_MINESWEEPER,
    BoardMinesweeperWidget,
)
from llm_game_bench.gui.widgets.board_snake import UI_SPEC_SNAKE, BoardSnakeWidget


def build_default_ui_registry() -> BoardWidgetRegistry:
    """Create a fresh BoardWidgetRegistry populated with built-in game widgets."""
    reg = BoardWidgetRegistry()
    reg.register(Game2048.name, UI_SPEC_2048)
    reg.register(GameSnake.name, UI_SPEC_SNAKE)
    reg.register(GameMinesweeper.name, UI_SPEC_MINESWEEPER)
    return reg


__all__ = [
    "Board2048Widget",
    "BoardMinesweeperWidget",
    "BoardSnakeWidget",
    "BoardWidgetRegistry",
    "DEFAULT_GAME_UI_SPEC",
    "GameBoardWidget",
    "GameUISpec",
    "GenericBoardWidget",
    "UI_SPEC_2048",
    "UI_SPEC_MINESWEEPER",
    "UI_SPEC_SNAKE",
    "build_default_ui_registry",
]
