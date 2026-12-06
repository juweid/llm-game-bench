"""Custom Qt board widgets and UI registry for registered games."""

from __future__ import annotations

from llm_game_bench.games.game_2048 import Game2048
from llm_game_bench.gui.widgets.base import (
    DEFAULT_GAME_UI_SPEC,
    BoardWidgetRegistry,
    GameBoardWidget,
    GameUISpec,
    GenericBoardWidget,
)
from llm_game_bench.gui.widgets.board_2048 import UI_SPEC_2048, Board2048Widget


def build_default_ui_registry() -> BoardWidgetRegistry:
    """Create a fresh BoardWidgetRegistry populated with built-in game widgets."""
    reg = BoardWidgetRegistry()
    reg.register(Game2048.name, UI_SPEC_2048)
    return reg


__all__ = [
    "Board2048Widget",
    "BoardWidgetRegistry",
    "DEFAULT_GAME_UI_SPEC",
    "GameBoardWidget",
    "GameUISpec",
    "GenericBoardWidget",
    "UI_SPEC_2048",
    "build_default_ui_registry",
]
