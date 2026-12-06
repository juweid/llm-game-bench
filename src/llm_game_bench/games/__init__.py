"""Built-in game implementations."""

from llm_game_bench.games.game_2048 import Game2048
from llm_game_bench.games.match3 import GameMatch3
from llm_game_bench.games.minesweeper import GameMinesweeper
from llm_game_bench.games.snake import GameSnake

__all__ = ["Game2048", "GameMatch3", "GameMinesweeper", "GameSnake"]
