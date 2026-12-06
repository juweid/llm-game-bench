"""Classical & search-based game solvers."""

from llm_game_bench.agents.solvers.expectimax_2048 import Expectimax2048Agent
from llm_game_bench.agents.solvers.heuristic_2048 import Heuristic2048Agent
from llm_game_bench.agents.solvers.match3_solver import LookaheadMatch3Agent
from llm_game_bench.agents.solvers.minesweeper_solver import ConstraintMinesweeperAgent
from llm_game_bench.agents.solvers.snake_solver import SafeBFSSnakeAgent

__all__ = [
    "ConstraintMinesweeperAgent",
    "Expectimax2048Agent",
    "Heuristic2048Agent",
    "LookaheadMatch3Agent",
    "SafeBFSSnakeAgent",
]
