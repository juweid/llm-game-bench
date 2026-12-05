"""Human player agent (primarily driven by GUI keyboard events)."""

from __future__ import annotations

import time

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse


class HumanAgent(Agent):
    """Interactive human player.

    In the PySide6 GUI, keyboard inputs are routed directly to the board.
    If used in a headless/terminal runner, falls back to stdin prompts.
    """

    name = "human"
    display_name = "Human Player"
    is_human = True

    def select_action(self, game: Game) -> AgentResponse:
        legal = game.legal_actions()
        t0 = time.perf_counter()
        print(game.format_observation("text"))
        while True:
            raw = input(f"Enter action ({'/'.join(legal)}): ").strip().upper()
            if raw in legal:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return AgentResponse(
                    action=raw,
                    latency_ms=round(latency_ms, 3),
                    raw_output=raw,
                )
            print(f"Illegal action '{raw}'. Choose from: {', '.join(legal)}")
