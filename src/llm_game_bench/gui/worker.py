"""Background QThread worker for non-blocking agent move computation."""

from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from llm_game_bench.core.agent import Agent
from llm_game_bench.core.game import Game
from llm_game_bench.core.types import AgentResponse


class AgentMoveWorker(QThread):
    """Runs `agent.select_action(game_clone)` off the GUI thread."""

    move_ready = Signal(int, object)  # (generation_id, AgentResponse)
    worker_failed = Signal(int, str)  # (generation_id, error_message)

    def __init__(
        self,
        *,
        generation_id: int,
        agent: Agent,
        game_snapshot: Game,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.generation_id = generation_id
        self.agent = agent
        self.game_snapshot = game_snapshot

    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            response: AgentResponse = self.agent.select_action(self.game_snapshot)
            measured_ms = (time.perf_counter() - t0) * 1000.0
            if response.latency_ms <= 0:
                response = response.model_copy(update={"latency_ms": round(measured_ms, 3)})
            self.move_ready.emit(self.generation_id, response)
        except Exception as exc:  # noqa: BLE001
            self.worker_failed.emit(self.generation_id, f"{type(exc).__name__}: {exc}")
