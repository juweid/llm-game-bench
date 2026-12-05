"""Structured JSONL per-turn logger and JSON run summary writer."""

from __future__ import annotations

from pathlib import Path
from typing import TextIO

from llm_game_bench.core.types import RunSummary, TurnRecord


class JSONLRunLogger:
    """Writes `events.jsonl` and `summary.json` into `<base_dir>/<run_id>/`."""

    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = Path(base_dir)
        self._run_dir: Path | None = None
        self._events_file: TextIO | None = None

    @property
    def run_dir(self) -> Path | None:
        return self._run_dir

    def start_run(
        self, run_id: str, game: str, agent: str, seed: int | None
    ) -> None:
        self.close()
        self._run_dir = self.base_dir / run_id
        self._run_dir.mkdir(parents=True, exist_ok=True)
        events_path = self._run_dir / "events.jsonl"
        self._events_file = events_path.open("w", encoding="utf-8")

    def log_turn(self, record: TurnRecord) -> None:
        if self._events_file is None:
            raise RuntimeError("start_run() must be called before log_turn().")
        self._events_file.write(record.model_dump_json() + "\n")
        self._events_file.flush()

    def finish_run(self, summary: RunSummary) -> None:
        self.close()
        if self._run_dir is not None:
            summary_path = self._run_dir / "summary.json"
            summary_path.write_text(
                summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )

    def close(self) -> None:
        if self._events_file is not None:
            self._events_file.close()
            self._events_file = None
