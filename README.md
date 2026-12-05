# llm-game-bench

A multi-game benchmarking workbench for evaluating classical solvers and LLM agents, starting with **2048** and a **PySide6 (Qt)** desktop GUI.

## Quickstart

Install dependencies with `uv`:

```powershell
uv sync
```

### Launch the PySide6 Desktop Workbench

```powershell
uv run llm-game-bench gui
# Or start directly with Expectimax watching seed 42:
uv run llm-game-bench gui --agent expectimax-2048 --seed 42
```

**Controls**
- **Human mode**: Arrow keys or `W/A/S/D` to slide tiles, `R` to restart.
- **AI watch mode**: `Space` to Play/Pause, `N` to step a single turn, slider to adjust delay, `R` to reset.

### Run Headless Multi-Seed Benchmarks

```powershell
uv run llm-game-bench bench --game 2048 --agents random heuristic-2048 expectimax-2048 --seeds 3 --expectimax-depth 3
```

### List Registered Games & Agents

```powershell
uv run llm-game-bench list
```

### Run Tests

```powershell
uv run pytest
```

## Project Layout

- `src/llm_game_bench/core/` — Game-agnostic contracts (`Game`, `Agent`, `Registry`, `MatchRunner`, Pydantic telemetry types)
- `src/llm_game_bench/games/game_2048/` — Pure 4x4 2048 engine + 64-bit bitboard heuristics
- `src/llm_game_bench/agents/` — `HumanAgent`, `RandomAgent`, `Heuristic2048Agent`, `Expectimax2048Agent` (Stage 2 LLM agents live under `agents/llm/`)
- `src/llm_game_bench/benchmark/` — JSONL per-turn logger (`runs/<run_id>/events.jsonl` + `summary.json`) & metric aggregation
- `src/llm_game_bench/gui/` — PySide6 desktop workbench (`WorkbenchWindow`, custom `Board2048Widget`, non-blocking `QThread` worker)
