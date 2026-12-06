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

### Decision Model Agents (Bifrost, OpenAI, Azure, or Gemini)

Install the OpenAI SDK extra (covers Bifrost, direct OpenAI, and Azure) and/or `llm-gemini` (for direct `google-genai`), then configure `.env` from `.env.example`:

```powershell
uv sync --extra llm-openai
# Optional for direct Google Gemini Decisions API:
uv sync --extra llm-gemini
```

Run a bounded live benchmark comparing decision models (via presets, `decision:<model>`, or `decision:<provider>:<model>`):

```powershell
uv run llm-game-bench bench --agents decision-gemini decision:openai:gpt-6-luna --seeds 1 --max-turns 15
# Watch a decision model play live in the GUI:
uv run llm-game-bench gui --agent decision --provider bifrost --model gemini/gemini-decision-1 --seed 42
```

Customize named model presets across providers by copying `models.example.toml` to `models.toml` (gitignored).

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
- `src/llm_game_bench/games/game_2048/` — Pure 4x4 2048 engine, 64-bit bitboard heuristics, and System-1 decision prompts
- `src/llm_game_bench/agents/` — `HumanAgent`, `RandomAgent`, `Heuristic2048Agent`, `Expectimax2048Agent`, and `DecisionAgent` (`agents/llm/`)
- `src/llm_game_bench/benchmark/` — JSONL per-turn logger (`runs/<run_id>/events.jsonl` + `summary.json`) & metric aggregation
- `src/llm_game_bench/gui/` — PySide6 desktop workbench (`WorkbenchWindow`, custom `Board2048Widget`, non-blocking `QThread` worker)
