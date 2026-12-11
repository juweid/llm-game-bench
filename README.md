# llm-game-bench

A multi-game benchmarking workbench for evaluating classical solvers, **Decision Models** (System 1), and **Generative / Reasoning LLMs** (System 2) across `text`, `json`, and `image` observations—through an interactive **PySide6 (Qt)** desktop GUI or headless multi-seed CLI benchmarks.

## Games

| Game | Rules | Classical Baselines | Human Controls |
| :--- | :--- | :--- | :--- |
| **`2048`** | `4×4` sliding-tile puzzle with seeded spawns | `heuristic-2048` (1-ply), `expectimax-2048` (search) | Arrow keys / `W/A/S/D` |
| **`snake`** | `8×8` Snake with deterministic apple spawns | `bfs-snake` (Safe BFS with tail-reachability check) | Real-time Arrows / `W/A/S/D`, `Space` to pause |
| **`minesweeper`** | `9×9`, 10 mines, pre-opened no-guess boards, reveal-only | `constraint-minesweeper` (subset deduction + exact component probabilities) | Left-click to reveal, Right-click to flag |
| **`match3`** | `6×6`, 5 color+shape gems, 25 moves, chain cascades | `lookahead-match3` (fair 2-ply gravity lookahead) | Click 2 adjacent gems to swap, Right-click/`Esc` to cancel |

## Benchmarks

All charts below use **5 fixed seeds (`0..4`)**, the **`minimal` prompt**, **`legal` action space**, and all three observation modes (`text`, `json`, `image`), with bars showing mean score, white dots showing individual seeds, and right-hand columns listing `AVG`, `BEST`, mean latency, and cost per 100 turns (`$/100T`).

### 2048

![2048 Benchmark — Score, Latency & Cost by Model & Mode](docs/benchmarks/2048.png)

### Snake

![Snake Benchmark — Score, Latency & Cost by Model & Mode](docs/benchmarks/snake.png)

### Match-3

![Match-3 Benchmark — Score, Latency & Cost by Model & Mode](docs/benchmarks/match3.png)

### Minesweeper

*Chart omitted:* Single-pass System-1 Decision Models perform very poorly on Minesweeper with `minimal` prompting (all 10 tested models scored below `Random (26)`).

## Quickstart

Install dependencies with `uv`:

```powershell
uv sync
# OpenAI SDK extra (covers Bifrost, OpenAI, and Azure `/v1/decisions` + `/v1/responses`):
uv sync --extra llm-openai
# Optional for direct Google Gemini Decisions API (`google-genai`):
uv sync --extra llm-gemini
```

### Launch the Desktop Workbench

```powershell
uv run llm-game-bench gui
# Or open directly on a specific game, agent, and seed:
uv run llm-game-bench gui --game match3 --agent lookahead-match3 --seed 42
uv run llm-game-bench gui --game minesweeper --agent decision --provider bifrost --observation-mode image --seed 42
uv run llm-game-bench gui --game minesweeper --agent llm --provider bifrost --reasoning-effort low --seed 42
```

**Workbench Controls**
- **Human mode**: Play directly on the board with the game's keyboard or mouse controls; press `R` to restart.
- **AI watch mode**: `Space` to Play/Pause (or Restart once finished), `N` to step a single turn, delay slider to adjust speed, `R` to reset.
- **Status & telemetry**: Live score, turns, latency, token usage (including reasoning tokens), invalid attempts, color-coded status badges (`Thinking...` with elapsed timer, `Running`, `Paused`, `Won`, `Game Over`, `Forfeited`), and an alert banner whenever a run forfeits or hits an API error.

### Run Headless Multi-Seed Benchmarks

```powershell
# Classical baselines:
uv run llm-game-bench bench --game 2048 --agents random heuristic-2048 expectimax-2048 --seeds 3 --expectimax-depth 3
uv run llm-game-bench bench --game snake --agents random bfs-snake --seeds 5
uv run llm-game-bench bench --game minesweeper --agents random constraint-minesweeper --seeds 10
uv run llm-game-bench bench --game match3 --agents random lookahead-match3 --seeds 10

# Multi-mode parallel benchmark with resume & automatic chart/report generation:
uv run llm-game-bench bench --game 2048 --agents all-decision --prompt-variant minimal --observation-modes text json image --seeds 5 --workers 10 --resume --output-dir runs/2048_decisions
uv run llm-game-bench bench --game match3 --agents llm-gemini-3-5-flash-lite --prompt-variant minimal --observation-modes text json image --reasoning-efforts low medium --seeds 5 --workers 15 --resume --output-dir runs/match3_decisions

# Regenerate report.md, results.csv, and charts/score_by_mode.png from saved runs:
uv run llm-game-bench report runs/match3_decisions --game match3

# Export any logged run as an animated replay GIF:
uv run llm-game-bench gif runs/<experiment>/<run_id> --fps 12 --size 384
```

## Settings & Strategies

Every option below is available in both the GUI **Match Setup** sidebar and the CLI (`llm-game-bench bench` / `gui`):

### Agent Types
- **`human`**: Interactive play on the board.
- **`random`**: Uniform random legal move baseline across all games.
- **Classical solvers**: Game-specific deterministic baselines (`heuristic-2048`, `expectimax-2048`, `bfs-snake`, `constraint-minesweeper`, `lookahead-match3`).
- **Decision Models (`decision` / named presets)**: System-1 models queried via `/v1/decisions` returning calibrated probabilities over choices, predicates, or score rubrics in a single forward pass.
- **Generative / Reasoning LLMs (`llm` / named presets)**: System-2 models queried via `/v1/responses` with structured JSON output and configurable reasoning effort.

### Match & Observation Settings
- **Rules / Action Space (`--action-space legal | all`)**:
  - `legal`: Only currently legal moves are presented as candidates.
  - `all`: The entire game action space is exposed (e.g., all 4 directions in 2048, all 81 cells in Minesweeper, all 60 adjacent swaps in Match-3), testing whether a model understands move legality on its own.
- **Invalid Move Policy (`--invalid-policy forfeit | prob_fallback | random_fallback`)**:
  - What happens if a model still chooses an illegal action after retries (`--max-retries`, default `3`): end the run immediately (`forfeit`), pick the highest-ranked legal action from the model's calibrated scores (`prob_fallback`, Decision Models only—especially useful with `factored` or `all` moves), or pick a random legal move (`random_fallback`).
- **Observation Mode (`--observation-mode text | json | image`)**:
  - `text`: Compact ASCII grid + status summary.
  - `json`: Machine-readable board and game metrics.
  - `image`: Crisp rendered PNG board (default `288×288`, configurable via `--image-size` and `--image-detail low | auto | high`), with coordinate axis labels on grid games and distinct color+shape gems in Match-3.
- **Reasoning Effort (`--reasoning-effort`)**:
  - Controls System-2 thinking budget (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), automatically filtered to the levels supported by the selected model.
- **Run Logging**:
  - Enabled by default (`--no-logs` to disable in CLI, checkbox in GUI). Saves per-turn traces to `runs/<run_id>/events.jsonl` and aggregated metrics to `runs/<run_id>/summary.json`.

### Prompt & Decision Strategies (`--prompt-variant`)
- **`default` / `minimal`** *(all games)*: Concise rules only, selecting a move in one categorical choice.
- **`strategy`** *(all games)*: Adds concise domain heuristics (e.g., monotonicity/cornering in 2048, tail safety in Snake, logical clue deduction in Minesweeper, 4+/L/T matches and low-row cascades in Match-3).
- **`corner-tl`** *(2048)*: Explicit top-left anchor heuristic.
- **`factored`** *(Minesweeper, Match-3)*: Splits spatial actions into two parallel choices answered in a single API call—`col` + `row` in Minesweeper, and `anchor_cell` + `swap_dir` (`RIGHT`/`DOWN`) in Match-3—combining their joint probabilities and scaling cleanly to large boards.
- **`scored`** *(Minesweeper, Match-3)*: Evaluates every candidate move independently in one multi-question call rather than picking from a single list:
  - *Minesweeper*: Binary `P(safe)` predicate per unrevealed cell.
  - *Match-3*: 4-level move-quality rubric (`invalid` → `basic_3` → `good_3_cascade` → `great_4plus`) per swap.
- **`scored-frontier`** *(Minesweeper)*: Restricts `P(safe)` scoring to unrevealed cells bordering revealed numbers (and a compact 9-cell opening set on turn 1).
- **`scored-frontier-mine`** *(Minesweeper)*: Asks `P(mine)` on frontier cells instead and selects the lowest mine probability.

## Configuring Providers & Model Presets (`models.toml` + `.env`)

1. Copy `.env.example` to `.env` (gitignored) and add your API keys / gateway URLs.
2. Copy `models.example.toml` to `models.toml` (gitignored) to configure:
   - **`[providers.<name>]`**: Define any provider endpoint (gateways, regional Azure endpoints, OpenRouter, etc.) mapped to a protocol adapter:
     - `decision_api`: `"openai-decisions"` | `"azure-decisions"` | `"gemini-decisions"` | `"openrouter-decisions"`
     - `llm_api`: `"openai-responses"`
   - **`[decision.<alias>]`**: Decision Model presets with `supports_images = true | false`.
   - **`[llm.<alias>]`**: Generative/Reasoning LLM presets with `supports_images`, `supports_reasoning`, `reasoning_efforts`, and `supports_structured_output`.

The GUI and CLI automatically filter available providers, observation modes, prompt variants, and reasoning efforts based on each configured game and model.

### Useful Commands

```powershell
# List all registered games, agents, providers, and model presets:
uv run llm-game-bench list

# Run the test suite:
uv run pytest
```

## Project Layout

- `src/llm_game_bench/core/` — Game-agnostic interfaces (`Game`, `Agent`, `Registry`, `MatchRunner`, telemetry models)
- `src/llm_game_bench/games/` — Game engines (`game_2048/`, `snake/`, `minesweeper/`, `match3/`)
- `src/llm_game_bench/agents/` — `HumanAgent`, `RandomAgent`, classical `solvers/`, and `llm/` (agents, decision planners, providers, prompts, board image renderers, TOML config loader)
- `src/llm_game_bench/benchmark/` — JSONL turn logger, parallel/resumable multi-mode suite, metric aggregation, SVG/PNG chart renderer (`charts.py`), and animated GIF replay exporter (`replay.py`)
- `src/llm_game_bench/gui/` — PySide6 desktop workbench (`WorkbenchWindow` and per-game `widgets/`)
- `src/llm_game_bench/bootstrap.py` — Wires games, solvers, prompts, renderers, and presets
