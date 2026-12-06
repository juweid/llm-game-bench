# llm-game-bench

A multi-game benchmarking workbench for evaluating classical solvers, **Decision Models** (System 1), and **Generative / Reasoning LLMs** (System 2) across text, JSON, and multimodal image observations — starting with **2048** and a **PySide6 (Qt)** desktop GUI.

## Quickstart

Install dependencies with `uv`:

```powershell
uv sync
# OpenAI SDK extra (covers Bifrost, OpenAI, and Azure `/v1/decisions` + `/v1/responses`):
uv sync --extra llm-openai
# Optional for direct Google Gemini Decisions API (`google-genai`):
uv sync --extra llm-gemini
```

### Launch the PySide6 Desktop Workbench

```powershell
uv run llm-game-bench gui
# Or start directly with an agent & seed:
uv run llm-game-bench gui --agent expectimax-2048 --seed 42
uv run llm-game-bench gui --agent decision --provider bifrost --observation-mode image --seed 42
uv run llm-game-bench gui --agent llm --provider bifrost --reasoning-effort low --seed 42
```

**Controls**
- **Human mode**: Arrow keys or `W/A/S/D` to slide tiles, `R` to restart.
- **AI watch mode**: `Space` to Play/Pause, `N` to step a single turn, slider to adjust delay, `R` to reset.

### Run Headless Multi-Seed Benchmarks

```powershell
# Classical baselines:
uv run llm-game-bench bench --game 2048 --agents random heuristic-2048 expectimax-2048 --seeds 3 --expectimax-depth 3

# Decision Models & Reasoning LLMs (with prompt variants, vision, and reasoning effort):
uv run llm-game-bench bench --agents decision-gemini --prompt-variant corner-tl --observation-mode text --seeds 3
uv run llm-game-bench bench --agents decision-gemini --observation-mode image --image-detail low --seeds 1 --max-turns 30
uv run llm-game-bench bench --agents llm:bifrost:openai/gpt-5.4-mini --reasoning-effort low --seeds 1 --max-turns 20
```

## Configuring Providers & Model Presets (`models.toml` + `.env`)

1. Copy `.env.example` to `.env` (gitignored) and add your API keys / gateway URLs.
2. Copy `models.example.toml` to `models.toml` (gitignored) to configure:
   - **`[providers.<name>]`**: Define any custom provider instance (gateways, regional Azure endpoints, OpenRouter, etc.) mapped to a wire-protocol adapter:
     - `decision_api`: `"openai-decisions"` | `"azure-decisions"` (Microsoft Foundry `/providers/microsoft/v1/systemone` with native image `assets`) | `"gemini-decisions"`
     - `llm_api`: `"openai-responses"` (`/v1/responses` with structured JSON output and reasoning effort)
   - **`[decision.<alias>]`**: Decision Model presets with `supports_images = true | false`.
   - **`[llm.<alias>]`**: Generative/Reasoning LLM presets with `supports_images`, `supports_reasoning`, `reasoning_efforts`, and `supports_structured_output`.

The GUI and CLI dynamically filter providers, observation modes (`text`, `json`, `image`), and reasoning effort levels based on each configured model's capabilities.

### List Registered Games, Providers & Presets

```powershell
uv run llm-game-bench list
```

### Run Tests

```powershell
uv run pytest
```

## Project Layout

- `src/llm_game_bench/core/` — Pure game-agnostic contracts (`Game`, `Agent`, `Registry`, `MatchRunner`, Pydantic telemetry types with `reasoning_tokens` & `agent_config`)
- `src/llm_game_bench/games/game_2048/` — Pure 4×4 2048 engine and 64-bit bitboard heuristics (zero LLM imports)
- `src/llm_game_bench/agents/` — Classical solvers (`HumanAgent`, `RandomAgent`, `Heuristic2048Agent`, `Expectimax2048Agent`) and `agents/llm/`:
  - `decision_agent.py` & `llm_agent.py` — System-1 `DecisionAgent` and System-2 `LLMAgent`
  - `providers/` — Wire-protocol adapters (`openai_decisions.py`, `azure_decisions.py`, `gemini_decisions.py`, `openai_responses.py`)
  - `prompts/` — Decoupled `PromptRegistry` with named A/B variants (`default`, `minimal`, `strategy`, `corner-tl`)
  - `renderers/` — Decoupled `RendererRegistry` with token-efficient Pillow PNG board renderer (default `288×288`)
  - `config.py` — Declarative `[providers.*]`, `[decision.*]`, and `[llm.*]` loader
- `src/llm_game_bench/bootstrap.py` — Explicit composition root wiring games, prompts, renderers, and agents
- `src/llm_game_bench/benchmark/` — JSONL per-turn logger (`runs/<run_id>/events.jsonl` + `summary.json`) & metric aggregation
- `src/llm_game_bench/gui/` — PySide6 desktop workbench (`WorkbenchWindow`, `Board2048Widget`, non-blocking `QThread` worker)
