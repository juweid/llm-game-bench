"""Composition root: builds the default Registry of built-in games, prompts, and agents."""

from __future__ import annotations

from functools import partial

from llm_game_bench.agents import (
    ConstraintMinesweeperAgent,
    DecisionAgent,
    Expectimax2048Agent,
    Heuristic2048Agent,
    HumanAgent,
    LLMAgent,
    LookaheadMatch3Agent,
    RandomAgent,
    SafeBFSSnakeAgent,
)
from llm_game_bench.agents.llm.config import load_decision_presets, load_llm_presets
from llm_game_bench.agents.llm.prompts import (
    PROMPT_VARIANTS_2048,
    PROMPT_VARIANTS_MATCH3,
    PROMPT_VARIANTS_MINESWEEPER,
    PROMPT_VARIANTS_SNAKE,
    PromptRegistry,
)
from llm_game_bench.agents.llm.renderers import (
    RendererRegistry,
    render_2048_board_image,
    render_match3_board_image,
    render_minesweeper_board_image,
    render_snake_board_image,
)
from llm_game_bench.core.registry import AgentSpec, GameSpec, Registry
from llm_game_bench.games import Game2048, GameMatch3, GameMinesweeper, GameSnake


def build_default_prompt_registry() -> PromptRegistry:
    """Create a fresh PromptRegistry populated with built-in per-game prompt specs."""
    prompts = PromptRegistry()
    for variant, spec in PROMPT_VARIANTS_2048.items():
        prompts.register(Game2048.name, spec, variant=variant)
    for variant, spec in PROMPT_VARIANTS_SNAKE.items():
        prompts.register(GameSnake.name, spec, variant=variant)
    for variant, spec in PROMPT_VARIANTS_MINESWEEPER.items():
        prompts.register(GameMinesweeper.name, spec, variant=variant)
    for variant, spec in PROMPT_VARIANTS_MATCH3.items():
        prompts.register(GameMatch3.name, spec, variant=variant)
    return prompts


def build_default_renderer_registry() -> RendererRegistry:
    """Create a fresh RendererRegistry populated with built-in board image renderers."""
    renderers = RendererRegistry()
    renderers.register(Game2048.name, render_2048_board_image)
    renderers.register(GameSnake.name, render_snake_board_image)
    renderers.register(GameMinesweeper.name, render_minesweeper_board_image)
    renderers.register(GameMatch3.name, render_match3_board_image)
    return renderers


def build_default_registry() -> Registry:
    """Create a fresh Registry populated with all built-in games and agents."""
    reg = Registry()
    prompts = build_default_prompt_registry()
    renderers = build_default_renderer_registry()

    # ---- Built-in Games ----
    reg.register_game(
        GameSpec(
            name=Game2048.name,
            display_name=Game2048.display_name,
            factory=Game2048,
            description="Classic 4x4 sliding-tile puzzle with deterministic seeded spawns.",
        )
    )
    reg.register_game(
        GameSpec(
            name=GameSnake.name,
            display_name=GameSnake.display_name,
            factory=GameSnake,
            description="Classic 8x8 Snake with deterministic apple spawns and real-time human steering.",
        )
    )
    reg.register_game(
        GameSpec(
            name=GameMinesweeper.name,
            display_name=GameMinesweeper.display_name,
            factory=GameMinesweeper,
            description="Classic 9x9 Minesweeper (10 mines) with pre-opened deterministic no-guess boards and multi-planner support.",
        )
    )
    reg.register_game(
        GameSpec(
            name=GameMatch3.name,
            display_name=GameMatch3.display_name,
            factory=GameMatch3,
            description="Classic 6x6 Match-3 (5 gems, 25 moves) with gravity cascades and multi-planner scoring.",
        )
    )

    # ---- Built-in Agents ----
    reg.register_agent(
        AgentSpec(
            name="human",
            display_name="Human Player",
            factory=HumanAgent,
            compatible_games=None,
            is_human=True,
            kind="human",
            description="Play interactively using the active game's keyboard or mouse controls.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="random",
            display_name="Random Baseline",
            factory=RandomAgent,
            compatible_games=None,
            kind="classical",
            description="Selects uniformly at random among legal moves.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="heuristic-2048",
            display_name="Heuristic (1-ply)",
            factory=Heuristic2048Agent,
            compatible_games=(Game2048.name,),
            kind="classical",
            description="Fast 1-ply lookahead using 2048 monotonicity, empty-cell, and merge heuristics.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="expectimax-2048",
            display_name="Expectimax (Optimal Solver)",
            factory=Expectimax2048Agent,
            compatible_games=(Game2048.name,),
            kind="classical",
            description="Depth-limited Expectimax search with probability pruning and transposition caching.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="bfs-snake",
            display_name="Safe BFS (Snake Solver)",
            factory=SafeBFSSnakeAgent,
            compatible_games=(GameSnake.name,),
            kind="classical",
            description="Shortest-path BFS to apple with tail-reachability safety check and open-area fallback.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="constraint-minesweeper",
            display_name="Constraint Solver (Minesweeper)",
            factory=ConstraintMinesweeperAgent,
            compatible_games=(GameMinesweeper.name,),
            kind="classical",
            description="Coupled-subset logical deduction with exact component mine probability fallback.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="lookahead-match3",
            display_name="Lookahead Solver (Match-3)",
            factory=LookaheadMatch3Agent,
            compatible_games=(GameMatch3.name,),
            kind="classical",
            description="Fair 2-ply deterministic gravity & cascade lookahead without peeking at unseen refills.",
        )
    )
    reg.register_agent(
        AgentSpec(
            name="decision",
            display_name="Decision Agent",
            factory=partial(
                DecisionAgent,
                prompt_registry=prompts,
                renderer_registry=renderers,
            ),
            compatible_games=None,
            kind="decision",
            description=(
                "Calibrated Decision Model across Bifrost, OpenAI, Azure, or Gemini "
                "(select provider/model in GUI or via CLI `decision:<provider>:<model>`)."
            ),
        )
    )

    # ---- Named Decision Model Presets (models.toml + .env) ----
    for preset in load_decision_presets():
        reg.register_agent(
            AgentSpec(
                name=preset.alias,
                display_name=preset.display_name,
                factory=partial(
                    DecisionAgent,
                    provider_name=preset.provider,
                    model=preset.model,
                    prompt_registry=prompts,
                    renderer_registry=renderers,
                    supports_images=preset.supports_images,
                    input_cost_per_1m=preset.input_cost_per_1m,
                    output_cost_per_1m=preset.output_cost_per_1m,
                    agent_name=preset.alias,
                    display_name=preset.display_name,
                ),
                compatible_games=None,
                is_preset=True,
                kind="decision",
                description=preset.description,
            )
        )

    reg.register_agent(
        AgentSpec(
            name="llm",
            display_name="LLM Agent",
            factory=partial(
                LLMAgent,
                prompt_registry=prompts,
                renderer_registry=renderers,
            ),
            compatible_games=None,
            kind="llm",
            description=(
                "Generative & reasoning LLM via `/v1/responses` across Bifrost, OpenAI, or Azure "
                "(select provider/model/effort in GUI or via CLI `llm:<provider>:<model>`)."
            ),
        )
    )

    # ---- Named Generative/Reasoning LLM Presets (models.toml + .env) ----
    for preset in load_llm_presets():
        reg.register_agent(
            AgentSpec(
                name=preset.alias,
                display_name=preset.display_name,
                factory=partial(
                    LLMAgent,
                    provider_name=preset.provider,
                    model=preset.model,
                    prompt_registry=prompts,
                    renderer_registry=renderers,
                    supports_images=preset.supports_images,
                    supports_reasoning=preset.supports_reasoning,
                    allowed_reasoning_efforts=preset.reasoning_efforts,
                    structured_output=preset.supports_structured_output,
                    input_cost_per_1m=preset.input_cost_per_1m,
                    output_cost_per_1m=preset.output_cost_per_1m,
                    agent_name=preset.alias,
                    display_name=preset.display_name,
                ),
                compatible_games=None,
                is_preset=True,
                kind="llm",
                description=preset.description,
            )
        )

    return reg
