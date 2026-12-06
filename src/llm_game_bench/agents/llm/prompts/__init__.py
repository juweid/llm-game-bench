"""Per-game prompt specifications and PromptRegistry for LLM & Decision agents."""

from llm_game_bench.agents.llm.prompts.base import (
    GamePromptSpec,
    PromptRegistry,
    default_prompt_spec,
)
from llm_game_bench.agents.llm.prompts.game_2048 import (
    ACTION_DESCRIPTIONS_2048,
    ACTION_INSTRUCTIONS_2048,
    BASE_RULES_2048,
    PROMPT_SPEC_2048,
    PROMPT_SPEC_2048_CORNER_TL,
    PROMPT_SPEC_2048_MINIMAL,
    PROMPT_SPEC_2048_STRATEGY,
    PROMPT_VARIANTS_2048,
    SYSTEM_RULES_2048,
)

__all__ = [
    "ACTION_DESCRIPTIONS_2048",
    "ACTION_INSTRUCTIONS_2048",
    "BASE_RULES_2048",
    "GamePromptSpec",
    "PROMPT_SPEC_2048",
    "PROMPT_SPEC_2048_CORNER_TL",
    "PROMPT_SPEC_2048_MINIMAL",
    "PROMPT_SPEC_2048_STRATEGY",
    "PROMPT_VARIANTS_2048",
    "PromptRegistry",
    "SYSTEM_RULES_2048",
    "default_prompt_spec",
]
