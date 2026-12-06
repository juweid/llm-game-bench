"""Game-agnostic prompt specifications and registry for LLM & Decision agents."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from llm_game_bench.agents.llm.decision_plan import DecisionQuestionPlanner
from llm_game_bench.agents.llm.providers.base import DecisionQuestion
from llm_game_bench.core.game import Game


class GamePromptSpec(BaseModel):
    """Declarative prompt & question configuration for a game (kept outside game engines)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    system_rules: str
    visual_system_rules: str | None = None
    action_question_name: str = "next_move"
    action_instructions: str
    action_descriptions: dict[str, str] = Field(default_factory=dict)
    observation_header: str = "Current state:"
    questions: list[DecisionQuestion] = Field(default_factory=list)
    question_planner: DecisionQuestionPlanner | None = None


def default_prompt_spec(game: Game) -> GamePromptSpec:
    """Generic fallback prompt specification when no custom spec is registered for a game."""
    return GamePromptSpec(
        system_rules=f"You are playing {game.display_name}. Choose the strongest legal move.",
        action_question_name="next_move",
        action_instructions=f"Choose the single best next action for {game.display_name}.",
    )


class PromptRegistry:
    """Registry mapping `(game_name, variant)` pairs to `GamePromptSpec` definitions."""

    def __init__(self) -> None:
        self._specs: dict[tuple[str, str], GamePromptSpec] = {}

    def register(
        self,
        game_name: str,
        spec: GamePromptSpec,
        *,
        variant: str = "default",
    ) -> None:
        self._specs[(game_name, variant)] = spec

    def get(
        self,
        game_name: str,
        *,
        variant: str = "default",
    ) -> GamePromptSpec | None:
        spec = self._specs.get((game_name, variant))
        if spec is None and variant != "default":
            return self._specs.get((game_name, "default"))
        return spec

    def resolve(
        self,
        game: Game,
        *,
        variant: str = "default",
    ) -> GamePromptSpec:
        return self.get(game.name, variant=variant) or default_prompt_spec(game)

    def list_variants(self, game_name: str) -> list[str]:
        return sorted(var for (gname, var) in self._specs if gname == game_name)
