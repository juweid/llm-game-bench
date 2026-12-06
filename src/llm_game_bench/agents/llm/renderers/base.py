"""Game-agnostic image observation renderer protocol and registry."""

from __future__ import annotations

from typing import Literal, Protocol

from llm_game_bench.agents.llm.providers.base import ImagePart
from llm_game_bench.core.types import GameState

type ImageDetail = Literal["low", "high", "auto"]
SUPPORTED_IMAGE_DETAILS: tuple[ImageDetail, ...] = ("low", "auto", "high")
DEFAULT_IMAGE_SIZE = 256
DEFAULT_IMAGE_DETAIL: ImageDetail = "low"


class BoardImageRenderer(Protocol):
    """Callable that renders a `GameState` into a token-efficient `ImagePart`."""

    def __call__(
        self,
        state: GameState,
        *,
        size: int = DEFAULT_IMAGE_SIZE,
        detail: ImageDetail | None = DEFAULT_IMAGE_DETAIL,
    ) -> ImagePart: ...


class RendererRegistry:
    """Registry mapping `game_name` -> `BoardImageRenderer` for multimodal agents."""

    def __init__(self) -> None:
        self._renderers: dict[str, BoardImageRenderer] = {}

    def register(self, game_name: str, renderer: BoardImageRenderer) -> None:
        self._renderers[game_name] = renderer

    def get(self, game_name: str) -> BoardImageRenderer | None:
        return self._renderers.get(game_name)

    def supports(self, game_name: str) -> bool:
        return game_name in self._renderers

    def list_games(self) -> list[str]:
        return sorted(self._renderers)
