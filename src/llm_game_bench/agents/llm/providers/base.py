"""Provider contracts for Decision Models (and future Responses/Chat LLMs)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field, JsonValue


class ChoiceOption(BaseModel):
    """A single candidate option in a decision `choice` question."""

    value: str
    description: str = ""


class DecisionRequest(BaseModel):
    """Normalized request sent to any `DecisionProvider`."""

    model: str
    input_text: str
    question_name: str = "next_move"
    instructions: str
    choices: list[ChoiceOption] = Field(min_length=2)


class DecisionResult(BaseModel):
    """Normalized result returned by any `DecisionProvider`."""

    choice: str | None = None
    confidence: float = 0.0
    probabilities: dict[str, float] = Field(default_factory=dict)
    refused: bool = False
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw_output: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class DecisionProvider(Protocol):
    """Unified interface for calling a calibrated decision model."""

    def decide(self, request: DecisionRequest) -> DecisionResult: ...
