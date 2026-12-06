"""Provider contracts for multimodal, multi-question Decision Models (and future LLMs)."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, Field, JsonValue, model_validator

MAX_DECISION_CHOICES = 255

type ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
SUPPORTED_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


# ---- Multimodal Input Parts (shared across Decisions & future Responses APIs) ----


class TextPart(BaseModel):
    """Plain text content block."""

    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    """Image content block provided as base64 data or an HTTP(S) URL."""

    type: Literal["image"] = "image"
    data_base64: str | None = None
    mime_type: str = "image/png"
    url: str | None = None
    detail: Literal["low", "high", "auto", "original"] | None = None

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if not self.data_base64 and not self.url:
            raise ValueError("ImagePart requires either `data_base64` or `url`.")
        return self

    def to_data_url(self) -> str:
        """Return a URL or base64 data URL suitable for OpenAI-compatible image inputs."""
        if self.url:
            return self.url
        return f"data:{self.mime_type};base64,{self.data_base64}"


type InputPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]
type DecisionInput = str | list[InputPart]


# ---- Decision Questions ----


class ChoiceOption(BaseModel):
    """A single candidate option in a decision `choice` question."""

    value: str
    description: str = ""


class ScoreLevel(BaseModel):
    """One ordered rubric level in a decision `score` question."""

    label: str
    description: str = ""


class ChoiceQuestion(BaseModel):
    """Single-select categorical question over 2..255 mutually exclusive options."""

    type: Literal["choice"] = "choice"
    name: str = "next_move"
    instructions: str
    choices: list[ChoiceOption] = Field(min_length=2, max_length=MAX_DECISION_CHOICES)


class PredicateQuestion(BaseModel):
    """Binary true/false question (OpenAI `predicate` / Gemini `noul`)."""

    type: Literal["predicate"] = "predicate"
    name: str
    instructions: str
    true_description: str = ""
    false_description: str = ""


class ScoreQuestion(BaseModel):
    """Quantitative rubric scoring question over 2..255 ordered levels."""

    type: Literal["score"] = "score"
    name: str
    instructions: str
    levels: list[ScoreLevel] = Field(min_length=2, max_length=MAX_DECISION_CHOICES)


type DecisionQuestion = Annotated[
    ChoiceQuestion | PredicateQuestion | ScoreQuestion,
    Field(discriminator="type"),
]


# ---- Decision Answers ----


class ChoiceAnswer(BaseModel):
    """Calibrated result for a `ChoiceQuestion`."""

    type: Literal["choice"] = "choice"
    name: str
    choice: str
    confidence: float = 0.0
    probabilities: dict[str, float] = Field(default_factory=dict)


class PredicateAnswer(BaseModel):
    """Calibrated result for a `PredicateQuestion` (`probability` = P(true))."""

    type: Literal["predicate"] = "predicate"
    name: str
    probability: float = 0.0
    confidence: float = 0.0


class ScoreAnswer(BaseModel):
    """Calibrated result for a `ScoreQuestion`."""

    type: Literal["score"] = "score"
    name: str
    score: float = 0.0
    confidence: float = 0.0
    probabilities: dict[str, float] = Field(default_factory=dict)


class RefusalAnswer(BaseModel):
    """Returned when a decision model declines to answer a question."""

    type: Literal["refusal"] = "refusal"
    name: str


type DecisionAnswer = Annotated[
    ChoiceAnswer | PredicateAnswer | ScoreAnswer | RefusalAnswer,
    Field(discriminator="type"),
]


# ---- Request / Response / Protocol ----


class DecisionRequest(BaseModel):
    """Normalized multimodal, multi-question request sent to any `DecisionProvider`."""

    model: str
    input: DecisionInput
    questions: list[DecisionQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_question_names(self) -> Self:
        seen: set[str] = set()
        for question in self.questions:
            if question.name in seen:
                raise ValueError(f"Duplicate decision question name: {question.name!r}")
            seen.add(question.name)
        return self


class DecisionResult(BaseModel):
    """Normalized multi-question result returned by any `DecisionProvider`."""

    answers: dict[str, DecisionAnswer] = Field(default_factory=dict)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw_output: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    def get_answer(self, name: str) -> DecisionAnswer | None:
        return self.answers.get(name)

    def get_choice(self, name: str) -> ChoiceAnswer | None:
        answer = self.answers.get(name)
        return answer if isinstance(answer, ChoiceAnswer) else None


class DecisionProvider(Protocol):
    """Unified interface for calling a calibrated decision model."""

    def decide(self, request: DecisionRequest) -> DecisionResult: ...


# ---- Generative & Reasoning LLM Contracts (`/v1/responses`) ----


class LLMRequest(BaseModel):
    """Normalized multimodal request sent to any generative/reasoning `LLMProvider`."""

    model: str
    input: DecisionInput
    instructions: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    reasoning_summary: Literal["auto", "concise", "detailed"] | None = None
    json_schema: dict[str, JsonValue] | None = None
    json_schema_name: str = "game_action"
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class LLMResult(BaseModel):
    """Normalized response returned by any generative/reasoning `LLMProvider`."""

    text: str = ""
    reasoning_summary: str | None = None
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    raw_output: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class LLMProvider(Protocol):
    """Unified interface for calling a generative or reasoning LLM."""

    def generate(self, request: LLMRequest) -> LLMResult: ...
