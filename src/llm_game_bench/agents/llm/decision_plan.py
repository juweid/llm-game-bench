"""Unified multi-question planners and answer decoders for Decision Models.

Every turn sent to a `DecisionProvider` is a uniform list of `DecisionQuestion`s
returning a uniform `dict[str, DecisionAnswer]`. A `DecisionQuestionPlanner`
owns both halves of that contract:

1. `build_questions(...)` — generates all `DecisionQuestion`s for the turn.
2. `decode_answers(...)` — maps the full `answers` dict into a `DecodedDecision`
   (chosen action, joint/candidate scores for fallback & telemetry, and summary).

Built-in planners:
- `SingleChoicePlanner`: default 1-question categorical move picker (<= 255 choices).
- `FactoredChoicePlanner`: decomposes large or multi-dimensional action spaces
  across multiple parallel `ChoiceQuestion`s (e.g., `row` + `col` or `mode` + `cell`)
  and computes joint scores over legal actions.
- `ScoredCandidatePlanner`: scores each candidate action independently in a single
  multi-question call using `PredicateQuestion` or `ScoreQuestion`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, JsonValue

from llm_game_bench.agents.llm.providers.base import (
    MAX_DECISION_CHOICES,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    PredicateAnswer,
    PredicateQuestion,
    ScoreAnswer,
    ScoreLevel,
    ScoreQuestion,
)
from llm_game_bench.core.game import Game

if TYPE_CHECKING:
    from llm_game_bench.agents.llm.prompts.base import GamePromptSpec


class DecodedDecision(BaseModel):
    """Normalized result of decoding a full `answers` dict into a game action."""

    action: str | None = None
    raw_action: str | None = None
    confidence: float = 0.0
    action_scores: dict[str, float] = Field(default_factory=dict)
    summary: str = ""
    refusal: bool = False
    invalid_reason: str | None = None


def serialize_decision_answers(
    answers: dict[str, DecisionAnswer],
) -> dict[str, JsonValue]:
    """Serialize every `DecisionAnswer` uniformly into JSON-safe metadata."""
    serialized: dict[str, JsonValue] = {}
    for name, ans in answers.items():
        if isinstance(ans, ChoiceAnswer):
            serialized[name] = {
                "type": "choice",
                "choice": ans.choice,
                "confidence": ans.confidence,
                "probabilities": dict(ans.probabilities),
            }
        elif isinstance(ans, PredicateAnswer):
            serialized[name] = {
                "type": "predicate",
                "probability": ans.probability,
                "confidence": ans.confidence,
            }
        elif isinstance(ans, ScoreAnswer):
            serialized[name] = {
                "type": "score",
                "score": ans.score,
                "confidence": ans.confidence,
                "probabilities": dict(ans.probabilities),
            }
        else:
            serialized[name] = {"type": "refusal"}
    return serialized


def format_score_summary(confidence: float, scores: dict[str, float], *, top_k: int = 6) -> str:
    """Format a compact confidence + ranked action score summary string."""
    if not scores:
        return f"conf={confidence:.2f}"
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    probs_str = " ".join(f"{k}:{v:.2f}" for k, v in ordered)
    return f"conf={confidence:.2f} | {probs_str}"


def best_legal_from_scores(
    game: Game,
    action_scores: dict[str, float],
    legal_actions: list[str],
) -> str | None:
    """Return the highest-scored legal action from an `action_scores` mapping."""
    best_action: str | None = None
    best_score = -math.inf
    for raw_action, score in action_scores.items():
        canonical = game.resolve_action(raw_action, legal_actions)
        if canonical is not None and score > best_score:
            best_score = score
            best_action = canonical
    return best_action


def _merge_questions(
    generated: list[DecisionQuestion],
    configured: list[DecisionQuestion],
) -> list[DecisionQuestion]:
    """Combine planner-generated questions with any additional configured questions."""
    if not configured:
        return generated
    seen = {q.name for q in generated}
    merged = list(generated)
    for question in configured:
        if question.name in seen:
            raise ValueError(
                f"Duplicate decision question name {question.name!r} between planner "
                "questions and GamePromptSpec.questions."
            )
        seen.add(question.name)
        merged.append(question)
    return merged


class DecisionQuestionPlanner(ABC):
    """Strategy that builds turn questions and decodes all answers uniformly."""

    @abstractmethod
    def build_questions(
        self,
        game: Game,
        spec: GamePromptSpec,
        *,
        candidate_actions: list[str],
    ) -> list[DecisionQuestion]:
        """Return all `DecisionQuestion`s to send in a single turn request."""

    @abstractmethod
    def decode_answers(
        self,
        answers: dict[str, DecisionAnswer],
        game: Game,
        spec: GamePromptSpec,
        *,
        legal_actions: list[str],
        candidate_actions: list[str],
    ) -> DecodedDecision:
        """Decode the returned `answers` dict into a `DecodedDecision`."""


class SingleChoicePlanner(DecisionQuestionPlanner):
    """Default planner: one `ChoiceQuestion` over `candidate_actions` (2..255 choices)."""

    def __init__(self, *, question_name: str | None = None) -> None:
        self.question_name = question_name

    def _question_name(self, spec: GamePromptSpec) -> str:
        return self.question_name or spec.action_question_name

    def build_questions(
        self,
        game: Game,
        spec: GamePromptSpec,
        *,
        candidate_actions: list[str],
    ) -> list[DecisionQuestion]:
        if len(candidate_actions) > MAX_DECISION_CHOICES:
            raise ValueError(
                f"Game '{game.name}' has {len(candidate_actions)} candidate actions, "
                f"exceeding the single ChoiceQuestion limit of {MAX_DECISION_CHOICES}. "
                "Use FactoredChoicePlanner, ScoredCandidatePlanner, action_space='legal', "
                "or a generative LLM agent."
            )
        choices = [
            ChoiceOption(value=act, description=spec.action_descriptions.get(act, ""))
            for act in candidate_actions
        ]
        action_question = ChoiceQuestion(
            name=self._question_name(spec),
            instructions=spec.action_instructions,
            choices=choices,
        )
        return _merge_questions([action_question], list(spec.questions))

    def decode_answers(
        self,
        answers: dict[str, DecisionAnswer],
        game: Game,
        spec: GamePromptSpec,
        *,
        legal_actions: list[str],
        candidate_actions: list[str],  # noqa: ARG002
    ) -> DecodedDecision:
        q_name = self._question_name(spec)
        ans = answers.get(q_name)
        if not isinstance(ans, ChoiceAnswer):
            return DecodedDecision(
                refusal=True,
                summary=f"Refusal on question '{q_name}'",
                invalid_reason=(
                    f"Previous attempt returned a refusal for '{q_name}'. "
                    "You must select one of the provided actions."
                ),
            )

        canonical = game.resolve_action(ans.choice, legal_actions)
        scores = dict(ans.probabilities)
        return DecodedDecision(
            action=canonical,
            raw_action=ans.choice,
            confidence=ans.confidence,
            action_scores=scores,
            summary=format_score_summary(ans.confidence, scores),
            refusal=False,
        )


@dataclass(frozen=True)
class ChoiceFactor:
    """One discrete factor of a composite action (e.g., `row`, `col`, or `piece`)."""

    name: str
    instructions: str
    extract: Callable[[str], str]
    descriptions: dict[str, str] = field(default_factory=dict)


class FactoredChoicePlanner(DecisionQuestionPlanner):
    """Decomposes actions across multiple parallel `ChoiceQuestion`s in one call.

    Each factor asks a compact choice question (<= 255 choices), allowing games
    with > 255 total actions (e.g., 16x16 grids or multi-attribute moves) to run
    in a single Decisions API round-trip. Factors with only 1 unique value among
    `candidate_actions` are automatically resolved without sending a trivial
    1-choice question.

    During decoding, joint scores over `candidate_actions` are computed from the
    product of factor probabilities so `prob_fallback` selects the highest
    joint-probability legal move if independent factor argmaxes collide on an
    illegal combination.
    """

    def __init__(
        self,
        factors: tuple[ChoiceFactor, ...] | list[ChoiceFactor],
        combine: Callable[[dict[str, str]], str],
    ) -> None:
        if not factors:
            raise ValueError("FactoredChoicePlanner requires at least one ChoiceFactor.")
        self.factors: tuple[ChoiceFactor, ...] = tuple(factors)
        self.combine = combine

    def _factor_values(
        self, factor: ChoiceFactor, candidate_actions: list[str]
    ) -> list[str]:
        return list(dict.fromkeys(factor.extract(act) for act in candidate_actions))

    def build_questions(
        self,
        game: Game,
        spec: GamePromptSpec,
        *,
        candidate_actions: list[str],
    ) -> list[DecisionQuestion]:
        questions: list[DecisionQuestion] = []
        for factor in self.factors:
            values = self._factor_values(factor, candidate_actions)
            if len(values) < 2:
                continue
            if len(values) > MAX_DECISION_CHOICES:
                raise ValueError(
                    f"Game '{game.name}' factor '{factor.name}' has {len(values)} values, "
                    f"exceeding the ChoiceQuestion limit of {MAX_DECISION_CHOICES}."
                )
            questions.append(
                ChoiceQuestion(
                    name=factor.name,
                    instructions=factor.instructions,
                    choices=[
                        ChoiceOption(
                            value=val,
                            description=factor.descriptions.get(val, ""),
                        )
                        for val in values
                    ],
                )
            )
        if not questions:
            raise ValueError(
                f"FactoredChoicePlanner for '{game.name}' produced 0 multi-option factor "
                "questions; ensure candidate_actions span at least 2 distinct factor values."
            )
        return _merge_questions(questions, list(spec.questions))

    def decode_answers(
        self,
        answers: dict[str, DecisionAnswer],
        game: Game,
        spec: GamePromptSpec,  # noqa: ARG002
        *,
        legal_actions: list[str],
        candidate_actions: list[str],
    ) -> DecodedDecision:
        chosen_values: dict[str, str] = {}
        factor_probs: dict[str, dict[str, float]] = {}
        confidences: list[float] = []
        parts_summary: list[str] = []

        for factor in self.factors:
            values = self._factor_values(factor, candidate_actions)
            if len(values) == 1:
                only_val = values[0]
                chosen_values[factor.name] = only_val
                factor_probs[factor.name] = {only_val: 1.0}
                continue

            ans = answers.get(factor.name)
            if not isinstance(ans, ChoiceAnswer):
                return DecodedDecision(
                    refusal=True,
                    summary=f"Refusal on factor '{factor.name}'",
                    invalid_reason=(
                        f"Previous attempt returned a refusal for '{factor.name}'. "
                        "You must answer every required decision question."
                    ),
                )
            chosen_values[factor.name] = ans.choice
            probs = dict(ans.probabilities) if ans.probabilities else {ans.choice: ans.confidence}
            factor_probs[factor.name] = probs
            confidences.append(ans.confidence)
            parts_summary.append(f"{factor.name}={ans.choice}({ans.confidence:.2f})")

        raw_action = self.combine(chosen_values)
        canonical = game.resolve_action(raw_action, legal_actions)

        # Compute normalized joint scores across candidate actions
        raw_joint: dict[str, float] = {}
        for act in candidate_actions:
            prob = 1.0
            for factor in self.factors:
                val = factor.extract(act)
                prob *= factor_probs[factor.name].get(val, 0.0)
            raw_joint[act] = prob

        total_mass = sum(raw_joint.values())
        if total_mass > 0.0:
            action_scores = {act: val / total_mass for act, val in raw_joint.items()}
        else:
            action_scores = raw_joint

        joint_conf = 1.0
        for c in confidences:
            joint_conf *= max(0.0, min(1.0, c))

        summary = " ".join(parts_summary)
        summary = f"{summary} -> {raw_action}" if summary else raw_action

        return DecodedDecision(
            action=canonical,
            raw_action=raw_action,
            confidence=round(joint_conf, 4),
            action_scores=action_scores,
            summary=summary,
            refusal=False,
        )


class ScoredCandidatePlanner(DecisionQuestionPlanner):
    """Evaluates each candidate action with its own Predicate or Score question.

    Sends one `PredicateQuestion` or `ScoreQuestion` per (optionally filtered)
    candidate action in a single Decisions API request and selects the highest
    (`pick="max"`) or lowest (`pick="min"`) scoring action.
    """

    def __init__(
        self,
        *,
        question_type: Literal["predicate", "score"] = "predicate",
        levels: tuple[ScoreLevel, ...] | list[ScoreLevel] = (),
        instructions_template: str = (
            "Is '{action}'{desc_suffix} a strong next move in the current position?"
        ),
        true_description: str = "Strong, advantageous move.",
        false_description: str = "Weak or risky move.",
        question_prefix: str = "eval_",
        candidate_filter: Callable[[Game, list[str]], list[str]] | None = None,
        pick: Literal["max", "min"] = "max",
    ) -> None:
        if question_type == "score" and len(levels) < 2:
            raise ValueError(
                "ScoredCandidatePlanner with question_type='score' requires at least 2 ScoreLevels."
            )
        if pick not in ("max", "min"):
            raise ValueError(f"pick must be 'max' or 'min', got {pick!r}.")
        self.question_type: Literal["predicate", "score"] = question_type
        self.levels: tuple[ScoreLevel, ...] = tuple(levels)
        self.instructions_template = instructions_template
        self.true_description = true_description
        self.false_description = false_description
        self.question_prefix = question_prefix
        self.candidate_filter = candidate_filter
        self.pick: Literal["max", "min"] = pick

    def _question_name(self, index: int) -> str:
        return f"{self.question_prefix}{index}"

    def _effective_candidates(self, game: Game, candidate_actions: list[str]) -> list[str]:
        if self.candidate_filter is None:
            return candidate_actions
        filtered = self.candidate_filter(game, candidate_actions)
        return filtered if filtered else candidate_actions

    def build_questions(
        self,
        game: Game,
        spec: GamePromptSpec,
        *,
        candidate_actions: list[str],
    ) -> list[DecisionQuestion]:
        active = self._effective_candidates(game, candidate_actions)
        questions: list[DecisionQuestion] = []
        for idx, act in enumerate(active):
            desc = spec.action_descriptions.get(act, "")
            desc_suffix = f" ({desc})" if desc else ""
            instructions = self.instructions_template.format(
                action=act,
                description=desc,
                desc_suffix=desc_suffix,
            )
            q_name = self._question_name(idx)
            if self.question_type == "predicate":
                questions.append(
                    PredicateQuestion(
                        name=q_name,
                        instructions=instructions,
                        true_description=self.true_description,
                        false_description=self.false_description,
                    )
                )
            else:
                questions.append(
                    ScoreQuestion(
                        name=q_name,
                        instructions=instructions,
                        levels=list(self.levels),
                    )
                )
        return _merge_questions(questions, list(spec.questions))

    def decode_answers(
        self,
        answers: dict[str, DecisionAnswer],
        game: Game,
        spec: GamePromptSpec,  # noqa: ARG002
        *,
        legal_actions: list[str],
        candidate_actions: list[str],
    ) -> DecodedDecision:
        active = self._effective_candidates(game, candidate_actions)
        raw_scores: dict[str, float] = {}
        confidences: dict[str, float] = {}

        for idx, act in enumerate(active):
            ans = answers.get(self._question_name(idx))
            if isinstance(ans, PredicateAnswer):
                raw_scores[act] = ans.probability
                confidences[act] = ans.confidence
            elif isinstance(ans, ScoreAnswer):
                raw_scores[act] = ans.score
                confidences[act] = ans.confidence

        if not raw_scores:
            return DecodedDecision(
                refusal=True,
                summary="All candidate scoring questions returned refusals",
                invalid_reason=(
                    "Previous attempt returned refusals for all candidate move questions. "
                    "You must score the candidate actions."
                ),
            )

        if self.pick == "min":
            best_raw = min(raw_scores, key=lambda act: raw_scores[act])
            # Higher action_score always means more preferred for prob_fallback
            action_scores = {
                act: (1.0 - val if 0.0 <= val <= 1.0 else -val)
                for act, val in raw_scores.items()
            }
            ordered = sorted(raw_scores.items(), key=lambda kv: kv[1])[:6]
            scores_str = " ".join(f"{k}:{v:.2f}" for k, v in ordered)
            best_conf = confidences.get(best_raw, 0.0)
            summary = f"min | conf={best_conf:.2f} | {scores_str}"
        else:
            best_raw = max(raw_scores, key=lambda act: raw_scores[act])
            action_scores = dict(raw_scores)
            best_conf = confidences.get(best_raw, 0.0)
            summary = format_score_summary(best_conf, raw_scores)

        canonical = game.resolve_action(best_raw, legal_actions)
        return DecodedDecision(
            action=canonical,
            raw_action=best_raw,
            confidence=best_conf,
            action_scores=action_scores,
            summary=summary,
            refusal=False,
        )


DEFAULT_QUESTION_PLANNER = SingleChoicePlanner()
