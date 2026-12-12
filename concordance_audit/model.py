"""Data structures and stable report vocabulary for concordance audits."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from enum import Enum
from typing import Any


SCHEMA_VERSION = "concordance-audit/1"


class ScoreDirection(str, Enum):
    """Meaning of the supplied score.

    ``RISK`` means a larger score predicts an earlier event. This is the
    conventional Harrell risk-score direction. ``SURVIVAL`` means a larger
    score predicts a longer observed outcome.
    """

    RISK = "risk"
    SURVIVAL = "survival"


class PairRelation(str, Enum):
    CONCORDANT = "concordant"
    DISCORDANT = "discordant"
    TIED_SCORE = "tied_score"


class TimeRelation(str, Enum):
    STRICT_LATER = "strict_later"
    SAME_TIME_EVENT_CENSORED = "same_time_event_censored"


def directional_score(score: float, direction: ScoreDirection | str) -> float:
    """Return a risk-oriented score where larger means earlier event risk."""

    if isinstance(direction, str):
        direction = ScoreDirection(direction)
    return float(score) if direction is ScoreDirection.RISK else -float(score)


@dataclass(frozen=True)
class Record:
    """One raw or canonical survival observation."""

    identity: Any
    time: float
    event: bool
    score: float
    source: str | None = None
    row_index: int | None = None


@dataclass
class PairTally:
    """Exact integer pair accounting and the half-credit tie numerator."""

    total_pairs: int = 0
    comparable_pairs: int = 0
    concordant_pairs: int = 0
    discordant_pairs: int = 0
    tied_score_pairs: int = 0
    tied_time_pairs: int = 0
    censored_earlier_pairs: int = 0
    simultaneous_event_event_pairs: int = 0
    simultaneous_censored_censored_pairs: int = 0
    participating_sample_count: int = 0
    distinct_time_points: int = 0
    active_risk_time_points: int = 0

    @property
    def twice_index_numerator(self) -> int:
        """Two times the concordance numerator, keeping score ties exact."""

        return 2 * self.concordant_pairs + self.tied_score_pairs

    @property
    def reconciled(self) -> bool:
        accounted = (
            self.comparable_pairs
            + self.censored_earlier_pairs
            + self.simultaneous_event_event_pairs
            + self.simultaneous_censored_censored_pairs
        )
        return accounted == self.total_pairs

    def index(self) -> float | None:
        if self.comparable_pairs == 0:
            return None
        return self.twice_index_numerator / (2 * self.comparable_pairs)

    def index_high_precision(self, precision: int = 80) -> str | None:
        """Render the rational index with 80 significant decimal digits."""

        if self.comparable_pairs == 0:
            return None
        with localcontext() as context:
            context.prec = precision
            numerator = Decimal(self.twice_index_numerator)
            denominator = Decimal(2 * self.comparable_pairs)
            return str(numerator / denominator)

    def opposite_direction_index(self) -> float | None:
        if self.comparable_pairs == 0:
            return None
        return (2 * self.discordant_pairs + self.tied_score_pairs) / (
            2 * self.comparable_pairs
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "total_pairs": self.total_pairs,
            "comparable_pairs": self.comparable_pairs,
            "concordant_pairs": self.concordant_pairs,
            "discordant_pairs": self.discordant_pairs,
            "tied_score_pairs": self.tied_score_pairs,
            "tied_time_pairs": self.tied_time_pairs,
            "censored_earlier_pairs": self.censored_earlier_pairs,
            "simultaneous_event_event_pairs": self.simultaneous_event_event_pairs,
            "simultaneous_censored_censored_pairs": (
                self.simultaneous_censored_censored_pairs
            ),
            "participating_sample_count": self.participating_sample_count,
            "distinct_time_points": self.distinct_time_points,
            "active_risk_time_points": self.active_risk_time_points,
        }


@dataclass
class Interval:
    method: str
    confidence_level: float
    lower: float | None
    upper: float | None
    bootstrap_samples: int = 0
    valid_bootstrap_samples: int = 0
    seed: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "confidence_level": self.confidence_level,
            "lower": self.lower,
            "upper": self.upper,
            "bootstrap_samples": self.bootstrap_samples,
            "valid_bootstrap_samples": self.valid_bootstrap_samples,
            "seed": self.seed,
            **self.details,
        }


@dataclass(frozen=True)
class ComparablePair:
    """One audited comparable pair in canonical event-first orientation."""

    event_id: Any
    other_id: Any
    event_time: float
    other_time: float
    event_score: float
    other_score: float
    time_relation: TimeRelation
    score_relation: PairRelation
    score_direction: ScoreDirection

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "other_id": self.other_id,
            "event_time": self.event_time,
            "other_time": self.other_time,
            "event_score": self.event_score,
            "other_score": self.other_score,
            "time_relation": self.time_relation.value,
            "score_relation": self.score_relation.value,
            "score_direction": self.score_direction.value,
        }
