"""Metric series primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class MetricPoint:
    """One observed metric value at an optional step."""

    name: str
    value: float
    step: int | float | None = None
    split: str | None = None


@dataclass(frozen=True)
class NonFiniteSummary:
    """Bounded provenance of discarded non-finite numeric observations.

    Positions are 1-based positions within a metric's numeric observations.
    Steps are recorded coordinates, not inferred observation numbers.
    """

    nan_count: int
    positive_infinity_count: int
    negative_infinity_count: int
    first_position: int
    last_position: int
    first_step: int | float | None = None
    last_step: int | float | None = None
    final_invalid: bool = False

    def __post_init__(self) -> None:
        counts = (self.nan_count, self.positive_infinity_count, self.negative_infinity_count)
        if any(type(value) is not int or value < 0 for value in counts) or not any(counts):
            raise ValueError("non-finite counts must be non-negative integers with positive total")
        if (
            type(self.first_position) is not int
            or type(self.last_position) is not int
            or not 1 <= self.first_position <= self.last_position
            or self.count > self.last_position - self.first_position + 1
        ):
            raise ValueError("invalid non-finite observation positions")
        for step in (self.first_step, self.last_step):
            if step is not None and (
                isinstance(step, bool) or not isinstance(step, int | float) or not isfinite(step)
            ):
                raise ValueError("non-finite event steps must be finite numbers or None")
        if type(self.final_invalid) is not bool:
            raise ValueError("final_invalid must be a boolean")

    @property
    def count(self) -> int:
        return self.nan_count + self.positive_infinity_count + self.negative_infinity_count


@dataclass(frozen=True)
class MetricSeries:
    """A normalized sequence of metric observations.

    When ``steps`` is present it is aligned 1:1 with ``values``. Unknown or invalid
    step metadata is represented explicitly as ``None`` rather than silently
    shifting later observations onto the wrong step. Extracted series contain
    finite values only; ``non_finite`` retains bounded anomaly provenance. For
    an invalid final numeric observation, ``last`` is None even if earlier
    finite values exist. Slopes across discarded observations are unavailable.
    """

    name: str
    values: tuple[float, ...]
    split: str | None = None
    steps: tuple[int | float | None, ...] = field(default_factory=tuple)
    non_finite: NonFiniteSummary | None = None

    def __post_init__(self) -> None:
        if self.steps and len(self.steps) != len(self.values):
            raise ValueError("MetricSeries steps must align 1:1 with values")
        for step in self.steps:
            if step is None:
                continue
            if isinstance(step, bool) or not isinstance(step, int | float) or not isfinite(step):
                raise ValueError("MetricSeries steps must be finite numbers or None")

        if self.non_finite is not None:
            observations = len(self.values) + self.non_finite.count
            if (
                self.non_finite.last_position > observations
                or self.non_finite.final_invalid
                != (self.non_finite.last_position == observations)
                or not all(isfinite(value) for value in self.values)
            ):
                raise ValueError("non-finite summary must align with finite metric values")

    @property
    def first(self) -> float | None:
        return self.values[0] if self.values else None

    @property
    def last(self) -> float | None:
        # Never pass off a previous finite value as a failed final observation.
        if self.non_finite is not None and self.non_finite.final_invalid:
            return None
        return self.values[-1] if self.values else None

    @property
    def delta(self) -> float | None:
        if self.non_finite is not None or len(self.values) < 2:
            return None
        return self.values[-1] - self.values[0]

    @property
    def recent_slope(self) -> float | None:
        if self.non_finite is not None:
            return None
        if len(self.values) < 3:
            return self.delta
        tail = self.values[-3:]
        return (tail[-1] - tail[0]) / 2

    @property
    def recent_slope_per_step(self) -> float | None:
        """Slope over the recent actual steps; unavailable for incomplete metadata."""
        if self.non_finite is not None or not self.steps or len(self.values) < 2:
            return None
        tail = min(3, len(self.values))
        positions = self.steps[-tail:]
        steps = tuple(position for position in positions if position is not None)
        if len(steps) != len(positions):
            return None
        if any(right <= left for left, right in zip(steps, steps[1:], strict=False)):
            return None
        distance = steps[-1] - steps[0]
        return (self.values[-1] - self.values[-tail]) / distance

    @property
    def volatility(self) -> float:
        if len(self.values) < 2:
            return 0.0
        avg = mean(self.values)
        return mean(abs(value - avg) for value in self.values)
