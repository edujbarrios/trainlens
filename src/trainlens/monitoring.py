"""Framework-neutral, real-time monitoring for training metrics."""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from trainlens.metric_names import is_held_out_metric_name

AlertSeverity = Literal["info", "warning", "critical"]
_METADATA_KEYS = {"step", "global_step", "epoch", "event", "name", "message", "msg"}


@dataclass(frozen=True)
class TrainingObservation:
    """A normalized snapshot received during training."""

    step: int
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class TrainingAlert:
    """An evidence-backed issue detected in a metric stream."""

    code: str
    severity: AlertSeverity
    message: str
    evidence: tuple[str, ...]
    step: int
    persistent: bool = False


@dataclass(frozen=True)
class MonitorConfig:
    """Thresholds controlling deterministic live-training alerts."""

    patience: int = 3
    min_delta: float = 0.0
    detect_non_finite: bool = True
    detect_stagnation: bool = True
    detect_overfitting: bool = True
    max_observations: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.patience, bool) or not isinstance(self.patience, int):
            raise TypeError("patience must be an integer")
        if self.patience < 2:
            raise ValueError("patience must be at least 2")
        if isinstance(self.min_delta, bool) or not isinstance(self.min_delta, int | float):
            raise TypeError("min_delta must be a finite number")
        try:
            finite_delta = math.isfinite(self.min_delta)
        except OverflowError:
            finite_delta = False
        if not finite_delta:
            raise ValueError("min_delta must be finite")
        if self.min_delta < 0:
            raise ValueError("min_delta cannot be negative")
        if self.max_observations is not None:
            if isinstance(self.max_observations, bool) or not isinstance(
                self.max_observations, int
            ):
                raise TypeError("max_observations must be an integer or None")
            if self.max_observations < self.patience:
                raise ValueError("max_observations must be at least patience")


AlertHandler = Callable[[TrainingAlert], None]
AlertDetector = Callable[
    [tuple[TrainingObservation, ...], TrainingObservation, MonitorConfig],
    Iterable[TrainingAlert],
]


@dataclass(frozen=True)
class _LossPoint:
    step: int
    name: str
    value: float | None  # None represents conflicting aliases in the same step.


@dataclass(frozen=True)
class _LossPair:
    step: int
    train: _LossPoint | None
    validation: _LossPoint | None


class TrainLensMonitor:
    """Observe metric updates and emit deterministic alerts as training runs.

    Built-in loss detectors use recent distinct observations of that metric and
    paired train/validation steps. Missing unrelated metrics are not observations
    of a loss. When max_observations is set, all windows and custom detectors
    are restricted to retained steps.
    """

    def __init__(
        self,
        config: MonitorConfig | None = None,
        *,
        on_alert: AlertHandler | None = None,
        detectors: Iterable[AlertDetector] = (),
    ) -> None:
        self.config = config or MonitorConfig()
        self._on_alert = on_alert
        self._detectors = list(detectors)
        self._observations: list[TrainingObservation] = []
        self._emitted_events: set[tuple[str, int, tuple[str, ...]]] = set()
        self._active_persistent: set[str] = set()
        self._loss_windows: dict[str, deque[_LossPoint]] = {}
        self._loss_labels: dict[str, str] = {}
        self._loss_pairs: deque[_LossPair] = deque(maxlen=self.config.patience)
        self._active_losses: set[str] = set()
        self._last_loss_alert_step: dict[str, int] = {}
        self._last_overfit_step: int | None = None
        self._overfitting_active = False
        self._non_finite_step: int | None = None
        self._non_finite_evidence: set[str] = set()

    @property
    def observations(self) -> tuple[TrainingObservation, ...]:
        """Return immutable access to observations received so far."""

        return tuple(self._observations)

    @property
    def latest_observation(self) -> TrainingObservation | None:
        """Return the most recent snapshot without copying the complete history."""
        return self._observations[-1] if self._observations else None

    def reset(self) -> None:
        """Clear run state while preserving configuration, handlers and detectors."""
        self._observations.clear()
        self._emitted_events.clear()
        self._active_persistent.clear()
        self._loss_windows.clear()
        self._loss_labels.clear()
        self._loss_pairs = deque(maxlen=self.config.patience)
        self._active_losses.clear()
        self._last_loss_alert_step.clear()
        self._last_overfit_step = None
        self._overfitting_active = False
        self._non_finite_step = None
        self._non_finite_evidence.clear()

    @property
    def detectors(self) -> tuple[AlertDetector, ...]:
        """Return the custom alert detectors registered on this monitor."""

        return tuple(self._detectors)

    def add_detector(self, detector: AlertDetector) -> None:
        """Register a custom deterministic alert detector for future observations."""

        self._detectors.append(detector)

    def observe(self, step: int, metrics: Mapping[str, float | int]) -> tuple[TrainingAlert, ...]:
        """Record one metric snapshot and return alerts triggered by it.

        Repeated updates for the same step are merged into one historical observation so
        framework callbacks cannot advance patience windows without training advancing.
        """

        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an integer")
        if step < 0:
            raise ValueError("step cannot be negative")
        if self._observations and step < self._observations[-1].step:
            raise ValueError("step cannot move backwards")
        normalized: dict[str, float] = {}
        for name, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"metric {name!r} must be a number")
            try:
                normalized[str(name)] = float(value)
            except OverflowError as exc:
                raise ValueError(f"metric {name!r} cannot be represented as a float") from exc

        if self._observations and step == self._observations[-1].step:
            merged = dict(self._observations[-1].metrics)
            merged.update(normalized)
            observation = TrainingObservation(step=step, metrics=MappingProxyType(merged))
            self._observations[-1] = observation
        else:
            observation = TrainingObservation(step=step, metrics=MappingProxyType(normalized))
            self._observations.append(observation)

        self._enforce_retention()
        fresh = self._evaluate(observation, event_metrics=normalized)
        if self._on_alert is not None:
            for alert in fresh:
                self._on_alert(alert)
        return fresh

    def _enforce_retention(self) -> None:
        """Keep history and deduplication state bounded when configured."""

        maximum = self.config.max_observations
        if maximum is None or len(self._observations) <= maximum:
            return
        evicted = self._observations[:-maximum]
        del self._observations[:-maximum]
        first_step = self._observations[0].step
        self._evict_loss_windows(evicted, first_step)
        self._emitted_events = {
            key for key in self._emitted_events if key[1] >= first_step
        }

    def _evict_loss_windows(
        self, evicted: list[TrainingObservation], first_step: int
    ) -> None:
        # Visit only loss keys on evicted observations, never the entire history
        # or every historical metric name on each update.
        keys = {
            key for observation in evicted for name in observation.metrics
            if (key := _canonical_loss_name(name)) is not None
        }
        for key in keys:
            window = self._loss_windows.get(key)
            if window is None:
                continue
            while window and window[0].step < first_step:
                window.popleft()
            if not window:
                del self._loss_windows[key]
                self._loss_labels.pop(key, None)
                self._active_losses.discard(key)
                self._last_loss_alert_step.pop(key, None)
        while self._loss_pairs and self._loss_pairs[0].step < first_step:
            self._loss_pairs.popleft()
        if not self._loss_pairs:
            self._overfitting_active = False

    def _fresh_custom_alerts(self, alerts: Iterable[TrainingAlert]) -> tuple[TrainingAlert, ...]:
        active_now: set[str] = set()
        fresh: list[TrainingAlert] = []
        for alert in alerts:
            if _is_persistent_alert(alert):
                if alert.code not in self._active_persistent and alert.code not in active_now:
                    fresh.append(alert)
                active_now.add(alert.code)
                continue
            key = (alert.code, alert.step, alert.evidence)
            if key in self._emitted_events:
                continue
            self._emitted_events.add(key)
            fresh.append(alert)
        self._active_persistent = active_now
        return tuple(fresh)

    def _evaluate(
        self,
        current: TrainingObservation,
        *,
        event_metrics: Mapping[str, float],
    ) -> tuple[TrainingAlert, ...]:
        alerts: list[TrainingAlert] = []
        if self.config.detect_non_finite:
            alert = self._non_finite_alert(current.step, event_metrics)
            if alert is not None:
                alerts.append(alert)
        if self.config.detect_stagnation or self.config.detect_overfitting:
            alerts.extend(self._loss_alerts(current, event_metrics))

        # Plugins retain their original full-snapshot contract. Built-ins use
        # bounded per-metric windows, so unrelated/log-only updates are O(1)
        # in the number of historic observations.
        if self._detectors:
            history = tuple(self._observations)
            custom = [
                alert for detector in self._detectors
                for alert in detector(history, current, self.config)
            ]
            alerts.extend(self._fresh_custom_alerts(custom))
        return tuple(alerts)

    def _non_finite_alert(
        self, step: int, metrics: Mapping[str, float]
    ) -> TrainingAlert | None:
        if step != self._non_finite_step:
            self._non_finite_step = step
            self._non_finite_evidence.clear()
        invalid = {
            f"{name}={value}" for name, value in metrics.items()
            if (
                _normalized_name(name) not in _METADATA_KEYS
                and not is_held_out_metric_name(name)
                and not math.isfinite(value)
            )
        }
        unseen = invalid - self._non_finite_evidence
        if not unseen:
            return None
        self._non_finite_evidence.update(unseen)
        return TrainingAlert(
            code="non_finite_metric",
            severity="critical",
            message="Training produced a non-finite metric.",
            evidence=tuple(sorted(unseen)),
            step=step,
        )

    def _loss_alerts(
        self, current: TrainingObservation, event_metrics: Mapping[str, float]
    ) -> list[TrainingAlert]:
        updated = {
            key for name in event_metrics
            if (key := _canonical_loss_name(name)) is not None
        }
        if not updated:
            return []
        points = _loss_points(current)
        alerts: list[TrainingAlert] = []
        if self.config.detect_stagnation:
            for key in sorted(updated):
                point = points[key]
                window = self._loss_windows.get(key)
                if window is None:
                    window = deque(maxlen=self.config.patience)
                    self._loss_windows[key] = window
                if window and window[-1].step == point.step:
                    window[-1] = point
                else:
                    window.append(point)
                self._loss_labels.setdefault(key, point.name)
                alert = self._stagnation_alert(key, window)
                if alert is None:
                    # An incomplete retained window is not evidence that an
                    # existing warning has cleared.
                    if len(window) >= self.config.patience:
                        self._active_losses.discard(key)
                elif key not in self._active_losses:
                    self._active_losses.add(key)
                    if self._last_loss_alert_step.get(key) != alert.step:
                        self._last_loss_alert_step[key] = alert.step
                        alerts.append(alert)

        if self.config.detect_overfitting and updated & {"train_loss", "validation_loss"}:
            alert = self._update_pair(current.step, points)
            if alert is not None:
                alerts.append(alert)
        return alerts

    def _stagnation_alert(
        self, key: str, window: deque[_LossPoint]
    ) -> TrainingAlert | None:
        if len(window) < self.config.patience:
            return None
        values = _finite_values(window)
        if values is None or max(values) - min(values) > self.config.min_delta:
            return None
        label = self._loss_labels[key]
        return TrainingAlert(
            code=f"stagnation:{label}",
            severity="warning",
            message=f"{label} has not changed meaningfully in the recent metric window.",
            evidence=tuple(f"step {point.step}: {point.name}={point.value}" for point in window),
            step=window[-1].step,
            persistent=True,
        )

    def _update_pair(
        self, step: int, points: Mapping[str, _LossPoint]
    ) -> TrainingAlert | None:
        train = points.get("train_loss")
        validation = points.get("validation_loss")
        invalid = any(
            point is not None and (point.value is None or not math.isfinite(point.value))
            for point in (train, validation)
        )
        # Pair only values actually recorded at the same step. An invalid
        # unmatched value is a barrier: do not bridge a numerical failure.
        if (train is None or validation is None) and not invalid:
            if self._loss_pairs and self._loss_pairs[-1].step == step:
                self._loss_pairs.pop()
            return None
        pair = _LossPair(step, train, validation)
        if self._loss_pairs and self._loss_pairs[-1].step == step:
            self._loss_pairs[-1] = pair
        else:
            self._loss_pairs.append(pair)
        if len(self._loss_pairs) < self.config.patience:
            return None
        alert = self._overfitting_alert()
        if alert is None:
            self._overfitting_active = False
            return None
        if self._overfitting_active:
            return None
        self._overfitting_active = True
        if self._last_overfit_step == step:
            return None
        self._last_overfit_step = step
        return alert

    def _overfitting_alert(self) -> TrainingAlert | None:
        if len(self._loss_pairs) < self.config.patience:
            return None
        train = _finite_values(pair.train for pair in self._loss_pairs)
        validation = _finite_values(pair.validation for pair in self._loss_pairs)
        if train is None or validation is None:
            return None
        delta = self.config.min_delta
        train_falling = all(
            right < left - delta for left, right in zip(train, train[1:], strict=False)
        )
        validation_rising = all(
            right > left + delta for left, right in zip(validation, validation[1:], strict=False)
        )
        if not (train_falling and validation_rising):
            return None
        first = self._loss_pairs[0]
        last = self._loss_pairs[-1]
        assert first.train is not None and first.validation is not None
        return TrainingAlert(
            code="possible_overfitting",
            severity="warning",
            message=(
                "Training and validation loss are diverging at paired steps "
                f"{first.step}–{last.step}."
            ),
            evidence=(
                f"{first.train.name}: {train[0]} -> {train[-1]}",
                f"{first.validation.name}: {validation[0]} -> {validation[-1]}",
            ),
            step=last.step,
            persistent=True,
        )


def _is_persistent_alert(alert: TrainingAlert) -> bool:
    return (
        alert.persistent
        or alert.code == "possible_overfitting"
        or alert.code.startswith("stagnation:")
    )


def _finite_values(points: Iterable[_LossPoint | None]) -> list[float] | None:
    values: list[float] = []
    for point in points:
        if point is None or point.value is None or not math.isfinite(point.value):
            return None
        values.append(point.value)
    return values


def _loss_points(observation: TrainingObservation) -> dict[str, _LossPoint]:
    """Resolve loss aliases inside one observation without inventing split pairs."""
    points: dict[str, _LossPoint] = {}
    for name, value in observation.metrics.items():
        key = _canonical_loss_name(name)
        if key is None:
            continue
        previous = points.get(key)
        if previous is None:
            points[key] = _LossPoint(observation.step, name, value)
        elif previous.value != value:
            # Competing aliases must agree. Discard ambiguous pair/trend
            # evidence instead of arbitrarily choosing a loss value.
            points[key] = _LossPoint(observation.step, previous.name, None)
    return points


def _normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _canonical_loss_name(name: str) -> str | None:
    if is_held_out_metric_name(name):
        return None
    normalized = _normalized_name(name)
    tokens = normalized.split("_")
    if not {"loss", "losses"}.intersection(tokens):
        return None
    # Loss scales are mixed-precision controls, not optimization losses.
    if {"scale", "scaler", "scaling"}.intersection(tokens):
        return None
    if normalized in {"loss", "losses"}:
        return "train_loss"
    for role, aliases in (
        ("train", ("train", "training")),
        ("validation", ("val", "valid", "validation", "eval")),
    ):
        for alias in aliases:
            if normalized in {
                f"{alias}_loss", f"{alias}_losses", f"loss_{alias}", f"losses_{alias}",
            }:
                return f"{role}_loss"
    return normalized
