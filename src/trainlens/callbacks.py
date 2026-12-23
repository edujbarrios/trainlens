"""Dependency-free callback adapters for live TrainLens monitoring."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from operator import index
from typing import Any

from trainlens.monitoring import TrainingAlert, TrainingObservation, TrainLensMonitor

ExplanationHandler = Callable[[TrainingObservation], None]


class TrainLensCallback:
    """Feed Keras, Transformers, or Lightning metric updates into a monitor.

    The class intentionally does not inherit from framework callback bases, keeping
    TrainLens free of heavyweight required dependencies.
    """

    def __init__(
        self,
        monitor: TrainLensMonitor | None = None,
        *,
        alerts: bool = True,
        explain_every: int | None = None,
        on_explain: ExplanationHandler | None = None,
        stop_on_anomaly: bool = False,
        max_alerts: int | None = None,
    ) -> None:
        if explain_every is not None and (
            isinstance(explain_every, bool) or not isinstance(explain_every, int)
        ):
            raise TypeError("explain_every must be an integer or None")
        if explain_every is not None and explain_every < 1:
            raise ValueError("explain_every must be at least 1")
        if explain_every is not None and on_explain is None:
            raise ValueError("on_explain is required when explain_every is configured")
        if max_alerts is not None and (
            isinstance(max_alerts, bool) or not isinstance(max_alerts, int) or max_alerts < 1
        ):
            raise ValueError("max_alerts must be a positive integer or None")
        self.max_alerts = max_alerts
        self.total_alerts = 0
        self.monitor = monitor or TrainLensMonitor()
        self.alerts_enabled = alerts
        self.explain_every = explain_every
        self.on_explain = on_explain
        self.stop_on_anomaly = stop_on_anomaly
        self.alerts: list[TrainingAlert] = []
        self.stop_requested = False
        self.model: Any | None = None
        self._last_explained_step: int | None = None

    def reset(self) -> None:
        """Reset for a new independent run, preserving the configured callbacks."""
        self.monitor.reset()
        self.alerts.clear()
        self.total_alerts = 0
        self.stop_requested = False
        self.model = None
        self._last_explained_step = None

    def set_model(self, model: Any) -> None:
        """Receive the active model from Keras without importing Keras."""

        self.model = model

    def observe(self, step: int, metrics: Mapping[str, Any]) -> tuple[TrainingAlert, ...]:
        """Normalize a framework metric mapping and update the monitor."""

        numeric = _numeric_metrics(metrics)
        if not numeric:
            return ()
        detected = self.monitor.observe(step, numeric)
        self.total_alerts += len(detected)
        if self.alerts_enabled:
            self.alerts.extend(detected)
            if self.max_alerts is not None:
                del self.alerts[:-self.max_alerts]
        if self.stop_on_anomaly and any(alert.severity == "critical" for alert in detected):
            self.stop_requested = True
            if self.model is not None and hasattr(self.model, "stop_training"):
                self.model.stop_training = True
        if (
            self.explain_every is not None
            and step % self.explain_every == 0
            and self.on_explain is not None
            and self._last_explained_step != step
        ):
            self._last_explained_step = step
            latest = self.monitor.latest_observation
            if latest is not None:
                self.on_explain(latest)
        return detected

    def on_epoch_end(self, epoch: int, logs: Mapping[str, Any] | None = None) -> None:
        """Keras-compatible epoch hook."""

        self.observe(epoch, logs or {})

    def on_log(
        self,
        args: Any = None,
        state: Any = None,
        control: Any = None,
        logs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Hugging Face Transformers-compatible logging hook."""

        del args, kwargs
        step = _framework_step(getattr(state, "global_step", None), self.monitor)
        self.observe(step, logs or {})
        if self.stop_requested and control is not None:
            control.should_training_stop = True
        return control

    def on_train_epoch_end(self, trainer: Any, pl_module: Any = None) -> None:
        """PyTorch Lightning-compatible training epoch hook."""

        del pl_module
        step = _framework_step(getattr(trainer, "current_epoch", None), self.monitor)
        metrics = getattr(trainer, "callback_metrics", None)
        self.observe(step, metrics if metrics is not None else {})
        if self.stop_requested and hasattr(trainer, "should_stop"):
            trainer.should_stop = True


def _framework_step(value: Any, monitor: TrainLensMonitor) -> int:
    if value is None:
        # The retained history length may stop increasing or be unrelated to
        # framework steps. Advance from the actual last step instead.
        latest = monitor.latest_observation
        return latest.step + 1 if latest is not None else 0
    if isinstance(value, bool):
        raise TypeError("framework step must be an integer")
    try:
        return index(value)
    except TypeError as exc:
        raise TypeError("framework step must be an integer") from exc


def _numeric_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for name, value in metrics.items():
        if isinstance(value, bool):
            continue
        try:
            item = getattr(value, "item", None)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            continue
        if callable(item):
            try:
                candidate = item()
            except (AttributeError, OverflowError, TypeError, ValueError, RuntimeError):
                continue
        else:
            candidate = value
        if isinstance(candidate, int | float) and not isinstance(candidate, bool):
            try:
                normalized[str(name)] = float(candidate)
            except OverflowError:
                continue
    return normalized
