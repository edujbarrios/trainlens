"""Regression tests for bounded extraction and original metric coordinates."""

from __future__ import annotations

import unittest

from trainlens import analyze
from trainlens.analyzers.metrics import extract_metric_observations
from trainlens.analyzers.traces import extract_trace_events
from trainlens.introspection.adapters import HuggingFaceTrainerAdapter


class CountingScalar:
    def __init__(self, value: float | bool) -> None:
        self.value = value
        self.calls = 0

    def item(self) -> float | bool:
        self.calls += 1
        return self.value


class Trainer:
    def __init__(self, logs: list[dict[str, object]]) -> None:
        self.state = type("State", (), {"log_history": logs})()
        self.model = None


Trainer.__module__ = "transformers.trainer"


class ReleaseReadinessTests(unittest.TestCase):
    def test_explicit_mappings_and_logs_are_normalized_once(self) -> None:
        loss = CountingScalar(0.5)
        step = CountingScalar(2.0)
        validation = CountingScalar(0.7)
        data = {
            "history": {"loss": [loss]},
            "log_history": [{"step": step, "eval_loss": validation}],
        }
        series = extract_metric_observations(data)
        assert series["loss"].values == (0.5,)
        assert series["validation_loss"].steps == (2,)
        assert (loss.calls, step.calls, validation.calls) == (1, 1, 1)

    def test_explicit_priority_remains_independent_of_namespace_order(self) -> None:
        source = {
            "metrics": {"loss": [0.2]},
            "history": {"loss": [0.8]},
        }
        assert extract_metric_observations(source)["loss"].last == 0.2

    def test_unrelated_records_and_arrays_are_not_metric_sources(self) -> None:
        class UnrelatedArray:
            @property
            def shape(self) -> tuple[int]:
                raise AssertionError("unrelated array was inspected")

        assert not extract_metric_observations({
            "rows": [{"loss": 0.8}, {"loss": 0.2}],
            "features": UnrelatedArray(),
        })

    def test_framework_coordinates_survive_removed_records(self) -> None:
        trainer = Trainer([
            {"loss": 1.0},
            {"other": float("nan")},
            {"loss": 0.5},
            {"step": "invalid", "loss": 0.4},
        ])
        artifact = HuggingFaceTrainerAdapter().extract("trainer", trainer)
        assert artifact is not None
        assert artifact.normalized_metrics["loss"].steps == (1, 3, None)
        assert analyze({"trainer": trainer}).metric_series["loss"].steps == (1, 3, None)

    def test_invalid_steps_are_not_coerced_or_allowed_to_crash(self) -> None:
        logs = [
            {"step": CountingScalar(True), "loss": 1.0},
            {"step": 10**400, "loss": 0.8},
            {"step": 1.3, "loss": 0.5},
        ]
        assert extract_metric_observations({"logs": logs})["loss"].steps == (None, None, None)
        assert [event.step for event in extract_trace_events({"logs": logs})] == [None] * 3

    def test_recent_trace_only_converts_requested_events(self) -> None:
        values = [CountingScalar(float(index)) for index in range(1000)]
        events = extract_trace_events({
            "logs": [{"step": index, "loss": value} for index, value in enumerate(values)],
            "training_trace": [{"step": 1000, "loss": 0.1}],
        }, max_events=3)
        assert [event.step for event in events] == [998, 999, 1000]
        assert sum(value.calls for value in values) == 2

    def test_lightning_step_metadata_survives_normalization(self) -> None:
        class TrainerLike:
            callback_metrics = {"train_loss": 0.5}
            global_step = 200

        result = analyze({"trainer": TrainerLike()})
        assert result.metric_series["train_loss"].steps == (200,)
