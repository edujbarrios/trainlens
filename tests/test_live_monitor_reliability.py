"""Regression tests for sparse metric streams, alerts and callback lifecycle."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from trainlens import MonitorConfig, TrainingAlert, TrainLensCallback, TrainLensMonitor


class NoFullScan(list):
    def __iter__(self):
        raise AssertionError("built-in monitor and callbacks must not snapshot full history")


class LiveMonitorReliabilityTests(unittest.TestCase):
    def test_sparse_validation_pairs_detect_overfitting(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=3))
        for step in (10, 20, 30):
            # Realistic split logging: the training log and evaluation log
            # arrive independently at the same global step.
            assert not monitor.observe(step - 5, {"loss": 1.2 - step / 100})
            assert not monitor.observe(step, {"loss": 1.0 - step / 100})
            alerts = monitor.observe(step, {"eval_loss": 1.0 + step / 100})
            if step < 30:
                assert not alerts
        assert [alert.code for alert in alerts] == ["possible_overfitting"]
        assert alerts[0].step == 30
        assert "10–30" in alerts[0].message

    def test_unpaired_losses_do_not_invent_alignment(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=3))
        for step in range(1, 10):
            values = (
                {"train_loss": 1 - step / 10}
                if step % 2 else {"val_loss": 1 + step / 10}
            )
            assert not any(
                alert.code == "possible_overfitting" for alert in monitor.observe(step, values)
            )

    def test_stagnation_uses_relevant_observations_only(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=3))
        for step in (1, 4, 8):
            alerts = monitor.observe(step, {"eval_loss": 0.5})
            assert not monitor.observe(step + 1, {"accuracy": 0.8})
        assert [alert.code for alert in alerts] == ["stagnation:eval_loss"]
        assert alerts[0].evidence == (
            "step 1: eval_loss=0.5", "step 4: eval_loss=0.5", "step 8: eval_loss=0.5",
        )
        assert not monitor.observe(10, {"eval_loss": 0.5})

    def test_missing_loss_does_not_rearm_persistent_alert(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        monitor.observe(1, {"loss": 1.0})
        assert monitor.observe(2, {"loss": 1.0})
        for step in range(3, 10):
            assert not monitor.observe(step, {"accuracy": 0.8})
        assert not monitor.observe(10, {"loss": 1.0})
        assert not monitor.observe(11, {"loss": 0.7})
        recurring = monitor.observe(12, {"loss": 0.7})
        assert [alert.code for alert in recurring] == ["stagnation:loss"]

    def test_missing_validation_does_not_rearm_overfitting_alert(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        monitor.observe(1, {"loss": 0.9, "val_loss": 0.7})
        assert monitor.observe(2, {"loss": 0.8, "val_loss": 0.8})
        assert not monitor.observe(3, {"loss": 0.7})
        assert not monitor.observe(4, {"loss": 0.6, "val_loss": 0.9})

    def test_aliases_are_consistent_across_distinct_steps(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=3))
        monitor.observe(1, {"loss/train": 0.9, "loss/val": 0.7})
        monitor.observe(2, {"training-loss": 0.8, "eval loss": 0.8})
        alerts = monitor.observe(3, {"loss": 0.7, "valid_loss": 0.9})
        assert [alert.code for alert in alerts] == ["possible_overfitting"]

    def test_ambiguous_aliases_do_not_produce_divergence(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        monitor.observe(1, {"train_loss": 0.9, "loss": 0.2, "val_loss": 0.7})
        assert not monitor.observe(2, {"train_loss": 0.8, "val_loss": 0.8})
        alerts = monitor.observe(3, {"train_loss": 0.7, "loss": 0.7, "val_loss": 0.9})
        assert [alert.code for alert in alerts] == ["possible_overfitting"]

    def test_non_finite_loss_never_drives_divergence(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        monitor.observe(1, {"train_loss": math.inf, "val_loss": 0.7})
        alerts = monitor.observe(2, {"train_loss": 0.5, "val_loss": math.inf})
        assert [alert.code for alert in alerts] == ["non_finite_metric"]
        assert not monitor.observe(3, {"train_loss": 0.4, "val_loss": 0.8})
        alerts = monitor.observe(4, {"train_loss": 0.3, "val_loss": 0.9})
        assert [alert.code for alert in alerts] == ["possible_overfitting"]

    def test_invalid_unpaired_loss_is_a_barrier(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=3))
        monitor.observe(1, {"loss": 0.9, "val_loss": 0.6})
        monitor.observe(2, {"loss": 0.8, "val_loss": 0.7})
        assert monitor.observe(3, {"loss": math.nan})[0].severity == "critical"
        assert not monitor.observe(4, {"loss": 0.7, "val_loss": 0.8})
        assert not monitor.observe(5, {"loss": 0.6, "val_loss": 0.9})
        assert monitor.observe(6, {"loss": 0.5, "val_loss": 1.0})

    def test_invalid_step_metadata_does_not_stop_training(self) -> None:
        callback = TrainLensCallback(stop_on_anomaly=True)
        assert not callback.observe(1, {
            "epoch": math.nan, "global_step": math.inf, "loss": 0.9,
        })
        assert not callback.stop_requested
        assert callback.monitor.latest_observation is not None
        assert math.isnan(callback.monitor.latest_observation.metrics["epoch"])
        assert callback.observe(2, {"loss": math.inf})
        assert callback.stop_requested

    def test_loss_scale_is_not_an_optimization_loss(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        for step in range(4):
            assert not monitor.observe(step, {"loss_scale": 1024, "loss_scaler": 1024})
        assert monitor.observe(5, {"loss_scale": math.inf})[0].code == "non_finite_metric"

    def test_grouped_non_finite_alerts_deduplicate_each_evidence_item(self) -> None:
        monitor = TrainLensMonitor()
        first = monitor.observe(1, {"loss": math.nan, "gradient_norm": math.inf})
        assert first[0].evidence == ("gradient_norm=inf", "loss=nan")
        assert not monitor.observe(1, {"gradient_norm": math.inf, "loss": math.nan})
        new = monitor.observe(1, {"loss": math.nan, "accuracy": -math.inf})
        assert new[0].evidence == ("accuracy=-inf",)
        changed = monitor.observe(1, {"loss": -math.inf})
        assert changed[0].evidence == ("loss=-inf",)
        assert monitor.observe(2, {"loss": math.nan})[0].evidence == ("loss=nan",)

    def test_heldout_and_ordinary_metadata_do_not_rearm_loss_alerts(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        for step in range(1, 5):
            assert not monitor.observe(step, {"loss/test": math.inf, "test_loss": 0.5})
        monitor.observe(5, {"loss": 0.6})
        assert monitor.observe(6, {"loss": 0.6})
        assert not monitor.observe(7, {"test_accuracy": math.nan})
        assert not monitor.observe(8, {"loss": 0.6})

    def test_same_step_corrections_do_not_duplicate_persistent_warnings(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        monitor.observe(1, {"loss": 1.0})
        assert monitor.observe(2, {"loss": 1.0})
        assert not monitor.observe(2, {"loss": 0.8})
        assert not monitor.observe(2, {"loss": 1.0})
        assert len(monitor.observations) == 2

    def test_retention_bounds_sparse_windows_and_dynamic_metric_names(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2, max_observations=3))
        monitor.observe(1, {"val_loss": 0.5})
        for step in range(2, 6):
            assert not monitor.observe(step, {f"component_{step}_loss": 0.5})
        assert not monitor.observe(6, {"val_loss": 0.5})
        for step in range(7, 100):
            assert not monitor.observe(step, {f"component_{step}_loss": 0.5})
        assert len(monitor.observations) == 3
        assert len(monitor._loss_windows) == 3
        assert len(monitor._loss_labels) == 3
        assert not monitor._active_losses

    def test_partial_retention_is_not_evidence_of_recovery(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=3, max_observations=4))
        for step in (1, 2, 3):
            alerts = monitor.observe(step, {"loss": 0.5})
        assert alerts and alerts[0].code == "stagnation:loss"
        assert not monitor.observe(4, {"accuracy": 0.8})
        assert not monitor.observe(5, {"accuracy": 0.8})
        for step in (6, 7, 8):
            assert not monitor.observe(step, {"loss": 0.5})

    def test_retention_does_not_pair_evicted_steps(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2, max_observations=2))
        monitor.observe(1, {"loss": 0.9, "val_loss": 0.5})
        monitor.observe(2, {"accuracy": 0.6})
        assert not monitor.observe(3, {"loss": 0.8, "val_loss": 0.6})
        assert monitor.observe(4, {"loss": 0.7, "val_loss": 0.7})

    def test_callback_steps_advance_after_retention_and_explicit_large_step(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2, max_observations=2))
        callback = TrainLensCallback(monitor)
        callback.on_log(state=SimpleNamespace(global_step=50), logs={"loss": 1})
        for _ in range(5):
            callback.on_log(state=SimpleNamespace(), logs={"loss": 1})
        callback.on_train_epoch_end(SimpleNamespace(callback_metrics={"loss": 1}))
        assert tuple(item.step for item in monitor.observations) == (55, 56)

    def test_callbacks_do_not_copy_full_history_for_steps_or_explanations(self) -> None:
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        monitor._observations = NoFullScan()
        seen: list[int] = []
        callback = TrainLensCallback(
            monitor, explain_every=1, on_explain=lambda item: seen.append(item.step)
        )
        for step in range(30):
            callback.on_log(state=SimpleNamespace(global_step=step), logs={"loss": 1})
        callback.on_log(logs={"loss": 1})
        assert seen == list(range(31))
        assert monitor.latest_observation is not None
        assert monitor.latest_observation.step == 30

    def test_reset_clears_run_state_but_preserves_configuration(self) -> None:
        seen: list[int] = []
        monitor = TrainLensMonitor(MonitorConfig(patience=2))
        callback = TrainLensCallback(
            monitor, stop_on_anomaly=True, explain_every=1,
            on_explain=lambda item: seen.append(item.step),
        )
        callback.observe(10, {"loss": math.nan})
        assert callback.stop_requested and callback.total_alerts == 1
        callback.reset()
        assert monitor.config.patience == 2 and monitor.latest_observation is None
        assert not callback.alerts and callback.total_alerts == 0 and not callback.stop_requested
        callback.observe(0, {"loss": math.nan})
        assert callback.stop_requested and callback.total_alerts == 1
        assert seen == [10, 0]

    def test_reset_preserves_custom_detectors_and_handlers(self) -> None:
        received: list[TrainingAlert] = []

        def detector(history, current, config):
            return [
                TrainingAlert("custom", "warning", "test", (), current.step, persistent=True)
            ]

        monitor = TrainLensMonitor(on_alert=received.append, detectors=[detector])
        assert monitor.observe(8, {"gradient_norm": 1})
        monitor.reset()
        assert monitor.detectors == (detector,)
        assert monitor.observe(0, {"gradient_norm": 1})
        assert [alert.step for alert in received] == [8, 0]

    def test_duplicate_custom_persistent_alerts_emitted_once_per_update(self) -> None:
        def detector(history, current, config):
            alert = TrainingAlert("custom", "warning", "test", (), current.step, persistent=True)
            return [alert, alert]

        monitor = TrainLensMonitor(detectors=[detector])
        assert len(monitor.observe(1, {"loss": 0.5})) == 1

    def test_lightning_missing_metrics_does_not_create_an_observation(self) -> None:
        callback = TrainLensCallback()
        callback.on_train_epoch_end(SimpleNamespace(current_epoch=2, callback_metrics=None))
        assert not callback.monitor.observations

    def test_invalid_framework_steps_not_silently_truncated(self) -> None:
        callback = TrainLensCallback()
        for value in (True, 1.5, "3"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "must be an integer"):
                callback.on_log(state=SimpleNamespace(global_step=value), logs={"loss": 1})
        assert not callback.monitor.observations

    def test_unrepresentable_numbers_are_rejected_or_skipped_without_partial_updates(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_delta must be finite"):
            MonitorConfig(min_delta=10**400)
        monitor = TrainLensMonitor()
        with self.assertRaisesRegex(ValueError, "cannot be represented"):
            monitor.observe(1, {"loss": 0.5, "large": 10**400})
        assert not monitor.observations
        callback = TrainLensCallback(monitor)
        callback.observe(1, {"loss": 0.5, "large": 10**400})
        assert monitor.latest_observation is not None
        assert monitor.latest_observation.metrics == {"loss": 0.5}


if __name__ == "__main__":
    unittest.main()
