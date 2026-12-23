"""Regression coverage for held-out split attribution and tuning safeguards."""

from __future__ import annotations

import unittest

from trainlens import (
    ExperimentRun,
    MetricConstraint,
    ObjectiveSpec,
    TrainingRun,
    TrainLensMonitor,
    analyze,
    build_agent_context,
    compare_runs,
    leaderboard,
    parameter_effects,
    pareto_front,
    preview_notebook_context,
    select_checkpoint,
    suggest_multiobjective_experiment,
    suggest_next_experiment,
    training_curves,
)
from trainlens.analyzers.metrics import extract_metric_series
from trainlens.heuristics.metrics import (
    detect_convergence,
    detect_overfitting,
    detect_validation_instability,
)
from trainlens.models.metric import MetricSeries
from trainlens.run_metrics import final_metric_values

ALIASES = (
    "test_loss", "testing_loss", "holdout/loss", "heldout_loss",
    "held-out loss", "loss/test", "loss_test", "loss:held_out", "eval_test_loss", "loss/test/eval",
)


class HeldOutProtectionTests(unittest.TestCase):
    def test_test_log_container_preserves_split_and_steps(self) -> None:
        series = extract_metric_series({
            "history": {"loss": [0.8, 0.6], "val_loss": [0.9, 0.7]},
            "test_metrics": [
                {"step": 10, "loss": 0.5, "eval_accuracy": 0.7},
                {"step": 20, "loss": 0.4, "eval_accuracy": 0.8},
            ],
        })
        assert series["loss"].values == (0.8, 0.6)
        assert series["validation_loss"].values == (0.9, 0.7)
        assert series["test_loss"].values == (0.5, 0.4)
        assert series["test_loss"].steps == (10, 20)
        assert series["test_accuracy"].split == "test"
        assert "validation_accuracy" not in series

    def test_test_container_overrides_framework_eval_keys(self) -> None:
        result = analyze({
            "history": {"loss": [0.8, 0.5], "eval_loss": [0.9, 0.6]},
            "test_metrics": {"eval_loss": 0.2, "eval_accuracy": 0.95},
        })
        assert result.metrics["validation_loss"] == 0.6
        assert result.metrics["test_loss"] == 0.2
        assert result.metrics["test_accuracy"] == 0.95

    def test_aliases_are_canonical_in_notebook_and_portable_run(self) -> None:
        for name in ALIASES:
            with self.subTest(name=name):
                series = extract_metric_series({"history": {name: [0.8, 0.3]}})
                assert set(series) == {"test_loss"}
                assert series["test_loss"].split == "test"
                run = TrainingRun(metrics=(MetricSeries(name, (0.8, 0.3)),))
                assert final_metric_values(run) == {"test_loss": 0.3}

    def test_framework_history_retains_heldout_container_role(self) -> None:
        class History:
            history = {"loss": [0.8, 0.3], "eval_accuracy": [0.5, 0.9]}

        History.__module__ = "keras.callbacks"
        result = analyze({"test_history": History()})
        assert result.metrics == {"test_loss": 0.3, "test_accuracy": 0.9}

    def test_explicit_test_name_is_not_downgraded_by_validation_container(self) -> None:
        series = extract_metric_series({"validation_metrics": [{"test_loss": 0.4}]})
        assert set(series) == {"test_loss"}
        assert series["test_loss"].split == "test"

    def test_checkpoint_rejects_all_explicit_aliases(self) -> None:
        for name in ALIASES:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "not test metrics"):
                select_checkpoint({name: [0.8, 0.3]}, metric=name, direction="min")
        run = TrainingRun(metrics=(MetricSeries("loss/test", (0.8, 0.3)),))
        with self.assertRaisesRegex(ValueError, "not test metrics"):
            select_checkpoint(run, metric="test_loss")

    def test_conflicting_portable_split_metadata_is_rejected(self) -> None:
        run = TrainingRun(metrics=(MetricSeries("loss/test", (0.3,), split="validation"),))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            final_metric_values(run)

    def test_test_objectives_cannot_drive_next_experiments(self) -> None:
        for name in ALIASES:
            run = ExperimentRun("baseline", {name: 0.4, "validation_loss": 0.5})
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "held-out test"):
                suggest_next_experiment([run], objective_metric=name)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "held-out test"):
                suggest_multiobjective_experiment([run], [ObjectiveSpec(name, "min")])
        run = ExperimentRun("baseline", {"test_loss": 0.4, "validation_loss": 0.5})
        recommendation = suggest_next_experiment([run])
        assert recommendation.success_criteria[0].metric == "validation_loss"

    def test_test_constraints_cannot_filter_candidate_experiments(self) -> None:
        run = ExperimentRun("baseline", {"validation_loss": 0.5, "test_loss": 0.3})
        objectives = [ObjectiveSpec("validation_loss")]
        constraints = [MetricConstraint("test_loss", "<=", 0.4)]
        with self.assertRaisesRegex(ValueError, "held-out test"):
            pareto_front([run], objectives, constraints=constraints)
        with self.assertRaisesRegex(ValueError, "held-out test"):
            suggest_multiobjective_experiment([run], objectives, constraints=constraints)
        with self.assertRaisesRegex(ValueError, "held-out test"):
            pareto_front([run], [ObjectiveSpec("test_loss")])

    def test_leaderboard_and_parameter_effects_reject_test_objectives(self) -> None:
        run = TrainingRun(metrics=(
            MetricSeries("loss/test", (0.3,)), MetricSeries("validation_loss", (0.4,)),
        ))
        with self.assertRaisesRegex(ValueError, "held-out test"):
            leaderboard([run], [ObjectiveSpec("test_loss")])
        with self.assertRaisesRegex(ValueError, "held-out test"):
            leaderboard(
                [run], [ObjectiveSpec("validation_loss")],
                constraints=[MetricConstraint("loss/test", "<=", 0.4)],
            )
        with self.assertRaisesRegex(ValueError, "held-out test"):
            parameter_effects([run], metric="test_loss")
        assert leaderboard([run], [ObjectiveSpec("validation_loss")]).rows[0].rank == 1

    def test_test_results_remain_available_for_reporting(self) -> None:
        namespace = {"test_logs": [{"step": 1, "eval_loss": 0.7}, {"step": 2, "loss": 0.4}]}
        result = analyze(namespace)
        assert result.metrics == {"test_loss": 0.4}
        assert result.trace[0].metrics == {"test_loss": 0.7}
        curves = training_curves(namespace, metrics=("loss",))
        assert len(curves) == 1 and curves[0].split == "test"
        context = preview_notebook_context(namespace)
        assert context.metrics == {"test_loss": 0.4}
        assert "final evaluation evidence only" in context.markdown
        agent = build_agent_context(namespace)
        assert agent.metrics == {"test_loss": 0.4}
        assert "Do not tune against held-out test evidence" in agent.markdown

    def test_run_comparison_reports_final_test_not_best_test(self) -> None:
        baseline = TrainingRun(metrics=(MetricSeries("loss/test", (0.2, 0.5)),))
        candidate = TrainingRun(metrics=(MetricSeries("test_loss", (0.1, 0.6)),))
        comparison = compare_runs(baseline, candidate)
        assert comparison.metrics[0].name == "test_loss"
        assert comparison.metrics[0].baseline == 0.5
        assert comparison.metrics[0].experiment == 0.6
        assert not comparison.trajectories
        assert any("final evaluation evidence only" in note for note in comparison.notes)

    def test_monitor_does_not_emit_training_alerts_from_heldout_results(self) -> None:
        monitor = TrainLensMonitor()
        for index in range(3):
            assert not monitor.observe(index, {"loss/test": 0.4, "held_out_loss": float("nan")})
        assert len(monitor.observations) == 3
        assert "loss/test" in monitor.observations[-1].metrics
        assert monitor.observe(4, {"validation_loss": float("nan")})

    def test_heuristics_do_not_reinterpret_test_as_validation(self) -> None:
        test = MetricSeries("loss", (0.4, 0.9, 0.9, 0.9), split="heldout")
        train = MetricSeries("train_loss", (0.1,))
        assert detect_overfitting(train, test) is None
        assert detect_validation_instability(test) is None
        assert detect_convergence(test) is None
