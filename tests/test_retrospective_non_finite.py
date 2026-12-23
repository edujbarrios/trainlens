"""Non-finite history regression tests; runnable without real ML frameworks."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from trainlens import (
    AnalysisConfig,
    ContextPolicy,
    TrainingRun,
    analyze,
    build_agent_context,
    build_agent_context_from_run,
    compare_runs,
    diagnose_trend,
    load_run,
    preview_notebook_context,
    render_report,
    save_run,
    select_checkpoint,
    training_curves,
    training_run_from_analysis,
)
from trainlens.analyzers.metrics import extract_metric_series
from trainlens.analyzers.traces import extract_trace_events
from trainlens.introspection import NotebookInspector
from trainlens.models.metric import MetricSeries
from trainlens.pipeline import analyze_snapshot
from trainlens.run_metrics import final_metric_values


class FakeModel:
    def fit(self) -> None:
        pass

    def predict(self) -> None:
        pass


class FakeHistory:
    def __init__(self, history: dict[str, list[float]], model: object | None = None) -> None:
        self.history = history
        self.model = model


FakeHistory.__module__ = "keras.callbacks"


class FakeTrainer:
    def __init__(self, logs: list[dict[str, float]], model: object | None = None) -> None:
        self.state = type("State", (), {"log_history": logs})()
        self.model = model


FakeTrainer.__module__ = "transformers.trainer"


class Scalar:
    def __init__(self, value: float | bool) -> None:
        self.value = value

    def item(self) -> float | bool:
        return self.value


class FakeLightning:
    global_step = 30
    callback_metrics = {"val_loss": Scalar(math.nan), "train_loss": Scalar(math.inf)}


FakeLightning.__module__ = "lightning.pytorch.trainer"


class RetrospectiveNonFiniteTests(unittest.TestCase):
    def test_numeric_history_counts_each_kind_and_reports_recovery(self) -> None:
        data = {"history": {"loss": [1.0, math.nan, math.inf, -math.inf, 0.6]}}
        result = analyze(data)
        series = result.metric_series["loss"]
        summary = series.non_finite
        assert summary is not None
        assert (summary.nan_count, summary.positive_infinity_count,
                summary.negative_infinity_count) == (1, 1, 1)
        assert (summary.first_position, summary.last_position) == (2, 4)
        assert summary.count == 3 and not summary.final_invalid
        assert summary.first_step is None and summary.last_step is None
        assert series.values == (1.0, 0.6)
        assert result.metrics == {"train_loss": 0.6}
        assert sum(signal.severity == "critical" for signal in result.signals) == 1

    def test_final_invalid_is_not_replaced_by_last_finite(self) -> None:
        result = analyze({"history": {"loss": [0.8, 0.4, math.nan]}})
        series = result.metric_series["loss"]
        assert series.values == (0.8, 0.4)
        assert series.last is None
        assert series.non_finite is not None and series.non_finite.final_invalid
        assert "train_loss" not in result.metrics
        assert not any("Final" in text for text in result.summary)
        assert any("no final metric" in signal.detail for signal in result.signals)

    def test_all_invalid_is_observable_but_not_plottable(self) -> None:
        data = {"metrics": {"val_loss": [math.nan, math.inf], "accuracy": -math.inf}}
        result = analyze(data)
        assert result.metrics == {}
        assert set(result.metric_series) == {"validation_loss", "accuracy"}
        assert all(not series.values for series in result.metric_series.values())
        assert len(result.signals) == 2
        assert extract_metric_series(data) == {}
        assert not training_curves(data)

    def test_explicit_step_and_fractional_epoch_provenance(self) -> None:
        data = {"log_history": [
            {"step": 10, "loss": 1.0},
            {"step": 20, "loss": math.nan},
            {"epoch": 2.5, "loss": -math.inf},
            {"step": 40, "loss": 0.7},
        ]}
        result = analyze(data)
        series = result.metric_series["loss"]
        assert series.steps == (10, 40)
        summary = series.non_finite
        assert summary is not None
        assert (summary.first_step, summary.last_step) == (20, 2.5)
        evidence = result.signals[0].evidence_refs[0]
        assert evidence.start_step == 20 and evidence.end_step == 2.5

    def test_bad_metadata_and_non_numeric_values_are_not_non_finite_metrics(self) -> None:
        data = {"log_history": [
            {"step": math.inf, "epoch": math.nan, "loss": 1.2, "message": "nan"},
            {"step": 2, "loss": None, "accuracy": Scalar(True)},
            {"step": 3, "loss": "bad"},
        ]}
        result = analyze(data)
        assert result.metrics == {"train_loss": 1.2}
        assert not any("Non-finite" in signal.title for signal in result.signals)
        assert result.metric_series["loss"].steps == (None,)
        assert result.trace[0].step is None and result.trace[0].epoch is None

    def test_trace_keeps_finite_metrics_and_ignores_invalid_metadata(self) -> None:
        trace = {"training_trace": [
            {"step": math.inf, "loss": math.inf, "accuracy": 0.8},
            "logging resumed",
            {"epoch": math.nan, "loss": 0.7},
        ]}
        events = extract_trace_events(trace)
        assert events[0].metrics == {"accuracy": 0.8}
        assert events[0].step is None and events[-1].epoch is None
        result = analyze(trace)
        assert result.metric_series["train_loss"].non_finite is not None

    def test_keras_adapter_keeps_anomalies_and_snapshot_is_stable(self) -> None:
        history = FakeHistory({"loss": [1.0, math.nan, 0.7]})
        snapshot = NotebookInspector().snapshot({"history": history})
        assert snapshot.framework_artifacts[0].history["loss"] == (1.0, 0.7)
        history.history["loss"] = [0.5]
        result = analyze_snapshot(snapshot)
        assert result.framework == "keras"
        assert result.metric_series["loss"].non_finite is not None
        assert result.metrics["train_loss"] == 0.7

    def test_huggingface_all_invalid_selected_artifact(self) -> None:
        trainer = FakeTrainer([{"step": 10, "eval_loss": math.inf}], FakeModel())
        result = analyze({"trainer": trainer})
        summary = result.metric_series["validation_loss"].non_finite
        assert summary is not None and summary.first_step == 10
        assert result.framework == "huggingface"
        assert result.metrics == {}

    def test_lightning_tensor_scalars_are_detected(self) -> None:
        result = analyze({"trainer": FakeLightning()})
        assert result.framework == "lightning"
        assert set(result.metric_series) == {"train_loss", "validation_loss"}
        assert result.metrics == {}
        assert all(signal.severity == "critical" for signal in result.signals)
        summary = result.metric_series["train_loss"].non_finite
        assert summary is not None and summary.first_step == 30

    def test_unrelated_or_overridden_source_cannot_add_anomaly(self) -> None:
        a, b = FakeModel(), FakeModel()
        namespace = {"a": a, "b": b,
                     "trainer_a": FakeTrainer([{"loss": 0.4}], a),
                     "trainer_b": FakeTrainer([{"loss": math.nan}], b)}
        result = analyze(namespace, config=AnalysisConfig(model="a"))
        assert not any("Non-finite" in signal.title for signal in result.signals)
        result = analyze(namespace, config=AnalysisConfig(model="b", metrics={"loss": 0.5}))
        assert result.metrics == {"train_loss": 0.5}
        assert not any("Non-finite" in signal.title for signal in result.signals)
        result = analyze(namespace, config=AnalysisConfig(model="b"))
        assert result.metric_series["loss"].non_finite is not None

    def test_non_finite_held_out_is_report_only(self) -> None:
        data = {"history": {"loss": [0.8, 0.5], "eval_loss": [0.9, 0.6]},
                "test_metrics": {"eval_loss": math.nan}}
        result = analyze(data)
        assert "test_loss" not in result.metrics
        assert result.metrics["validation_loss"] == 0.6
        signals = [item for item in result.signals if "Non-finite" in item.title]
        assert len(signals) == 1 and signals[0].severity == "warning"
        assert "Held-out" in signals[0].detail
        assert not any("Investigate the first non-finite" in x.action
                       for x in result.recommendations)

    def test_invalid_points_cannot_create_false_plateau(self) -> None:
        result = analyze(
            {"history": {"val_loss": [0.5, 0.5, math.nan, 0.5, 0.5, 0.5]}},
            config=AnalysisConfig(adaptive_diagnostics=True),
        )
        assert diagnose_trend(result.metric_series["validation_loss"]) is None
        assert not any("stabilized" in s.title or "plateau" in s.title.lower()
                       or "Adaptive trend" in s.title for s in result.signals)

    def test_llm_and_agent_context_do_not_report_stale_final(self) -> None:
        data = {"metrics": {"loss": [1.0, math.nan], "val_loss": 0.7}}
        llm = preview_notebook_context(data)
        agent = build_agent_context(data)
        assert llm.metrics == {"validation_loss": 0.7}
        assert dict(agent.metrics) == {"validation_loss": 0.7}
        assert "final observation INVALID" in llm.markdown
        assert any("non-finite observation" in item.detail for item in agent.evidence)
        curves = training_curves(data, metrics=("loss",))
        assert curves[0].non_finite is not None and curves[0].non_finite.final_invalid

    def test_portable_run_roundtrip_and_report_remain_strict_json(self) -> None:
        data = {"metrics": {"loss": [1.0, math.inf], "test_loss": -math.inf}}
        result = analyze(data)
        run = training_run_from_analysis(result)
        with tempfile.TemporaryDirectory() as directory:
            path = save_run(run, Path(directory) / "run.json")
            payload = json.loads(path.read_text())
            assert payload["schema_version"] == 2
            assert load_run(path) == run
            assert final_metric_values(load_run(path)) == {}
            agent = build_agent_context_from_run(load_run(path))
            assert dict(agent.metrics) == {}
            assert "Non-finite training metric" in agent.markdown
            payload["schema_version"] = 1
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "schema version 2"):
                load_run(path)
        # NaN/Infinity are diagnostic text, never non-standard JSON number tokens.
        def reject_constant(value: str) -> None:
            raise AssertionError(value)

        report = render_report(result, format="json")
        assert isinstance(report, str)
        json.loads(report, parse_constant=reject_constant)

    def test_clean_run_stays_version_one_and_invalid_summary_is_rejected(self) -> None:
        clean = TrainingRun(metrics=(MetricSeries("loss", (0.5,)),))
        invalid = training_run_from_analysis(analyze({"loss": [0.5, math.nan]}))
        with tempfile.TemporaryDirectory() as directory:
            p = save_run(clean, Path(directory) / "clean.json")
            assert json.loads(p.read_text())["schema_version"] == 1
            assert load_run(p) == clean
            p = save_run(invalid, Path(directory) / "invalid.json")
            payload = json.loads(p.read_text())
            payload["metrics"][0]["non_finite"]["nan_count"] = -1
            p.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "non_finite summary"):
                load_run(p)

    def test_comparison_and_checkpoint_do_not_treat_filtered_history_as_complete(self) -> None:
        result = analyze({"history": {"val_loss": [0.8, math.nan, 0.6, math.inf]}})
        run = training_run_from_analysis(result)
        baseline = TrainingRun(metrics=(MetricSeries("validation_loss", (0.9, 0.7)),))
        comparison = compare_runs(baseline, run)
        assert comparison.metrics[0].experiment is None
        assert not comparison.trajectories
        assert any("final metric unavailable" in note for note in comparison.notes)
        with self.assertRaisesRegex(ValueError, "original unfiltered observations"):
            select_checkpoint(run)
        selected = select_checkpoint({"validation_loss": [0.8, math.nan, 0.6]})
        assert selected.best_index == 2

    def test_arbitrary_numeric_arrays_are_not_training_metrics(self) -> None:
        result = analyze({"features": [0.1, math.nan], "y_train": [0, math.nan],
                          "metrics": {"custom_measure": [1.0, math.nan]}})
        assert set(result.metric_series) == {"custom_measure"}
        assert len(result.signals) == 1
        assert "custom_measure" in result.signals[0].detail

    def test_metric_budget_prioritizes_non_finite_evidence(self) -> None:
        context = preview_notebook_context(
            {"metrics": {"accuracy": [0.6, 0.7], "validation_loss": [1.0, math.nan]}},
            context_policy=ContextPolicy(max_metric_series=1),
        )
        assert "`validation_loss`: non_finite_count=1" in context.markdown
        assert "1 additional metric series omitted" in context.markdown

    def test_scalar_values_and_overflow_are_handled(self) -> None:
        result = analyze({"metrics": {"loss": Scalar(math.nan), "val_loss": 10**400,
                                     "accuracy": Scalar(True)}})
        assert result.metric_series["loss"].non_finite is not None
        assert result.metrics == {}
        assert set(result.metric_series) == {"loss"}


if __name__ == "__main__":
    unittest.main()
