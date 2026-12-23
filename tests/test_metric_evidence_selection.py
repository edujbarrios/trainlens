"""Regression tests for isolated, authoritative metric evidence."""

from __future__ import annotations

import unittest

from trainlens import AnalysisConfig, analyze, preview_notebook_context
from trainlens.models.snapshot import FrameworkArtifact, NotebookSnapshot
from trainlens.pipeline import analyze_snapshot


class FakeModel:
    def fit(self) -> None:
        pass

    def predict(self) -> None:
        pass


class FakeTrainer:
    def __init__(self, model: FakeModel, loss: float, learning_rate: float) -> None:
        self.model = model
        self.state = type("State", (), {
            "log_history": [
                {"step": 10, "loss": 1.0, "eval_loss": 1.1},
                {"step": 20, "loss": loss, "eval_loss": loss + 0.1},
            ],
        })()
        self.args = type("Args", (), {"learning_rate": learning_rate})()


FakeTrainer.__module__ = "transformers.trainer"


class FakeKerasHistory:
    def __init__(self, model: FakeModel, loss: float) -> None:
        self.model = model
        self.history = {"loss": [1.0, loss]}


FakeKerasHistory.__module__ = "keras.callbacks"


class MetricEvidenceSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.a = FakeModel()
        self.b = FakeModel()
        self.trainer_a = FakeTrainer(self.a, 0.2, 0.001)
        self.trainer_b = FakeTrainer(self.b, 0.8, 0.002)
        self.namespace = {
            "model_a": self.a,
            "model_b": self.b,
            "trainer_a": self.trainer_a,
            "trainer_b": self.trainer_b,
            "history": {"loss": [1.0, 0.95], "val_loss": [1.1, 0.99]},
        }

    def test_explicit_metrics_replace_inferred_evidence(self) -> None:
        config = AnalysisConfig(metrics={"val_loss": [0.4, 0.3]})
        result = analyze(self.namespace, config=config)
        context = preview_notebook_context(self.namespace, analysis_config=config)
        assert result.metrics == {"validation_loss": 0.3}
        assert context.metrics == {"validation_loss": 0.3}
        assert not result.trace

    def test_empty_explicit_metrics_are_authoritative(self) -> None:
        config = AnalysisConfig(metrics={})
        assert analyze(self.namespace, config=config).metrics == {}
        assert preview_notebook_context(self.namespace, analysis_config=config).metrics == {}

    def test_selected_model_uses_its_own_trainer(self) -> None:
        config = AnalysisConfig(model="model_a")
        result = analyze(self.namespace, config=config)
        context = preview_notebook_context(self.namespace, analysis_config=config)
        assert result.metric_series["loss"].values == (1.0, 0.2)
        assert result.metric_series["loss"].steps == (10, 20)
        assert result.metrics["train_loss"] == 0.2
        assert context.metrics["loss"] == 0.2
        assert any("trainer_a" in line for line in result.summary)
        assert not any("Adapted huggingface metrics from `trainer_b`" in line
                       for line in result.summary)
        assert result.trace[-1].metrics["loss"] == 0.2

    def test_trainer_selector_selects_associated_model(self) -> None:
        config = AnalysisConfig(trainer="trainer_b", strict=True)
        result = analyze(self.namespace, config=config)
        context = preview_notebook_context(self.namespace, analysis_config=config)
        assert result.metrics["train_loss"] == 0.8
        assert context.metrics["loss"] == 0.8
        assert "Learning rates: base=0.002." in result.summary

    def test_conflicting_model_and_trainer_are_rejected(self) -> None:
        config = AnalysisConfig(model="model_a", trainer="trainer_b")
        with self.assertRaisesRegex(ValueError, "different model"):
            analyze(self.namespace, config=config)
        with self.assertRaisesRegex(ValueError, "different model"):
            preview_notebook_context(self.namespace, analysis_config=config)

    def test_strict_same_model_with_multiple_histories_requires_selection(self) -> None:
        namespace = {"model": self.a, "trainer_a": self.trainer_a,
                     "trainer_b": FakeTrainer(self.a, 0.9, 0.003)}
        with self.assertRaisesRegex(ValueError, "multiple metric sources"):
            analyze(namespace, config=AnalysisConfig(model="model", strict=True))
        result = analyze(namespace, config=AnalysisConfig(model="model", trainer="trainer_a"))
        assert result.metrics["train_loss"] == 0.2

    def test_aliases_of_one_trainer_are_not_ambiguous(self) -> None:
        namespace = {"model": self.a, "trainer": self.trainer_a, "alias": self.trainer_a}
        result = analyze(namespace, config=AnalysisConfig(model="model", strict=True))
        assert result.metric_series["loss"].values == (1.0, 0.2)

    def test_selected_model_never_adopts_another_models_metrics(self) -> None:
        namespace = {"model_a": self.a, "trainer_b": self.trainer_b}
        result = analyze(namespace, config=AnalysisConfig(model="model_a"))
        assert result.metrics == {}
        assert any("No framework metric source" in line for line in result.summary)

    def test_keras_history_is_linked_to_model(self) -> None:
        namespace = {"model_a": self.a, "model_b": self.b,
                     "history_a": FakeKerasHistory(self.a, 0.2),
                     "history_b": FakeKerasHistory(self.b, 0.8)}
        result = analyze(namespace, config=AnalysisConfig(model="model_a"))
        assert result.metric_series["loss"].values == (1.0, 0.2)

    def test_latest_metrics_are_fallback_not_history_replacement(self) -> None:
        snapshot = NotebookSnapshot(
            framework_artifacts=(FrameworkArtifact(
                variable_name="trainer", framework="huggingface", type_name="FakeTrainer",
                history={}, log_history=({"step": 10, "loss": 1.0},
                                         {"step": 20, "loss": 0.2}),
                latest_metrics={"loss": 0.2, "eval_accuracy": 0.9},
                model_ref=self.a, model_name="FakeModel",
            ),),
            raw_namespace={"trainer": self.trainer_a},
        )
        result = analyze_snapshot(snapshot)
        assert result.metric_series["loss"].values == (1.0, 0.2)
        assert result.metric_series["loss"].steps == (10, 20)
        assert result.metrics["validation_accuracy"] == 0.9
