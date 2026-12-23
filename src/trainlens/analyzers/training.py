"""Training-session analyzer."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, cast

from trainlens.adaptive import diagnose_trend
from trainlens.analysis_config import AnalysisConfig
from trainlens.analyzers.base import Analyzer
from trainlens.analyzers.evidence import collect_metric_evidence
from trainlens.analyzers.metrics import metric_splits
from trainlens.analyzers.traces import extract_trace_events
from trainlens.heuristics import (
    detect_class_imbalance,
    detect_convergence,
    detect_overfitting,
    detect_test_shift,
    detect_validation_instability,
)
from trainlens.heuristics.features import infer_feature_names, top_features
from trainlens.heuristics.foundation import (
    detect_adapter_pressure,
    detect_contrastive_misalignment,
    detect_foundation_architecture,
    detect_loss_plateau,
    foundation_recommendations,
)
from trainlens.heuristics.vlm_training import (
    detect_vlm_training_signals,
    vlm_training_recommendations,
)
from trainlens.introspection.models import ModelCandidate
from trainlens.introspection.selection import trainer_for_model
from trainlens.models.analysis import AnalysisResult, EvidenceRef, Recommendation, Signal
from trainlens.models.metric import MetricSeries
from trainlens.models.snapshot import NotebookSnapshot
from trainlens.run_metrics import is_held_out_test_metric
from trainlens.training_profile import TrainingProfile, inspect_training_profile


class TrainingSessionAnalyzer(Analyzer):
    """Combines model, metric, dataset, split, and fine-tuning signals."""

    name = "training_session"

    def analyze(
        self,
        snapshot: NotebookSnapshot,
        model: ModelCandidate | None,
        *,
        config: AnalysisConfig | None = None,
    ) -> AnalysisResult:
        namespace = snapshot.raw_namespace
        model_ref = model.object_ref if model else _first_artifact_model_ref(snapshot)
        metric_evidence = collect_metric_evidence(snapshot, model_ref, config)
        metric_series = metric_evidence.series
        accuracy = metric_splits(metric_series, "accuracy")
        loss = metric_splits(metric_series, "loss")
        train_acc = accuracy.get("train")
        validation_acc = accuracy.get("validation")
        test_acc = accuracy.get("test")
        train_loss = loss.get("train")
        validation_loss = loss.get("validation")
        test_loss = loss.get("test")
        framework = model.framework if model else _first_artifact_framework(snapshot)
        model_name = model.display_name if model else _first_artifact_model_name(snapshot)
        trainer = trainer_for_model(snapshot, model_ref, config, metric_evidence.artifact)
        training_profile = inspect_training_profile(
            model_ref,
            trainer=trainer,
            namespace=snapshot.raw_namespace,
        )
        result = AnalysisResult(model_name=model_name, framework=framework)
        result.metric_series.update(metric_series)
        result.signals.extend(_non_finite_signals(metric_series))
        families = detect_foundation_architecture(model_ref, namespace)

        if model:
            result.summary.append(f"Detected {model.display_name} from `{model.variable_name}`.")
            if model.framework:
                result.summary.append(f"Framework appears to be {model.framework}.")
        elif snapshot.framework_artifacts:
            artifact = snapshot.framework_artifacts[0]
            result.summary.append(
                f"Detected {artifact.framework} training evidence from `{artifact.variable_name}`."
            )
        else:
            result.summary.append("No trained model object was confidently detected.")

        if metric_evidence.notice:
            result.summary.append(metric_evidence.notice)
        for artifact in snapshot.framework_artifacts:
            if artifact is metric_evidence.artifact:
                result.summary.append(
                    f"Adapted {artifact.framework} metrics from `{artifact.variable_name}`."
                )
            elif artifact.training_parameters and (
                artifact.model_ref is None or artifact.model_ref is model_ref
            ):
                result.summary.append(
                    f"Captured {artifact.framework} training parameters from "
                    f"`{artifact.variable_name}`."
                )

        _append_training_profile_summary(result, training_profile)
        _record_latest_metrics(result, metric_series)
        _append_common_metric_summary(
            result,
            train_acc=train_acc,
            validation_acc=validation_acc,
            test_acc=test_acc,
            train_loss=train_loss,
            validation_loss=validation_loss,
            test_loss=test_loss,
        )
        if families:
            result.summary.append(f"Foundation-model profile: {', '.join(families).upper()}.")

        result.trace.extend(extract_trace_events(metric_evidence.trace_namespace))
        labels = (
            config.labels
            if config is not None and config.labels is not None
            else _first_present(namespace, "y_train", "y", "labels", "target")
        )
        overfitting = detect_overfitting(train_acc, validation_acc) or detect_overfitting(
            train_loss, validation_loss
        )
        test_shift = detect_test_shift(validation_acc, test_acc) or detect_test_shift(
            validation_loss, test_loss
        )
        for signal in (
            overfitting,
            test_shift,
            detect_validation_instability(validation_acc or validation_loss),
            detect_convergence(validation_acc or validation_loss or train_acc or train_loss),
            detect_class_imbalance(labels),
            detect_loss_plateau(validation_loss or train_loss),
            detect_contrastive_misalignment(metric_series),
            detect_adapter_pressure(namespace),
        ):
            if signal:
                result.signals.append(signal)

        if config is not None and config.adaptive_diagnostics:
            for series in metric_series.values():
                if not series.name.startswith(("validation_", "val_", "eval_")):
                    continue
                trend = diagnose_trend(series)
                if trend is None or trend.state not in ("stable", "worsening", "oscillating"):
                    continue
                result.signals.append(
                    Signal(
                        title=f"Adaptive trend: {trend.state}",
                        detail=f"{series.name}: {trend.explanation}",
                        severity="info" if trend.state == "stable" else "warning",
                        evidence=(
                            f"recent_change={trend.recent_change:.6g}",
                            f"noise_floor={trend.noise_floor:.6g}",
                        ),
                    )
                )

        vlm_signals = detect_vlm_training_signals(training_profile)
        result.signals.extend(vlm_signals)

        if model:
            result.top_features = top_features(model.object_ref, infer_feature_names(namespace))

        result.recommendations.extend(self._recommendations(result))
        result.recommendations.extend(foundation_recommendations(families, result.signals))
        result.recommendations.extend(
            vlm_training_recommendations(training_profile, vlm_signals)
        )
        return result

    def _recommendations(self, result: AnalysisResult) -> list[Recommendation]:
        recommendations: list[Recommendation] = []
        titles = {signal.title for signal in result.signals}
        if "Non-finite training metric" in titles:
            recommendations.append(
                Recommendation(
                    action=(
                        "Investigate the first non-finite observation before interpreting "
                        "training trends or tuning: inspect input batches, loss and gradient "
                        "calculations, and numerical precision."
                    ),
                    rationale=(
                        "NaN or infinite values indicate a numerical problem in the recorded "
                        "training/validation evidence; the remaining finite points alone "
                        "cannot establish stability."
                    ),
                    confidence=0.95,
                )
            )
        if "Possible overfitting" in titles:
            recommendations.append(
                Recommendation(
                    action=(
                        "Compare the best validation checkpoint with stronger regularization, "
                        "earlier stopping, or a lower-capacity fine-tuning setup."
                    ),
                    rationale=(
                        "A material train/validation gap suggests the model fits the training "
                        "split better than it generalizes."
                    ),
                    confidence=0.78,
                )
            )
        if "Test split underperforms validation" in titles:
            recommendations.append(
                Recommendation(
                    action=(
                        "Keep the test split untouched and inspect validation/test distribution "
                        "differences before tuning further."
                    ),
                    rationale=(
                        "A held-out test degradation can reflect validation over-selection, "
                        "split mismatch, or distribution shift."
                    ),
                    confidence=0.76,
                )
            )
        if "Class imbalance detected" in titles:
            recommendations.append(
                Recommendation(
                    action="Try stratified splitting, class weights, or resampling.",
                    rationale="Minority-class performance can be hidden by aggregate accuracy.",
                    confidence=0.74,
                )
            )
        has_validation = any(name.startswith("validation_") for name in result.metrics)
        has_test = any(is_held_out_test_metric(series) for series in result.metric_series.values())
        if has_validation and not has_test:
            recommendations.append(
                Recommendation(
                    action="Evaluate the selected checkpoint once on a held-out test split.",
                    rationale=(
                        "Validation metrics were detected, but no final test metrics were found. "
                        "A separate test split helps estimate generalization after model selection."
                    ),
                    confidence=0.68,
                )
            )
        if not recommendations:
            recommendations.append(
                Recommendation(
                    action="Run a focused validation error analysis.",
                    rationale=(
                        "Inspecting false positives and false negatives usually "
                        "reveals the next useful experiment."
                    ),
                    confidence=0.52,
                )
            )
        return recommendations


def _non_finite_signals(metric_series: Mapping[str, MetricSeries]) -> list[Signal]:
    signals: list[Signal] = []
    for name, series in sorted(metric_series.items()):
        anomaly = series.non_finite
        if anomaly is None:
            continue
        test = is_held_out_test_metric(series)
        location = f"numeric observations {anomaly.first_position}–{anomaly.last_position}"
        if anomaly.first_step is not None or anomaly.last_step is not None:
            location += (
                f" (first recorded step={anomaly.first_step}, "
                f"last recorded step={anomaly.last_step})"
            )
        detail = (
            f"{name}: {anomaly.count} non-finite observation(s) "
            f"(NaN={anomaly.nan_count}, +Infinity={anomaly.positive_infinity_count}, "
            f"-Infinity={anomaly.negative_infinity_count}) at {location}. "
        )
        if anomaly.final_invalid:
            detail += "The final numeric observation is invalid; no final metric is reported. "
        else:
            detail += "Later finite observations exist; this does not establish stability. "
        detail += (
            "Held-out test evaluation evidence only."
            if test else "Trend diagnostics are skipped for this incomplete trajectory."
        )
        signals.append(
            Signal(
                title="Non-finite held-out test metric" if test else "Non-finite training metric",
                detail=detail,
                severity="warning" if test else "critical",
                evidence=(f"metric={name}", f"non_finite_count={anomaly.count}"),
                evidence_refs=(
                    EvidenceRef(
                        source="metric_history",
                        detail=location,
                        metric=name,
                        start_step=anomaly.first_step,
                        end_step=anomaly.last_step,
                    ),
                ),
            )
        )
    return signals


def _record_latest_metrics(
    result: AnalysisResult, metric_series: Mapping[str, MetricSeries]
) -> None:
    """Promote every detected final metric into the structured analysis result."""

    for name, series in sorted(metric_series.items()):
        output_name = name
        if series.split is None and (
            name in {"loss", "accuracy"}
            or f"validation_{name}" in metric_series
            or f"test_{name}" in metric_series
        ):
            output_name = f"train_{name}"
        if series.last is None:
            result.metrics.pop(output_name, None)
        else:
            result.metrics[output_name] = series.last


def _append_common_metric_summary(
    result: AnalysisResult,
    *,
    train_acc: MetricSeries | None,
    validation_acc: MetricSeries | None,
    test_acc: MetricSeries | None,
    train_loss: MetricSeries | None,
    validation_loss: MetricSeries | None,
    test_loss: MetricSeries | None,
) -> None:
    if train_acc and train_acc.last is not None and train_acc.delta is not None:
        result.summary.append(
            f"Training accuracy changed from {train_acc.first:.3f} to {train_acc.last:.3f}."
        )
    if validation_acc and validation_acc.last is not None:
        result.summary.append(f"Final validation accuracy: {validation_acc.last:.3f}.")
    if test_acc and test_acc.last is not None:
        result.summary.append(f"Held-out test accuracy: {test_acc.last:.3f}.")
    if train_loss and train_loss.last is not None and train_loss.delta is not None:
        result.summary.append(
            f"Training loss changed from {train_loss.first:.3f} to {train_loss.last:.3f}."
        )
    if validation_loss and validation_loss.last is not None:
        if validation_loss.delta is not None:
            result.summary.append(
                "Validation loss changed from "
                f"{validation_loss.first:.3f} to {validation_loss.last:.3f}."
            )
        else:
            result.summary.append(f"Final validation loss: {validation_loss.last:.3f}.")
    if test_loss and test_loss.last is not None:
        result.summary.append(f"Held-out test loss: {test_loss.last:.3f}.")


def _append_training_profile_summary(
    result: AnalysisResult,
    profile: TrainingProfile,
) -> None:
    if not (
        profile.parameters
        or profile.trainable_components
        or profile.frozen_components
        or profile.observations
    ):
        return
    if profile.strategy != "unknown":
        result.summary.append(
            "Training strategy appears to be " + profile.strategy.replace("_", " ") + "."
        )
    if profile.trainable_parameters is not None and profile.total_parameters is not None:
        fraction = profile.trainable_fraction or 0.0
        result.summary.append(
            "Trainable parameters: "
            f"{profile.trainable_parameters} / {profile.total_parameters} "
            f"({fraction:.2%})."
        )
    if profile.trainable_components:
        result.summary.append(
            f"Trainable components: {', '.join(profile.trainable_components)}."
        )
    if profile.frozen_components:
        result.summary.append(f"Frozen components: {', '.join(profile.frozen_components)}.")
    if profile.adapters:
        result.summary.append(f"PEFT adapters: {', '.join(profile.adapters)}.")
    if profile.active_adapters:
        result.summary.append(f"Active PEFT adapter(s): {', '.join(profile.active_adapters)}.")
    if profile.quantization is not None:
        result.summary.append(f"Quantization: {profile.quantization}.")

    learning_rates = []
    for key, label in (
        ("training.learning_rate", "base"),
        ("training.mm_projector_lr", "projector"),
        ("training.vision_tower_lr", "vision tower"),
    ):
        value = profile.parameters.get(key)
        if value is not None:
            learning_rates.append(f"{label}={value}")
    if learning_rates:
        result.summary.append("Learning rates: " + ", ".join(learning_rates) + ".")

    rank = profile.parameters.get("peft.r")
    alpha = profile.parameters.get("peft.lora_alpha")
    targets = profile.parameters.get("peft.target_modules")
    adapter_parts = []
    if rank is not None:
        adapter_parts.append(f"rank={rank}")
    if alpha is not None:
        adapter_parts.append(f"alpha={alpha}")
    if isinstance(targets, tuple) and targets:
        adapter_parts.append(f"targets={', '.join(targets)}")
    if adapter_parts:
        result.summary.append("PEFT adapter: " + ", ".join(adapter_parts) + ".")


def _first_present(namespace: dict[str, object], *names: str) -> Iterable[Any] | None:
    for name in names:
        value = namespace.get(name)
        if isinstance(value, Iterable) and not isinstance(
            value, str | bytes | Mapping | Iterator
        ):
            return value
    return None


def _first_artifact_framework(snapshot: NotebookSnapshot) -> str | None:
    if not snapshot.framework_artifacts:
        return None
    return snapshot.framework_artifacts[0].framework


def _first_artifact_model_name(snapshot: NotebookSnapshot) -> str | None:
    for artifact in snapshot.framework_artifacts:
        if artifact.model_name:
            return artifact.model_name
    return None


def _first_artifact_model_ref(snapshot: NotebookSnapshot) -> object | None:
    for artifact in snapshot.framework_artifacts:
        if artifact.model_ref is not None:
            return cast(object, artifact.model_ref)
    return None
