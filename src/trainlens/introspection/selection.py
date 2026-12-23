"""Helpers for selecting framework artifacts that belong to a chosen model."""

from __future__ import annotations

from typing import cast

from trainlens.analysis_config import AnalysisConfig
from trainlens.models.snapshot import FrameworkArtifact, NotebookSnapshot


def framework_source_for_model(
    snapshot: NotebookSnapshot,
    framework: str,
    model_ref: object | None,
) -> object | None:
    """Return a framework source associated with ``model_ref`` when possible.

    When no model has been selected, the first matching framework source remains a
    sensible fallback. Once a concrete model is selected, however, returning an
    unrelated trainer can mix configuration from different experiments, so only an
    artifact that points at the same model object is accepted.
    """

    fallback: object | None = None
    for artifact in snapshot.framework_artifacts:
        if artifact.framework != framework:
            continue
        source = snapshot.raw_namespace.get(artifact.variable_name)
        if source is None:
            continue
        source = cast(object, source)
        if model_ref is None:
            if fallback is None:
                fallback = source
            continue
        if artifact.model_ref is model_ref:
            return source
    return fallback


def explicit_trainer(
    snapshot: NotebookSnapshot, config: AnalysisConfig | None
) -> object | None:
    """Resolve the trainer selector without falling back to an unrelated trainer."""
    if config is None or config.trainer is None:
        return None
    if isinstance(config.trainer, str):
        if config.trainer not in snapshot.raw_namespace:
            raise ValueError(
                f"trainer variable {config.trainer!r} was not found in the notebook snapshot"
            )
        return cast(object, snapshot.raw_namespace[config.trainer])
    return config.trainer


def trainer_for_model(
    snapshot: NotebookSnapshot,
    model_ref: object | None,
    config: AnalysisConfig | None,
    metric_artifact: FrameworkArtifact | None = None,
) -> object | None:
    trainer = explicit_trainer(snapshot, config)
    if trainer is not None:
        return trainer
    if metric_artifact is not None and metric_artifact.framework == "huggingface":
        return cast(object | None, snapshot.raw_namespace.get(metric_artifact.variable_name))
    return framework_source_for_model(snapshot, "huggingface", model_ref)
