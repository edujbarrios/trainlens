"""Select one metric source without combining unrelated training runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trainlens.analysis_config import AnalysisConfig
from trainlens.analyzers.metrics import extract_metric_observations
from trainlens.introspection.selection import explicit_trainer
from trainlens.metric_names import is_held_out_metric_name
from trainlens.models.metric import MetricSeries
from trainlens.models.snapshot import FrameworkArtifact, NotebookSnapshot


@dataclass(frozen=True)
class MetricEvidence:
    series: dict[str, MetricSeries]
    trace_namespace: dict[str, Any]
    artifact: FrameworkArtifact | None = None
    notice: str | None = None


def collect_metric_evidence(
    snapshot: NotebookSnapshot,
    model_ref: object | None,
    config: AnalysisConfig | None,
) -> MetricEvidence:
    """Prefer explicit evidence, then a linked artifact, then notebook inference.

    Distinct framework artifacts may represent distinct runs even when they
    reference the same model. Never merge their metric histories.
    """
    artifacts: list[FrameworkArtifact] = []
    seen_sources: set[int] = set()
    for item in snapshot.framework_artifacts:
        if not (item.history or item.log_history or item.latest_metrics or item.normalized_metrics):
            continue
        source = snapshot.raw_namespace.get(item.variable_name)
        if source is not None:
            if id(source) in seen_sources:
                continue
            seen_sources.add(id(source))
        artifacts.append(item)
    trainer = explicit_trainer(snapshot, config)
    if trainer is not None:
        candidates = [
            item for item in artifacts
            if snapshot.raw_namespace.get(item.variable_name) is trainer
        ]
        if any(
            item.model_ref is not None
            and model_ref is not None
            and item.model_ref is not model_ref
            for item in candidates
        ):
            raise ValueError("selected trainer belongs to a different model")
    else:
        candidates = [
            item for item in artifacts
            if model_ref is not None and item.model_ref is model_ref
        ]
        if not candidates and not any(item.model_ref is not None for item in artifacts):
            candidates = artifacts

    if config is not None and config.metrics is not None:
        return MetricEvidence(
            extract_metric_observations({"metrics": config.metrics}),
            {},
            notice="Using explicitly supplied metrics instead of inferred notebook metrics.",
        )

    if candidates:
        if len(candidates) > 1 and config is not None and config.strict:
            names = ", ".join(item.variable_name for item in candidates)
            raise ValueError(
                "multiple metric sources detected; select AnalysisConfig(trainer=...) "
                f"or provide explicit metrics. Sources: {names}"
            )
        artifact = max(candidates, key=lambda item: item.confidence)
        # A latest scalar is a fallback, not a replacement for a captured history.
        prefix = "test_" if is_held_out_metric_name(artifact.variable_name) else ""
        series = dict(artifact.normalized_metrics)
        if not series:
            # Fallback for third-party or manually built framework artifacts.
            series = extract_metric_observations(
                {f"{prefix}metrics": artifact.latest_metrics or {}}
            )
            series.update(extract_metric_observations({f"{prefix}history": artifact.history}))
            series.update(
                extract_metric_observations({f"{prefix}log_history": artifact.log_history})
            )
        notice = None
        if len(artifacts) > 1:
            notice = (
                f"Selected metric source `{artifact.variable_name}`; "
                "other framework metric sources were not merged."
            )
        return MetricEvidence(
            series, {f"{prefix}log_history": artifact.log_history}, artifact, notice
        )

    if artifacts or trainer is not None:
        return MetricEvidence(
            {}, {},
            notice=(
                "No framework metric source could be linked to the selected model/trainer. "
                "Provide AnalysisConfig(metrics=...) to attribute notebook metrics explicitly."
            ),
        )

    return MetricEvidence(
        extract_metric_observations(snapshot.raw_namespace), dict(snapshot.raw_namespace)
    )
