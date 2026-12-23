"""Compare TrainLens training runs."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import TypeAlias

from trainlens.metric_names import is_held_out_metric_name
from trainlens.metric_semantics import metric_direction, metric_material_thresholds
from trainlens.models.analysis import AnalysisResult
from trainlens.models.comparison import (
    ChangeMagnitude,
    ComparisonDirection,
    MetricComparison,
    ParameterChange,
    RunComparison,
    TrajectoryComparison,
)
from trainlens.models.metric import MetricSeries
from trainlens.models.run import TrainingRun
from trainlens.run_metrics import final_metric_values, metric_series_by_name

RunLike: TypeAlias = AnalysisResult | TrainingRun | Mapping[str, float]

_MATERIAL_RELATIVE_DELTA = 0.05
_MATERIAL_ABSOLUTE_DELTA = 0.01


def compare_runs(
    baseline: RunLike,
    experiment: RunLike,
    *,
    baseline_name: str | None = None,
    experiment_name: str | None = None,
) -> RunComparison:
    """Compare two runs across final metrics, configuration, and trajectories."""

    baseline_metrics = _metrics_from_run(baseline)
    experiment_metrics = _metrics_from_run(experiment)
    metric_names = tuple(sorted(set(baseline_metrics) | set(experiment_metrics)))
    comparisons = tuple(
        _compare_metric(name, baseline_metrics.get(name), experiment_metrics.get(name))
        for name in metric_names
    )
    improvements = tuple(item for item in comparisons if item.direction == "improved")
    regressions = tuple(item for item in comparisons if item.direction == "regressed")
    unchanged = tuple(item for item in comparisons if item.direction == "unchanged")
    parameter_changes = _parameter_changes(baseline, experiment)
    trajectories = _trajectory_comparisons(baseline, experiment)
    return RunComparison(
        baseline_name=baseline_name or _run_name(baseline, fallback="baseline"),
        experiment_name=experiment_name or _run_name(experiment, fallback="experiment"),
        metrics=comparisons,
        summary=_summary(improvements, regressions, comparisons),
        improvements=improvements,
        regressions=regressions,
        unchanged=unchanged,
        parameter_changes=parameter_changes,
        trajectories=trajectories,
        notes=(*_notes(comparisons), *_non_finite_notes(baseline, experiment)),
    )


def render_run_comparison(comparison: RunComparison) -> str:
    """Render a run comparison as Markdown."""

    lines = [
        "## TrainLens Run Comparison",
        "",
        f"**Baseline:** {comparison.baseline_name}",
        f"**Experiment:** {comparison.experiment_name}",
    ]
    if comparison.summary:
        lines.extend(["", "### Summary"])
        lines.extend(f"- {item}" for item in comparison.summary)
    if comparison.parameter_changes:
        lines.extend(
            [
                "",
                "### Configuration changes",
                "| Parameter | Baseline | Experiment |",
                "| --- | --- | --- |",
            ]
        )
        for parameter_change in comparison.parameter_changes:
            lines.append(
                "| "
                f"{_escape_table_cell(parameter_change.name)} | "
                f"{_escape_table_cell(str(parameter_change.baseline))} | "
                f"{_escape_table_cell(str(parameter_change.experiment))} |"
            )
    if comparison.metrics:
        lines.extend(
            [
                "",
                "### Metric changes",
                "| Metric | Baseline | Experiment | Delta | Relative | Direction | Magnitude |",
                "| --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for metric_change in comparison.metrics:
            lines.append(
                "| "
                f"{_escape_table_cell(metric_change.name)} | "
                f"{_format_optional_float(metric_change.baseline)} | "
                f"{_format_optional_float(metric_change.experiment)} | "
                f"{_format_optional_float(metric_change.delta, signed=True)} | "
                f"{_format_percent(metric_change.relative_delta)} | "
                f"{metric_change.direction} | {metric_change.magnitude} |"
            )
    if comparison.trajectories:
        lines.extend(
            [
                "",
                "### Training trajectories",
                "| Metric | Baseline best | Experiment best | Baseline obs. | Experiment obs. |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for trajectory in comparison.trajectories:
            lines.append(
                f"| {_escape_table_cell(trajectory.name)} | "
                f"{_format_optional_float(trajectory.baseline_best)} | "
                f"{_format_optional_float(trajectory.experiment_best)} | "
                f"{trajectory.baseline_observations} | {trajectory.experiment_observations} |"
            )
    if comparison.notes:
        lines.extend(["", "### Notes"])
        lines.extend(f"- {item}" for item in comparison.notes)
    return "\n".join(lines).strip() + "\n"


def _compare_metric(
    name: str,
    baseline: float | None,
    experiment: float | None,
) -> MetricComparison:
    if baseline is None:
        return MetricComparison(name, None, experiment, None, None, "new", "material")
    if experiment is None:
        return MetricComparison(name, baseline, None, None, None, "removed", "material")
    delta = experiment - baseline
    relative_delta = _relative_delta(baseline, delta)
    magnitude = _magnitude(name, delta, relative_delta)
    direction = _direction(name, delta, magnitude)
    return MetricComparison(
        name=name,
        baseline=baseline,
        experiment=experiment,
        delta=delta,
        relative_delta=relative_delta,
        direction=direction,
        magnitude=magnitude,
    )


def _parameter_changes(
    baseline: RunLike,
    experiment: RunLike,
) -> tuple[ParameterChange, ...]:
    if not isinstance(baseline, TrainingRun) or not isinstance(experiment, TrainingRun):
        return ()
    names = sorted(set(baseline.parameters) | set(experiment.parameters))
    return tuple(
        ParameterChange(name, baseline.parameters.get(name), experiment.parameters.get(name))
        for name in names
        if baseline.parameters.get(name) != experiment.parameters.get(name)
    )


def _trajectory_comparisons(
    baseline: RunLike,
    experiment: RunLike,
) -> tuple[TrajectoryComparison, ...]:
    if not isinstance(baseline, TrainingRun) or not isinstance(experiment, TrainingRun):
        return ()
    baseline_series = metric_series_by_name(baseline)
    experiment_series = metric_series_by_name(experiment)
    common = sorted(set(baseline_series) & set(experiment_series))
    return tuple(
        TrajectoryComparison(
            name=name,
            baseline_best=_best_value(name, baseline_series[name]),
            experiment_best=_best_value(name, experiment_series[name]),
            baseline_observations=len(baseline_series[name].values),
            experiment_observations=len(experiment_series[name].values),
        )
        for name in common
        if not is_held_out_metric_name(name)
        and baseline_series[name].non_finite is None
        and experiment_series[name].non_finite is None
        and (len(baseline_series[name].values) > 1 or len(experiment_series[name].values) > 1)
    )


def _non_finite_notes(baseline: RunLike, experiment: RunLike) -> tuple[str, ...]:
    notes: list[str] = []
    for label, run in (("Baseline", baseline), ("Experiment", experiment)):
        if isinstance(run, TrainingRun):
            series_by_name = metric_series_by_name(run)
        elif isinstance(run, AnalysisResult):
            series_by_name = run.metric_series
        else:
            continue
        for name, series in sorted(series_by_name.items()):
            anomaly = series.non_finite
            if anomaly is None:
                continue
            status = "final metric unavailable" if anomaly.final_invalid else "final metric finite"
            notes.append(
                f"{label} {name}: {anomaly.count} non-finite observation(s); "
                f"{status}. Best-trajectory summary omitted."
            )
    return tuple(notes)


def _best_value(name: str, series: MetricSeries) -> float | None:
    values = tuple(value for value in series.values if isfinite(value))
    if not values:
        return None
    direction = metric_direction(name)
    if direction == "lower":
        return min(values)
    if direction == "higher":
        return max(values)
    return series.last


def _direction(name: str, delta: float, magnitude: ChangeMagnitude) -> ComparisonDirection:
    if magnitude == "none":
        return "unchanged"
    preferred = metric_direction(name)
    if preferred == "lower":
        return "improved" if delta < 0 else "regressed"
    if preferred == "higher":
        return "improved" if delta > 0 else "regressed"
    return "unknown"


def _magnitude(name: str, delta: float, relative_delta: float | None) -> ChangeMagnitude:
    if abs(delta) < 1e-12:
        return "none"
    custom_relative, custom_absolute = metric_material_thresholds(name)
    relative_threshold = _MATERIAL_RELATIVE_DELTA if custom_relative is None else custom_relative
    absolute_threshold = _MATERIAL_ABSOLUTE_DELTA if custom_absolute is None else custom_absolute
    if relative_delta is not None and abs(relative_delta) >= relative_threshold:
        return "material"
    if abs(delta) >= absolute_threshold:
        return "material"
    return "small"


def _relative_delta(baseline: float, delta: float) -> float | None:
    return None if abs(baseline) < 1e-12 else delta / abs(baseline)


def _summary(
    improvements: tuple[MetricComparison, ...],
    regressions: tuple[MetricComparison, ...],
    comparisons: tuple[MetricComparison, ...],
) -> tuple[str, ...]:
    lines: list[str] = []
    material_improvements = [item for item in improvements if item.magnitude == "material"]
    material_regressions = [item for item in regressions if item.magnitude == "material"]
    material_unknown = [
        item for item in comparisons if item.direction == "unknown" and item.magnitude == "material"
    ]
    if material_improvements:
        lines.append(
            "Material improvement detected in "
            + ", ".join(item.name for item in material_improvements)
            + "."
        )
    if material_regressions:
        lines.append(
            "Material regression detected in "
            + ", ".join(item.name for item in material_regressions)
            + "."
        )
    if material_unknown:
        lines.append(
            "Material change detected in "
            + ", ".join(item.name for item in material_unknown)
            + ", but optimization direction is unknown."
        )
    new_metrics = [item.name for item in comparisons if item.direction == "new"]
    removed_metrics = [item.name for item in comparisons if item.direction == "removed"]
    if new_metrics:
        lines.append(f"New experiment-only metric(s): {', '.join(new_metrics)}.")
    if removed_metrics:
        lines.append(f"Metric(s) missing from experiment: {', '.join(removed_metrics)}.")
    if not lines and comparisons:
        lines.append("No material metric movement detected.")
    if not comparisons:
        lines.append("No comparable metrics were found.")
    return tuple(lines)


def _notes(comparisons: tuple[MetricComparison, ...]) -> tuple[str, ...]:
    notes: list[str] = []
    unknown = [item.name for item in comparisons if item.direction == "unknown"]
    if unknown:
        notes.append(
            "Some metric directions are unknown because TrainLens does not know whether "
            f"higher or lower is better for: {', '.join(unknown)}."
        )
    if any(is_held_out_metric_name(item.name) for item in comparisons):
        notes.append(
            "Held-out test metrics are final evaluation evidence only; "
            "do not use them to select checkpoints or tune experiments."
        )
    return tuple(notes)


def _metrics_from_run(run: RunLike) -> dict[str, float]:
    if isinstance(run, AnalysisResult):
        return _finite_metrics(run.metrics)
    if isinstance(run, TrainingRun):
        return final_metric_values(run)
    return _finite_metrics(run)


def _finite_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    finite: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if isfinite(numeric_value):
            finite[str(key)] = numeric_value
    return finite


def _run_name(run: RunLike, *, fallback: str) -> str:
    if isinstance(run, AnalysisResult):
        return run.model_name or fallback
    if isinstance(run, TrainingRun):
        return run.model_name or run.run_id or fallback
    return fallback


def _format_optional_float(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return ""
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:.4g}"


def _format_percent(value: float | None) -> str:
    return "" if value is None else f"{value:+.1%}"


def _escape_table_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", r"\|").replace("\n", " ").replace("\r", " ")
