"""Metric normalization from common training-history shapes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite, isnan
from typing import Any, Literal

from trainlens.metric_names import held_out_metric_base, is_held_out_metric_name
from trainlens.metric_semantics import metric_direction
from trainlens.models.metric import MetricSeries, NonFiniteSummary

MetricSplit = Literal["train", "validation", "test"]

_TRAIN_PREFIXES = ("train_", "training_")
_VALIDATION_PREFIXES = ("val_", "valid_", "validation_", "eval_")
_TEST_PREFIXES = ("test_", "testing_", "holdout_")
_MAX_ARRAY_LIKE_POINTS = 100_000
_MISSING = object()
_ALIASES = {
    "loss/train": "train_loss",
    "loss/eval": "validation_loss",
    "loss/val": "validation_loss",
    "loss/validation": "validation_loss",
    "loss/test": "test_loss",
    "eval/loss": "validation_loss",
    "validation/loss": "validation_loss",
    "test/loss": "test_loss",
    "holdout/loss": "test_loss",
    "train/loss": "train_loss",
    "eval_loss": "validation_loss",
    "train_loss": "train_loss",
    "train_losses": "train_loss",
    "training_losses": "train_loss",
    "val_loss": "validation_loss",
    "val_losses": "validation_loss",
    "valid_loss": "validation_loss",
    "valid_losses": "validation_loss",
    "validation_losses": "validation_loss",
    "test_losses": "test_loss",
    "testing_loss": "test_loss",
    "testing_losses": "test_loss",
    "holdout_loss": "test_loss",
    "holdout_losses": "test_loss",
    "perplexity": "perplexity",
    "eval_perplexity": "validation_perplexity",
    "validation_perplexity": "validation_perplexity",
    "test_perplexity": "test_perplexity",
    "clip_loss": "contrastive_loss",
    "image_text_loss": "contrastive_loss",
    "itc_loss": "contrastive_loss",
    "retrieval_recall": "retrieval_recall",
    "recall@1": "recall_at_1",
    "eval_recall@1": "validation_recall_at_1",
    "test_recall@1": "test_recall_at_1",
    "fad": "frechet_audio_distance",
    "frechet_audio_distance": "frechet_audio_distance",
    "eval_fad": "validation_frechet_audio_distance",
    "eval_frechet_audio_distance": "validation_frechet_audio_distance",
    "test_fad": "test_frechet_audio_distance",
    "test_frechet_audio_distance": "test_frechet_audio_distance",
    "clap_score": "clap_score",
    "eval_clap_score": "validation_clap_score",
    "test_clap_score": "test_clap_score",
    "stft_loss": "stft_loss",
    "eval_stft_loss": "validation_stft_loss",
    "test_stft_loss": "test_stft_loss",
    "mel_loss": "mel_loss",
    "eval_mel_loss": "validation_mel_loss",
    "test_mel_loss": "test_mel_loss",
    "spectral_convergence": "spectral_convergence",
    "eval_spectral_convergence": "validation_spectral_convergence",
    "test_spectral_convergence": "test_spectral_convergence",
}


def extract_metric_series(namespace: Mapping[str, Any]) -> dict[str, MetricSeries]:
    """Extract finite metric histories; keep non-finite provenance on returned series."""

    return {
        name: series for name, series in extract_metric_observations(namespace).items()
        if series.values
    }


def extract_metric_observations(namespace: Mapping[str, Any]) -> dict[str, MetricSeries]:
    """Normalize histories, including metrics consisting entirely of non-finite values."""

    candidates: dict[str, MetricSeries] = {}
    containers: dict[str, dict[str, MetricSeries]] = {}
    priority = (
        "history", "training_history", "metrics", "train_metrics",
        "validation_metrics", "val_metrics", "eval_metrics", "test_metrics",
        "testing_metrics", "holdout_metrics", "pytorch_metrics",
        "callback_metrics", "logged_metrics",
    )
    for name, value in namespace.items():
        history_like = _looks_like_history_name(name)
        if not (history_like or _looks_like_scalar_metric_name(name)):
            # Do not materialize unrelated arrays or dataset records.
            continue
        if history_like:
            mapped = _series_from_mapping(value, default_split=_container_split(name))
            if name in priority:
                containers[name] = mapped
            if mapped:
                candidates.update(mapped)
                continue
        candidates.update(_series_from_named_value(name, value))
    # Preserve established explicit-container precedence without re-reading them.
    for key in priority:
        candidates.update(containers.get(key, {}))
    return candidates


def metric_splits(
    series: Mapping[str, MetricSeries], base_name: str
) -> dict[MetricSplit, MetricSeries]:
    """Return train/validation/test series for one normalized metric family.

    Unprefixed histories such as Keras ``accuracy`` or Hugging Face ``loss`` are
    treated as training observations when a split-aware view is requested.
    """

    normalized = _base_metric_name(base_name)
    found: dict[MetricSplit, MetricSeries] = {}
    train = series.get(f"train_{normalized}") or series.get(normalized)
    validation = series.get(f"validation_{normalized}") or series.get(f"val_{normalized}")
    test = series.get(f"test_{normalized}")
    if train is not None:
        found["train"] = train
    if validation is not None:
        found["validation"] = validation
    if test is not None:
        found["test"] = test
    return found


def paired_metric(
    series: Mapping[str, MetricSeries], base_name: str
) -> tuple[MetricSeries | None, MetricSeries | None]:
    """Backward-compatible train/validation lookup for one metric family."""

    splits = metric_splits(series, base_name)
    return splits.get("train"), splits.get("validation")


def _looks_like_history_name(name: str) -> bool:
    lower = name.lower()
    return (
        is_held_out_metric_name(name)
        or "history" in lower
        or "log" in lower
        or "trace" in lower
        or lower
        in {
            "metrics",
            "losses",
            "accuracies",
            "callback_metrics",
            "logged_metrics",
            "test_metrics",
        }
        or lower.endswith("_metrics")
        or lower.endswith(("_loss", "_losses", "_accuracy", "_accuracies"))
    )


def _container_split(name: str) -> MetricSplit | None:
    if is_held_out_metric_name(name):
        return "test"
    normalized = name.lower().replace("-", "_").replace("/", "_")
    if normalized.startswith(_TRAIN_PREFIXES) or normalized == "training_history":
        return "train"
    if normalized.startswith(_VALIDATION_PREFIXES):
        return "validation"
    if normalized.startswith(_TEST_PREFIXES):
        return "test"
    return None


def _series_from_named_value(name: str, value: Any) -> dict[str, MetricSeries]:
    if _looks_like_log_history(value):
        return _series_from_log_history(value, default_split=_container_split(name))
    normalized, split = _normalize_name(name)
    values = _history_values(value)
    if values is None:
        if not _looks_like_scalar_metric_name(name):
            return {}
        values = (value,)
    elif not (_looks_like_scalar_metric_name(name) or _looks_like_history_name(name)):
        # Arbitrary numeric notebook variables (features, targets, etc.) are not
        # reliable metric evidence. Custom names belong in an explicit mapping.
        return {}
    accumulator = _MetricAccumulator()
    for raw_value in values:
        accumulator.add(raw_value)
    series = accumulator.finish(normalized, split)
    return {normalized: series} if series is not None else {}


def _looks_like_scalar_metric_name(name: str) -> bool:
    lower = name.lower().replace(" ", "_")
    normalized = lower.replace("/", "_").replace("-", "_")
    base = _base_metric_name(normalized)
    has_split_prefix = normalized.startswith(
        (*_TRAIN_PREFIXES, *_VALIDATION_PREFIXES, *_TEST_PREFIXES)
    )
    return lower in _ALIASES or has_split_prefix or metric_direction(base) is not None


def _series_from_mapping(
    value: Any, *, default_split: str | None = None
) -> dict[str, MetricSeries]:
    for attribute in ("history", "metrics", "log_history"):
        nested = _safe_getattr(value, attribute, _MISSING)
        if nested is not _MISSING:
            value = nested
            break
    if _looks_like_log_history(value):
        return _series_from_log_history(value, default_split=default_split)
    if not isinstance(value, Mapping):
        return {}
    found: dict[str, MetricSeries] = {}
    for key, raw_values in value.items():
        normalized, split = normalize_container_metric(str(key), default_split=default_split)
        if isinstance(raw_values, MetricSeries):
            normalized, split = normalize_container_metric(
                str(key),
                default_split=(
                    "test" if raw_values.split == "test" else default_split or raw_values.split
                ),
            )
            if raw_values.non_finite is not None:
                found[normalized] = replace(raw_values, name=normalized, split=split)
            else:
                accumulator = _MetricAccumulator(with_steps=bool(raw_values.steps))
                for index, raw_value in enumerate(raw_values.values):
                    step = raw_values.steps[index] if raw_values.steps else None
                    accumulator.add(raw_value, step=step, recorded_step=step)
                series = accumulator.finish(normalized, split)
                if series is not None:
                    found[normalized] = series
            continue
        history_values = _history_values(raw_values)
        accumulator = _MetricAccumulator()
        for raw_value in (raw_values,) if history_values is None else history_values:
            accumulator.add(raw_value)
        series = accumulator.finish(normalized, split)
        if series is not None:
            found[normalized] = series
    return found


def _history_values(value: Any) -> tuple[Any, ...] | None:
    """Return a bounded 1-D history without consuming arbitrary iterables."""

    if isinstance(value, str | bytes | bytearray | Mapping):
        return None
    if isinstance(value, Sequence):
        try:
            return tuple(value)
        except (IndexError, RuntimeError, TypeError, ValueError):
            return None

    shape = _safe_getattr(value, "shape", _MISSING)
    if shape is _MISSING or shape is None:
        return None
    try:
        dimensions = tuple(shape)
    except (RuntimeError, TypeError, ValueError):
        return None
    if len(dimensions) != 1:
        return None
    try:
        length = len(value)
    except (RuntimeError, TypeError, ValueError):
        return None
    if length > _MAX_ARRAY_LIKE_POINTS:
        return None
    try:
        return tuple(value)
    except (IndexError, RuntimeError, TypeError, ValueError):
        return None


def _looks_like_log_history(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, str | bytes)
        and all(isinstance(item, Mapping | str) for item in value)
        and any(isinstance(item, Mapping) for item in value)
    )


def _series_from_log_history(
    value: Sequence[Any], *, default_split: str | None = None
) -> dict[str, MetricSeries]:
    grouped: dict[str, _MetricAccumulator] = {}
    for index, entry in enumerate(value, start=1):
        if not isinstance(entry, Mapping):
            continue
        recorded_step = _observation_step(entry, None)
        step = (
            index
            if recorded_step is None and not any(
                name in entry for name in ("step", "global_step", "epoch")
            )
            else recorded_step
        )
        for key, raw_value in entry.items():
            if key in {"step", "global_step", "epoch", "event", "name", "message", "msg"}:
                continue
            normalized, _split = normalize_container_metric(
                str(key), default_split=default_split
            )
            accumulator = grouped.get(normalized)
            if accumulator is None:
                accumulator = _MetricAccumulator(with_steps=True)
                grouped[normalized] = accumulator
            accumulator.add(raw_value, step=step, recorded_step=recorded_step)
    return {
        name: series
        for name, accumulator in grouped.items()
        if (series := accumulator.finish(name, _split_from_name(name))) is not None
    }


def _observation_step(
    entry: Mapping[Any, Any], default: int | None
) -> int | float | None:
    saw_step_metadata = False
    for name in ("step", "global_step"):
        if name not in entry:
            continue
        saw_step_metadata = True
        step = _coerce_integer_step(entry[name])
        if step is not None:
            return step
    if "epoch" in entry:
        saw_step_metadata = True
        epoch = _coerce_float(entry["epoch"])
        if epoch is not None:
            return epoch
    return None if saw_step_metadata else default


def _coerce_integer_step(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    item = _safe_getattr(value, "item", _MISSING)
    if item is not _MISSING:
        try:
            value = item()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, int):
            return value if isfinite(value) else None
        if isinstance(value, float):
            return int(value) if isfinite(value) and value.is_integer() else None
        converted = int(value)
        if not isinstance(value, str | bytes | bytearray) and converted != value:
            return None
        return converted if isfinite(converted) else None
    except (OverflowError, RuntimeError, TypeError, ValueError):
        return None


def _split_from_name(name: str) -> str | None:
    if name.startswith("train_"):
        return "train"
    if name.startswith("validation_"):
        return "validation"
    if name == "test" or name.startswith("test_"):
        return "test"
    return None


@dataclass
class _MetricAccumulator:
    """One bounded anomaly summary alongside the existing finite observations."""

    with_steps: bool = False
    values: list[float] = field(default_factory=list)
    steps: list[int | float | None] = field(default_factory=list)
    observations: int = 0
    nan_count: int = 0
    positive_count: int = 0
    negative_count: int = 0
    first_position: int = 0
    last_position: int = 0
    first_step: int | float | None = None
    last_step: int | float | None = None

    def add(
        self, value: Any, *, step: int | float | None = None,
        recorded_step: int | float | None = None,
    ) -> None:
        numeric = _numeric_float(value)
        if numeric is None:
            return
        self.observations += 1
        if isfinite(numeric):
            self.values.append(numeric)
            if self.with_steps:
                self.steps.append(step)
            return
        if not self.first_position:
            self.first_position = self.observations
            self.first_step = recorded_step
        self.last_position = self.observations
        self.last_step = recorded_step
        if isnan(numeric):
            self.nan_count += 1
        elif numeric > 0:
            self.positive_count += 1
        else:
            self.negative_count += 1

    def finish(self, name: str, split: str | None) -> MetricSeries | None:
        if not self.observations:
            return None
        anomaly = None
        if self.first_position:
            anomaly = NonFiniteSummary(
                self.nan_count, self.positive_count, self.negative_count,
                self.first_position, self.last_position, self.first_step, self.last_step,
                final_invalid=self.last_position == self.observations,
            )
        return MetricSeries(name, tuple(self.values), split, tuple(self.steps), anomaly)


def _numeric_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    item = _safe_getattr(value, "item", _MISSING)
    if item is not _MISSING:
        try:
            value = item()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (OverflowError, TypeError, ValueError):
        return None


def _coerce_float(value: Any) -> float | None:
    numeric = _numeric_float(value)
    return numeric if numeric is not None and isfinite(numeric) else None


def _safe_getattr(value: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(value, name, default)
    except Exception:
        return default


def _base_metric_name(name: str) -> str:
    normalized = name.lower().replace(" ", "_").replace("/", "_").replace("-", "_")
    for prefix in (*_TRAIN_PREFIXES, *_VALIDATION_PREFIXES, *_TEST_PREFIXES):
        if normalized.startswith(prefix):
            return normalized.removeprefix(prefix)
    return normalized


def _normalize_name(name: str) -> tuple[str, str | None]:
    lower = name.lower().replace(" ", "_")
    if lower in _ALIASES:
        aliased = _ALIASES[lower]
        return aliased, _split_from_name(aliased)
    test_base = held_out_metric_base(name)
    if test_base is not None:
        canonical = f"test_{test_base}" if test_base else "test"
        return _ALIASES.get(canonical, canonical), "test"
    lower = lower.replace("/", "_").replace("-", "_")
    for prefix in _TRAIN_PREFIXES:
        if lower.startswith(prefix):
            return f"train_{lower.removeprefix(prefix)}", "train"
    for prefix in _VALIDATION_PREFIXES:
        if lower.startswith(prefix):
            return f"validation_{lower.removeprefix(prefix)}", "validation"
    for prefix in _TEST_PREFIXES:
        if lower.startswith(prefix):
            return f"test_{lower.removeprefix(prefix)}", "test"
    return lower, None


def normalize_container_metric(
    name: str, *, default_split: str | None = None
) -> tuple[str, str | None]:
    """Preserve split provenance, with held-out evidence taking precedence.

    A test evaluation may use framework keys like eval_loss. The test
    container is authoritative in that case; other containers must never
    downgrade a clearly test-qualified metric to train or validation.
    """
    normalized, split = _normalize_name(name)
    if default_split == "test" and split != "test":
        canonical = f"test_{_base_metric_name(normalized)}"
        return _ALIASES.get(canonical, canonical), "test"
    if split is None and default_split is not None:
        canonical = f"{default_split}_{normalized}"
        return _ALIASES.get(canonical, canonical), default_split
    return normalized, split
