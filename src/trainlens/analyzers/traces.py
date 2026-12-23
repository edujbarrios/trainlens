"""Execution trace extraction from common notebook training artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

from trainlens.analyzers.metrics import _coerce_integer_step, normalize_container_metric
from trainlens.metric_names import is_held_out_metric_name
from trainlens.models.trace import TraceEvent

_TRACE_NAMES = {
    "trace",
    "traces",
    "execution_trace",
    "execution_traces",
    "training_trace",
    "training_traces",
    "epoch_logs",
    "log_history",
    "logs",
    "train_logs",
    "validation_logs",
    "val_logs",
}
_META_KEYS = {"step", "global_step", "epoch", "event", "name", "message", "msg"}


def extract_trace_events(namespace: Mapping[str, Any], max_events: int = 8) -> list[TraceEvent]:
    """Return recent execution events from notebook variables and trainer state."""

    if isinstance(max_events, bool) or not isinstance(max_events, int):
        raise TypeError("max_events must be an integer")
    if max_events < 0:
        raise ValueError("max_events cannot be negative")
    if max_events == 0:
        return []
    sources = [
        (value, is_held_out_metric_name(name))
        for name, value in namespace.items()
        if _looks_like_trace_name(name)
    ]
    trainer_state = namespace.get("trainer_state")
    if trainer_state is not None:
        sources.append((_safe_getattr(trainer_state, "log_history"), False))
    trainer = namespace.get("trainer")
    if trainer is not None:
        state = _safe_getattr(trainer, "state")
        sources.append((_safe_getattr(state, "log_history"), False))

    events: list[TraceEvent] = []
    for value, held_out in reversed(sources):
        events.extend(_recent_events(value, max_events - len(events), held_out=held_out))
        if len(events) == max_events:
            break
    return list(reversed(events))


def _safe_getattr(value: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(value, name, default)
    except Exception:
        return default


def _recent_events(value: Any, limit: int, *, held_out: bool = False) -> list[TraceEvent]:
    """Collect at most limit events, newest first, without converting older records."""
    value = _safe_getattr(value, "log_history", value)
    if isinstance(value, Mapping):
        return [_event_from_mapping(value, held_out=held_out)]
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        events: list[TraceEvent] = []
        for item in reversed(value):
            if isinstance(item, Mapping):
                events.append(_event_from_mapping(item, held_out=held_out))
            elif isinstance(item, str):
                events.append(TraceEvent(message=item))
            if len(events) == limit:
                break
        return events
    return []


def _event_from_mapping(entry: Mapping[Any, Any], *, held_out: bool = False) -> TraceEvent:
    metrics: dict[str, float] = {}
    for key, value in entry.items():
        if str(key) in _META_KEYS:
            continue
        numeric_value = _coerce_float(value)
        if numeric_value is not None:
            metric_name = str(key)
            if held_out or is_held_out_metric_name(metric_name):
                metric_name, _ = normalize_container_metric(
                    metric_name, default_split="test" if held_out else None
                )
            metrics[metric_name] = numeric_value
    return TraceEvent(
        step=_coerce_integer_step(_first_present(entry, "step", "global_step")),
        epoch=_coerce_float(entry.get("epoch")),
        name=_coerce_str(_first_present(entry, "event", "name")),
        message=_coerce_str(_first_present(entry, "message", "msg")),
        metrics=metrics,
    )


def _first_present(entry: Mapping[Any, Any], *names: str) -> Any:
    for name in names:
        if name in entry:
            return entry[name]
    return None


def _looks_like_trace_name(name: str) -> bool:
    lower = name.lower()
    return (
        lower in _TRACE_NAMES
        or "trace" in lower
        or lower.endswith("_logs")
        or (is_held_out_metric_name(name) and lower.endswith("log_history"))
    )


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return numeric if isfinite(numeric) else None


def _coerce_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)
