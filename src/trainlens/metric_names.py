"""Shared held-out metric naming and selection safeguards."""

from __future__ import annotations

import re

TEST_SPLIT_ALIASES = ("held_out", "heldout", "holdout", "testing", "test")
_OTHER_SPLIT_ALIASES = ("training", "train", "validation", "valid", "val", "eval")
_SPLIT_ALIASES = (*TEST_SPLIT_ALIASES, *_OTHER_SPLIT_ALIASES)


def held_out_metric_base(name: str) -> str | None:
    """Return a normalized base for explicit test aliases, or None otherwise.

    Prefix and suffix forms such as test_loss, loss/test and held-out/f1 are
    reserved for held-out evidence. A stacked qualifier such as eval_test_loss
    is also treated as held-out rather than allowed to become validation data.
    """
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    held_out = False
    while base:
        prefix = next(
            (alias for alias in _SPLIT_ALIASES
             if base == alias or base.startswith(f"{alias}_")),
            None,
        )
        if prefix is None:
            break
        held_out = held_out or prefix in TEST_SPLIT_ALIASES
        base = base[len(prefix):].lstrip("_")
    while base:
        suffix = next(
            (alias for alias in _SPLIT_ALIASES
             if base == alias or base.endswith(f"_{alias}")),
            None,
        )
        if suffix is None:
            break
        held_out = held_out or suffix in TEST_SPLIT_ALIASES
        base = base[:-len(suffix)].rstrip("_")
    return base if held_out else None


def is_held_out_metric_name(name: str) -> bool:
    return held_out_metric_base(name) is not None


def require_tuning_metric(name: str) -> None:
    """Prevent held-out metrics from becoming optimization targets or gates."""
    if is_held_out_metric_name(name):
        raise ValueError(
            f"held-out test metric {name!r} cannot guide experiment selection or tuning; "
            "use training/validation evidence instead"
        )
