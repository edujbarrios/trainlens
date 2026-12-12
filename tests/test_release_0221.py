"""Regression coverage for 0.22.1 correctness fixes."""

from dataclasses import replace
from pathlib import Path

import pytest

from trainlens import (
    TrainingRun,
    aggregate_runs,
    compare_run_groups,
    compare_runs,
    parameter_effects,
)
from trainlens.adaptive import diagnose_trend
from trainlens.cli import _parse_gate
from trainlens.metric_semantics import MetricRegistry, MetricSpec
from trainlens.models.metric import MetricSeries
from trainlens.run_metrics import final_metric_values
from trainlens.runs import load_run, save_run


def test_oscillation_is_not_stability() -> None:
    result = diagnose_trend(MetricSeries("loss", (0.5, 0.9, 0.1, 0.9, 0.5)))
    assert result is not None and result.state == "oscillating"


def test_controlled_pairs_require_matching_provenance_seed() -> None:
    left = TrainingRun(
        run_id="a", parameters={"lr": 0.1}, metrics=(MetricSeries("loss", (0.5,)),),
        metadata={"provenance.seed": 1},
    )
    right = replace(left, run_id="b", parameters={"lr": 0.2})
    assert len(parameter_effects((left, right), metric="loss")) == 1
    assert not parameter_effects(
        (left, replace(right, metadata={"provenance.seed": 2})), metric="loss"
    )
    assert not parameter_effects(
        (replace(left, metadata={}), replace(right, metadata={})), metric="loss"
    )
    assert not parameter_effects(
        (left, replace(right, metadata={"provenance.seed": 1, "dataset": "other"})),
        metric="loss",
    )


def test_zero_variability_does_not_imply_high_confidence() -> None:
    runs = tuple(
        TrainingRun(
            run_id=f"{lr}-{seed}", parameters={"lr": lr},
            metrics=(MetricSeries("loss", (loss,)),), metadata={"seed": seed},
        )
        for lr, loss in ((0.1, 0.5), (0.2, 0.4)) for seed in range(5)
    )
    groups = aggregate_runs(runs, by=("lr",))
    assert compare_run_groups(*groups, metric="loss").confidence == "low"


def test_atomic_save_preserves_previous_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.json"
    previous = TrainingRun(run_id="previous")
    save_run(previous, path)

    def fail(*args: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("trainlens.runs.os.replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        save_run(TrainingRun(run_id="new"), path)
    assert load_run(path) == previous
    assert list(tmp_path.iterdir()) == [path]


def test_split_aliases_compare_and_collisions_fail() -> None:
    baseline = TrainingRun(metrics=(MetricSeries("val_loss", (0.5,)),))
    candidate = TrainingRun(metrics=(MetricSeries("eval_loss", (0.4,)),))
    assert compare_runs(baseline, candidate).metrics[0].name == "validation_loss"
    assert final_metric_values(baseline) == {"validation_loss": 0.5}
    with pytest.raises(ValueError, match="multiple metric"):
        final_metric_values(TrainingRun(metrics=baseline.metrics + candidate.metrics))
    with pytest.raises(ValueError, match="conflicts"):
        final_metric_values(TrainingRun(metrics=(MetricSeries("test_loss", (0.5,), "train"),)))


def test_gate_rejects_overflow() -> None:
    with pytest.raises(ValueError, match="finite"):
        _parse_gate("loss<=1e999")


def test_failed_registry_replacement_preserves_old_spec() -> None:
    registry = MetricRegistry()
    registry.register(MetricSpec("alpha", "higher", aliases=("a",)))
    registry.register(MetricSpec("beta", "lower", aliases=("b",)))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(MetricSpec("alpha", "lower", aliases=("b",)), replace=True)
    spec = registry.resolve("a")
    assert spec is not None and spec.direction == "higher"
