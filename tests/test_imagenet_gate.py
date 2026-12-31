"""Tests for experiments/imagenet_gate.py (CPU, no downloads)."""
import numpy as np
import pytest
import torch

from experiments.imagenet_frontier import frontier, static_at
from experiments.imagenet_gate import GRID, SPLITS, check_labels, saved


def test_validation_needs_fifty_images_of_every_class():
    check_labels("val", np.repeat(np.arange(1000), 50))
    for bad in (np.arange(1000), np.repeat(np.arange(500), 100), np.repeat(np.arange(1, 1001), 50)):
        with pytest.raises(ValueError):
            check_labels("val", bad)


def test_training_files_sorted_by_class_are_rejected():
    check_labels("pool", np.random.default_rng(0).integers(0, 1000, 13_000))
    with pytest.raises(ValueError):
        check_labels("pool", np.repeat(np.arange(10), 1300))


def test_development_images_are_not_calibration_images():
    assert not set(SPLITS["dev"]) & set(SPLITS["pool"])


def test_every_routed_version_has_its_static_control():
    assert all(":".join(["E1", *c.split(":")[1:3], "grouped"]) in GRID for c in GRID)


def test_finished_runs_are_not_repeated(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return torch.tensor([True, False]), dict(spec="E1", delta=-0.5)

    first, second = (saved(tmp_path / "run.npz", compute) for _ in range(2))
    assert len(calls) == 1 and second[1] == first[1] == dict(spec="E1", delta=-0.5)
    assert second[0].tolist() == first[0].tolist() == [True, False]
    assert [p.name for p in tmp_path.iterdir()] == ["run.npz"]


def test_static_frontier_ignores_versions_that_are_slower_and_worse():
    points = [(1.0, 0.0), (0.8, -10.0), (0.9, -4.0), (0.95, -6.0)]
    assert frontier(points) == [(0.8, -10.0), (0.9, -4.0), (1.0, 0.0)]
    assert static_at(points, 0.85) == pytest.approx(-7.0)
    assert static_at(points, 1.2) == 0.0  # slower than dense: compared with dense itself
    assert static_at(points, 0.7) is None
