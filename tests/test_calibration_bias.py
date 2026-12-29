"""Offline checks for the calibration-coverage experiment."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from timm.data import ImageNetInfo
from torch.utils.data import DataLoader, TensorDataset

from clear_moe import calibration
from clear_moe.metrics import evaluate_classification
from experiments.calibration_bias import check_classes, predict, save, splits
from experiments.summarize_bias import aggregate, class_gaps, coverage_means, paired, summarize


def test_half_pair_preserves_pilot_and_varies_by_seed():
    labels = np.repeat(np.arange(10), 100)
    def halves(s):
        return dict(splits(labels, s, 100, "halves"))
    a, b = halves(42).values()
    assert set(labels[a]) == set(range(5))
    assert set(labels[b]) == set(range(5, 10))
    assert not np.intersect1d(a, b).size
    assert np.array_equal(a, halves(42)["a"])
    assert set(labels[a]) != set(labels[halves(123)["a"]])


@pytest.mark.parametrize("coverage", ["10", "50", "200", "random"])
def test_imagenet_budgets(coverage):
    labels = np.repeat(np.arange(1000), 25)
    _, idx = next(splits(labels, 123, 200, coverage))
    assert len(idx) == len(set(idx)) == 200
    if coverage != "random":
        classes, counts = np.unique(labels[idx], return_counts=True)
        assert len(classes) == int(coverage)
        assert (counts == 200 // int(coverage)).all()


@pytest.mark.parametrize("budget", ["7", "0", "1001", "halves"])
def test_impossible_coverage_is_rejected(budget):
    with pytest.raises(ValueError):
        list(splits(np.arange(1000), 200, 200, budget))


def test_synsets_and_full_validation_are_checked():
    names = ImageNetInfo().label_names()
    train = SimpleNamespace(classes=names, targets=range(1_281_167))
    val = SimpleNamespace(classes=names, targets=np.repeat(np.arange(1000), 50))
    assert np.array_equal(check_classes("imagenet", train, val), np.arange(1000))
    assert np.array_equal(check_classes("imagenet", None, val), np.arange(1000))
    with pytest.raises(ValueError, match="training pool"):
        check_classes("imagenet", val, val)
    val.classes = names[::-1]
    with pytest.raises(ValueError, match="synset"):
        check_classes("imagenet", train, val)
    val.classes = names
    val.targets = val.targets[:-1]
    with pytest.raises(ValueError, match="50,000"):
        check_classes("imagenet", train, val)


def test_no_dataset_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        calibration._load_imagenet("val", None, {"data": {"imagenet_dir": str(tmp_path)}})


@pytest.mark.parametrize("name,labels", [("imagenet", [1, 217]), ("imagenette", [1, 2])])
def test_sorted_imagenet_first_batch_never_controls_label_mapping(monkeypatch, name, labels):
    expected = [1, 217] if name == "imagenet" else [217, 482]
    logits = torch.nn.functional.one_hot(torch.tensor(expected), 1000).float()
    dataset = TensorDataset(logits, torch.tensor(labels))
    monkeypatch.setattr(calibration, "_load_dataset", lambda *a, **kw: dataset)
    loader = calibration.get_eval_dataloader({"data": dict(dataset=name, num_workers=0,
                                                         val_batch_size=1, pin_memory=False)})
    result = evaluate_classification(torch.nn.Identity(), loader, torch.device("cpu"))
    assert result["top1"] == result["top5"] == 100


def test_predictions_keep_all_logits():
    x = torch.zeros(2, 1000)
    x[0, 999] = x[1, 1] = 1
    model = torch.nn.Identity()
    out = predict(model, DataLoader(TensorDataset(x, torch.arange(2))), "cpu")
    assert out.shape == (2, 5) and out[:, 0].tolist() == [999, 1]
    with pytest.raises(ValueError):
        predict(model, [(x[:, :10], None)], "cpu")


def test_pair_uses_same_images_and_detects_redirection(tmp_path):
    y = np.array([0, 0, 217, 217])
    meta = json.dumps(dict(backbone="tiny", dataset="imagenette"))
    def top5(x):
        return np.tile(np.array(x)[:, None], (1, 5))
    save(tmp_path / "dense.npz", top5=top5(y), target=y, meta=meta)
    def write(fold, seen, pred):
        save(tmp_path / f"s42_{fold}_small_D6.npz", seed=42, fold=fold, seen=[seen],
             level="small", method="D6", meta=meta, top5=top5(pred))
    write("a", 0, [0, 0, 0, 217])
    assert not summarize(tmp_path)[1]
    write("b", 217, [217, 1, 217, 217])
    rows, pairs, classes = summarize(tmp_path)
    assert len(rows) == 3 and len(classes) == 4
    assert [g["gap_pp"] for g in class_gaps(classes)] == [100, 50]
    assert pairs[0]["seen_pp"] == 0 and pairs[0]["unseen_pp"] == -75
    assert pairs[0]["gap_pp"] == 75 and pairs[0]["to_calibration_pp"] == 50
    assert pairs[0]["outside_pp"] == 25
    assert pairs[0]["wins"] == 3 and pairs[0]["p_raw"] == 0.25
    assert next(aggregate(pairs))["gap_pp_sd"] == ""
    write("b", 0, y)
    with pytest.raises(ValueError, match="complementary"):
        summarize(tmp_path)


def test_extreme_pair_does_not_report_zero_probability():
    y = np.zeros(2000, dtype=int)
    good = np.zeros((len(y), 5), dtype=int)
    result = paired(good, good + 1, y, good)
    assert result["p_raw"] != 0
    assert result["log10_p_raw"] == pytest.approx(-1999 * np.log10(2))


def test_imagenet_aggregation_does_not_pair_unrelated_classes(tmp_path):
    meta = json.dumps(dict(backbone="test", dataset="imagenet"))
    y = np.repeat(np.arange(1000), 50)
    pred = (y[:, None] + np.arange(5)) % 1000
    save(tmp_path / "dense.npz", top5=pred, target=y, meta=meta)
    for seed in [42, 123]:
        changed = pred.copy()
        changed[y >= 200] = changed[y >= 200, ::-1]
        save(tmp_path / f"s{seed}_k200_small_D6.npz", seed=seed, fold="k200", seen=np.arange(200),
             level="small", method="D6", meta=meta, top5=changed)
    rows, pairs, classes = summarize(tmp_path)
    assert not pairs and len(classes) == 2000
    summary, = coverage_means(rows)
    assert summary["seeds"] == 2 and summary["coverage"] == 200
    assert summary["top1"] == 20 and summary["top5"] == 100
    assert summary["seen_pp"] == 0 and summary["unseen_pp"] == -100
