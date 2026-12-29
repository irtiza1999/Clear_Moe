"""Aggregate saved predictions without pooling images across seeds."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom, binomtest


def metrics(pred, target, dense):
    good = pred[:, 0] == target
    baseline = dense[:, 0] == target
    return dict(top1=100 * good.mean(), top5=100 * (pred == target[:, None]).any(1).mean(),
                delta_pp=100 * (good.mean() - baseline.mean()), n=len(target))


def paired(a, b, target, dense):
    """Each image has predictions under both class exposures, in validation order."""
    seen, unseen = (p[:, 0] == target for p in (a, b))
    wins = int((seen & ~unseen).sum())
    losses = int((unseen & ~seen).sum())
    total = wins + losses
    p = binomtest(wins, total).pvalue if total else 1.
    # Extremely asymmetric pairs can underflow double precision.
    if p:
        log10_p = np.log10(p)
    else:
        tail = np.arange(min(wins, losses) + 1)
        log10_p = (np.log(2) + logsumexp(binom.logpmf(tail, total, .5))) / np.log(10)
    return dict(seen_pp=metrics(a, target, dense)["delta_pp"],
                unseen_pp=metrics(b, target, dense)["delta_pp"],
                gap_pp=100 * (wins - losses) / len(target), wins=wins, losses=losses,
                p_raw=p if p else "<1e-300", log10_p_raw=log10_p)


def summarize(folder):
    with np.load(folder / "dense.npz") as f:
        dense, y, meta = f["top5"], f["target"], f["meta"].item()
    info = json.loads(meta)
    base = dict(dataset=info["dataset"], backbone=info["backbone"], budget=folder.name)
    rows = [{**base, "seed": "", "fold": "dense", "level": "", "method": "D0",
             **metrics(dense, y, dense)}]
    pairs, classes = [], []
    halves = defaultdict(dict)
    for path in sorted(folder.glob("s*_*.npz")):
        with np.load(path) as f:
            if f["meta"].item() != meta or f["top5"].shape != dense.shape:
                raise ValueError(f"Run mismatch in {path}")
            seed, fold, level, method = (f[k].item() for k in ("seed", "fold", "level", "method"))
            pred, covered = f["top5"], f["seen"]
        key = dict(**base, seed=seed, level=level, method=method)
        mask = np.isin(y, covered)
        row = dict(**key, fold=fold, coverage=len(covered), **metrics(pred, y, dense))
        for name, m in (("seen", mask), ("unseen", ~mask)):
            if m.any():
                row[name + "_pp"] = metrics(pred[m], y[m], dense[m])["delta_pp"]
        rows.append(row)
        if fold in ("a", "b"):
            halves[seed, level, method][fold] = (mask, pred, covered)
        # Group once instead of scanning the full validation set per class.
        counts = np.bincount(y, minlength=1000)
        right = np.bincount(y[pred[:, 0] == y], minlength=1000)
        reference = np.bincount(y[dense[:, 0] == y], minlength=1000)
        represented = set(covered)
        for label in np.flatnonzero(counts):
            classes.append(dict(**key, fold=fold, label=label, seen=int(label in represented),
                                n=counts[label], correct=right[label], dense_correct=reference[label]))

    for (seed, level, method), folds in halves.items():
        if len(folds) != 2:
            print("Incomplete pair, excluded from gap analysis:", folder, seed, level, method)
            continue
        mask, a, ca = folds["a"]
        other, b, cb = folds["b"]
        if not np.array_equal(~mask, other):
            raise ValueError("Expected complementary calibration classes")
        seen = np.where(mask[:, None], a, b)
        unseen = np.where(mask[:, None], b, a)

        def attraction(top1):
            # For the excluded-class prediction, the opposite half supplied the calibration set.
            return np.where(mask, np.isin(top1, cb), np.isin(top1, ca)).mean()

        def outside(top1):
            return (~np.isin(top1, np.union1d(ca, cb))).mean()

        pairs.append(dict(**base, seed=seed, level=level, method=method,
                          **paired(seen, unseen, y, dense),
                          outside_pp=100 * (outside(unseen[:, 0]) - outside(dense[:, 0])),
                          to_calibration_pp=100 * (attraction(unseen[:, 0]) - attraction(dense[:, 0]))))
    return rows, pairs, classes


def aggregate(pairs):
    groups = defaultdict(list)
    keys = ("dataset", "backbone", "budget", "level", "method")
    for row in pairs:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in sorted(groups.items()):
        result = dict(zip(keys, key))
        result["seeds"] = len(group)
        for field in ("seen_pp", "unseen_pp", "gap_pp", "to_calibration_pp", "outside_pp"):
            values = [r[field] for r in group]
            result[field] = np.mean(values)
            result[field + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else ""
        yield result


def coverage_means(rows):
    """ImageNet budgets use different seen/unseen images. Keep them separate from pairs."""
    groups = defaultdict(list)
    keys = ("dataset", "backbone", "budget", "fold", "level", "method")
    for row in rows:
        if row["fold"] not in ("a", "b", "dense"):
            groups[tuple(row[k] for k in keys)].append(row)
    for key, group in sorted(groups.items()):
        result = dict(zip(keys, key))
        result["seeds"] = len(group)
        for field in ("coverage", "top1", "top5", "delta_pp", "seen_pp", "unseen_pp"):
            values = [r[field] for r in group if field in r]
            if values:
                result[field] = np.mean(values)
                result[field + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else ""
        yield result


def class_gaps(rows):
    """Check whether paired effects persist across individual classes."""
    groups = defaultdict(dict)
    keys = ("dataset", "backbone", "budget", "level", "method", "label")
    for row in rows:
        if row["fold"] in ("a", "b"):
            key = tuple(row[k] for k in keys)
            groups[key].setdefault(row["seed"], {})[row["seen"]] = row
    for key, draws in sorted(groups.items()):
        gaps = []
        for pair in draws.values():
            if len(pair) == 2:
                gaps.append(100 * (pair[1]["correct"] - pair[0]["correct"]) / pair[0]["n"])
        if gaps:
            yield dict(zip(keys, key), seeds=len(gaps), gap_pp=np.mean(gaps),
                       min_gap_pp=min(gaps), max_gap_pp=max(gaps))


def write_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("outputs/calibration_bias"))
    args = ap.parse_args()
    folders = sorted(args.output.glob("*/*/n*/dense.npz"))
    if not folders:
        ap.error("No dense predictions found")
    rows, pairs, classes = [], [], []
    for f in folders:
        r, p, c = summarize(f.parent)
        rows.extend(r)
        pairs.extend(p)
        classes.extend(c)
    means = list(aggregate(pairs))
    for name, table in (("accuracy", rows), ("pairs", pairs), ("classes", classes),
                        ("class_gaps", list(class_gaps(classes))),
                        ("coverage", list(coverage_means(rows))), ("summary", means)):
        write_table(args.output / f"{name}.csv", table)
    for row in means:
        print(row["backbone"], row["level"], row["method"], row["seeds"], "seeds",
              "seen {seen_pp:+.2f} unseen {unseen_pp:+.2f} gap {gap_pp:.2f} pp".format(**row))


if __name__ == "__main__":
    main()
