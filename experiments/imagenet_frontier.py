"""
Routing against static pruning at equal speed, from the saved results of imagenet_gate.py (`test` and `time`).

Static pruning can trade accuracy for time by keeping more neurons or converting fewer layers. Its best accuracy at a
given time is interpolated linearly between the measured versions that no other static version beats (dense included).

Where static accuracy changes steeply with time, a timing error of 1% moves the result by up to 2 pp: repeat the timing on a
quiet PC, keep a copy of each latency.json and pass them all, so that their mean is used.

  python -m experiments.imagenet_frontier --backbone deit_small --timing run1.json run2.json
"""
import argparse
import json

import numpy as np

from experiments.imagenet_gate import OUT, SEEDS


def frontier(points):
    """Points (time, change in accuracy) that no faster point matches, by increasing time."""
    best, out = -np.inf, []
    for t, a in sorted(points, key=lambda p: (p[0], -p[1])):
        if a > best:
            out.append((t, a))
            best = a
    return out


def static_at(points, t):
    """Best static change at time t; None if every static version is slower."""
    f = frontier(points)
    return float(np.interp(t, *zip(*f))) if t >= f[0][0] else None


def compare(backbone, timing=None, ridge=0.1):
    runs = OUT / backbone / "runs"
    timing = [json.load(open(f)) for f in timing or [OUT / "timing" / backbone / "latency.json"]]
    if not all(t["valid"] for t in timing):
        raise SystemExit("A timing run is not valid")
    dense = np.load(runs / "val_dense.npy")
    names = sorted({r["model"] for r in timing[0]["rows"]} - {"dense"})
    rows = []
    for n in sorted({int(p.name.split("_n")[1].split("_")[0]) for p in runs.glob("val_E*.npz")}):
        change = {}
        for m in names:
            files = [runs / f"val_{m}_n{n}_ridge{ridge}_seed{s}.npz" for s in SEEDS]
            change[m] = [100 * (np.load(f)["ok"].mean() - dense.mean()) for f in files]
        for dtype, bs in (("float16", 128), ("float16", 32), ("float32", 128), ("float32", 32)):
            time = {m: np.mean([r["rel_time"] for t in timing for r in t["rows"] if (r["model"], r["dtype"], r["bs"]) == (m, dtype, bs)]) for m in names}
            for m in names:
                per_draw = [static_at([(1.0, 0.0)] + [(time[s], change[s][i]) for s in names if s.startswith("E1_")], time[m]) for i in range(len(SEEDS))]
                gain = [a - b if b is not None else None for a, b in zip(change[m], per_draw)]
                rows.append(dict(model=m, n=n, dtype=dtype, bs=bs, time=float(time[m]), change=float(np.mean(change[m])),
                                 gain=None if None in gain else [float(g) for g in gain]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="deit_small")
    ap.add_argument("--timing", nargs="+", help="latency.json files to average")
    a = ap.parse_args()
    rows = compare(a.backbone, a.timing)
    print("gain: routed version minus the best static pruning at the same time, in pp, for each calibration draw")
    for r in rows:
        gain = "" if r["model"].startswith("E1_") else f"  gain {np.mean(r['gain']):+.2f}  ({', '.join(f'{g:+.2f}' for g in r['gain'])})"
        print(f"n{r['n']:<5d} {r['dtype']} b{r['bs']:<4d} {r['model']:24s} time {r['time']:.3f}  change {r['change']:+6.2f}{gain}")
