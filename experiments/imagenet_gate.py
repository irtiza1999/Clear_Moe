"""
ImageNet-1K test: does routing beat static pruning when the calibration images cover many classes?

Uses the official validation set (14 files, 6.7 GB) and four of the 294 training files (2.0 GB): three supply calibration
images, one supplies development images. The dataset is gated: accept its terms on Hugging Face and run `hf auth login`.

Protocol. The first four points were fixed before any ImageNet result was seen:
  - settings are chosen on development images, which are training images; the validation set is only used by `test`
  - calibration images are drawn uniformly from the training files, three draws (seeds 42, 123, 456)
  - main comparison: E4 batched against static pruning (E1) with the same layers, neurons and calibration images
  - routing is worth its cost only if it is more accurate than static pruning in all three draws, each with p < 0.05
Added after the development results and before any converted model saw the validation set, because routing costs time that
static pruning could spend on more neurons:
  - ridge 0.1 for every version; 200 and 4,000 calibration images
  - matched speed, last 6 layers: E4 with 25% of the neurons against E1 with 50%, and E4 with 50% against E1 with 75%.
    `time` checks that the speeds match. Routing is useful in practice only if it also wins these.

  python -m experiments.imagenet_gate download                       # about 8.7 GB into data/imagenet_hf
  python -m experiments.imagenet_gate cache                          # decode, resize and crop once: about 10 GB in data/cache
  python -m experiments.imagenet_gate dense --backbone deit_small    # must match the published accuracy
  python -m experiments.imagenet_gate tune  --backbone deit_small
  python -m experiments.imagenet_gate test  --backbone deit_small --configs E1:k25:last6:grouped E4:k25:last6:batched
  python -m experiments.imagenet_gate time  --backbone deit_small --cores 0-15 --configs ...   # needs the GPU to itself
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

from clear_moe.models import get_ffn_layers
from experiments.gpu_comparison import BACKBONES, CACHE, CFG, _raw_transform, load_base, mcnemar, norm, pin_cores, set_seed
from experiments.speed_gate import Study

REPO, RAW = "ILSVRC/imagenet-1k", Path("data/imagenet_hf")
OUT = Path("outputs/imagenet_gate")
SPLITS = {
    "val": [f"data/validation-{i:05d}-of-00014.parquet" for i in range(14)],
    "pool": [f"data/train-{i:05d}-of-00294.parquet" for i in range(3)],
    "dev": ["data/train-00003-of-00294.parquet"],
}
# top-1 of these checkpoints in timm's results-imagenet.csv
PUBLISHED = {"deit_tiny": 72.19, "deit_small": 79.86, "deit_base": 81.98, "vit_small": 81.40, "vit_base": 85.11}
SEEDS = (42, 123, 456)
MAX_TOKENS = 100_000  # per layer fit; 200 images give 39,400
GRID = [f"{arm.split(':')[0]}:k{k}:{layers}:{arm.split(':')[1]}" for layers in ("last4", "last6") for k in (50, 25)
        for arm in ("E1:grouped", "E4:batched", "E16:grouped")]


# ── data ────────────────────────────────────────────────────────────────────
def stage_download():
    from huggingface_hub import hf_hub_download
    for f in sum(SPLITS.values(), []):
        print(hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW), flush=True)


def _cache_file(job):
    """Decode one parquet file into its rows of the image array; returns the labels."""
    import pyarrow.parquet as pq
    from PIL import Image
    path, array, start = job
    out, tf, labels = np.load(array, mmap_mode="r+"), _raw_transform(0.9), []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["image", "label"]):
        for row in batch.to_pylist():
            out[start + len(labels)] = tf(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")).numpy()
            labels.append(row["label"])
    out.flush()
    return labels


def check_labels(split, y):
    """Label order equals the logit order of the checkpoints; `dense` confirms it against the published accuracy."""
    count = np.bincount(y, minlength=1000)
    if len(count) != 1000 or y.min() < 0:
        raise ValueError(f"{split}: expected labels 0-999")
    if split == "val" and not (count == 50).all():
        raise ValueError("The validation set must have 50 images for each of 1,000 classes")
    if split != "val" and (count > 0).sum() < 900:
        raise ValueError(f"{split}: only {(count > 0).sum()} classes, so these training files are not a random sample")


def stage_cache(workers):
    from multiprocessing import Pool

    import pyarrow.parquet as pq
    CACHE.mkdir(parents=True, exist_ok=True)
    for split, files in SPLITS.items():
        t, paths = time.time(), [str(RAW / f) for f in files]
        start = np.cumsum([0] + [pq.ParquetFile(p).metadata.num_rows for p in paths])
        array, labels = CACHE / f"in1k_{split}_x.npy", CACHE / f"in1k_{split}_y.npy"
        labels.unlink(missing_ok=True)  # written last, so its presence means that the images are complete
        np.lib.format.open_memmap(array, "w+", np.uint8, (int(start[-1]), 3, 224, 224)).flush()
        with Pool(min(workers, len(paths))) as pool:
            y = np.concatenate(pool.map(_cache_file, [(p, str(array), int(s)) for p, s in zip(paths, start)], chunksize=1))
        check_labels(split, y)
        np.save(labels, y)
        print(f"{split}: {len(y)} images, {len(np.unique(y))} classes, {time.time() - t:.0f}s", flush=True)


def load(split):
    return np.load(CACHE / f"in1k_{split}_x.npy", mmap_mode="r"), torch.from_numpy(np.load(CACHE / f"in1k_{split}_y.npy")).long()


# ── study ───────────────────────────────────────────────────────────────────
class ImageNetStudy(Study):
    """The study of speed_gate.py on ImageNet-1K. Evaluated in batches of 128, the size at which routing was fast enough."""

    def __init__(self, backbone, split, max_images=None):
        self.backbone, self.base = backbone, load_base(backbone)
        pc = self.base.pretrained_cfg
        self.stats, self.infos = dict(mean=pc["mean"], std=pc["std"]), get_ffn_layers(self.base, CFG)
        self.x, self.y = load(split)
        self.x, self.y = self.x[:max_images], self.y[:max_images]
        self.pool, self.pool_y = load("pool")
        self.dense, self.rows = self.correct(self.base), []

    def draw(self, n, seed):
        idx = torch.randperm(len(self.pool), generator=torch.Generator().manual_seed(seed))[:n].sort().values
        self.calib, self.calib_y = torch.from_numpy(self.pool[idx.numpy()]), self.pool_y[idx]

    def correct(self, model, shuffle=True, dtype=torch.float16, batch=128):
        import copy
        n = len(self.y)
        order = torch.randperm(n, generator=torch.Generator().manual_seed(1)) if shuffle else torch.arange(n)
        m, ok = copy.deepcopy(model).to(dtype), torch.empty(n, dtype=torch.bool)
        with torch.no_grad():
            for i in order.split(batch):
                logits = m(norm(torch.from_numpy(self.x[i.numpy()]), **self.stats, dtype=dtype))
                ok[i] = logits.argmax(1).cpu() == self.y[i]
        return ok

    @torch.no_grad()
    def inputs(self, model, name):
        total = len(self.calib) * 197
        keep = torch.randperm(total, generator=torch.Generator().manual_seed(0))[:MAX_TOKENS].sort().values
        got, seen = [], 0

        def hook(module, args, output):
            nonlocal seen
            x = args[0].flatten(0, 1)
            lo, hi = torch.searchsorted(keep, torch.tensor([seen, seen + len(x)])).tolist()
            got.append(x[(keep[lo:hi] - seen).to(x.device)])
            seen += len(x)

        handle = model.get_submodule(name).register_forward_hook(hook)
        for b in self.calib.split(64):
            model(norm(b, **self.stats))
        handle.remove()
        assert seen == total, "expected 197 tokens per image"
        return torch.cat(got)

    def covered(self, ok):
        """Change from dense in pp on classes with and without a calibration image."""
        known = torch.isin(self.y, self.calib_y)
        diff = 100 * (ok.float() - self.dense.float())
        return {k: diff[m].mean().item() if m.any() else None for k, m in (("covered", known), ("not_covered", ~known))}


def stage_dense(backbone):
    s = ImageNetStudy(backbone, "val")
    top1 = 100 * s.dense.float().mean().item()
    print(f"{backbone} dense {top1:.2f}, published {PUBLISHED[backbone]:.2f}")
    if abs(top1 - PUBLISHED[backbone]) > 0.3:
        raise SystemExit("Does not match the published accuracy: check labels and preprocessing before going on")


def saved(path, compute):
    """Result row and per-image correctness of one run, from its file if an earlier, interrupted call got that far."""
    if not path.exists():
        ok, row = compute()
        partial = path.with_suffix(".tmp.npz")
        np.savez_compressed(partial, ok=ok.numpy(), row=json.dumps(row))
        partial.replace(path)
    with np.load(path) as f:
        return torch.from_numpy(f["ok"]), json.loads(str(f["row"]))


def run(backbone, split, specs, sizes, seeds, ridges, max_images=None, tag=""):
    s, results = ImageNetStudy(backbone, split, max_images), []
    out = OUT / backbone
    (out / "runs").mkdir(parents=True, exist_ok=True)
    print(f"{backbone} dense on {split}: {100 * s.dense.float().mean().item():.2f} ({len(s.y)} images)", flush=True)
    np.save(out / "runs" / f"{split}_dense.npy", s.dense.numpy())
    for seed in seeds:
        for n in sizes:
            s.draw(n, seed)
            for ridge in ridges:
                static = {}
                for spec in sorted(specs, key=lambda c: int(c.split(":")[0][1:])):  # static pruning first
                    name = f"{split}_{spec.replace(':', '_')}_n{n}_ridge{ridge}_seed{seed}.npz"
                    ok, row = saved(out / "runs" / name, lambda: (s.add(spec, ridge), s.rows[-1]))
                    group = tuple(spec.split(":")[1:3])
                    if spec.startswith("E1:"):
                        static[group] = ok
                    row = dict(row, seed=seed, n=n, **s.covered(ok))
                    if group in static and not spec.startswith("E1:"):
                        lost, won, p = mcnemar(static[group], ok)
                        row["vs_static"] = dict(delta=100 * (won - lost) / len(ok), lost=lost, won=won, p=p)
                    results.append(row)
                    print("   ", f"seed {seed} n {n}", {k: row[k] for k in ("covered", "not_covered")}, row.get("vs_static", ""), flush=True)
                    json.dump(dict(split=split, dense_top1=100 * s.dense.float().mean().item(), rows=results), open(out / f"{split}{tag}.json", "w"), indent=1)


def stage_time(backbone, specs, cores):
    """Speed of these versions with the protocol of speed_gate.py. It does not depend on the calibration images."""
    import experiments.speed_gate as gate
    gate.OUT = OUT / "timing"
    (gate.OUT / backbone).mkdir(parents=True, exist_ok=True)
    todo = [c for c in specs if not (gate.OUT / backbone / f"{c.replace(':', '_')}.pt").exists()]
    if todo:
        s = ImageNetStudy(backbone, "dev", max_images=256)
        s.draw(200, SEEDS[0])
        for spec in todo:
            s.add(spec, save=True)
        del s
        torch.cuda.empty_cache()
    gate.stage_latency(backbone, cores=cores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("download", "cache", "dense", "tune", "test", "time"))
    ap.add_argument("--backbone", choices=list(BACKBONES), default="deit_small")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--n", nargs="+", type=int, help="calibration images")
    ap.add_argument("--ridge", nargs="+", type=float)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--memory", type=float, default=0.5, help="largest share of the GPU memory to use")
    ap.add_argument("--cores", help='logical CPUs for timing, e.g. "0-15" for the performance cores of an i7-14700')
    ap.add_argument("--tag", default="", help="added to the names of the result files")
    a = ap.parse_args()
    if a.cores:
        pin_cores(a.cores)
    if a.stage == "download":
        stage_download()
    elif a.stage == "cache":
        stage_cache(a.workers)
    else:
        torch.cuda.set_per_process_memory_fraction(a.memory)
        set_seed()
        if a.stage == "dense":
            stage_dense(a.backbone)
        elif a.stage == "time":
            if not a.configs:
                ap.error("time needs --configs")
            stage_time(a.backbone, a.configs, a.cores)
        elif a.stage == "tune":
            run(a.backbone, "dev", a.configs or GRID, a.n or [200, 1000, 4000], SEEDS[:1], a.ridge or [0.1], tag=a.tag)
        else:
            if not a.configs or len(a.ridge or [0.1]) != 1:
                ap.error("test needs --configs and a single --ridge, both chosen with tune")
            run(a.backbone, "val", a.configs, a.n or [200, 1000], SEEDS, a.ridge or [0.1], tag=a.tag)
