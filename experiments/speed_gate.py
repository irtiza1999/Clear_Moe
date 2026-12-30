"""
Speed gate: can routed experts that skip neurons beat the dense model in wall-clock time?

Gate, fixed before measuring: at least 1.15x the speed of dense at batch size 32 or more, at most 1 pp below dense,
and more accurate than static pruning of the same size (num_experts=1), which is always faster.

  python -m experiments.speed_gate cache                           # 1,000 training images for choosing settings
  python -m experiments.speed_gate tune    --backbone deit_small   # sweep on those images, never on the test set
  python -m experiments.speed_gate test    --backbone deit_small --configs E8:k25:last6:grouped ...
  python -m experiments.speed_gate bias    --backbone deit_small --configs ...   # calibrate on 5 classes, test on the other 5
  python -m experiments.speed_gate latency --backbone deit_small --cores 0-15   # needs the GPU to itself; run test first
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from clear_moe.metrics import IMAGENETTE_TO_IMAGENET
from clear_moe.models import get_ffn_layers
from clear_moe.skip_experts import fit_skip_experts
from experiments.gpu_comparison import CACHE, CFG, DATA, SEED, _raw_transform, load_base, mcnemar, norm, other_gpu_jobs, pin_cores, set_seed

OUT = Path("outputs/speed_gate")
LAYERS = {"last4": range(8, 12), "last6": range(6, 12), "last8": range(4, 12), "last10": range(2, 12), "all12": range(12)}


def stage_cache():
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import ImageFolder
    train = ImageFolder(str(DATA / "train"), transform=_raw_transform(0.9))
    # the calibration set is the first 200 of this permutation
    idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))[200:1200].tolist()
    xs, ys = zip(*DataLoader(Subset(train, idx), batch_size=64, num_workers=8))
    torch.save((torch.cat(xs), torch.cat(ys)), CACHE / "dev_0.9.pt")
    print("dev", len(idx))


class Study:
    def __init__(self, backbone, split):
        self.backbone = backbone
        set_seed()
        self.base = load_base(backbone)
        pc = self.base.pretrained_cfg
        self.stats = dict(mean=pc["mean"], std=pc["std"])
        self.infos = get_ffn_layers(self.base, CFG)
        self.x, y = torch.load(CACHE / f"{split}_0.9.pt")
        self.y = torch.tensor([IMAGENETTE_TO_IMAGENET[int(t)] for t in y])
        self.calib, self.calib_y = torch.load(CACHE / "calib_0.9.pt")
        self.label = y
        self.dense = self.correct(self.base)
        self.rows = []

    @torch.no_grad()
    def correct(self, model, shuffle=True, dtype=torch.float16):
        """Shuffled batches of 64: capacity dispatch depends on the batch, and the files are sorted by class."""
        n = len(self.x)
        order = torch.randperm(n, generator=torch.Generator().manual_seed(1)) if shuffle else torch.arange(n)
        m, ok = copy.deepcopy(model).to(dtype), torch.empty(n, dtype=torch.bool)
        for i in order.split(64):
            ok[i] = m(norm(self.x[i], **self.stats, dtype=dtype)).argmax(1).cpu() == self.y[i]
        return ok

    @torch.no_grad()
    def inputs(self, model, name):
        got = []
        hook = model.get_submodule(name).register_forward_hook(lambda m, i, o: got.append(i[0].flatten(0, 1)))
        for b in self.calib.split(32):
            model(norm(b, **self.stats))
        hook.remove()
        return torch.cat(got)

    def convert(self, spec, ridge=0.1):
        """spec such as E8:k25:last6:grouped. Layers are converted in order; each sees the inputs of the converted model."""
        E, k, layers, dispatch = spec.split(":")
        set_seed()
        model, infos = copy.deepcopy(self.base), []
        for l in LAYERS[layers]:
            i = self.infos[l]
            ffn, info = fit_skip_experts(i.module, self.inputs(model, i.name), int(E[1:]), float(k[1:]) / 100, ridge, dispatch=dispatch)
            model.get_submodule(i.parent_name).mlp = ffn
            infos.append(info)
        return model, infos

    def add(self, spec, ridge=0.1, save=False, **kw):
        t = time.time()
        model, infos = self.convert(spec, ridge)
        ok = self.correct(model, **kw)
        lost, won, p = mcnemar(self.dense, ok)
        mean = lambda key: float(np.mean([i[key] for i in infos])) if key in infos[0] else None  # noqa: E731
        row = dict(spec=spec, ridge=ridge, top1=100 * ok.float().mean().item(), delta=100 * (won - lost) / len(ok), lost=lost, won=won, p=p,
                   error=mean("error"), oracle_error=mean("oracle_error"), router_acc=mean("router_acc"), max_load=max((max(i["load"]) for i in infos if "load" in i), default=None))
        self.rows.append(row)
        if save:
            torch.save({n: m.half().cpu() for n, m in model.named_modules() if type(m).__name__ == "SkipExpertFFN"}, OUT / self.backbone / f"{spec.replace(':', '_')}.pt")
        print(self.backbone, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, f"{time.time() - t:.0f}s", flush=True)
        return ok


def stage_tune(backbone, specs, ridges):
    s = Study(backbone, "dev")
    print(backbone, "dense, dev images", 100 * s.dense.float().mean().item(), flush=True)
    for spec in specs:
        for r in ridges:
            s.add(spec, r)
            json.dump(s.rows, open(OUT / backbone / f"tune_{specs[0].replace(':', '_')}.json", "w"), indent=1)


def stage_test(backbone, specs, ridge):
    s = Study(backbone, "val")
    ok = {c: s.add(c, ridge, save=True) for c in specs}
    pairs = {}
    for c in specs:  # every routed model against static pruning with the same neurons and layers
        static = ":".join(["E1", *c.split(":")[1:3], "grouped"])
        if static in ok and static != c:
            pairs[f"{c} vs static"] = mcnemar(ok[static], ok[c])
    print("(lost, won, p):", pairs)
    json.dump(dict(dense_top1=100 * s.dense.float().mean().item(), rows=s.rows, vs_static=pairs), open(OUT / backbone / f"test_{specs[0].replace(':', '_')}.json", "w"), indent=1)


def stage_bias(backbone, specs, ridges):
    """Change from dense on test classes that were, and were not, among the calibration classes."""
    s, rows = Study(backbone, "dev"), []
    calib, calib_y = s.calib, s.calib_y
    for spec, ridge in ((c, r) for c in specs for r in ridges):
        delta = {"seen": [], "unseen": []}
        for half in (range(5), range(5, 10)):
            half = torch.tensor(list(half))
            s.calib = calib[torch.isin(calib_y, half)]
            diff = s.correct(s.convert(spec, ridge)[0]).float() - s.dense.float()
            seen = torch.isin(s.label, half)
            delta["seen"].append(diff[seen])
            delta["unseen"].append(diff[~seen])
        rows.append(dict(spec=spec, ridge=ridge, **{k: 100 * torch.cat(v).mean().item() for k, v in delta.items()}))
        print(backbone, rows[-1], flush=True)
    json.dump(rows, open(OUT / backbone / "bias.json", "w"), indent=1)


def stage_latency(backbone, batch_sizes=(128, 32), max_wait=60, cores=None):
    """p50 with synchronisation; each value lies between two dense runs that must match the fastest dense run within 5%."""
    foreign = other_gpu_jobs()
    if foreign:
        raise SystemExit(f"The GPU is in use, timings would not be valid: {foreign}")
    base, rows = load_base(backbone), []
    x0 = torch.load(CACHE / "dev_0.9.pt")[0]
    pc = base.pretrained_cfg
    models = {"dense": copy.deepcopy(base)}
    for f in sorted((OUT / backbone).glob("E*.pt")):
        mods = torch.load(f, weights_only=False)
        m = copy.deepcopy(base)
        for name, mod in mods.items():
            m.get_submodule(name.rsplit(".", 1)[0]).mlp = mod
        models[f.stem] = m.cuda().eval()

    @torch.no_grad()
    def p50(m, x, n):
        ts = []
        for _ in range(n + 1):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            ts.append(1e3 * (time.perf_counter() - t))
        return float(np.median(ts[1:]))

    rng, start, waited = random.Random(0), time.time(), 0
    for dtype in (torch.float16, torch.float32):
        for m in models.values():
            m.to(dtype)
        for bs in batch_sizes:
            x = norm(x0[:bs], pc["mean"], pc["std"], dtype)
            for m in models.values():
                p50(m, x, 2)
            best, res = min(p50(models["dense"], x, 10) for _ in range(5)), {c: [] for c in models}
            for _ in range(3):
                for c in rng.sample(list(models), len(models)):
                    while True:
                        before, t, after = p50(models["dense"], x, 5), p50(models[c], x, 15), p50(models["dense"], x, 5)
                        best = min(best, before, after)
                        if max(before, after) < 1.05 * best:
                            break
                        waited += 1
                        if waited > max_wait:
                            raise SystemExit("The GPU never stayed undisturbed; close other GPU programs and run again")
                        time.sleep(1)
                    res[c].append(2 * t / (before + after))
            for c, v in res.items():
                rows.append(dict(model=c, dtype=str(dtype)[6:], bs=bs, dense_ms=best, rel_time=float(np.median(v)), lo=min(v), hi=max(v)))
                print(f"{backbone} {str(dtype)[6:]} b{bs:<4d} {c:28s} {np.median(v):.3f}x the time ({min(v):.3f}-{max(v):.3f})  speedup {1 / np.median(v):.2f}", flush=True)
            foreign = other_gpu_jobs()
            json.dump(dict(cores=cores, valid=not foreign, foreign=foreign, retries=waited, rows=rows), open(OUT / backbone / "latency.json", "w"), indent=1)
            if foreign:
                raise SystemExit(f"Another GPU job started, the last batch size is not valid: {foreign}")
    print("VALID", f"retries {waited}, {time.time() - start:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cache", "tune", "test", "bias", "latency"))
    ap.add_argument("--backbone", default="deit_small")
    ap.add_argument("--configs", nargs="+", default=[])
    ap.add_argument("--ridge", nargs="+", type=float, default=[0.1])
    ap.add_argument("--cores", help='logical CPUs for timing, e.g. "0-15" for the performance cores of an i7-14700')
    a = ap.parse_args()
    if a.cores:
        pin_cores(a.cores)
    if a.stage == "cache":
        stage_cache()
    elif a.stage == "latency":
        stage_latency(a.backbone, cores=a.cores)
    else:
        torch.cuda.set_per_process_memory_fraction(0.18)  # at most ~2.9 GB: safe next to another job
        (OUT / a.backbone).mkdir(parents=True, exist_ok=True)
        if a.stage == "tune":
            stage_tune(a.backbone, a.configs, a.ridge)
        else:
            stage_test(a.backbone, a.configs, a.ridge[0]) if a.stage == "test" else stage_bias(a.backbone, a.configs, a.ridge)
