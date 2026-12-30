"""
Accuracy and latency of every ablation configuration on this machine's GPU.

Extraction, scoring, routers and FFN modules are the repo's own (clear_moe/*).

  python -m experiments.gpu_comparison cache                           # decode Imagenette once
  python -m experiments.gpu_comparison accuracy --backbone deit_small  # several backbones may run in parallel
  python -m experiments.gpu_comparison latency  --backbone deit_small  # needs the GPU to itself; run accuracy first

The "as published" results (outputs/gpu_comparison) come from the code at commit fdfdb82.
"""
import argparse
import copy
import gc
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from clear_moe.baselines import extract_disjoint_experts, extract_global_residual, extract_svd_only
from clear_moe.calibration import collect_activations
from clear_moe.extraction import _detect_activation, _get_ffn_weights, _get_module, extract_all_experts
from clear_moe.metrics import IMAGENETTE_TO_IMAGENET, count_active_params, measure_latency
from clear_moe.models import get_ffn_layers, replace_ffn_with_moe
from clear_moe.moe_builder import build_moe_modules_from_expertized
from clear_moe.router import RandomRouter, create_router, fit_all_routers, fit_router
from clear_moe.scoring import score_layers, select_layers

DATA = Path("data/imagenette2-320")
CACHE = Path("data/cache")
OUT = Path("outputs/gpu_corrected")
SEED, E = 42, 4
SWEEP = ("D0", "D1", "D6", "D7", "narrow50", "narrow25")
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BACKBONES = {  # timm name, batch size used in the paper runs
    "deit_tiny": ("deit_tiny_patch16_224", 8),
    "deit_small": ("deit_small_patch16_224", 8),
    "vit_small": ("vit_small_patch16_224", 8),
    "deit_base": ("deit_base_patch16_224", 4),
    "vit_base": ("vit_base_patch16_224", 4),
}
CFG = {
    "model": {"source": "timm"},
    "router": {"type": "linear", "lr": 1e-3, "epochs": 5, "weight_decay": 0.01, "balance_coeff": 0.01},
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── data ────────────────────────────────────────────────────────────────────
def _raw_transform(crop_pct):
    from timm.data.transforms_factory import create_transform
    from torchvision.transforms import Normalize, PILToTensor, ToTensor
    tf = create_transform(input_size=(3, 224, 224), interpolation="bicubic", crop_pct=crop_pct, is_training=False)
    keep = [t for t in tf.transforms if not isinstance(t, (Normalize, ToTensor)) and "ToTensor" not in type(t).__name__]
    tf.transforms = keep + [PILToTensor()]
    return tf


def stage_cache():
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import ImageFolder
    CACHE.mkdir(parents=True, exist_ok=True)
    for crop in (0.875, 0.9):
        tf = _raw_transform(crop)
        train = ImageFolder(str(DATA / "train"), transform=tf)
        # same subset rule as clear_moe.calibration.get_calibration_dataloader
        idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))[:200].tolist()
        for name, ds in (("calib", Subset(train, idx)), ("val", ImageFolder(str(DATA / "val"), transform=tf))):
            xs, ys = zip(*DataLoader(ds, batch_size=64, num_workers=12))
            torch.save((torch.cat(xs), torch.cat(ys)), CACHE / f"{name}_{crop}.pt")
            print(name, crop, len(ds), flush=True)


def norm(x, mean=IN_MEAN, std=IN_STD, dtype=torch.float32):
    x = x.cuda().float().div_(255)
    m, s = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (mean, std))
    return ((x - m) / s).to(dtype)


@torch.no_grad()
def predict(model, xs, mean=IN_MEAN, std=IN_STD):
    model.eval()
    return torch.cat([model(norm(b, mean, std)).cpu() for b in xs.split(32)])


# ── configurations ──────────────────────────────────────────────────────────
def narrow(base, frac):
    """Latency floor for any routed FFN: every FFN simply has frac * d_ffn neurons and routing is free. Not an accurate model."""
    m = copy.deepcopy(base)
    for i in get_ffn_layers(m, CFG):
        h = int(i.intermediate_dim * frac)
        i.module.fc1, i.module.fc2 = nn.Linear(i.hidden_dim, h), nn.Linear(h, i.hidden_dim)
    return m.cuda().eval()


def build(cfg, base, art, rank=None):
    """Return a copy of `base` with the FFNs of configuration `cfg` (see clear_moe/baselines.py) in place."""
    model = copy.deepcopy(base)
    if cfg == "D0":
        return model
    key = {"D8": "composite", "D4": "random_groups"}.get(cfg, "main")
    names, experts, routers = art[key]
    if cfg in ("D4", "D5"):
        routers = {n: RandomRouter(E) for n in names}
    if cfg in ("D4", "D5", "D6", "D8"):
        rep = build_moe_modules_from_expertized(experts, {n: copy.deepcopy(routers[n]) for n in names}, base, CFG)
    elif cfg in ("D2", "D7"):
        rep = {n: copy.deepcopy(art[cfg][n]) for n in names}
    else:
        rep = {}
        for n in names:
            ffn = _get_module(base, n)
            w1, b1, w2, b2 = _get_ffn_weights(ffn)
            make = {"D1": extract_svd_only, "D3": extract_global_residual}[cfg]
            rep[n] = make(w1, b1, w2, rank or min(w2.shape) // 2, _detect_activation(ffn), b2)
    return replace_ffn_with_moe(model, names, rep).cuda().eval()


def disjoint(base, names, acts, random_grouping):
    out = {}
    for n in names:
        ffn = _get_module(base, n)
        w1, b1, w2, b2 = _get_ffn_weights(ffn)
        out[n], labels = extract_disjoint_experts(w1, b1, w2, b2, acts[n], E, _detect_activation(ffn), random_grouping, SEED)
        out[n].router = RandomRouter(E) if random_grouping else fit_router(
            create_router(CFG, w1.shape[1], E), acts[n], labels, CFG, torch.device("cuda"))[0]
        out[n].cpu()  # build() moves its own copy to the GPU
    return out


def load_base(backbone):
    import timm
    return timm.create_model(BACKBONES[backbone][0], pretrained=True).cuda().eval()


# ── stages ──────────────────────────────────────────────────────────────────
def mcnemar(ok_a, ok_b):
    """Images lost and won by b relative to a, with the exact two-sided p-value."""
    from math import comb
    lost, won = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    n = lost + won
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(lost, won) + 1)) / 2 ** n) if n else 1.0
    return lost, won, p


def stage_accuracy(backbone):
    torch.cuda.set_per_process_memory_fraction(0.12)  # at most ~1.9 GB, so it can run next to another job
    t0, bs, dev = time.time(), BACKBONES[backbone][1], torch.device("cuda")
    set_seed()
    base = load_base(backbone)
    pc = base.pretrained_cfg
    stats = dict(mean=pc["mean"], std=pc["std"])
    (cx, cy), (vx, vy) = torch.load(CACHE / "calib_0.9.pt"), torch.load(CACHE / "val_0.9.pt")
    y = torch.tensor([IMAGENETTE_TO_IMAGENET[int(t)] for t in vy])
    infos = get_ffn_layers(base, CFG)
    calib = [(norm(a, **stats), b) for a, b in zip(cx.split(bs), cy.split(bs))]
    acts = collect_activations(base, calib, [i.name for i in infos], dev)
    scores = score_layers(acts, base, infos, dev, calib)

    def pick(strategy):
        return [copy.copy(s) for s in select_layers(scores, strategy, total_layers=len(infos)) if s.selected]

    def extract(sel, router=True, **kw):
        exp = extract_all_experts(base, sel, acts, num_experts=E, device=dev, **kw)
        return [s.name for s in sel], exp, fit_all_routers(base, exp, acts, CFG, dev) if router else None

    full = backbone == "deit_small"  # full ablation; the other backbones run the cross-backbone table
    composite = pick("score_top_k")
    main = pick("last_half") if full else composite
    art = {"main": extract(main)}
    names = art["main"][0]
    cfgs = ["D3", "D1", "D5", "D6"]
    if full:
        art.update(composite=extract(composite), random_groups=extract(main, router=False, random_grouping=True))
        cfgs = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"]
    if full or backbone == "deit_base":
        art.update(D2=disjoint(base, names, acts, True), D7=disjoint(base, names, acts, False))
        cfgs = sorted(set(cfgs) | {"D2", "D7"})
    out = OUT / backbone
    out.mkdir(parents=True, exist_ok=True)
    torch.save(art, out / "artifacts.pt")
    print(f"[{backbone}] extraction done {time.time() - t0:.0f}s", flush=True)

    rows, ok = [], {}

    def add(label, model):
        gc.collect()  # hooks and closures keep earlier models alive in reference cycles
        torch.cuda.empty_cache()
        ok[label] = predict(model, vx, **stats).argmax(1) == y
        lost, won, p = mcnemar(ok["D0"], ok[label])
        acc = 100 * ok[label].float().mean().item()
        params = count_active_params(model)
        rows.append(dict(cfg=label, top1=acc, delta=acc - 100 * ok["D0"].float().mean().item(), lost=lost, won=won, p=p,
                         active_params=params["active_params"], total_params=params["total_params"]))
        print(f"[{backbone}]", rows[-1], flush=True)

    set_seed()
    add("D0", base)
    for c in cfgs:
        add(c, build(c, base, art))
    # What the experts add to a small basis, and whether routing them correctly matters
    for r in (16, 32, 64, 128) if full else (infos[0].hidden_dim // 12,):
        add(f"D1 r={r}", build("D1", base, art, rank=r))
        small = {"main": extract(main, shared_basis_rank=r),
                 "random_groups": extract(main, router=False, random_grouping=True, shared_basis_rank=r)}
        add(f"D4 r={r}", build("D4", base, small))  # same cost as D6, but experts do not specialise
        add(f"D5 r={r}", build("D5", base, small))
        add(f"D6 r={r}", build("D6", base, small))
    if full:
        for kind in ("mlp", "adaptive"):
            cfg = {**CFG, "router": {**CFG["router"], "type": kind}}
            routers = fit_all_routers(base, art["main"][1], acts, cfg, dev)
            add(f"D6 {kind}", build("D6", base, {"main": (names, art["main"][1], routers)}))
    routing = {f"{k} vs {other}": mcnemar(ok[other], ok[k])
               for k in ok if k.startswith("D6") for other in (k.replace("D6", "D5"), k.replace("D6", "D4")) if other in ok}
    info = dict(backbone=backbone, rows=rows, routing_lost_won_p=routing, layers=names,
                scores=[s.to_dict() for s in sorted(scores, key=lambda s: s.layer_index)])
    json.dump(info, open(out / "accuracy.json", "w"), indent=1)
    print(f"[{backbone}] routing (lost, won, p): {routing}")
    print(f"[{backbone}] finished {time.time() - t0:.0f}s", flush=True)


def gpu_state():
    q = "utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


def other_gpu_jobs():
    """Foreign CUDA python jobs; timings taken next to one are not valid."""
    import os
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name", "--format=csv,noheader"], capture_output=True, text=True).stdout
    mine = {os.getpid(), os.getppid()}
    return [r for r in out.splitlines() if "python" in r.lower() and int(r.split(",")[0]) not in mine]


def pin_cores(spec):
    """Run on these logical CPUs only, e.g. "0-15". Without this, Windows may put a background job on efficiency cores,
    which launch GPU work about 2.5x slower and so decide the result for small batches."""
    import ctypes
    import os
    first, last = (int(v) for v in spec.split("-"))
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, range(first, last + 1))
        return
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not k.SetProcessAffinityMask(k.GetCurrentProcess(), sum(1 << i for i in range(first, last + 1))):
        raise OSError(f"cannot run on CPUs {spec}: error {ctypes.get_last_error()}")


def stage_latency(backbone):
    foreign = other_gpu_jobs()
    bs = BACKBONES[backbone][1]
    base, art = load_base(backbone), torch.load(OUT / backbone / "artifacts.pt", weights_only=False)
    vx, _ = torch.load(CACHE / "val_0.9.pt")
    vx = vx[torch.randperm(len(vx), generator=torch.Generator().manual_seed(SEED))[:256]]
    dev, rows, before = torch.device("cuda"), [], gpu_state()

    # A. paper protocol: random input, fp32, paper batch size, p50 of 100; three shuffled repeats
    models = {c: build(c, base, art) for c in ("D0", "D1", "D2", "D3", "D5", "D6", "D7")}
    models["narrow50"], models["narrow25"] = narrow(base, 0.5), narrow(base, 0.25)
    rng = random.Random(SEED)
    for rep in range(3):
        for c in rng.sample(list(models), len(models)):
            r = measure_latency(models[c], (bs, 3, 224, 224), dev)
            rows.append(dict(part="paper", cfg=c, rep=rep, bs=bs, dtype="fp32", p50=r["latency_p50_ms"], p95=r["latency_p95_ms"]))

    # B. real images, batch sweep, fp32 and fp16
    for dtype in (torch.float32, torch.float16):
        for c in SWEEP:
            m = copy.deepcopy(models[c]).to(dtype)
            for b in (1, 8, 32, 128):
                x, ts = norm(vx[:b], base.pretrained_cfg["mean"], base.pretrained_cfg["std"], dtype), []
                with torch.no_grad():
                    for i in range(30):
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        m(x)
                        torch.cuda.synchronize()
                        if i >= 10:
                            ts.append(1e3 * (time.perf_counter() - t))
                rows.append(dict(part="sweep", cfg=c, bs=b, dtype=str(dtype)[6:], p50=float(np.median(ts)), p95=float(np.percentile(ts, 95))))
    foreign += other_gpu_jobs()
    info = dict(backbone=backbone, valid=not foreign, foreign_jobs=foreign, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                gpu_before=before, gpu_after=gpu_state(), rows=rows)
    json.dump(info, open(OUT / backbone / "latency.json", "w"), indent=1)
    print("VALID" if not foreign else f"INVALID, GPU shared with {foreign}")
    print("GPU before:", before, "| after:", info["gpu_after"])
    for c in models:
        v = [r["p50"] for r in rows if r["part"] == "paper" and r["cfg"] == c]
        print(f"{backbone} bs={bs} {c:10s} p50 {np.median(v):7.2f} ms  (repeats {min(v):.2f}-{max(v):.2f})")
    for dt in ("float32", "float16"):
        for c in SWEEP:
            print(backbone, dt, f"{c:10s}", {r["bs"]: round(r["p50"], 2) for r in rows if r["part"] == "sweep" and r["cfg"] == c and r["dtype"] == dt})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cache", "accuracy", "latency"))
    ap.add_argument("--backbone", choices=list(BACKBONES), default="deit_small")
    ap.add_argument("--cores", help='logical CPUs for timing, e.g. "0-15" for the performance cores of an i7-14700')
    a = ap.parse_args()
    if a.cores:
        pin_cores(a.cores)
    stage_cache() if a.stage == "cache" else {"accuracy": stage_accuracy, "latency": stage_latency}[a.stage](a.backbone)
