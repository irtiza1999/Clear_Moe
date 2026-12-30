"""
Runs behind the paper's sensitivity, layer-policy and cross-backbone tables.

  python -m experiments.paper_tables policies|sweeps|calib       # DeiT-S, may run in parallel
  python -m experiments.paper_tables backbone --backbone vit_small
  python -m experiments.paper_tables bias --backbone vit_small   # calibrate on 5 classes, test on the other 5
  python -m experiments.paper_tables timing                      # last, needs the GPU to itself

Needs `python -m experiments.gpu_comparison cache` first; timing also needs its `accuracy --backbone deit_small`.
Results go to outputs/paper_tables/*.json.
"""
import argparse
import gc
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from clear_moe.baselines import extract_svd_only
from clear_moe.calibration import collect_activations
from clear_moe.extraction import _detect_activation, _get_ffn_weights, _get_module, extract_all_experts
from clear_moe.metrics import IMAGENETTE_TO_IMAGENET, count_active_params, measure_latency
from clear_moe.models import get_ffn_layers, replace_ffn_with_moe
from clear_moe.moe_builder import build_moe_modules_from_expertized
from clear_moe.router import RandomRouter, compute_routing_stats, fit_all_routers
from clear_moe.scoring import score_layers, select_layers
from experiments.gpu_comparison import (
    BACKBONES, CACHE, CFG, DATA, OUT as MAIN_OUT, _raw_transform, build, load_base, mcnemar, norm, other_gpu_jobs, pin_cores, predict, set_seed,
)
from experiments.run_layer_ablation import LAYER_POLICIES, apply_random_layer_selection

import copy
from pathlib import Path

OUT = Path("outputs/paper_tables")
DEV = torch.device("cuda")
RANKS = (16, 32, 64, 96, 128, 192, 256)


class Setup:
    """A backbone, the validation set, and calibration data for one (size, seed)."""

    def __init__(self, backbone):
        torch.cuda.set_per_process_memory_fraction(0.12)
        self.backbone, self.base = backbone, load_base(backbone)
        pc = self.base.pretrained_cfg
        self.stats = dict(mean=pc["mean"], std=pc["std"])
        self.vx, vy = torch.load(CACHE / "val_0.9.pt")
        self.label = vy
        self.y = torch.tensor([IMAGENETTE_TO_IMAGENET[int(t)] for t in vy])
        self.infos = get_ffn_layers(self.base, CFG)
        self.dense = self.correct(self.base)
        self.train = ImageFolder(str(DATA / "train"), transform=_raw_transform(0.9))

    def correct(self, model):
        gc.collect()
        torch.cuda.empty_cache()
        return predict(model, self.vx, **self.stats).argmax(1) == self.y

    def calibrate(self, n=200, seed=42, classes=None):
        set_seed(seed)
        self.seed = seed
        idx = torch.randperm(len(self.train), generator=torch.Generator().manual_seed(seed))
        if classes is not None:
            idx = idx[torch.isin(torch.tensor(self.train.targets)[idx], torch.tensor(classes))]
        idx = idx[:n].tolist()
        x, y = (torch.cat(v) for v in zip(*DataLoader(Subset(self.train, idx), batch_size=50, num_workers=4)))
        bs = BACKBONES[self.backbone][1]
        calib = [(norm(a, **self.stats), b) for a, b in zip(x.split(bs), y.split(bs))]
        self.acts = collect_activations(self.base, calib, [i.name for i in self.infos], DEV)
        self.scores = score_layers(self.acts, self.base, self.infos, DEV, calib)

    def pick(self, strategy="score_top_k"):
        k = len(self.infos) // 2
        return [copy.copy(s) for s in select_layers(self.scores, strategy, top_k=k, total_layers=len(self.infos)) if s.selected]

    def extract(self, layers, experts=4, **kw):
        return extract_all_experts(self.base, layers, self.acts, num_experts=experts, device=DEV, seed=self.seed, **kw)

    def routers(self, exp, kind="linear"):
        return fit_all_routers(self.base, exp, self.acts, {**CFG, "router": {**CFG["router"], "type": kind}}, DEV)

    def model(self, modules):
        return replace_ffn_with_moe(copy.deepcopy(self.base), list(modules), modules).cuda().eval()

    def moe(self, exp, routers):
        return build_moe_modules_from_expertized(exp, {n: copy.deepcopy(routers[n]) for n in exp}, self.base, CFG)

    def basis_only(self, names, rank=None):
        out = {}
        for n in names:
            ffn = _get_module(self.base, n)
            w1, b1, w2, b2 = _get_ffn_weights(ffn)
            out[n] = extract_svd_only(w1, b1, w2, rank or min(w2.shape) // 2, _detect_activation(ffn), b2)
        return out

    def result(self, label, modules, exp=None, routers=None, versus=None, save=None, **extra):
        if save:
            torch.save({n: m.cpu() for n, m in modules.items()}, OUT / f"modules_{save}.pt")
        model = self.model(modules)
        ok = self.correct(model)
        pct = lambda v: 100 * v.float().mean().item()  # noqa: E731
        lost, won, p = mcnemar(self.dense, ok)
        row = dict(label=label, seed=self.seed, top1=pct(ok), delta=pct(ok) - pct(self.dense), lost=lost, won=won, p=p,
                   layers=sorted(int(n.split(".")[1]) for n in modules), active_params=count_active_params(model)["active_params"], **extra)
        if routers:
            stats = {n: compute_routing_stats(routers[n], self.acts[n], DEV) for n in exp}
            acc = []
            for n in exp:
                with torch.no_grad():
                    pred = torch.cat([routers[n](a.cuda())[0].reshape(len(a), -1)[:, 0].cpu() for a in self.acts[n].split(8192)])
                acc.append(float((pred.numpy() == exp[n].cluster_labels).mean()))
            loads = [np.array(s["expert_load_fractions"]) for s in stats.values()]
            row.update(router_acc=float(np.mean(acc)), skew=float(np.mean([s["load_balance_std"] for s in stats.values()])),
                       token_entropy={n: s["mean_entropy"] for n, s in stats.items()},
                       usage_entropy=float(np.mean([-(f[f > 0] * np.log(f[f > 0])).sum() for f in loads])),
                       empty=int(sum((f == 0).sum() for f in loads)), router_params=sum(p.numel() for r in routers.values() for p in r.parameters()))
        if versus is not None:
            row["lost_won_p_vs_D4"] = mcnemar(versus, ok)
        self.rows.append(row)
        print(self.backbone, {k: v for k, v in row.items() if k != "token_entropy"}, flush=True)
        return ok

    def save(self, name):
        info = dict(backbone=self.backbone, dense_top1=100 * self.dense.float().mean().item(), rows=self.rows)
        json.dump(info, open(OUT / f"{name}.json", "w"), indent=1)

    rows = None


def triple(s, layers, tag, rank=None, experts=4, save=None):
    """D4 (unspecialised experts), D5 (random routing) and D6 (learned routing) at the same cost."""
    names = [l.name for l in layers]
    kw = dict(shared_basis_rank=rank, experts=experts)
    plain = s.extract(layers, random_grouping=True, **kw)
    d4 = s.result(f"D4 {tag}", s.moe(plain, {n: RandomRouter(experts) for n in names}))
    exp = s.extract(layers, **kw)
    err = float(np.mean([e.reconstruction_error for e in exp.values()]))
    s.result(f"D5 {tag}", s.moe(exp, {n: RandomRouter(experts) for n in names}), versus=d4)
    r = s.routers(exp)
    s.result(f"D6 {tag}", s.moe(exp, r), exp, r, versus=d4, save=save, recon_err=err)
    return exp, d4


def policies(s):
    s.calibrate()
    s.scores_out = [x.to_dict() for x in sorted(s.scores, key=lambda x: x.layer_index)]
    json.dump(s.scores_out, open(OUT / "layer_scores.json", "w"), indent=1)
    for pid, spec in LAYER_POLICIES.items():
        if pid == "L0":
            continue
        for seed in (42, 123, 456) if pid == "L1" else (None,):
            sel = ([copy.copy(x) for x in apply_random_layer_selection(s.scores, 6, seed) if x.selected] if seed else s.pick(spec["strategy"]))
            exp = s.extract(sel)
            r = s.routers(exp)
            s.result(pid + (f" s{seed}" if seed else ""), s.moe(exp, r), exp, r)
            exp = s.extract(sel, shared_basis_rank=32)
            r = s.routers(exp)
            s.result(pid + (f" s{seed}" if seed else "") + " r=32", s.moe(exp, r), exp, r)


def sweeps(s):
    s.calibrate()
    layers = s.pick()
    names = [l.name for l in layers]
    for rank in RANKS:
        s.result(f"D1 r={rank}", s.basis_only(names, rank))
        exp, d4 = triple(s, layers, f"r={rank}", rank=rank, save=f"r{rank}")
        if rank in (32, 192):
            for kind in ("mlp", "adaptive"):
                r = s.routers(exp, kind)
                s.result(f"D6 r={rank} {kind}", s.moe(exp, r), exp, r, versus=d4, save=f"r{rank}_{kind}")
    for e in (2, 8, 16):
        triple(s, layers, f"E={e}", experts=e, save=f"E{e}")
        triple(s, layers, f"E={e} r=32", experts=e, rank=32)


def calib(s):
    for n, subsets in ((50, 3), (100, 3), (200, 2), (500, 1)):
        for i in range(subsets):
            s.calibrate(n, 42 + 1000 * i)
            for rank in (None, 32):
                exp = s.extract(s.pick(), shared_basis_rank=rank)
                r = s.routers(exp)
                s.result(f"N={n} r={rank or 192}", s.moe(exp, r), exp, r, n=n)


def backbone(s):
    for seed in (42, 123, 456):
        s.calibrate(200, seed)
        layers = s.pick()
        small = s.infos[0].hidden_dim // 12
        for tag, rank in (("default", None), ("small", small)):
            s.result(f"D1 {tag}", s.basis_only([l.name for l in layers], rank))
            triple(s, layers, tag, rank=rank)


def bias(s):
    """Change from dense on test classes that were, and were not, among the calibration classes (100 images each time)."""
    diffs = {}
    for classes in (list(range(5)), list(range(5, 10)), None):
        s.calibrate(100, classes=classes)
        seen = torch.isin(s.label, torch.tensor(classes)) if classes else None
        for layers, strategy in (("composite", "score_top_k"), ("last6", "last_half")):
            sel = s.pick(strategy)
            names = [x.name for x in sel]
            for tag, rank in (("default", None), ("small", s.infos[0].hidden_dim // 12)):
                models = {"D1": s.basis_only(names, rank)}
                plain = s.extract(sel, random_grouping=True, shared_basis_rank=rank)
                models["D4"] = s.moe(plain, {n: RandomRouter(4) for n in names})
                exp = s.extract(sel, shared_basis_rank=rank)
                models["D6"] = s.moe(exp, s.routers(exp))
                for cfg, modules in models.items():
                    d = s.correct(s.model(modules)).float() - s.dense.float()
                    row = diffs.setdefault(f"{cfg} {tag} {layers}", {"seen": [], "unseen": [], "all_classes": []})
                    if classes is None:
                        row["all_classes"].append(d)
                    else:
                        row["seen"].append(d[seen])
                        row["unseen"].append(d[~seen])
        print("calibrated on", classes or "all classes", flush=True)
    for label, parts in diffs.items():
        s.rows.append(dict(label=label, **{k: 100 * torch.cat(v).mean().item() for k, v in parts.items()}))
        print(s.backbone, s.rows[-1], flush=True)


def timing():
    """
    p50 of the saved DeiT-S models: paper protocol (batch 8) and batch 128, fp32, three shuffled repeats.

    Desktop graphics can slow the GPU for a few seconds. Each measurement is therefore bracketed by two runs of the
    dense model, and repeated if either is more than 5% slower than the fastest dense run.
    """
    foreign = other_gpu_jobs()
    base = load_base("deit_small")
    art = torch.load(MAIN_OUT / "deit_small" / "artifacts.pt", weights_only=False)
    models = {c: build(c, base, art) for c in ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8")}
    for f in sorted(OUT.glob("modules_*.pt")):
        mods = torch.load(f, weights_only=False)
        models[f.stem[8:]] = replace_ffn_with_moe(copy.deepcopy(base), list(mods), mods).cuda().eval()
    x = torch.randn(128, 3, 224, 224, device=DEV)

    @torch.no_grad()
    def batch128(model, n):
        ts = []
        for _ in range(n + 1):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ts.append(1e3 * (time.perf_counter() - t))
        return float(np.median(ts[1:]))

    for m in models.values():  # warm-up, and the undisturbed dense time
        batch128(m, 1)
    best = min(batch128(models["D0"], 5) for _ in range(5))
    res, rng, retries = {c: {8: [], 128: []} for c in models}, random.Random(0), 0
    for _ in range(3):
        for c in rng.sample(list(models), len(models)):
            for _ in range(20):
                before = batch128(models["D0"], 3)
                b8, b128 = measure_latency(models[c], (8, 3, 224, 224), DEV)["latency_p50_ms"], batch128(models[c], 10)
                after = batch128(models["D0"], 3)
                best = min(best, before, after)
                if max(before, after) < 1.05 * best:
                    break
                retries += 1
                time.sleep(1)
            else:
                raise RuntimeError("The GPU never stayed undisturbed; close other GPU programs and run again")
            res[c][8].append(b8)
            res[c][128].append(b128)
    foreign += other_gpu_jobs()
    json.dump(dict(valid=not foreign, foreign=foreign, retries=retries, dense_best_b128=best, p50_ms=res), open(OUT / "timing.json", "w"), indent=1)
    print("VALID" if not foreign else f"INVALID {foreign}", f"retries {retries}, undisturbed dense {best:.2f} ms")
    for c, r in res.items():
        print(f"{c:15s} b8 {np.median(r[8]):6.2f} ({min(r[8]):.2f}-{max(r[8]):.2f})  b128 {np.median(r[128]):6.2f} ({min(r[128]):.2f}-{max(r[128]):.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=("policies", "sweeps", "calib", "backbone", "bias", "timing"))
    ap.add_argument("--backbone", choices=list(BACKBONES), default="deit_small")
    ap.add_argument("--cores", help='logical CPUs for timing, e.g. "0-15" for the performance cores of an i7-14700')
    a = ap.parse_args()
    if a.cores:
        pin_cores(a.cores)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.study == "timing":
        timing()
    else:
        t0, s = time.time(), Setup(a.backbone)
        s.rows = []
        dict(policies=policies, sweeps=sweeps, calib=calib, backbone=backbone, bias=bias)[a.study](s)
        s.save(f"{a.study}_{a.backbone}" if a.study in ("backbone", "bias") else a.study)
        print(f"finished {time.time() - t0:.0f}s")
