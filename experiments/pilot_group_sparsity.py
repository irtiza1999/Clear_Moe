"""
Feasibility pilot: can a frozen ViT FFN skip neurons per token without training?

Neurons are split into G equal-size groups by co-activation on the 200 calibration images.
For each token only the k groups with the largest contribution are kept.
  oracle  contribution ||W2_g z_g|| computed exactly (upper bound, saves nothing)
  ridge   contribution predicted from the FFN input by closed-form ridge regression (deployable, no SGD)
  static  the same k groups for every token (plain pruning; what routing has to beat)

  python -m experiments.pilot_group_sparsity --backbone deit_small
"""
import argparse
import json

import torch
import torch.nn as nn

from clear_moe.metrics import IMAGENETTE_TO_IMAGENET
from clear_moe.models import get_ffn_layers
from experiments.gpu_comparison import BACKBONES, CACHE, CFG, OUT, load_base, norm


def balanced_groups(z, G):
    """Recursive median split along the main co-activation direction: G equal groups (G a power of two)."""
    a = z.T / (z.T.norm(dim=1, keepdim=True) + 1e-6)
    parts = [torch.arange(a.shape[0], device=z.device)]
    while len(parts) < G:
        nxt = []
        for p in parts:
            sub = a[p] - a[p].mean(0)
            order = (sub @ torch.pca_lowrank(sub, q=2)[2][:, 0]).argsort()
            nxt += [p[order[: len(p) // 2]], p[order[len(p) // 2:]]]
        parts = nxt
    return torch.stack(parts)


class GroupSparseFFN(nn.Module):
    def __init__(self, ffn, x, G):
        super().__init__()
        self.fc1, self.fc2, self.act, self.G = ffn.fc1, ffn.fc2, ffn.act, G
        z = self.act(self.fc1(x))
        self.groups = balanced_groups(z[torch.randperm(len(z), device=z.device)[:4096]], G)
        y = torch.cat([self.contrib(c) for c in z.split(2048)])
        self.static = y.pow(2).mean(0)
        X = torch.cat([x, torch.ones_like(x[:, :1])], 1).double()
        A = X.T @ X
        A += 1e-3 * A.diagonal().mean() * torch.eye(len(A), device=A.device)
        self.W = torch.linalg.solve(A, X.T @ y.double()).float()
        self.mode, self.k = "dense", G

    def contrib(self, z):
        return torch.stack([(z[:, g] @ self.fc2.weight[:, g].T).norm(dim=1) for g in self.groups], 1)

    def forward(self, x):
        shape, x = x.shape, x.reshape(-1, x.shape[-1])
        z = self.act(self.fc1(x))
        if self.mode != "dense":
            s = {"oracle": lambda: self.contrib(z), "ridge": lambda: x @ self.W[:-1] + self.W[-1],
                 "static": lambda: self.static.expand(len(x), -1)}[self.mode]()
            keep = torch.zeros_like(s).scatter_(1, s.topk(self.k, 1).indices, 1.0)
            m = torch.empty_like(z)
            m[:, self.groups.reshape(-1)] = keep.repeat_interleave(self.groups.shape[1], 1)
            z = z * m
        return self.fc2(z).reshape(shape)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=list(BACKBONES), default="deit_small")
    ap.add_argument("--groups", type=int, default=16)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(0.15)  # at most ~2.4 GB: safe next to another job
    base = load_base(a.backbone)
    pc = base.pretrained_cfg
    pre = lambda t: norm(t, pc["mean"], pc["std"])  # noqa: E731
    (cx, _), (vx, vy) = torch.load(CACHE / "calib_0.9.pt"), torch.load(CACHE / "val_0.9.pt")
    y = torch.tensor([IMAGENETTE_TO_IMAGENET[int(t)] for t in vy])
    infos = get_ffn_layers(base, CFG)
    acts, hooks = {i.name: [] for i in infos}, []
    for i in infos:
        hooks.append(i.module.register_forward_hook(lambda m, inp, o, n=i.name: acts[n].append(inp[0].flatten(0, 1).cpu())))
    for b in cx.split(32):
        base(pre(b))
    [h.remove() for h in hooks]
    mods = []
    for i in infos:
        x = torch.cat(acts[i.name])
        m = GroupSparseFFN(i.module, x[torch.randperm(len(x))[:12000]].cuda(), a.groups)
        setattr(base.get_submodule(i.parent_name), "mlp", m)
        mods.append(m)
    acc = lambda: 100 * (torch.cat([base(pre(b)).argmax(1).cpu() for b in vx.split(64)]) == y).float().mean().item()  # noqa: E731
    rows = [dict(layers="-", mode="dense", kept=1.0, top1=acc())]
    print(a.backbone, rows[0], flush=True)
    for tag, sel in (("last6", mods[6:]), ("all12", mods)):
        for k in (a.groups // 2, a.groups // 4, a.groups // 8):
            for mode in ("oracle", "ridge", "static"):
                for m in mods:
                    m.mode, m.k = "dense", a.groups
                for m in sel:
                    m.mode, m.k = mode, k
                rows.append(dict(layers=tag, mode=mode, kept=k / a.groups, top1=acc()))
                rows[-1]["delta"] = rows[-1]["top1"] - rows[0]["top1"]
                print(a.backbone, {q: round(v, 3) if isinstance(v, float) else v for q, v in rows[-1].items()}, flush=True)
    json.dump(rows, open(OUT / a.backbone / f"pilot_groups{a.groups}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
