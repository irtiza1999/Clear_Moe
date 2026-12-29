"""Paired class-coverage experiments with frozen ImageNet classifiers.

python -m experiments.calibration_bias --backbones deit_tiny deit_small
python -m experiments.calibration_bias --dataset imagenet --root data/imagenet --check
"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import timm
import torch
from timm.data import ImageNetInfo, create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from clear_moe.calibration import collect_activations, validate_imagenet_split
from clear_moe.extraction import extract_experts
from clear_moe.metrics import IMAGENETTE_TO_IMAGENET
from clear_moe.models import get_ffn_layers, replace_ffn_with_moe
from clear_moe.moe_builder import build_moe_modules_from_expertized
from clear_moe.router import RandomRouter, fit_all_routers
from experiments.gpu_comparison import BACKBONES, CFG, set_seed


def check_classes(dataset, train, val):
    if dataset == "imagenet":
        if train is not None:
            validate_imagenet_split(train, "train")
        validate_imagenet_split(val, "val")
        return np.arange(1000)
    canonical = ImageNetInfo().label_names()
    ids = list(IMAGENETTE_TO_IMAGENET.values())
    expected = [canonical[i] for i in ids]
    if (train is not None and train.classes != expected) or val.classes != expected:
        raise ValueError(f"Expected {len(ids)} canonical {dataset} synset folders in both train and val")
    return np.array(ids)


def splits(targets, seed, n, coverage):
    """Select train indices only. Pair complementary halves or vary the class budget."""
    y = np.asarray(targets)
    classes = np.unique(y)
    order = np.random.default_rng(seed).permutation(classes)
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed)).numpy()
    if coverage == "halves":
        if seed == 42:  # reproduce the original pilot's class partition
            order = classes
        for name, group in zip(("a", "b"), np.array_split(order, 2)):
            idx = perm[np.isin(y[perm], group)][:n]
            if len(idx) != n or len(np.unique(y[idx])) != len(group):
                raise ValueError("Insufficient calibration images for both halves and all their classes")
            yield name, idx
    elif coverage == "random":
        if n > len(y):
            raise ValueError("Calibration budget exceeds available images")
        yield "random", perm[:n]
    else:
        k = int(coverage)
        if not 0 < k <= len(classes) or n % k:
            raise ValueError("Class budget must be available and divide the calibration size")
        rng = np.random.default_rng(seed)
        chosen = np.sort(order[:k])
        pool = perm[np.isin(y[perm], chosen)]
        groups = np.split(pool[np.argsort(y[pool], kind="stable")], np.cumsum(
            np.bincount(y[pool])[chosen])[:-1])
        idx = np.concatenate([g[:n // k] for g in groups])
        if len(idx) != n:
            raise ValueError("Too few images for balanced calibration")
        yield f"k{k}", rng.permutation(idx)


@torch.no_grad()
def predict(model, batches, device):
    predictions = []
    for x, _ in batches:
        logits = model(x.to(device))
        if logits.shape != (len(x), 1000) or not torch.isfinite(logits).all():
            raise ValueError("Expected finite ImageNet-1K logits")
        predictions.append(logits.topk(5).indices.cpu())
    return torch.cat(predictions).numpy().astype(np.int16)


def save(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def convert(base, names, acts, rank, method, seed):
    set_seed(seed)
    # The activations already reside on CPU. Avoid hundreds of tiny CUDA
    # transfers and synchronizations during router training.
    experts = {name: extract_experts(base, name, acts[name], num_experts=4,
                                    shared_basis_rank=rank, seed=seed,
                                    random_grouping=method == "D4") for name in names}
    if method == "D4":
        routers = {name: RandomRouter(4) for name in names}
    else:
        routers = fit_all_routers(base, experts, acts, CFG, torch.device("cpu"))
    modules = build_moe_modules_from_expertized(experts, routers, base, CFG)
    if set(modules) != set(names):
        raise RuntimeError("Incomplete layer conversion")
    return replace_ffn_with_moe(copy.deepcopy(base), names, modules).eval()


def run(args, backbone, train, val, ids):
    device = torch.device(args.device)
    base = timm.create_model(BACKBONES[backbone][0], pretrained=True).eval().to(device)
    cfg = resolve_model_data_config(base)
    val.transform = create_transform(**cfg, is_training=False)
    if train is not None:
        train.transform = val.transform
    layers = get_ffn_layers(base, CFG)
    names = [l.name for l in layers[-6:]]
    d = layers[0].hidden_dim
    dest = args.output / args.dataset / backbone / f"n{args.n}"
    dest.mkdir(parents=True, exist_ok=True)
    target = ids[val.targets]
    image_ids = np.array([Path(p).relative_to(val.root).as_posix() for p, _ in val.samples])
    meta = dict(dataset=args.dataset, backbone=backbone, checkpoint=base.pretrained_cfg.get("hf_hub_id"),
                transform=cfg, layers=names, batch=args.batch, torch=str(torch.__version__),
                timm=timm.__version__, device=str(device), router=CFG["router"], protocol=1)
    signature = json.dumps(meta, sort_keys=True)
    batches = DataLoader(val, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                         persistent_workers=args.workers > 0)
    dense_path = dest / "dense.npz"
    if dense_path.exists():
        with np.load(dense_path) as old:
            if (old["meta"].item() != signature or not np.array_equal(old["images"], image_ids)
                    or not np.array_equal(old["target"], target)):
                raise ValueError("Incompatible run metadata or validation set. Choose a fresh --output.")
            dense = old["top5"]
    else:
        dense = None
    # Full ImageNet is always streamed. Cache only small Imagenette batches.
    if args.dataset == "imagenette":
        batches = list(batches)
    if dense is None:
        dense = predict(base, batches, device)
        save(dense_path, meta=signature, images=image_ids, target=target, top5=dense)
    print(backbone, "dense top1/top5", 100 * (dense[:, 0] == target).mean(),
          100 * (dense == target[:, None]).any(1).mean(), flush=True)
    if args.dense_only:
        return
    for seed in args.seeds:
        for coverage in args.coverage:
            for fold, idx in splits(train.targets, seed, args.n, coverage):
                prefix = f"s{seed}_{fold}"
                files = np.array([Path(train.samples[i][0]).relative_to(train.root).as_posix() for i in idx])
                seen = np.unique(ids[np.asarray(train.targets)[idx]])
                acts = None
                for level in args.ranks:
                    rank = d // (12 if level == "small" else 2)
                    for method in args.methods:
                        path = dest / f"{prefix}_{level}_{method}.npz"
                        if path.exists():
                            with np.load(path) as old:
                                if old["meta"].item() != signature or not np.array_equal(files, old["calibration"]):
                                    raise ValueError(f"Calibration or metadata changed for {path}")
                            continue
                        start = time.monotonic()
                        if acts is None:
                            calib = DataLoader(Subset(train, idx.tolist()), batch_size=args.batch)
                            acts = collect_activations(base, calib, names, device)
                        model = convert(base, names, acts, rank, method, seed).to(device)
                        set_seed(seed)
                        top5 = predict(model, batches, device)
                        del model
                        save(path, meta=signature, seed=seed, fold=fold, rank=rank, level=level,
                             method=method, calibration=files, seen=seen, top5=top5)
                        print(backbone, path.stem, "top1", round(100 * (top5[:, 0] == target).mean(), 3),
                              f"{time.monotonic()-start:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["imagenette", "imagenet"], default="imagenette")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--output", type=Path, default=Path("outputs/calibration_bias"))
    ap.add_argument("--backbones", nargs="+", choices=BACKBONES, default=["deit_tiny", "deit_small"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--methods", nargs="+", choices=["D4", "D6"], default=["D6", "D4"])
    ap.add_argument("--ranks", nargs="+", choices=["default", "small"], default=["small"])
    ap.add_argument("--coverage", nargs="+", help="halves, random, or balanced class counts")
    ap.add_argument("--n", type=int)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--check", action="store_true", help="Validate data and splits without loading weights")
    ap.add_argument("--dense-only", action="store_true", help="Only the validation split is required")
    ap.add_argument("--prepare-archives", action="store_true",
                    help="Extract local official ILSVRC 2012 archives with torchvision before use")
    args = ap.parse_args()
    full = args.dataset == "imagenet"
    if args.n is None:
        args.n = 200 if full else 100
    if args.n < 1 or args.batch < 1:
        ap.error("n and batch must be positive")
    args.coverage = args.coverage or (["random", "10", "50", "200"] if full else ["halves"])
    root = args.root or Path(os.getenv("IMAGENET_ROOT", "data/imagenet") if full else "data/imagenette2-320")
    required = ("val",) if args.dense_only else ("val", "train")
    if args.prepare_archives:
        if not full:
            ap.error("--prepare-archives requires --dataset imagenet")
        from torchvision.datasets import ImageNet
        for split in required:
            if not (root / split).is_dir():
                ImageNet(str(root), split=split)
    for split in required:
        if not (root / split).is_dir():
            ap.error(f"Missing {args.dataset} {root / split}. Supply --root with {split}/<synset> folders.")
    try:
        val = ImageFolder(root / "val")
        train = None if args.dense_only else ImageFolder(root / "train")
        ids = check_classes(args.dataset, train, val)
    except (FileNotFoundError, ValueError) as error:
        ap.error(str(error))
    print(args.dataset, len(train) if train else 0, "train,", len(val), "val,", len(ids), "classes", flush=True)
    if args.check and train is not None:
        for seed in args.seeds:
            for coverage in args.coverage:
                for fold, idx in splits(train.targets, seed, args.n, coverage):
                    print(seed, fold, len(idx), "images", len(np.unique(np.asarray(train.targets)[idx])), "classes")
    if args.check:
        return
    for backbone in args.backbones:
        run(args, backbone, train, val, ids)


if __name__ == "__main__":
    main()
