"""
Segmentation experiment: ADE20K with SegFormer-B0-ADE.

Evaluates dense baseline and CLEAR-MoE on ADE20K-150 using
nvidia/segformer-b0-finetuned-ade-512-512 + scene_parse_150.

HuggingFace SegformerImageProcessor handles:
  - Resize to 512×512
  - ImageNet normalisation
  - Label shift: ADE20K labels 1-150 → 0-149; 0 → ignore_index=255

Model output: 150 logits (0-indexed), ignore_index=255.

Usage:
    python experiments/run_segmentation.py --num_calib 200 --num_val 500
"""

import argparse
import json
import logging
import sys
import os
import time
from pathlib import Path

# Insert project root AFTER stdlib/site-packages so HuggingFace 'datasets'
# package is found before the local 'datasets/' directory in this repo.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.append(_PROJECT_ROOT)  # append, not prepend

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

NUM_CLASSES = 150
IGNORE_INDEX = 255
MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
DATASET_ID = "scene_parse_150"
OUTPUT_DIR = Path("outputs/segmentation")

# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────

class ADE20KDataset(torch.utils.data.Dataset):
    """
    Wraps HuggingFace scene_parse_150 (ADE20K) and applies SegFormer processor.

    Processor does_reduce_labels=True shifts:
        label 0 (background/ignore) → 255
        labels 1-150               → 0-149
    So model output and label space are both 0-indexed 0-149, ignore=255.
    """

    def __init__(self, hf_dataset, processor):
        self.hf_dataset = hf_dataset
        self.processor = processor

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        image = item["image"].convert("RGB")
        annotation = item["annotation"]

        encoding = self.processor(
            images=image,
            segmentation_maps=annotation,
            return_tensors="pt",
        )
        pixel_values = encoding["pixel_values"].squeeze(0)
        labels = encoding["labels"].squeeze(0)  # (H/4, W/4) or (512, 512)
        return pixel_values, labels


def _try_load_hf_dataset(split: str):
    """Try multiple HuggingFace ADE20K sources (datasets 4.x dropped script-based loaders)."""
    from datasets import load_dataset

    # Newer Parquet-backed sources that don't use loading scripts
    candidates = [
        dict(path="scene_parse_150",      split=split),
        dict(path="lmms-lab/ADE20K",      split=split),
        dict(path="zhangjunwp3/ade20k",   split=split),
    ]
    for kwargs in candidates:
        try:
            logger.info(f"Trying dataset source: {kwargs['path']} split={split}...")
            ds = load_dataset(**kwargs)
            logger.info(f"Loaded {len(ds)} images from {kwargs['path']}")
            return ds
        except Exception as e:
            logger.warning(f"  Failed: {e}")

    return None


def get_dataloaders(num_calib: int, num_val: int, processor, batch_size: int = 2):
    train_hf = _try_load_hf_dataset("train")
    val_hf   = _try_load_hf_dataset("validation")

    if train_hf is None or val_hf is None:
        raise RuntimeError(
            "Could not load ADE20K from HuggingFace. "
            "The 'scene_parse_150' dataset requires a loading script which is no longer "
            "supported in datasets>=4.0. Options:\n"
            "  1. pip install 'datasets<4.0' (e.g. datasets==2.21.0)\n"
            "  2. Download ADE20K manually: \n"
            "     curl -O http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip\n"
            "     unzip ADEChallengeData2016.zip -d data/ade20k\n"
            "     Then rerun with --ade20k_dir data/ade20k/ADEChallengeData2016\n"
            "  3. Use Cityscapes: download from https://www.cityscapes-dataset.com\n"
            "     and rerun with --cityscapes_dir data/cityscapes"
        )

    # Reproducible calibration subset from training set
    rng = np.random.RandomState(42)
    calib_idx = rng.choice(len(train_hf), size=min(num_calib, len(train_hf)), replace=False).tolist()
    calib_subset = train_hf.select(calib_idx)

    # Validation subset
    val_idx = list(range(min(num_val, len(val_hf))))
    val_subset = val_hf.select(val_idx)

    calib_ds = ADE20KDataset(calib_subset, processor)
    val_ds   = ADE20KDataset(val_subset,   processor)

    calib_loader = DataLoader(calib_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(f"Calibration: {len(calib_ds)} images | Val: {len(val_ds)} images")
    return calib_loader, val_loader


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_segmentation(model, dataloader, device, label_dtype=torch.long):
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)

    for pixel_values, labels in tqdm(dataloader, desc="Segmentation eval"):
        pixel_values = pixel_values.to(device)

        out = model(pixel_values=pixel_values)
        logits = out.logits  # (B, 150, H/4, W/4)

        # Upsample to label resolution
        if logits.shape[-2:] != labels.shape[-2:]:
            logits = F.interpolate(
                logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
            )

        preds = logits.argmax(dim=1).cpu()  # (B, H, W)

        for pred, target in zip(preds, labels):
            valid = (target != IGNORE_INDEX) & (target >= 0) & (target < NUM_CLASSES)
            p = pred[valid].long()
            t = target[valid].long()
            combined = NUM_CLASSES * t + p
            counts = torch.bincount(combined, minlength=NUM_CLASSES * NUM_CLASSES)
            confusion += counts.reshape(NUM_CLASSES, NUM_CLASSES)

    intersection = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    valid = union > 0

    per_class_iou = intersection.float() / (union.float() + 1e-8)
    miou = per_class_iou[valid].mean().item() * 100

    per_class_acc = intersection.float() / (confusion.sum(1).float() + 1e-8)
    mean_acc = per_class_acc[valid].mean().item() * 100

    return {
        "miou": round(miou, 4),
        "mean_accuracy": round(mean_acc, 4),
        "num_valid_classes": valid.sum().item(),
    }


@torch.no_grad()
def measure_latency(model, device, input_shape=(1, 3, 512, 512), warmup=10, iters=50):
    model.eval()
    dummy = torch.randn(*input_shape, device=device)

    for _ in range(warmup):
        _ = model(pixel_values=dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies = []
    for _ in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(pixel_values=dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    return {
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "img_per_sec": round(1000.0 / float(np.percentile(latencies, 50)), 2),
    }


# ──────────────────────────────────────────────────────────────────────────────
# CLEAR-MoE expert extraction (inline, no external config)
# ──────────────────────────────────────────────────────────────────────────────

def get_segformer_ffn_layers(model):
    """
    Return {ffn_name: name of its output projection (fc2)} for all encoder Mix-FFNs.

    Mix-FFNs are recognised by structure (two linears around a depth-wise conv), because
    the attribute names differ between transformers versions (dense1/dense2, fc1/fc2).
    """
    layers = {}
    for name, module in model.named_modules():
        if not hasattr(module, "dwconv") or isinstance(module.dwconv, nn.Conv2d):
            continue
        for proj in ("fc2", "dense2"):
            if isinstance(getattr(module, proj, None), nn.Linear):
                layers[name] = f"{name}.{proj}"
    if not layers:
        raise RuntimeError("No SegFormer Mix-FFN layers found; this model layout is not supported")
    return layers


def capture_inputs(model, module_names, calib_loader, device, max_batches=10, tokens_per_batch=2000):
    """Collect a random subset of the input tokens of the named modules."""
    captured = {n: [] for n in module_names}

    def make_hook(n):
        def hook(m, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            captured[n].append(x[torch.randperm(x.shape[0], device=x.device)[:tokens_per_batch]].float().cpu())
        return hook

    hooks = [model.get_submodule(n).register_forward_pre_hook(make_hook(n)) for n in module_names]
    model.eval()
    try:
        with torch.no_grad():
            for i, (pv, _) in enumerate(calib_loader):
                if i >= max_batches:
                    break
                model(pixel_values=pv.to(device))
    finally:
        for h in hooks:
            h.remove()
    return {n: torch.cat(v) for n, v in captured.items()}


def score_layers(model, calib_loader, device, num_experts=4):
    """
    Score SegFormer FFN blocks using their calibration input activations.
    Returns list of (score, ffn_name) sorted descending.
    """
    from sklearn.metrics import silhouette_score
    from sklearn.cluster import KMeans

    activations = capture_inputs(model, list(get_segformer_ffn_layers(model)), calib_loader, device)
    scores = []
    for name, tokens in activations.items():
        act = tokens.numpy()

        # Sparsity
        sparsity = float((np.abs(act) < 0.01).mean())

        # Clusterability (silhouette, subsample for speed)
        sub = act[np.random.choice(act.shape[0], min(2000, act.shape[0]), replace=False)]
        try:
            sil = float(silhouette_score(sub, KMeans(n_clusters=num_experts, n_init=3, random_state=42).fit_predict(sub)))
        except ValueError:
            sil = 0.0

        # Sensitivity: proxy = activation norm variance (high variance = sensitive)
        norms = np.linalg.norm(act, axis=1)
        sensitivity = min(1.0, float(np.std(norms) / (np.mean(norms) + 1e-8)))

        composite = 0.4 * sparsity + 0.4 * sil - 0.2 * sensitivity
        scores.append((composite, name))
        logger.info(f"  {name}: sp={sparsity:.3f} sil={sil:.3f} se={sensitivity:.3f} → {composite:.3f}")

    scores.sort(reverse=True)
    return scores


class ClearMoELinear(nn.Module):
    """
    Shared-basis MoE replacement for the FFN output projection (fc2).

    output = W_shared z + W_e z + b_e, with e chosen per token by a linear router on z.
    Only fc2 is replaced, so SegFormer's depth-wise conv between fc1 and fc2 is untouched.
    """

    def __init__(self, shared: nn.Module, experts: nn.ModuleList, in_features: int, out_features: int):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.shared = shared
        self.expert_fc2s = experts
        self.router = nn.Linear(in_features, len(experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.reshape(-1, x.shape[-1])
        out = self.shared(z)
        expert_idx = self.router(z).argmax(dim=-1)
        for e, expert in enumerate(self.expert_fc2s):
            rows = (expert_idx == e).nonzero(as_tuple=True)[0]
            if len(rows):
                out.index_add_(0, rows, expert(z[rows]))
        return out.reshape(*x.shape[:-1], -1)


def extract_moe_for_segformer(model, calib_loader, device,
                               num_experts=4, num_layers=4, rank_frac=0.5):
    """
    Replace the FFN output projection of the top-scored SegFormer blocks with shared-basis experts.
    Returns (model, names of the replaced projections).
    """
    from sklearn.cluster import KMeans

    from clear_moe.extraction import fit_cluster_residuals, low_rank_linear

    scores = score_layers(model, calib_loader, device, num_experts=num_experts)
    projections = get_segformer_ffn_layers(model)
    selected = [projections[name] for _, name in scores[:num_layers]]
    logger.info(f"Selected {len(selected)} layers for MoE conversion: {selected}")
    inputs = capture_inputs(model, selected, calib_loader, device)

    for name in selected:
        fc2 = model.get_submodule(name)
        W = fc2.weight.data.float().cpu()  # (out, in)
        bias = fc2.bias.data.float().cpu() if fc2.bias is not None else torch.zeros(W.shape[0])
        z = inputs[name]

        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = max(1, int(min(W.shape) * rank_frac))
        W_res = W - (U[:, :r] * S[:r]) @ Vh[:r]
        labels = KMeans(n_clusters=num_experts, n_init=5, random_state=42).fit_predict(z.numpy())
        fitted = fit_cluster_residuals(W_res, bias, z @ W_res.T, labels, num_experts, max(1, r // 2))

        moe = ClearMoELinear(
            low_rank_linear(U[:, :r] * S[:r], Vh[:r]),
            nn.ModuleList(low_rank_linear(*expert) for expert in fitted),
            W.shape[1], W.shape[0],
        )
        _fit_router(moe.router, z, torch.as_tensor(labels, dtype=torch.long))
        _set_nested_attr(model, name, moe.to(device))
        logger.info(f"  Replaced {name} ({num_experts} experts, shared rank {r})")

    return model, selected


def _fit_router(router: nn.Linear, acts: torch.Tensor, labels: torch.Tensor,
                epochs=5, lr=1e-3):
    """Supervised router training from k-means labels."""
    from torch.utils.data import TensorDataset, DataLoader as DL

    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=0.01)
    ds = DL(TensorDataset(acts, labels), batch_size=256, shuffle=True)
    router.train()
    for _ in range(epochs):
        for xa, ya in ds:
            logits = router(xa)
            loss = F.cross_entropy(logits, ya)
            opt.zero_grad()
            loss.backward()
            opt.step()
    router.eval()


def _set_nested_attr(model: nn.Module, name: str, value: nn.Module):
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], value)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_calib", type=int, default=200)
    parser.add_argument("--num_val",   type=int, default=500)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--num_layers",  type=int, default=4)
    parser.add_argument("--rank_frac",   type=float, default=0.5)
    parser.add_argument("--batch_size",  type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    (OUTPUT_DIR / "summaries").mkdir(parents=True, exist_ok=True)

    # Load model + processor
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    logger.info(f"Loading {MODEL_ID}...")
    processor = SegformerImageProcessor.from_pretrained(MODEL_ID, do_reduce_labels=True)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
    model = model.to(device)
    model.eval()

    # Data
    calib_loader, val_loader = get_dataloaders(
        args.num_calib, args.num_val, processor, batch_size=args.batch_size
    )

    # ── Dense baseline ──
    logger.info("=" * 60)
    logger.info("DENSE BASELINE")
    logger.info("=" * 60)

    dense_seg = evaluate_segmentation(model, val_loader, device)
    dense_lat = measure_latency(model, device)

    dense_results = {
        "model": MODEL_ID,
        "dataset": DATASET_ID,
        "config": "dense",
        "num_val": args.num_val,
        **dense_seg,
        **dense_lat,
    }
    logger.info(f"Dense: mIoU={dense_seg['miou']:.2f}%, mean_acc={dense_seg['mean_accuracy']:.2f}%")
    logger.info(f"Dense latency: p50={dense_lat['p50_ms']}ms, {dense_lat['img_per_sec']} img/s")

    with open(OUTPUT_DIR / "summaries" / "dense_seg_b0.json", "w") as f:
        json.dump(dense_results, f, indent=2)

    # ── CLEAR-MoE extraction ──
    logger.info("=" * 60)
    logger.info(f"CLEAR-MoE EXTRACTION (E={args.num_experts}, layers={args.num_layers})")
    logger.info("=" * 60)

    import copy
    moe_model = copy.deepcopy(model)
    moe_model, replaced_layers = extract_moe_for_segformer(
        moe_model, calib_loader, device,
        num_experts=args.num_experts,
        num_layers=args.num_layers,
        rank_frac=args.rank_frac,
    )
    moe_model.eval()

    # ── MoE evaluation ──
    logger.info("=" * 60)
    logger.info("CLEAR-MoE EVALUATION")
    logger.info("=" * 60)

    moe_seg = evaluate_segmentation(moe_model, val_loader, device)
    moe_lat = measure_latency(moe_model, device)

    delta_miou = moe_seg["miou"] - dense_seg["miou"]

    moe_results = {
        "model": MODEL_ID,
        "dataset": DATASET_ID,
        "config": "clear_moe",
        "num_experts": args.num_experts,
        "num_layers_replaced": len(replaced_layers),
        "replaced_layers": replaced_layers,
        "rank_frac": args.rank_frac,
        **moe_seg,
        **moe_lat,
        "delta_miou": round(delta_miou, 4),
    }
    logger.info(f"MoE: mIoU={moe_seg['miou']:.2f}% (Δ{delta_miou:+.2f}), "
                f"mean_acc={moe_seg['mean_accuracy']:.2f}%")
    logger.info(f"MoE latency: p50={moe_lat['p50_ms']}ms, {moe_lat['img_per_sec']} img/s")

    with open(OUTPUT_DIR / "summaries" / "moe_seg_b0.json", "w") as f:
        json.dump(moe_results, f, indent=2)

    # Summary
    summary = {
        "dense": dense_results,
        "moe": moe_results,
    }
    summary_path = OUTPUT_DIR / "summaries" / "segmentation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\nResults saved to {summary_path}")
    logger.info("\n=== SUMMARY ===")
    logger.info(f"Dense   : mIoU={dense_seg['miou']:.2f}%, mean_acc={dense_seg['mean_accuracy']:.2f}%, "
                f"p50={dense_lat['p50_ms']}ms")
    logger.info(f"MoE(E={args.num_experts}): mIoU={moe_seg['miou']:.2f}%, mean_acc={moe_seg['mean_accuracy']:.2f}%, "
                f"p50={moe_lat['p50_ms']}ms, Δ={delta_miou:+.2f}pp")


if __name__ == "__main__":
    main()
