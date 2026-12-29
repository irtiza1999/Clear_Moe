# CLEAR-MoE

CLEAR-MoE converts the feed-forward (FFN) layers of a frozen, pretrained vision transformer into a mixture of experts. It uses about 200 calibration images and does not update the backbone weights.

**Code:** https://github.com/irtiza1999/Clear_Moe

## How it works

1. **Score** every FFN layer by activation sparsity, clusterability (silhouette) and output sensitivity, and select layers.
2. **Extract** experts. `fc1` is shared. `fc2` becomes a shared truncated-SVD basis plus one low-rank residual expert per token cluster (k-means), fitted in closed form to what the basis misses on that cluster.
3. **Fit a router** that predicts the cluster of each token.
4. **Replace** the FFN. Tokens are grouped by expert, and each group is one matrix multiplication.

## Results

Imagenette validation set (3,925 images), 200 calibration images, seed 42, 4 experts, default ranks (shared basis d/2, experts d/4). Change from dense in percentage points:

| Backbone | Dense top-1 | Shared basis only | Random routing | Learned routing |
|---|---:|---:|---:|---:|
| DeiT-T | 75.87 | -6.55 | -1.45 | -0.51 |
| DeiT-S (last 6 layers) | 87.16 | -2.39 | -0.48 | -0.13 |
| ViT-S | 84.00 | -5.78 | -0.20 | -0.23 |
| DeiT-B | 92.15 | -0.51 | +0.18 | +0.05 |
| ViT-B | 89.45 | -1.20 | -0.08 | -0.03 |

At default ranks a converted FFN needs 0.97x the multiplications of the dense FFN, and the converted model is slower than dense (1.05-1.23x the time at batch 128 on an RTX 4070 Ti SUPER). Smaller ranks save more arithmetic but usually cost accuracy. Those results, the hardware comparison and the next steps are in [report_writing/RTX4070TiS_COMPARISON_AND_PLAN.md](report_writing/RTX4070TiS_COMPARISON_AND_PLAN.md).

> Results produced at or before commit `fdfdb82`, including earlier versions of the paper, are affected by bugs that have since been fixed. The report lists them. The current paper has the corrected results.

## Repository

```
clear_moe/                      library
  calibration.py                data loaders, activation capture
  scoring.py                    layer scores and selection
  extraction.py                 shared basis and residual experts
  router.py                     linear, MLP, adaptive and random routers
  moe_builder.py                MoE FFN module with grouped dispatch
  baselines.py                  SVD-only, disjoint experts, full residual
  metrics.py                    accuracy, latency, active parameters
  models.py                     model loading, preprocessing, layer replacement
experiments/                    one script per experiment
run_multi_model_experiment.py   five-backbone comparison
configs/                        YAML configurations
datasets/                       dataset download scripts
tests/                          regression tests (CPU, no downloads)
report_writing/                 paper sources and hardware report
```

`data/` and `outputs/` are not tracked.

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt pytest
pytest tests -q
```

Install the CUDA build of PyTorch that matches your driver from https://pytorch.org if `pip` gives you a CPU build.

```bash
python datasets/download_imagenette.py --output data   # ~1.4 GB, creates data/imagenette2-320
```

## Experiments

```bash
C=configs/imagenette_deit_s_direct.yaml

python experiments/run_ablation.py --config $C                  # D0-D8, defined in clear_moe/baselines.py
python experiments/run_rank_sweep.py --config $C                # also reports the shared basis on its own
python experiments/run_expert_count.py --config $C
python experiments/run_router_comparison.py --config $C
python experiments/run_layer_ablation.py --config $C
python experiments/run_calibration_sensitivity.py --config $C
python experiments/run_seeds.py --config $C
python experiments/run_dispatch_benchmark.py                    # synthetic tokens, no dataset
python experiments/run_segmentation.py                          # SegFormer-B0 on ADE20K
python run_multi_model_experiment.py                            # five backbones
```

The results in this README come from a faster harness that caches the decoded images:

```bash
python -m experiments.gpu_comparison cache
python -m experiments.gpu_comparison accuracy --backbone deit_small
python -m experiments.gpu_comparison latency  --backbone deit_small   # needs the GPU to itself
```

The paper's sensitivity, layer-policy, calibration and three-seed backbone tables, and its latency columns, come from `experiments/paper_tables.py`. The scripts in `figures/` read its output:

```bash
python -m experiments.paper_tables sweeps        # also: policies, calib
python -m experiments.paper_tables backbone --backbone deit_small
python -m experiments.paper_tables timing        # last, with the GPU to itself
python figures/gen_rank_figure.py
```

The `*_preprocessed*.yaml` configs point to a cleaned dataset that is not in the repository.

## Notes

- **Labels:** Imagenette's 10 classes are mapped to ImageNet-1K indices for evaluation (`IMAGENETTE_TO_IMAGENET` in `clear_moe/metrics.py`).
- **Preprocessing** comes from each checkpoint. The ViT checkpoints use mean and standard deviation 0.5, not the ImageNet values.
- **Segmentation:** the corrected script has only been tested with a randomly initialised SegFormer. It has no ADE20K result yet.
- **Calibration bias:** calibration and validation images share the same 10 classes, so results on a wider dataset may be worse.

## Citation

```bibtex
@article{hossain2026clearmoe,
  title={CLEAR-MoE++: Calibration-Driven Layer-Selective Expert Extraction from Pretrained Vision Transformers with Parallelism-Aware Routing and Runtime Co-Design},
  author={Hossain, Md. Irtiza},
  journal={arXiv preprint arXiv:2605.xxxxx},
  year={2026}
}
```

This project is provided for research and educational purposes.
