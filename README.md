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

## Calibration coverage and ImageNet-1K

See the [three-seed calibration study](report_writing/CALIBRATION_BIAS.md) for the Imagenette results on DeiT-T, DeiT-S and ViT-S.

The paired Imagenette study fits each model twice per seed on complementary groups of five classes. Every validation image receives a prediction under both calibration conditions. The default uses 100 training images per fit, the last six FFNs, four experts and small ranks. D4 fits random groups and routes randomly. D6 fits clusters and trains a linear router. Both keep all 1,000 output classes.

```powershell
python -m experiments.calibration_bias --check
python -m experiments.calibration_bias --backbones deit_tiny deit_small vit_small --seeds 42 123 456
python -m experiments.summarize_bias
```

For another rank comparison, add `--ranks small default`. For a matched-budget full-pool control, use `--coverage random`. The experiment reuses completed prediction files. Choose a new `--output` directory for different code or checkpoints and pass it to both commands. Use `HF_HUB_OFFLINE=1` when the checkpoints are already cached. Set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 3 to limit CPU work during fitting.

### ImageNet-1K

Use an authorized [ILSVRC 2012 dataset](https://www.image-net.org/download). The default directory is `data/imagenet`. Set `IMAGENET_ROOT` or pass `--root` for a different path. Use `train/<synset>/*.JPEG` and `val/<synset>/*.JPEG` with canonical WordNet folder names, 1,281,167 training images and 50,000 validation images. Validation requires exactly 50 images per class. A flat validation directory must be organized with the official labels first.

With the original archives, put `ILSVRC2012_devkit_t12.tar.gz`, `ILSVRC2012_img_val.tar` and `ILSVRC2012_img_train.tar` in the root and add `--prepare-archives` to the check command to extract them with torchvision. Allow disk space for the archives and extracted files. For validation only, use `--dense-only` with the devkit and validation archive. The study never downloads ImageNet or substitutes a smaller dataset.

```powershell
python -m experiments.calibration_bias --dataset imagenet --check
python -m experiments.calibration_bias --dataset imagenet --dense-only --backbones deit_small vit_small --workers 4
python -m experiments.calibration_bias --dataset imagenet --backbones deit_small vit_small --n 200 --coverage random 10 50 200 --seeds 42 123 456 --workers 4
python -m experiments.summarize_bias
```

ImageNet evaluation streams the validation set in order with checkpoint-specific preprocessing. Each controlled draw uses the same total of 200 calibration images, balanced over 10, 50 or 200 training classes. The random draw is uniform over training images. None of these draws uses validation images. Check the dense baseline before running the full grid. These flags apply to the new experiment script. The legacy `deit_s_imagenet.yaml` and `deit_b_imagenet.yaml` now also request ImageNet explicitly. For Imagenette use `imagenette_deit_s_direct.yaml` or `imagenette_deit_b.yaml`.

### Routing against static pruning on ImageNet-1K

`experiments/imagenet_gate.py` needs only the validation set and four training files (8.7 GB) from the gated `ILSVRC/imagenet-1k` repository on Hugging Face. Accept the terms there, run `hf auth login`, install `pyarrow`, then:

```powershell
python -m experiments.imagenet_gate download
python -m experiments.imagenet_gate cache
python -m experiments.imagenet_gate dense --backbone deit_small
python -m experiments.imagenet_gate tune --backbone deit_small
```

`dense` must match the published accuracy before anything else is run. `tune` uses training images only. `test` uses the validation set and needs the settings chosen with `tune`. `time` measures speed on an otherwise idle PC, and `python -m experiments.imagenet_frontier` compares routing with static pruning at equal speed. Results are in [Section 6.3 of the report](report_writing/RTX4070TiS_COMPARISON_AND_PLAN.md).

### Outputs

Under `outputs/calibration_bias/<dataset>/<backbone>/n<budget>/`, `dense.npz` stores validation paths, target IDs, preprocessing metadata and dense top-five predictions. Each fit saves aligned top-five predictions, seed, fold, training paths and covered class IDs. Load with `numpy.load` without pickle. The summarizer writes CSVs under `outputs/calibration_bias/`.

- `accuracy.csv` and `classes.csv` give per-run top-1/top-5 and per-class counts. `class_gaps.csv` gives the mean, minimum and maximum paired gap across seeds for each class.
- `pairs.csv` and `summary.csv` give paired gaps and across-seed means and sample standard deviations. Positive gap means accuracy is higher on classes represented during calibration. Only complete complementary pairs enter these tables.
- `coverage.csv` summarizes random and fixed class budgets. In this table the seen and unseen rows correspond to different validation images. Their deltas use the same subset of the dense baseline for each comparison.

## Notes

- **Labels:** Imagenette's 10 classes are mapped to ImageNet-1K indices for evaluation (`IMAGENETTE_TO_IMAGENET` in `clear_moe/metrics.py`).
- **Preprocessing** comes from each checkpoint. The ViT checkpoints use mean and standard deviation 0.5, not the ImageNet values.
- **Segmentation:** the corrected script has only been tested with a randomly initialised SegFormer. It has no ADE20K result yet.
- **Calibration bias:** the main benchmark shares classes between calibration and validation. The complementary class experiment above tests sensitivity to this choice.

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
