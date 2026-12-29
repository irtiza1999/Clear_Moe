# Class coverage in CLEAR-MoE calibration

29 December 2026 · Exploratory Imagenette study · 36 converted models and three dense baselines

**Finding.** Under strong compression of the last six FFNs, all three backbones were more accurate on the same validation images when those images' classes were represented during calibration. The random-group control shows the same pattern. A learned router is therefore unnecessary for this effect to occur.

## Results

Each accuracy change is in percentage points relative to the dense model, averaged over three calibration seeds. Gap is represented minus excluded accuracy on the same 3,925 validation images. The ± term is the sample standard deviation of the three gaps.

| Backbone | Dense top-1 | Method | Represented | Excluded | Paired gap |
|---|---:|---|---:|---:|---:|
| DeiT-T | 75.87% | D4 random | −4.35 | −17.49 | 13.14 ± 1.50 |
| DeiT-T | 75.87% | D6 learned | +1.61 | −15.93 | 17.54 ± 0.81 |
| DeiT-S | 87.16% | D4 random | +2.73 | −13.68 | 16.41 ± 0.69 |
| DeiT-S | 87.16% | D6 learned | +2.02 | −13.42 | 15.44 ± 0.87 |
| ViT-S | 84.00% | D4 random | −0.26 | −51.49 | 51.23 ± 2.52 |
| ViT-S | 84.00% | D6 learned | −0.08 | −51.27 | 51.19 ± 3.92 |

The gap was positive for every individual class in every paired run. The 18 comparisons reuse images and have correlated errors. The [per-seed data](calibration_bias_pairs.csv) include unadjusted two-sided exact McNemar tests, descriptive of the fitted models on these images. They do not estimate uncertainty across new class partitions. See also the [class breakdown](calibration_bias_classes.csv) and [summary](calibration_bias_summary.csv).

**Where the predictions went.** For excluded images, the share of D6 predictions outside all ten Imagenette classes rose by 15.74, 13.12 and 49.92 points relative to dense on DeiT-T, DeiT-S and ViT-S. The corresponding increases in the share assigned to the five calibration classes were just 0.21, 0.31 and 1.32 points. These are net changes in prediction shares. The dominant signal is reduced recognition of excluded classes. The results provide little evidence of a simple switch toward the five represented labels.

**The router comparison.** D6 recovered 1.55, 0.26 and 0.22 points relative to D4 on excluded classes. On DeiT-T the larger D6 gap comes mainly from improved recognition of represented classes. Comparing gaps alone can obscure this distinction.

## Protocol and limits

- The calibration budget was 100 training images per fit to match the original pilot. Each seed generated a five-class split and its complement. A fixed random permutation of training images was filtered to each half. Sampling within a half was unbalanced. All methods and backbones used the same paths. Seed 42 used the original sorted class halves. Seeds 123 and 456 shuffled the classes.
- For each validation image, the model fitted on its class half supplies the represented prediction. The other model supplies the excluded prediction. Every image contributes exactly once to both conditions per seed. Exclusion refers only to calibration. The classifiers were pretrained on ImageNet.
- All runs used four experts, blocks 6–11, shared rank d/12 and expert rank d/24. D4 used random groups with a single random dispatch draw per fit. D6 used k-means and a five-epoch linear router. The backbone remained frozen. CPU fitting and independent per-fit seed resets differ from the previous pilot, so we report this as a new run.
- Dense and converted predictions used FP32 on the RTX 4070 Ti SUPER, batch 32, all 1,000 logits, and checkpoint-specific timm transforms. The GPU was shared during evaluation. No inference timing claims are made.
- Three partitions of ten classes do not establish generalization to ImageNet-1K. This study varies class coverage, calibration images and fitting randomness together. It does not isolate the causal component of the fit or establish a rank interaction.

## Reproduction and next test

Run from the repository root using the project environment. The study used PyTorch 2.11.0+cu128 and timm 1.0.32. A fresh output path avoids reusing saved predictions.

```powershell
$env:OMP_NUM_THREADS = '3'
$env:MKL_NUM_THREADS = '3'
$env:OPENBLAS_NUM_THREADS = '1'
python -m experiments.calibration_bias --backbones deit_tiny deit_small vit_small --n 100 --seeds 42 123 456 --methods D6 D4 --ranks small --coverage halves
python -m experiments.summarize_bias
```

The [runner](../experiments/calibration_bias.py) saves IDs and paired predictions under `outputs/calibration_bias/`. The [summarizer](../experiments/summarize_bias.py) rebuilds the CSVs. The archived tables in this directory are snapshots of the completed study.

Before extending the claim, repeat the same splits at default ranks and compare against a global residual fit. Then hold the training budget at 200 images on ImageNet-1K and vary coverage across 10, 50, 200 classes and a uniform image sample. Save dense results first. See [evaluation setup](../README.md#calibration-coverage-and-imagenet-1k). No full ImageNet-1K data were available for this report.
