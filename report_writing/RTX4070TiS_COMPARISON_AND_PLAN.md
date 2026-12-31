# CLEAR-MoE: GTX 960 vs. RTX 4070 Ti SUPER, and what to do next

29 December 2026. **Update: all problems in Section 4 are fixed in the code; Section 5 has the corrected results.** Section 3 shows the code as published (commit `fdfdb82`), except where a column says "fixed".

Previous numbers come from `clear_moe_full_paper.tex` and `appendix.tex` as of commit `fdfdb82` ("the paper" below always means that version); the raw GTX 960 outputs are not in the repo.
New numbers: `experiments/gpu_comparison.py`, `experiments/pilot_group_sparsity.py`, `experiments/run_dispatch_benchmark.py` (unmodified). Raw results are in `outputs/gpu_comparison/` (as published) and `outputs/gpu_corrected/` (after the fixes), both gitignored.

## 1. Summary

1. **Accuracy reproduces.** All five dense baselines match the paper to two decimals, and D1, D2, D3 and D5 match exactly.
2. **The published method could not be faster than dense on any GPU.** Its experts were scalar copies of one matrix, so it did about 1.5x the arithmetic of the dense layer.
3. **After the fixes, the method works as described, but saves almost nothing at default ranks.** Accuracy stays within 0.51 pp of dense on all five backbones (p >= 0.13), at 0.97x the FFN arithmetic, and it is still 4-61% slower than dense at batch 32 and 128 (Section 3.3).
4. **The central finding of the paper reverses.** The shared basis alone loses 0.5-6.6 pp; the residual experts restore it. With small ranks, routing matters on three of five backbones with the last 6 layers, and on four of five with composite-selected layers (three seeds).
5. **Disjoint experts still lose a lot** when routed correctly: -7.9 pp on DeiT-S and -38.0 pp on DeiT-B.
6. **There is a promising next step.** Experts that skip neurons run 25% of the neurons in the last 6 layers at +0.05 pp (DeiT-B) and -1.27 pp (DeiT-S) in a pilot (Section 6). **Follow-up: this holds only for classes covered by calibration (Section 6.1). Static pruning of the same size is about as accurate there and faster (1.23x against 1.15x at batch 128, Section 6.2).**
7. **ImageNet-1K gives a different picture (DeiT-S, Section 6.3).** Routing beats static pruning of the same size by 4.4-5.6 pp, but at equal speed it is at best about level, and no version is both within 1 pp of dense and 1.15x faster.

## 2. Hardware

| | GTX 960 (paper) | RTX 4070 Ti SUPER | Ratio |
|---|---:|---:|---:|
| Peak FP32 (spec) | 2.4 TFLOP/s | 44.1 TFLOP/s | 18x |
| Memory bandwidth (spec) | 112 GB/s | 672 GB/s | 6x |
| Ridge point | 21.4 FLOPs/B | 65.6 FLOPs/B | 3.1x |
| VRAM | 4 GB | 16 GB | 4x |
| Software | PyTorch 2.6 / CUDA 11.8 | PyTorch 2.11 / CUDA 12.8 | |

Compute grew three times more than bandwidth. By the paper's own roofline, expert GEMMs (22.7 FLOPs/B) move from compute-bound to memory-bound.

## 3. Results

### 3.1 Accuracy (Imagenette, 3,925 images, seed 42)

DeiT-S decomposition ablation, last 6 layers:

| Config | Paper | This GPU |
|---|---:|---:|
| D0 dense | 86.73 | 86.73 |
| D1 SVD only | 86.55 | 86.55 |
| D2 disjoint, "random" | 66.42 | 66.42 |
| D3 basis + full residual | 86.73 | 86.73 |
| D5 random routing | 86.65 | 86.65 |
| D6 learned routing | 86.65 | 86.70 |
| D7 disjoint, "k-means" | 65.22 | 65.50 |

Five backbones, composite layer selection, change from dense in pp:

| Backbone | Dense, paper | Dense, here | D5 paper | D5 here | D6 paper | D6 here |
|---|---:|---:|---:|---:|---:|---:|
| DeiT-T | 75.92 | 75.92 | -0.05 | +0.15 | +0.05 | 0.00 |
| DeiT-S | 86.73 | 86.73 | -0.10 | -0.05 | -0.05 | -0.05 |
| ViT-S | 76.23 | 76.23 | -0.05 | -0.08 | -0.03 | -0.10 |
| DeiT-B | 91.77 | 91.77 | -0.03 | -0.03 | 0.00 | 0.00 |
| ViT-B | 85.38 | 85.38 | -0.08 | +0.03 | -0.10 | -0.03 |

The paper asks for paired tests. Exact McNemar tests against dense give p >= 0.14 for every D5 and D6 row, so none of these differences is significant.

### 3.2 Dispatch micro-benchmark (B=8, 1,568 tokens, E=4), p50 ms

| Backend | GTX 960, 0% | This GPU, 0% | Speedup | GTX 960, 80% | This GPU, 80% | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 3.67 | 0.64 | 5.8x | 3.59 | 0.66 | 5.5x |
| Grouped | 2.36 | **0.36** | 6.5x | 2.14 | **0.39** | 5.4x |
| cuBLAS | **2.15** | 0.42 | 5.2x | 2.81 | 0.43 | 6.6x |

- Median of three runs on an otherwise idle GPU.
- At B=8, grouped now wins at every imbalance level. On the GTX 960, cuBLAS won when balanced.
- The gain is 5-7x on a GPU with 18x the compute. Time hardly changes from 196 to 3,136 tokens, so this benchmark now measures kernel launches and CPU-GPU syncs, not matrix work.
- The benchmark uses 384x384 experts. The real layer is 1536x384.
- The paper's "CPU Serial" code is not in the repo, so that row is not compared.

### 3.3 Full-model latency

<!-- LATENCY -->
Measured on an otherwise idle GPU. DeiT-S at the paper's settings (batch 8, fp32), p50 ms, median of three repeats:

| Config | GTX 960 (paper) | This GPU, published code | This GPU, fixed code |
|---|---:|---:|---:|
| D0 dense | 59.6 | 5.11 | 5.13 |
| D2 disjoint, random | 49.4 | 4.50 | 9.19 |
| D6 CLEAR-MoE | 78.8-100.3 | 9.13 | 7.81 |
| D7 disjoint, k-means | 48.0 | 4.71 | 8.96 |

The dense model is 11.7x faster than on the GTX 960. The published D2 and D7 looked fast because they never routed: every token used expert 0.

Batch 8 mostly measures launch overhead on this GPU. Larger batches show the real cost. Time relative to dense, below 1 is faster:

| Model | Config | fp32, batch 32 | fp32, batch 128 | fp16, batch 32 | fp16, batch 128 |
|---|---|---:|---:|---:|---:|
| DeiT-S | D6 published | 1.39 | 1.22 | 1.87 | 1.36 |
| DeiT-S | D6 fixed | 1.18 | 1.12 | 1.61 | 1.23 |
| DeiT-S | D7 fixed | 1.06 | 0.93 | 1.70 | 1.03 |
| DeiT-S | 25% of neurons in all 12 layers, no routing | 0.68 | 0.65 | 0.61 | 0.62 |
| DeiT-B | D6 published | 1.19 | 1.19 | 1.37 | 1.25 |
| DeiT-B | D6 fixed | 1.04 | 1.05 | 1.21 | 1.12 |
| DeiT-B | D7 fixed | 0.86 | 0.83 | 1.18 | 0.90 |
| DeiT-B | 25% of neurons in all 12 layers, no routing | 0.55 | 0.58 | 0.54 | 0.59 |

- **The fixes make D6 faster, but it is still 4-61% slower than dense.** It saves only 3% of the FFN arithmetic, which does not pay for routing.
- **D7 can beat dense (up to 17% less time on DeiT-B), but its accuracy is unusable** (-38 pp).
- **The "no routing" rows are the ceiling for any method that keeps 25% of the neurons.** Converting only the last 6 layers gets about half of that saving, so at most about 1.2-1.3x before any routing cost.
- Batch 1 timings varied by up to 2x between runs and are not reported.
- **Checked again on the CPU's performance cores (Section 6.2).** The paper's DeiT-S values hold: D6 is 1.53x (paper 1.54x) at batch 8 and 1.11x (1.11x) at batch 128. On efficiency cores, batch 8 would give 1.97x. In the table above, batch 128 and all unrouted rows agree within 0.05; single routed values at batch 32 moved more (DeiT-S fp32: D6 1.28, D7 1.33). At batch 8, repeats of one routed model vary by up to 47%, so small differences there mean nothing.
<!-- /LATENCY -->

## 4. Problems found and fixed

| # | Problem in the published code | Evidence | Fix |
|---|---|---|---|
| 1 | Every expert is `s_e * (W2 - W_shared)`, with `s_e` averaging 2-6% from 1 | A version with only a per-token scalar gives the same accuracy on all 5 backbones | Each expert is a rank-q least-squares fit to its own cluster (`extraction.py`) |
| 2 | The rank sweep hides that the basis alone loses accuracy | Basis only, DeiT-S: r=16 -16.7 pp, r=64 -9.3, r=192 -2.2 | `run_rank_sweep.py` also reports the basis alone |
| 3 | D2 and D7 have no router, so every token uses expert 0. D7's groups are degenerate (1/1533/1/1) | `router` is `None`; about 8% of neurons run | Equal-size groups. D2 routes at random, D7 has a learned router. A missing router raises an error |
| 4 | D1 and D3 drop the fc2 bias | D3 loses 21-85 pp on the composite layers. Its 86.73 was a coincidence (82 images lost, 82 gained) | Bias kept; D3 now equals dense exactly |
| 5 | Preprocessing receives a model name instead of its configuration | Correct preprocessing: ViT-S 76.2 -> 84.0, ViT-B 85.4 -> 89.5 | Mean, std and crop come from the checkpoint (`models.py`) |
| 6 | "Silhouette 0.52" is `(s+1)/2` | Real values are 0.00-0.05 on DeiT-T and DeiT-S, at most 0.09 on the others | The real silhouette is reported (`scoring.py`) |
| 7 | The adaptive router's second expert is ignored | Only `idx[:, 0]` is used | Every expert the router asks for is added with its weight (`moe_builder.py`) |
| 8 | Active parameters omit the expert and router | Only shared weights are counted | Shared weights, router and one expert are counted (`metrics.py`) |

Found while fixing these, and also fixed:

- D4 was identical to D5, and D8 to D6. D4 now fits experts on random token groups, and D8 uses the composite layer score.
- "Grouped" dispatch was a mask loop over experts. It now sorts tokens by expert.
- `run_segmentation.py` looked for layer names that do not exist, so it replaced no layers and compared the dense model with itself. It now replaces real layers and raises an error if it finds none.
- D3 in the cross-backbone script was a copy of the dense weights, not a reconstruction.
- `run_seeds.py` never changed the k-means seed.
- For Hugging Face ViTs, fc1 was used in place of fc2.

`tests/test_fixes.py` covers the fixes (24 tests, CPU, about 6 s).

**Not verified:** the segmentation script was tested only on a randomly initialised SegFormer, not on ADE20K.

## 5. Corrected results

Imagenette, 3,925 images, seed 42, correct preprocessing. p-values are exact McNemar tests on the same images.

### 5.1 DeiT-S ablation, last 6 layers, default ranks

| Config | Top-1 | Change | p vs dense |
|---|---:|---:|---:|
| D0 dense | 87.16 | | |
| D1 shared basis only | 84.76 | -2.39 | < 0.001 |
| D2 disjoint, random groups, random routing | 75.49 | -11.67 | < 0.001 |
| D3 basis + full residual | 87.16 | 0.00 | 1 |
| D4 experts from random token groups, random routing | 87.08 | -0.08 | 0.83 |
| D5 k-means experts, random routing | 86.68 | -0.48 | 0.08 |
| D6 k-means experts, learned routing | 87.03 | -0.13 | 0.66 |
| D7 disjoint, k-means groups, learned routing | 79.31 | -7.85 | < 0.001 |
| D8 as D6, layers chosen by composite score | 87.06 | -0.10 | 0.71 |

None of D4, D5 and D6 differs significantly from dense, and D6 does not differ significantly from D4 (p = 0.87) or D5 (p = 0.12). MLP and adaptive routers give 87.06 and 87.08.

### 5.2 Five backbones, default ranks, change from dense in pp

Composite layer selection, except DeiT-S (last 6 layers).

| Backbone | Dense | D1 basis only | D5 random routing | D6 learned routing | D6 vs D5, p |
|---|---:|---:|---:|---:|---:|
| DeiT-T | 75.87 | -6.55 | -1.45 | -0.51 | < 0.001 |
| DeiT-S | 87.16 | -2.39 | -0.48 | -0.13 | 0.12 |
| ViT-S | 84.00 | -5.78 | -0.20 | -0.23 | 1.0 |
| DeiT-B | 92.15 | -0.51 | +0.18 | +0.05 | 0.36 |
| ViT-B | 89.45 | -1.20 | -0.08 | -0.03 | 0.85 |

### 5.3 Small ranks: does routing help?

Shared rank d/12, expert rank d/24. The converted FFN needs 0.58x the dense multiplications. D4 is the fair control: it costs the same as D6, but its experts do not specialise.

| Backbone | D1 basis only | D4 unspecialised experts | D6 routed experts | D6 vs D4 | p |
|---|---:|---:|---:|---:|---:|
| DeiT-T | -47.21 | -26.32 | -18.09 | **+8.23** | < 0.001 |
| DeiT-S | -13.43 | +1.35 | +1.48 | +0.13 | 0.69 |
| ViT-S | -62.22 | -25.12 | -20.36 | **+4.76** | < 0.001 |
| DeiT-B | -8.79 | -1.35 | -1.27 | +0.08 | 0.80 |
| ViT-B | -17.53 | -2.90 | -1.15 | **+1.76** | < 0.001 |

DeiT-S at other ranks, change from dense in pp:

| Shared rank | D1 | D4 | D5 | D6 | D6 vs D4, p |
|---:|---:|---:|---:|---:|---:|
| 16 | -16.51 | -4.79 | -8.31 | -2.34 | < 0.001 |
| 32 | -13.43 | +1.35 | -4.89 | +1.48 | 0.69 |
| 64 | -9.76 | +1.27 | -2.98 | +0.46 | < 0.001 (D4 better) |
| 128 | -4.64 | +0.79 | -1.12 | +0.38 | 0.03 (D4 better) |

What this shows:

- **The residual experts preserve accuracy, not the basis.** Most of the recovery comes from fitting them to calibration data.
- **Routing helps on three of five backbones, only at small ranks.** On DeiT-S at ranks 64 and 128 it is slightly worse than unspecialised experts.
- **The layers matter.** With composite-selected layers and three seeds, D6 beats D4 on four of five backbones: DeiT-T +8.12, ViT-S +3.08, DeiT-S +1.83, ViT-B +1.34 pp. DeiT-B shows no difference. These are the numbers in the updated paper.
- **D5 is a misleading control.** It sends tokens to experts fitted for other clusters, which overstates the value of the router. Use D4.
- **DeiT-S beating dense by up to 1.5 pp is probably not a real improvement.** Calibration and test images share the same 10 classes, so the experts may fit those classes only. A later test confirmed this: with small ranks in the last 6 layers, D6 loses 13-51 pp on classes missing from calibration ([three-seed study](CALIBRATION_BIAS.md)).

### 5.4 Paper text that was changed

`clear_moe_full_paper.tex`, `appendix.tex` and the figures now use the corrected results, and the PDF is rebuilt (6 pages, without the appendix). These statements no longer held:

| Where | Statement | Correction |
|---|---|---|
| Abstract, "shared SVD basis is the dominant...", Conclusion | The shared basis preserves accuracy; rank and routing are secondary | The basis alone loses 0.5-6.6 pp at r=d/2 and 9-62 pp at r=d/12 |
| Ablation text | D2 and D7 collapse to 65-66% "regardless of routing strategy" | Neither had a router. Corrected: 75.5% and 79.3% |
| Ablation text | D3 matches D0 at 86.73% | True only after the bias fix, now 87.16% for both |
| Table of layer scores | Clusterability 0.51-0.53 | Silhouette 0.02-0.05 |
| Router comparison | Adaptive routing equals linear routing | Its second expert was never used. Corrected: 87.08 vs 87.03, still no real difference |
| Cross-backbone table | Dense ViT-S 76.23, ViT-B 85.38 | 84.00 and 89.45 |
| Latency text | About 1.5x dense arithmetic, parity on fast memory | Published code only. The corrected layer needs 0.97x at default ranks, but is still slower than dense |

All tables were regenerated with `experiments/paper_tables.py` (raw results in `outputs/paper_tables/`, gitignored). Two new findings: at small ranks the choice of layers changes DeiT-S accuracy by 22.9 pp, and the composite score does not pick the best layers (-3.92 pp against +2.32 pp for the last 6). The second finding reverses on classes missing from calibration (composite -8.7 pp, last 6 -14.1 pp, one split), and the paper now says so.

## 6. Pilot: experts that skip work

Neurons are split into 16 equal groups by co-activation on the 200 calibration images. Each token keeps only its top groups. Backbone weights are unchanged, and the router is a ridge regression with no gradient training. Change from dense in pp, correct preprocessing:

| Layers | Neurons kept | DeiT-S, routed | DeiT-S, same for all tokens | DeiT-B, routed | DeiT-B, same for all tokens |
|---|---:|---:|---:|---:|---:|
| Last 6 | 50% | -0.87 | -2.96 | +0.28 | -0.61 |
| Last 6 | **25%** | **-1.27** | -6.62 | **+0.05** | -6.42 |
| Last 6 | 12.5% | -3.44 | -13.89 | -2.39 | -10.65 |
| All 12 | 50% | -8.05 | -13.68 | -2.70 | -5.53 |
| All 12 | 25% | -46.90 | -71.24 | -46.80 | -63.44 |

Limits:
- Only Imagenette was tested, with calibration images from the same 10 classes. ImageNet-1K will be harder.
- This is an accuracy simulation. No fast kernel exists yet, so it proves nothing about speed.
- One seed. Early layers do not tolerate skipping, so layer selection matters.

### 6.1 Speed gate: accuracy

**Accuracy passes only when calibration covers the test classes.** Section 6.2 has the speed results.

In the new version (`clear_moe/skip_experts.py`) each token goes to one expert holding a subset of the neurons, so fc1 and fc2 both shrink. Everything is fitted in closed form on the 200 calibration images. "Static" is one pruned FFN for all tokens with the same refit. DeiT-S, fp16, one seed, change from dense in pp:

| Layers | Neurons kept | Experts | Test set (3,925 images) | Classes in calibration | Classes missing from calibration |
|---|---:|---:|---:|---:|---:|
| Last 6 | 50% | 16 | +0.54 | +0.9 | -6.1 |
| Last 6 | 25% | static | -0.66 | +0.3 | -22.2 |
| Last 6 | 25% | 16 | +0.28 | 0.0 | -13.1 |
| Last 10 | 25% | static | -4.51 | +0.6 | -42.5 |
| Last 10 | 25% | 4 | -1.68 | -0.2 | -33.3 |
| Last 10 | 25% | 16 | -2.22 | -0.5 | -19.9 |
| Last 10 | 12.5% | 16 | -3.36 | -0.1 | -35.8 |

The last two columns use 1,000 held-out training images: calibrate on five classes, test on both halves, then swap. Ridge is 0.1 for the last 10 layers and 1 for the last 6 there, and 0.1 on the test set.

- **Only the last-6 versions stay within 1 pp on the test set.** Ten layers looked fine on the 1,000 held-out images but fail on the test set.
- **Routing beats static pruning**: +0.94 pp for the last 6 layers (p = 0.015), +2.8 pp with 4 experts for the last 10 (p < 0.001). For the last 6 layers, static pruning also passes and is simpler and cheaper.
- **No version tested is within 1 pp on classes missing from calibration.** The best loses 6.1 pp. A stronger ridge (100) did not help.
- **Equal-size groups (no CPU sync) depend on the batch.** With 25% of the neurons, the change is -0.33 pp in mixed batches but -3.57 pp in batches sorted by class. With 50% it is +0.43 and -0.92 pp.
- **Not tested:** DeiT-B, more seeds, and calibration images from many classes. Five classes is an extreme case, so ImageNet-1K calibration may do much better.

Reproduce with `python -m experiments.speed_gate test|bias|latency` (add `--cores 0-15` to `latency` on this machine).

### 6.2 Speed gate: time

**Routing just meets the target at batch 128, but static pruning is faster and about as accurate, so routing is not worth its cost here.** DeiT-S, last 6 layers. Speedup over dense; the target is 1.15x within 1 pp. Accuracy is the test-set change in pp, in mixed batches of 64:

| Neurons kept | Version | fp16, batch 32 | fp16, batch 128 | fp32, batch 32 | fp32, batch 128 | Accuracy |
|---:|---|---:|---:|---:|---:|---:|
| 25% | **Static pruning, no routing** | **1.24x** | **1.23x** | **1.21x** | **1.22x** | **-0.66** |
| 25% | 4 experts, batched | 1.02x | 1.15x | 1.14x | 1.16x | -0.31 |
| 25% | 8 experts, batched | 1.02x | 1.15x | 1.14x | 1.17x | -1.78 |
| 25% | 16 experts, batched | 1.02x | 1.15x | 1.14x | 1.16x | -2.65 |
| 25% | 16 experts, one at a time | 0.49x | 0.79x | 0.86x | 1.05x | +0.28 |
| 50% | 16 experts, one at a time | 0.50x | 0.79x | 0.87x | 1.03x | +0.54 |
| 12.5% | Static pruning, no routing | 1.27x | 1.27x | 1.27x | 1.27x | -1.73 |
| 12.5% | 4 experts, batched | 1.06x | 1.18x | 1.18x | 1.21x | -2.52 |
| 12.5% | 16 experts, batched | 1.04x | 1.18x | 1.18x | 1.21x | -3.52 |

Median of three runs, each between two dense runs, on the CPU's performance cores. "Batched" uses one sort and one batched multiplication with no CPU sync, and a router balanced on calibration data.

**The only routed version that passes is 4 experts with 25% of the neurons, at batch 128.**
- **Speed:** 1.152x in fp16 and 1.162x in fp32, so there is almost no margin. At batch 32 it misses the target.
- **Accuracy at the timed batch size:** -0.25 to -0.46 pp over three image orders at batch 128 (each p >= 0.27). The sampling error is about +/-0.8 pp, so a true loss slightly above 1 pp is not excluded.
- **Batches sorted by class:** -2.22 pp, because equal groups push tokens to experts that were not fitted for them. With 16 experts this reaches -8.69 pp.
- **Classes missing from calibration:** -18.1 pp, against -22.1 pp for static pruning (1,000 held-out images). Both are unusable there.

**It fails the condition in `speed_gate.py` that routing must be more accurate than static pruning of the same size.** The difference at batch 128 is +0.20 to +0.41 pp (p >= 0.25). Batched versions with more experts are significantly worse than static pruning (p <= 0.004). The versions that run experts one at a time are the most accurate, but reach at most 1.05x.

**Why routing cannot win here:** static pruning does the same multiplications without routing, so it is the speed limit for any routed version with the same neurons. Routing has to earn its cost in accuracy, and on ten well-calibrated classes static pruning leaves only 0.66 pp to recover.

**CPU cores decide small-batch timings.** Windows can move a background job to the efficiency cores of this i7-14700, where launching the same GPU work takes about 2.5x longer. In fp16 at batch 32, static pruning then measures 0.98x in place of 1.25x. Use `--cores 0-15` for timings on this machine. The paper's DeiT-S timings and Section 3.3 were checked again on the performance cores (see Section 3.3).

### 6.3 ImageNet-1K: DeiT-S

**On 1,000 classes, routing is far more accurate than static pruning of the same size, but at equal speed it is at best about level with it.** No version tested is within 1 pp of dense. All 50,000 validation images, three calibration draws (seeds 42, 123, 456) from 13,074 training images, evaluated in batches of 128. The dense model scores 79.84 (published: 79.86). Settings were chosen on 4,358 other training images.

**Planned test.** Last 6 layers, mean change from dense in pp. Every difference has the same sign in all three draws, each with p < 0.001:

| Comparison | Calibration images | Static pruning | 4 experts, batched | Difference |
|---|---:|---:|---:|---:|
| Same size: 25% of the neurons | 200 | -14.39 | -9.99 | **+4.40** |
| Same size: 25% of the neurons | 4,000 | -13.08 | -7.52 | **+5.57** |
| Planned speed match: static 50%, experts 25% | 200 | -8.22 | -9.99 | -1.78 |
| Planned speed match: static 50%, experts 25% | 4,000 | -6.56 | -7.52 | -0.96 |
| Planned speed match: static 75%, experts 50% | 200 | -4.15 | -5.40 | -1.25 |
| Planned speed match: static 75%, experts 50% | 4,000 | -2.82 | -3.28 | -0.46 |

The same-size rule was fixed before any ImageNet result, and routing passes it. The speed-matched pairs were added after the development results and before any converted model saw the validation set. Routing loses all of them, but at batch 128 their times still differ by up to 2% of the dense time, so they do not settle the question.

**Follow-up at equal speed**, chosen after seeing the results above. Static pruning can also keep more neurons or convert fewer layers. Its best accuracy at the time of each routed version is interpolated between nine measured static versions and dense (`experiments/imagenet_frontier.py`). Routed minus static, in pp, mean of three draws:

| 4 experts, batched | Calibration images | fp16, batch 128 | fp16, batch 32 | fp32, batch 128 | fp32, batch 32 |
|---|---:|---:|---:|---:|---:|
| Last 6 layers, 25% | 200 | -0.84 | -8.57 | -0.15 | +0.26 |
| Last 6 layers, 25% | 4,000 | -0.01 | -6.45 | +0.68 | +1.10 |
| Last 4 layers, 25% | 200 | -0.46 | -3.77 | -0.18 | -0.04 |
| Last 4 layers, 25% | 4,000 | -0.06 | -2.93 | +0.20 | +0.37 |
| Last 6 layers, 50% | 200 | -3.09 | -5.40 | -1.90 | -1.89 |
| Last 6 layers, 50% | 4,000 | -1.39 | -3.28 | -0.30 | -0.28 |
| Last 4 layers, 50% | 200 | -1.25 | -2.99 | -0.43 | -0.61 |
| Last 4 layers, 50% | 4,000 | -0.88 | -2.19 | -0.04 | -0.19 |

- **In fp16, the faster mode (about 3x), routing never wins.** At batch 32 it is well behind, because launching the extra GPU work costs too much there.
- **The gains in fp32 are not firm.** Near the fastest versions, 1% of the dense time is worth up to 2 pp, and the two timing runs alone move single fp32 values by up to 1.1 pp. The version with the largest gain also loses 7.5 pp against dense.
- **More calibration images help routing more than static pruning:** from 200 to 4,000 images, 4 experts gain 2.5 pp and static pruning 1.3 pp (last 6 layers, 25%).
- **16 experts run one at a time are the most accurate** (-3.92 pp with 25% of the neurons in the last 6 layers, 4,000 images), but slower than dense in fp16. In fp32 at batch 128, with 4,000 images, they are within 0.5 pp of static pruning at equal speed.
- **Best static trade-offs** (4,000 images, fp16, batch 128): 1.05x at -1.60 pp (last 4 layers, 75%), 1.09x at -3.06 pp (last 4, 50%), 1.14x at -5.03 pp (last 4, 25%). Nothing reaches 1.15x within 1 pp.
- **Imagenette was too easy.** The same 25% versions lost only 0.3 to 0.7 pp there (Section 6.2).
- **Classes without a calibration image lose much more.** With 200 images: -4.56 pp on covered classes and -11.20 pp on the others for 4 experts with 25%, and -8.45 and -15.72 pp for static pruning.

Timing: mean of two runs on a quiet PC, performance cores only. For static and batched versions they agree within 0.011 of the dense time. An earlier run was discarded because other programs were using the CPU, which made the routed versions up to 1.6x slower.

Limits: one model, one GPU, one way to fit and to dispatch. The other three backbones, low-rank fc2 and unspecialised experts (D4) are not tested on ImageNet yet.

Reproduce with `python -m experiments.imagenet_gate download|cache|dense|tune|test|time` and `python -m experiments.imagenet_frontier`.


## 7. Plan

**New claim to test:** a frozen ViT can be converted, with 200 images and no gradient training, into an MoE that is faster in wall-clock time on consumer GPUs.

This is a real gap. [D2DMoE](https://arxiv.org/html/2310.04361v4) reports up to 30% lower ViT-B processing time on an A100, but after about 90 epochs of sparsity fine-tuning plus router training. [Berisha et al.](https://arxiv.org/html/2505.15414v1) cut DeiT-B MACs by 36% with 30 epochs of distillation, keep only 68.5% of accuracy without it, and report no latency.

| Step | Work | Done when |
|---|---|---|
| 1. Repair | **Code, tests, README and paper done.** Left: ADE20K run | Paper matches the corrected results |
| 2. Speed gate | Build the group-expert FFN that skips fc1 and fc2 work: fixed-capacity routing with no CPU sync, batched GEMM over groups, fp16 | **At least 1.15x faster than dense at batch 32 or more, within 1 pp.** If it fails, stop and write up why. The ceiling for 25% of neurons in the last 6 layers is about 1.2-1.3x, so routing must be almost free. **Status: done. Routing with 4 experts just meets this target at batch 128 (1.15x, -0.3 pp) but not at batch 32, and does not beat static pruning, which passes at both. Both fail on classes missing from calibration (Sections 6.1-6.2)** |
| 3. ImageNet-1K | 50,000 validation images, DeiT-S/B and ViT-S/B, 3 calibration seeds, paired tests | Accuracy-latency curves for each backbone. **Status: DeiT-S done (Section 6.3). Routing wins at equal size, not at equal speed. Left: DeiT-B, ViT-S, ViT-B and the low-rank and D4 baselines** |
| 4. Layer budget | Give each layer its own share of neurons, using measured per-layer damage in place of the current score | Beats "last 6 layers" at equal latency |
| 5. Hardware study | Same code on the GTX 960 and this GPU: fp32/fp16, batch 1-128, energy per image, measured roofline | Shows where routing starts to pay off on each GPU |
| 6. Breadth | ViT-L or DINOv2, then ADE20K segmentation (the script exists) | Trend holds beyond classification |

Step 2 comes before the expensive work because it decides whether the project has a speed result. Baselines in every table: dense, static pruning at the same neuron count, low-rank fc2, and unspecialised experts at equal cost (D4).

**Drop:** the simulated multi-GPU scaling, more router types for the current experts, and the 800 GB/s projection.

**Needed from you:** the GTX 960 if it is still available. ImageNet-1K access is in place.
