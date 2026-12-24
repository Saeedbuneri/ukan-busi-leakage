# Research gap in U-KAN (Li et al., AAAI 2025): BUSI evaluation leaks, and the KAN claim is untested on clean data

## The gap in one sentence
U-KAN's central claim (KAN layers beat MLP layers, and U-KAN beats U-Net/UNeXt/U-Mamba on BUSI) is measured on a **random image-level 80/20 split of BUSI**. The dataset is **not deduplicated**, there is **no separate test set**, and the KAN-vs-MLP ablation is a **single run**. In our three splits, **28–34 % of validation images have a duplicate of the same scan in the training set**. So it is unknown whether the reported advantage holds under a leakage-free protocol.

## What the paper does (arXiv:2406.02918v3)
* Split: "We randomly split each dataset into 80% training and 20% validation subsets … reported over three random runs." There is no test set, and the code picks the best epoch on the same validation split (`Seg_UKAN/train.py`).
* BUSI: the 647 benign + malignant images. Normal (lesion-free) images are excluded, and there is no deduplication.
* Table 1, BUSI IoU: U-KAN 63.38 ± 2.83, U-Mamba 61.81 ± 3.24, Rolling-UNet 61.00 ± 0.64, U-NeXt 59.06 ± 1.03, U-Net 57.22 ± 4.74. The margins (1.6–6 points) are of the same size as the split SD.
* Table 5, KAN vs MLP: KAN×3 65.26 vs MLP×3 63.49 IoU, a **1.77-point** difference. There is no SD. The numbers equal the released single BUSI checkpoint (65.26 / 78.75), so this is one run on one split.
* No limitations section.
* All numbers and quotes above were checked against the PDF (arXiv:2406.02918v3). Table 5 states neither the dataset nor an SD. Its default row equals the released BUSI checkpoint (65.26 / 78.75), so it is a single BUSI run. Yet the text claims "a noticeable decline in performance across multiple tasks".

## Evidence from our own data (`busi_leakage_audit.py`, `results/`)
We rebuilt exactly the 647-image list and the three seed splits of Assignment 2. As a check, the first sorted validation ids of seed 2981 contain `benign (106)` and `benign (116)`, the same images as in our Assignment 2 prediction figure. We then fingerprinted every image (perceptual DCT hash + normalised cross-correlation).

| | Value |
|---|---|
| Duplicate pairs (pHash dist ≤ 6 or NCC ≥ 0.95) | 160 (1 byte-identical) |
| Images that belong to a duplicate group | 247 of 647 (112 groups) |
| Redundant images (would be removed by deduplication) | 135 (20.9 %) |
| **Duplicate pairs with conflicting class labels (benign vs malignant)** | **8** (e.g. `benign (435)` = `malignant (245)`, NCC 1.000) |
| Validation images with a duplicate in the **training** split, seed 2981 | **43 / 130 (33.1 %)** |
| seed 6142 | **36 / 130 (27.7 %)** |
| seed 1187 | **44 / 130 (33.8 %)** |

* `figures/near_threshold_pairs.png` shows the weakest pairs that still count as duplicates. All are the same scan, sometimes with or without caliper marks.
* `figures/just_below_threshold_pairs.png` shows pairs that do **not** count. Several are still the same lesion or patient (e.g. `malignant (3)/(5)/(6)`, `malignant (27)/(28)`, `benign (221)/(246)`). The thresholds are therefore conservative, and **28–34 % is a lower bound** on leakage.
* `figures/cross_class_duplicates.png` shows the same image stored as benign *and* malignant with **different ground-truth masks** (mask IoU between the two copies 0.29–0.91). This is annotation noise that caps the achievable IoU.
* These numbers agree with an independent audit (Pawłowska et al. 2023: 19 % of BUSI are copies; naive splits put about 32.5 % of test images next to a duplicate or same-patient image).

## Why it matters for U-KAN specifically
1. **Inflated absolute numbers.** A third of the validation set is partly memorised, which explains part of the 91 % train vs 63–72 % val IoU picture (L1) and the large split-to-split SD (L2).
2. **The architectural claim is unproven.** A 1.77-point single-run KAN-vs-MLP difference on a leaky split, with a split SD of 2.8–4.5 points, is not evidence that KAN layers help.
3. **Selection bias (L4).** The best epoch is picked on the same leaky split that is reported.

## Open question we will answer
> Does U-KAN's advantage over its own MLP counterpart (`--no_kan`, the paper's Table 5 baseline) survive a duplicate-aware, train/val/test protocol, and how much of its BUSI score is due to leakage?

## Result 1: leakage measurably inflates U-KAN's BUSI score (existing Assignment 2 models, no retraining)
`notebooks/leakage_effect_executed.ipynb` scores the Assignment 2 predictions (`out_val/`) per image and splits each validation set into *leaked* images (a near-duplicate is in that seed's training split) and *clean* images.
**Self-check:** IoU rebuilt from the masks in the val.py batch protocol = 69.80 / 65.54 / 73.62 vs `eval.json` 68.88 / 64.45 / 73.44 (difference 0.2–1.1 points, which we attribute to JPEG storage of the masks). This confirms that the reconstructed splits and the predictions match Assignment 2.

| Seed | n leaked / clean | IoU leaked % | IoU clean % | Gap (points) | 95 % bootstrap CI | p (Mann-Whitney, leaked > clean) | IoU all val % | IoU clean-only % |
|---|---|---|---|---|---|---|---|---|
| 2981 | 43 / 87 | 80.11 | 69.69 | **+10.42** | [1.8, 18.7] | 0.00073 | 73.14 | 69.69 |
| 6142 | 36 / 94 | 74.16 | 63.73 | **+10.43** | [−0.1, 20.5] | 0.019 | 66.61 | 63.73 |
| 1187 | 44 / 86 | 75.28 | 73.04 | +2.24 | [−7.1, 10.9] | 0.044 | 73.80 | 73.04 |
| **All seeds** | 123 / 267 | **76.64** | **68.67** | **+7.97** | **[2.5, 13.5]** | **2.3 × 10⁻⁵** | 71.18 | 68.67 |

(per-image mean IoU; the "all val" column is the same images as the reported score, averaged per image)

* The gap holds **within each class**: benign 77.31 vs 70.98 (+6.3), malignant 73.17 vs 65.16 (+8.0). So the class mix does not explain it.
* Leaked images almost never fail. Clean images have a long lower tail of failures (`figures/leakage_effect_assignment2.png`).
* Removing the leaked images lowers the per-image score by 0.8–3.4 points per seed (2.5 overall). That is **larger than the 1.77-point KAN-vs-MLP effect** in the paper's Table 5.

**Conclusion.** The random-split protocol rewards memorisation of duplicated scans. Effects of the size the paper uses to support its architecture (1–2 IoU points) are within the leakage bias and the split noise.

## Finding 2: the released code cannot produce the paper's MLP baseline (`--no_kan` is a no-op)
In `Seg_UKAN/archs.py` (commit b20bf63), `UKAN.__init__(..., no_kan=False, ...)` accepts the flag but builds its four `KANBlock`s (`block1`, `block2`, `dblock1`, `dblock2`) **without passing `no_kan` on**. So `train.py --no_kan` silently trains the full KAN model. Our 2-epoch smoke run with `--no_kan` reported 6.357 M parameters, the same as U-KAN. The `KANLayer` MLP branch itself (`nn.Linear` fc1–fc3) is correct; only the plumbing is missing. Consequence: the MLP×3 row of Table 5 cannot be reproduced with the public code.
**Our patch** (`kaggle/runner_template.py`, `[PATCH no_kan]`) adds `no_kan=no_kan` to the four blocks and asserts that the KAN and MLP models then have different parameter counts. After the patch: **U-KAN 6,356,689 parameters vs MLP variant 2,764,561**. The tokenized KAN blocks hold about 3.6 M of U-KAN's parameters, so a KAN-vs-MLP comparison also compares 2.3× more capacity. The paper does not discuss this.

A second, related fairness issue: `train.py` gives every parameter whose name contains `layer` and `fc` the KAN learning rate (1e-2), and that includes the MLP's `nn.Linear` layers. 1e-2 was tuned for KAN, so we train the MLP **twice**: with the authors' rule (`mlp_kanlr`) and with a uniform 1e-4 (`mlp_lr1e4`, the setting of UNeXt, the MLP-based model U-KAN builds on).

## Result 2: on a leakage-free split, KAN does not significantly beat MLP; ultrasound augmentation does help
All 12 runs finished (no crash, no pause). Outputs: `logs/clean_split_runs/`; tables and figures: `results_clean/` (`comparison_table.md`, `per_seed.csv`, `paired_tests.csv`, `figures/`).

**Test set** (130 images per seed, never used for training or model selection), mean ± SD over seeds 2981 / 6142 / 1187:

| Arm | Params | Test IoU (val.py) | Test Dice (val.py) | Test IoU per image | Precision | Recall | Images IoU<0.5 (of 130) | Epochs (early stop) |
|---|---|---|---|---|---|---|---|---|
| U-KAN (KAN layers) | 6.36 M | 59.56 ± 6.70 | 73.47 ± 5.31 | 62.86 ± 3.37 | 73.80 | 75.71 | 35.0 | 199 ± 37 |
| MLP layers, authors' LR rule | 2.77 M | 58.01 ± 7.29 | 71.90 ± 6.27 | 61.55 ± 3.08 | 75.35 | 72.69 | 39.0 | 211 ± 58 |
| MLP layers, uniform lr 1e-4 | 2.77 M | 57.89 ± 8.47 | 72.02 ± 6.85 | 61.11 ± 4.11 | 72.19 | 73.80 | 40.7 | 196 ± 11 |
| **U-KAN + ultrasound aug** | 6.36 M | **60.06 ± 9.37** | **73.79 ± 7.38** | **65.38 ± 4.61** | 74.60 | **79.26** | **32.0** | 220 ± 32 |

**Paired tests**: the same 390 test images (3 seeds × 130), per-image IoU, Wilcoxon signed-rank.

| Comparison | Checkpoint | Mean Δ IoU (points) | Per seed (2981 / 6142 / 1187) | Images better / worse | p |
|---|---|---|---|---|---|
| U-KAN − MLP (authors' LR) | best val | +1.31 | +3.38 / +1.95 / −1.38 | 200 / 172 | 0.10 |
| U-KAN − MLP (authors' LR) | last epoch | −0.74 | −1.36 / +1.57 / −2.43 | 182 / 186 | 0.54 |
| U-KAN − MLP (lr 1e-4) | best val | +1.75 | +3.30 / +0.76 / +1.19 | 199 / 169 | 0.11 |
| U-KAN − MLP (lr 1e-4) | last epoch | −0.64 | −1.27 / −0.58 / −0.07 | 186 / 171 | 0.78 |
| **U-KAN + aug − U-KAN** | best val | **+2.52** | +0.11 / +4.02 / +3.42 | 217 / 160 | **0.00043** |
| **U-KAN + aug − U-KAN** | last epoch | **+4.64** | +3.35 / +5.55 / +5.03 | 250 / 123 | **9.6 × 10⁻¹³** |

**What this shows**
1. **The KAN-vs-MLP advantage is not supported on clean data.** At the best-val checkpoint U-KAN is ahead of its MLP counterpart by 1.3–1.8 points, about the paper's 1.77. That difference is **not significant** (p = 0.10–0.11), and it **flips sign** at the last epoch (−0.6 to −0.7, p ≥ 0.54). The MLP variant gets this with **2.3× fewer parameters** and is faster at inference (see note). The MLP learning-rate choice (authors' rule vs 1e-4) makes no real difference.
2. **The split matters more than the architecture.** Every arm scores about 13 points higher on seed 6142's test split (≈ 67 % IoU) than on seeds 1187 and 2981 (≈ 54 %). The architecture effect is ≈ 1.5 points. A single-split, single-run ablation like the paper's Table 5 cannot separate the two.
3. **Ultrasound augmentation is a real improvement.** It gives +2.5 points per-image IoU at the best-val checkpoint (p = 4 × 10⁻⁴) and +4.6 points at the last epoch (p = 10⁻¹²). Per image it is positive in all 3 seeds, recall rises by 3.6 points, and there are fewer failures (32 vs 35 images with IoU < 0.5). There is no extra parameter and no inference cost. On the authors' batch-pooled metric (val.py) the mean gain is smaller (+0.5), and seed 2981 is slightly negative there (55.57 vs 57.47). The per-image metric is the better measure for lesion-level accuracy.
4. **Honest absolute numbers.** On a leakage-free test set, U-KAN reaches **59.6 ± 6.7 % IoU**. This compares with 68.9 ± 4.5 in our leaky reproduction and 63.38 ± 2.83 in the paper. Part of the drop comes from the smaller training set (≈ 451 vs 517 images) and different test images; Result 1 isolates the leakage effect in a controlled way.
5. **Selecting and reporting on the same small split is optimistic.** U-KAN's best val IoU (the paper protocol: selected and reported on the same 66-image split) averages 70.6 %, while the held-out test IoU of the same checkpoints is 59.6 %. Part of this 11-point gap is split difficulty; the rest is selection optimism.

*Note on time.* Training took 1.8–2.4 h per run (two runs sharing a T4). The test evaluation ran while other trainings shared the GPU, so the inference times it logged (U-KAN ≈ 21 ms, MLP ≈ 9 ms per image) are only valid relative to each other. The times reported in `comparison_table.md` come from a separate kernel on an otherwise idle T4 GPU (batch 1, 256×256, `ukan-gap-inference-timing` → `results_clean/inference_timing.json`): **U-KAN 13.48 ms/image, MLP variant 5.47 ms/image**, so the MLP variant is 2.5× faster at inference.

### Setup of Result 2
* Splits: duplicate-aware train/val/test (`splits/`, 3 seeds, ~451/66/130); a duplicate group never crosses two parts.
* Arms, each trained on all 3 seeds (12 runs):
  1. U-KAN
  2. MLP, authors' learning-rate rule (`--no_kan`, patched)
  3. MLP, uniform lr 1e-4
  4. U-KAN + strong ultrasound augmentation
* Training: early stopping on val loss (patience 50, min 100 epochs).
* Evaluation: the test set is scored with `eval_test.py` at the best-val epoch and at the last epoch.
* Compute: Kaggle T4×2, two self-contained kernels (`ukan-gap-clean-a`: seed 2981 + seed 1187 ukan/mlp_kanlr; `ukan-gap-clean-b`: seed 6142 + seed 1187 mlp_lr1e4/ukan_strong; plans in `kaggle/plan_clean_{a,b}.json`). Each kernel holds a job queue with 2 runs per GPU, restarts crashed runs from their last epoch, and stops cleanly before Kaggle's 12 h limit. A test kernel (`ukan-gap-runnertest`) checked the queue, crash, pause and evaluation paths before the real runs.
* Speed measured in the timing kernel: 35 s/epoch alone, 42 s/epoch with two runs per GPU; strong aug costs no extra time.

## References
* Li et al., U-KAN, AAAI 2025, arXiv:2406.02918 (v3 PDF: Table 1, Table 5, Implementation Details).
* A. Pawłowska, P. Karwat, N. Żołek, "Letter to the Editor. Re: Dataset of breast ultrasound images …", *Data in Brief*, 2023, doi:10.1016/j.dib.2023.109247. Duplicate list: Mendeley Data DIB-D-23-00350.
