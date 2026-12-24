# Duplicate Leakage in Breast Ultrasound Benchmarks: A Leakage-Free Re-Evaluation of U-KAN

Muhammad Saeed, Munawar Abbas, Haseeb Tariq. Department of Computer Science, Air University, Islamabad, Pakistan.

This repository contains the duplicate groups, splits, code and logs of our study of [U-KAN](https://github.com/CUHK-AIM-Group/U-KAN) (Li et al., AAAI 2025) on the BUSI breast ultrasound dataset.

## Findings

- **BUSI contains many duplicates.** We find 160 near-duplicate pairs among the 647 lesion images. Eight pairs carry conflicting benign and malignant labels.
- **Random splits leak.** In the random 80/20 splits of the U-KAN protocol, 28 to 34 % of the validation images have a duplicate in training. U-KAN scores 7.97 IoU points higher on those images (p = 2.3e-5).
- **The released `--no_kan` switch has no effect.** The constructor never passes it to the KAN blocks, so it trains the full KAN model. The fix is marked `[PATCH no_kan]` in `kaggle/runner_template.py`.
- **On leakage-free splits, KAN is not significantly better than MLP.** The difference is 1.3 to 1.8 IoU points (p = 0.10 to 0.11), and the MLP variant has 2.3 times fewer parameters.
- **Ultrasound-specific augmentation raises per-image IoU.** The gain is 2.5 points at the best-validation checkpoint (p = 4e-4) and 4.6 at the last epoch. On the batch-pooled IoU of the official code it is only 0.5 points at the best-validation checkpoint, and negative for two of the three seeds.
- **The conclusions hold when repeated and duplicate test images are grouped.** The 390 test cases are 316 unique images in 240 duplicate groups; see `results_clean/grouped_tests.csv`.

Test results on leakage-free splits, mean ± SD over three seeds:

| Model | Parameters | IoU (%) | Dice (%) | Per-image IoU (%) |
|---|---|---|---|---|
| U-KAN | 6.36 M | 59.56 ± 6.70 | 73.47 ± 5.31 | 62.86 ± 3.37 |
| MLP variant, authors' learning-rate rule | 2.77 M | 58.01 ± 7.29 | 71.90 ± 6.27 | 61.55 ± 3.08 |
| MLP variant, learning rate 1e-4 | 2.77 M | 57.89 ± 8.47 | 72.02 ± 6.85 | 61.11 ± 4.11 |
| U-KAN + ultrasound augmentation | 6.36 M | 60.06 ± 9.37 | 73.79 ± 7.38 | 65.38 ± 4.61 |

## Contents

| Path | Contents |
|---|---|
| `results/` | Duplicate pairs and groups, and leakage per validation image |
| `splits/` | Duplicate-aware train/validation/test splits for seeds 2981, 6142 and 1187 |
| `busi_leakage_audit.py`, `make_clean_splits.py` | Scripts that create the two folders above |
| `code/` | Training, test evaluation, leakage effect and final analysis |
| `kaggle/` | Kaggle runner, run plans and the notebooks that were run |
| `logs/` | Logs, configurations and metrics of the 12 clean-split runs and the earlier random-split runs |
| `results_clean/` | Final tables, paired tests and figures |
| `notebooks/` | Executed reproduction and leakage-effect notebooks |
| `docs/research_gap.md` | Full write-up |

## Data

The images are not included. Download [BUSI from Kaggle](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) and unpack `Dataset_BUSI_with_GT`. Our splits refer to its file names, for example `benign (1)`.

## Kaggle

- [ukan-gap-clean-a](https://www.kaggle.com/code/msaeedbuneri/ukan-gap-clean-a) and [ukan-gap-clean-b](https://www.kaggle.com/code/msaeedbuneri/ukan-gap-clean-b): the 12 training runs. The trained models are in the notebook outputs.
- [ukan-gap-inference-timing](https://www.kaggle.com/code/msaeedbuneri/ukan-gap-inference-timing): inference time on an idle T4 GPU.
- [Dataset with the splits and duplicate groups](https://www.kaggle.com/datasets/msaeedbuneri/ukan-busi-leakage-free-splits).

## Reproduce

```bash
pip install -r requirements.txt

# 1. Duplicate audit and leakage of the random splits
python busi_leakage_audit.py --busi <path>/Dataset_BUSI_with_GT --out results

# 2. Duplicate-aware splits
python make_clean_splits.py --pairs results/candidate_pairs.csv --ids results/duplicate_groups.csv --out splits

# 3. Training on Kaggle (T4 GPUs); repeat with plan_clean_b.json
python kaggle/build_kernel.py --user <kaggle-user> --slug ukan-gap-clean-a --plan kaggle/plan_clean_a.json
kaggle kernels push -p kaggle/kernels/ukan-gap-clean-a

# 4. Tables, paired tests and figures from the logs
python code/analyze_clean_runs.py --runs logs/clean_split_runs --out results_clean
python code/grouped_tests.py --runs logs/clean_split_runs --pairs results/candidate_pairs.csv --out results_clean/grouped_tests.csv
```

`code/train.py` is a modified copy of `Seg_UKAN/train.py` from the official U-KAN repository (commit `b20bf63`). Every change is marked `[PATCH ...]`. The Kaggle runner downloads the rest of the official code.

## Credits

- C. Li et al., "U-KAN Makes Strong Backbone for Medical Image Segmentation and Generation," AAAI 2025.
- W. Al-Dhabyani et al., "Dataset of breast ultrasound images," Data in Brief, 2020.
- A. Pawłowska et al., letter on duplicates in BUSI, Data in Brief, 2023.

Claude (Anthropic) was used to help write the analysis and training scripts.
