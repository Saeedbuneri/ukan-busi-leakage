Test set of the duplicate-aware split (130 images per seed, never used for training or model selection). Mean ± SD over seeds [1187, 2981, 6142]. "val.py" = authors' protocol (IoU pooled per batch of 8).

| Arm | Seeds | Params (M) | Test IoU (val.py) | Test Dice (val.py) | Precision | Recall | Test IoU, last epoch | Test IoU per image | Images IoU<0.5 | Epochs (early stop) | Train time (h, T4 shared) | Inference (ms/img, T4) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-KAN (KAN layers) | 3 | 6.36 | 59.56 ± 6.70 | 73.47 ± 5.31 | 73.80 ± 5.09 | 75.71 ± 3.63 | 59.39 ± 7.98 | 62.86 ± 3.37 | 35.00 ± 4.36 | 199.00 ± 36.59 | 2.21 ± 0.45 | 20.95 ± 3.84 |
| MLP layers, authors' LR rule (fc lr 1e-2) | 3 | 2.77 | 58.01 ± 7.29 | 71.90 ± 6.27 | 75.35 ± 4.19 | 72.69 ± 3.99 | 58.67 ± 4.40 | 61.55 ± 3.08 | 39.00 ± 2.65 | 210.67 ± 58.45 | 1.81 ± 0.06 | 9.28 ± 3.03 |
| MLP layers, uniform lr 1e-4 | 3 | 2.77 | 57.89 ± 8.47 | 72.02 ± 6.85 | 72.19 ± 5.40 | 73.80 ± 3.47 | 60.17 ± 5.17 | 61.11 ± 4.11 | 40.67 ± 3.79 | 196.00 ± 11.27 | 1.82 ± 0.38 | 8.58 ± 3.12 |
| U-KAN + ultrasound aug | 3 | 6.36 | 60.06 ± 9.37 | 73.79 ± 7.38 | 74.60 ± 3.74 | 79.26 ± 7.42 | 61.17 ± 7.96 | 65.38 ± 4.61 | 32.00 ± 6.08 | 220.33 ± 32.02 | 2.37 ± 0.24 | 20.75 ± 6.80 |
