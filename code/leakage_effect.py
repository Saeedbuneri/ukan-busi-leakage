"""
Does leakage inflate U-KAN's BUSI score?  Uses the EXISTING Assignment 2 predictions (no training).

For each baseline run (random 80/20 split, seed s), every validation image is either
  leaked : a near-duplicate of it is in the training split of that seed
  clean  : no near-duplicate in training
(from results/val_leakage_per_image.csv, made by busi_leakage_audit.py).
Per-image IoU / Dice are computed from out_val/<id>.jpg against the ground-truth mask, then
compared between the two groups (Mann-Whitney U, one-sided: leaked > clean).

Colab (after Steps 1-4 of the project notebook have restored the data):
  !python leakage_effect.py --runs /content/drive/MyDrive/UKAN_Assignment/outputs \
        --gt /content/ukan_data/busi/masks/0 --leak val_leakage_per_image.csv --out leakage_effect
"""
import argparse, os, json
import numpy as np, pandas as pd, cv2
from scipy.stats import mannwhitneyu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True, help='folder that contains busi_UKAN_seed<seed>/out_val')
    ap.add_argument('--gt', required=True, help='folder with <id>_mask.png')
    ap.add_argument('--leak', required=True)
    ap.add_argument('--out', default='leakage_effect')
    ap.add_argument('--size', type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = pd.read_csv(a.leak)
    rows = []
    for seed, g in L.groupby('seed'):
        od = os.path.join(a.runs, f'busi_UKAN_seed{seed}', 'out_val')
        for _, r in g.iterrows():
            pp = None
            for ext in ('.jpg', '.png'):
                for cand in (os.path.join(od, r.image_id + ext), os.path.join(od, '0', r.image_id + ext)):
                    if os.path.exists(cand):
                        pp = cand
            if pp is None:
                print('missing prediction', seed, r.image_id); continue
            pr = cv2.imread(pp, cv2.IMREAD_GRAYSCALE) > 127
            gt = cv2.imread(os.path.join(a.gt, r.image_id + '_mask.png'), cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, pr.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
            tp = (pr & gt).sum(); fp = (pr & ~gt).sum(); fn = (~pr & gt).sum()
            rows.append(dict(seed=seed, image_id=r.image_id, leaked=bool(r.leaked),
                             iou=tp / max(tp + fp + fn, 1), dice=2 * tp / max(2 * tp + fp + fn, 1)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, 'leakage_effect_per_image.csv'), index=False)
    out = {}
    for key, sub in list(D.groupby('seed')) + [('all', D)]:
        lk, cl = sub[sub.leaked], sub[~sub.leaked]
        p = mannwhitneyu(lk.iou, cl.iou, alternative='greater').pvalue if len(lk) and len(cl) else None
        out[str(key)] = dict(n_leaked=len(lk), n_clean=len(cl),
                             iou_leaked=round(100 * lk.iou.mean(), 2), iou_clean=round(100 * cl.iou.mean(), 2),
                             dice_leaked=round(100 * lk.dice.mean(), 2), dice_clean=round(100 * cl.dice.mean(), 2),
                             gap_iou=round(100 * (lk.iou.mean() - cl.iou.mean()), 2),
                             iou_all=round(100 * sub.iou.mean(), 2), mannwhitney_p=p)
        print(key, out[str(key)])
    json.dump(out, open(os.path.join(a.out, 'leakage_effect_summary.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
