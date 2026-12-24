"""
Robustness check of the paired tests: account for repeated and near-duplicate test images.

The three test sets (130 images each) overlap, and duplicates of an image can sit in the same
test set, so the 390 paired differences are not independent. Here the differences of all images
in one duplicate group (loose grouping of make_clean_splits.py) are averaged over images and
seeds, and the Wilcoxon signed-rank test is run on one value per group. The confidence interval
of the mean difference comes from a bootstrap that resamples whole groups.

  python code/grouped_tests.py --runs logs/clean_split_runs --pairs results/candidate_pairs.csv --out results_clean/grouped_tests.csv
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

SEEDS = [2981, 6142, 1187]
PAIRS = [('ukan', 'mlp_kanlr'), ('ukan', 'mlp_lr1e4'), ('ukan_strong', 'ukan')]
PH_T, NCC_T = 12, 0.90  # same thresholds as make_clean_splits.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()

    P = pd.read_csv(a.pairs)
    parent = {}

    def find(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            i = parent[i]
        return i
    for _, r in P[(P.phash_dist <= PH_T) | (P.ncc >= NCC_T) | P.exact].iterrows():
        parent[find(r.a)] = find(r.b)

    def iou(seed, arm, ck):
        f = os.path.join(a.runs, f'clean_s{seed}_{arm}', f'test_{ck}_per_image.csv')
        return pd.read_csv(f).set_index('image_id').iou

    rows = []
    for x, y in PAIRS:
        for ck in ('model', 'model_last'):
            d = pd.concat([(iou(s, x, ck) - iou(s, y, ck)).rename('d') for s in SEEDS]).reset_index()
            assert d.d.notna().all()
            if d.d.abs().max() <= 1:
                d['d'] *= 100
            g = d.groupby(d.image_id.map(find)).d.agg(['sum', 'count', 'mean'])
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(g), (a.boot, len(g)))
            b = g['sum'].values[idx].sum(1) / g['count'].values[idx].sum(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append({'comparison': f'{x} - {y}', 'checkpoint': ck, 'n pairs': len(d),
                         'n unique images': d.image_id.nunique(), 'n groups': len(g),
                         'mean diff IoU (points)': round(d.d.mean(), 2),
                         'CI low': round(lo, 2), 'CI high': round(hi, 2),
                         'p image-level': float('%.3g' % wilcoxon(d.d).pvalue),
                         'p group-level': float('%.3g' % wilcoxon(g['mean']).pvalue)})
    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)
    print(R.to_string(index=False))


if __name__ == '__main__':
    main()
