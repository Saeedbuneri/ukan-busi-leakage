"""
Duplicate-aware ("clean") train / val / test splits of the 647 BUSI images.

* Grouping: two images are in the same group if they are near-duplicates under a LOOSE
  threshold (pHash Hamming <= 12 or NCC >= 0.90 on 64x64), i.e. looser than the audit
  threshold (6 / 0.95), so that same-scan / same-lesion frames found just below the audit
  threshold are kept together as well. Groups are connected components (largest = 8 images).
* A group never crosses train / val / test.
* Per seed (2981, 6142, 1187, same seeds as the paper): groups are shuffled and assigned,
  separately for groups whose images are mostly benign and mostly malignant (class
  stratification), until test >= 20 % and val >= 10 % of that class; the rest is train.
* test (about 130 images, the same size as the paper's validation split) is never used for
  training or model selection; val (about 65 images) selects the best epoch; train ~452.

All 647 images are kept (same data as the paper); only the split changes.

Usage: python make_clean_splits.py --pairs results/candidate_pairs.csv --ids results/duplicate_groups.csv --out splits
"""
import argparse, json, os, collections, random
import pandas as pd

SEEDS = [2981, 6142, 1187]
PH_T, NCC_T = 12, 0.90
TEST_FRAC, VAL_FRAC = 0.20, 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    P = pd.read_csv(a.pairs)
    ids = sorted(pd.read_csv(a.ids).image_id.tolist())
    par = {i: i for i in ids}

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    E = P[(P.phash_dist <= PH_T) | (P.ncc >= NCC_T) | P.exact]
    for _, r in E.iterrows():
        par[f(r.a)] = f(r.b)
    groups = collections.defaultdict(list)
    for i in ids:
        groups[f(i)].append(i)
    groups = sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])

    def cls(g):
        n_mal = sum(x.startswith('malignant') for x in g)
        return 'malignant' if n_mal * 2 > len(g) else 'benign'

    summary = {'grouping': {'phash_le': PH_T, 'ncc_ge': NCC_T, 'n_groups': len(groups),
                            'largest_group': max(len(g) for g in groups)}, 'seeds': {}}
    for s in SEEDS:
        rng = random.Random(s)
        split = {'train': [], 'val': [], 'test': []}
        for c in ('benign', 'malignant'):
            gs = [g for g in groups if cls(g) == c]
            rng.shuffle(gs)
            n = sum(len(g) for g in gs)
            t = v = 0
            for g in gs:
                if t < TEST_FRAC * n:
                    split['test'] += g; t += len(g)
                elif v < VAL_FRAC * n:
                    split['val'] += g; v += len(g)
                else:
                    split['train'] += g
        split = {k: sorted(v) for k, v in split.items()}
        # sanity: no group crosses the parts, nothing lost
        where = {i: k for k, v in split.items() for i in v}
        assert len(where) == len(ids)
        assert all(len({where[i] for i in g}) == 1 for g in groups)
        # leakage check under the loose threshold: no pair crosses train <-> val/test
        cross = sum(1 for _, r in E.iterrows() if where[r.a] != where[r.b])
        assert cross == 0
        json.dump(split, open(os.path.join(a.out, f'busi_clean_split_seed{s}.json'), 'w'), indent=1)
        summary['seeds'][s] = {k: len(v) for k, v in split.items()}
        summary['seeds'][s]['test_malignant'] = sum(x.startswith('malignant') for x in split['test'])
        print(s, summary['seeds'][s])
    json.dump(summary, open(os.path.join(a.out, 'splits_summary.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
