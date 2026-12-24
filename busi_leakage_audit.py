"""
BUSI train/validation leakage audit for the U-KAN protocol.

Rebuilds exactly the 647-image list and the three random 80/20 splits used by the
authors' Seg_UKAN/train.py (sorted file ids, sklearn train_test_split, test_size=0.2,
random_state = dataseed in {2981, 6142, 1187}), then finds exact and near-duplicate
images in the dataset and counts how many validation images have a duplicate in the
training split of the same seed.

Near-duplicate test (two complementary image fingerprints, computed on grayscale):
  * pHash  : 64-bit DCT perceptual hash of the 32x32 image (robust to resizing /
             re-encoding / small intensity changes); Hamming distance <= PHASH_T
  * NCC    : normalised cross-correlation of the 64x64 image (catches pairs that are
             the same scan with different crops/annotations); NCC >= NCC_T
A pair is a duplicate if pHash distance <= PHASH_T  OR  NCC >= NCC_T.
Thresholds were chosen by visual inspection of the borderline pairs
(see figures/near_threshold_pairs.png).

Usage:
  python busi_leakage_audit.py --busi "<path>/Dataset_BUSI_with_GT" --out <out_dir>
"""
import argparse, os, json, itertools
import numpy as np, cv2, pandas as pd
from sklearn.model_selection import train_test_split

SEEDS = [2981, 6142, 1187]
PHASH_T = 6
NCC_T = 0.95


def list_busi(root):
    """Same rule as the Assignment 2 notebook (prepare_busi): benign + malignant, non-mask pngs."""
    found = {}
    for r, _, files in os.walk(root):
        if os.path.basename(r).lower() not in ('benign', 'malignant'):
            continue
        for f in files:
            if f.lower().endswith('.png') and '_mask' not in f:
                found.setdefault(f, r)
    items = []
    for f, r in sorted(found.items()):
        stem = f[:-4]
        masks = sorted(m for m in os.listdir(r) if m.startswith(stem + '_mask') and m.lower().endswith('.png'))
        if masks:
            items.append((stem, os.path.join(r, f), [os.path.join(r, m) for m in masks]))
    return items


def read_gray(p):
    a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    return a


def read_mask(paths, size):
    m = None
    for p in paths:
        k = read_gray(p)
        m = k if m is None else np.maximum(m, k)
    return cv2.resize((m > 127).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)


def phash(g):
    s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8]
    med = np.median(d.flatten()[1:])
    return (d > med).flatten()


def ncc_vec(g):
    s = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    s -= s.mean()
    n = np.linalg.norm(s)
    return s / n if n > 0 else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--busi', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    items = list_busi(a.busi)
    ids = [i for i, _, _ in items]
    print('images:', len(ids))
    imgs = {i: read_gray(p) for i, p, _ in items}
    md5 = {i: hash(imgs[i].tobytes()) for i in ids}
    H = np.array([phash(imgs[i]) for i in ids])
    V = np.array([ncc_vec(imgs[i]) for i in ids])
    M = {i: read_mask(m, (64, 64)) for i, _, m in items}

    # pairwise fingerprints
    ham = (H[:, None, :] != H[None, :, :]).sum(-1)
    ncc = V @ V.T
    n = len(ids)
    rows = []
    for x, y in itertools.combinations(range(n), 2):
        exact = md5[ids[x]] == md5[ids[y]] and imgs[ids[x]].shape == imgs[ids[y]].shape
        dup = exact or ham[x, y] <= PHASH_T or ncc[x, y] >= NCC_T
        if dup or ham[x, y] <= PHASH_T + 6 or ncc[x, y] >= NCC_T - 0.05:
            mi = M[ids[x]] & M[ids[y]]
            mu = M[ids[x]] | M[ids[y]]
            rows.append(dict(a=ids[x], b=ids[y], exact=bool(exact), phash_dist=int(ham[x, y]),
                             ncc=round(float(ncc[x, y]), 4), mask_iou=round(float(mi.sum() / max(mu.sum(), 1)), 3),
                             cross_class=ids[x].split(' ')[0] != ids[y].split(' ')[0], duplicate=bool(dup)))
    pairs = pd.DataFrame(rows).sort_values(['duplicate', 'ncc'], ascending=[False, False])
    pairs.to_csv(os.path.join(a.out, 'candidate_pairs.csv'), index=False)
    dup = pairs[pairs.duplicate]

    # duplicate groups (connected components)
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for _, r in dup.iterrows():
        parent[find(r.a)] = find(r.b)
    groups = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    multi = [sorted(g) for g in groups.values() if len(g) > 1]
    group_of = {i: find(i) for i in ids}
    pd.DataFrame({'image_id': ids, 'group': [group_of[i] for i in ids],
                  'group_size': [len(groups[group_of[i]]) for i in ids]}).to_csv(
        os.path.join(a.out, 'duplicate_groups.csv'), index=False)

    summary = dict(n_images=n, n_duplicate_pairs=int(len(dup)), n_exact_pairs=int(dup.exact.sum()),
                   n_cross_class_pairs=int(dup.cross_class.sum()), n_groups_size_gt1=len(multi),
                   n_images_in_groups=int(sum(len(g) for g in multi)),
                   n_redundant_images=int(sum(len(g) - 1 for g in multi)),
                   thresholds=dict(phash_hamming_le=PHASH_T, ncc_ge=NCC_T), seeds={})

    # leakage per seed
    per_img = []
    for s in SEEDS:
        tr, va = train_test_split(ids, test_size=0.2, random_state=s)
        trs = set(tr)
        leaked = []
        for v in va:
            partners = [j for j in groups[group_of[v]] if j != v and j in trs]
            if partners:
                leaked.append(v)
            per_img.append(dict(seed=s, image_id=v, leaked=bool(partners), train_partners=';'.join(partners)))
        summary['seeds'][s] = dict(n_train=len(tr), n_val=len(va), n_val_leaked=len(leaked),
                                   pct_val_leaked=round(100 * len(leaked) / len(va), 1),
                                   first_val_ids_sorted=sorted(va)[:4])
        print(s, summary['seeds'][s])
    pd.DataFrame(per_img).to_csv(os.path.join(a.out, 'val_leakage_per_image.csv'), index=False)
    json.dump(summary, open(os.path.join(a.out, 'leakage_summary.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'seeds'}, indent=2))


if __name__ == '__main__':
    main()
