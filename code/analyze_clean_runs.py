"""
Aggregate the clean-split runs (downloaded Kaggle outputs) into the final tables and figures.

  python analyze_clean_runs.py --runs <dir containing clean_s<seed>_<arm>/ folders> --out ../results_clean

Writes:
  comparison_table.md / .csv  : mean ± SD over seeds of TEST metrics per arm (best-val ckpt and last ckpt)
  per_seed.csv                : every run
  paired_tests.csv            : arm vs arm on identical test images (Wilcoxon signed-rank on per-image IoU,
                                pooled over seeds) + per-seed mean differences
  figures/clean_test_iou.png, figures/clean_val_curves.png
"""
import argparse, os, json, glob, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ARMS = {'ukan': 'U-KAN (KAN layers)', 'mlp_kanlr': 'MLP layers, authors\' LR rule (fc lr 1e-2)',
        'mlp_lr1e4': 'MLP layers, uniform lr 1e-4', 'ukan_strong': 'U-KAN + ultrasound aug'}
PAIRS = [('ukan', 'mlp_kanlr'), ('ukan', 'mlp_lr1e4'), ('ukan_strong', 'ukan')]
SEEDS = [2981, 6142, 1187]


def ms(v):
    v = [x for x in v if x is not None and not pd.isna(x)]
    if not v:
        return '–'
    return '%.2f ± %.2f' % (np.mean(v), np.std(v, ddof=1)) if len(v) > 1 else '%.2f (n=1)' % v[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out + '/figures', exist_ok=True)

    rows, per_img = [], {}
    for d in sorted(glob.glob(os.path.join(a.runs, '**', 'clean_s*_*'), recursive=True)):
        m = re.match(r'clean_s(\d+)_(.+)$', os.path.basename(d))
        if not m or not os.path.isdir(d) or not os.path.exists(d + '/test_summary.json'):
            continue
        seed, arm = int(m.group(1)), m.group(2)
        S = json.load(open(d + '/test_summary.json'))
        r = dict(seed=seed, arm=arm, epochs=S['epochs_trained'], best_val_epoch=S['best_val_epoch'],
                 best_val_iou=S['best_val_iou'], params_M=S['params_M'], train_h=S.get('train_seconds', np.nan) / 3600,
                 s_per_epoch=S.get('mean_epoch_seconds'), infer_ms=S.get('inference_ms_per_image'))
        for ck in ('model', 'model_last'):
            for k, v in S.get(ck, {}).items():
                r[f'{ck}:{k}'] = v
            f = d + f'/test_{ck}_per_image.csv'
            if os.path.exists(f):
                per_img[(seed, arm, ck)] = pd.read_csv(f).set_index('image_id')
        L = pd.read_csv(d + '/log.csv')
        r['_log'] = L
        rows.append(r)
    if not rows:
        raise SystemExit('no finished clean runs with test_summary.json under ' + a.runs)
    R = pd.DataFrame(rows)
    R.drop(columns=['_log']).sort_values(['arm', 'seed']).to_csv(a.out + '/per_seed.csv', index=False)

    # ------------------------------------------------ comparison table (TEST set, never used for selection)
    T = []
    for arm in [x for x in ARMS if x in set(R.arm)]:
        g = R[R.arm == arm]
        T.append({'Arm': ARMS[arm], 'Seeds': len(g), 'Params (M)': '%.2f' % g.params_M.iloc[0],
                  'Test IoU (val.py)': ms(g['model:IoU_valpy']), 'Test Dice (val.py)': ms(g['model:Dice_valpy']),
                  'Precision': ms(g['model:Precision']), 'Recall': ms(g['model:Recall']),
                  'Test IoU, last epoch': ms(g['model_last:IoU_valpy']),
                  'Test IoU per image': ms(g['model:IoU_per_image']),
                  'Images IoU<0.5': ms(g['model:n_iou_below_0.5']),
                  'Epochs (early stop)': ms(g.epochs), 'Train time (h, T4 shared)': ms(g.train_h),
                  'Inference (ms/img, T4)': ms(g.infer_ms)})
    T = pd.DataFrame(T)
    T.to_csv(a.out + '/comparison_table.csv', index=False)
    with open(a.out + '/comparison_table.md', 'w', encoding='utf-8') as f:
        f.write('Test set of the duplicate-aware split (130 images per seed, never used for training or model '
                'selection). Mean ± SD over seeds %s. "val.py" = authors\' protocol (IoU pooled per batch of 8).\n\n'
                % sorted(set(R.seed)))
        f.write('| ' + ' | '.join(T.columns) + ' |\n|' + '---|' * len(T.columns) + '\n')
        for _, row in T.iterrows():
            f.write('| ' + ' | '.join(str(v) for v in row.values) + ' |\n')
    print(T.to_string(index=False))

    # ------------------------------------------------ paired tests on identical test images
    P = []
    for x, y in PAIRS:
        for ck in ('model', 'model_last'):
            diffs, seed_d = [], []
            for s in SEEDS:
                if (s, x, ck) in per_img and (s, y, ck) in per_img:
                    A, B = per_img[(s, x, ck)], per_img[(s, y, ck)]
                    ids = A.index.intersection(B.index)
                    d = (A.loc[ids, 'iou'] - B.loc[ids, 'iou']).values
                    diffs.extend(d); seed_d.append((s, 100 * d.mean()))
            if not diffs:
                continue
            diffs = np.array(diffs)
            p = wilcoxon(diffs).pvalue if np.any(diffs != 0) else 1.0
            P.append({'comparison': f'{x} - {y}', 'checkpoint': ck, 'n images': len(diffs), 'seeds': len(seed_d),
                      'mean diff IoU (points)': round(100 * diffs.mean(), 2),
                      'per-seed diffs': ', '.join('%d: %+.2f' % (s, v) for s, v in seed_d),
                      'images better / worse': '%d / %d' % ((diffs > 0).sum(), (diffs < 0).sum()),
                      'Wilcoxon p (two-sided)': '%.3g' % p})
    P = pd.DataFrame(P)
    P.to_csv(a.out + '/paired_tests.csv', index=False)
    print('\n' + P.to_string(index=False))

    # ------------------------------------------------ figures
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms = [x for x in ARMS if x in set(R.arm)]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, arm in enumerate(arms):
        g = R[R.arm == arm]
        ax.bar(i, g['model:IoU_valpy'].mean(), color='#cccccc', edgecolor='k')
        ax.scatter([i] * len(g), g['model:IoU_valpy'], c='k', zorder=3, s=18)
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([ARMS[x].replace(', ', ',\n') for x in arms], fontsize=8)
    ax.set_ylabel('test IoU (%)'); ax.set_title('Leakage-free BUSI test set (dots = seeds)')
    lo = R['model:IoU_valpy'].min(); ax.set_ylim(max(0, lo - 10), None)
    plt.tight_layout(); fig.savefig(a.out + '/figures/clean_test_iou.png', dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    colors = dict(zip(ARMS, ['#2e86ab', '#d1495b', '#edae49', '#3a9d3a']))
    for _, r in R.iterrows():
        L = r['_log']
        ax[0].plot(L.epoch + 1, 100 * L.val_iou, color=colors[r.arm], alpha=0.6, lw=1,
                   label=ARMS[r.arm] if r.seed == R[R.arm == r.arm].seed.min() else None)
        ax[1].plot(L.epoch + 1, L.val_loss, color=colors[r.arm], alpha=0.6, lw=1)
    ax[0].set_ylabel('val IoU (%)'); ax[1].set_ylabel('val loss')
    for x in ax: x.set_xlabel('epoch')
    ax[0].legend(fontsize=7); plt.tight_layout(); fig.savefig(a.out + '/figures/clean_val_curves.png', dpi=150)
    print('\nwritten to', a.out)


if __name__ == '__main__':
    main()
