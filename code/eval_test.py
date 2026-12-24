"""
Score a trained U-KAN / U-KAN(--no_kan) run on the held-out TEST part of a clean split.

Run from inside Seg_UKAN (uses the authors' archs.py, dataset.py, metrics.py):
  python eval_test.py --run_dir outputs/<run> --split_file splits/busi_clean_split_seed2981.json --data_dir <dir>

For each checkpoint (model.pth = best val-IoU epoch, model_last.pth = last trained epoch) it writes
  test_<ckpt>_per_image.csv : per-image IoU, Dice, precision, recall, pred/GT area, class
  test_summary.json          : authors' protocol (iou_score per batch of 8, averaged over batches,
                               exactly as val.py) + per-image means + pooled IoU + #IoU<0.5
"""
import argparse, os, json
import numpy as np, pandas as pd, torch, yaml
from albumentations import Resize
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
import archs
from dataset import Dataset
from metrics import iou_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build(cfg):
    m = archs.__dict__[cfg['arch']](cfg['num_classes'], cfg['input_channels'], cfg['deep_supervision'],
                                    embed_dims=cfg['input_list'], no_kan=cfg['no_kan'])
    return m.to(DEVICE).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--split_file', required=True)
    ap.add_argument('--data_dir', required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(a.run_dir, 'config.yml')))
    test_ids = json.load(open(a.split_file))['test']
    ds = Dataset(img_ids=test_ids,
                 img_dir=os.path.join(a.data_dir, cfg['dataset'], 'images'),
                 mask_dir=os.path.join(a.data_dir, cfg['dataset'], 'masks'),
                 img_ext='.png', mask_ext='_mask.png', num_classes=cfg['num_classes'],
                 transform=Compose([Resize(cfg['input_h'], cfg['input_w']), transforms.Normalize()]))
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg['batch_size'], shuffle=False, num_workers=2)

    summary = {'run': os.path.basename(a.run_dir.rstrip('/')), 'no_kan': cfg['no_kan'],
               'aug': cfg.get('aug', 'base'), 'split_file': os.path.basename(a.split_file),
               'n_test': len(test_ids)}
    log = pd.read_csv(os.path.join(a.run_dir, 'log.csv'))
    summary['epochs_trained'] = int(len(log))
    summary['best_val_epoch'] = int(log.val_iou.idxmax()) + 1
    summary['best_val_iou'] = round(float(log.val_iou.max()) * 100, 2)
    if 'epoch_seconds' in log:
        summary['train_seconds'] = round(float(log.epoch_seconds.sum()), 1)
        summary['mean_epoch_seconds'] = round(float(log.epoch_seconds.mean()), 2)
    summary['params_M'] = None

    for ck in ('model.pth', 'model_last.pth'):
        p = os.path.join(a.run_dir, ck)
        if not os.path.exists(p):
            continue
        model = build(cfg)
        model.load_state_dict(torch.load(p, map_location=DEVICE))
        summary['params_M'] = round(sum(x.numel() for x in model.parameters()) / 1e6, 3)
        batch_iou, batch_dice, rows = [], [], []
        inter_all = union_all = 0
        with torch.no_grad():
            for x, y, meta in loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                iou, dice, _ = iou_score(out, y)          # authors' protocol (val.py)
                batch_iou.append(iou); batch_dice.append(dice)
                pr = (torch.sigmoid(out) > 0.5).cpu().numpy()[:, 0]
                gt = (y > 0.5).cpu().numpy()[:, 0]
                for k, iid in enumerate(meta['img_id']):
                    tp = int((pr[k] & gt[k]).sum()); fp = int((pr[k] & ~gt[k]).sum()); fn = int((~pr[k] & gt[k]).sum())
                    inter_all += tp; union_all += tp + fp + fn
                    rows.append(dict(image_id=iid, cls=iid.split(' ')[0],
                                     iou=tp / max(tp + fp + fn, 1), dice=2 * tp / max(2 * tp + fp + fn, 1),
                                     precision=tp / max(tp + fp, 1) if tp + fp else 0.0,
                                     recall=tp / max(tp + fn, 1), gt_area=int(gt[k].sum()), pred_area=int(pr[k].sum())))
        df = pd.DataFrame(rows)
        tag = ck.replace('.pth', '')
        df.to_csv(os.path.join(a.run_dir, f'test_{tag}_per_image.csv'), index=False)
        summary[tag] = {
            'IoU_valpy': round(100 * float(np.mean(batch_iou)), 2),
            'Dice_valpy': round(100 * float(np.mean(batch_dice)), 2),
            'IoU_per_image': round(100 * df.iou.mean(), 2), 'Dice_per_image': round(100 * df.dice.mean(), 2),
            'Precision': round(100 * df.precision.mean(), 2), 'Recall': round(100 * df.recall.mean(), 2),
            'IoU_pooled': round(100 * inter_all / max(union_all, 1), 2),
            'n_iou_below_0.5': int((df.iou < 0.5).sum()), 'n_iou_zero': int((df.iou == 0).sum()),
        }
        print(ck, summary[tag], flush=True)

    # inference time (batch 1, 256x256, after warm-up)
    if torch.cuda.is_available():
        model = build(cfg); x = torch.randn(1, 3, cfg['input_h'], cfg['input_w'], device=DEVICE)
        with torch.no_grad():
            for _ in range(20): model(x)
            torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
            for _ in range(100): model(x)
            e.record(); torch.cuda.synchronize()
        summary['inference_ms_per_image'] = round(s.elapsed_time(e) / 100, 2)
        summary['gpu'] = torch.cuda.get_device_name(0)
    json.dump(summary, open(os.path.join(a.run_dir, 'test_summary.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
