"""
U-KAN Seg_UKAN/train.py  -  patched copy for the DL Lab Project (Fall 2026)
Base: official repository https://github.com/CUHK-AIM-Group/U-KAN, commit b20bf63, Seg_UKAN/train.py

Every change against the official file is marked with  # [PATCH ...]  and listed here:

  [PATCH device]     .cuda() -> .to(DEVICE); DEVICE = cuda if available, else cpu (identical on GPU).
  [PATCH speed]      the unused per-batch indicators() call (7 medpy metrics incl. Hausdorff) is skipped.
                     Its values were never used, so training and logged metrics are unchanged.
  [PATCH resume]     --resume: full checkpoint (model, optimizer, scheduler, log, best IoU, trigger,
                     accumulated training time) after every epoch + backup every --backup_every epochs.
  [PATCH aug]        --aug {base,strong}. base = the authors' pipeline (RandomRotate90 + Flip) and is
                     bit-for-bit the original transform. strong = base + ultrasound-specific augmentation
                     (ShiftScaleRotate, RandomBrightnessContrast / RandomGamma, MultiplicativeNoise).
  [PATCH drop]       --drop_rate / --drop_path_rate are passed to archs.UKAN (both default 0 = original).
  [PATCH timing]     log.csv gets an extra column 'epoch_seconds' (wall time of train + validation of
                     that epoch), so the training time of a run is known even when it is split over
                     several Colab sessions.
  [PATCH flip]       albumentations >= 1.4 removed Flip(); an equivalent OneOf is used only in that case.

  Added for the research-gap study (11_gap_analysis):
  [PATCH split]      --split_file JSON {"train": [...], "val": [...], "test": [...]}: duplicate-aware
                     split. train/val are used for training / best-epoch selection; test is never
                     loaded here. Without --split_file the original random 80/20 split is used.
  [PATCH last]       model_last.pth (weights after the final epoch) is saved when the run finishes,
                     so the test set can also be scored without any checkpoint selection.
  [PATCH walltime]   --max_hours H: stop cleanly after the epoch during which H hours of this session
                     have passed (resume checkpoint already written), so a Kaggle session never hits
                     its hard limit; the next session continues with --resume.
  [PATCH earlystop]  --es_metric {iou,loss} and --min_epochs: --early_stopping N stops after N epochs
                     without improvement of val IoU (original) or val loss, never before --min_epochs.
                     The cosine schedule keeps T_max = --epochs. model.pth is still the best-val-IoU
                     epoch (as in the paper); model_last.pth is the epoch at which training stopped.
                     Chosen setting (replayed on the 6 Assignment-2 logs): loss, patience 50, min 100
                     -> mean stop ~epoch 237, at most 0.8 IoU points below the full 400-epoch best.

Required companion patch (done by the notebook): append  __all__ = ['UKAN']  to archs.py.
"""
import argparse
import os
from collections import OrderedDict
from glob import glob
import random
import numpy as np

import pandas as pd
import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # [PATCH device]
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import yaml

import cv2  # [PATCH aug] border mode constant for ShiftScaleRotate
import albumentations as A  # [PATCH aug]
from albumentations.augmentations import transforms

from albumentations.core.composition import Compose, OneOf
from sklearn.model_selection import train_test_split
from torch.optim import lr_scheduler
from tqdm import tqdm
from albumentations import RandomRotate90, Resize

import archs

import losses
from dataset import Dataset

from metrics import iou_score, indicators

from utils import AverageMeter, str2bool

from tensorboardX import SummaryWriter

import shutil
import time as _time  # [PATCH resume/timing]
import json           # [PATCH resume]
import os
import subprocess

from pdb import set_trace as st


ARCH_NAMES = archs.__all__
LOSS_NAMES = losses.__all__
LOSS_NAMES.append('BCEWithLogitsLoss')


def list_type(s):
    str_list = s.split(',')
    int_list = [int(a) for a in str_list]
    return int_list


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default=None,
                        help='model name: (default: arch+timestamp)')
    parser.add_argument('--epochs', default=400, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-b', '--batch_size', default=8, type=int,
                        metavar='N', help='mini-batch size (default: 16)')

    parser.add_argument('--dataseed', default=2981, type=int,
                        help='')

    # model
    parser.add_argument('--arch', '-a', metavar='ARCH', default='UKAN')

    parser.add_argument('--deep_supervision', default=False, type=str2bool)
    parser.add_argument('--input_channels', default=3, type=int,
                        help='input channels')
    parser.add_argument('--num_classes', default=1, type=int,
                        help='number of classes')
    parser.add_argument('--input_w', default=256, type=int,
                        help='image width')
    parser.add_argument('--input_h', default=256, type=int,
                        help='image height')
    parser.add_argument('--input_list', type=list_type, default=[128, 160, 256])

    # loss
    parser.add_argument('--loss', default='BCEDiceLoss',
                        choices=LOSS_NAMES,
                        help='loss: ' +
                        ' | '.join(LOSS_NAMES) +
                        ' (default: BCEDiceLoss)')

    # dataset
    parser.add_argument('--dataset', default='busi', help='dataset name')
    parser.add_argument('--data_dir', default='inputs', help='dataset dir')

    parser.add_argument('--output_dir', default='outputs', help='ouput dir')


    # optimizer
    parser.add_argument('--optimizer', default='Adam',
                        choices=['Adam', 'SGD'],
                        help='loss: ' +
                        ' | '.join(['Adam', 'SGD']) +
                        ' (default: Adam)')

    parser.add_argument('--lr', '--learning_rate', default=1e-4, type=float,
                        metavar='LR', help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float,
                        help='momentum')
    parser.add_argument('--weight_decay', default=1e-4, type=float,
                        help='weight decay')
    parser.add_argument('--nesterov', default=False, type=str2bool,
                        help='nesterov')

    parser.add_argument('--kan_lr', default=1e-2, type=float,
                        metavar='LR', help='initial learning rate')
    parser.add_argument('--kan_weight_decay', default=1e-4, type=float,
                        help='weight decay')

    # scheduler
    parser.add_argument('--scheduler', default='CosineAnnealingLR',
                        choices=['CosineAnnealingLR', 'ReduceLROnPlateau', 'MultiStepLR', 'ConstantLR'])
    parser.add_argument('--min_lr', default=1e-5, type=float,
                        help='minimum learning rate')
    parser.add_argument('--factor', default=0.1, type=float)
    parser.add_argument('--patience', default=2, type=int)
    parser.add_argument('--milestones', default='1,2', type=str)
    parser.add_argument('--gamma', default=2/3, type=float)
    parser.add_argument('--early_stopping', default=-1, type=int,
                        metavar='N', help='early stopping (default: -1)')
    parser.add_argument('--cfg', type=str, metavar="FILE", help='path to config file', )
    parser.add_argument('--num_workers', default=4, type=int)

    parser.add_argument('--no_kan', action='store_true')

    # [PATCH aug] augmentation pipeline
    parser.add_argument('--aug', default='base', choices=['base', 'strong'],
                        help="base = authors' RandomRotate90+Flip; strong = base + ultrasound-specific aug")
    # [PATCH drop] regularisation already built into archs.UKAN (default 0 = original)
    parser.add_argument('--drop_rate', default=0.0, type=float, help='dropout inside the KAN blocks')
    parser.add_argument('--drop_path_rate', default=0.0, type=float, help='stochastic depth of the KAN blocks')
    # [PATCH resume]
    parser.add_argument('--resume', action='store_true',
                        help='resume from resume_checkpoint.pth if present')
    parser.add_argument('--backup_every', default=25, type=int,
                        help='extra checkpoint_epoch_XXX.pth every N epochs (0 = never)')
    parser.add_argument('--keep_backups', default=2, type=int,
                        help='number of backup checkpoints to keep (0 = keep all)')
    # [PATCH split] / [PATCH walltime]
    parser.add_argument('--split_file', default=None, type=str,
                        help='JSON with train/val/test image ids (duplicate-aware split)')
    parser.add_argument('--max_hours', default=0.0, type=float,
                        help='stop cleanly after this many hours in this session (0 = no limit)')
    # [PATCH earlystop] --early_stopping N now counts epochs without improvement of --es_metric
    parser.add_argument('--es_metric', default='iou', choices=['iou', 'loss'],
                        help="early-stopping signal: 'iou' = val IoU (original behaviour), 'loss' = val loss")
    parser.add_argument('--min_epochs', default=0, type=int,
                        help='never early-stop before this many epochs')


    config = parser.parse_args()

    return config


def train(config, train_loader, model, criterion, optimizer):
    avg_meters = {'loss': AverageMeter(),
                  'iou': AverageMeter()}

    model.train()

    pbar = tqdm(total=len(train_loader))
    for input, target, _ in train_loader:
        input = input.to(DEVICE)    # [PATCH device]
        target = target.to(DEVICE)  # [PATCH device]

        # compute output
        if config['deep_supervision']:
            outputs = model(input)
            loss = 0
            for output in outputs:
                loss += criterion(output, target)
            loss /= len(outputs)

            iou, dice, _ = iou_score(outputs[-1], target)
            pass  # [PATCH speed] unused per-batch indicators() call skipped

        else:
            output = model(input)
            loss = criterion(output, target)
            iou, dice, _ = iou_score(output, target)
            pass  # [PATCH speed] unused per-batch indicators() call skipped

        # compute gradient and do optimizing step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        avg_meters['loss'].update(loss.item(), input.size(0))
        avg_meters['iou'].update(iou, input.size(0))

        postfix = OrderedDict([
            ('loss', avg_meters['loss'].avg),
            ('iou', avg_meters['iou'].avg),
        ])
        pbar.set_postfix(postfix)
        pbar.update(1)
    pbar.close()

    return OrderedDict([('loss', avg_meters['loss'].avg),
                        ('iou', avg_meters['iou'].avg)])


def validate(config, val_loader, model, criterion):
    avg_meters = {'loss': AverageMeter(),
                  'iou': AverageMeter(),
                   'dice': AverageMeter()}

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        pbar = tqdm(total=len(val_loader))
        for input, target, _ in val_loader:
            input = input.to(DEVICE)    # [PATCH device]
            target = target.to(DEVICE)  # [PATCH device]

            # compute output
            if config['deep_supervision']:
                outputs = model(input)
                loss = 0
                for output in outputs:
                    loss += criterion(output, target)
                loss /= len(outputs)
                iou, dice, _ = iou_score(outputs[-1], target)
            else:
                output = model(input)
                loss = criterion(output, target)
                iou, dice, _ = iou_score(output, target)

            avg_meters['loss'].update(loss.item(), input.size(0))
            avg_meters['iou'].update(iou, input.size(0))
            avg_meters['dice'].update(dice, input.size(0))

            postfix = OrderedDict([
                ('loss', avg_meters['loss'].avg),
                ('iou', avg_meters['iou'].avg),
                ('dice', avg_meters['dice'].avg)
            ])
            pbar.set_postfix(postfix)
            pbar.update(1)
        pbar.close()


    return OrderedDict([('loss', avg_meters['loss'].avg),
                        ('iou', avg_meters['iou'].avg),
                        ('dice', avg_meters['dice'].avg)])

def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------- [PATCH flip]
def _flip():
    """The authors' Flip(): with p=0.5 flip horizontally, vertically or both.
    albumentations 1.3.1 still has it; newer versions get an equivalent OneOf."""
    try:
        from albumentations.augmentations import geometric
        return geometric.transforms.Flip()
    except (ImportError, AttributeError):
        return A.OneOf([A.HorizontalFlip(p=1), A.VerticalFlip(p=1),
                        A.Compose([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)])], p=0.5)


# ---------------------------------------------------------------- [PATCH aug]
def build_train_transform(config):
    """--aug base   : the authors' pipeline, unchanged.
       --aug strong : base + ultrasound-specific augmentation.
         * ShiftScaleRotate  - probe position / lesion size / small probe tilt (+-15 deg)
         * RandomBrightnessContrast | RandomGamma - gain / dynamic-range / TGC differences between
           scanners and operators (low-contrast lesions such as benign (116) were missed)
         * MultiplicativeNoise (elementwise, same on all channels) - speckle is multiplicative noise
       Geometric ops act on image + mask (mask: nearest neighbour, border filled with 0);
       intensity ops act on the image only. Photometric ops run after Resize, so the speckle grain
       has the same size for every original image resolution."""
    h, w = config['input_h'], config['input_w']
    if config.get('aug', 'base') == 'base':
        return Compose([
            RandomRotate90(),
            _flip(),
            Resize(h, w),
            transforms.Normalize(),
        ])
    return Compose([
        RandomRotate90(),
        _flip(),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.15, rotate_limit=15,
                           border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.5),
        Resize(h, w),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
        ], p=0.5),
        A.MultiplicativeNoise(multiplier=(0.85, 1.15), per_channel=False, elementwise=True, p=0.3),
        transforms.Normalize(),
    ])


def main():
    seed_torch()
    config = vars(parse_args())

    exp_name = config.get('name')
    output_dir = config.get('output_dir')

    my_writer = SummaryWriter(f'{output_dir}/{exp_name}')

    if config['name'] is None:
        if config['deep_supervision']:
            config['name'] = '%s_%s_wDS' % (config['dataset'], config['arch'])
        else:
            config['name'] = '%s_%s_woDS' % (config['dataset'], config['arch'])

    os.makedirs(f'{output_dir}/{exp_name}', exist_ok=True)

    print('-' * 20)
    for key in config:
        print('%s: %s' % (key, config[key]))
    print('-' * 20)

    with open(f'{output_dir}/{exp_name}/config.yml', 'w') as f:
        yaml.dump(config, f)

    # define loss function (criterion)
    if config['loss'] == 'BCEWithLogitsLoss':
        criterion = nn.BCEWithLogitsLoss().to(DEVICE)  # [PATCH device]
    else:
        criterion = losses.__dict__[config['loss']]().to(DEVICE)  # [PATCH device]

    cudnn.benchmark = True

    # create model
    model = archs.__dict__[config['arch']](config['num_classes'], config['input_channels'], config['deep_supervision'],
                                           embed_dims=config['input_list'], no_kan=config['no_kan'],
                                           drop_rate=config['drop_rate'],             # [PATCH drop]
                                           drop_path_rate=config['drop_path_rate'])   # [PATCH drop]

    model = model.to(DEVICE)  # [PATCH device]


    param_groups = []

    kan_fc_params = []
    other_params = []

    for name, param in model.named_parameters():
        # print(name, "=>", param.shape)
        if 'layer' in name.lower() and 'fc' in name.lower(): # higher lr for kan layers
            # kan_fc_params.append(name)
            param_groups.append({'params': param, 'lr': config['kan_lr'], 'weight_decay': config['kan_weight_decay']})
        else:
            # other_params.append(name)
            param_groups.append({'params': param, 'lr': config['lr'], 'weight_decay': config['weight_decay']})



    # st()
    if config['optimizer'] == 'Adam':
        optimizer = optim.Adam(param_groups)


    elif config['optimizer'] == 'SGD':
        optimizer = optim.SGD(params, lr=config['lr'], momentum=config['momentum'], nesterov=config['nesterov'], weight_decay=config['weight_decay'])
    else:
        raise NotImplementedError

    if config['scheduler'] == 'CosineAnnealingLR':
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config['epochs'], eta_min=config['min_lr'])
    elif config['scheduler'] == 'ReduceLROnPlateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=config['factor'], patience=config['patience'], verbose=1, min_lr=config['min_lr'])
    elif config['scheduler'] == 'MultiStepLR':
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(e) for e in config['milestones'].split(',')], gamma=config['gamma'])
    elif config['scheduler'] == 'ConstantLR':
        scheduler = None
    else:
        raise NotImplementedError

    # [PATCH resume] ------------------------------------------------------------------------
    checkpoint_file = f'{output_dir}/{exp_name}/resume_checkpoint.pth'
    start_epoch = 0
    resume_log = None
    ckpt = None
    prev_train_seconds = 0.0
    session_t0 = _time.time()

    if config.get('resume', False) and os.path.exists(checkpoint_file):
        print('[RESUME] Loading checkpoint:', checkpoint_file, flush=True)
        try:
            # weights_only=False is required: PyTorch >= 2.6 defaults to True and the log would not load
            ckpt = torch.load(checkpoint_file, map_location=DEVICE, weights_only=False)
        except TypeError:   # old PyTorch without the weights_only argument
            ckpt = torch.load(checkpoint_file, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if ckpt.get('scheduler_state_dict') is not None and scheduler is not None:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = int(ckpt.get('next_epoch', 0))
        resume_log = ckpt.get('log')
        prev_train_seconds = float(ckpt.get('train_seconds', 0.0))
        print('[RESUME] Continuing from epoch %d/%d' % (start_epoch, config['epochs']), flush=True)
    elif config.get('resume', False):
        print('[RESUME] No checkpoint found; starting from epoch 0.', flush=True)
    # ----------------------------------------------------------------------------------------

    shutil.copy2('train.py', f'{output_dir}/{exp_name}/')
    shutil.copy2('archs.py', f'{output_dir}/{exp_name}/')

    dataset_name = config['dataset']
    img_ext = '.png'

    if dataset_name == 'busi':
        mask_ext = '_mask.png'
    elif dataset_name == 'glas':
        mask_ext = '.png'
    elif dataset_name == 'cvc':
        mask_ext = '.png'

    # Data loading code
    img_ids = sorted(glob(os.path.join(config['data_dir'], config['dataset'], 'images', '*' + img_ext)))
    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]

    if config.get('split_file'):  # [PATCH split]
        with open(config['split_file']) as f:
            split = json.load(f)
        train_img_ids, val_img_ids = list(split['train']), list(split['val'])
        assert not (set(train_img_ids) & set(val_img_ids)), 'train/val overlap'
        assert not (set(train_img_ids + val_img_ids) & set(split.get('test', []))), 'test overlap'
        assert set(train_img_ids + val_img_ids) <= set(img_ids), 'unknown image id in split file'
        print('[SPLIT] %s: train %d / val %d / test %d (test not used here)'
              % (config['split_file'], len(train_img_ids), len(val_img_ids), len(split.get('test', []))), flush=True)
    else:
        # unchanged: same 80/20 split per dataseed as the baseline
        train_img_ids, val_img_ids = train_test_split(img_ids, test_size=0.2, random_state=config['dataseed'])

    train_transform = build_train_transform(config)  # [PATCH aug]

    val_transform = Compose([
        Resize(config['input_h'], config['input_w']),
        transforms.Normalize(),
    ])

    train_dataset = Dataset(
        img_ids=train_img_ids,
        img_dir=os.path.join(config['data_dir'], config['dataset'], 'images'),
        mask_dir=os.path.join(config['data_dir'], config['dataset'], 'masks'),
        img_ext=img_ext,
        mask_ext=mask_ext,
        num_classes=config['num_classes'],
        transform=train_transform)
    val_dataset = Dataset(
        img_ids=val_img_ids,
        img_dir=os.path.join(config['data_dir'] ,config['dataset'], 'images'),
        mask_dir=os.path.join(config['data_dir'], config['dataset'], 'masks'),
        img_ext=img_ext,
        mask_ext=mask_ext,
        num_classes=config['num_classes'],
        transform=val_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        drop_last=False)

    log = OrderedDict([
        ('epoch', []),
        ('lr', []),
        ('loss', []),
        ('iou', []),
        ('val_loss', []),
        ('val_iou', []),
        ('val_dice', []),
        ('epoch_seconds', []),  # [PATCH timing]
    ])


    best_iou = 0
    best_dice= 0
    trigger = 0
    best_val_loss = float('inf')  # [PATCH earlystop]

    # [PATCH resume] restore log / best values / early-stopping counter
    if resume_log:
        log = OrderedDict((k, list(resume_log.get(k, []))) for k in log.keys())
        best_iou = float(ckpt.get('best_iou', 0.0))
        best_dice = float(ckpt.get('best_dice', 0.0))
        trigger = int(ckpt.get('trigger', 0))
        best_val_loss = float(ckpt.get('best_val_loss', float('inf')))

    for epoch in range(start_epoch, config['epochs']):  # [PATCH resume]
        print('Epoch [%d/%d]' % (epoch, config['epochs']))
        epoch_t0 = _time.time()  # [PATCH timing]

        # train for one epoch
        train_log = train(config, train_loader, model, criterion, optimizer)
        # evaluate on validation set
        val_log = validate(config, val_loader, model, criterion)

        if config['scheduler'] == 'CosineAnnealingLR':
            scheduler.step()
        elif config['scheduler'] == 'ReduceLROnPlateau':
            scheduler.step(val_log['loss'])

        epoch_seconds = _time.time() - epoch_t0  # [PATCH timing]
        print('loss %.4f - iou %.4f - val_loss %.4f - val_iou %.4f'
              % (train_log['loss'], train_log['iou'], val_log['loss'], val_log['iou']))

        log['epoch'].append(epoch)
        log['lr'].append(config['lr'])
        log['loss'].append(train_log['loss'])
        log['iou'].append(train_log['iou'])
        log['val_loss'].append(val_log['loss'])
        log['val_iou'].append(val_log['iou'])
        log['val_dice'].append(val_log['dice'])
        log['epoch_seconds'].append(round(epoch_seconds, 2))  # [PATCH timing]

        pd.DataFrame(log).to_csv(f'{output_dir}/{exp_name}/log.csv', index=False)

        my_writer.add_scalar('train/loss', train_log['loss'], global_step=epoch)
        my_writer.add_scalar('train/iou', train_log['iou'], global_step=epoch)
        my_writer.add_scalar('val/loss', val_log['loss'], global_step=epoch)
        my_writer.add_scalar('val/iou', val_log['iou'], global_step=epoch)
        my_writer.add_scalar('val/dice', val_log['dice'], global_step=epoch)

        my_writer.add_scalar('val/best_iou_value', best_iou, global_step=epoch)
        my_writer.add_scalar('val/best_dice_value', best_dice, global_step=epoch)

        trigger += 1

        if val_log['iou'] > best_iou:
            torch.save(model.state_dict(), f'{output_dir}/{exp_name}/model.pth')
            best_iou = val_log['iou']
            best_dice = val_log['dice']
            print("=> saved best model")
            print('IoU: %.4f' % best_iou)
            print('Dice: %.4f' % best_dice)
            if config['es_metric'] == 'iou':  # [PATCH earlystop] original behaviour
                trigger = 0
        if val_log['loss'] < best_val_loss:  # [PATCH earlystop]
            best_val_loss = val_log['loss']
            if config['es_metric'] == 'loss':
                trigger = 0

        # [PATCH resume] save after the epoch is completely finished (temp file + rename, so a
        # half-written checkpoint is never used)
        resume_state = {
            'next_epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'best_iou': float(best_iou),
            'best_dice': float(best_dice),
            'trigger': int(trigger),
            'best_val_loss': float(best_val_loss),  # [PATCH earlystop]
            'log': {k: [x.item() if hasattr(x, 'item') else x for x in v] for k, v in log.items()},
            'train_seconds': prev_train_seconds + (_time.time() - session_t0),
        }
        tmp_checkpoint = checkpoint_file + '.tmp'
        torch.save(resume_state, tmp_checkpoint)
        os.replace(tmp_checkpoint, checkpoint_file)
        if config['backup_every'] > 0 and (epoch + 1) % config['backup_every'] == 0:
            backup = f'{output_dir}/{exp_name}/checkpoint_epoch_{epoch + 1:03d}.pth'
            shutil.copy2(checkpoint_file, backup)
            print('[CHECKPOINT] Saved backup at completed epoch %d' % (epoch + 1), flush=True)
            if config['keep_backups'] > 0:
                for old in sorted(glob(f'{output_dir}/{exp_name}/checkpoint_epoch_*.pth'))[:-config['keep_backups']]:
                    os.remove(old)

        # early stopping
        if config['early_stopping'] >= 0 and trigger >= config['early_stopping'] \
                and epoch + 1 >= config['min_epochs']:  # [PATCH earlystop]
            print("=> early stopping after epoch %d (%s, patience %d)"
                  % (epoch + 1, config['es_metric'], config['early_stopping']), flush=True)
            break

        torch.cuda.empty_cache()

        # [PATCH walltime] the resume checkpoint of this epoch is already on disk
        if config['max_hours'] > 0 and (_time.time() - session_t0) > config['max_hours'] * 3600 \
                and epoch + 1 < config['epochs']:
            print('[WALLTIME] %.2f h reached after epoch %d; stopping, continue with --resume'
                  % (config['max_hours'], epoch + 1), flush=True)
            return

    # [PATCH last] weights after the final epoch (no checkpoint selection)
    torch.save(model.state_dict(), f'{output_dir}/{exp_name}/model_last.pth')

    # [PATCH timing] summary of the run (all sessions)
    with open(f'{output_dir}/{exp_name}/train_time.json', 'w') as f:
        json.dump({'epochs_logged': len(log['epoch']),
                   'sum_epoch_seconds': round(float(sum(log['epoch_seconds'])), 1),
                   'mean_epoch_seconds': round(float(np.mean(log['epoch_seconds'])), 2) if log['epoch_seconds'] else None,
                   'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                   'aug': config['aug'], 'drop_rate': config['drop_rate'],
                   'drop_path_rate': config['drop_path_rate']}, f, indent=2)

if __name__ == '__main__':
    main()
