#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline Car precision / recall / F1 at fixed confidence and OKS thresholds.

Input: existing kitti_full_2d_inference.py JSON and Standalone V4 image/label split.
Class 0 includes original KITTI Car, Van and Truck. GT YOLO labels are 21 columns.
This is a fixed-threshold diagnostic, not official COCO/KITTI AP.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image


def read_gt(path, w, h):
    result = []
    if not path.exists():
        return result
    for line_no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        x = line.strip().split()
        if not x:
            continue
        if len(x) != 21:
            raise ValueError(f'{path}:{line_no}, expected 21 columns, got {len(x)}')
        v = np.asarray([float(z) for z in x], dtype=float)
        if int(v[0]) != 0:
            continue
        cx, cy, bw, bh = v[1:5]
        box = np.array([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
        uv = v[5:].reshape(8, 2) * [w, h]
        if np.isfinite(uv).all() and np.isfinite(box).all():
            result.append((box, uv, max(float(bw*w*bh*h), 1.)))
    return result


def bbox_iou(a, b):
    tl = np.maximum(a[:2], b[:2])
    br = np.minimum(a[2:], b[2:])
    inter = np.prod(np.maximum(br - tl, 0.))
    aa = np.prod(np.maximum(a[2:] - a[:2], 0.))
    bb = np.prod(np.maximum(b[2:] - b[:2], 0.))
    return float(inter / max(aa + bb - inter, 1.e-9))


def evaluate(path, root, split, thresholds, sigma, oks_targets):
    with path.open(encoding='utf-8') as f:
        payload = json.load(f)
    group = payload.get('split', {})
    if group.get('split') and group['split'] != split:
        raise ValueError(f'{path}: JSON split={group["split"]}, expected {split}')
    records = group.get('images')
    if not isinstance(records, list):
        raise ValueError('Expected JSON payload split.images list')
    indexed = {}
    for rec in records:
        stem = Path(rec['image_file']).stem
        if stem in indexed:
            raise ValueError(f'Duplicate frame {stem}')
        indexed[stem] = rec
    img_dir = root / 'images' / split
    img_paths = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}}
    if set(indexed) != set(img_paths):
        missing = sorted(set(img_paths) - set(indexed))[:5]
        extra = sorted(set(indexed) - set(img_paths))[:5]
        raise ValueError(f'JSON/image sets differ, missing={missing}, extra={extra}')
    modes = [('OKS', t) for t in oks_targets] + [('BoxIoU', .5)]
    counts = {(conf, mode, match_thr): {'TP': 0, 'FP': 0, 'FN': 0, 'GT': 0, 'Pred': 0}
              for conf in thresholds for mode, match_thr in modes}
    for img_no, (stem, rec) in enumerate(sorted(indexed.items()), 1):
        with Image.open(img_paths[stem]) as img:
            w, h = img.size
        gt = read_gt(root / 'labels' / split / f'{stem}.txt', w, h)
        raw = []
        for d in rec.get('detections', []):
            if int(d.get('class_id', -1)) != 0:
                continue
            score = float(d.get('confidence', 0.))
            uv = np.asarray(d.get('keypoints_px', []), dtype=float)
            box = np.asarray(d.get('bbox_xyxy_px', []), dtype=float)
            if uv.shape != (8, 2) or box.shape != (4,) or not np.isfinite(uv).all() or not np.isfinite(box).all():
                continue
            raw.append((score, box, uv))
        raw.sort(key=lambda x: -x[0])
        for conf in thresholds:
            preds = [d for d in raw if d[0] >= conf]
            for mode, thr in modes:
                found = set()
                tp = 0
                for score, box, uv in preds:
                    best = None
                    best_score = thr
                    for gi, (gbox, guv, area) in enumerate(gt):
                        if gi in found:
                            continue
                        if mode == 'OKS':
                            dist_sq = np.sum((uv-guv)**2, axis=1)
                            similarity = float(np.exp(-dist_sq / (2.*sigma*sigma*area + 1.e-9)).mean())
                        else:
                            similarity = bbox_iou(box, gbox)
                        if similarity >= best_score:
                            best = gi
                            best_score = similarity
                    if best is not None:
                        found.add(best)
                        tp += 1
                k = counts[(conf, mode, thr)]
                k['TP'] += tp
                k['FP'] += len(preds) - tp
                k['FN'] += len(gt) - tp
                k['GT'] += len(gt)
                k['Pred'] += len(preds)
        if img_no % 200 == 0:
            print(f'  {img_no}/{len(indexed)} images processed', flush=True)
    rows = []
    for (conf, mode, thr), c in sorted(counts.items()):
        tp, fp, fn = c['TP'], c['FP'], c['FN']
        p = tp / (tp + fp) if tp + fp else 0.
        r = tp / (tp + fn) if tp + fn else 0.
        f1 = 2*p*r/(p+r) if p+r else 0.
        rows.append(dict(conf_threshold=conf, match_metric=mode, match_threshold=thr,
                         precision=p, recall=r, f1=f1, **c))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train2', type=Path, required=True)
    ap.add_argument('--train3', type=Path, required=True)
    ap.add_argument('--dataset-root', type=Path, required=True)
    ap.add_argument('--split', choices=('val', 'test'), default='test')
    ap.add_argument('--conf-thresholds', type=float, nargs='+', default=[.1, .25, .5])
    ap.add_argument('--oks-thresholds', type=float, nargs='+', default=[.5, .75])
    ap.add_argument('--sigma', type=float, default=.125)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.sigma <= 0 or any(not 0 <= x <= 1 for x in args.conf_thresholds+args.oks_thresholds):
        ap.error('Invalid threshold or sigma')
    args.out.mkdir(parents=True, exist_ok=True)
    result = []
    for model, src in [('Train-2 VPCL', args.train2), ('Train-3 Baseline', args.train3)]:
        print(f'Processing {model}: {src}', flush=True)
        for row in evaluate(src, args.dataset_root, args.split, args.conf_thresholds,
                            args.sigma, args.oks_thresholds):
            result.append({'model': model, 'split': args.split, **row})
    output = args.out / 'car_precision_recall.csv'
    with output.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    (args.out/'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n' + ' '*1 + 'MODEL                    CONF  MATCH      PRECISION  RECALL    F1      TP     FP     FN')
    for row in result:
        if row['match_metric'] != 'OKS' or row['match_threshold'] != .5:
            continue
        print(f"{row['model']:23} {row['conf_threshold']:4.2f}  OKS@0.50   "
              f"{row['precision']:.4f}     {row['recall']:.4f}   {row['f1']:.4f}   "
              f"{row['TP']:4d}  {row['FP']:5d}  {row['FN']:5d}")
    print(f'Output: {output}')
    print('Caution: class 0 merges KITTI Car/Van/Truck; not official COCO precision or KITTI 3D AP.')

if __name__ == '__main__':
    main()
