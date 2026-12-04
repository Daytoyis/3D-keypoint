#!/usr/bin/env python3
"""Offline source-wise OKS AP/NME evaluation from eval_pose_oks_nme.py JSONL outputs.

No model loading or GPU inference. Uses the SAME OKS, AP, IoU matching and
NME rules as eval_pose_oks_nme.py. Restrict metrics to a source and class.

Example:
 python tools/eval/eval_saved_predictions_by_source.py \
   --pred-dir runs/compare_train2_train3 --source kitti --class-id 0
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval_pose_oks_nme import load_gt, oks, compute_ap, localization

SOURCE_PREFIX = {'kitti': 'kitti_', 'uov': 'uov_', 'dair': 'dair_'}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pred-dir', type=Path, required=True, help='Folder containing *_detections.jsonl')
    ap.add_argument('--source', choices=('kitti', 'uov', 'dair', 'all'), default='kitti')
    ap.add_argument('--class-id', type=int, choices=(0, 1, 2), default=0, help='0=Car,1=Person,2=Bike')
    ap.add_argument('--sigma', type=float, default=0.125)
    ap.add_argument('--match-iou', type=float, default=0.5)
    ap.add_argument('--nme-normalizer', choices=('diagonal','sqrt_area','max_side'), default='diagonal')
    ap.add_argument('--out', type=Path, default=None, help='CSV output path')
    return ap.parse_args()


def normalize_det(d):
    return {
        'cls': int(d['class_id']),
        'conf': float(d['score']),
        'box': np.asarray(d['bbox_xyxy'], dtype=np.float64),
        'kpt': np.asarray(d['corners_2d_image'], dtype=np.float64),
    }


def evaluate_file(path, args):
    thresholds = [round(float(t), 2) for t in np.arange(0.50, 0.951, 0.05)]
    records = {t: {'tp': [], 'conf': []} for t in thresholds}
    total_gt, total_pred, images, matched = 0, 0, 0, 0
    nme_values, pixel_values = [], []
    source_counts = defaultdict(int)
    with path.open(encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            img = Path(row['image'])
            stem = img.stem
            matched_source = next((key for key, prefix in SOURCE_PREFIX.items() if stem.startswith(prefix)), None)
            if matched_source is None:
                raise ValueError(f'Cannot determine source for {img}; expected kitti_/uov_/dair_ prefix')
            if args.source != 'all' and matched_source != args.source:
                continue
            if not img.is_file():
                raise FileNotFoundError(f'Image unavailable (needed to read GT image size): {img}')
            images += 1
            source_counts[matched_source] += 1
            gt = [g for g in load_gt(img) if g['cls'] == args.class_id]
            preds = [normalize_det(d) for d in row['detections'] if int(d['class_id']) == args.class_id]
            total_gt += len(gt)
            total_pred += len(preds)
            loc, px, n = localization(preds, gt, args.match_iou, args.nme_normalizer)
            nme_values.extend(loc)
            pixel_values.extend(px)
            matched += n
            preds.sort(key=lambda d: -d['conf'])
            sim = np.array([[oks(p, g, args.sigma) for g in gt] for p in preds], dtype=float).reshape(len(preds), len(gt))
            for t in thresholds:
                taken = set()
                for j, pred in enumerate(preds):
                    candidates = [(sim[j, k], k) for k in range(len(gt)) if k not in taken and sim[j, k] >= t]
                    success = bool(candidates)
                    if success:
                        taken.add(max(candidates)[1])
                    records[t]['tp'].append(int(success))
                    records[t]['conf'].append(pred['conf'])
    aps = {f'{t:.2f}': compute_ap(records[t]['tp'], records[t]['conf'], total_gt) for t in thresholds}
    return {
        'model': path.name.removesuffix('_detections.jsonl'), 'source': args.source,
        'class_id': args.class_id, 'images': images, 'gt_objects': total_gt,
        'predictions': total_pred, 'matched_for_nme': matched,
        'NME': float(np.mean(nme_values)) if nme_values else None,
        'mean_point_error_px': float(np.mean(pixel_values)) if pixel_values else None,
        'AP_OKS_50': aps['0.50'],
        'mAP_OKS_50_95': float(np.mean(list(aps.values()))) if total_gt else None,
        'oks_sigma': args.sigma, 'nme_normalizer': args.nme_normalizer,
        'match_box_iou': args.match_iou, 'source_image_counts': dict(source_counts),
        'AP_by_threshold': aps,
    }


def main():
    args = parse_args()
    if args.sigma <= 0:
        raise ValueError('--sigma must be positive')
    files = sorted(args.pred_dir.glob('*_detections.jsonl'))
    if not files:
        raise FileNotFoundError(f'No *_detections.jsonl in {args.pred_dir}')
    results = [evaluate_file(path, args) for path in files]
    output = args.out or args.pred_dir / f'comparison_{args.source}_class{args.class_id}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ['model','source','class_id','images','gt_objects','predictions','matched_for_nme',
              'NME','mean_point_error_px','AP_OKS_50','mAP_OKS_50_95','oks_sigma',
              'nme_normalizer','match_box_iou']
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({name: result[name] for name in fields})
    print('\n=== Source-wise evaluation, class', args.class_id, '===')
    for r in results:
        print(f"{r['model']}: source={r['source']} images={r['images']} GT={r['gt_objects']} "
              f"pred={r['predictions']} matched={r['matched_for_nme']} "
              f"NME={r['NME']} pixel_error={r['mean_point_error_px']} "
              f"AP50={r['AP_OKS_50']} mAP50:95={r['mAP_OKS_50_95']}")
    print('Saved', output)
    print('NOTE: Independent OKS AP approximation, same evaluator as prior whole-split comparison. Not official KITTI AP3D.')


if __name__ == '__main__':
    main()
