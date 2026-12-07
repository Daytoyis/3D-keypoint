#!/usr/bin/env python3
"""Post-evaluate saved C1 recovery output: matched geometry + KITTI Car 3D AP_R40.
No inference, recovery, BEV AP, or GT-based relabeling of predictions.
Place beside KITTI_Car_3D_Recovery.py (or in its tools directory).
"""
import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from KITTI_Car_3D_Recovery import Box, assign_gt, iou3d, read_gt, corners, corner_error, locate_kitti, normalize_frame

CLASSES = ('Car', 'Van', 'Truck')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def annotation(lines):
    # OpenPCDet expects camera dimensions [length, height, width].
    r = [s.split() for s in lines if s.strip()]
    def arr(cols):
        return np.asarray([[float(x[c]) for c in cols] for x in r], dtype=np.float64).reshape(len(r), len(cols))
    return dict(name=np.asarray([x[0] for x in r], dtype=str),
                truncated=arr([1]).ravel(), occluded=arr([2]).ravel().astype(np.int64),
                alpha=arr([3]).ravel(), bbox=arr([4,5,6,7]),
                dimensions=arr([10,8,9]), location=arr([11,12,13]),
                rotation_y=arr([14]).ravel(),
                score=np.asarray([float(x[15]) if len(x)>15 else 0. for x in r]))


def summary(rows, n_gt, name):
    iou = np.asarray([r['iou3d'] for r in rows], dtype=float)
    def mean(key):
        return float(np.mean([r[key] for r in rows])) if rows else None
    def rate(cond):
        return float(np.mean(cond)) if len(iou) else None
    return dict(gt_source_class=name, gt_count=n_gt, matched_count=len(rows),
                matched_recall=len(rows)/n_gt if n_gt else None,
                mean_3d_iou=mean('iou3d'), median_3d_iou=float(np.median(iou)) if len(iou) else None,
                iou_ge_025_ratio=rate(iou>=.25), iou_ge_050_ratio=rate(iou>=.5),
                iou_ge_070_ratio=rate(iou>=.7), zero_iou_ratio=rate(iou==0),
                depth_mae_m=mean('depth_abs_error_m'), center_error_m=mean('center_error_m'),
                height_mae_m=mean('height_abs_error_m'), width_mae_m=mean('width_abs_error_m'),
                length_mae_m=mean('length_abs_error_m'), corner_rmse_m=mean('corner_rmse_m'),
                yaw_mae_mod_pi_deg=mean('yaw_error_deg'), reproj_rmse_px=mean('reproj_rmse_px'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recovered-json', type=Path, required=True)
    p.add_argument('--kitti-root', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--split', choices=['train','val','test'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--match-iou', type=float, default=.5)
    p.add_argument('--openpcdet-root', type=Path, help='OpenPCDet repository root; required for AP unless installed/importable')
    p.add_argument('--geometry-only', action='store_true', help='Export results and geometry metrics without AP dependency')
    p.add_argument('--allow-missing-frames', action='store_true', help='Explicitly treat absent recovery records as empty predictions; check logs first')
    a=p.parse_args()
    if not 0<a.match_iou<=1: p.error('--match-iou must be in (0,1]')
    kitti=locate_kitti(a.kitti_root)
    label_dir=kitti/'label_2'
    split_dir=a.dataset_root/'images'/a.split
    frames=sorted({normalize_frame(x.stem) for x in split_dir.iterdir() if x.suffix.lower() in ('.png','.jpg','.jpeg')})
    if not frames: raise RuntimeError('Empty split')
    payload=json.loads(a.recovered_json.read_text(encoding='utf-8'))
    if not isinstance(payload,list): raise ValueError('Expected recovered_3d_car.json list')
    records={}
    for r in payload:
        frame=normalize_frame(r['frame'])
        if frame in records or r.get('split')!=a.split: raise ValueError(f'Duplicate frame or wrong split: {frame}')
        records[frame]=r
    extra=set(records)-set(frames); missing=set(frames)-set(records)
    if extra: raise ValueError(f'Recovery JSON includes frames outside selected split: {sorted(extra)[:10]}')
    if missing and not a.allow_missing_frames: raise ValueError(f'{len(missing)} split frames absent from recovery JSON; check logs. Use --allow-missing-frames only if intentional.')
    a.out.mkdir(parents=True, exist_ok=True)
    outdata=a.out/'data'; outdata.mkdir(exist_ok=True)
    if any(x.stem not in set(frames) for x in outdata.glob('*.txt')): raise ValueError('Output data folder contains unrelated frames; choose a new --out')
    gt_annos=[]; dt_annos=[]; counts=Counter(); rows=[]; total_pred=0
    for frame in frames:
        label=label_dir/f'{frame}.txt'
        if not label.is_file(): raise FileNotFoundError(label)
        gt_lines=label.read_text(encoding='utf-8').splitlines()
        gt_annos.append(annotation(gt_lines))
        gt=read_gt(label,[0]); counts.update(t[1] for t in gt)
        preds=[]; lines=[]
        for d in records.get(frame,{}).get('detections',[]):
            if d.get('status')!='ok' or int(d['class_id'])!=0: continue
            b=d['pred_3d_box']; x,y,z=map(float,b['location_bottom_center_xyz_m']); h,w,l=map(float,(b['h'],b['w'],b['l'])); yaw=float(b['yaw_about_camera_y_rad'])
            bbox=list(map(float,d['bbox_xyxy_px'])); score=float(d['confidence'])
            if not np.isfinite([x,y,z,h,w,l,yaw,score,*bbox]).all() or min(h,w,l,z)<=0 or not 0<=score<=1: raise ValueError(f'Invalid prediction in {frame}')
            alpha=(yaw-math.atan2(x,z)+math.pi)%(2*math.pi)-math.pi
            lines.append('Car -1 -1 '+' '.join(f'{v:.9f}' for v in [alpha,*bbox,h,w,l,x,y,z,yaw,score]))
            preds.append(dict(class_id=0,bbox_xyxy=bbox,box=Box(h,w,l,np.array([x,y,z]),yaw),det=d))
        (outdata/f'{frame}.txt').write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
        dt_annos.append(annotation(lines)); total_pred+=len(preds)
        for i,(j,ov) in assign_gt(preds,gt,a.match_iou).items():
            d=preds[i]['det']; b=preds[i]['box']; g=gt[j][2]; delta=b.center-g.center
            rows.append(dict(frame=frame,det_index=d['det_index'],gt_line_index=gt[j][0],gt_source_class=gt[j][1],match_2d_iou=ov,iou3d=iou3d(b,g),
                             depth_abs_error_m=abs(float(delta[2])),center_error_m=float(np.linalg.norm(delta)),height_abs_error_m=abs(b.h-g.h),width_abs_error_m=abs(b.w-g.w),length_abs_error_m=abs(b.l-g.l),
                             yaw_error_deg=math.degrees(abs((b.yaw-g.yaw+math.pi/2)%math.pi-math.pi/2)),
                             corner_rmse_m=corner_error(np.asarray(d['pred_corners_camera_xyz_m']),corners(g.h,g.w,g.l,g.center,g.yaw)),reproj_rmse_px=float(d['reprojection_rmse_px'])))
    groups=[summary(rows,sum(counts.values()),'All_merged')]+[summary([r for r in rows if r['gt_source_class']==c],counts[c],c) for c in CLASSES]
    write_csv(a.out/'metrics_by_original_class.csv',groups); write_csv(a.out/'matched_geometry.csv',rows)
    (a.out/'frame_ids.txt').write_text('\n'.join(frames)+'\n',encoding='utf-8')
    result=dict(split=a.split,frames=len(frames),missing_recovery_frames=sorted(missing),num_successful_predictions=total_pred,match_2d_iou=a.match_iou,geometry_by_original_class=groups,ap_status='not_run',ap_3d_R40_percent=None,notes=['Geometry ratios use matched objects only.','All recovered predictions retain Car label and original confidence.','AP is on the saved recovery outputs, not on unprocessed low-confidence detections.','Local split, not official test-server score.'])
    def save(): (a.out/'evaluation_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    save()
    if not a.geometry_only:
        try:
            if a.openpcdet_root:
                # Import the evaluator package directly, avoiding unrelated detector dependencies.
                folder=a.openpcdet_root/'pcdet'/'datasets'/'kitti'
                if not (folder/'kitti_object_eval_python'/'eval.py').is_file(): raise FileNotFoundError(folder/'kitti_object_eval_python'/'eval.py')
                sys.path.insert(0,str(folder.resolve())); ev=importlib.import_module('kitti_object_eval_python.eval')
            else: ev=importlib.import_module('pcdet.datasets.kitti.kitti_object_eval_python.eval')
            # [overlap setting, metric, class]; metric=2 means 3D only.
            ret=ev.eval_class(gt_annos,dt_annos,[0],[0,1,2],2,np.full((1,3,1),.7),compute_aos=False)
            ap=np.asarray(ev.get_mAP_R40(ret['precision']))[0,:,0]
            if not np.isfinite(ap).all(): raise RuntimeError('Nonfinite AP returned')
            result['ap_3d_R40_percent']={k:float(v) for k,v in zip(('Easy','Moderate','Hard'),ap)}
            result['ap_status']='ok'; result['ap_iou_threshold']=.7; result['ap_evaluator']='OpenPCDet KITTI eval_class(metric=2) / get_mAP_R40'
            result['ap_evaluator_file']=str(ev.__file__)
            write_csv(a.out/'kitti_3d_ap_r40.csv',[dict(class_name='Car',iou_threshold=.7,**result['ap_3d_R40_percent'])]); save()
        except Exception as e:
            result['ap_status']='failed'; result['ap_error']=f'{type(e).__name__}: {e}'; save(); raise RuntimeError('Geometry and KITTI export saved; AP failed. Verify OpenPCDet/Numba/CUDA evaluator environment.') from e
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
