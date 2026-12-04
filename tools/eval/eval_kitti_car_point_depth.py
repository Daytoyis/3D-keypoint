#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate per-corner pixel errors and depth-stratified 2D geometry on matched KITTI cars.

Uses existing eval_kitti_car_2d_geometry.py for the exact matching and geometry conventions.
No inference, no GPU, no model weights, no dataset mutation.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import eval_kitti_car_2d_geometry as base

BINS = [(0.,20.,'<20m'),(20.,40.,'20-40m'),(40.,60.,'40-60m'),(60.,float('inf'),'>=60m')]

def mean(values):
    a=np.asarray([x for x in values if x is not None and np.isfinite(x)],float)
    return float(a.mean()) if len(a) else None

def depth_bin(z):
    if z is None or not np.isfinite(z): return 'unknown'
    for lo,hi,name in BINS:
        if lo<=z<hi: return name
    return 'unknown'

def kitti_gt(root, frame):
    """Read *only* label_2 bbox and GT depth for post-hoc distance diagnostics.
    Never use these values to estimate predictions or optimize 3D.
    """
    for target in (root/'training'/'label_2'/f'{frame}.txt', root/'object'/'training'/'label_2'/f'{frame}.txt', root/'label_2'/f'{frame}.txt'):
        if target.exists():
            result=[]
            for line in target.read_text(encoding='utf-8').splitlines():
                fields=line.split()
                if len(fields)<15 or fields[0] not in {'Car','Van','Truck'}:continue
                try:
                    bbox=np.asarray(list(map(float,fields[4:8])))
                    z=float(fields[13])
                except (ValueError, IndexError):continue
                if z>0 and np.isfinite(bbox).all():result.append({'bbox':bbox,'depth':z,'kind':fields[0]})
            return result
    return None

def inspect(path, dataset_root, kitti_root, split, min_conf, match_iou):
    payload=json.loads(path.read_text(encoding='utf-8'))
    image_records=payload.get('split',{}).get('images')
    if not isinstance(image_records,list):raise ValueError(f'Prediction file schema mismatch: {path}')
    image_paths=base.collect_image_paths(dataset_root,split)
    output={}
    count={'images':0,'matched':0,'gt_car':0,'depth_known':0,'depth_unknown':0}
    for rec in image_records:
        name=rec.get('image_file')
        if not name:continue
        stem=Path(name).stem
        if stem not in image_paths:raise FileNotFoundError(f'{stem} not found in {split}')
        with Image.open(image_paths[stem]) as img: w,h=img.size
        gt=base.read_labels(dataset_root/'labels'/split/f'{stem}.txt',w,h,cls=0)
        det=[]
        for index,d in enumerate(rec.get('detections',[])):
            if int(d.get('class_id',-1))!=0 or float(d.get('confidence',0))<min_conf:continue
            uv=np.asarray(d.get('keypoints_px',[]),dtype=float)
            box=np.asarray(d.get('bbox_xyxy_px',[]),dtype=float)
            if uv.shape!=(8,2) or box.shape!=(4,) or not np.isfinite(uv).all() or not np.isfinite(box).all():continue
            if box[2]<=box[0] or box[3]<=box[1]:continue
            det.append({'uv':uv,'box':box,'index':index})
        count['images']+=1;count['gt_car']+=len(gt)
        if not gt or not det:continue
        overlap=np.asarray([[base.iou(x['box'],y['box']) for y in gt] for x in det])
        ci,cj=linear_sum_assignment(np.where(overlap>=match_iou,1.-overlap,1e3))
        original=stem[6:] if stem.startswith('kitti_') else stem
        original_gt=kitti_gt(kitti_root,original) if kitti_root else None
        depth_map={}
        if original_gt:
            # Assign YOLO GT to original KITTI annotation by maximum bbox IoU;
            # require a strong match to avoid incorrect depth associations.
            gt_iou=np.asarray([[base.iou(y['box'],o['bbox']) for o in original_gt] for y in gt])
            if gt_iou.size:
                ii,jj=linear_sum_assignment(1.-gt_iou)
                for i,j in zip(ii,jj):
                    if gt_iou[i,j]>=0.90:depth_map[i]=original_gt[j]
        for i,j in zip(ci,cj):
            if overlap[i,j]<match_iou:continue
            d,g=det[i],gt[j]
            dif=d['uv']-g['uv']
            point_errors=np.linalg.norm(dif,axis=1)
            diag=max(1.,np.linalg.norm(g['box'][2:]-g['box'][:2]))
            geo=base.geometry(d['uv'],d['box'])
            obj=depth_map.get(j,{})
            depth=obj.get('depth')
            count['depth_known' if depth is not None else 'depth_unknown']+=1
            r={'frame':stem,'gt_line_index':g['gt_line_index'],
               'det_index':d['index'],'depth_m':depth,'depth_bin':depth_bin(depth),
               'source_type':obj.get('kind','unknown'),
               'nme':float(point_errors.mean()/diag),
               'mean_point_error_px':float(point_errors.mean()),
               'vpcl_all':geo['vpcl_all'],
               'vpcl_axis_01':geo['vpcl_axis_01'],
               'vpcl_axis_12':geo['vpcl_axis_12'],
               'vpcl_vertical':geo['vpcl_vertical']}
            for k in range(8):
                r[f'p{k}_error_px']=float(point_errors[k])
                r[f'p{k}_dx_px']=float(dif[k,0])
                r[f'p{k}_dy_px']=float(dif[k,1])
                r[f'p{k}_nme']=float(point_errors[k]/diag)
            key=(stem,g['gt_line_index'])
            if key in output:raise RuntimeError('Duplicate GT match: '+str(key))
            output[key]=r;count['matched']+=1
    return output,count

def csv_save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys()));wr.writeheader();wr.writerows(rows)

def summarize(pairs, field, group=None):
    if group is not None:pairs=[p for p in pairs if p['depth_bin']==group]
    return {'n':len(pairs),'train2':mean([p['train2_'+field] for p in pairs]),
            'train3':mean([p['train3_'+field] for p in pairs]),
            'delta_train2_minus_train3':mean([p['train2_'+field]-p['train3_'+field] for p in pairs])}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train2',type=Path,required=True)
    ap.add_argument('--train3',type=Path,required=True)
    ap.add_argument('--dataset-root',type=Path,required=True)
    ap.add_argument('--kitti-root',type=Path,default=Path('/mnt/sdb/lys/MonoCoP/data/KITTIDataset'))
    ap.add_argument('--split',choices=('val','test'),default='test')
    ap.add_argument('--conf',type=float,default=.25)
    ap.add_argument('--match-iou',type=float,default=.5)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    models={};counts={}
    for name,file in [('train2',args.train2),('train3',args.train3)]:
        print('Reading',name, file, flush=True)
        models[name],counts[name]=inspect(file,args.dataset_root,args.kitti_root,args.split,args.conf,args.match_iou)
    both=sorted(set(models['train2']) & set(models['train3']))
    fields=['nme','mean_point_error_px','vpcl_all','vpcl_axis_01','vpcl_axis_12','vpcl_vertical']+[f'p{k}_error_px' for k in range(8)]+[f'p{k}_nme' for k in range(8)]
    pairs=[]
    for key in both:
        a,b=models['train2'][key],models['train3'][key]
        # Exact GT identity: depth should match, irrespective of detection ID.
        r={'frame':key[0],'gt_line_index':key[1],'depth_m':a['depth_m'],'depth_bin':a['depth_bin'],'source_type':a['source_type']}
        for field in fields:
            r['train2_'+field]=a[field];r['train3_'+field]=b[field];r['delta_'+field]=a[field]-b[field]
        pairs.append(r)
    csv_save(args.out/'paired_vehicle_details.csv',pairs)
    point_rows=[]
    for k in range(8):
        r={'point_index':k,**summarize(pairs,f'p{k}_error_px')}
        r.update({f'nme_{field}':v for field,v in summarize(pairs,f'p{k}_nme').items() if field!='n'})
        point_rows.append(r)
    csv_save(args.out/'per_point_comparison.csv',point_rows)
    distance_rows=[]
    for bin_name in [x[2] for x in BINS]+['unknown']:
        for metric in ('nme','mean_point_error_px','vpcl_all','vpcl_axis_01','vpcl_axis_12','vpcl_vertical'):
            distance_rows.append({'depth_bin':bin_name,'metric':metric,**summarize(pairs,metric,bin_name)})
    csv_save(args.out/'by_depth_comparison.csv',distance_rows)
    result={'split':args.split,'paired_gt_count':len(pairs),'matched_counts':counts,
            'note':'Pairing is the same class-0 YOLO 2D GT across models. This class includes Car, Van, Truck. GT depth is associated with original KITTI label_2 by 2D bbox IoU >= 0.90, used only to stratify diagnostics. Unknown depth is reported, not guessed.',
            'per_point_px':point_rows,'overall':{f:summarize(pairs,f) for f in ('nme','mean_point_error_px','vpcl_all','vpcl_axis_01','vpcl_axis_12','vpcl_vertical')},
            'depth_known_paired':sum(p['depth_m'] is not None for p in pairs)}
    (args.out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Paired GT:',len(pairs),'depth known:',result['depth_known_paired'])
    for r in point_rows:print(f"P{r['point_index']}: train2={r['train2']:.3f}px, train3={r['train3']:.3f}px, delta={r['delta_train2_minus_train3']:+.3f}px")
    print('Output:',args.out)

if __name__=='__main__':main()
