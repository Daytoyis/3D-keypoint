#!/usr/bin/env python3
"""3D recovery diagnostic evaluator for a normalized explicit JSONL schema.

GT: geometry_3d_manifest.jsonl produced by build_unified_3d_pose_dataset_v4_chronological.py
Pred: JSONL one record per image, containing objects with 'corners_3d_camera' in METRES,
      class_id, and optionally corners_2d_image (or bbox_xyxy) for matching.

Matching uses 2D IoU of predicted/GT projected boxes; NOT 3D oracle matching.
3D/BEV IoU uses vertical cuboid camera coordinate Y-down, footprint on X-Z plane.
This reports matched-object errors, not KITTI official detection AP3D/R40.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from shapely.geometry import MultiPoint


def getbox(o):
    if 'bbox_xyxy' in o:return np.asarray(o['bbox_xyxy'],dtype=float)
    p=np.asarray(o['corners_2d_image'],dtype=float)
    if p.shape!=(8,2):raise ValueError('Need 8 projected corners for bbox')
    return np.r_[p.min(axis=0),p.max(axis=0)]

def iou2(a,b):
    a,b=getbox(a),getbox(b)
    wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=wh.prod();area=lambda x:np.maximum(0,x[2:]-x[:2]).prod()
    return float(inter/max(1e-12,area(a)+area(b)-inter))

def polygon(c):
    return MultiPoint(c[:,[0,2]]).convex_hull

def iou3(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=(8,3) or b.shape!=(8,3):raise ValueError('3D corners must be 8 x 3')
    pa,pb=polygon(a),polygon(b)
    if pa.area<=0 or pb.area<=0:return 0.,0.
    inter=pa.intersection(pb).area
    bev=inter/max(1e-12,pa.area+pb.area-inter)
    # Camera Y points down; vertical extent from min(y) to max(y).
    overlap=max(0.,min(a[:,1].max(),b[:,1].max())-max(a[:,1].min(),b[:,1].min()))
    h1=a[:,1].max()-a[:,1].min();h2=b[:,1].max()-b[:,1].min()
    iv=inter*overlap
    return float(iv/max(1e-12,pa.area*h1+pb.area*h2-iv)),float(bev)

def normalize_image(s):
    # Output manifest paths from separate evaluation runs can have different roots.
    return Path(s).stem

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt',required=True,help='geometry_3d_manifest.jsonl')
    p.add_argument('--pred',required=True,help='Predicted 3D boxes as JSONL (see README)')
    p.add_argument('--out',default='runs/recovery_3d_metrics')
    p.add_argument('--match-iou',type=float,default=0.5)
    p.add_argument('--source',default='kitti',help='Restrict GT to source: kitti/uov/dair/all')
    p.add_argument('--split',default='val',help='Restrict GT to val/test/train/all')
    p.add_argument('--class-id',type=int,default=0)
    a=p.parse_args()
    gt={}
    for line in Path(a.gt).read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line)
        if a.source!='all' and r['source']!=a.source:continue
        if a.split!='all' and r['split']!=a.split:continue
        objects=[o for o in r['objects'] if int(o['class_id'])==a.class_id]
        # Only GT with camera-frame corners in VERIFIED metres are usable.
        good=[]
        for o in objects:
            unit=o.get('units',o.get('camera_coordinate_units_metadata',''))
            if unit not in ('m','meter','meters','metre','metres'):
                raise ValueError(f'GT 3D unit is {unit!r}; convert to metres explicitly first')
            if 'corners_3d_camera' not in o:raise ValueError('GT missing corners_3d_camera')
            good.append(o)
        key=normalize_image(r['image'])
        if key in gt:raise ValueError(f'Duplicate GT image stem {key}')
        gt[key]=good
    if not gt:raise ValueError('No GT selected; inspect source/split and manifest')
    preds={}
    for line in Path(a.pred).read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line);key=normalize_image(r['image'])
        if key in preds:raise ValueError(f'Duplicate prediction image stem {key}')
        preds[key]=[o for o in r['objects'] if int(o['class_id'])==a.class_id]
    bad=set(preds)-set(gt)
    if bad:raise ValueError(f'Prediction image(s) outside selected GT split: {sorted(bad)[:5]}')
    output=[];gt_count=pred_count=matched=0
    for im,gts in gt.items():
        ps=preds.get(im,[])
        gt_count+=len(gts);pred_count+=len(ps)
        # Global greedy matching, based on 2D boxes and class (already filtered).
        pairs=sorted(((iou2(q,g),i,j) for i,q in enumerate(ps) for j,g in enumerate(gts)),reverse=True)
        usedp=set();usedg=set()
        for similarity,i,j in pairs:
            if similarity<a.match_iou:break
            if i in usedp or j in usedg:continue
            q,g=ps[i],gts[j]
            units=q.get('units','')
            if units not in ('m','meter','meters','metre','metres'):raise ValueError(f'Prediction units missing or not metres: {units!r}')
            pa=np.asarray(q['corners_3d_camera'],float);ga=np.asarray(g['corners_3d_camera'],float)
            if not np.isfinite(pa).all() or not np.isfinite(ga).all():raise ValueError('NaN/Inf corners')
            v3,vbev=iou3(pa,ga)
            pc=pa.mean(axis=0);gc=ga.mean(axis=0)
            dist=float(np.linalg.norm(pc-gc))
            # KITTI camera Z is optical-axis depth, not radial distance.
            depth_err=abs(pc[2]-gc[2])
            output.append({'image':im,'pred_index':i,'gt_index':j,'match_2d_iou':similarity,
                           'IoU3D':v3,'IoUBEV':vbev,'center_error_m':dist,
                           'depth_abs_error_m':depth_err,'center_z_gt_m':float(gc[2]),'center_z_pred_m':float(pc[2])})
            usedp.add(i);usedg.add(j);matched+=1
    summary={'images_evaluated':len(gt),'gt_objects':gt_count,'pred_objects':pred_count,'matched':matched,
             'recall_by_2d_match':matched/gt_count if gt_count else None,
             'mean_IoU3D_matched':float(np.mean([x['IoU3D'] for x in output])) if output else None,
             'mean_IoUBEV_matched':float(np.mean([x['IoUBEV'] for x in output])) if output else None,
             'center_MAE_m_matched':float(np.mean([x['center_error_m'] for x in output])) if output else None,
             'depth_MAE_m_matched':float(np.mean([x['depth_abs_error_m'] for x in output])) if output else None,
             'IoU3D_ge_0_7_rate_matched':float(np.mean([x['IoU3D']>=.7 for x in output])) if output else None,
             'note':'This is a geometric diagnostic on 2D-matched objects; NOT KITTI official AP3D/R40.'}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    with (out/'matched_objects.csv').open('w',newline='') as f:
        columns=['image','pred_index','gt_index','match_2d_iou','IoU3D','IoUBEV','center_error_m','depth_abs_error_m','center_z_gt_m','center_z_pred_m']
        wr=csv.DictWriter(f,fieldnames=columns);wr.writeheader();wr.writerows(output)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
