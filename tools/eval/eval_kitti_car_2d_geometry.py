#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline KITTI Car 2D localization + vanishing-point geometry audit.

Reads saved kitti_full_2d_inference.py JSON (split.images[].detections[]),
compares 2D YOLO labels on the same split, and pairs GT objects across models.
No GPU, no inference, no training. Geometric scores mimic lossVPCL's
homogeneous line determinant, for diagnostic purposes only.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from itertools import combinations
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

GROUPS = {
    'axis_01': ((0,1),(3,2),(4,5),(7,6)),
    'axis_12': ((1,2),(0,3),(5,6),(4,7)),
    'vertical': ((0,4),(1,5),(2,6),(3,7)),
}
GROUP_TRIPLES = tuple(combinations(range(4),3))
EXTS = {'.png','.jpg','.jpeg'}

def bbox_from_cxywh(vals):
    x,y,w,h = map(float, vals)
    return np.array([x-w/2,y-h/2,x+w/2,y+h/2],dtype=float)

def iou(a,b):
    x1,y1=np.maximum(a[:2],b[:2]); x2,y2=np.minimum(a[2:],b[2:])
    inter=max(0.,x2-x1)*max(0.,y2-y1)
    aa=max(0.,a[2]-a[0])*max(0.,a[3]-a[1]); bb=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    return inter/max(aa+bb-inter,1e-12)

def geometry(uv,box, eps=1e-6):
    """Mean squared determinant of normalized 3-line homogeneous matrices.
    Same groups, centered point coords and sqrt(bbox area) normalization as VPCL.
    Returns nan for a group without valid triples. Lower is better.
    """
    uv=np.asarray(uv,float).reshape(8,2)
    area=max(1.,(box[2]-box[0])*(box[3]-box[1]))
    p=(uv-uv.mean(axis=0))/math.sqrt(area)
    hom=np.c_[p,np.ones(8)]
    outputs={}
    valid_values=[]
    for group,edges in GROUPS.items():
        lines=[]; valid=[]
        for a,b in edges:
            line=np.cross(hom[a],hom[b]); norm=np.linalg.norm(line)
            valid.append(bool(np.isfinite(norm) and norm>eps))
            lines.append(line/max(norm,eps))
        errors=[]
        for triple in GROUP_TRIPLES:
            if all(valid[t] for t in triple):
                errors.append(float(np.linalg.det(np.array([lines[t] for t in triple]))**2))
        val=float(np.mean(errors)) if errors else math.nan
        outputs['vpcl_'+group]=val
        valid_values.extend(errors)
    outputs['vpcl_all']=float(np.mean(valid_values)) if valid_values else math.nan
    return outputs

def read_labels(path, width, height, cls=0):
    out=[]
    if not path.exists():return out
    for line_idx,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines()):
        fields=line.strip().split()
        if not fields: continue
        if len(fields)!=21:
            raise ValueError(f'Expected 21-column YOLO pose label; {path}:{line_idx+1}, found {len(fields)}')
        try:
            if int(float(fields[0]))!=cls:continue
            vals=np.array([float(v) for v in fields[1:]],float)
            box=bbox_from_cxywh(vals[:4])*[width,height,width,height]
            points=vals[4:].reshape(8,2)*[width,height]
        except Exception as exc:raise ValueError(f'Bad label {path}:{line_idx+1}: {exc}') from exc
        if not np.isfinite(vals).all():continue
        out.append({'gt_line_index':line_idx,'box':box,'uv':points})
    return out

def collect_image_paths(root,split):
    ans={}
    folder=root/'images'/split
    if not folder.is_dir():raise FileNotFoundError(folder)
    for p in folder.iterdir():
        if p.suffix.lower() in EXTS:
            if p.stem in ans:raise RuntimeError(f'Duplicate image stem: {p.stem}')
            ans[p.stem]=p
    return ans

def evaluate(path, root, split, min_conf, match_iou, tag):
    payload=json.loads(path.read_text(encoding='utf-8'))
    spl=payload.get('split')
    if not isinstance(spl,dict) or not isinstance(spl.get('images'),list):
        raise ValueError(f'{path}: Expected {{"split": {{"images": [...]}}}}')
    if spl.get('split') and spl['split']!=split:
        raise ValueError(f'{path}: JSON split={spl["split"]}, desired={split}')
    images=collect_image_paths(root,split)
    scores={}; stats={'images':0,'gt_car':0,'pred_car_above_conf':0,'matched':0}
    encountered=set()
    for record in spl['images']:
        img_name=record.get('image_file')
        if not img_name:continue
        stem=Path(img_name).stem
        if stem in encountered:raise RuntimeError(f'Duplicate JSON image: {stem}')
        encountered.add(stem)
        p=images.get(stem)
        if p is None: raise FileNotFoundError(f'{path}: image stem {stem} not in {root}/images/{split}')
        with Image.open(p) as image:width,height=image.size
        gt=read_labels(root/'labels'/split/f'{stem}.txt',width,height)
        detections=[]
        for idx,d in enumerate(record.get('detections',[])):
            if int(d.get('class_id',-1))!=0 or float(d.get('confidence',0))<min_conf:continue
            uv=np.asarray(d.get('keypoints_px',[]),float)
            box=np.asarray(d.get('bbox_xyxy_px',[]),float)
            if uv.shape!=(8,2) or box.shape!=(4,) or not np.isfinite(uv).all() or not np.isfinite(box).all():continue
            if box[2]<=box[0] or box[3]<=box[1]:continue
            detections.append({'det_index':idx,'uv':uv,'box':box,'confidence':float(d['confidence'])})
        stats['images']+=1; stats['gt_car']+=len(gt);stats['pred_car_above_conf']+=len(detections)
        if not gt or not detections: continue
        # Match one GT and one prediction by maximum bipartite box IoU, class Car only.
        # IoU below threshold forbidden; add unmatched dummy nodes to avoid forcing bad matches.
        nr,nc=len(detections),len(gt)
        overlaps=np.array([[iou(d['box'],g['box']) for g in gt] for d in detections])
        cost=np.where(overlaps>=match_iou,1.-overlaps,1e3)
        ii,jj=linear_sum_assignment(cost)
        for a,b in zip(ii,jj):
            if overlaps[a,b]<match_iou:continue
            d,g=detections[a],gt[b]
            delta=np.linalg.norm(d['uv']-g['uv'],axis=1)
            diagonal=max(1.,np.linalg.norm(g['box'][2:]-g['box'][:2]))
            row={'model':tag,'frame':stem,'gt_line_index':g['gt_line_index'],
                 'det_index':d['det_index'],'confidence':d['confidence'],
                 'box_iou':float(overlaps[a,b]),
                 'nme':float(np.mean(delta)/diagonal),
                 'mean_point_error_px':float(delta.mean()),
                 'max_point_error_px':float(delta.max())}
            pg=geometry(d['uv'],d['box'])
            gg=geometry(g['uv'],g['box'])
            for k in pg:
                row[k]=pg[k]
                row['gt_'+k]=gg[k]
                row['vpcl_excess_'+k.removeprefix('vpcl_')]=pg[k]-gg[k]
            key=(stem,g['gt_line_index'])
            if key in scores:raise RuntimeError(f'Duplicate GT match {key}')
            scores[key]=row;stats['matched']+=1
    return scores,stats

def mean(vals):
    valid=np.asarray([v for v in vals if math.isfinite(v)],float)
    return float(np.mean(valid)) if len(valid) else None

def dump_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description='Offline paired KITTI Car NME and VPCL-style geometric evaluation')
    ap.add_argument('--train2',type=Path,required=True)
    ap.add_argument('--train3',type=Path,required=True)
    ap.add_argument('--dataset-root',type=Path,required=True)
    ap.add_argument('--split',choices=('val','test'),default='test')
    ap.add_argument('--conf',type=float,default=0.25)
    ap.add_argument('--match-iou',type=float,default=0.5)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    datasets={}; summaries={}
    for name,p in [('train2_vpcl',args.train2),('train3_baseline',args.train3)]:
        print(f'Reading {name}: {p}',flush=True)
        rows,stat=evaluate(p,args.dataset_root,args.split,args.conf,args.match_iou,name)
        datasets[name]=rows
        summaries[name]={'counts':stat,'means_on_own_matches':{k:mean([r[k] for r in rows.values()]) for k in (
            'nme','mean_point_error_px','vpcl_all','vpcl_axis_01','vpcl_axis_12','vpcl_vertical',
            'vpcl_excess_all','vpcl_excess_vertical')}}
        dump_csv(args.out/f'{name}_matched.csv',list(rows.values()))
    shared=sorted(set(datasets['train2_vpcl']) & set(datasets['train3_baseline']))
    metrics=('nme','mean_point_error_px','vpcl_all','vpcl_axis_01','vpcl_axis_12','vpcl_vertical',
             'vpcl_excess_all','vpcl_excess_vertical')
    pairs=[]
    for frame,gt_i in shared:
        a=datasets['train2_vpcl'][(frame,gt_i)]
        b=datasets['train3_baseline'][(frame,gt_i)]
        row={'frame':frame,'gt_line_index':gt_i}
        for k in metrics:
            row['train2_'+k]=a[k];row['train3_'+k]=b[k]
            row['delta_train2_minus_train3_'+k]=a[k]-b[k]
        pairs.append(row)
    dump_csv(args.out/'paired_common_car.csv',pairs)
    sums={}
    for k in metrics:
        sums[k]={
            'train2':mean([r['train2_'+k] for r in pairs]),
            'train3':mean([r['train3_'+k] for r in pairs]),
            'delta_train2_minus_train3':mean([r['delta_train2_minus_train3_'+k] for r in pairs])}
    result={'split':args.split,'confidence':args.conf,'match_box_iou':args.match_iou,
            'paired_common_car':len(shared),'model_summary':summaries,
            'paired_means':sums,
            'notes':[
            'Only original class_id=0 on 21-column YOLO 2D labels (may merge KITTI Car/Van/Truck).',
            'NME is mean point Euclidean distance divided by GT 2D bounding box diagonal.',
            'vpcl_* are mean squared 3-line determinants, lower is more concurrent. Axis groups exactly follow lossvpcl.py.',
            'These are geometry diagnostics, not GT VP distance, and may be reduced by degenerate or collapsed corner predictions.',
            'vpcl_excess = prediction score minus GT score; lower is not automatically more accurate: compare NME and 3D as well.',
            'This is matched-objects-only evaluation, not AP. AP must still come from eval_pose_oks_nme.py.',
            'If evaluation set includes train-seen images, metrics cannot be treated as independent generalization.' ]}
    (args.out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nCOMMON PAIRED GT CAR:',len(shared))
    for k,v in sums.items():print(f'{k:24s}  train2={v["train2"]!s:>18}  train3={v["train3"]!s:>18}  difference={v["delta_train2_minus_train3"]}')
    print('Saved to',args.out)

if __name__=='__main__':main()
