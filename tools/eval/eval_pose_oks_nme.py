#!/usr/bin/env python3
"""Evaluate YOLO11 Pose checkpoints on a FIXED YOLO 8-corner validation split.

This is an independent OKS-AP implementation, NOT a claim of exact paper reproduction.
Dependencies: numpy, ultralytics, pillow, pyyaml (installed with ultralytics).
All AP calculations include FPs and missed GTs; NME only uses class-consistent matches.
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,help='YOLO Pose data.yaml containing path/val')
    p.add_argument('--weights',nargs='+',required=True,help='One or more best.pt files')
    p.add_argument('--split',choices=['train','val','test'],default='val')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='0')
    p.add_argument('--conf',type=float,default=0.001)
    p.add_argument('--iou',type=float,default=0.7,help='NMS IoU, not OKS threshold')
    p.add_argument('--sigma',type=float,default=0.125,help='Per-point OKS sigma; paper indicates 0.125')
    p.add_argument('--max-det',type=int,default=300)
    p.add_argument('--nme-normalizer',choices=['diagonal','sqrt_area','max_side'],default='diagonal')
    p.add_argument('--match-iou',type=float,default=0.5,help='2D GT-pred matching for localization NME')
    p.add_argument('--out',default='runs/pose_metric_comparison')
    p.add_argument('--save-pred-jsonl',action='store_true',help='Save pixel-coordinate detections for future 3D linkage')
    return p.parse_args()


def load_dataset(yaml_path,split):
    import yaml
    f=Path(yaml_path).resolve()
    cfg=yaml.safe_load(f.read_text())
    base=Path(cfg.get('path') or f.parent)
    if not base.is_absolute(): base=(f.parent/base).resolve()
    item=cfg[split]
    if isinstance(item,list):
        if len(item)!=1: raise ValueError('Provide one image directory per evaluation split')
        item=item[0]
    imgpath=Path(item)
    if not imgpath.is_absolute(): imgpath=base/imgpath
    if imgpath.is_file():
        paths=[Path(x.strip()) for x in imgpath.read_text().splitlines() if x.strip()]
        paths=[x if x.is_absolute() else (base/x) for x in paths]
    else:
        paths=sorted(p for p in imgpath.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'})
    if not paths: raise ValueError('No images in '+str(imgpath))
    return paths,cfg


def label_path(img):
    ss=list(img.parts)
    if 'images' not in ss: raise ValueError(f'Expected /images/{"..."} in {img}. Use standard YOLO layout.')
    ss[ss.index('images')]='labels'
    return Path(*ss).with_suffix('.txt')


def load_gt(img):
    w,h=Image.open(img).size
    lab=label_path(img)
    rows=[]
    if lab.exists():
        for line in lab.read_text().splitlines():
            if not line.strip():continue
            x=list(map(float,line.split()))
            if len(x)!=21:raise ValueError(f'{lab}: expected 21 columns, got {len(x)}')
            cls=int(x[0]); cx,cy,bw,bh=x[1:5]
            box=np.array([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
            kpt=np.array(x[5:]).reshape(8,2)*[w,h]
            rows.append(dict(cls=cls,box=box,kpt=kpt,area=max(bw*w*bh*h,1.0)))
    return rows


def box_iou(a,b):
    iw=max(0.,min(a[2],b[2])-max(a[0],b[0]));ih=max(0.,min(a[3],b[3])-max(a[1],b[1]))
    ar=max(0.,(a[2]-a[0])*(a[3]-a[1]));br=max(0.,(b[2]-b[0])*(b[3]-b[1]))
    return iw*ih/max(1.e-12,ar+br-iw*ih)


def oks(pred,gt,sigma):
    d2=np.sum((pred['kpt']-gt['kpt'])**2,axis=1)
    return float(np.exp(-d2/(2.0*sigma*sigma*gt['area']+1.e-9)).mean())


def compute_ap(tp,conf,gt_count):
    if gt_count==0:return None
    if not len(tp):return 0.0
    ix=np.argsort(-np.asarray(conf),kind='stable')
    tp=np.asarray(tp)[ix]; fp=1-tp
    recall=np.cumsum(tp)/gt_count
    precision=np.cumsum(tp)/np.maximum(1,np.cumsum(tp)+np.cumsum(fp))
    # 101-point interpolated AP (COCO-like interpolation; does not implement COCO ignore/crowd rules).
    out=0.
    for r in np.linspace(0,1,101):
        arr=precision[recall>=r]
        out+=float(arr.max()) if len(arr) else 0.
    return out/101.


def localization(dets,gts,thr,normalizer):
    candidates=[]
    for i,d in enumerate(dets):
        for j,g in enumerate(gts):
            if d['cls']==g['cls']:
                overlap=box_iou(d['box'],g['box'])
                if overlap>=thr:candidates.append((overlap,i,j))
    done_d=set();done_g=set();values=[];px=[]
    for _,i,j in sorted(candidates,reverse=True):
        if i in done_d or j in done_g:continue
        done_d.add(i);done_g.add(j)
        g=gts[j];d=dets[i]
        width=max(1e-9,g['box'][2]-g['box'][0]);height=max(1e-9,g['box'][3]-g['box'][1])
        scale={'diagonal':np.hypot(width,height),'sqrt_area':np.sqrt(width*height),'max_side':max(width,height)}[normalizer]
        errs=np.linalg.norm(d['kpt']-g['kpt'],axis=1)
        px.extend(errs.tolist());values.extend((errs/scale).tolist())
    return values,px,len(done_d)


def metrics_for_model(model,imgs,args):
    thresholds=np.arange(.5,.951,.05).round(2)
    all_gt=defaultdict(int); ranks=defaultdict(lambda:defaultdict(lambda:{'tp':[],'conf':[]}))
    nme=[];pixel=[];local_matches=0;pred_records=[];num_gt=0;num_predictions=0
    for idx,img in enumerate(imgs):
        gt=load_gt(img);num_gt+=len(gt)
        for g in gt:all_gt[g['cls']]+=1
        res=model.predict(source=str(img),imgsz=args.imgsz,device=args.device,conf=args.conf,
                          iou=args.iou,max_det=args.max_det,verbose=False)[0]
        detections=[]
        if res.boxes is not None and res.keypoints is not None:
            kpts=res.keypoints.xy.cpu().numpy()
            boxes=res.boxes.xyxy.cpu().numpy();conf=res.boxes.conf.cpu().numpy();clses=res.boxes.cls.cpu().numpy().astype(int)
            if len(kpts)!=len(boxes):raise RuntimeError('Prediction boxes / kpts count mismatch')
            for j in range(len(boxes)):
                if kpts[j].shape!=(8,2):raise ValueError(f'Expected 8 keypoints, got {kpts[j].shape}')
                detections.append(dict(cls=int(clses[j]),conf=float(conf[j]),box=boxes[j],kpt=kpts[j]))
        num_predictions+=len(detections)
        loc,pix,m=localization(detections,gt,args.match_iou,args.nme_normalizer)
        nme.extend(loc);pixel.extend(pix);local_matches+=m
        classes=set(all_gt.keys())|set(d['cls'] for d in detections)
        for cls in classes:
            preds=sorted((d for d in detections if d['cls']==cls),key=lambda x:-x['conf'])
            targets=[g for g in gt if g['cls']==cls]
            sim=np.array([[oks(p,g,args.sigma) for g in targets] for p in preds]).reshape(len(preds),len(targets))
            for t in thresholds:
                taken=set()
                for j,p in enumerate(preds):
                    candidates=[(sim[j,k],k) for k in range(len(targets)) if k not in taken and sim[j,k]>=t]
                    matched=bool(candidates)
                    if matched:taken.add(max(candidates)[1])
                    ranks[cls][float(t)]['tp'].append(int(matched))
                    ranks[cls][float(t)]['conf'].append(p['conf'])
        if args.save_pred_jsonl:
            pred_records.append({'image':str(img),'detections':[{'class_id':d['cls'],'score':d['conf'],'bbox_xyxy':d['box'].tolist(),'corners_2d_image':d['kpt'].tolist()} for d in detections]})
        if (idx+1)%100==0:print(f'  {idx+1}/{len(imgs)} images')
    perclass={}
    for cls,n in sorted(all_gt.items()):
        aps={str(t):compute_ap(ranks[cls][float(t)]['tp'],ranks[cls][float(t)]['conf'],n) for t in thresholds}
        perclass[str(cls)]={'gt_count':n,'AP_OKS_50':aps['0.5'],'mAP_OKS_50_95':float(np.mean(list(aps.values()))),'AP_by_threshold':aps}
    def mean_field(field):return float(np.mean([v[field] for v in perclass.values()])) if perclass else None
    return dict(images=len(imgs),gt_objects=num_gt,predictions=num_predictions,matched_objects_for_nme=local_matches,
                NME=float(np.mean(nme)) if nme else None,mean_point_error_px=float(np.mean(pixel)) if pixel else None,
                AP_OKS_50=mean_field('AP_OKS_50'),mAP_OKS_50_95=mean_field('mAP_OKS_50_95'),
                nme_normalizer=args.nme_normalizer,match_box_iou=args.match_iou,oks_sigma=args.sigma,
                classes=perclass),pred_records


def main():
    a=parse_args();paths,cfg=load_dataset(a.data,a.split);from ultralytics import YOLO
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    results={}
    for i,w in enumerate(a.weights):
        key=f'{i+1}_{Path(w).parent.parent.name}_{Path(w).stem}'
        print(f'\nEvaluating {key}: {w}')
        model=YOLO(w);met,records=metrics_for_model(model,paths,a)
        met['weights']=str(Path(w).resolve());results[key]=met
        if a.save_pred_jsonl:
            with (out/f'{key}_detections.jsonl').open('w') as f:
                for r in records:f.write(json.dumps(r)+'\n')
        print(json.dumps({k:v for k,v in met.items() if k not in ('classes','weights')},indent=2))
    (out/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
    with (out/'comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['run','images','GT','predictions','matched_for_NME','NME','mean_point_error_px','AP_OKS_50','mAP_OKS_50_95','sigma','normalizer'])
        for name,r in results.items():writer.writerow([name,r['images'],r['gt_objects'],r['predictions'],r['matched_objects_for_nme'],r['NME'],r['mean_point_error_px'],r['AP_OKS_50'],r['mAP_OKS_50_95'],r['oks_sigma'],r['nme_normalizer']])
    print('Saved',out/'comparison.csv')
if __name__=='__main__':main()
