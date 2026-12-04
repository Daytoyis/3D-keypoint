#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UE5 monocular car recovery from saved YOLO 8x2 predictions (no GT as solver input).

Based on KITTI_Car_3D_Recovery.py C1. Calibrated UE5 gravity is extracted
from world_to_camera; fit uses a gravity-aligned virtual camera frame (meters),
so oblique intersection-pole cameras do NOT violate an upright-cuboid model.
3D GT is read only after each frame has been recovered, for association/scoring.

Uses provided per-frame camera K, world_to_camera rotation, and independent
metric car-size priors. Does not use GT dimensions, GT camera corners, or GT
road height in fitting. Full metric scale remains prior-dependent.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from PIL import Image, ImageDraw

# Import the original KITTI project's tested geometry and IoU routines.
try:
    from KITTI_Car_3D_Recovery import (
        Box, SIGNS, EDGES, corners, sign_variants, project,
        iou3d, iou2d, corner_error, aggregate_metric, wrap_pi,
    )
except ImportError as exc:
    raise ImportError('Place this script beside tools/KITTI_Car_3D_Recovery.py') from exc


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def normalize_frame(value):
    name = Path(str(value)).stem
    return name[4:] if name.startswith('uov_') else name


def image_file_for_record(dataset, split, rec):
    rel = rec.get('image_relative_path')
    if rel:
        path = dataset / rel
        if path.is_file():
            return path
    name = rec.get('image_file')
    if name:
        path = dataset / 'images' / split / name
        if path.is_file():
            return path
    return None


def original_json_for_record(ue5_root, rec):
    fid = normalize_frame(rec.get('image_file', rec.get('image_id', '')))
    p = ue5_root / 'labels' / f'{fid}.json'
    if not p.is_file():
        raise FileNotFoundError(f'UE5 camera calibration missing: {p}')
    return p


def calibrated_level_camera(camera):
    """Build gravity-level frame in which +Y is down, +X right, +Z forward.

    Column 3 of world_to_camera rotation maps world up (Z+) to OpenCV camera.
    Camera rotation acts on WORLD directions only; translation is not used.
    This works with arbitrary UE5 yaw/pitch; needs nonvertical optical axis.
    """
    K = np.asarray(camera['K'], float)
    T = np.asarray(camera['world_to_camera'], float)
    if K.shape != (3, 3) or T.shape != (4, 4):
        raise ValueError('camera.K must be 3x3; world_to_camera must be 4x4')
    if not np.isfinite(K).all() or not np.isfinite(T).all() or np.linalg.det(K) == 0:
        raise ValueError('Invalid UE5 calibration matrices')
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=.015):
        raise ValueError('world_to_camera rotation is not orthogonal')
    down = -R[:, 2]
    down /= np.linalg.norm(down)
    # Keep +X level pointing mostly toward image right, as in OpenCV.
    forward_cam = np.array([0., 0., 1.])
    right = np.cross(down, forward_cam)
    norm = np.linalg.norm(right)
    if norm < .05:
        raise ValueError('Near-vertical optical axis; gravity-level basis ambiguous')
    right /= norm
    if right[0] < 0:
        right = -right
    forward = np.cross(right, down)
    forward /= np.linalg.norm(forward)
    B = np.column_stack([right, down, forward])
    # leveled-frame coordinates q = B.T @ X_camera; camera X = B @ q.
    P = np.column_stack([K @ B, np.zeros(3)])
    return K, B, P


def initial_bottom_oblique(K, B, P, uv, assumed_h):
    """Ray intersection using the four vertical 2D keypoint pairs.

    For each pair, solve z_top*r_top - z_bottom*r_bottom = -h*down_cam.
    Unlike KITTI dv=fy*h/Z, this remains valid for pitched UE5 cameras.
    """
    kinv = np.linalg.inv(K)
    down_cam = B[:, 1]
    points = []
    depths = []
    for i in range(4):
        ray_bottom = kinv @ np.array([uv[i, 0], uv[i, 1], 1.])
        ray_top = kinv @ np.array([uv[i + 4, 0], uv[i + 4, 1], 1.])
        A = np.column_stack([ray_top, -ray_bottom])
        sol, _, _, _ = np.linalg.lstsq(A, -assumed_h * down_cam, rcond=None)
        z_top, z_bottom = sol
        if min(z_top, z_bottom) <= 1. or max(z_top, z_bottom) > 250.:
            continue
        if np.linalg.norm(A @ sol + assumed_h * down_cam) > max(.35, assumed_h * .35):
            continue
        p_cam = z_bottom * ray_bottom
        p_level = B.T @ p_cam
        if np.isfinite(p_level).all():
            points.append(p_level)
            depths.append(z_bottom)
    if len(points) < 2:
        # Safe fallback: infer approximate depths from projected top-bottom gap.
        pix_gap = np.linalg.norm(uv[:4] - uv[4:], axis=1)
        valid = pix_gap[pix_gap > 2.]
        if len(valid) < 2:
            raise ValueError('Cannot initialize 3D from collapsed vertical edges')
        z0 = float(np.clip(K[1, 1] * assumed_h / np.median(valid), 2., 180.))
        for i in range(4):
            ray = kinv @ np.array([uv[i, 0], uv[i, 1], 1.])
            points.append(B.T @ (z0 * ray))
        return np.array(points[:4]), z0
    depth = float(np.median(depths))
    # Recompute all four corners at their respective rays with median depth
    # if an individual pair is unreliable; rely on residual fitting afterwards.
    all_points = []
    for i in range(4):
        rb = kinv @ np.array([uv[i, 0], uv[i, 1], 1.])
        rt = kinv @ np.array([uv[i + 4, 0], uv[i + 4, 1], 1.])
        A = np.column_stack([rt, -rb])
        sol, _, _, _ = np.linalg.lstsq(A, -assumed_h * down_cam, rcond=None)
        z = float(sol[1])
        if not np.isfinite(z) or z < 1. or z > 250. or not (.55 * depth < z < 1.7 * depth):
            z = depth
        all_points.append(B.T @ (z * rb))
    return np.asarray(all_points), depth


def fit_oblique(uv, K, B, P, prior, px_sigma, max_reproj,
                plane=None, plane_sigma=.28, variants=8, max_nfev=90):
    uv = np.asarray(uv, float)
    if uv.shape != (8, 2) or not np.isfinite(uv).all():
        raise ValueError('Expected 8 finite 2D points')
    hm, hs, wm, ws, lm, ls = prior
    bottom, approx_depth = initial_bottom_oblique(K, B, P, uv, hm)
    center = bottom.mean(axis=0)
    # Store bottom center in gravity-level XYZ; +Y is down.
    low = np.array([-250., -100., -250., -4*np.pi, .3, .2, .3])
    high = np.array([250., 100., 250., 4*np.pi, 20., 10., 6.])
    # Use all eight cyclic/reflected variants, as in KITTI baseline.
    seeds = []
    for signs in sign_variants():
        plane_pts = bottom[:, [0, 2]]
        avg = plane_pts.mean(axis=0)
        u = (signs[:, 0, None] * (plane_pts - avg)).mean(axis=0)
        v = (signs[:, 1, None] * (plane_pts - avg)).mean(axis=0)
        yaw0 = math.atan2(-u[1], u[0])
        l0 = 2. * np.linalg.norm(u)
        w0 = 2. * np.linalg.norm(v)
        if l0 < .5 or l0 > 15.: l0 = lm
        if w0 < .3 or w0 > 8.: w0 = wm
        p0 = np.array([center[0], center[1], center[2], yaw0, l0, w0, hm])
        p0 = np.clip(p0, low+1e-4, high-1e-4)
        seeds.append((signs, p0))
    all_candidates = []
    for signs, p0 in seeds[:variants]:
        def residual(p):
            x, y, z, yaw, l, w, h = p
            xyz = corners(h, w, l, np.array([x, y, z]), yaw, signs)
            try:
                pix = ((project(P, xyz) - uv) / px_sigma).ravel()
            except ValueError:
                pix = np.full(16, 1e3)
            prior_r = np.array([(h-hm)/hs, (w-wm)/ws, (l-lm)/ls])
            if plane is None:
                return np.r_[pix, prior_r]
            yg = plane['yref'] + plane['ax']*(x-plane['xref']) + plane['az']*(z-plane['zref'])
            return np.r_[pix, prior_r, (y-yg)/plane_sigma]
        try:
            opt = least_squares(residual, p0, bounds=(low, high),
                                loss='soft_l1', f_scale=2.5, max_nfev=max_nfev)
            x,y,z,yaw,l,w,h = opt.x
            xyz = corners(h,w,l,np.array([x,y,z]),yaw,signs)
            rms = float(np.sqrt(np.mean((project(P,xyz)-uv)**2)))
            obj = float(np.sum(residual(opt.x)**2))
            if l < w:
                l,w = w,l
                yaw -= np.pi / 2.
            box = Box(float(h),float(w),float(l),np.array([x,y,z]),wrap_pi(yaw))
            all_candidates.append((obj,rms,box,xyz))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    if not all_candidates:
        raise ValueError('All fitting variants failed')
    all_candidates.sort(key=lambda p: p[0])
    obj, rms, box, xyz = all_candidates[0]
    if rms > max_reproj:
        raise ValueError(f'Reprojection RMSE {rms:.2f}px > {max_reproj}px')
    return {'box':box,'xyz':xyz,'rmse':rms,'objective':obj,'approx_depth':approx_depth}


def estimate_ue5_frame_plane(rows, max_slope=.08):
    centers = np.array([r['initial']['box'].center for r in rows
                        if r['initial'] is not None], float)
    if len(centers) < 4 or np.ptp(centers[:, 0]) < 3 or np.ptp(centers[:, 2]) < 8:
        return None
    xref, yref, zref = np.median(centers,axis=0)
    X, Z = centers[:, 0] - xref, centers[:, 2] - zref
    def residual(v):
        ax,az,base = v
        return np.r_[((base+ax*X+az*Z)-centers[:,1])/.28,
                     ax/.035, az/.035]
    try:
        fit = least_squares(residual,[0.,0.,yref],
                            bounds=([-max_slope,-max_slope,-100.],[max_slope,max_slope,100.]),
                            loss='soft_l1',f_scale=1.,max_nfev=120)
        ax,az,yref = map(float,fit.x)
        return {'ax':ax,'az':az,'xref':float(xref),'yref':yref,
                'zref':float(zref),'num_initial_boxes':len(centers)}
    except (ValueError,FloatingPointError):
        return None


def gt_as_box(obj, B):
    """Convert GT corners (meters, OpenCV camera) to level-aligned Box.

    This is post-hoc scoring only. UE5 boxes may have mild pitch/roll:
    we report the non-upright residual as a diagnostic. Original ordered
    camera 3D corners remain available for error scoring.
    """
    arr = np.asarray(obj.get('corners_3d_camera', []),float)
    if arr.shape != (8,3) or not np.isfinite(arr).all():
        raise ValueError('GT has no 8x3 camera corners')
    level = arr @ B  # row-wise B.T transform
    bottom = level[:4]
    top = level[4:]
    c = bottom.mean(axis=0)
    h = float(np.mean(bottom[:, 1] - top[:, 1]))
    # P0->P1 = width; P1->P2 = long according to canonical signs.
    width_edge = .5 * (np.linalg.norm(bottom[1]-bottom[0]) +
                       np.linalg.norm(bottom[2]-bottom[3]))
    long_edge = .5 * (np.linalg.norm(bottom[2]-bottom[1]) +
                      np.linalg.norm(bottom[3]-bottom[0]))
    v_long = (bottom[0] + bottom[1] - bottom[2] - bottom[3]) / 4.
    yaw = math.atan2(-v_long[2], v_long[0])
    if min(h,width_edge,long_edge) <= .1:
        raise ValueError('Degenerate UE5 GT cuboid')
    box = Box(h,float(width_edge),float(long_edge),c,wrap_pi(yaw))
    upright_dev = float(np.max(np.abs(bottom[:, 1]-c[1])))
    return box, level, upright_dev


def gt_for_frame(geometry_index, dataset, split, record, B):
    key = (split, record['image_file'])
    if key not in geometry_index:
        raise FileNotFoundError(f'GT geometry row missing: {key}')
    meta = geometry_index[key]
    gt_objs = meta.get('objects',[])
    label_path = dataset / 'labels' / split / (Path(record['image_file']).stem+'.txt')
    if not label_path.is_file():
        raise FileNotFoundError(f'GT YOLO labels missing: {label_path}')
    labels = [line.strip().split() for line in label_path.read_text().splitlines() if line.strip()]
    if len(labels) != len(gt_objs):
        raise ValueError(f'GT object count differs from YOLO labels: {key}, {len(labels)} vs {len(gt_objs)}')
    w,h = float(record['width']),float(record['height'])
    gt=[]
    for i,(label,obj) in enumerate(zip(labels,gt_objs)):
        if int(label[0]) != 0 or int(obj.get('class_id',-1)) != 0:
            continue
        cx,cy,bw,bh = map(float,label[1:5])
        bbox=np.array([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
        try:
            box, level_pts,dev=gt_as_box(obj,B)
        except ValueError:
            continue
        gt.append({'index':i,'source_class':obj.get('source_class','unknown'),
                   'bbox':bbox,'box':box,'corners_level':level_pts,
                   'upright_deviation_m':dev})
    return gt


def associate(recovered, gt, match_iou):
    valid_ids=[i for i,r in enumerate(recovered) if r['final'] is not None]
    if not valid_ids or not gt:
        return {}
    cost=np.ones((len(valid_ids),len(gt)),float)*1e3
    for a,ri in enumerate(valid_ids):
        for j,g in enumerate(gt):
            cost[a,j]=1.-iou2d(recovered[ri]['bbox'],g['bbox'])
    ii,jj=linear_sum_assignment(cost)
    return {valid_ids[int(a)]:(int(b),float(1.-cost[a,b]))
            for a,b in zip(ii,jj) if cost[a,b] <= 1.-match_iou}


def serialize_fit(fit, B):
    if fit is None:
        return None
    box=fit['box']
    return {'h_m':box.h,'w_m':box.w,'l_m':box.l,
            'bottom_center_level_xyz_m':box.center.tolist(),
            'bottom_center_camera_xyz_m':(B@box.center).tolist(),
            'yaw_about_level_down_rad':box.yaw,
            'corners_camera_xyz_m':(fit['xyz']@B.T).tolist(),
            'reprojection_rmse_px':fit['rmse']}


def draw_preview(path, rows, K, B, out):
    image=Image.open(path).convert('RGB')
    dr=ImageDraw.Draw(image)
    P=np.column_stack([K@B,np.zeros(3)])
    for r in rows:
        if r['final'] is None:
            continue
        try:
            pix=project(P,r['final']['xyz'])
            for a,b in EDGES:
                dr.line((tuple(pix[a]),tuple(pix[b])),fill=(20,140,255),width=3)
        except ValueError:
            continue
    out.parent.mkdir(parents=True,exist_ok=True)
    image.save(out)


def self_test():
    # Exact pitched camera, known cuboid and prior; not a substitute for UE5 Val validation.
    th=math.radians(30)
    B=np.array([[1,0,0],[0,math.cos(th),-math.sin(th)],[0,math.sin(th),math.cos(th)]],float)
    K=np.array([[3075.,0,1920],[0,3075.,1080],[0,0,1.]])
    P=np.column_stack([K@B,np.zeros(3)])
    truth=Box(1.55,1.80,4.2,np.array([3.0,8.0,28.0]),0.35)
    uv=project(P,corners(truth.h,truth.w,truth.l,truth.center,truth.yaw))
    fit=fit_oblique(uv,K,B,P,(1.55,.18,1.8,.30,4.2,.9),5.,25.)
    print('SELF TEST reproj RMSE=',fit['rmse'])
    print('SELF TEST 3D IoU=',iou3d(fit['box'],truth))
    assert fit['rmse']<.3 and iou3d(fit['box'],truth)>.95
    print('Self test passed')


def main():
    ap=argparse.ArgumentParser(description='UE5 Car 3D recovery from saved 8x2 predictions; GT only for evaluation')
    ap.add_argument('--predictions-json',type=Path,required=False)
    ap.add_argument('--dataset-root',type=Path,default=Path('datasets/UrbanOmniView_3D_All'))
    ap.add_argument('--ue5-root',type=Path,default=Path('datasets/UrbanOmniView'))
    ap.add_argument('--split',choices=['train','val','test'],default='val')
    ap.add_argument('--out',type=Path,default=Path('runs/ue5_car_3d_val'))
    ap.add_argument('--confidence',type=float,default=.25)
    ap.add_argument('--match-iou',type=float,default=.5)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--max-cars-per-image',type=int,default=0,help='0=all car detections above confidence; nonzero is speed ablation only')
    ap.add_argument('--save-images',type=int,default=10)
    ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--disable-frame-plane',action='store_true')
    ap.add_argument('--plane-sigma-m',type=float,default=.28)
    ap.add_argument('--reproj-sigma-px',type=float,default=5.)
    ap.add_argument('--max-reproj-px',type=float,default=25.)
    ap.add_argument('--variants',type=int,choices=[1,2,4,8],default=8)
    ap.add_argument('--max-nfev',type=int,default=90)
    ap.add_argument('--car-height',type=float,default=1.55)
    ap.add_argument('--car-height-sigma',type=float,default=.18)
    ap.add_argument('--car-width',type=float,default=1.8)
    ap.add_argument('--car-width-sigma',type=float,default=.3)
    ap.add_argument('--car-length',type=float,default=4.2)
    ap.add_argument('--car-length-sigma',type=float,default=.9)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        self_test(); return
    if not args.predictions_json or not args.predictions_json.is_file():
        ap.error('--predictions-json is required and must exist')
    for name in ('reproj_sigma_px','max_reproj_px','plane_sigma_m',
                 'car_height','car_height_sigma','car_width','car_width_sigma','car_length','car_length_sigma'):
        if getattr(args,name)<=0:
            ap.error('--'+name.replace('_','-')+' must be >0')
    payload=read_json(args.predictions_json)
    part=payload.get('split',{})
    if part.get('split')!=args.split:
        ap.error(f"prediction JSON split={part.get('split')}, --split={args.split}")
    predictions=part.get('images',[])
    if not predictions:
        ap.error('No predicted images in JSON')
    if args.limit>0:
        predictions=predictions[:args.limit]
    prior=(args.car_height,args.car_height_sigma,args.car_width,args.car_width_sigma,
           args.car_length,args.car_length_sigma)
    geometry_index={}
    if args.evaluate:
        geo=args.dataset_root/'geometry_3d_manifest.jsonl'
        if not geo.is_file():
            ap.error('Missing geometry_3d_manifest.jsonl for evaluation')
        # Hold GT metadata for lookup; never pass to optimizer.
        with geo.open(encoding='utf-8') as f:
            for line in f:
                item=json.loads(line)
                if item.get('source')=='uov' and item.get('split')==args.split:
                    # Extracted sidecars may contain resolved image symlinks (008928.jpg)
                    # rather than staged prediction names (uov_008928.jpg).
                    # Use label_2d's prefixed stem, which remains stable.
                    lbl_stem = Path(item.get('label_2d', '')).stem
                    img_ext = Path(item.get('image', '')).suffix.lower()
                    if lbl_stem.startswith('uov_') and img_ext:
                        key = (item['split'], lbl_stem + img_ext)
                    else:
                        key = (item['split'], 'uov_' + normalize_frame(item['image']) + img_ext)
                    if key in geometry_index:
                        raise ValueError(f'Duplicate GT image: {key}')
                    geometry_index[key]=item
    args.out.mkdir(parents=True,exist_ok=True)
    out_recovered=args.out/'recovered_3d_car.jsonl'
    out_metric=args.out/'metrics.csv'
    counters=Counter()
    metric_rows=[]
    samples_by_source=Counter()
    with out_recovered.open('w',encoding='utf-8') as recovered_f:
        for fi,rec in enumerate(predictions,1):
            imgfile=image_file_for_record(args.dataset_root,args.split,rec)
            if imgfile is None:
                counters['missing_image']+=1;continue
            raw=read_json(original_json_for_record(args.ue5_root,rec))
            K,B,P=calibrated_level_camera(raw.get('camera',{}))
            rows=[]
            for det_idx,det in enumerate(rec.get('detections',[])):
                if int(det.get('class_id',-1))!=0 or float(det.get('confidence',0))<args.confidence:
                    continue
                uv=np.asarray(det.get('keypoints_px',[]),float)
                bbox=np.asarray(det.get('bbox_xyxy_px',[]),float)
                if uv.shape!=(8,2) or bbox.shape!=(4,) or not np.isfinite(uv).all() or not np.isfinite(bbox).all():
                    counters['bad_predictions']+=1;continue
                rows.append({'det_index':det_idx,'confidence':float(det['confidence']),
                             'bbox':bbox,'uv':uv,'initial':None,'final':None,
                             'plane_applied':False,'failure_reason':None})
            rows.sort(key=lambda r:-r['confidence'])
            if args.max_cars_per_image>0:
                counters['excluded_by_car_cap']+=max(0,len(rows)-args.max_cars_per_image)
                rows=rows[:args.max_cars_per_image]
            counters['car_above_conf']+=len(rows)
            for r in rows:
                try:
                    r['initial']=fit_oblique(r['uv'],K,B,P,prior,args.reproj_sigma_px,
                                             args.max_reproj_px,max_nfev=args.max_nfev,
                                             variants=args.variants)
                    r['final']=r['initial']
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    r['failure_reason']=f'{type(exc).__name__}: {exc}'
                    counters['initial_fit_failed']+=1
            plane=None if args.disable_frame_plane else estimate_ue5_frame_plane(rows)
            if plane:
                for r in rows:
                    if r['initial'] is None:
                        continue
                    try:
                        f=fit_oblique(r['uv'],K,B,P,prior,args.reproj_sigma_px,
                                      args.max_reproj_px,plane,args.plane_sigma_m,
                                      max_nfev=args.max_nfev,variants=args.variants)
                        if f['rmse']<=max(r['initial']['rmse']+3.,r['initial']['rmse']*1.6):
                            r['final']=f;r['plane_applied']=True
                            counters['plane_refined']+=1
                    except (ValueError,FloatingPointError,np.linalg.LinAlgError):
                        counters['plane_refine_failed']+=1
            counters['frames']+=1
            counters['recovered']+=sum(r['final'] is not None for r in rows)
            gt=[];matches={}
            if args.evaluate:
                # GT is used only AFTER all 3D fits have been calculated.
                gt=gt_for_frame(geometry_index,args.dataset_root,args.split,rec,B)
                counters['gt_car']+=len(gt)
                matches=associate(rows,gt,args.match_iou)
                counters['matched_car']+=len(matches)
                for ri,(gi,match2d) in matches.items():
                    r=rows[ri];g=gt[gi]
                    box=r['final']['box']; gb=g['box']; xyz=r['final']['xyz']
                    cdelta=box.center-gb.center
                    depth_gt=float((B@gb.center)[2])
                    depth_pred=float((B@box.center)[2])
                    source=g['source_class']
                    samples_by_source[source]+=1
                    stage=r['initial']
                    metric_rows.append({
                        'split':args.split, 'frame':normalize_frame(rec['image_file']),
                        'det_index':r['det_index'],'gt_index':g['index'],
                        'gt_source_class':source,'confidence':r['confidence'],
                        'match_2d_iou':match2d,'gt_depth_m':depth_gt,
                        'iou3d':iou3d(box,gb),
                        'center_error_m':float(np.linalg.norm(cdelta)),
                        'depth_abs_error_m':abs(depth_pred-depth_gt),
                        'height_abs_error_m':abs(box.h-gb.h),
                        'width_abs_error_m':abs(box.w-gb.w),
                        'length_abs_error_m':abs(box.l-gb.l),
                        'yaw_error_mod_pi_rad':float(abs((box.yaw-gb.yaw+np.pi/2)%np.pi-np.pi/2)),
                        'corner_rmse_m':corner_error(xyz,g['corners_level']),
                        'reproj_rmse_px':r['final']['rmse'],
                        'stage1_iou3d':iou3d(stage['box'],gb),
                        'stage1_center_error_m':float(np.linalg.norm(stage['box'].center-gb.center)),
                        'stage1_depth_abs_error_m':abs(float((B@stage['box'].center)[2])-depth_gt),
                        'gt_upright_deviation_m':g['upright_deviation_m'],
                        'frame_plane_refinement_applied':r['plane_applied']})
            if args.save_images>0 and counters['frames']<=args.save_images:
                draw_preview(imgfile,rows,K,B,args.out/'visualizations'/f"{Path(rec['image_file']).stem}.jpg")
            out_frame={'frame':normalize_frame(rec['image_file']),'image_file':rec['image_file'],
                       'split':args.split,'camera_level_basis_columns':B.tolist(),
                       'estimated_frame_plane':plane,
                       'car_predictions_after_conf':len(rows),
                       'detections':[{'det_index':r['det_index'],'confidence':r['confidence'],
                                      'bbox_xyxy_px':r['bbox'].tolist(),
                                      'keypoints_px_predicted':r['uv'].tolist(),
                                      'status':'ok' if r['final'] is not None else 'failed',
                                      'stage1':serialize_fit(r['initial'],B),
                                      'pred_3d':serialize_fit(r['final'],B),
                                      'frame_plane_refinement_applied':r['plane_applied'],
                                      'failure_reason':r['failure_reason']} for r in rows]}
            recovered_f.write(json.dumps(out_frame,ensure_ascii=False)+'\n')
            if fi%10==0 or fi==len(predictions):
                print(f'[{fi}/{len(predictions)}] frames={counters["frames"]} car={counters["car_above_conf"]} recovered={counters["recovered"]} GTmatched={counters["matched_car"]}',flush=True)
    if args.evaluate and metric_rows:
        with out_metric.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(metric_rows[0].keys()))
            writer.writeheader();writer.writerows(metric_rows)
    summary={
        'method':'C1 UE5: predicted 8x2 + UE5 K and world-derived gravity + independent size priors + optional estimated weak plane',
        'split':args.split,'prediction_json':str(args.predictions_json),
        'dataset_root':str(args.dataset_root),'ue5_root':str(args.ue5_root),
        'image_count':len(predictions),'confidence_threshold':args.confidence,
        'max_cars_per_image':args.max_cars_per_image,
        'frame_plane_enabled':not args.disable_frame_plane,
        'counts':dict(counters),
        'class_size_priors_m':{'h':args.car_height,'w':args.car_width,'l':args.car_length},
        'reconstruction_uses_gt':False,
        'cautions':[
            'Metric scale depends on independent class-size prior; monocular geometric scale is ambiguous.',
            'Image-derived plane is not an observed road plane.',
            'Car class combines car, van, truck, bus; a shared prior may bias large vehicles.',
            '3D IoU uses upright gravity-aligned cuboids; non-upright GT causes approximation.',
            'Only matched detections enter mean error/IoU statistics; also report GT recall.'
        ]}
    if args.evaluate:
        numgt=counters['gt_car']
        ev={'gt_objects':numgt,'matched_gt_objects':counters['matched_car'],
            'matched_recall_over_gt':counters['matched_car']/numgt if numgt else None,
            'matched_by_source_class':dict(samples_by_source),
            'metrics_on_matched_objects':{}}
        keys=['iou3d','center_error_m','depth_abs_error_m','height_abs_error_m',
              'width_abs_error_m','length_abs_error_m','yaw_error_mod_pi_rad',
              'corner_rmse_m','reproj_rmse_px','stage1_iou3d',
              'stage1_center_error_m','stage1_depth_abs_error_m','gt_upright_deviation_m']
        for key in keys:
            ev['metrics_on_matched_objects'][key]=aggregate_metric(metric_rows,key)
        summary['evaluation']=ev
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print('Files:',out_recovered,args.out/'summary.json',out_metric if args.evaluate else '',flush=True)


if __name__=='__main__':
    main()
