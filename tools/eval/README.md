# YOLO11 KITTI 二维关键点及三维恢复统一评价

## 文件用途

- `eval_pose_oks_nme.py`：直接加载两个 `.pt` 权重，在**完全相同的 YOLO Pose 数据划分**上计算 NME、平均角点像素误差、OKS AP50、OKS mAP50:95。无需重新训练。输出 `comparison.csv` 和 `results.json`。
- `eval_metric_3d.py`：读取三维恢复结果的 JSONL，以及统一数据生成器创建的 `geometry_3d_manifest.jsonl`，计算已匹配目标的真实**米制** IoU3D、BEV IoU、中心距离误差、Z 深度 MAE。**不等于 KITTI 官方 AP3D/R40**。
- `3d_prediction_example.jsonl`：三维恢复输出的格式示意；**示例数据不代表真实结果**。

## 1. 环境

在原 `/mnt/sdb/lys/yolo11` 环境下使用。依赖：`ultralytics`、`numpy`、`Pillow`、`PyYAML`；3D 额外依赖 `shapely`。

## 2. 在同一验证集比较 train-2 与 train-3

把文件放在 `/mnt/sdb/lys/yolo11/tools/`，进入已安装 Ultralytics 的 Python 环境。

```bash
cd /mnt/sdb/lys/yolo11
python tools/eval_pose_oks_nme.py \
  --data /mnt/sdb/lys/yolo11/datasets/YOLO11_3D_Pose_3Source/data.yaml \
  --split val \
  --weights runs/pose/train-2/weights/best.pt runs/pose/train-3/weights/best.pt \
  --imgsz 640 --conf 0.001 --iou 0.7 --sigma 0.125 --device 0 \
  --out runs/compare_train2_train3 --save-pred-jsonl
```

如需对 **KITTI Standalone V4** 单独测试，将 `--data` 改成其 `data.yaml`：

```bash
--data /mnt/sdb/lys/yolo11/datasets/KITTI_3D_Pose_Standalone_v4/data.yaml
```

**注意：** Standalone V4 的角点顺序可能不同于三源统一数据。必须先可视化并确认与网络训练时的八点顺序一致，否则不能直接比较 NME/OKS。本脚本不自动猜测或自动更换角点顺序。

### 评价定义

- 每类、每个 OKS 阈值按预测置信度排序，与同一图像的 GT 一对一匹配；计算 101 点插值 AP；最终对有 GT 的类别宏平均。
- OKS 按 `exp(-d^2/(2*sigma^2*GT_2D_box_area))` 对八点平均，默认 `sigma=0.125`。这个 sigma 来自所上传论文的实现细节；**代码无法保证与原论文全部匹配、可见性、阈值、筛选和 P/R 计算协议完全一致**。
- NME 是每个匹配目标每个角点的像素误差除以 **GT 2D box 对角线**，再对所有匹配点取平均。可设 `--nme-normalizer sqrt_area` 或 `max_side`。不要直接与其他归一化定义的 NME 混比。
- NME 的目标对应关系使用**同类别且 2D IoU≥0.5**的贪心配对；未匹配目标不参与 NME，但参与 AP 的召回与假阳性统计。
- 匹配阈值、输入分辨率、模型权重、类别子集、数据划分必须完全相同。
- 这是独立实现的简化 OKS AP；不包含 COCO crowd/ignore/area ranges，也不能自动保证与 Ultralytics 内部 `metrics.pose` 的逐项实现一致。

## 3. 3D 恢复误差评价

`geometry_3d_manifest.jsonl` 必须包含与预测相同的帧，并有米单位相机坐标 `corners_3d_camera`。这份文件由你上传的统一数据转换器生成，但 UE5 单位不会自动变为米。KITTI 的相机坐标以米计。

使用方法：

```bash
python tools/eval_metric_3d.py \
  --gt /mnt/sdb/lys/yolo11/datasets/YOLO11_3D_Pose_3Source/geometry_3d_manifest.jsonl \
  --pred /path/to/YOUR_KITTI_3D_RECOVERY_RESULTS.jsonl \
  --source kitti --split val --class-id 0 --match-iou 0.5 \
  --out runs/kitti_recovery_3d_eval
```

**重要：** 这套 GT manifest 里的 `split` 属于三源统一数据划分。如果你使用了另行划分的 KITTI Standalone V4，两个划分可能不一致。需要用同一清单重建 GT manifest 或把预测限制到相应数据划分后再评价，不能跨划分混算。

### 预测 JSONL 格式

每行对应一张图像：

```json
{"image":"/mnt/sdb/lys/yolo11/datasets/YOLO11_3D_Pose_3Source/images/val/kitti_000123.png","objects":[{"class_id":0,"score":0.91,"units":"m","corners_2d_image":[[101,101],[120,101],[120,120],[101,120],[101,80],[120,80],[120,99],[101,99]],"corners_3d_camera":[[1,1.5,15],[2,1.5,15],[2,1.5,16],[1,1.5,16],[1,0.0,15],[2,0.0,15],[2,0.0,16],[1,0.0,16]]}]}
```

上面的数值只是示意。请用三维恢复优化后的 8 个三维角点（**KITTI rectified camera、米单位**）替换，绝对不能复制 GT 值冒充预测。二维角点也必须是当前模型预测值且和对应三维框属于同一目标。匹配只依赖同类别和 2D 交并比。

目前**没有收到**你的 `KITTI_Car_3D_Recovery.py` 最新源码与实际结果格式，因此不可能保证其现有输出能直接被 `eval_metric_3d.py` 读取。需要在恢复程序中额外导出上述 JSONL，或写适配器。脚本会严格检查单位和输出缺漏，避免生成看似正确但无效的数字。

### 3D 指标限制

- IoU3D 通过相机 X-Z 地面足迹与 Y 高度区间计算，假设目标框在相机 Y 方向直立、没有俯仰/翻滚。适合典型 KITTI 直立车辆，**不直接适用于未转换坐标的 UE5 Z-up 世界框**。
- `depth_MAE_m_matched` 是相机 Z 方向绝对误差；`center_MAE_m_matched` 是三维中心欧氏距离误差。
- 这是**已通过 2D IoU 匹配的目标上的回归诊断**，没有实现 KITTI Easy/Moderate/Hard 过滤和 AP3D R40。不能直接对照 UrbanOmniDetect 论文 Table 7 的 30.71。
- 缺失目标会影响 `recall_by_2d_match`，但不会自动产生一个有限的回归误差；务必同时报告匹配数量与召回率。

## 4. 官方 UrbanOmniDetect 源码对照

GitHub：<https://github.com/mkturkcan/urbanomnidetect>

官方 `eval3d.py`：<https://github.com/mkturkcan/urbanomnidetect/blob/main/eval3d.py>

官方 `homography_rt.py`：<https://github.com/mkturkcan/urbanomnidetect/blob/main/homography_rt.py>

官方脚本将单应性变换后的 BEV 底部四边形与**图像空间竖直跨度**组合成近似三维体积。它的这种 `3d` 指标**并不是直接使用 KITTI 米制长宽高与真实深度的 3D IoU**。官方脚本还需要同仓库的 `homography_rt.py`。为了避免将不同含义的三维指标混在一起，这里不复制官方源码、不声称能直接运行其原始三维评价协议；请从官方仓库下载原文件作为对照。
