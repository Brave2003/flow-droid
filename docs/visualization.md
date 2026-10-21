# Native DROID-W mapper visualization

本文件描述新分支 `flow-droid/viz` 的可视化层。该分支从上游
`c3414af` 建立；`flow-droid/core` 的旧实现完整保留，不在本分支使用。
本层只读原始 `src/mapper.py` 的渲染、GaussianModel、估计位姿和数据集
真值，不改变定位、DROID uncertainty、原静态 mapper 的优化或调度。

## 目录

```text
src/flow_droid/visualization/
  contracts.py        # KeyframeSnapshot / GaussianSnapshot，NumPy-only
  alignment.py        # 仅用于显示的 GT 一阶刚体对齐
  scene_logger.py     # JSONL + Rerun，progressive/final 两阶段
  blueprint.py        # 2D 输入/渲染、误差、3D 高斯、轨迹、指标
scripts/view_recording.py
configs/flow_droid/visualization.yaml
tests/test_visualization_contracts.py
tests/test_scene_logger.py
tests/test_view_recording.py
```

原 mapper 只在 `_map_frame`、`initialize_mapper` 和 `final_refine` 末尾调用
只读快照函数；`hybrid.enable`/旧 `Tracker.dynamic_mapper` 都不参与。

## 运行

```bash
python run.py \
  --config configs/flow_droid/visualization.yaml \
  --max-frames 120 \
  --output Outputs/flow_droid_viz
```

`configs/flow_droid/visualization.yaml` 以 `bonn_balloon` 为场景，开启原
`mapping.enable`，关闭 loop/online global BA/final global BA；只额外开启
`visualization.enable`。`visualization.final_refine: true` 会让原 mapper 在
定位评估之后运行一次原生 RGB-D refinement，用于 final 预览；它不参与定位
指标，也不改变定位结果。

输出：

```text
Outputs/flow_droid_viz/bonn_balloon/visualization/
  scene.rrd                 # Rerun 回放
  keyframes.jsonl           # 每个 progressive/final 快照一行
  visualization_manifest.json
  contact_gt_render.png     # 可选，自动/手动生成的总览
```

## Rerun 实体

时间轴：`frame_id`（输入帧序号）、`sensor_time`（数据集时间）、
`keyframe_id`（mapper 关键帧序号）、`phase`（0=progressive，1=final）。

| 实体 | 内容 |
|---|---|
| `view/input_rgb` | 数据集输入 RGB（GT 视图） |
| `view/render_rgb` | 原 mapper 渲染 RGB，已应用原 loss 使用的 exposure |
| `view/input_depth` | 数据集实测深度 |
| `view/render_depth` | 渲染深度（accumulated depth / opacity） |
| `view/render_opacity` | 渲染 opacity 灰度图 |
| `error/rgb`、`error/depth` | 绝对误差，TensorView + turbo colormap |
| `uncertainty/droid` | 原始 DROID U，TensorView + turbo colormap |
| `world/gaussians` | 当前 GaussianModel 的 `Ellipsoids3D`（均值、尺度、四元数、RGBA） |
| `world/camera` | 当前估计相机 c2w transform |
| `world/camera/frustum` | 当前相机视锥线 |
| `world/trajectory/estimated` | 累积估计相机轨迹，绿色 |
| `world/trajectory/gt` | 累积真值轨迹，蓝色；用首对匹配位姿做显示对齐 |
| `metrics/psnr_db`、`depth_l1_m`、`gaussian_count`、`valid_depth_ratio` | 逐关键帧指标 |
| `final/...` | final refinement 后的同名输入/渲染/高斯/相机/轨迹/指标 |

Gaussian 可视化会按 `visualization.min_opacity` 过滤，按
`visualization.max_gaussians` 等步长抽样；颜色使用 SH DC 近似。它是
时空重建的 3D 预览，不是第二个可微渲染器。

## 回放

```bash
python scripts/view_recording.py \
  Outputs/flow_droid_viz/bonn_balloon/visualization/scene.rrd \
  --http-port 19090 --grpc-port 19877 --ws-port 19876
```

从笔记本转发 **HTTP 和 viewer WebSocket 两个端口**：

```bash
ssh -N -L 19090:localhost:19090 -L 19876:localhost:19876 user@host
# open http://localhost:19090/?url=ws://localhost:19876
```

只转发 HTTP 会停留在 Rerun 欢迎页，因为浏览器 viewer 需要
`--ws-server-port`。

## 已验证

- 120 帧 Bonn balloon：16 个 progressive + 16 个 final 快照，32 条
  `keyframes.jsonl`，`scene.rrd` 约 135 MB。
- RRD 中 `view/input_rgb`、`view/render_rgb`、`view/*_depth`、
  `error/*`、`uncertainty/droid`、`world/gaussians`、
  `world/trajectory/estimated`、`world/trajectory/gt`、
  `final/world/gaussians`、`final/world/trajectory/*` 均存在。
- `tests`: 15 项 CPU/真实 SDK 测试通过；`scene.rrd` 可由 Rerun CLI
  `rrd print/compact` 读取。
- final 预览的 PSNR 约 15–19 dB（训练视角，原静态 mapper 对运动人物会
  产生 ghosting；这不是重建质量验收）。

## 限制

- 本分支不是动态高斯重建；运动人物由原静态 mapper 拟合，final 预览会
  出现拖影。动态集合、YOLO/RAFT 和 hybrid 后端属于 `docs/README.md` 的
  T0–T10 路线，尚未在本分支实现。
- GT 轨迹线只做显示用的一阶刚体对齐，不是 ATE/RPE 评估；指标文件中的
  `psnr_db`/`depth_l1_m` 也只用于观察，未冻结为验收阈值。
- 没有独立 3D 表面 GT，没有 novel-view 指标。
- 浏览器逐帧拖动需要人工确认；自动化已验证 HTTP 200、WebSocket 首帧、
  RRD 实体和文件完整性。

## 上游兼容补丁

本分支仅应用了运行所需的两个兼容补丁，均不改变算法：

- `src/utils/eval_traj.py`：evo 1.11 的 `align_trajectory(...,
  return_parameters=True)` 包装；
- `src/utils/Printer.py`：把非字符串消息转成 `str`，避免错误处理掩盖原始
  异常。
