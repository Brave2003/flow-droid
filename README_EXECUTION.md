# 统一运行入口

后续代码基于昨天实际运行的源码，开发分支为
`work/suite-baseline-20261030`。原始源码快照为 `7f7572f`，其来源、
补丁和各序列 checkpoint 版本见
[源码核查记录](docs/experiments/execution-baseline-20261030.md)。

当前工作树：

```text
/home/zhaoyong/code/Flow-Droid/DROID-W/C:workspacefilestmpflow-droid-fused-reliability-20261029
```

## 一次运行完成在线与最终精修

使用专用 `flow-droid` 环境，在上述工作树运行：

```bash
python run.py \
  --config configs/flow_droid/suite_full/bonn_synchronous2.yaml \
  --seed 43 \
  --output ./Outputs/unified_run
```

当前允许 GPU 2、3 各最多两个实验任务。运行时通过
`CUDA_VISIBLE_DEVICES` 指定允许使用的物理卡，配置中的 `cuda:0`
指该进程可见的第一张卡。数据和权重沿用本机 `datasets`、`pretrained`
链接，不随 Git 分支复制。

同一个 `run.py`、mapper、backend 和 Gaussian Adam 依次执行：

1. 在线跟踪和建图，处理完末批关键帧及已支持的 additional observations。
2. 保存 `flow4d/before_refine.pt` 和在线阶段指标。
3. 在 `SLAM.terminate()` 中自动调用一次 `final_refine()`。
4. 保存 `flow4d/flow4d_map.pt`、精修后指标和
   `flow4d/final_refine_manifest.json`。
5. 完成原有的全帧 source 轨迹填充与结果报告，再退出程序。

这条流程全部使用当前分支的实现。精修直接延续在线模型、所有节点
offsets 和 Adam 状态；不需要另开精修进程。只有完整保存、评估和
manifest 发布成功后，最终精修阶段才标为完成。失败会传播到主进程；
同一个失败实例不会静默返回成功或重新训练一遍。

## 配置只保留一个 Flow4D 精修预算

14 个序列的简短入口均继承同名 `suite_full/resolved/*.yaml`，两种路径
加载同一份配置。`bonn_balloon.yaml` 使用共同 base。标准阶段设置为：

```yaml
mapping:
  flow4d:
    init_iterations: 1050
    iterations: 50
    isotropic_weight: 1.0
    observation_stride: 2
    refine_iterations: 4500
    refine_isotropic_weight: 0.0
    refine_view_limit: 0
    refine_exposure: false
    temporal_model: fourier
    fourier_profile: faithful
    fourier_order: 4
    fourier_opacity_bias: 2.0
    prebirth_pose_iterations: 0
```

`mapping.flow4d.refine_iterations` 是该 backend 唯一的最终精修预算；
设为 `0` 即跳过。`fast_mode` 不会把它覆盖为 3000。
`mapping.final_refine_iters` 属于原始 mapper，不控制 Flow4D。
最终阶段默认使用本次 `setup_seed`，也可用 `refine_seed` 显式指定。

精修只在阶段边界切换各向同性权重并重置全局随机种子，不重建 Adam。
`refine_view_limit: 0` 表示每步从全部已入图节点随机抽最多 10 个，
包括非关键帧节点；下一步重新从完整池抽取。相机和 Gaussian 拓扑
保持固定，优化 Gaussian 参数和动态 offsets。深度损失继续使用
accumulated depth。GMM 是昨天的历史时间模型；当前默认移植
efficient-4DGS-SLAM 的 Fourier opacity + rotation，K=4。

`prebirth_pose_iterations: 15` 启用实验性的插点前相机校正。每个新节点
先使用当时已有静态地图拟合当前 RGB-D，再插点并进行原有建图。
默认设为 0，待完整对照测量后再决定是否启用。原始 source 位姿和完整
DROID 轨迹保持独立，active 位姿仅用于建图，不回传前端。

全局 BA、回环和 map-to-tracker feedback 保持关闭；原有 local BA、
uncertainty、affine 和 DINO 策略继续使用。最终精修不会改写 DROID
前端的完整轨迹。

## 指标与历史工具

backend 的 before/after 指标覆盖已保存的训练节点。需要全输入帧指标时，
使用同一分支的 evaluator，读取本次最终图和本次 source 轨迹：

```bash
python scripts/evaluate_full_sequence.py \
  --checkpoint Outputs/unified_run/bonn_synchronous2/flow4d/flow4d_map.pt \
  --source-run Outputs/unified_run/bonn_synchronous2 \
  --output Outputs/unified_run/bonn_synchronous2/evaluation_full \
  --device cuda:0 --pose-source source
```

四个旧 queue/generator/watcher CLI 已停用，避免额外精修或重写标准配置。
其原函数保留用于历史记录核查。`refine_flow4d.py` 仅保留为显式固定图
消融工具。旧 paper 辅助脚本的 `/tmp` 依赖不参与正常运行入口。

CPU 验证及尚未执行的 CUDA 检查见
[集成验证记录](docs/experiments/automatic-final-refine-20261031.md)。
此次整理不代表定位精度已有提升，也不代表 Fig. 1 的动态高斯残影已修复。

## 当前四组对照

```bash
python -B scripts/run_temporal_pose_matrix.py \
  --output-root Outputs/temporal_pose_matrix_20261031_r2 --run
```

不加 `--run` 仅打印计划。控制器先执行两个 160 帧短验，验证原生
相机梯度、实际位姿更新、Fourier 渲染梯度和自动精修，再执行
Sync2 全序列 GMM/Fourier × pose 0/15 四组及全帧评估。
源码、配置、权重来源、随机种子、每组命令、耗时和显存见输出记录。
具体约束和未解决问题见
[本次实验记录](docs/experiments/temporal-pose-20261031.md)。
