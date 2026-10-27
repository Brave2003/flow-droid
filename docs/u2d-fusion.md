# 二维 uncertainty 驱动的 DROID-W / Flow4D 融合

后续流程恢复见 [u2d-flow4d-restoration.md](u2d-flow4d-restoration.md)：当前分支已将下述首版“两帧简化优化”改为 Flow4D 多关键帧窗口、历史采样、阶段化渲染损失和密化／剪枝。本文的 20 次迭代及首版结果保留为历史记录，不代表最新默认配置（1050 初始化、50 mapping）。

2026-10-27；执行基底 flow-droid/viz @106be09。用户批准直接执行。

保留原 DROID-W 定位、二维 U、静态 mapper 和所有现有查看器；本轮不改可视化、不引入 YOLO、不合并旧 core mapper。原 U>0.7 的过滤继续仅作用于静态地图；过滤前的原始实测 RGB-D 交给独立动态集合。U 仅给出候选；前后向 RAFT、实测深度和可见性检验决定能否更新。动态高斯不使用静态的 U 权重、opacity reset、剪枝。通过固定静态的联合渲染及跨帧对应优化逐节点位移；保留静态/动态/联合渲染选择。

实施步骤（逐项 RED→GREEN）：

1. 纯 tensor 观测分流、双向对应、无效/遮挡拒绝；静态低 U 与动态候选不重叠，输入不修改。
2. 动态高斯、时间状态、出生/历史有效性、优化器扩容与物理参数渲染适配；GPU 验证梯度隔离。
3. 原 mapper 插入 hook：原始 depth 另存；**先用独立对应传播动态位置和所有权，再静态补点／优化，最后动态优化**；一套 RAFT；独立 checkpoint/数值日志；历史相机修订。初始化同样先 prepare，不能等所有静态点出生后才处理动态。
4. 完整现有单测、实际 RAFT、GPU 已知运动、短序列端到端和失败退出验证；记录未通过/未验证内容，不能把原型称为全面验收。

Ruling：用户已授权在当前基底实施，使用本地 feature/u2d-flow4d 分支原位开发，不额外创建未获偏好的 worktree；保留既有未跟踪文档及子模块 shim。风险是本目录同时可见新实现，依赖 Git diff 隔离，不能清理用户文件。

Ruling：10 月 21 日 YOLO/大规模所有权协调计划由本次精简范围替代；优先恢复真正动态监督，不建设新的可视化/三维概率/通用调度框架。动态采用逐节点 offset 与可选 Fourier 时间外观，位置基准不自由改写，减少几何与 offset 互相解释。

所有结果保存实际配置、源版本、节点、原/动态点数、原 U 候选比例、有效对应、损失分项、出生原因、墙钟/显存。原始深度无效时 skip 并保留历史，禁止补出假表面；缺少 RAFT 权重预检失败，不自动切换算法。

## 使用

激活既有 flow-droid 环境，在 DROID-W 目录执行：

```bash
python -m unittest discover -s tests -v
python run.py --config configs/flow_droid/u2d_fusion.yaml \
  --seed 43 --max-frames 100 --output ./Outputs/u2d_new_run
```

`pretrained/raft-things.pth` 是外部权重，预检要求存在，SHA 保存到 checkpoint，不提交权重、不自动下载。本机从用户已有 efficient 工程复制了该权重，运行不依赖那个工程的绝对路径。RAFT 网络源码来自只读 Flow4DGS-SLAM，来源/许可限制见 `thirdparty/flow4d_raft/SOURCE.md`。关闭 `mapping.u2d.enable` 即走原静态路径，不创建 RAFT。`u2d_control.yaml` 为该对照；`u2d_smoke.yaml` 的 2 次迭代仅用于烟测，不能作为质量预算。

`Mapper.render_reconstruction(video_idx, mode='static'|'dynamic'|'joint')` 提供三种后端渲染，不新增查看器。dynamic 未启用时显式请求 dynamic 会报错，不拿静态图冒充；joint 在同一次 alpha compositing 中保留静态遮挡，动态阶段不给静态/相机/曝光梯度。

产物位于 `<output>/<scene>/u2d/`：`dynamic.jsonl`、`dynamic_gaussians.pt`。原 `final_gs.ply` 仍仅是原静态集合；完整动态状态、静态物理参数快照、相机和时间轴在新 checkpoint，不能把静态 PLY 当联合重建结果。`DynamicCloud.from_checkpoint(payload, device)` 支持模型/Adam 恢复，不宣称恢复整个 DROID 前端。原始最终图像/轨迹填充是原脚本尾部行为，本轮未改可视化。

## 实施与审查记录

- 步骤 1–4 的首版接入已实现；45 项现有及新增测试通过（原 15 项保留）。真实 RAFT 权重、CUDA renderer、双向流、迁移式时间状态修订、checkpoint 下一步一致性均有测试；这不是三 seed 重建质量验收。
- 独立 reviewer 发现并经 RED→GREEN 修复：静态插点前所有权过期；被遮挡高斯接收 flow 梯度；所有权 footprint 跨深度边缘；非出生相机修订后该节点状态未修正。另修复 RAFT 初始化消耗静态 RNG、旧输出覆盖保护、非法渲染模式以及 flow 单位/外观梯度边界。
- Ruling：后端保留 raw flow 像素单位用于对应，**损失使用 Flow4D 的 `2*flow/[W,H]`**（默认 weight=3），不把像素残差套用归一化 flow 的权重；flow 阶段 detach opacity/scale/rotation，避免改外观逃避运动监督。早期像素损失运行仅留故障／开发记录，不作最终结果。
- Ruling：位移以每时刻的实测对应为依据。相机修订修正该节点支持的观测；出生参考位置改变时补偿其他 offset，避免共同 gauge 修订被重复应用。原始深度不改、不把相机修订记成物体运动。每节点 support 及稳定动态 ID 保存；不声称无歧义跨长遮挡重识别。

## 2026-10-27 实测（单 seed、100 输入帧）

最终单位修正版：`Outputs/u2d_normalized_20261027/bonn_balloon`，20 iterations/node、RAFT 12 iterations/direction、原静态预算。对应 control：`Outputs/u2d_control_20261027/bonn_balloon`，动态关闭；输入/前端设置一致。所有原始输出保留。

- 13 个 bootstrap/后续关键帧节点；26,000 动态点；140,312 静态点；71,940 有效三维对应；839,131 双向 flow 监督像素累计（不是唯一像素数）。bootstrap 的历史源帧不是当时已经在线成功定位的声称。
- 相对 control，video poses maxabs=2.078e-5，U maxabs=5.663e-6，关键帧时间戳完全一致。原 `src/{tracker,frontend,factor_graph,depth_video,motion_filter}.py` 未修改；没有用此结果代替完整 ATE/RPE/三 seed 验收。
- 动态 prepare+优化累计 28.97 s；完整命令 `/usr/bin/time` 为 155.21 s（含加载、原静态优化、原评估/图像输出/轨迹填充，不能称在线 FPS）。mapper process 的 torch peak allocated 381.79 MiB **不包含完整前端共享 CUDA 内存及全部 C++ 分配**，不是系统总显存。
- 同一 H1 checkpoint 的 13 个训练视角诊断：static-only PSNR=16.780 dB，joint=18.532 dB；alpha-normalized depth L1 分别 0.6661 m 和 0.8088 m。没有独立静动态 GT 分区、未作新视角或表面 GT 评价；这不是独立 S/H1 消融。

**结论：融合路径、动态监督、前端隔离已跑通；RGB 有恢复，但深度并未非劣，重建精度验收未通过。** 不应仅因 PSNR 上升宣布方法成功。检查还发现原 DROID estimated depth 与传感器 depth 存在明显差异（例如首/末帧可靠静态区 depth L1 约 1.09/0.70 m），它们不能未经验证就认为完全同一几何。后续需固定轨迹分析深度来源一致性、静态错误表面对动态的遮挡、出生覆盖、三维约束强度及历史遗忘，不通过偷偷更改前端或用 GT 输入修饰结果。

## 边界和未验证

- 高 U 是候选而非动态真值，反射/纹理失败可进入可运动集合但不被宣称真实运动；未做语义/三维概率确认。
- 只在原保留关键帧建立动态节点，节点间保持过去状态；非关键帧高速运动未验收，默认硬上限 512 节点、50,000 动态点；预算饱和写日志。
- 不按静态规则剪除动态，停止／缺测保持位置；长期遮挡后的重新关联、静态旧点到动态的完整原子 ID 迁移尚未实现，不能承诺零重复点或完美遮挡恢复。
- 从实测深度出生的动态点和来自 DROID 深度的静态点可能有几何冲突；尚未引入新的深度标定/替换机制。全高 U 且原静态 mapper 无法初始化的场景不保证可用，不伪造静态可观测性。
- 原项目依赖仍有 TypedStorage、meshgrid、CuDNN workaround 和退出 semaphore 警告；control 也有，不属于新增算法通过的证据。
- 没有完整序列/三 seed、新视角、独立 3D GT、长序列显存或效率收益结论；保持 opt-in，不替换原默认。
