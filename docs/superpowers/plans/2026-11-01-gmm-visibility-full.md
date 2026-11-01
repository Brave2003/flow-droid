# GMM 时间不透明度与双向光流完整验证

用户已授权快速开发及完整实验；GPU 1/2/3可用，每卡最多两个任务。GPU 0不使用。

## 保护基准

P0为 screen_pruning_archive_20261031/candidate/flow4d/flow4d_map.pt，SHA256 7687c50f833f8b26b39fd23d81f8d09f314002961dfe2023ceae9a2034299f25。33519 Gaussian，动态8051，静态25468。全358帧有效区域35.658701 dB，非训练162帧34.823992 dB。该P0是固定最终前端轨迹的归档重建，不是从头在线运行。不得覆盖P0、主工作区或论文现有图片。

## 历史证据和新实验区别

19d6b6d已有独立opacity GMM中心/宽度；5270319配对fragment负监督已完成4500步、全358评价和视频。control 35.695832/34.848821，fragment 35.693449/34.846657 dB。人物重影仍在，973跨时间确认行在目标时刻覆盖不足；973行全部透明仍有残留。全椭球全局far-z界不是新增覆盖。不得将这些历史实验称为尚未全量测试，也不得声称重影已修复。

## A：只优化不透明度

从P0最终地图开始，每臂追加完整4500步；保留全部Gaussian。只优化动态GMM logits、amplitude、复制的opacity means/scales；相机、静态参数、base opacity、位置、运动、空间尺度、旋转及原共享basis冻结，使用新的optimizer。

新负监督候选为真实RGB-D可靠背景处的逐像素条件射线几何与原全场联合可见贡献。处理整个投影椭圆，保留静态遮挡；出画/遮挡/深度无效保持未知。至少两独立训练视角确认；同时保留全部196训练视角RGB-D保护。只用训练视角生成证据，novel和非训练图像不参与优化。

首先量化新旧证据覆盖；不能假定新方案有效。独立basis初始化的opacity/rotation与P0一致，保存加载完整；优化后用理解新basis的同源renderer评价。候选为匹配lambda0控制与至少两个非零权重，权重按真实loss量级记录。保存冻结张量hash和8051/33519计数。

## B：从头在线双向光流

三臂：baseline(false,false)、oneway(true,false)、bidirectional(true,true)。同一代码58c92467f62c0e24f52b404aa0df2169d17b8450，seed43；358完整输入帧，在线结束自动4500步final_refine；GMM、screen pruning false、pose0/prebirth0/feedbackfalse；DROID local BA保留，loop/global BA关闭。

光流使用已缓存RAFT双向匹配与深度/当前可用相机位姿。运动残差大增强动态；沿实际flow匹配连续3次可靠刚性证据、且没有已有运动保护时才纠正高U。未知中断连续记录；证据不反向修改tracker，旧Gaussian不重分类。不声称从未运动过的静止人物可被可靠识别。

三条full online分别占物理GPU1/2/3；每卡剩余显存满足时可再放一个opacity-only任务。源码和native封存，原a77 rasterizer，专用flow-droid conda；不跨分支导入。执行和后处理由持久supervisor保存真实rc、日志和source/native origin。

## 全量验收

所有候选均评价全358，而不是196训练帧或3张截图。有效区域/full RGB PSNR、SSIM、全帧LPIPS、raw/normalized expected depth、opacity覆盖均保留。P0修复固定同一轨迹；fresh online同时报告自身轨迹与共同P0相机轨迹，独立统计相机精度。NT采用真实训练帧并集的补集，不能把可能参与新训练的帧称为unseen。

全358帧source及相同novel/far视角渲染和原时间戳视频；150/210/280仅作为可视化检查点，不替代全量。novel无GT，必须目视检查右侧残影、人物完整性和静态背景，source PSNR提升不能证明novel修复。保留运行时长、峰值显存、seed、配置、代码和地图hash、日志、轨迹和指标。未真实完成不标完成；失败臂保留证据并修复重跑。

算法实现最终合并为一份完整默认兼容的代码；各控制实验保持独立开关，自动final_refine不依赖手工跨分支操作。

## 执行证据位置

- 统一状态：/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/visibility_gmm_full_20261101/live_status.json
- 历史形变筛查：/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/visibility_gmm_full_20261101/deformation_screening.md
- 三臂fresh online：/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/flow_bidirectional_20261101
- 新opacity-only：/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/opacity_tail_20261101

当前异步建图有延迟，birth事件按available_frame记录已可用信息，不能把node frame_id称为零延迟因果时间。旧高斯状态不做重分类。
