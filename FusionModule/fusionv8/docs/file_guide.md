# fusionv8 文件功能说明

本文是原文件级说明，代码路径均相对包根目录。当前使用入口见 [首页](../README.md)；原打包验证记录见 [历史记录](../verification/original_package/PACKAGE_VERIFICATION.json)。

整理日期：2026-12-01。依据本目录实际文件、脚本实现、冻结配置和已有验证记录编写。本说明只增加文档，不修改模型、权重、训练配置或原审计记录。

## 1. 这个文件夹是什么

这是 FGRFv8 的 **A/B 两种策略、各 40000 次成功更新**的可迁移训练与推理包，对应 `v8_retrain_40000_20261108_cityquasi`。模型融合已有 RAW、2DNR、3DNR 及邻帧证据，输出融合 RAW；2DNR、3DNR 本身由数据中的既有算子提供，本包不代替这些算子生成两种输入。

先按用途找入口：

| 目的 | 优先查看 |
| --- | --- |
| 想直接运行 | `README.md`、`fusionv8.py` |
| 想使用 A / B 已训练权重 | `weights/A/final.pt`、`weights/B/final.pt` |
| 想看模型结构与推理 | `engine/model.py`、`engine/inference.py`、`examples/infer_api.py` |
| 想看训练阶段、损失和数据 | `frozen/config.json`、`engine/train_v8.py`、`engine/training_lib.py`、数据与损失模块 |
| 想核对训练是否完成 | `frozen/reports/FINAL_TRAINING_AUDIT.json`、`frozen/runs/A/`、`frozen/runs/B/` |
| 想知道打包后实际验证了什么 | `PACKAGE_VERIFICATION.json`、`verification/` |
| 想了解近期使用的传统 ISP | 另一个目录 `F:projectsession_2ISP_traditional`；本包没有集成那次额外渲染任务 |

目录关系：

```text
fusionv8/
├── fusionv8.py                 统一 CLI
├── README.md                   原使用说明
├── FILE_GUIDE_zh.md             本文件：逐文件功能说明
├── requirements*.txt           环境安装要求
├── *.json / *.sha256            来源、完整性和验证记录
├── engine/                     可迁移运行的模型/数据/训练/推理代码
├── tools/                      CLI 辅助工具
├── examples/                   低层 API 示例
├── weights/
│   ├── A/final.pt              A 正式终点权重
│   └── B/final.pt              B 正式终点权重
├── frozen/                     原服务器源码、配置、权重和审计归档
│   ├── reports/                当前正式训练审计
│   ├── evidence/               更早实验的继承证据
│   └── runs/{A,B}/             原训练完成与验证记录
└── verification/               脚本包整理迁移时的验证证据
```

`engine/` 与 `frozen/` 不是需要同时启动的两套模型。`engine/` 用于可迁移运行；`frozen/` 保留原服务器记录。多数计算模块字节相同；`h5_scene.py`、`train_v8.py`、`pipeline.py`、`precheck_v8.py` 的迁移改动见 `PORTABILITY_CHANGES.json`。文件名带 v11/v13/v14 是模块演进名称，当前 v8 正式链路确实使用其中部分模块。

## 2. 顶层文件

| 文件 | 作用 |
| --- | --- |
| [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) | 运行包完整性清单：将包内已登记路径映射到 SHA-256；fusionv8.py verify 逐项校验这些文件。新增本文不需要改写原清单。 |
| [PACKAGE_VERIFICATION.json](PACKAGE_VERIFICATION.json) | 打包时的验证总结及未验证范围，例如严格加载 A/B、四传感器前向一致性、CPU 单帧 MP4 检查；并明确未重新训练 40000 步。 |
| [PORTABILITY_CHANGES.json](PORTABILITY_CHANGES.json) | 可迁移改动说明：列出路径允许范围、锁、Windows 保存兼容、迁移预检等改动，以及保持不变的计算模块哈希。 |
| [README.md](README.md) | 原有快速使用说明：环境、数据路径、固定划分、A/B 课程、训练/续训、TEST MP4 导出和复现边界。 |
| [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) | 服务器原始来源清单：记录原实验根和归档源文件的大小、SHA，帮助核对 frozen/ 的来源。 |
| [environment_recorded.json](environment_recorded.json) | 原正式训练环境记录：Python、PyTorch、CUDA、cuDNN 和图像/数据依赖的实际版本。它是记录，不会自动安装环境。 |
| [fusionv8.py](fusionv8.py) | 推荐统一命令入口，分发 verify、doctor、prepare、precheck、train、audit、infer；仅导入模块不会自动启动训练。 |
| [fusionv8.zip.sha256](fusionv8.zip.sha256) | 原 fusionv8.zip 的 SHA-256 记录。当前文件夹没有 fusionv8.zip 本体；这个文件也不是新增本文后的重新打包校验值。 |
| [requirements-torch-cu128.txt](requirements-torch-cu128.txt) | CUDA 12.8 对应的 PyTorch 安装源与 torch==2.11.0 版本要求；驱动兼容性需由实际环境满足。 |
| [requirements.txt](requirements.txt) | 常规运行依赖版本：NumPy、OpenCV、h5py、imageio-ffmpeg。 |

## 3. engine/：逐个解释模型与训练代码

这些文件由 CLI 或其它模块导入。除明确入口外，不宜把每个文件都直接执行一遍。

| 文件 | 作用 |
| --- | --- |
| [engine/model.py](engine/model.py) | 模型总装：定义 FGRFv8，将帧间匹配、运动/静止判定、多尺度融合、细节重建和带符号 RAW 证据校正连接起来；前向返回 output、static_mask、motion_mask 等。 |
| [engine/correspondence.py](engine/correspondence.py) | 帧间对应模块：SoftCorrespondence 进行由粗到细的局部软匹配；warp/resize_flow 完成坐标变换；correspondence_loss 用于匹配器训练。没有加载外部预训练光流网络。 |
| [engine/motion.py](engine/motion.py) | 运动风险与可靠静止区域判定：reliable_static_mask 使用近邻帧差异、位移、置信度和歧义等条件生成掩码，控制时间信息在哪些位置可用。 |
| [engine/multiscale.py](engine/multiscale.py) | 重建骨干与多尺度频带处理：包含 Reconstruction、DetailReconstruction、卷积/残差块及频带分解，负责当前帧特征、融合增量与细节残差。 |
| [engine/temporal_v8.py](engine/temporal_v8.py) | 带符号时间证据校正：temporal_statistics 统计时间 RAW 均值、方差和有效支持；SignedEvidenceCorrection 使用噪声相关性、传感器信息和静止支持生成校正。 |
| [engine/inference.py](engine/inference.py) | 模型推理接口：EvidenceLoader 在普通时间窗口上补齐 signed RAW、ADC 有效性、noise_rho 和 sensor_id；infer_packed 优先全帧推理，遇到 CUDA OOM 后按原策略分块并重叠融合。输出为 packed RAW，不是 RGB。 |
| [engine/data.py](engine/data.py) | 真实数据读取基础：定义 Scene、RawCalibration、WindowDataset；discover 检查场景/帧号/RAW 大小和位对齐；read_packed 按各角色标定归一化，将 Bayer 转成四平面；unpack 还原马赛克。文件头中的 v4 是历史注释，当前 v8 仍调用这些基础函数。 |
| [engine/calibration.json](engine/calibration.json) | 真实数据标定表：记录原始 RAW、2DNR、3DNR 的位移、各传感器黑电平、白电平及场景映射。这里的标定主要是 RAW 数值域标定，不是完整白平衡/色彩矩阵标定。 |
| [engine/calibration_profile.py](engine/calibration_profile.py) | checkpoint 与标定表绑定：计算/记录标定身份，并检查加载权重时的标定版本与哈希，避免把不匹配的归一化配置用于模型。 |
| [engine/raw_target_v8.py](engine/raw_target_v8.py) | 训练目标专用 RAW 读取：保留减黑后的负值，并单独标识物理 ADC 边界有效性；separated_target 构建分离目标。不能把这里的 signed target 读取与输入裁剪归一化混为一谈。 |
| [engine/texture_data.py](engine/texture_data.py) | 训练数据组装与仿真数据集：包含 SynthScene、SynthDataset、build_data；按配置和划分构建真实/仿真数据。仿真 clean 只作为训练目标，不进入模型输入。 |
| [engine/h5_scene.py](engine/h5_scene.py) | HDF5 数据适配：H5Frame、H5Clean、H5Scene 提供按帧/裁剪访问；保持原 uint16 像素与角色标定；迁移版允许通过 CLI 环境指定 HDF5 根目录。 |
| [engine/temporal_data_v8.py](engine/temporal_data_v8.py) | 真实训练的时间目标数据集：FutureTargetDataset、NoiseConditionedDataset 等将监督观测与七帧输入窗口分开，并附加噪声、传感器等条件。帧编号分离本身不能证明统计独立。 |
| [engine/temporal_consistency_v11.py](engine/temporal_consistency_v11.py) | 相邻真实训练样本配对及时间一致性目标：构造同坐标的相邻样本，结合静止/光度掩码约束输出波动；是训练模块，不是最终效果评测报告。 |
| [engine/disjoint_rawguide_v13.py](engine/disjoint_rawguide_v13.py) | 真实训练 guide 来源约束：DisjointRawGuideDataset 让 guide 帧索引避开两个中心样本的输入/目标并集，供正式真实数据训练 reader 调用。 |
| [engine/paired_synthetic_v11.py](engine/paired_synthetic_v11.py) | 仿真相邻 clean 目标配对：PairedSyntheticDataset 共用场景、中心、裁剪和翻转选择，构建成对样本，保持 clean 不进入推理输入。 |
| [engine/texture_losses.py](engine/texture_losses.py) | 基础损失：objective 组织匹配/融合/细节训练目标，包含频带、裁剪和掩码等辅助函数；A/B 共用目标实现。 |
| [engine/multiband_temporal_v14.py](engine/multiband_temporal_v14.py) | 低频和互补高频时间一致性：components 和 objective 对静止有效区域的相邻输出施加多频带约束，供 training_lib 的目标组合调用。 |
| [engine/training_lib.py](engine/training_lib.py) | 训练公共组件：构建数据集/模型、选择当前阶段更新的子模块、组合目标、AMP 优化与梯度检查、验证和 RNG 保护。文件中保留的历史 A_PHASES/B_PHASES 常量不能代替正式 40000 步配置；正式调度以 config.json 和 train_v8.py 为准。 |
| [engine/train_v8.py](engine/train_v8.py) | 单策略正式训练器：按配置执行 A 或 B 的 40000 次成功更新，管理阶段、优化器、AMP scaler、随机状态、数据游标、断点和 pause；--check 是工程更新/恢复检查，不能把其权重作为正式结果。 |
| [engine/pipeline.py](engine/pipeline.py) | A/B 串行总控：检查固定方案与预检结果，运行 fresh A40000 → fresh B40000 → 最终审计，处理已有进度与暂停状态。 |
| [engine/runtime_lock.py](engine/runtime_lock.py) | 跨平台互斥锁：供 pipeline 防止同一工作目录被多个总控同时运行；兼容 Windows 与 POSIX 的锁实现。 |
| [engine/precheck_v8.py](engine/precheck_v8.py) | 正式训练前预检：检查数据、划分、标定、初始化与工程行为；通过后生成工作目录的 PRODUCTION_PRECHECK 报告。预检不是模型效果实验。 |
| [engine/portable_precheck_data.py](engine/portable_precheck_data.py) | 迁移后数据预检：按新的数据根定位 HDF5 和 RAW，检查 SHA/结构/实际 reader；重新建立本次文件清单，避免把另一台机器历史 mtime 当作不可迁移的身份。 |
| [engine/split_audit.py](engine/split_audit.py) | 划分审计：检查场景键、源片段分组、传感器版本和源帧索引在 TRAIN/VAL/TEST 间的隔离；同时说明源视频层面独立性的边界。 |
| [engine/final_training_audit.py](engine/final_training_audit.py) | 训练完成审计：验证 A/B 两路确实达到规定更新数、使用同一新鲜初始化、身份/划分/精度符合约定，生成 FINAL_TRAINING_AUDIT.json。 |
| [engine/golden_capture.py](engine/golden_capture.py) | 计算一致性工程工具：在独立进程加载指定源代码、权重和 fixture，捕获 FP32/AMP 前向输出，与参考实现比较；需要工程参数和 GPU，不是日常推理入口。 |
| [engine/preview_isp.py](engine/preview_isp.py) | 包内原版显示链路：Loader 构造时间窗口；wb_gains 从场景元数据读白平衡，缺失时回退为 [1,1,1]；demosaic 使用双线性插值；isp 进行固定白平衡、scale、Reinhard 与 gamma 1/2.2；也提供 packed_to_mosaic 和编码辅助。它不是另行上传的 ISP_traditional。 |

## 4. tools/、examples/ 与 weights/

| 文件 | 作用 |
| --- | --- |
| [examples/infer_api.py](examples/infer_api.py) | 低层 Python API 示例：load_model 加载 A/B；fuse 调用 infer_packed，说明必需 packed RAW 数组和元数据。直接执行只打印提示，不会自动读取数据推理。 |
| [tools/common.py](tools/common.py) | CLI 公共工具：SHA/JSON 原子写入、包校验、跨平台锁和 remap_config 数据路径映射。 |
| [tools/doctor.py](tools/doctor.py) | 环境诊断：检查包完整性、依赖版本、CUDA、FFmpeg，并严格加载 A/B 两套 checkpoint，验证结构和张量有限值。 |
| [tools/portable_precheck_data.py](tools/portable_precheck_data.py) | 迁移数据检查的工具侧副本，与 engine 同名文件当前字节一致；负责 HDF5/真实 reader 清单与路径适配检查。 |
| [tools/prepare.py](tools/prepare.py) | 创建新的训练工作目录：复制 engine、冻结划分/标定/模型选择记录，映射真实数据和 HDF5 路径，写 package_paths.json 与运行身份；自身不训练。 |
| [tools/render.py](tools/render.py) | 统一 infer 的实际导出器：选取冻结 TEST 清单，加载 A/B 权重，按原分辨率生成五类 MP4，并在旁置报告目录记录 SHA、解码、帧率和帧数。调用包内 preview_isp，不会自动接入外部传统 ISP。 |
| [weights/A/final.pt](weights/A/final.pt) | A 策略正式 40000 步终点 checkpoint：准静态 8000 + 运动仿真 8000 + 真实 24000；日常 A 推理默认加载此处。 |
| [weights/B/final.pt](weights/B/final.pt) | B 策略正式 40000 步终点 checkpoint：全程真实数据；日常 B 推理默认加载此处。 |

两套 `final.pt` 是固定 40000 步的终点 checkpoint，不是根据 TEST 表现挑选的 best.pt。它们除模型参数外还包含架构、策略、完成状态、步数及标定等元信息。加载时使用 checkpoint 中的模型配置，并严格匹配参数。

| 策略 | 训练数据和更新数 | 权重 SHA-256 |
| --- | --- | --- |
| A | CityAlley 准静态 8000 → 运动仿真 8000 → 真实 24000 | `f114eb8199b32dd583a0637034ed26658339104528ba8548a8257dfee19db94e` |
| B | 全部 40000 步使用真实训练数据 | `caa88b5fa98e65998ee22a415ace9724d448ed9ff4d72d316424363e16e9783d` |

两路从相同的新鲜初始化开始，B 不从 A 的训练结果初始化。CityAlley 是接受整体缓动的“准静态”，不能据此声称存在严格静止的仿真组。

## 5. frozen/：原版源码与正式实验记录

### 5.1 原版脚本

以下逐项列出。原版脚本中的绝对服务器路径、依赖和锁不等于本机已适配路径，迁移运行应经 `fusionv8.py` 创建工作区。

| 文件 | 作用 |
| --- | --- |
| [frozen/calibration_profile.py](frozen/calibration_profile.py) | 服务器原版冻结源码；功能对应 engine/calibration_profile.py。checkpoint 与标定表绑定：计算/记录标定身份，并检查加载权重时的标定版本与哈希，避免把不匹配的归一化配置用于模型。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/correspondence.py](frozen/correspondence.py) | 服务器原版冻结源码；功能对应 engine/correspondence.py。帧间对应模块：SoftCorrespondence 进行由粗到细的局部软匹配；warp/resize_flow 完成坐标变换；correspondence_loss 用于匹配器训练。没有加载外部预训练光流网络。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/data.py](frozen/data.py) | 服务器原版冻结源码；功能对应 engine/data.py。真实数据读取基础：定义 Scene、RawCalibration、WindowDataset；discover 检查场景/帧号/RAW 大小和位对齐；read_packed 按各角色标定归一化，将 Bayer 转成四平面；unpack 还原马赛克。文件头中的 v4 是历史注释，当前 v8 仍调用这些基础函数。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/disjoint_rawguide_v13.py](frozen/disjoint_rawguide_v13.py) | 服务器原版冻结源码；功能对应 engine/disjoint_rawguide_v13.py。真实训练 guide 来源约束：DisjointRawGuideDataset 让 guide 帧索引避开两个中心样本的输入/目标并集，供正式真实数据训练 reader 调用。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/final_training_audit.py](frozen/final_training_audit.py) | 服务器原版冻结源码；功能对应 engine/final_training_audit.py。训练完成审计：验证 A/B 两路确实达到规定更新数、使用同一新鲜初始化、身份/划分/精度符合约定，生成 FINAL_TRAINING_AUDIT.json。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/golden_capture.py](frozen/golden_capture.py) | 服务器原版冻结源码；功能对应 engine/golden_capture.py。计算一致性工程工具：在独立进程加载指定源代码、权重和 fixture，捕获 FP32/AMP 前向输出，与参考实现比较；需要工程参数和 GPU，不是日常推理入口。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/h5_scene.py](frozen/h5_scene.py) | 服务器原版冻结源码；功能对应 engine/h5_scene.py。HDF5 数据适配：H5Frame、H5Clean、H5Scene 提供按帧/裁剪访问；保持原 uint16 像素与角色标定；迁移版允许通过 CLI 环境指定 HDF5 根目录。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/inference.py](frozen/inference.py) | 服务器原版冻结源码；功能对应 engine/inference.py。模型推理接口：EvidenceLoader 在普通时间窗口上补齐 signed RAW、ADC 有效性、noise_rho 和 sensor_id；infer_packed 优先全帧推理，遇到 CUDA OOM 后按原策略分块并重叠融合。输出为 packed RAW，不是 RGB。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/model.py](frozen/model.py) | 服务器原版冻结源码；功能对应 engine/model.py。模型总装：定义 FGRFv8，将帧间匹配、运动/静止判定、多尺度融合、细节重建和带符号 RAW 证据校正连接起来；前向返回 output、static_mask、motion_mask 等。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/motion.py](frozen/motion.py) | 服务器原版冻结源码；功能对应 engine/motion.py。运动风险与可靠静止区域判定：reliable_static_mask 使用近邻帧差异、位移、置信度和歧义等条件生成掩码，控制时间信息在哪些位置可用。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/multiband_temporal_v14.py](frozen/multiband_temporal_v14.py) | 服务器原版冻结源码；功能对应 engine/multiband_temporal_v14.py。低频和互补高频时间一致性：components 和 objective 对静止有效区域的相邻输出施加多频带约束，供 training_lib 的目标组合调用。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/multiscale.py](frozen/multiscale.py) | 服务器原版冻结源码；功能对应 engine/multiscale.py。重建骨干与多尺度频带处理：包含 Reconstruction、DetailReconstruction、卷积/残差块及频带分解，负责当前帧特征、融合增量与细节残差。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/orchestrate_remote.py](frozen/orchestrate_remote.py) | 原服务器专用调度归档：冻结身份、调用预检和 A/B pipeline、最终更新正式结果指针。依赖原服务器路径及 POSIX fcntl，迁移使用统一 CLI，不直接用它启动本地任务。 |
| [frozen/paired_synthetic_v11.py](frozen/paired_synthetic_v11.py) | 服务器原版冻结源码；功能对应 engine/paired_synthetic_v11.py。仿真相邻 clean 目标配对：PairedSyntheticDataset 共用场景、中心、裁剪和翻转选择，构建成对样本，保持 clean 不进入推理输入。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/pipeline.py](frozen/pipeline.py) | 服务器原版冻结源码；功能对应 engine/pipeline.py。A/B 串行总控：检查固定方案与预检结果，运行 fresh A40000 → fresh B40000 → 最终审计，处理已有进度与暂停状态。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/precheck_v8.py](frozen/precheck_v8.py) | 服务器原版冻结源码；功能对应 engine/precheck_v8.py。正式训练前预检：检查数据、划分、标定、初始化与工程行为；通过后生成工作目录的 PRODUCTION_PRECHECK 报告。预检不是模型效果实验。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/preview_isp.py](frozen/preview_isp.py) | 服务器原版冻结源码；功能对应 engine/preview_isp.py。包内原版显示链路：Loader 构造时间窗口；wb_gains 从场景元数据读白平衡，缺失时回退为 [1,1,1]；demosaic 使用双线性插值；isp 进行固定白平衡、scale、Reinhard 与 gamma 1/2.2；也提供 packed_to_mosaic 和编码辅助。它不是另行上传的 ISP_traditional。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/raw_target_v8.py](frozen/raw_target_v8.py) | 服务器原版冻结源码；功能对应 engine/raw_target_v8.py。训练目标专用 RAW 读取：保留减黑后的负值，并单独标识物理 ADC 边界有效性；separated_target 构建分离目标。不能把这里的 signed target 读取与输入裁剪归一化混为一谈。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/split_audit.py](frozen/split_audit.py) | 服务器原版冻结源码；功能对应 engine/split_audit.py。划分审计：检查场景键、源片段分组、传感器版本和源帧索引在 TRAIN/VAL/TEST 间的隔离；同时说明源视频层面独立性的边界。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/temporal_consistency_v11.py](frozen/temporal_consistency_v11.py) | 服务器原版冻结源码；功能对应 engine/temporal_consistency_v11.py。相邻真实训练样本配对及时间一致性目标：构造同坐标的相邻样本，结合静止/光度掩码约束输出波动；是训练模块，不是最终效果评测报告。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/temporal_data_v8.py](frozen/temporal_data_v8.py) | 服务器原版冻结源码；功能对应 engine/temporal_data_v8.py。真实训练的时间目标数据集：FutureTargetDataset、NoiseConditionedDataset 等将监督观测与七帧输入窗口分开，并附加噪声、传感器等条件。帧编号分离本身不能证明统计独立。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/temporal_v8.py](frozen/temporal_v8.py) | 服务器原版冻结源码；功能对应 engine/temporal_v8.py。带符号时间证据校正：temporal_statistics 统计时间 RAW 均值、方差和有效支持；SignedEvidenceCorrection 使用噪声相关性、传感器信息和静止支持生成校正。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/texture_data.py](frozen/texture_data.py) | 服务器原版冻结源码；功能对应 engine/texture_data.py。训练数据组装与仿真数据集：包含 SynthScene、SynthDataset、build_data；按配置和划分构建真实/仿真数据。仿真 clean 只作为训练目标，不进入模型输入。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/texture_losses.py](frozen/texture_losses.py) | 服务器原版冻结源码；功能对应 engine/texture_losses.py。基础损失：objective 组织匹配/融合/细节训练目标，包含频带、裁剪和掩码等辅助函数；A/B 共用目标实现。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/train_v8.py](frozen/train_v8.py) | 服务器原版冻结源码；功能对应 engine/train_v8.py。单策略正式训练器：按配置执行 A 或 B 的 40000 次成功更新，管理阶段、优化器、AMP scaler、随机状态、数据游标、断点和 pause；--check 是工程更新/恢复检查，不能把其权重作为正式结果。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/training_lib.py](frozen/training_lib.py) | 服务器原版冻结源码；功能对应 engine/training_lib.py。训练公共组件：构建数据集/模型、选择当前阶段更新的子模块、组合目标、AMP 优化与梯度检查、验证和 RNG 保护。文件中保留的历史 A_PHASES/B_PHASES 常量不能代替正式 40000 步配置；正式调度以 config.json 和 train_v8.py 为准。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |

### 5.2 配置、数据计划与授权归档

| 文件 | 作用 |
| --- | --- |
| [frozen/DEPLOYMENT_MANIFEST.json](frozen/DEPLOYMENT_MANIFEST.json) | 原服务器部署文件清单和哈希，记录部署时哪些模型/损失/数据模块维持不变。 |
| [frozen/EXPECTED_PACKAGES.json](frozen/EXPECTED_PACKAGES.json) | 正式预期 204 个 HDF5 包的大小与 SHA 基准，供数据完整性检查使用，不含 HDF5 数据本体。 |
| [frozen/MODEL_SELECTION.json](frozen/MODEL_SELECTION.json) | 既定 v8 版本选择、40000 步重训授权范围和科学限制记录；不是自动搜索或调参程序。 |
| [frozen/NEW_DATASET_PLAN.json](frozen/NEW_DATASET_PLAN.json) | 40000 步重训的数据分组、准静态定义、划分数量及 20%/20%/60% 课程计划。 |
| [frozen/NEW_SENSOR_CONTENT_REPORT.json](frozen/NEW_SENSOR_CONTENT_REPORT.json) | 新增传感器仿真内容核查记录，保留包/片段来源、角色及相关内容证据；不是模型权重。 |
| [frozen/USER_AUTHORIZATION.json](frozen/USER_AUTHORIZATION.json) | 本轮课程重训、CityAlley 准静态处理等历史授权记录，供来源追溯。 |
| [frozen/calibration.json](frozen/calibration.json) | 正式训练时的原 RAW 标定表归档；与 engine/calibration.json 配合核对数值域约定。 |
| [frozen/config.json](frozen/config.json) | 原正式实验配置：模型超参、A/B 各阶段成功更新数/学习率、数据及噪声条件等；保留原服务器路径，迁移时由 prepare 映射。 |
| [frozen/splits.json](frozen/splits.json) | 固定 TRAIN/VAL/TEST 清单：包含真实、准静态仿真、运动仿真。HDF5 片段组按源片段共同划分。 |

### 5.3 reports/：当前正式训练的检查结果

| 文件 | 作用 |
| --- | --- |
| [frozen/reports/DATA_INVENTORY.json](frozen/reports/DATA_INVENTORY.json) | 原正式预检的数据库存，记录当时参与检查的文件、大小/时间等身份信息；迁移后由新工作区建立自己的库存。 |
| [frozen/reports/FINAL_TRAINING_AUDIT.json](frozen/reports/FINAL_TRAINING_AUDIT.json) | 当前正式 A/B 40000 步最终审计，记录两个终点权重 SHA、相同初始化、实际更新与划分等结果；读取训练完成证据时优先看此处。 |
| [frozen/reports/FROZEN_IDENTITY.json](frozen/reports/FROZEN_IDENTITY.json) | 原实验冻结身份与文件哈希；不能改为当前机器路径后继续声称是原冻结身份。 |
| [frozen/reports/PACKAGE_SHA_VERIFICATION.json](frozen/reports/PACKAGE_SHA_VERIFICATION.json) | 204 个 HDF5 的重新哈希核验、真实数据清单/元数据等检查范围和结果；文件内明确区分是否对真实 RAW 做全量逐字节重哈希。 |
| [frozen/reports/PRODUCTION_PRECHECK.json](frozen/reports/PRODUCTION_PRECHECK.json) | 正式训练预检通过记录，汇总初始化、HDF5 数量和工程预检结果。 |
| [frozen/reports/PRODUCTION_PRECHECK_ENGINEERING.json](frozen/reports/PRODUCTION_PRECHECK_ENGINEERING.json) | 工程预检各检查项与诊断细节，例如实际计算、精度、更新/续训行为；不等于图像效果指标报告。 |
| [frozen/reports/SPLIT_AUDIT.json](frozen/reports/SPLIT_AUDIT.json) | 正式数据划分审计结果，含真实 14/1/2 场景与仿真片段/包分组统计、隔离条件及准静态说明。 |

### 5.4 evidence/：历史基线证据

这些是更早一轮实验留下的背景与对照记录。当前 40000 步是否完成以本轮 `reports/FINAL_TRAINING_AUDIT.json` 为准。

| 文件 | 作用 |
| --- | --- |
| [frozen/evidence/PRIOR_FINAL_TRAINING_AUDIT.json](frozen/evidence/PRIOR_FINAL_TRAINING_AUDIT.json) | 前一轮正式实验的最终审计，作为继承背景证据；不能代替当前 40000 步报告。 |
| [frozen/evidence/PRIOR_FORMAL_DATA_INVENTORY.json](frozen/evidence/PRIOR_FORMAL_DATA_INVENTORY.json) | 前一轮正式数据库存基线，辅助说明数据延续与变化。 |
| [frozen/evidence/PRIOR_FORMAL_PRECHECK.json](frozen/evidence/PRIOR_FORMAL_PRECHECK.json) | 前一轮正式预检记录，供当前预检对照与追溯。 |
| [frozen/evidence/PRIOR_FROZEN_IDENTITY.json](frozen/evidence/PRIOR_FROZEN_IDENTITY.json) | 前一轮冻结代码/配置身份，供来源比对。 |
| [frozen/evidence/PRIOR_REAL_ROOT_BASELINE.json](frozen/evidence/PRIOR_REAL_ROOT_BASELINE.json) | 前一轮真实数据根文件/场景基线，用于核对实际真实数据清单。 |

### 5.5 runs/：A/B 正式训练完成记录

| 文件 | 作用 |
| --- | --- |
| [frozen/runs/A/TRAINING_COMPLETE.json](frozen/runs/A/TRAINING_COMPLETE.json) | A 路训练完成记录：成功更新数、完成阶段、最终 SHA、验证次数、跳过情况与样本序列指纹等。 |
| [frozen/runs/A/final.pt](frozen/runs/A/final.pt) | 原服务器 A 策略 40000 步终点 checkpoint 归档，与 weights/A/final.pt 是同一正式结果的副本；保留用于原审计追溯。 |
| [frozen/runs/A/manifest.json](frozen/runs/A/manifest.json) | A 路训练运行身份：模型类、格式/标定版本、初始 SHA、阶段、参数量和精度约定。 |
| [frozen/runs/A/validation.jsonl](frozen/runs/A/validation.jsonl) | A 路各阶段的验证日志，每行一条 JSON；记录 held-out VAL 目标统计，不能解读为 TEST 效果报告或 best 选权结果。 |
| [frozen/runs/B/TRAINING_COMPLETE.json](frozen/runs/B/TRAINING_COMPLETE.json) | B 路训练完成记录：成功更新数、完成阶段、最终 SHA、验证次数、跳过情况与样本序列指纹等。 |
| [frozen/runs/B/final.pt](frozen/runs/B/final.pt) | 原服务器 B 策略 40000 步终点 checkpoint 归档，与 weights/B/final.pt 是同一正式结果的副本；保留用于原审计追溯。 |
| [frozen/runs/B/manifest.json](frozen/runs/B/manifest.json) | B 路训练运行身份：模型类、格式/标定版本、初始 SHA、阶段、参数量和精度约定。 |
| [frozen/runs/B/validation.jsonl](frozen/runs/B/validation.jsonl) | B 路各阶段的验证日志，每行一条 JSON；记录 held-out VAL 目标统计，不能解读为 TEST 效果报告或 best 选权结果。 |

## 6. verification/：打包迁移验证

| 文件 | 作用 |
| --- | --- |
| [verification/DATA_CHECK_LOG.txt](verification/DATA_CHECK_LOG.txt) | 迁移数据检查过程日志，供数据验证失败时追查具体阶段。 |
| [verification/DATA_FORWARD_VERIFICATION.json](verification/DATA_FORWARD_VERIFICATION.json) | 打包迁移时的数据/实际前向验证记录：204 HDF5、实际 TRAIN/VAL reader、四传感器前向及未重跑项目的范围。 |
| [verification/RUNTIME_VALIDATION.txt](verification/RUNTIME_VALIDATION.txt) | 打包时实际运行日志：Linux 环境诊断、工作区准备、CPU 原分辨率单帧 A/B 导出等记录。 |
| [verification/STATIC_COMPUTATION_PARITY.json](verification/STATIC_COMPUTATION_PARITY.json) | 打包迁移时的静态计算一致性证据：登记未改变的计算文件及 train_v8 非文件系统函数的 AST 比对。 |

这里的 `passed` 只覆盖对应记录中实际做过的检查。本包整理时没有重新执行完整 40000 步训练，也没有把 Windows 完整训练或全量效果验证作为已完成事实；具体范围看 `PACKAGE_VERIFICATION.json` 的布尔字段。

## 7. 数据如何进入模型，输出如何变为 RGB

```text
真实 RAW / 已有 2DNR / 已有 3DNR
  → data.py：逐角色位移、黑/白电平归一化，打包 RGGB 四平面
  → EvidenceLoader：邻帧、signed RAW、ADC 有效性、sensor_id、noise_rho
  → FGRFv8：帧间对应 + 静止/运动掩码 + 融合/细节/时间校正
  → infer_packed：输出归一化 packed RAW
  → packed_to_mosaic：还原全尺寸二维 Bayer
  → preview_isp.isp：白平衡、双线性去马赛克、固定显示变换
  → tools/render.py：编码 MP4，记录验证报告
```

| 数据项 | 形状/格式 | 含义 |
| --- | --- | --- |
| 源 RAW | 无文件头、小端 uint16、二维 RGGB Bayer | 高位/低位对齐和黑白电平由角色标定决定，不能统一直接除以 4095 |
| `noisy` / `base` / `temporal` | `(4, H/2, W/2)`，float32 | 当前原始 RAW / 2DNR / 3DNR 四平面输入；平面顺序为 `[R,G1,G2,B]` |
| `neighbors_noisy` / `neighbors_base` | `(6,4,H/2,W/2)` | 半径 3，对应偏移 `-3,-2,-1,+1,+2,+3` |
| `neighbors_linear_noisy` / `neighbors_linear_valid` | 与上述邻帧相同空间形状 | 保留负值的线性 RAW 证据，以及物理 ADC 有效掩码 |
| `noise_rho` | `(4,)` | 配置中的逐 CFA 噪声相关条件，不是白平衡增益 |
| `sensor_id` | 标量 int64 | mis20s1=0、sc450ai=1、sc465sl=2、sc635hai=3 |
| `available` | `(6,)` | 窗口边界邻帧可用性；越界索引钳制，但相应位置标为不可用 |
| 推理输出 | `(4,H/2,W/2)`，float32 | 归一化线性 packed RAW，可能保留少量负值；不是 16 位存储码，也不是 RGB |

输入使用各角色的 `shift/black/white` 归一化；需保存成 uint16 RAW 时，还要明确进行裁剪、量化及逆标定编码。把模型输出直接 `astype(uint16)` 会丢失小数部分。日常 MP4 入口本身不负责导出 `.RAW` 文件。

包内 `preview_isp.py` 的白平衡读取缺失时返回 `[1,1,1]`，没有近期 sc465sl/sc635hai 的估计增益流程。近期传统 ISP 显影及 RAW/PNG 采样交付是另行任务；若希望统一入口也使用那个 ISP，需要显式增加适配，不能认为当前包已自动接入。

## 8. 常用操作与文件之间的关系

以下命令是使用示例，本次编写说明没有启动训练、安装依赖或重跑推理。先进入本包目录，并在已安装依赖的环境执行。

```powershell
cd "F:projectsession_2output_v8usionv8"

# 校验已登记文件的 SHA，不需要导入 PyTorch
python fusionv8.py verify

# 环境、CUDA、FFmpeg、A/B checkpoint 检查
python fusionv8.py doctor
# 没有 GPU、只检查 CPU 推理环境时
python fusionv8.py doctor --cpu
```

训练流程：

```powershell
# 1. 创建全新工作目录并绑定数据路径；此步不训练
python fusionv8.py prepare --work-dir "F:projectsession_2
unsusionv8_new" --real-root "F:projectsession_2given_datasetprocessed_just_one" --h5-root "F:projectsession_2第二阶段数据集_h5_v2packages" --h5-root "F:projectsession_2第二阶段数据集_h5_added_20261106packages"

# 2. 真实数据与工程预检
python fusionv8.py precheck --work-dir "F:projectsession_2
unsusionv8_new"

# 3. A → B → 最终审计
python fusionv8.py train --work-dir "F:projectsession_2
unsusionv8_new" --route AB
```

新工作目录随后会产生 `config.json`、`package_paths.json`、`reports/`、`runs/A/`、`runs/B/`；这些是运行产物，不是当前脚本包中所有副本都需要手动编辑的文件。正式训练阶段数以配置为准：A 为 3000/2500/2500/4000/4000/12000/12000，B 为 3000/9250/9250/9250/9250；分别总计 40000 次成功更新。

TEST 推理示例：

```powershell
python fusionv8.py infer --route A --output "F:projectsession_2	est_mp4_A_new" --real-root "F:projectsession_2given_datasetprocessed_just_one" --h5-root "F:projectsession_2第二阶段数据集_h5_v2packages" --h5-root "F:projectsession_2第二阶段数据集_h5_added_20261106packages"
```

`infer` 默认使用冻结的 TEST 集；可通过 `--scene` 筛选其中的场景，不能仅靠该参数指定任意 TRAIN 场景。即使选择一个真实 TEST 场景，当前入口也会先发现整套 TEST 输入，仍需相应 HDF5。底层 API 可以用于正确标定的其它数据。标准导出每场景 5 个 MP4：originalRAW、2DNR、3DNR、fusion、compare_4panel；报告写到输出旁的 `<输出名>_reports`。

## 9. 权重、配置、记录的保留原则

- 完整运行包需要保留 `engine/`、`tools/`、配置和清单依赖；统一入口会按 `PACKAGE_MANIFEST.json` 校验登记文件，不能只保留 `model.py` 与权重就期望全部命令仍可用。
- 运行工作区使用新的目录，不在 `frozen/` 中训练或编辑历史报告。`weights/` 是方便加载的正式副本，`frozen/runs/` 是原审计链里的副本。
- 本包不包含大型 RAW/HDF5 数据集。记录里的旧服务器路径不代表本机有相同目录；迁移要提供实际数据根。
- `__pycache__/` 或 `.pyc` 如被 Python 自动生成，只是解释器缓存，不是模型权重或数据，本索引不逐个解释缓存。
- 新增本文不改写原 `PACKAGE_MANIFEST.json`、审计报告或 ZIP 校验值。`verify` 检查清单中登记的原文件，额外文档不被当成原始冻结证据。
- 当前有 `fusionv8.zip.sha256`，没有 `fusionv8.zip` 本体。若另行重新打包并加入本文，应为新 ZIP 重新计算 SHA，不能沿用旧值。

## 10. 完整文件索引

以下按实际路径逐个列出；`frozen/` 同名脚本也单独列出。此清单覆盖整理前的全部有效文件，不包含自动缓存。

| 文件 | 作用 |
| --- | --- |
| [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) | 运行包完整性清单：将包内已登记路径映射到 SHA-256；fusionv8.py verify 逐项校验这些文件。新增本文不需要改写原清单。 |
| [PACKAGE_VERIFICATION.json](PACKAGE_VERIFICATION.json) | 打包时的验证总结及未验证范围，例如严格加载 A/B、四传感器前向一致性、CPU 单帧 MP4 检查；并明确未重新训练 40000 步。 |
| [PORTABILITY_CHANGES.json](PORTABILITY_CHANGES.json) | 可迁移改动说明：列出路径允许范围、锁、Windows 保存兼容、迁移预检等改动，以及保持不变的计算模块哈希。 |
| [README.md](README.md) | 原有快速使用说明：环境、数据路径、固定划分、A/B 课程、训练/续训、TEST MP4 导出和复现边界。 |
| [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) | 服务器原始来源清单：记录原实验根和归档源文件的大小、SHA，帮助核对 frozen/ 的来源。 |
| [engine/calibration.json](engine/calibration.json) | 真实数据标定表：记录原始 RAW、2DNR、3DNR 的位移、各传感器黑电平、白电平及场景映射。这里的标定主要是 RAW 数值域标定，不是完整白平衡/色彩矩阵标定。 |
| [engine/calibration_profile.py](engine/calibration_profile.py) | checkpoint 与标定表绑定：计算/记录标定身份，并检查加载权重时的标定版本与哈希，避免把不匹配的归一化配置用于模型。 |
| [engine/correspondence.py](engine/correspondence.py) | 帧间对应模块：SoftCorrespondence 进行由粗到细的局部软匹配；warp/resize_flow 完成坐标变换；correspondence_loss 用于匹配器训练。没有加载外部预训练光流网络。 |
| [engine/data.py](engine/data.py) | 真实数据读取基础：定义 Scene、RawCalibration、WindowDataset；discover 检查场景/帧号/RAW 大小和位对齐；read_packed 按各角色标定归一化，将 Bayer 转成四平面；unpack 还原马赛克。文件头中的 v4 是历史注释，当前 v8 仍调用这些基础函数。 |
| [engine/disjoint_rawguide_v13.py](engine/disjoint_rawguide_v13.py) | 真实训练 guide 来源约束：DisjointRawGuideDataset 让 guide 帧索引避开两个中心样本的输入/目标并集，供正式真实数据训练 reader 调用。 |
| [engine/final_training_audit.py](engine/final_training_audit.py) | 训练完成审计：验证 A/B 两路确实达到规定更新数、使用同一新鲜初始化、身份/划分/精度符合约定，生成 FINAL_TRAINING_AUDIT.json。 |
| [engine/golden_capture.py](engine/golden_capture.py) | 计算一致性工程工具：在独立进程加载指定源代码、权重和 fixture，捕获 FP32/AMP 前向输出，与参考实现比较；需要工程参数和 GPU，不是日常推理入口。 |
| [engine/h5_scene.py](engine/h5_scene.py) | HDF5 数据适配：H5Frame、H5Clean、H5Scene 提供按帧/裁剪访问；保持原 uint16 像素与角色标定；迁移版允许通过 CLI 环境指定 HDF5 根目录。 |
| [engine/inference.py](engine/inference.py) | 模型推理接口：EvidenceLoader 在普通时间窗口上补齐 signed RAW、ADC 有效性、noise_rho 和 sensor_id；infer_packed 优先全帧推理，遇到 CUDA OOM 后按原策略分块并重叠融合。输出为 packed RAW，不是 RGB。 |
| [engine/model.py](engine/model.py) | 模型总装：定义 FGRFv8，将帧间匹配、运动/静止判定、多尺度融合、细节重建和带符号 RAW 证据校正连接起来；前向返回 output、static_mask、motion_mask 等。 |
| [engine/motion.py](engine/motion.py) | 运动风险与可靠静止区域判定：reliable_static_mask 使用近邻帧差异、位移、置信度和歧义等条件生成掩码，控制时间信息在哪些位置可用。 |
| [engine/multiband_temporal_v14.py](engine/multiband_temporal_v14.py) | 低频和互补高频时间一致性：components 和 objective 对静止有效区域的相邻输出施加多频带约束，供 training_lib 的目标组合调用。 |
| [engine/multiscale.py](engine/multiscale.py) | 重建骨干与多尺度频带处理：包含 Reconstruction、DetailReconstruction、卷积/残差块及频带分解，负责当前帧特征、融合增量与细节残差。 |
| [engine/paired_synthetic_v11.py](engine/paired_synthetic_v11.py) | 仿真相邻 clean 目标配对：PairedSyntheticDataset 共用场景、中心、裁剪和翻转选择，构建成对样本，保持 clean 不进入推理输入。 |
| [engine/pipeline.py](engine/pipeline.py) | A/B 串行总控：检查固定方案与预检结果，运行 fresh A40000 → fresh B40000 → 最终审计，处理已有进度与暂停状态。 |
| [engine/portable_precheck_data.py](engine/portable_precheck_data.py) | 迁移后数据预检：按新的数据根定位 HDF5 和 RAW，检查 SHA/结构/实际 reader；重新建立本次文件清单，避免把另一台机器历史 mtime 当作不可迁移的身份。 |
| [engine/precheck_v8.py](engine/precheck_v8.py) | 正式训练前预检：检查数据、划分、标定、初始化与工程行为；通过后生成工作目录的 PRODUCTION_PRECHECK 报告。预检不是模型效果实验。 |
| [engine/preview_isp.py](engine/preview_isp.py) | 包内原版显示链路：Loader 构造时间窗口；wb_gains 从场景元数据读白平衡，缺失时回退为 [1,1,1]；demosaic 使用双线性插值；isp 进行固定白平衡、scale、Reinhard 与 gamma 1/2.2；也提供 packed_to_mosaic 和编码辅助。它不是另行上传的 ISP_traditional。 |
| [engine/raw_target_v8.py](engine/raw_target_v8.py) | 训练目标专用 RAW 读取：保留减黑后的负值，并单独标识物理 ADC 边界有效性；separated_target 构建分离目标。不能把这里的 signed target 读取与输入裁剪归一化混为一谈。 |
| [engine/runtime_lock.py](engine/runtime_lock.py) | 跨平台互斥锁：供 pipeline 防止同一工作目录被多个总控同时运行；兼容 Windows 与 POSIX 的锁实现。 |
| [engine/split_audit.py](engine/split_audit.py) | 划分审计：检查场景键、源片段分组、传感器版本和源帧索引在 TRAIN/VAL/TEST 间的隔离；同时说明源视频层面独立性的边界。 |
| [engine/temporal_consistency_v11.py](engine/temporal_consistency_v11.py) | 相邻真实训练样本配对及时间一致性目标：构造同坐标的相邻样本，结合静止/光度掩码约束输出波动；是训练模块，不是最终效果评测报告。 |
| [engine/temporal_data_v8.py](engine/temporal_data_v8.py) | 真实训练的时间目标数据集：FutureTargetDataset、NoiseConditionedDataset 等将监督观测与七帧输入窗口分开，并附加噪声、传感器等条件。帧编号分离本身不能证明统计独立。 |
| [engine/temporal_v8.py](engine/temporal_v8.py) | 带符号时间证据校正：temporal_statistics 统计时间 RAW 均值、方差和有效支持；SignedEvidenceCorrection 使用噪声相关性、传感器信息和静止支持生成校正。 |
| [engine/texture_data.py](engine/texture_data.py) | 训练数据组装与仿真数据集：包含 SynthScene、SynthDataset、build_data；按配置和划分构建真实/仿真数据。仿真 clean 只作为训练目标，不进入模型输入。 |
| [engine/texture_losses.py](engine/texture_losses.py) | 基础损失：objective 组织匹配/融合/细节训练目标，包含频带、裁剪和掩码等辅助函数；A/B 共用目标实现。 |
| [engine/train_v8.py](engine/train_v8.py) | 单策略正式训练器：按配置执行 A 或 B 的 40000 次成功更新，管理阶段、优化器、AMP scaler、随机状态、数据游标、断点和 pause；--check 是工程更新/恢复检查，不能把其权重作为正式结果。 |
| [engine/training_lib.py](engine/training_lib.py) | 训练公共组件：构建数据集/模型、选择当前阶段更新的子模块、组合目标、AMP 优化与梯度检查、验证和 RNG 保护。文件中保留的历史 A_PHASES/B_PHASES 常量不能代替正式 40000 步配置；正式调度以 config.json 和 train_v8.py 为准。 |
| [environment_recorded.json](environment_recorded.json) | 原正式训练环境记录：Python、PyTorch、CUDA、cuDNN 和图像/数据依赖的实际版本。它是记录，不会自动安装环境。 |
| [examples/infer_api.py](examples/infer_api.py) | 低层 Python API 示例：load_model 加载 A/B；fuse 调用 infer_packed，说明必需 packed RAW 数组和元数据。直接执行只打印提示，不会自动读取数据推理。 |
| [frozen/DEPLOYMENT_MANIFEST.json](frozen/DEPLOYMENT_MANIFEST.json) | 原服务器部署文件清单和哈希，记录部署时哪些模型/损失/数据模块维持不变。 |
| [frozen/EXPECTED_PACKAGES.json](frozen/EXPECTED_PACKAGES.json) | 正式预期 204 个 HDF5 包的大小与 SHA 基准，供数据完整性检查使用，不含 HDF5 数据本体。 |
| [frozen/MODEL_SELECTION.json](frozen/MODEL_SELECTION.json) | 既定 v8 版本选择、40000 步重训授权范围和科学限制记录；不是自动搜索或调参程序。 |
| [frozen/NEW_DATASET_PLAN.json](frozen/NEW_DATASET_PLAN.json) | 40000 步重训的数据分组、准静态定义、划分数量及 20%/20%/60% 课程计划。 |
| [frozen/NEW_SENSOR_CONTENT_REPORT.json](frozen/NEW_SENSOR_CONTENT_REPORT.json) | 新增传感器仿真内容核查记录，保留包/片段来源、角色及相关内容证据；不是模型权重。 |
| [frozen/USER_AUTHORIZATION.json](frozen/USER_AUTHORIZATION.json) | 本轮课程重训、CityAlley 准静态处理等历史授权记录，供来源追溯。 |
| [frozen/calibration.json](frozen/calibration.json) | 正式训练时的原 RAW 标定表归档；与 engine/calibration.json 配合核对数值域约定。 |
| [frozen/calibration_profile.py](frozen/calibration_profile.py) | 服务器原版冻结源码；功能对应 engine/calibration_profile.py。checkpoint 与标定表绑定：计算/记录标定身份，并检查加载权重时的标定版本与哈希，避免把不匹配的归一化配置用于模型。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/config.json](frozen/config.json) | 原正式实验配置：模型超参、A/B 各阶段成功更新数/学习率、数据及噪声条件等；保留原服务器路径，迁移时由 prepare 映射。 |
| [frozen/correspondence.py](frozen/correspondence.py) | 服务器原版冻结源码；功能对应 engine/correspondence.py。帧间对应模块：SoftCorrespondence 进行由粗到细的局部软匹配；warp/resize_flow 完成坐标变换；correspondence_loss 用于匹配器训练。没有加载外部预训练光流网络。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/data.py](frozen/data.py) | 服务器原版冻结源码；功能对应 engine/data.py。真实数据读取基础：定义 Scene、RawCalibration、WindowDataset；discover 检查场景/帧号/RAW 大小和位对齐；read_packed 按各角色标定归一化，将 Bayer 转成四平面；unpack 还原马赛克。文件头中的 v4 是历史注释，当前 v8 仍调用这些基础函数。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/disjoint_rawguide_v13.py](frozen/disjoint_rawguide_v13.py) | 服务器原版冻结源码；功能对应 engine/disjoint_rawguide_v13.py。真实训练 guide 来源约束：DisjointRawGuideDataset 让 guide 帧索引避开两个中心样本的输入/目标并集，供正式真实数据训练 reader 调用。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/evidence/PRIOR_FINAL_TRAINING_AUDIT.json](frozen/evidence/PRIOR_FINAL_TRAINING_AUDIT.json) | 前一轮正式实验的最终审计，作为继承背景证据；不能代替当前 40000 步报告。 |
| [frozen/evidence/PRIOR_FORMAL_DATA_INVENTORY.json](frozen/evidence/PRIOR_FORMAL_DATA_INVENTORY.json) | 前一轮正式数据库存基线，辅助说明数据延续与变化。 |
| [frozen/evidence/PRIOR_FORMAL_PRECHECK.json](frozen/evidence/PRIOR_FORMAL_PRECHECK.json) | 前一轮正式预检记录，供当前预检对照与追溯。 |
| [frozen/evidence/PRIOR_FROZEN_IDENTITY.json](frozen/evidence/PRIOR_FROZEN_IDENTITY.json) | 前一轮冻结代码/配置身份，供来源比对。 |
| [frozen/evidence/PRIOR_REAL_ROOT_BASELINE.json](frozen/evidence/PRIOR_REAL_ROOT_BASELINE.json) | 前一轮真实数据根文件/场景基线，用于核对实际真实数据清单。 |
| [frozen/final_training_audit.py](frozen/final_training_audit.py) | 服务器原版冻结源码；功能对应 engine/final_training_audit.py。训练完成审计：验证 A/B 两路确实达到规定更新数、使用同一新鲜初始化、身份/划分/精度符合约定，生成 FINAL_TRAINING_AUDIT.json。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/golden_capture.py](frozen/golden_capture.py) | 服务器原版冻结源码；功能对应 engine/golden_capture.py。计算一致性工程工具：在独立进程加载指定源代码、权重和 fixture，捕获 FP32/AMP 前向输出，与参考实现比较；需要工程参数和 GPU，不是日常推理入口。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/h5_scene.py](frozen/h5_scene.py) | 服务器原版冻结源码；功能对应 engine/h5_scene.py。HDF5 数据适配：H5Frame、H5Clean、H5Scene 提供按帧/裁剪访问；保持原 uint16 像素与角色标定；迁移版允许通过 CLI 环境指定 HDF5 根目录。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/inference.py](frozen/inference.py) | 服务器原版冻结源码；功能对应 engine/inference.py。模型推理接口：EvidenceLoader 在普通时间窗口上补齐 signed RAW、ADC 有效性、noise_rho 和 sensor_id；infer_packed 优先全帧推理，遇到 CUDA OOM 后按原策略分块并重叠融合。输出为 packed RAW，不是 RGB。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/model.py](frozen/model.py) | 服务器原版冻结源码；功能对应 engine/model.py。模型总装：定义 FGRFv8，将帧间匹配、运动/静止判定、多尺度融合、细节重建和带符号 RAW 证据校正连接起来；前向返回 output、static_mask、motion_mask 等。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/motion.py](frozen/motion.py) | 服务器原版冻结源码；功能对应 engine/motion.py。运动风险与可靠静止区域判定：reliable_static_mask 使用近邻帧差异、位移、置信度和歧义等条件生成掩码，控制时间信息在哪些位置可用。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/multiband_temporal_v14.py](frozen/multiband_temporal_v14.py) | 服务器原版冻结源码；功能对应 engine/multiband_temporal_v14.py。低频和互补高频时间一致性：components 和 objective 对静止有效区域的相邻输出施加多频带约束，供 training_lib 的目标组合调用。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/multiscale.py](frozen/multiscale.py) | 服务器原版冻结源码；功能对应 engine/multiscale.py。重建骨干与多尺度频带处理：包含 Reconstruction、DetailReconstruction、卷积/残差块及频带分解，负责当前帧特征、融合增量与细节残差。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/orchestrate_remote.py](frozen/orchestrate_remote.py) | 原服务器专用调度归档：冻结身份、调用预检和 A/B pipeline、最终更新正式结果指针。依赖原服务器路径及 POSIX fcntl，迁移使用统一 CLI，不直接用它启动本地任务。 |
| [frozen/paired_synthetic_v11.py](frozen/paired_synthetic_v11.py) | 服务器原版冻结源码；功能对应 engine/paired_synthetic_v11.py。仿真相邻 clean 目标配对：PairedSyntheticDataset 共用场景、中心、裁剪和翻转选择，构建成对样本，保持 clean 不进入推理输入。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/pipeline.py](frozen/pipeline.py) | 服务器原版冻结源码；功能对应 engine/pipeline.py。A/B 串行总控：检查固定方案与预检结果，运行 fresh A40000 → fresh B40000 → 最终审计，处理已有进度与暂停状态。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/precheck_v8.py](frozen/precheck_v8.py) | 服务器原版冻结源码；功能对应 engine/precheck_v8.py。正式训练前预检：检查数据、划分、标定、初始化与工程行为；通过后生成工作目录的 PRODUCTION_PRECHECK 报告。预检不是模型效果实验。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/preview_isp.py](frozen/preview_isp.py) | 服务器原版冻结源码；功能对应 engine/preview_isp.py。包内原版显示链路：Loader 构造时间窗口；wb_gains 从场景元数据读白平衡，缺失时回退为 [1,1,1]；demosaic 使用双线性插值；isp 进行固定白平衡、scale、Reinhard 与 gamma 1/2.2；也提供 packed_to_mosaic 和编码辅助。它不是另行上传的 ISP_traditional。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/raw_target_v8.py](frozen/raw_target_v8.py) | 服务器原版冻结源码；功能对应 engine/raw_target_v8.py。训练目标专用 RAW 读取：保留减黑后的负值，并单独标识物理 ADC 边界有效性；separated_target 构建分离目标。不能把这里的 signed target 读取与输入裁剪归一化混为一谈。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/reports/DATA_INVENTORY.json](frozen/reports/DATA_INVENTORY.json) | 原正式预检的数据库存，记录当时参与检查的文件、大小/时间等身份信息；迁移后由新工作区建立自己的库存。 |
| [frozen/reports/FINAL_TRAINING_AUDIT.json](frozen/reports/FINAL_TRAINING_AUDIT.json) | 当前正式 A/B 40000 步最终审计，记录两个终点权重 SHA、相同初始化、实际更新与划分等结果；读取训练完成证据时优先看此处。 |
| [frozen/reports/FROZEN_IDENTITY.json](frozen/reports/FROZEN_IDENTITY.json) | 原实验冻结身份与文件哈希；不能改为当前机器路径后继续声称是原冻结身份。 |
| [frozen/reports/PACKAGE_SHA_VERIFICATION.json](frozen/reports/PACKAGE_SHA_VERIFICATION.json) | 204 个 HDF5 的重新哈希核验、真实数据清单/元数据等检查范围和结果；文件内明确区分是否对真实 RAW 做全量逐字节重哈希。 |
| [frozen/reports/PRODUCTION_PRECHECK.json](frozen/reports/PRODUCTION_PRECHECK.json) | 正式训练预检通过记录，汇总初始化、HDF5 数量和工程预检结果。 |
| [frozen/reports/PRODUCTION_PRECHECK_ENGINEERING.json](frozen/reports/PRODUCTION_PRECHECK_ENGINEERING.json) | 工程预检各检查项与诊断细节，例如实际计算、精度、更新/续训行为；不等于图像效果指标报告。 |
| [frozen/reports/SPLIT_AUDIT.json](frozen/reports/SPLIT_AUDIT.json) | 正式数据划分审计结果，含真实 14/1/2 场景与仿真片段/包分组统计、隔离条件及准静态说明。 |
| [frozen/runs/A/TRAINING_COMPLETE.json](frozen/runs/A/TRAINING_COMPLETE.json) | A 路训练完成记录：成功更新数、完成阶段、最终 SHA、验证次数、跳过情况与样本序列指纹等。 |
| [frozen/runs/A/final.pt](frozen/runs/A/final.pt) | 原服务器 A 策略 40000 步终点 checkpoint 归档，与 weights/A/final.pt 是同一正式结果的副本；保留用于原审计追溯。 |
| [frozen/runs/A/manifest.json](frozen/runs/A/manifest.json) | A 路训练运行身份：模型类、格式/标定版本、初始 SHA、阶段、参数量和精度约定。 |
| [frozen/runs/A/validation.jsonl](frozen/runs/A/validation.jsonl) | A 路各阶段的验证日志，每行一条 JSON；记录 held-out VAL 目标统计，不能解读为 TEST 效果报告或 best 选权结果。 |
| [frozen/runs/B/TRAINING_COMPLETE.json](frozen/runs/B/TRAINING_COMPLETE.json) | B 路训练完成记录：成功更新数、完成阶段、最终 SHA、验证次数、跳过情况与样本序列指纹等。 |
| [frozen/runs/B/final.pt](frozen/runs/B/final.pt) | 原服务器 B 策略 40000 步终点 checkpoint 归档，与 weights/B/final.pt 是同一正式结果的副本；保留用于原审计追溯。 |
| [frozen/runs/B/manifest.json](frozen/runs/B/manifest.json) | B 路训练运行身份：模型类、格式/标定版本、初始 SHA、阶段、参数量和精度约定。 |
| [frozen/runs/B/validation.jsonl](frozen/runs/B/validation.jsonl) | B 路各阶段的验证日志，每行一条 JSON；记录 held-out VAL 目标统计，不能解读为 TEST 效果报告或 best 选权结果。 |
| [frozen/split_audit.py](frozen/split_audit.py) | 服务器原版冻结源码；功能对应 engine/split_audit.py。划分审计：检查场景键、源片段分组、传感器版本和源帧索引在 TRAIN/VAL/TEST 间的隔离；同时说明源视频层面独立性的边界。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/splits.json](frozen/splits.json) | 固定 TRAIN/VAL/TEST 清单：包含真实、准静态仿真、运动仿真。HDF5 片段组按源片段共同划分。 |
| [frozen/temporal_consistency_v11.py](frozen/temporal_consistency_v11.py) | 服务器原版冻结源码；功能对应 engine/temporal_consistency_v11.py。相邻真实训练样本配对及时间一致性目标：构造同坐标的相邻样本，结合静止/光度掩码约束输出波动；是训练模块，不是最终效果评测报告。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/temporal_data_v8.py](frozen/temporal_data_v8.py) | 服务器原版冻结源码；功能对应 engine/temporal_data_v8.py。真实训练的时间目标数据集：FutureTargetDataset、NoiseConditionedDataset 等将监督观测与七帧输入窗口分开，并附加噪声、传感器等条件。帧编号分离本身不能证明统计独立。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/temporal_v8.py](frozen/temporal_v8.py) | 服务器原版冻结源码；功能对应 engine/temporal_v8.py。带符号时间证据校正：temporal_statistics 统计时间 RAW 均值、方差和有效支持；SignedEvidenceCorrection 使用噪声相关性、传感器信息和静止支持生成校正。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/texture_data.py](frozen/texture_data.py) | 服务器原版冻结源码；功能对应 engine/texture_data.py。训练数据组装与仿真数据集：包含 SynthScene、SynthDataset、build_data；按配置和划分构建真实/仿真数据。仿真 clean 只作为训练目标，不进入模型输入。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/texture_losses.py](frozen/texture_losses.py) | 服务器原版冻结源码；功能对应 engine/texture_losses.py。基础损失：objective 组织匹配/融合/细节训练目标，包含频带、裁剪和掩码等辅助函数；A/B 共用目标实现。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/train_v8.py](frozen/train_v8.py) | 服务器原版冻结源码；功能对应 engine/train_v8.py。单策略正式训练器：按配置执行 A 或 B 的 40000 次成功更新，管理阶段、优化器、AMP scaler、随机状态、数据游标、断点和 pause；--check 是工程更新/恢复检查，不能把其权重作为正式结果。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [frozen/training_lib.py](frozen/training_lib.py) | 服务器原版冻结源码；功能对应 engine/training_lib.py。训练公共组件：构建数据集/模型、选择当前阶段更新的子模块、组合目标、AMP 优化与梯度检查、验证和 RNG 保护。文件中保留的历史 A_PHASES/B_PHASES 常量不能代替正式 40000 步配置；正式调度以 config.json 和 train_v8.py 为准。 日常运行使用 engine/ 的可迁移版本，本副本用于原实现追溯与比对。 |
| [fusionv8.py](fusionv8.py) | 推荐统一命令入口，分发 verify、doctor、prepare、precheck、train、audit、infer；仅导入模块不会自动启动训练。 |
| [fusionv8.zip.sha256](fusionv8.zip.sha256) | 原 fusionv8.zip 的 SHA-256 记录。当前文件夹没有 fusionv8.zip 本体；这个文件也不是新增本文后的重新打包校验值。 |
| [requirements-torch-cu128.txt](requirements-torch-cu128.txt) | CUDA 12.8 对应的 PyTorch 安装源与 torch==2.11.0 版本要求；驱动兼容性需由实际环境满足。 |
| [requirements.txt](requirements.txt) | 常规运行依赖版本：NumPy、OpenCV、h5py、imageio-ffmpeg。 |
| [tools/common.py](tools/common.py) | CLI 公共工具：SHA/JSON 原子写入、包校验、跨平台锁和 remap_config 数据路径映射。 |
| [tools/doctor.py](tools/doctor.py) | 环境诊断：检查包完整性、依赖版本、CUDA、FFmpeg，并严格加载 A/B 两套 checkpoint，验证结构和张量有限值。 |
| [tools/portable_precheck_data.py](tools/portable_precheck_data.py) | 迁移数据检查的工具侧副本，与 engine 同名文件当前字节一致；负责 HDF5/真实 reader 清单与路径适配检查。 |
| [tools/prepare.py](tools/prepare.py) | 创建新的训练工作目录：复制 engine、冻结划分/标定/模型选择记录，映射真实数据和 HDF5 路径，写 package_paths.json 与运行身份；自身不训练。 |
| [tools/render.py](tools/render.py) | 统一 infer 的实际导出器：选取冻结 TEST 清单，加载 A/B 权重，按原分辨率生成五类 MP4，并在旁置报告目录记录 SHA、解码、帧率和帧数。调用包内 preview_isp，不会自动接入外部传统 ISP。 |
| [verification/DATA_CHECK_LOG.txt](verification/DATA_CHECK_LOG.txt) | 迁移数据检查过程日志，供数据验证失败时追查具体阶段。 |
| [verification/DATA_FORWARD_VERIFICATION.json](verification/DATA_FORWARD_VERIFICATION.json) | 打包迁移时的数据/实际前向验证记录：204 HDF5、实际 TRAIN/VAL reader、四传感器前向及未重跑项目的范围。 |
| [verification/RUNTIME_VALIDATION.txt](verification/RUNTIME_VALIDATION.txt) | 打包时实际运行日志：Linux 环境诊断、工作区准备、CPU 原分辨率单帧 A/B 导出等记录。 |
| [verification/STATIC_COMPUTATION_PARITY.json](verification/STATIC_COMPUTATION_PARITY.json) | 打包迁移时的静态计算一致性证据：登记未改变的计算文件及 train_v8 非文件系统函数的 AST 比对。 |
| [weights/A/final.pt](weights/A/final.pt) | A 策略正式 40000 步终点 checkpoint：准静态 8000 + 运动仿真 8000 + 真实 24000；日常 A 推理默认加载此处。 |
| [weights/B/final.pt](weights/B/final.pt) | B 策略正式 40000 步终点 checkpoint：全程真实数据；日常 B 推理默认加载此处。 |

整理前共核对 **105 个有效文件**；本次新增 `FILE_GUIDE_zh.md`，专门解释这些文件及运行关系。
