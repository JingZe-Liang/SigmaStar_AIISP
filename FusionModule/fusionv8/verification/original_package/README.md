# FGRFv8：A/B 40000 步训练与推理包

本包对应本轮正式完成的 `v8_retrain_40000_20261108_cityquasi`，不是旧的 33000 步版本。包含完整模型/损失/数据读取/训练器、原配置及划分、A/B 训练完成的 `final.pt`、可迁移命令入口及原审计证据。解压后先进入包含 `fusionv8.py` 的目录。

## 目录

| 路径 | 用途 |
| --- | --- |
| `fusionv8.py` | 推荐使用的统一命令入口 |
| `engine/` | 训练、推理、数据、损失、ISP；模型计算与正式版一致 |
| `tools/` | 路径迁移、依赖检查、数据预检、MP4 导出 |
| `weights/A/final.pt`、`weights/B/final.pt` | 已完成训练的两套正式权重 |
| `frozen/` | 服务器原始冻结文件、配置、原审计及原权重，不作迁移修改 |
| `PORTABILITY_CHANGES.json` | 与冻结版相比的文件系统和入口改动 |
| `environment_recorded.json` | 正式训练时实际依赖版本 |
| `PACKAGE_MANIFEST.json` | 包内文件 SHA256 清单 |
| `PACKAGE_VERIFICATION.json` | 本次整理包的实际验证范围与结果 |
| `fusionv8.zip`、`fusionv8.zip.sha256` | 可复制到其他机器的压缩包及校验值；ZIP不递归包含自身 |

RAW/HDF5 数据体积大，不放入脚本包。脚本只读取数据，所有新训练输出放在指定的新工作目录。原有 220 个 MP4 不会被修改。

## 环境安装

推荐 Linux/WSL2 + NVIDIA GPU，Python 3.10。Windows 也提供路径和锁兼容支持，但本次实际运行验证使用 Linux；Windows 端仅检查了 CLI 和路径准备。正式环境为 PyTorch 2.11.0+cu128、NumPy 2.2.6、OpenCV 4.10、h5py 3.16、imageio-ffmpeg 0.6。训练必须使用 CUDA；CPU 仅用于推理和检查。不同依赖、GPU和平台不承诺训练逐比特复现，warmup原有CUDA非确定性也保留。

```bash
python -m venv .venv
# Linux / WSL2
source .venv/bin/activate
# Windows PowerShell 改为：.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-torch-cu128.txt
python -m pip install -r requirements.txt
python fusionv8.py verify
python fusionv8.py doctor
```

CUDA 驱动需要支持所安装的 PyTorch CUDA 构建。`doctor` 会核验包的 SHA、两套权重的结构/有限值/标定版本、CUDA 和 FFmpeg。只检查 CPU 环境时用 `python fusionv8.py doctor --cpu`，仍需安装 PyTorch。FFmpeg由imageio-ffmpeg提供，不需要单独把ffmpeg加入PATH。

## 数据目录与固定划分

真实数据根是 `processed_just_one`，内部保持如下结构。`orginal` 是原数据实际拼写，不能改为 `original`。

```text
processed_just_one/
  mis20s1/645x/scene1/
    scene.json
    orginal/frame_0000.raw ...
    2DNR/frame_0000.raw ...
    3DNR/frame_0000.raw ...
  ...其余16个传感器/增益/场景目录
```

RAW为小端uint16、RGGB，位移和黑/白电平按 `frozen/calibration.json` 逐角色读取。真实RAW可能高位对齐，不能直接全部除以4095。仿真是已有204包HDF5，含 `clean/noisy/2dnr/3dnr` 四字段和原metadata。原142包、新增62包可以放在两个不同目录，重复传 `--h5-root` 即可；也可传同时包含两者的上层目录。不同文件不能重名。HDF5文件名中的 `static` 是历史名称，不能据此判断训练组。

本机已有路径：

```text
真实：F:\project\session_2\given_dataset\processed_just_one
原HDF5：F:\project\session_2\第二阶段数据集_h5_v2\packages
新增HDF5：F:\project\session_2\第二阶段数据集_h5_added_20261106\packages
```

| 数据 | TRAIN / VAL / TEST | 说明 |
| --- | --- | --- |
| CityAlley准静态 | 32 / 4 / 4包 | 16/2/2源片段×2传感器；存在整体缓动，不是严格静止 |
| 运动仿真 | 132 / 16 / 16包 | 41/5/5源片段；整段、同段各传感器绑定划分，80/10/10作整段取整 |
| 真实数据 | 14 / 1 / 2场景 | A/B相同划分 |

真实VAL：`mis20s1/1000x/scene2`。真实TEST：`mis20s1/645x/scene1`、`sc450ai/804x/scene1`。完整划分在 `frozen/splits.json`。TEST合计22个传感器场景，每策略942帧；不能用于训练或选择权重。

## 从头训练、验证、续训

下面以本机PowerShell为例。`--work-dir`必须是不存在的新目录，准备命令不会启动训练。数据映射、阶段、损失、权重、精度、采样均固定继承本轮正式方案。

```powershell
python fusionv8.py prepare --work-dir "F:\project\session_2\runs\fusionv8_new" --real-root "F:\project\session_2\given_dataset\processed_just_one" --h5-root "F:\project\session_2\第二阶段数据集_h5_v2\packages" --h5-root "F:\project\session_2\第二阶段数据集_h5_added_20261106\packages"
python fusionv8.py precheck --work-dir "F:\project\session_2\runs\fusionv8_new"
python fusionv8.py train --work-dir "F:\project\session_2\runs\fusionv8_new" --route AB
```

Linux/WSL将以上路径换成实际Linux路径，例如 `/mnt/f/project/session_2/...`；必须使用Linux虚拟环境，不能调用Windows的python.exe。

预检会重算204包HDF5 SHA，核验真实场景metadata、RAW尺寸及实际TRAIN/VAL reader、传感器均衡采样、原标定、实际AMP更新、原冻结代码/可迁移代码前向一致性、两路训练器warmup后续训一致性及pause控制。工程检查权重不用于正式训练。预检依赖全套数据，可能耗时较长。真实RAW仅核尺寸/读取及metadata SHA，不宣称与原始历史全部逐字节SHA相等。迁移后重新建立本次size/mtime清单，而不错误要求另一台机器的历史mtime相同。不要手工伪造 `PRODUCTION_PRECHECK.json`；失败后检查reports日志，使用新的工作目录重新预检。检查生成的 `_checks/` 是工程夹具，不是正式A/B输出。

| 策略 | 阶段及成功更新数 |
| --- | --- |
| A | 准静态8000：3000 matcher + 2500 fusion + 2500 detail；运动8000：4000 fusion + 4000 detail；真实24000：12000 fusion + 12000 detail |
| B | 全真实40000：3000 matcher + 9250 initial_fusion + 9250 initial_detail + 9250 real_fusion + 9250 real_detail |

`AB`依次执行A→B→最终审计。也可先预检，再分别用 `--route A`、`--route B`；两个均完成后运行：

```powershell
python fusionv8.py audit --work-dir "F:\project\session_2\runs\fusionv8_new"
```

两路都从相同的新鲜初始化开始，B不从A初始化。预期初始模型SHA为 `845cfb3d42654cf5b737f50a1badc866318f01eff415889bec32c231b071641e`。每阶段末记录128个VAL样本的目标函数，无优化器更新、无TEST选权；固定最终40000步，没有best.pt。训练器按成功更新计数，AMP重试/零梯度跳过不冒充有效步。

保存位置：`工作目录/runs/A/`、`runs/B/`，包括 `resume.pt`、`previous.pt`、完成后的 `final.pt`、`steps.jsonl`、`validation.jsonl`、状态和完成记录。续训命令：

```powershell
python fusionv8.py train --work-dir "F:\project\session_2\runs\fusionv8_new" --route AB --resume
```

若要主动暂停，在工作目录或相应 `runs/A/`、`runs/B/` 下创建 `pause.request`，训练器在边界保存并停下。确认继续时由操作者移除对应pause文件，再使用 `--resume`；脚本不会自行移除pause文件。迁移已开始的训练时需保留工作目录绝对路径、数据路径和mtime，否则原身份/数据清单会拒绝恢复。模型包本身也须保持在该工作目录记录的路径。

## 使用本包已训练权重推理并导出MP4

无需重训，直接使用 `weights/A/final.pt` 和 `weights/B/final.pt`。输出目录必须是新的；默认保留全部帧、原分辨率，不抽帧、不缩图。以下会生成22场景×2策略×5视频=220个MP4，报告和临时文件写入输出目录旁边的 `test_mp4_reports`，视频目录只放MP4。

```powershell
python fusionv8.py infer --route both --output "F:\project\session_2\test_mp4" --real-root "F:\project\session_2\given_dataset\processed_just_one" --h5-root "F:\project\session_2\第二阶段数据集_h5_v2\packages" --h5-root "F:\project\session_2\第二阶段数据集_h5_added_20261106\packages"
```

只导出某个TEST场景时在上述命令后加 `--scene "mis20s1/645x/scene1"`，或如 `--scene "synthetic_motion/sc635hai/HoneyBee_541_570"`，可重复指定。当前统一入口仍要求全部TEST输入可发现：20个TEST HDF5和2个真实TEST场景；不需要TRAIN HDF5。`--max-frames 1`只用于快速预览，会明确记录为非完整导出。`--device cpu`可在无GPU时推理，速度明显更慢。

用自己新训好的权重时，命令改为：

```powershell
python fusionv8.py infer --work-dir "F:\project\session_2\runs\fusionv8_new" --route both --output "F:\project\session_2\test_mp4_new"
```

此时自动使用工作目录绑定的数据路径、划分及 `runs/A|B/final.pt`。只导出某策略可用 `--route A` 或 `--route B`。已有输出/临时目录不会被覆盖；失败保留诊断报告，重跑使用新输出名。

每个场景五个文件：`originalRAW.mp4`、`2DNR.mp4`、`3DNR.mp4`、`fusion.mp4`、`compare_4panel.mp4`。四联为左上RAW、右上2DNR、左下3DNR、右下融合，每格原分辨率，整幅宽高各为原图2倍。H.264/libx264 CRF18、yuv420p，无音频；真实30fps、仿真10fps是既定显示约定。RAW MP4是Bayer RAW显影预览，不是RAW数据容器。所有视图使用同一冻结ISP、WB与场景固定scale。先尝试全帧，只有CUDA OOM才采用原推理函数的重叠分块，不改变模型、不调整分辨率。

模型只接收RAW/2DNR/3DNR证据，不生成传统2DNR/3DNR本身；这两类视频来自数据中已有算子输出。仿真clean只用于训练目标，不进入模型推理输入。

## Python接口

`engine/model.py`导出 `FGRFv8`。`engine/inference.py`导出 `EvidenceLoader` 和 `infer_packed`，底层可用于训练/TEST之外的、已经正确标定的输入。模型输入不是普通RGB，不能把JPEG直接传入。示例接口在 `examples/infer_api.py`，列出数据形状与必需元信息；自定义场景的标定、位移、噪声rho、sensor_id需要与模型约定一致。

## 权重与复现边界

- A final SHA256：`f114eb8199b32dd583a0637034ed26658339104528ba8548a8257dfee19db94e`
- B final SHA256：`caa88b5fa98e65998ee22a415ace9724d448ed9ff4d72d316424363e16e9783d`
- `frozen/`维持服务器原字节；`engine/`只调整文件系统兼容、路径allowlist、预检依赖位置与运行入口。核心模型、损失、数据采样、归一化、精度和课程不变。新工作目录会建立自身身份，不冒充原冻结训练身份。
- CityAlley仅是用户接受的准静态；mis20s1/sc635hai仿真存在proxy/借用算子和3DNR VDF限制。原 `frozen/MODEL_SELECTION.json` 中限制继续有效。同源视频片段不宣称源视频层面的独立测试，工程验证不等于效果实验证据，也不等于空外部库清单的“85库重验”。
- 本次整理不重新执行40000步训练。实际做过的验证以 `PACKAGE_VERIFICATION.json` 为准，原正式训练完成证据见 `frozen/reports/FINAL_TRAINING_AUDIT.json`。
