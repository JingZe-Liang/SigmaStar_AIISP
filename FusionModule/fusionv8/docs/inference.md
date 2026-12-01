# 输入与推理

[返回首页](../README.md)

## 安装环境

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

## 数据组织与标定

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

| 数据 | TRAIN / VAL / TEST | 说明 |
| --- | --- | --- |
| CityAlley准静态 | 32 / 4 / 4包 | 16/2/2源片段×2传感器；存在整体缓动，不是严格静止 |
| 运动仿真 | 132 / 16 / 16包 | 41/5/5源片段；整段、同段各传感器绑定划分，80/10/10作整段取整 |
| 真实数据 | 14 / 1 / 2场景 | A/B相同划分 |

真实VAL：`mis20s1/1000x/scene2`。真实TEST：`mis20s1/645x/scene1`、`sc450ai/804x/scene1`。完整划分在 `frozen/splits.json`。TEST合计22个传感器场景，每策略942帧；不能用于训练或选择权重。

## 使用已训练权重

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
