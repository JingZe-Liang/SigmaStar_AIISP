# B_motion_balanced EMA500 全图推理复现

本目录提供 2026-12-08/09 公司高 ISO 19 场景交付所用的模型结构、四相位全图推理引擎、场景参数和原版 ISP。下载权重后，指定公司数据根目录即可生成每帧的 input / denoised RAW 和 RGB PNG。源码不依赖原服务器的工作目录，也不需要安装原工程。

**网格纹最终处理方法是四相位全图预测平均**：保留模型内部注意力及位置编码，每次对完整空间域推理，再把四个相位的浮点预测对齐平均。它减轻部分周期纹理，仍有残余格纹。实现、原因及历史对照见 [网格纹处理说明](docs/GRID_ARTIFACTS.md)，完整数学流程见 [算法与数值约定](docs/ALGORITHM.md)。

## 1. 环境

如尚未克隆仓库，可仅检出这个复现目录，避免下载历史大体积产物：

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/JingZe-Liang/SigmaStar_AIISP.git
git -C SigmaStar_AIISP sparse-checkout init --cone
git -C SigmaStar_AIISP sparse-checkout set Stage2/9_19-10_1/Task3/XWJ/RECOVERED_Stage2_DenoiseModel_20261010/reproduce_fullframe_20261209
git -C SigmaStar_AIISP checkout main
cd SigmaStar_AIISP
```

推理入口使用 Linux、Python 3.12 和 NVIDIA CUDA GPU；运行时会读取 `/proc/meminfo`。安装与本次复现核对一致的依赖：

```bash
cd Stage2/9_19-10_1/Task3/XWJ/RECOVERED_Stage2_DenoiseModel_20261010/reproduce_fullframe_20261209
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

PyTorch / torchvision 必须安装匹配的 CUDA 版本。原模型源码保留 `torchvision` 导入，不能只装 torch。本批依赖为 NumPy 2.0.0、OpenCV 4.13.0.92；`isp/` 中的原说明和 requirements 是更早的独立 120 帧 ISP 交付记录，原样保留用于溯源，**本目录复现统一安装根目录的 `requirements.txt`**。

## 2. 下载对应权重

- [百度网盘：company_fullframe_phase4_weights_20261209](https://pan.baidu.com/s/15Nk4MHtGkXPv1yd1SZd_zQ?pwd=w6t3)，提取码：`w6t3`。
- 使用 `checkpoint_step_000500.pth`，163,947,118 字节。加载的是 `B_motion_balanced` 检查点的 `ema`，本轮追加训练 500 步。
- SHA256：`7167824da763d5f48bdceb22afaf39c67c0c44c5bbeee83bf1d34411c3a445b6`。

```bash
sha256sum /path/to/checkpoint_step_000500.pth
```

[model_loader.py](model_loader.py) 固定原模型构造参数，校验整文件和 EMA 状态摘要，并以 `strict=True` 加载。不会自动换用 step900、非 EMA 参数或其他权重。

## 3. 准备公司数据并先检查

[configs/company_19scenes.json](configs/company_19scenes.json) 已记录 19 个 MIS20S1 / SC465SL 原始 capture 高 ISO 场景、RAW 尺寸和位移、黑电平、白平衡、ISP 固定参数，以及相对源路径。`--data-root` 指向包含这些目录的数据根，而非旧推理输出目录：

```text
COMPANY_ROOT/
  02_SC465SL_darkroom18/
  04_Sigmastar_7_30/
  05_2DNR3DNR/
```

RAW 流是无文件头、小端 uint16 的连续 Bayer 帧，帧号从 0 开始。不能把 MP4、PNG、单帧 RAW 或 fused / denoised 流替代配置中的原始 capture 流。默认输出第 40–139 帧，实际读取的相邻时间上下文覆盖第 36–143 帧。

以下检查只使用 CPU，不启动推理，也不创建输出文件：

```bash
python infer.py \
  --data-root /path/to/Company_Dataset/dataset \
  --checkpoint /path/to/checkpoint_step_000500.pth \
  --output-root /path/to/reproduced_results \
  --check-only
```

检查覆盖场景配置、源文件存在及大小、模型与权重严格匹配、运行引擎锁及原 ISP 源码。源内容 SHA256 在正式运行时另行计算并绑定断点。

## 4. 先跑一个场景的少量完整帧

以下示例输出 MIS20S1 / darkroom / ISO64588 的第 40、41 帧，两帧都是完整分辨率，同时保留邻帧融合：

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --data-root /path/to/Company_Dataset/dataset \
  --checkpoint /path/to/checkpoint_step_000500.pth \
  --output-root /path/to/smoke_results \
  --scene 04__mis20s1__darkroom__iso_064588__capture \
  --start 40 --count 2 \
  --engine resident_v3
```

短测试仍用同场景第 40–139 共 100 张 input 拟合一次 ISP 曝光，input 和 denoised 共用该倍率，以保留原批次的亮度基准。输出范围不同不等于改变时间窗口或仅用两张图推理。`--scene` 可重复指定；完整场景 ID 都在配置中。

`CUDA_VISIBLE_DEVICES=0` 是示例，运行前用 `nvidia-smi` 选择空闲设备；设置可见卡后，脚本的 `--device cuda:0` 指其中第一张卡。

## 5. 复现 19 场景、每场景连续 100 帧

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --data-root /path/to/Company_Dataset/dataset \
  --checkpoint /path/to/checkpoint_step_000500.pth \
  --output-root /path/to/full_19scene_results
```

默认逐场景执行配置中记录的调度：历史交付首场景 `04__mis20s1__darkroom__iso_064588__capture` 使用 `reference_offload`，其余 18 个使用 `resident_v3`。两者采用相同的四相位完整空间域算法；CPU / GPU 算子调度有微小浮点差，不能承诺它们之间 RAW / RGB 字节相同。

| 调度 | CUDA 分配上限 | 说明 |
| --- | ---: | --- |
| `resident_v3` | 默认 21 GiB | 原生注意力窗口 batch128、token rows65536，部分 skip 特征存 CPU；适合 24 GiB 的 4090 / 3090。历史 MIS / SC 代表片段峰值约 11.1 / 19.2 GiB。 |
| `reference_offload` | 固定 4 GiB | 完整特征卸载到主机；每次前向开始至少需 38 GiB 可用主机内存，过程保留至少 8 GiB；速度较慢。 |

显式 `--engine resident_v3` 可让全部场景采用较快引擎；这是算法复现，不保证重现原首场景的 PNG 字节。`reference_offload` 固定使用原窗口 / 行 batch 与 4 GiB 上限。窗口 batch 仅是模型内部的内存调度，不是外部 patch 切图。

## 6. 输出、断点与 ISP

```text
RESULTS/
  04/mis20s1__darkroom__iso_064588__capture/
    RAW/input/*__frame_000040__input.raw
    RAW/denoised/*__frame_000040__denoised.raw
    RGB/input/*__frame_000040__input.png
    RGB/denoised/*__frame_000040__denoised.png
    ISP_CONFIG_USED.json
    manifest.json
  _cache/...
```

input RAW 保留源帧原始字节；denoised RAW 为原尺寸、原位移的小端 uint16。SC465SL 的源位移同时有 0 和 4，不能全部按左移 4 位解码。RGB 读取**实际保存的对应 RAW**，通过同一场景 ISP 参数渲染。

默认使用随包 [isp/](isp/) 内的 `matrix65_fine_mean100_v1`。12 份原文件均与交付计划中记录的 SHA256 一致，见 [ISP_SOURCES.json](ISP_SOURCES.json)。这次使用的是 matrix65 / fine tone / input100 帧均值拟合的 ISP，不应替换成早期 `ISP_traditional`。内含旧 17 场景 / 120 帧示例配置用于来源记录；本批参数与新拟合曝光由 `configs/company_19scenes.json` 和本次 `ISP_CONFIG_USED.json` 决定，不直接套用旧曝光倍率。

可用 `--isp-root /path/to/original_ISP` 指定另一份字节相同的原包；入口校验原 `isp_core.py` / `isp_cli.py` 的 SHA256。若只需 RAW，可显式传 `--raw-only`，此模式不会生成 RGB，清单会明确标为仅 RAW，不能视为四份输出交付。

中断后，用**完全相同的参数和输出目录**重跑即可复用已完成窗口缓存及场景输出。配置、权重、算法代码、输入内容、软件版本、GPU 型号和运行参数都绑定到断点；拟合后的 ISP 回执也校验内容摘要。不匹配时拒绝复用，需另选新的输出目录。缓存是未截断 FP32 预测，体积较大；不会自动删除，需按实际可用空间安排场景。

本入口只生成本地文件，不启动训练或后台服务，也不自动上传网盘。

## 7. 验证与来源

```bash
python -m pytest -q src/tests
python isp/selftest.py
```

[MODEL_RUNTIME_SOURCES.json](MODEL_RUNTIME_SOURCES.json) 记录原模型与引擎的源文件摘要及移植范围；原模型结构源码逐字节保留，运行引擎只调整路径、动态模块名称和对应锁值。`runtime/LOCK.json` 校验相对路径，整个目录可移动。第三方和原 ISP 来源声明保留在 `isp/NOTICE.txt`，模型保留原源文件头部声明。

真实公司数据的单窗口数值回归入口为 [tools/compare_window.py](tools/compare_window.py)，它将完整 8 帧四相位预测与自行保存的 `.npy` 参考比较，不上传公司数据。测试与移植验证记录放在 [validation/](validation/)。只验证过的片段、误差阈值和引擎差异均会明确记录；不将源码移植视为新的去噪质量提升实验。
