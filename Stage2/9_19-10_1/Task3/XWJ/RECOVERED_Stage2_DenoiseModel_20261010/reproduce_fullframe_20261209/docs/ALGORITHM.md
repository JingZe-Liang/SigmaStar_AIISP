# 全图多帧推理的固定算法

本说明对应 2026-12-08 固定的空间算法 `company_fullframe_phase4_v1`，以及随后交付的公司 19 个高 ISO 场景结果。下载权重为 `B_motion_balanced` 本轮追加训练 500 步的检查点，推理严格加载 `checkpoint["ema"]`。空间算法的选择、模型权重的选择和 ISP 的选择分别记录，不混用不同实验的结果。

代码入口是 [infer.py](../infer.py)；模型构造及 EMA 加载见 [model_loader.py](../model_loader.py)，完整空间域调度见 [runtime/inference.py](../runtime/inference.py)。命令行使用方法见[复现说明](../README.md)。

## 1. RAW 输入及模型归一化

原始流为小端 `uint16`、RGGB Bayer。帧号从 0 开始；每帧字节数为 `height * width * 2`。输入 RAW 导出时保留源字节，不经过反归一化或重新量化。

模型输入形状为 `float32 [8, 4, H, W]`，通道顺序固定为 `R/Gr/Gb/B`：

```text
R  = raw[0::2, 0::2]    Gr = raw[0::2, 1::2]
Gb = raw[1::2, 0::2]    B  = raw[1::2, 1::2]
```

对源代码值 `q`、场景位移 `s` 和模型通道黑电平 `b_c`：

$$x_c = \operatorname{clip}_{[0,1]}\left(\frac{q_c / 2^s - b_c}{4095-b_c}\right).$$

本批 MIS20S1 的 `s=4`；SC465SL 场景中存在 `s=0` 和 `s=4`，使用各场景配置，不统一右移 4 位。模型黑电平为四通道数值，与 ISP 的显示黑电平独立保存。

## 2. 尺寸适配

[runtime/company_phase4_padding.py](../runtime/company_phase4_padding.py) 先对 packed RAW 的下侧、右侧按 CFA 通道分别做 reflect 补边，将 `H/W` 补到最小的 8 的倍数。原像素的左上坐标不变，不缩放、不交换 CFA 通道；模型输出在四相位平均后回裁到原尺寸。

- MIS20S1：原 RAW `1920×1080`，packed `540×960`，先补为 `544×960`；四相位完整画布为 `560×976`。
- SC465SL：原 RAW `2560×1440`，packed `720×1280`，无需尺寸适配；四相位完整画布为 `736×1296`。

这里的尺寸顺序除明确标注的 RAW 宽×高外，均为高×宽。补边发生在 packed 通道上，不直接在 Bayer 马赛克上随意补行列。

## 3. 四相位完整空间域预测

核心计算见 [runtime/fullframe_phase4.py](../runtime/fullframe_phase4.py)。对尺寸适配后的输入 `X`，按照 `p=0,2,4,6` 的顺序执行：

1. 各 CFA 通道 reflect 补边：上、左为 `8+p`；下、右为 `8-p`。四次输入画布始终是 `H+16, W+16`。
2. 在整个补边画布上运行一次模型 `F`，保留原注意力窗口、位置编码、shift mask 和原生 padding 语义。
3. 将完整输出从 `(8+p, 8+p)` 起回裁到相同的 `H×W` 支持范围。
4. 每相位的**未截断 float32** 输出乘 `float32(0.25)`，按上述顺序累加。

记补边操作为 `P_p`、对应回裁为 `C_p`：

$$Y_b = \frac14\sum_{p\in(0,2,4,6)} C_p\!\left(F(P_p(X_b))\right).$$

代码按顺序进行 float32 乘加，不能替换为逐相位 `clip`、整数 RAW 平均或 RGB 平均。四相位都预测完整图像，不是四块图像的拼接。处理网格纹的依据及效果边界见 [GRID_ARTIFACTS.md](GRID_ARTIFACTS.md)。

## 4. 连续邻帧与时间重叠平均

本批默认输出源帧 `40–139`，共 100 帧。模型仍使用相邻帧融合：每次输入连续 8 帧，窗口起点为 `36,40,44,...,136`，时间步长为 4，因此读取的源上下文为 `36–143`。这不是只把单帧送入模型，也不是旧实验中的隔 5 帧采样。

窗口内部的时间权重固定为：

```text
a = [1, 2, 3, 4, 4, 3, 2, 1]
```

对输出帧 `t`，以包含它的窗口起点集合 `B_t` 做平均：

$$Z_t = \sum_{b\in B_t}\operatorname{float32}\left(\frac{a_{t-b}}{\sum_{j\in B_t} a_{t-j}}\right)Y_b[t-b].$$

默认 100 帧中的每帧均由两个窗口覆盖，权重和恒为 5。贡献按窗口起点升序进行 float32 累加。必须等全部覆盖该帧的窗口完成后才导出；不对每个时间窗口单独截断。

## 5. RAW 量化和 RGB 导出

完成空间及时间融合后，对 `Z_t` 做一次 `[0,1]` 截断，按各 CFA 通道黑电平反归一化：

$$d_{t,c} = \operatorname{clip}_{[0,1]}(Z_{t,c})(4095-b_c)+b_c.$$

将四通道重新排回 RGGB，使用 NumPy `round`（半值取偶）舍入、限制在 `0–4095`、转换为小端 `uint16`，再左移该场景的 `s` 位。保存的是单帧 RAW，不是带头文件的 TIFF/DNG。

RGB 由**重新读取已保存的对应 RAW**经过随包附带的原 ISP 产生，输出原分辨率 8-bit PNG。不能用未量化的浮点输出替代该 RAW，再把渲染结果称为与保存 RAW 对应的 RGB。

本批使用 `matrix65_fine_mean100_v1` ISP。每场景只用该场景第 40–139 帧的 100 份 input RAW 拟合一次曝光增益，使 input RGB8 全帧均值接近 100（容差 0.5）；该增益由同场景全部帧和 input/denoised 共同使用。黑电平、白平衡和固定尺度来自配置。本 CLI 即使指定 `--count 2` 等短输出范围，也保持原 100 张 input 的曝光基准，不改成只用两张拟合。如果自行修改用于拟合的帧段，则 RGB 不应再与原批次要求逐像素一致。

## 6. 执行调度和可复现精度

CLI 默认按场景配置恢复历史交付的调度：首场景 `04__mis20s1__darkroom__iso_064588__capture` 使用 `reference_offload`，其余 18 个场景使用 `resident_v3`。指定 `--engine` 可显式覆盖场景选择；仅调用 `runtime.inference.infer_video` 时，其 Python API 默认值为 `resident_v3`。

`resident_v3` 使用交付时的 [GPU V3 调度](../runtime/fast_fullframe_gpu_v3.py)：完整特征大部分驻留 GPU，原生注意力窗口按批计算，部分 skip 保存在 CPU；整数索引及复制优化避免重复生成完整中间缓冲。默认 `window_batch=128`、`row_batch=65536`、CUDA 分配上限 21 GiB。

`reference_offload` 调用 [fullframe_phase4.infer_with_model](../runtime/fullframe_phase4.py)，使用原始 CPU 特征卸载、GPU 窗口与 leaf 分批计算。固定 `window_batch=128`、`row_batch=65536`、CUDA 分配上限 4 GiB；每次完整前向开始至少需 38 GiB 可用主机内存，运行中保留至少 8 GiB。两种调度都只按模型内部运算分批，不将原图分成独立外部 patch 推理。

模型和中间预测使用 FP32；关闭 autocast 和矩阵乘法 TF32，保留 `cudnn.allow_tf32=True`，关闭 cuDNN benchmark。四相位相当于四次完整模型前向，不因显存分批而减少模型的空间输入范围。

两种调度具有相同算法，但**不是逐位相同的数值实现**。显式指定 `--engine resident_v3` 重跑首场景是算法复现，不保证与原首场景的 RAW / PNG 字节相同。2026-12-08 的公司样本调度对照验收为：

| 对照范围 | 最大绝对差，12-bit DN | 平均绝对差，12-bit DN |
| --- | ---: | ---: |
| MIS20S1 连续源帧 36–43，四相位平均 | 0.126448 | 0.001572 |
| SC465SL 连续源帧 36–43，仅 phase 0 | 0.246224 | 0.002583 |

SC 这一份直接数值对照只覆盖 phase 0，不能写成四相位逐像素核验。上述是调度验收，不是去噪质量提升；RAW 舍入和 ISP 中的离散分支会使少量 RGB 差异大于线性浮点误差。

本次导出的单窗口移植回归另见 [validation/mis20s1_full_window_v3.json](../validation/mis20s1_full_window_v3.json)：MIS20S1 / ISO64588 源帧 36–43，四个完整空间相位，导出 V3 预测与同引擎保存参考的 float32 逐像素差为 0。它验证这一个完整窗口的移植一致性，不包含 RAW 量化 / ISP，也不把跨引擎对照提升为逐位一致。

跨 PyTorch、CUDA、cuDNN 或 OpenCV 版本也不能仅凭相同随机种子保证 PNG 字节相同。精确复现应保留权重 SHA256、代码锁、依赖版本、完整场景参数、输入字节及输出 manifest。
