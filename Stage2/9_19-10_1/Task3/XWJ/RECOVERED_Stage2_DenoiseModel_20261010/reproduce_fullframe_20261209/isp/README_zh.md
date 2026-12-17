# matrix65 精细 ISP：按场景固定曝光，原始 RGB 合并均值约 100

这是最近一次连续 120 帧交付实际使用的 ISP 的独立版本。输入是已经存在的原始或融合 Bayer RAW，输出为无损 PNG。不需要 V8 权重、PyTorch、CUDA 或原工程目录；Windows/Linux CPU 均可使用。此包不执行 V8 推理，也不包含额外去噪。此前的模型边界修复属于推理侧，使用修复后的 fused RAW 作为输入即可。

## 快速安装

建议 Python 3.10 或更新版本，进入解压目录运行：

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe selftest.py
~~~

Linux 使用 .venv/bin/python 替换上述解释器路径。需要尽量复现已交付像素时，用 requirements-reproduce.txt 安装原交付 NumPy 2.0.1 / opencv-python 5.0.0.93。不同 OpenCV、NumPy 版本或平台须重新检查数值一致性。

## 复用 17 个已交付场景的参数

configs/delivered_17scenes.json 含四传感器 17 个场景的尺寸、RAW 黑白电平、白平衡、固定预缩放、120 帧编号以及已拟合曝光倍率。输入根目录应具有原交付目录结构。

~~~powershell
python isp_cli.py validate --config configs/delivered_17scenes.json --input-root "D:\data\real_scene_contiguous120_A_matrix65_fine_20261206"
python isp_cli.py render --config configs/delivered_17scenes.json --input-root "D:\data\real_scene_contiguous120_A_matrix65_fine_20261206" --output-root "D:\results\isp_render"
~~~

用 --scene "mis20s1/1000x/scene1" 可只处理一个场景，重复该参数可选择多个。输出目录必须是新目录且与输入目录树分离，防止覆盖原始数据。默认只生成 RGB PNG 和根目录的配置、统计报告；添加 --copy-raw 将输入 RAW 原样复制到对应 RAW 子目录并校验 SHA256。

## 给新数据重新拟合亮度

复制 configs/new_scene_template.json，填写自己的数据参数与全部待处理帧编号。模板参数只是示例，不能视为其他相机的校准值。新数据不要直接套用 17 场景的旧曝光倍率。一次完成拟合及输出：

~~~powershell
python isp_cli.py run --config configs/my_scenes.json --input-root "D:\data" --fitted-config "D:\results\exposures.json" --output-root "D:\results\new_render" --copy-raw
~~~

也可以先 fit 保存新曝光配置，再用 render：

~~~powershell
python isp_cli.py fit --config configs/my_scenes.json --input-root "D:\data" --fitted-config "D:\results\exposures.json"
python isp_cli.py render --config "D:\results\exposures.json" --input-root "D:\data" --output-root "D:\results\new_render"
~~~

拟合配置路径必须是新的、位于输入树之外的文件。运行前会检查所配置的每个 RAW 文件及大小；不会自动增删帧或重新选择场景。120 帧并非算法限制，indices 可列出其他数量。每场景应使用相同尺寸，roles 可仅保留 orginal，或同时提供 fused；配对方法使用完全相同的帧编号。文件名模板以 {index:04d} 插入编号，分隔符统一写 /。

## 参数含义与输入格式

- scene：相对输入根目录的场景路径，例如 mis20s1/1000x/scene1。
- width、height：Bayer mosaic 原始宽高，必须为偶数。
- raw.shift：uint16 容器的位对齐；低 12 位为 0，高 12 位为 4。
- raw.black、raw.white：除以 2^shift 后的黑白电平。fused 必须与 orginal 使用相同编码；若融合 RAW 格式不同，先转换，不能直接套用。
- cfa：RGGB、BGGR、GRBG、GBRG；实际交付均为 RGGB。
- wb_gains_rgb：R/G/B 线性白平衡增益。工具不自动猜测白平衡。已交付的 sc465sl/sc635hai 保留此前批准的估计值，其余保留原元数据值；wb_basis 记录来源。
- fixed_scale：原 ISP 继承的线性预缩放。新数据通常可从 1 开始，拟合器会另求曝光倍率。复现旧结果时必须保留该值。
- exposure_multiplier：场景曝光倍率，fit/run 会重新计算，render 直接复用。
- target_mean、mean_tolerance：默认 100、0.5，指原始版本整场景全部指定帧的 8 位 RGB 算术均值。
- indices：实际参与拟合和渲染的编号列表；不自动把整个目录中的其他帧加入统计。

RAW 必须为无文件头、小端 uint16、每像素一个 Bayer 值，文件大小恰为 width × height × 2 字节。不支持压缩 RAW、DNG、JPEG、RGB 平面 RAW 或带行填充 RAW 的直接输入。

## 实际处理顺序和公式

1. 黑电平与白电平归一化：m = clip((RAW / 2^shift − black)/(white − black), 0, 1)。
2. 转 uint16 后用 OpenCV Edge Aware 去马赛克得到线性 RGB。
3. 乘 RGB 白平衡增益。
4. 乘固定 matrix65，负数裁至 0，然后乘 fixed_scale。

~~~text
M65 =
[ 0.7675600   0.4648800  -0.2324400 ]
[ 0.0925600   0.8148800   0.0925600 ]
[-0.2324400   0.4648800   0.7675600 ]
~~~

这里的 65% 是此前绿/品红方向补偿矩阵的强度系数，不是将整幅图像强度乘 0.65，也不是相机标定得到的标准色彩矩阵。工具固定使用该矩阵，不会重新估计。

5. Y = 0.2126R + 0.7152G + 0.0722B；令 a = exposure_multiplier × Y，目标亮度 T = (a/(1+a))^0.8。这是暗部提亮和高光肩部压缩。
6. 按 T/Y 缩放 RGB，再沿灰轴压缩超出色域的色度，使高光各通道保持在 [0,1]：z = RGB×T/Y；t = min(1, (1−T)/max(max(z)−T, 1e−12))；RGB_out = T+t×(z−T)。全黑处保持全黑。
7. 标准分段 sRGB 编码，round(255×sRGB) 得到 uint8，写入 PNG，读回验证像素不变。输出 PNG 保存 sRGB 编码数值，不额外嵌入 ICC 配置文件。

## “均值接近 100”具体控制什么

每张输出 PNG 的 RGB_mean = 所有 R、G、B 数值之和 / (3×宽×高)；同尺寸场景的合并均值是其所有指定 orginal 帧均值的算术平均。它是 gamma 编码 RGB8 数值均值，不是线性亮度、测光值或单独 Y 通道均值。

fit 先对每个原始帧线性 RGB 按 16 像素步长、循环偏移采样，在曝光 log2 范围 [-16,24] 二分搜索 24 次；再对所有指定原始帧全分辨率复核。若误差超过 0.5，校正采样目标并重试，最多 5 次；仍失败则报错，不把未达标结果当作成功。

一个场景只拟合一次：所有帧、orginal 与 fused 均使用同一个曝光倍率。控制目标是 orginal 的合并均值 100±0.5；不保证每一帧或 fused 均值等于 100。这样保留原始与融合之间的亮度差异，避免独立自动曝光影响比较。高 ISO 提亮会放大现有噪声，本工具不声称去噪或恢复饱和细节。

## 目录和文件

~~~text
isp_core.py                       ISP 像素计算
isp_cli.py                        参数检查、场景曝光拟合、批量渲染、统计
selftest.py                       无外部数据的通道顺序/色调/CLI 测试
configs/delivered_17scenes.json    既有 17 场景的完整参数和曝光
configs/new_scene_template.json   新数据配置示例
requirements.txt                 常规运行依赖
requirements-reproduce.txt       原交付运行版本
VALIDATION.json                  本包在真实数据上的复现与拟合验证
NOTICE.txt                       上游来源与第三方声明
SHA256SUMS.json                   包内文件校验清单
~~~

输出结构（保留原 orginal 拼写）：

~~~text
output/
  sensor/gain/scene/
    RGB/orginal/frame_0040_original.png
    RGB/fused/frame_0040_fused.png
    RAW/orginal/frame_0040_original.RAW    # 仅 --copy-raw
    RAW/fused/frame_0040_fused.RAW        # 仅 --copy-raw
  RGB_MEANS.csv
  PROCESSING_REPORT.json
  CONFIG_USED.json
~~~

说明和 JSON/CSV 报告集中放输出根，场景内只放图像。fit 会读取整场景全部指定 orginal 帧，内存主要是单帧全尺寸线性 RGB 加稀疏样本；不会把全部完整帧同时存入内存。渲染采用单帧 CPU 处理。失败保留已生成结果方便检查；更换新输出目录重新执行。

## 验证范围

参见 VALIDATION.json，区分真实文件像素复现、重新拟合与合成数据测试；不将抽查声称为全 4080 张 PNG 的逐像素重算。原交付整体检查与本次工具抽查是不同证据。分享时发送整个 ZIP，接收者安装依赖并按自己的 RAW 元数据编辑配置即可。
