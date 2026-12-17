# XWJ 模型、权重与全图推理

## 模型代码与完整复现入口

[reproduce_fullframe_20261209](RECOVERED_Stage2_DenoiseModel_20261010/reproduce_fullframe_20261209/) 包含对应模型结构、可迁移的全图多帧推理脚本、19 场景参数、原版 ISP、依赖和使用方法。拼接网格纹采用的最终四相位全图平均方案及历史对照见 [网格纹处理说明](RECOVERED_Stage2_DenoiseModel_20261010/reproduce_fullframe_20261209/docs/GRID_ARTIFACTS.md)。

## 全图推理权重（2026-12-09）

本链接提供 `company_fullframe_phase4_100frames_20261208` 这批全图推理结果实际使用的原始检查点。

- **百度网盘下载：** [company_fullframe_phase4_weights_20261209](https://pan.baidu.com/s/15Nk4MHtGkXPv1yd1SZd_zQ?pwd=w6t3)
- **提取码：** `w6t3`
- **网盘目录：** `company_fullframe_phase4_weights_20261209/`

| 项目 | 内容 |
| --- | --- |
| 模型分组 | `B_motion_balanced` |
| 检查点 | `checkpoint_step_000500.pth` |
| 训练步数 | 本轮追加训练 500 步 |
| 实际加载参数 | `checkpoint["ema"]`（EMA 权重） |
| 文件大小 | 163,947,118 字节，约 156.35 MiB |
| 配套说明 | 网盘内的 `WEIGHT_INFO.json` |

下载后可用以下 SHA256 校验检查点文件：

```text
7167824da763d5f48bdceb22afaf39c67c0c44c5bbeee83bf1d34411c3a445b6
```

对应推理方案为 `company_fullframe_phase4_v1`：空间维进行全图推理，不做外部 patch 切块；时间维仍采用 8 帧相邻帧融合。本批处理公司数据中的 MIS20S1 和 SC465SL 高 ISO 原始 capture 场景（等效 ISO ≥ 12800），共 19 个场景，每场景输出连续第 40–139 帧。
