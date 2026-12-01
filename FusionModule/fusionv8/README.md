# FGRFv8：RAW域去噪融合

FGRFv8融合当前帧的2DNR、3DNR与前后邻帧信息，输出当前时刻的融合RAW。输入采用打包后的RGGB四通道，模型参数量为 **4,929,100（约493万）**。

**A是报告采用的模型。** A先用静态／准静态与动态仿真数据预训练，再用真实数据微调；B是同结构的纯真实训练对照。两者均完成40,000次更新。

## 权重下载

- **采用模型：[A/final.pt](weights/A/final.pt)**，约18.85 MiB。
- 对照模型：[B/final.pt](weights/B/final.pt)，约18.84 MiB。
- [A/B训练区别、校验值与加载说明](weights/README.md)。

文件链接指向包内现有权重；GitHub下载地址在目录上传后确定。

## 安装与完整性检查

使用Python 3.10或更新版本。依赖版本保存在两个requirements文件中，原训练环境记录见 [environment_recorded.json](environment_recorded.json)。

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell使用：.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-torch-cu128.txt
python -m pip install -r requirements.txt
python fusionv8.py verify
python fusionv8.py doctor
```

## 使用A模型推理

将尖括号内的路径替换为自己的数据和输出目录。输出目录使用新目录。

```bash
python fusionv8.py infer --route A --real-root "<REAL_ROOT>" --h5-root "<STATIC_H5_ROOT>" --h5-root "<ADDED_H5_ROOT>" --output "<OUTPUT_DIR>"
```

统一导出入口读取冻结划分内的测试输入。单个场景选择、数据范围和CPU用法见[输入与推理说明](docs/inference.md)。自定义输入可使用 [Python接口示例](examples/infer_api.py)。

## 目录

| 目录／文件 | 内容 |
| --- | --- |
| `fusionv8.py` | 环境检查、数据准备、训练和推理的统一入口 |
| `engine/` | 网络、配准、运动保护、损失、数据读取和推理 |
| `tools/` | 路径迁移、环境检查、数据预检与视频导出 |
| `examples/` | Python调用示例 |
| `weights/` | A/B最终权重、身份信息和校验清单 |
| `docs/` | 推理、训练与逐文件说明 |
| `frozen/` | 原始配置、数据划分、训练完成记录及权重副本 |
| `verification/` | 已有验证证据与原打包记录 |
| `PACKAGE_MANIFEST.json` | 当前包的文件校验清单 |
| `PACKAGE_VERIFICATION.json` | 本次结构整理的检查结果 |

## 进一步阅读

- [输入与推理](docs/inference.md)：安装、RAW标定、命令与视频布局。
- [训练与复现](docs/training.md)：阶段预算、学习率、损失入口与续训。
- [逐文件说明](docs/file_guide.md)：模块关系和各文件用途，路径相对包根目录。
- [整理变更](ORGANIZATION_CHANGES.json)：本次结构调整及原始文件保留情况。

大型RAW/HDF5数据另行下载，新训练写入独立工作目录。运行代码仍使用原有文件布局，所有模型代码、配置和权重保留原字节。
