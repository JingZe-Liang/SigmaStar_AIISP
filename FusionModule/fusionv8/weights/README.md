# 模型权重

A是报告采用的模型，B是同结构的纯真实训练对照。两者各有4,929,100个参数，均完成40,000次更新。

| 模型 | 训练方案 | 下载文件 | 大小 |
| --- | --- | --- | --- |
| A（采用） | 8,000次静态／准静态仿真＋8,000次动态仿真＋24,000次真实微调 | [A/final.pt](A/final.pt) | 18.85 MiB |
| B（对照） | 40,000次纯真实训练 | [B/final.pt](B/final.pt) | 18.84 MiB |

以上是包内文件链接；目录上传GitHub后，可通过文件页面的下载按钮获取。当前整理没有创建GitHub Release或公网下载地址。

## 校验

SHA-256清单：[SHA256SUMS.txt](SHA256SUMS.txt)。在包根目录执行：

```bash
python fusionv8.py verify
```

Linux/WSL也可以只校验权重：

```bash
cd weights
sha256sum -c SHA256SUMS.txt
```

| 模型 | SHA-256 |
| --- | --- |
| A | `f114eb8199b32dd583a0637034ed26658339104528ba8548a8257dfee19db94e` |
| B | `caa88b5fa98e65998ee22a415ace9724d448ed9ff4d72d316424363e16e9783d` |

结构化身份信息见 [manifest.json](manifest.json)。加载示例见 [infer_api.py](../examples/infer_api.py)。默认使用A时，给统一入口传入 `--route A`。

`frozen/runs/A/final.pt`和`frozen/runs/B/final.pt`是保留的原始归档副本，分别与上面的A/B文件逐字节相同。推理入口读取本目录下的权重。
