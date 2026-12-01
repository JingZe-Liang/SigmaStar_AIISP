# 训练与复现

[返回首页](../README.md)

输入格式和标定见[推理说明](inference.md)。配置和划分分别保存在 [config.json](../frozen/config.json) 与 [splits.json](../frozen/splits.json)；以下说明依据归档配置。

以下命令使用占位路径，执行前替换为实际路径。`--work-dir`必须是不存在的新目录，准备命令不会启动训练。数据映射、阶段、损失、权重、精度、采样均固定继承本轮正式方案。

```powershell
python fusionv8.py prepare --work-dir "F:\project\session_2\runs\fusionv8_new" --real-root "F:\project\session_2\given_dataset\processed_just_one" --h5-root "F:\project\session_2\第二阶段数据集_h5_v2\packages" --h5-root "F:\project\session_2\第二阶段数据集_h5_added_20261106\packages"
python fusionv8.py precheck --work-dir "F:\project\session_2\runs\fusionv8_new"
python fusionv8.py train --work-dir "F:\project\session_2\runs\fusionv8_new" --route AB
```

Linux/WSL使用本平台的Python环境和实际路径。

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

## 损失与实现入口

- [损失计算](../engine/texture_losses.py)
- [训练执行](../engine/training_lib.py)
- [阶段调度](../engine/train_v8.py)
- [A完成记录](../frozen/runs/A/TRAINING_COMPLETE.json)
- [B完成记录](../frozen/runs/B/TRAINING_COMPLETE.json)

## 运行条件与已有证据

- A final SHA256：`f114eb8199b32dd583a0637034ed26658339104528ba8548a8257dfee19db94e`
- B final SHA256：`caa88b5fa98e65998ee22a415ace9724d448ed9ff4d72d316424363e16e9783d`
- `frozen/`维持服务器原字节；`engine/`只调整文件系统兼容、路径allowlist、预检依赖位置与运行入口。核心模型、损失、数据采样、归一化、精度和课程不变。新工作目录会建立自身身份，不冒充原冻结训练身份。
- CityAlley仅是用户接受的准静态；mis20s1/sc635hai仿真存在proxy/借用算子和3DNR VDF限制。原 `frozen/MODEL_SELECTION.json` 中限制继续有效。同源视频片段不宣称源视频层面的独立测试，工程验证不等于效果实验证据，也不等于空外部库清单的“85库重验”。
- 本次整理不重新执行40000步训练。实际做过的验证以 `PACKAGE_VERIFICATION.json` 为准，原正式训练完成证据见 `frozen/reports/FINAL_TRAINING_AUDIT.json`。
