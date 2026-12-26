# SimpleTouch for Isaac Sim 5.1 · F3

**F3 研究分支**　[单机四卡或八卡](f3/README.md)支持 H20、H100。[双机部署指南](f3/HUB.md)说明如何在两台八卡机器并行跑对照，并通过私有 Hugging Face 仓库交换数据与结果。使用 S0 导出权重，比较动作条件提前进入注意力与晚期 FiLM。以下为基础模型的训练及仿真说明。

SimpleTouch Fast training and closed-loop evaluation for **UniVTAC Insert Hole** on Isaac Sim 5.1.

面向单臂插孔任务的非官方复现与适配。仓库提供固定版本补丁、50 条示范的数据准备流程、四卡训练入口和独立闭环评测工具。默认环境为 Linux、NVIDIA 580 系列驱动、Isaac Sim 5.1.0 和 Isaac Lab 2.3.0。

[训练指南](docs/TRAINING.md) · [仿真与评测](docs/EVALUATION.md) · [实验记录](docs/RESULTS.md) · [来源与许可](NOTICE.md)

## 这个版本做了什么

| 环节 | 适配内容 |
|---|---|
| 数据 | 固定 UniVTAC 的 5.1 示范版本和训练划分，保留每个物理时间戳。为双指字段创建 HDF5 硬链接，避免重新编码图像 |
| 模型 | 从通用 π0.5 初始化，使用冻结的 T3-large 和 SimpleTouch Fast 触觉专家。单独注册 5.1 插孔任务的双指归一化统计 |
| 仿真 | 修正 Isaac Lab Fabric 相机位姿索引、cuRobo 与 Warp 的接口、UIPC 的 JSON 类型转换 |
| 控制 | 每块预测 50 条八维目标，执行前 25 条后重新观测。记录双指时钟、延迟读取的相机帧、九维联动回读和规划失败 |
| 复核 | 将每次查询的实际输入、流匹配噪声、动作块和逐步记录放入独立目录。评测未完成时不输出整组成功率 |

策略输入为头部 RGB、左右触觉 RGB、八维关节状态和任务文本。腕部相机用于运行时核验，不作为本任务的策略输入。

## 从这里开始

从仓库根目录执行。第一条命令仅依赖 Python 3.11 标准库。第二、三条命令获取固定版本的策略源码并打印训练参数，不会启动训练。

```bash
python3 -m unittest discover -s tests -v
bash tools/bootstrap.sh policy
bash training/run.sh dry-run
```

- **准备训练**　按[训练指南](docs/TRAINING.md)取得数据和基础模型。建议单机 4 × H100 80 GB。纯训练不需要安装仿真器。
- **准备仿真**　按[评测指南](docs/EVALUATION.md)建立单独环境。使用支持 RTX 的显卡和 580.95.05 驱动。先检查时钟和像素，再运行独立评测。
- **只看实验结果**　已有一次 20,000 步训练和权重导出记录。闭环评测尚未完成，详见[统计口径](docs/RESULTS.md)。

默认工作目录是仓库下的 `.work/`。也可在第一次执行前将 `S0_WORK` 设为独立、可写的绝对路径。模型权重、原始数据、缓存和运行回执均不随仓库分发。评测需要自行训练并导出匹配的检查点，或使用已有的同配置导出包。

## 训练记录

![Insert Hole 训练曲线，每 100 步取均值，纵轴为对数刻度](docs/training-loss.png)

蓝线为总训练损失，绿色为动作损失，橙色为两者差值所估算的触觉损失贡献。[下载每 100 步的统计](docs/training-100step.csv)。训练损失不能衡量未见起点的插入成功率或受扰后的恢复能力。

## 代码导航

| 目录 | 内容 |
|---|---|
| [patches](patches/) | SimpleTouch、UniVTAC、Isaac Lab 和 cuRobo 的最小差异 |
| [configs](configs/) | 数据版本、数据划分、模型配置、归一化与源码摘要 |
| [training](training/) | 下载、转换、T3 缓存、训练预检、FSDP 训练与导出 |
| [evaluation](evaluation/) | 单机推理服务、闭环控制、传感器核验、独立清单和离线回归测试 |
| [tools](tools/) | 上游准备、原生扩展构建、统计检查和结果汇总 |

本仓库只覆盖 `insert_hole` 正常插入基线。上游代码和第三方资源的许可见 [NOTICE](NOTICE.md)。
