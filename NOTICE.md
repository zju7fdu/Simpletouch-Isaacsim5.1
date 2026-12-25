# 来源与许可

本仓库是研究用途的非官方适配，范围为 SimpleTouch Fast 在 Isaac Sim 5.1 上的 UniVTAC Insert Hole 训练与评测。感谢下列项目的作者和维护者。复现或撰写论文时，请引用各原始项目和数据集提供的文献。

| 上游与固定版本 | 使用及修改 | 随附许可 |
|---|---|---|
| [PIER-Lab/SimpleTouch](https://github.com/PIER-Lab/SimpleTouch/tree/212506b298fad7828651d34dd678fa3b97cf6fd5) | 注册双指预处理配置，适配四卡训练入口及基于 RLinf 的启动代码 | [Apache 2.0](licenses/SimpleTouch-Apache-2.0.txt) |
| [UniVTAC](https://github.com/univtac/UniVTAC/tree/371fac67917307026be8f00869fcc1b61c623a9f) | 记录联动命令、控制回读和时钟，补充随附 libuipc 的 JSON 转换 | [Apache 2.0](licenses/UniVTAC-Apache-2.0.txt) |
| [Isaac Lab 2.3.0](https://github.com/isaac-sim/IsaacLab/tree/3c6e67bb5c7ada942a6d1884ab69338f57596f77) | Fabric 相机位姿读取补丁 | [BSD 3-Clause](licenses/IsaacLab-BSD-3-Clause.txt) |
| [cuRobo](https://github.com/NVlabs/curobo/tree/ebb71702f3f70e767f40fd8e050674af0288abe8) | Warp 设备接口调用补丁 | [NVIDIA License](licenses/cuRobo-NVIDIA.txt) |

补丁以对应上游提交为基准，修改内容可在 [patches](patches/) 逐行查看。上游版权与许可保留。各上游自带的第三方模块、素材和预训练权重可能有单独许可，使用前请核对其分发条款。此处没有为仓库新增的独立代码指定统一许可证。

[Isaac Sim](https://developer.nvidia.com/isaac/sim)、[UniVTAC 示范](https://huggingface.co/datasets/byml/UniVTAC)、[OpenPI](https://github.com/Physical-Intelligence/openpi)、[FoundationTactile](https://huggingface.co/datasets/alanz-mit/FoundationTactile) 和 PaliGemma 分词器由使用者按各自条款获取。本仓库仅包含复现所需的脚本、差异、配置及汇总统计，不分发第三方模型、原始示范、仿真 SDK 或已训练的模型权重。
