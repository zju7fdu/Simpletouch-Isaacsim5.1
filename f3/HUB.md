# F3 双机八卡部署与私有 Hugging Face 数据流

推荐两台各 8 张 H20 96 GB 的机器。每台各有一个独立目录，各自执行单机 torchrun。两机可以只通过 Hugging Face Hub 交换文件。无需节点互信、共享目录、hostfile、跨机 NCCL、运行中的 Ray 集群或 Isaac Sim。训练和评测定义见[实验说明](README.md)。

|阶段|节点 A|节点 B|检查点|
|---|---|---|---|
|准备|下载锁定输入，运行 CPU 验收|同左|相同 Git 提交、输入提交、运行 ID、卡数|
|主实验|pair-a，S0 零更新评测及 late 43 步|pair-b，early 43 步|各自在真实 GPU 零更新检查通过后训练，完成后上传|
|主汇总|collect，拉取缺项并生成报告|等待|两组的完整签名和文件校验一致才生成 main|
|可选对照|control-a，time 43 步|control-b，action_only 43 步|需已生成 main 并另行决定启动|
|完整汇总|finish|等待|生成 full，Hub 保留先前的 main|

每种训练都从同一 S0 初始化。late 使用后置 FiLM，early 将真实动作条件提前送进触觉注意力。全局每步两个分叉共八个窗口，动作教师 RR 只分给 rank 0、4，所有进程参与梯度求和。动作损失除以 2，触觉损失除以 8。每组遍历 344 个窗口。把单组扩展到 16 或 24 个进程会改变样本分配或留下空进程。脚本限定每个进程组 4 或 8 张卡。机器数量不改变单组训练预算。

## 运行前

- 每台建议 Linux x86_64，主机内存 256 GiB 以上，独立本地工作盘空余约 150 GiB。保留目录直至上传与汇总通过。每组最终专家文件约 1.61 GiB，优化器断点约 9.64 GiB，切换断点需要临时保存两份。8 卡不会把模型参数分片。
- Git、Bash、flock、GNU coreutils、Python 3.11 含 venv 或 uv，驱动支持 PyTorch 2.7.0 的 CUDA 12.8 构建。能访问 GitHub、PyPI、PyTorch 和官方 Hugging Face。运行期间需要本机回环通信。准备后程序检查单卡可用显存大于 40 GiB、剩余工作盘大于 40 GiB。此门槛无法预测实测峰值。
- 只在有授权的私有空间发布。两个名称为 `<HF_OWNER>/SimpleTouch-F3-inputs`（dataset）和 `<HF_OWNER>/SimpleTouch-F3-runs`（model）。本地发布者可先手动创建两个私有仓库，或允许发布命令首次创建。服务器使用仅可读输入、可读写结果的[细粒度令牌](https://huggingface.co/docs/hub/security-tokens)。请通过作业系统注入 HF_TOKEN，或在各自终端中安全输入。禁止将令牌写入脚本、Git 或命令历史。避免开启 shell 跟踪。
- 可准备至少约 25 GiB 可用私有 Hub 存储，并另留版本与重传余量。两台下载同一份输入合计约 31.85 GiB，另计依赖和结果文件。配额、网络访问与令牌范围须在实际账号检查。
- 使用两个互相独立的目录，特别是两节点共享 HOME 时。在同一台机器查看 `nvidia-smi -L` 和 `nvidia-smi topo -m`，两台均核对八张同型号整卡和机内互联。由调度器选卡。只使用已分配设备。

## 1　持有原始输入的本地机器

在仓库根目录执行。第一条只核验，首次可能安装独立的 Hub 客户端。为发布者提供已有的 Python 3.11 环境时，F3_HUB_PY 应指向装有 huggingface_hub 0.36.2 和 hf-xet 1.8.2 的解释器。

```bash
bash f3/cloud.sh verify-inputs /absolute/path/to/inputs
```

**下面才开始外部写入**。确认要发布后再执行。若本地有有效的 Hub 登录，可沿用该登录。

```bash
export HF_OWNER=your_namespace
bash f3/cloud.sh publish-inputs /absolute/path/to/inputs
```

目录应恰好含 184 个文件共 17,099,738,967 字节，包括 S0 第 20,000 步导出、T3、分词器、训练和开发记录。程序核对全部路径与 SHA-256 清单总摘要。只发布这些输入及 INPUTS.sha256，清单最后提交。记录程序打印的两行 export，在两台机器粘贴同一份。代码提交必须已在远端 f3 分支上可取。

## 2　两个终端分别准备

先在每台服务器选择工作盘父目录，并粘贴上一步输出的 export。两台机器使用同一个新的 F3_RUN。下例各建一个目录。共享文件系统内分别指定 NODE=a 和 NODE=b。

```bash
set -euo pipefail
export F3_RUN=hole-f3-01
NODE=a                 # B 上改为 b
: "${F3_CODE:?}" "${F3_INPUT_REV:?}" "${HF_OWNER:?}"
git clone --branch f3 --single-branch https://github.com/zju7fdu/Simpletouch-Isaacsim5.1.git "F3-$F3_RUN-$NODE"
cd "F3-$F3_RUN-$NODE"
git checkout --detach "$F3_CODE"
test "$(git rev-parse HEAD)" = "$F3_CODE"
nvidia-smi -L
nvidia-smi topo -m
df -h .
free -h
if [[ -z ${HF_TOKEN:-} ]]; then
    read -rsp 'Hugging Face token: ' HF_TOKEN
    echo
    export HF_TOKEN
fi
ST_GPUS=8 bash f3/cloud.sh prepare
```

prepare 按[完整的 Hub 提交号下载](https://huggingface.co/docs/huggingface_hub/guides/download)，逐文件校验再安装训练环境，锁定上游 SimpleTouch 版本和补丁，运行离线审计与合成测试。失败后保留当前目录，排除故障再运行 prepare。配置保存于 .work/job.json，不含令牌。后续在对应目录使用同一分配和令牌，cloud.sh 默认 8 卡，run.sh 默认 4 卡。

## 3　两台并行，成功后只在一台汇总

A 节点执行

```bash
bash f3/cloud.sh pair-a
```

B 节点执行

```bash
bash f3/cloud.sh pair-b
```

这两条会先在私有结果仓库写入运行身份和组占用记录，检查写入权限。随后每台各自运行真实 GPU 预检及训练。子进程移除环境中的 HF_TOKEN 并设置 HF_HUB_OFFLINE。每台成功时输出带提交号的 receipt.json 路径。**两边都成功之后**仅在 A 节点执行

```bash
bash f3/cloud.sh collect
cat results/REPORT.md
```

汇总只需 CPU。下载并校验另一台的结果，验证全套哈希及训练步数，按相同起点重新计算配对统计，不对两台的平均值直接相减。查看第 10 步七臂双向正确率、交换间隔、生成误差，再看恢复七臂、偏航 J1 和首跳保护。开发集仅 12 个初态，单种子离线结果不能证明闭环成功率上升。

## 4　可选的独立对照

在主报告确认后，若决定额外分配两组各 43 步，A 运行 `bash f3/cloud.sh control-a`，B 运行 `bash f3/cloud.sh control-b`。两者均需主报告及其引用的两份回执。全部完成后在 A 执行 `bash f3/cloud.sh finish`。time 隐去命令只保留时间，action_only 去除未来触觉损失。两者均从 S0 开始。不会自动启动这些对照或扩训。

## 结果与故障恢复

- 私有模型仓库的 `runs/<F3_RUN>/<role>/` 包含各卡预检、审计、代码清单以及各组 complete.json 引用的全部文件。训练组含 experts.pt、训练历史、参数变化、预测与评测明细。每组 receipt.json 最后发布。main 和 full 分别包含 REPORT.md、comparison.json、windows.csv、edges.csv、generated_edges.csv、yaw.csv 和对应回执。完整报告会更新本地 results/，先前主报告仍保留在 Hub。
- 单次训练中断时在**同一目录**重跑相同角色命令。第 1、10、20、30、40、43 步保存本地恢复点。原始日志、优化器断点和环境文件留在本机，Hub 只接收白名单导出。保留 .work、results 和原工作盘，直至核对全部结果。丢失整个目录后不能靠导出权重无损续训。
- 本地训练已完成但上传失败时用 `bash f3/cloud.sh send pair-a` 或替换为对应角色。上传相同内容可重试，内容冲突时停止。汇总失败重跑 collect 或 finish。输入中断则原目录重跑 publish-inputs 或 prepare。不要删除有争议的回执来重启。
- 每步日志 update_seconds 只计当步前后向与优化。估算时取稳定阶段的中位数乘剩余步数，再另计评测、断点及传输。complete.json 的 elapsed_seconds 与 peak_bytes 提供实际本次端点计时和跨卡最大 allocated、reserved 字节。恢复前的时间须另计。主阶段耗时取两机并行耗时的最大值，再加汇总。
