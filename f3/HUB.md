# F3 双机八卡部署与私有 Hugging Face 数据流

推荐两台各 8 张 H20 96 GB 的机器。每台各有一个独立目录，各自执行单机 torchrun。两机可以只通过 Hugging Face Hub 交换文件。无需节点互信、共享目录、hostfile、跨机 NCCL、运行中的 Ray 集群或 Isaac Sim。训练和评测定义见[实验说明](README.md)。

|阶段|节点 A|节点 B|检查点|
|---|---|---|---|
|准备|下载锁定输入，运行 CPU 验收|同左|相同 Git 提交、输入提交、运行 ID、卡数|
|主实验|pair-a，S0 零更新评测及 late 43 步|pair-b，early 43 步|各自在真实 GPU 零更新检查通过后训练，完成后上传|
|主汇总|任一节点检测到两份回执后自动汇总|同左|两组的完整签名和文件校验一致才生成 main|
|可选对照|control-a，time 43 步|control-b，action_only 43 步|需已生成 main 并另行决定启动|
|完整汇总|finish|等待|生成 full，Hub 保留先前的 main|

每种训练都从同一 S0 初始化。late 使用后置 FiLM，early 将真实动作条件提前送进触觉注意力。全局每步两个分叉共八个窗口，动作教师 RR 只分给 rank 0、4，所有进程参与梯度求和。动作损失除以 2，触觉损失除以 8。每组遍历 344 个窗口。把单组扩展到 16 或 24 个进程会改变样本分配或留下空进程。脚本限定每个进程组 4 或 8 张卡。机器数量不改变单组训练预算。

## 运行前

- 每台建议 Linux x86_64，主机内存 256 GiB 以上，独立本地工作盘空余约 150 GiB。保留目录直至上传与汇总通过。每组最终专家文件约 1.61 GiB，优化器断点约 9.64 GiB，切换断点需要临时保存两份。8 卡不会把模型参数分片。
- Git、Bash、flock、GNU coreutils、Python 3.11 含 venv 或 uv，驱动支持 PyTorch 2.7.0 的 CUDA 12.8 构建。能访问 GitHub、PyPI、PyTorch 和官方 Hugging Face。运行期间需要本机回环通信。准备后程序检查单卡可用显存大于 40 GiB、剩余工作盘大于 40 GiB。此门槛无法预测实测峰值。
- 只在有授权的私有空间发布。两个名称为 `<HF_OWNER>/SimpleTouch-F3-inputs`（dataset）和 `<HF_OWNER>/SimpleTouch-F3-runs`（model）。本地发布者可先手动创建两个私有仓库，或允许发布命令首次创建。推荐使用下文的两枚细粒度令牌。禁止将令牌写入脚本、Git 或命令历史。避免开启 shell 跟踪。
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

目录应恰好含 184 个文件共 17,099,738,967 字节，包括 S0 第 20,000 步导出、T3、分词器、训练和开发记录。程序核对全部路径与 SHA-256 清单总摘要。只发布这些输入及 INPUTS.sha256，清单最后提交。

## 2　每台服务器只启动一次

输入发布成功后，本地生成 `.work/start-f3.sh`。它只带账号命名空间、代码提交号和输入提交号，不含令牌。若之前已发布过输入，设置 HF_OWNER 和已发布的 40 位 F3_INPUT_REV 后执行 `bash f3/cloud.sh package`，可单独生成当前提交的启动文件。两种方式都要求代码提交已经推至公开 f3 分支。请把同一个 start-f3.sh 放到受信任的机器上，可用 `bash start-f3.sh plan` 离线查看目标。

### 只在启动前提供凭据

推荐由作业调度器把以下两个 Secret 注入每台训练机器。交互式启动时也可以按提示分别输入一次。每台机器只需要在启动时配置，后续自动切换。

|变量|私有 inputs 数据集|私有 runs 模型仓库|用途|
|---|---|---|---|
|F3_HF_DOWNLOAD_TOKEN|只读|只读|下载和校验输入，检查结果仓库|
|F3_HF_UPLOAD_TOKEN|不给权限|读写|登记任务，上传、取回和汇总结果|

Hugging Face [细粒度权限](https://huggingface.co/docs/hub/security-tokens)对同一列表中的仓库统一生效。若只配置一枚服务器令牌，将其作为 F3_HF_TOKEN 注入，并对两个选中的仓库授权读写。这会额外允许改写训练输入。请勿同时配置单令牌和双令牌。只授权指定仓库，保留本地发布者的凭据在本机。启动器忽略已有 HF_TOKEN，仅对需要访问 Hub 的子进程设置当前凭据。Git、依赖安装和训练进程不继承这些环境变量。

### 选择一种启动方式

- 两台机器独立运行时，在 A 的工作盘执行 `bash start-f3.sh a`，在 B 的工作盘执行 `bash start-f3.sh b`。两台可并行。
- 若控制机已能通过 SSH 非交互式访问两台机器，且**远端非交互 shell 中已注入凭据并分配 GPU**，可只在控制机执行 `bash start-f3.sh ssh hosts.txt`。hosts.txt 每行一个 SSH 别名，依次为 A、B。主机密钥须已核验。脚本通过标准输入传输启动代码与公开配置，控制机上的令牌不转发。仅配置控制机的环境变量不会给远端登录会话授权。
- 一台八卡机器串行运行可用 `bash start-f3.sh both`。请勿用此方式接管已由 a 或 b 登记的任务。

每台默认在当前目录创建 SimpleTouch-hole-f3-01-a 或 -b，SSH 下通常从远端主目录开始。可以在各工作节点设置 F3_WORKDIR 指向工作盘。默认 ST_GPUS=8，运行名 F3_RUN=hole-f3-01，两台必须一致。同一运行中不更换提交、角色、凭据所属仓库或工作目录。启动器从公开 GitHub 仓库检出固定提交，拉取并校验输入，安装环境、做 CPU 及真实 GPU 预检，训练和上传。无需另跑 prepare、pair-a 或 pair-b。

## 3　自动汇总与中断恢复

每台成功上传自己的端点后查看两份 receipt.json。若只完成一组，日志出现 Report pending，该机即可退出。看到两份回执的节点校验方法、签名、文件哈希和训练步数，生成并上传 `runs/<F3_RUN>/main/REPORT.md` 和相关明细。两机同时汇总时相同文件可复用，冲突会报错。以 main/receipt.json 为主报告发布完成的标志。

断网或中断后在原目录重跑同一条启动命令。训练未完会检查本地断点，训练完成会跳过训练只补传，已有远端组回执会跳过该组。若两台日志都只显示等待，可在任一原节点重跑相同命令检查汇总。检查第 10 步七臂双向正确率、交换间隔、生成误差及恢复动作误差、偏航 J1 和首跳保护。只有 12 个开发集初态，不能据此推断闭环成功率。

下方手动操作仅用于分步运行或故障排查。进入已经检出的目录，设置相同 HF_OWNER、F3_INPUT_REV、F3_RUN 和 ST_GPUS，调用 `bash f3/cloud.sh prepare` 时用下载令牌作为 HF_TOKEN。调用 `bash f3/cloud.sh pair-a`、`pair-b`、`send`、`collect`、可选对照及 `finish` 时改用结果仓库令牌。手动模式需要自行执行 collect。手动入口使用 HF_TOKEN 或本机 Hub 登录。

## 4　可选的独立对照

在主报告确认后，若决定额外分配两组各 43 步，A 运行 `bash f3/cloud.sh control-a`，B 运行 `bash f3/cloud.sh control-b`。两者均需主报告及其引用的两份回执。全部完成后在 A 执行 `bash f3/cloud.sh finish`。time 隐去命令只保留时间，action_only 去除未来触觉损失。两者均从 S0 开始。不会自动启动这些对照或扩训。

## 结果与故障恢复

- 私有模型仓库的 `runs/<F3_RUN>/<role>/` 包含各卡预检、审计、代码清单以及各组 complete.json 引用的全部文件。训练组含 experts.pt、训练历史、参数变化、预测与评测明细。每组 receipt.json 最后发布。main 和 full 分别包含 REPORT.md、comparison.json、windows.csv、edges.csv、generated_edges.csv、yaw.csv 和对应回执。完整报告会更新本地 results/，先前主报告仍保留在 Hub。
- 单次训练中断时在**同一目录**重跑相同角色命令。第 1、10、20、30、40、43 步保存本地恢复点。原始日志、优化器断点和环境文件留在本机，Hub 只接收白名单导出。保留 .work、results 和原工作盘，直至核对全部结果。丢失整个目录后不能靠导出权重无损续训。
- 本地训练已完成但上传失败时用 `bash f3/cloud.sh send pair-a` 或替换为对应角色。上传相同内容可重试，内容冲突时停止。汇总失败重跑 collect 或 finish。输入中断则原目录重跑 publish-inputs 或 prepare。不要删除有争议的回执来重启。
- 每步日志 update_seconds 只计当步前后向与优化。估算时取稳定阶段的中位数乘剩余步数，再另计评测、断点及传输。complete.json 的 elapsed_seconds 与 peak_bytes 提供实际本次端点计时和跨卡最大 allocated、reserved 字节。恢复前的时间须另计。主阶段耗时取两机并行耗时的最大值，再加汇总。
