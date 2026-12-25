# Isaac Sim 5.1 闭环评测

[返回首页](../README.md) · [训练与导出](TRAINING.md) · [实验记录](RESULTS.md)

适用范围为 Linux x86_64、Python 3.11、NVIDIA RTX 显卡、580.95.05 驱动。使用物理 GPU 0，建议在空闲机器上执行。策略与仿真分属两个 Python 进程。训练节点的显存配置不能直接作为本地仿真显存需求。

## 1. 安装独立仿真环境

下列命令是基于已有环境整理的重建步骤，尚未在全新系统端到端验收。确认满足 NVIDIA 的系统要求并阅读 Isaac Sim 许可。准备 Git、GCC/G++、CUDA Toolkit 12.8、CMake、Ninja 和 pkg-config。首次下载和编译需要网络。命令均在仓库根目录执行。

```bash
export S0_WORK="${S0_WORK:-$PWD/.work}"
bash tools/bootstrap.sh all
python3.11 -m venv "$S0_WORK/sim-env"
export SIM_PY="$S0_WORK/sim-env/bin/python"
export PATH="$S0_WORK/sim-env/bin:$PATH"
"$SIM_PY" -m pip install -U pip
"$SIM_PY" -m pip install setuptools==75.8.2 setuptools-scm==8.1.0 wheel toml
"$SIM_PY" -m pip install --no-build-isolation flatdict==4.0.1
"$SIM_PY" -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
"$SIM_PY" -m pip install 'isaacsim[all,extscache]==5.1.0.0' --extra-index-url https://pypi.nvidia.com
"$SIM_PY" -m pip install --no-build-isolation -e "$S0_WORK/IsaacLab/source/isaaclab" \
    -e "$S0_WORK/IsaacLab/source/isaaclab_assets"
"$SIM_PY" -m pip install -r configs/sim-extra.txt pybind11 mypy ninja hydra-core \
    'websockets==15.0.1' msgpack 'warp-lang==1.19.0'
```

Isaac Lab 的仓库版本为 2.3.0。对应 Python 扩展的版本显示为 0.47.2。使用本仓库补丁后的源码，以便 Fabric 相机按环境索引取回位姿。已有完整环境可跳过创建步骤，设置好 `SIM_PY` 后仍需准备源码并核验版本。

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export VCPKG_ROOT="$S0_WORK/vcpkg"
git clone https://github.com/microsoft/vcpkg.git "$VCPKG_ROOT"
git -C "$VCPKG_ROOT" checkout --detach dd3097e305afa53f7b4312371f62058d2e665320
"$VCPKG_ROOT/bootstrap-vcpkg.sh" -disableMetrics
bash tools/build_native.sh
```

已有该版本 vcpkg 时，直接指定根目录并跳过克隆和初始化。构建脚本只针对可见的第一张卡生成 CUDA 架构参数，末尾检查 cuRobo、UIPC、Warp 和 torch-scatter。出现编译或导入错误时，先检查 Python、PyTorch、nvcc 版本与构建路径，避免复用其他环境的二进制文件。[上游的环境说明](https://github.com/univtac/UniVTAC/blob/371fac67917307026be8f00869fcc1b61c623a9f/docs/Installation.md)

## 2. 依次检查数据、时间和控制

```bash
export POLICY_PY="$S0_WORK/policy-env/bin/python"
export CKPT="$S0_WORK/inference/global_step_20000"
bash evaluation/run.sh test
bash evaluation/run.sh check
bash evaluation/run.sh smoke
bash evaluation/run.sh hold
```

| 入口 | 实际执行 | 验收边界 |
|---|---|---|
| test | 读取固定源码，执行离线回归测试 | 不启动仿真或模型 |
| check | 检查 SDK、任务解析、频率和 GS Mini 配置 | 不验证动态渲染 |
| smoke | 使用训练槽 0 的前 51 帧调用 GPU 策略，核验第 0、25、50 步的请求与返回前缀 | 需要转换后的数据、导出模型、T3 和分词器。观测来自示范，动作不会下发 |
| hold | 真正启动仿真，使用起点 0，保持初始关节目标 4 条命令 | 检查四路非恒定图像、物理步、触觉时钟和执行回读，不计入评测 |
| eval | 同时加载仿真器和模型，按固定清单闭环执行 | 分开报告成功、任务未成功及基础设施错误 |

真实仿真即使无窗口，也启用 RTX 相机。头部和腕部图像均为 270 × 480，左右触觉各为 240 × 320。腕部图像只参与传感器核验。检查未通过时，请保留本次回执并停止，避免将错误回合计作失败。

## 3. 固定独立评测

下面的两个起点仅用来演示操作。运行前选定起点、顺序和流匹配随机种子。脚本拒绝重复 ID、已保留的实验范围和覆盖已有清单。清单同时绑定协议版本与实际导出权重的 SHA-256。只加载可信来源的模型。

```bash
plan="$S0_WORK/my-plan.json"
digest=$(python3 evaluation/plan.py "$CKPT" "$plan" --seeds 81001 81002 --fm-seed 123)
printf '%s\n' "$digest"
cat "$plan"
# 核对并保存清单和摘要后执行
bash evaluation/run.sh eval "$plan" "$digest"
```

每次运行都会打印新建的回执目录。使用实际打印的路径替换下例中的目录名。

```bash
python3 tools/summarize.py "$S0_WORK/receipts/eval.XXXXXXXX"
```

- 物理频率 120 Hz，控制和渲染频率均为 60 Hz。每条命令推进两个物理步。臂关节刚度 1,250,000，阻尼 2,500。
- 每次查询使用 10 步流匹配，返回 50 × 8 目标。前 7 维为臂关节弧度，末维为单指位置（米），联动到两指。每 25 步重新查询，最多 300 条命令，不使用强制写入或时间集成。
- 第 i 个回合第 j 次查询的噪声键为 `(fm_seed << 32) + 12*i + j`，从零编号。回执保存查询输入、真实噪声、动作块和逐步执行记录。跨设备或跨软件版本的像素、物理轨迹仍可能不同。
- 成功要求相对目标的横向两轴绝对误差各小于 10 mm，z 小于 −40 mm，轴点积大于 0.99，手内 z 变化绝对值小于 40 mm。手内变化超过 40 mm 会触发早停。
- `progress.json` 表示中途进度，`eval.json` 记录结束状态。只有全部完成且无错误时，汇总才计算成功率。GPU 显存每 200 ms 采样一次，峰值为整卡观测值，可能漏掉更短的峰值。

公开协议不续接历史评测。运行日志、输入图像、机器路径及模型元数据仅保存在工作区，发布结果前应单独检查。
