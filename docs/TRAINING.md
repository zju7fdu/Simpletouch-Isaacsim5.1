# 训练 SimpleTouch Fast

[返回首页](../README.md) · [闭环评测](EVALUATION.md)

## 1. 策略环境

参考配置为单机 4 × H100 80 GB、主机内存 256 GiB、训练工作盘至少 320 GiB。另为原始数据、下载缓存、基础模型及导出权重预留空间。环境需要 Git、Bash、uv、curl 和 Python 3.11。以下命令在仓库根目录执行，若已设置 S0_WORK，请保持该路径不变。

```bash
export S0_WORK="${S0_WORK:-$PWD/.work}"
bash tools/bootstrap.sh policy
bash "$S0_WORK/src/requirements/install.sh" embodied --model openpi --env policy-only \
  --venv "$S0_WORK/policy-env" --python 3.11 \
  --torch 2.7.0 --torchvision 0.22.0 --torch-backend cu128
export POLICY_PY="$S0_WORK/policy-env/bin/python"
uv pip install --python "$POLICY_PY" 'h5py==3.15.1' 'accelerate==1.7.0' google-crc32c \
  'jax[cpu]==0.5.3' 'orbax-checkpoint==0.11.13' 'gcsfs==2025.3.0'
```

为复现转换后的文件哈希，使用 h5py 3.15.1 的 Linux wheel（HDF5 1.14.6）。每次新开终端需要重新设置 `S0_WORK` 和 `POLICY_PY`。本项目的补丁保留 SimpleTouch 原有预处理名称，新增 `s0_isaac51_insert_hole_rgb_v1`。策略和推理服务须共用这份源码。

## 2. 示范与归一化

```bash
bash training/run.sh fetch
bash training/run.sh data
```

[数据清单](../configs/train.json)固定 [UniVTAC 5.1 HDF5](https://huggingface.co/datasets/byml/UniVTAC/tree/e1aee7b0c95543b535e0146b2de3ee1bc6ddaabd/isaac51/insert_hole/hdf5) 的文件大小和 SHA-256。原始编号 0–39、50–59 映射到训练槽 0–49，40–49 不参与训练。手工准备时将对应的文件按**训练槽编号**放入 `$S0_WORK/inputs/insert_hole/clean/`。例如原始 50.hdf5 对应槽位 40.hdf5。

转换过程逐帧核验 9 维关节、两物理步间隔和三路图像。双指 `left_tactile/right_tactile` 在新 HDF5 中增加 `left_gsmini/right_gsmini` 别名。T3 统计按上游实际的 OpenCV 解码顺序、短边 256 和 224 中心裁剪计算，不额外交换通道。两指合计 19,294 张图。[统计参考](../configs/tactile.json)

第 t 帧使用 q[t] 为状态，标签覆盖 t 到 t+49。七个臂关节以当前状态为基准取相对量，单指保留绝对位置，越界部分重复末帧。模型内部补齐到 32 维。重算结果与[归一化参考](../configs/norm_stats.json)逐字段比较，忽略文件修改和统计生成时间。

## 3. 模型与缓存

按各上游的授权条款准备通用 π0.5、T3-large Mini 和 PaliGemma 分词器。已有对应文件可直接放入以下目录。转换器按 [GCS 清单](../configs/pi05.json) 校验 π0.5 的 20 个对象。

```bash
mkdir -p "$S0_WORK/assets/pi05_base"
"$POLICY_PY" - <<'PY'
import os, pathlib, json, gcsfs
from huggingface_hub import hf_hub_download
import shutil
assets = pathlib.Path(os.environ['S0_WORK'])/'assets'
fs = gcsfs.GCSFileSystem(token='anon')
for obj in json.loads(pathlib.Path('configs/pi05.json').read_text())['items']:
    dest = assets / obj['name'].removeprefix('checkpoints/')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        fs.get_file('openpi-assets/'+obj['name'], str(dest))
for name in ('trunk.pth', 'encoders/mini.pth'):
    dest = assets/'t3_large'/name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        path = hf_hub_download('alanz-mit/FoundationTactile', 'models/t3_large/'+name, repo_type='dataset')
        shutil.copyfile(path, dest)
PY
curl -fL --retry 3 https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$S0_WORK/assets/tokenizer.model"
(cd "$S0_WORK" && sha256sum -c "$OLDPWD/configs/assets.sha256")
bash training/run.sh convert
bash training/run.sh cache
```

缓存使用冻结的 T3、6×6 池化网格、未来步距 5，每条示范抽检 4 帧。上游缓存同时绑定 HDF5 内容和修改时间。重新生成 HDF5 之后，应在新的工作目录里生成对应缓存。不要将旧缓存与新数据混用或编辑缓存清单绕过校验。

## 4. 预检、训练与导出

```bash
bash training/run.sh dry-run
bash training/run.sh audit
ST_GPUS=4 bash training/run.sh check
ST_GPUS=4 bash training/run.sh train
```

| 模式 | 行为 |
|---|---|
| dry-run | 打印启动参数 |
| audit | 构建训练指纹，读一个真实微批，不更新参数 |
| check | 增加显存、卡数、工作盘及已有检查点核验 |
| train | 包含预检，启动单节点 Ray 与 FSDP，完成后导出 |

使用独占的四卡训练节点，保持 `RAY_ADDRESS` 未设置。启动器使用 12 个 Ray CPU 资源，四个 GPU 工作进程继承本地 Python 环境。全局批量 64，每卡微批 8，累积 2 次。BF16 混合精度，种子 42，预热 1,000 步，学习率从峰值 5e-5 余弦下降至 5e-6。关闭额外的分项梯度诊断，保留 0.01 的未来触觉损失权重。

- 训练记录在 `$S0_WORK/logs/`，默认每 5,000 步保存一次完整状态。
- 重新启动训练时，脚本先验证已有完整检查点。保留原工作盘和训练指纹。导出目录已存在时会拒绝重复训练。
- 完整导出位于 `$S0_WORK/inference/global_step_20000/`。保留 `_SUCCESS`、`config.yaml`、`norm_stats.json` 和 `actor/model_state_dict/full_weights.pt`。推理包不包含优化器，不能用于恢复训练。
