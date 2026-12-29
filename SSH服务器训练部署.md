# SSH 远程训练

在本地仓库根目录用 [`scripts/remote.sh`](scripts/remote.sh) 上传示教、启动训练、查看日志和取回结果。服务器只负责训练时无需安装模拟器。

## 首次配置

1. 配好 SSH 登录，两端安装 `rsync`，服务器另需 `tmux` 和 Python 环境。
2. 修改脚本顶部的 `HOST`、`REPO` 和 `PYTHON`，分别填写 SSH 主机名、服务器上的独立项目目录和 Python 解释器。后两项使用绝对路径。
3. 在本地执行 `./scripts/remote.sh sync`。登录服务器，进入 `REPO`，激活 `PYTHON` 对应的环境，按[环境安装与更新](UPGRADE.md)安装所需依赖。

> **同步以本地为准。** `sync`、`train` 和 `resume` 都会同步未提交的代码，并删除远端 `dexmani_policy/` 和 `scripts/` 中本地没有的文件。示教、权重和特征缓存需单独上传或在服务器上生成。

## 启动训练

以下命令在**本地**执行。以 DP3 的 `pour` 任务为例，`data` 将目录上传到服务器上的相同相对路径。数据未变时可跳过上传。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 NAME=remote01 ./scripts/remote.sh train dp3 pour dataset.max_train_episodes=100
RUN=experiments/dp3/pour/remote01
./scripts/remote.sh log "$RUN"
```

- `train` 后依次填写[配置名](dexmani_policy/configs/)（不带 `.yaml`）、任务名和 Hydra 覆盖项。示例最多用 100 条训练示教。要先试跑 100 步，可追加 `+max_updates=100`。
- `GPU` 指定服务器上的显卡编号，默认为 0。脚本设置 `CUDA_VISIBLE_DEVICES` 后，训练进程使用 `cuda:0`。
- `RUN` 使用启动时打印的相对路径。已有目录会阻止新训练启动。重复实验时换一个 `NAME`，或省略它让脚本自动命名。
- 训练在服务器的 `tmux` 会话中运行。用 `Ctrl+C` 退出日志查看，训练会继续。

## 续训与取回

| 操作 | 本地命令 | 说明 |
| --- | --- | --- |
| 续训 | `GPU=0 ./scripts/remote.sh resume "$RUN"` | 原进程退出后，从远端 `checkpoints/latest.pt` 恢复。手姿 VQ-VAE 不支持续训 |
| 取回结果 | `./scripts/remote.sh pull "$RUN"` | 取回最新断点、配置、日志及已有的 `encoder.pt`、`codebook.npz` |
| 取回整个目录 | `./scripts/remote.sh pull "$RUN" --all` | 排除 `.dexmani-publish-*` 临时文件 |
| 本地评测 | `python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1` | 取回断点后在 DexManiSim 运行一个回合。其他平台见[闭环评测](README.md#闭环评测) |

**注意**　`data` 和 `pull` 都可能覆盖目标端同路径文件，均不会删除目标端多出的文件。

## R3DP 两阶段训练

先上传 `robot_data/dexmani_sim/pour.zarr`。在**服务器**的 `REPO` 中激活训练环境，安装 [VGGT 依赖](UPGRADE.md#按需安装)，再下载权重并生成缓存。

```bash
./scripts/download_pretrained.sh r3dp
CUDA_VISIBLE_DEVICES=0 python -m dexmani_policy.datasets.preprocess.r3dp task_name=pour
```

若本地已有[匹配的缓存](data/README.md#r3dp)和 DINOv2 权重，可在**本地**上传两者，跳过远端下载和提取。服务器仍需安装 `.[vodp]`。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/r3dp/pour.zarr
./scripts/remote.sh data data/pretrained/dinov2-vits14-reg4
```

回到**本地**启动 TFPNet 预训练。

```bash
GPU=0 NAME=remote01 ./scripts/remote.sh train pretrain/r3dp pour
PRE=experiments/pretrain/r3dp/pour/remote01
./scripts/remote.sh log "$PRE"
```

等预训练完成后，直接引用服务器上的最终断点。两阶段的示教划分、RGB 设置和 `n_action_steps` 须一致。

```bash
GPU=0 NAME=remote01 ./scripts/remote.sh train r3dp pour \
    initialization.encoder="$PRE/checkpoints/latest.pt"
RUN=experiments/r3dp/pour/remote01
```

用第二阶段的 `RUN` 取回策略。本地评测需准备 VGGT 依赖和 VGGT-1B 权重，无需取回训练缓存。

## CoLA-Flow 两阶段训练

在本地上传 DexJoCo 示教并启动时序 VAE 预训练。

```bash
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
```

等时序 VAE 训练完成后启动策略训练。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
    initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```
