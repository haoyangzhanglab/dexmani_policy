# SSH 远程训练

本地准备示教与权重，服务器负责 GPU 训练，取回策略后在本地[闭环评测](README.md#闭环评测与回放)。服务器无需安装模拟器。以下 `./scripts/remote.sh` 命令均在**本地仓库根目录**执行。

## 首次配置

1. 确认本地可通过 SSH 登录服务器，两端均已安装 `rsync`。在服务器上创建独立的项目目录和 Python 环境，安装 `tmux`。
2. 修改 [`scripts/remote.sh`](scripts/remote.sh) 顶部的 `HOST`、`REPO`、`PYTHON` 和 `REMOTE_TMPDIR`，依次填入 SSH 主机、远端项目目录、Python 解释器和可写临时目录。远端路径使用绝对路径。
3. 本地执行 `./scripts/remote.sh sync`。随后登录服务器，在 `REPO` 下用 `PYTHON` 对应的环境[安装训练依赖](README.md#安装与数据准备)。

> **请在本地修改代码。** `sync`、`train` 和 `resume` 都会同步本地工作区，包括未提交的改动。远端 `dexmani_policy/` 和 `scripts/` 中仅在服务器存在的文件会被删除。示教和权重需用 `data` 单独上传。

## 从上传到取回

以 DexManiSim 的 Pour 任务为例，DP3 只需要示教。先用 `data` 按仓库相对路径上传目录，再用 `train 配方名 任务名 [配置覆盖项]` 启动训练。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
NAME=remote01 ./scripts/remote.sh train dp3 pour dataset.max_train_episodes=100
```

默认使用 GPU 0，换卡时在启动命令前加 `GPU=1`。同一配方和任务下，每次新训练使用不同的 `NAME`，省略时自动命名。启动后复制终端输出的 `RUN=...`，后续操作都用这个路径。

```bash
RUN=experiments/dp3/pour/remote01
./scripts/remote.sh log "$RUN"
```

训练在远端 `tmux` 中运行。按 Ctrl+C 退出日志查看或断开 SSH 都不会停止训练。

| 目的 | 本地命令 |
| --- | --- |
| 原训练进程已退出，从已有断点继续 | `./scripts/remote.sh resume "$RUN"` |
| 取回最新断点、配置、日志、指标和已导出的码本或编码器 | `./scripts/remote.sh pull "$RUN"` |
| 取回含历次断点的完整实验目录 | `./scripts/remote.sh pull "$RUN" --all` |

`pull` 会写入本地同一路径，可能覆盖同名文件。取回主策略后，保留 `RUN`，按[对应模拟器的说明](README.md#闭环评测与回放)评测。

## 语义点云与两阶段训练

以 DexJoCo 的 Water Plant 任务为例。先在本地准备[视觉权重](data/README.md)，上传示教和权重。相同目录的内容未变时可直接复用。

```bash
./scripts/download_pretrained.sh dinov3
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov3-small
```

**单阶段示例**　FlowMatch 默认使用 DexManiSim，切换到 DexJoCo 需要指定 `eval=dexjoco`。

```bash
NAME=remote01 ./scripts/remote.sh train flowmatch water_plant eval=dexjoco
RUN=experiments/flowmatch/water_plant/remote01
```

**两阶段示例**　CoLA-Flow 的两个配方都默认使用 DexJoCo。先训练时序 VAE，用 `PRE` 记录第一阶段的远端目录。

```bash
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
./scripts/remote.sh log "$PRE"
```

确认第一阶段训练完成并保存最终断点后，退出日志查看。第二阶段直接读取远端断点，两个阶段须使用相同的示教划分和动作窗口。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```

评测时取回第二阶段的 `RUN`。其他方法的第一阶段配方和加载参数见[两阶段训练](README.md#两阶段训练)。
