# SSH 远程训练

本地准备示教与权重，服务器负责 GPU 训练，取回策略后在本地[闭环评测](README.md#闭环评测与回放)。服务器无需安装模拟器。以下 `./scripts/remote.sh` 命令均在**本地仓库根目录**执行。

## 首次配置

> **同步会覆盖远端代码。** `sync`、`train` 和 `resume` 都会同步本地工作区，包括未提交的改动，并删除远端 `dexmani_policy/` 和 `scripts/` 中本地没有的文件。请将远端独有文件放在这两个目录之外。

1. 在服务器上准备独立的项目目录、GPU 环境、`tmux` 和 `rsync`。本地需能通过 SSH 登录，并安装 `rsync`。
2. 编辑 [`scripts/remote.sh`](scripts/remote.sh) 开头的 `HOST`、`REPO`、`PYTHON` 和 `REMOTE_TMPDIR`，分别指定 SSH 主机、远端项目目录、Python 解释器和可写临时目录。
3. 在本地执行 `./scripts/remote.sh sync`，再登录服务器，在 `REPO` 下用指定的 Python 环境[安装训练依赖](README.md#安装与数据准备)。

## 上传并启动训练

`data` 按仓库相对路径上传指定目录。相同内容只需上传一次。`train` 后依次填写[配方名](README.md#策略配方)、任务名和训练参数。默认使用 GPU 0，可在命令前加 `GPU=1` 换卡。

同一配方和任务下，每次新训练使用不同的 `NAME`，省略时自动命名。将启动输出的 `RUN=...` 复制到本地终端，后续命令用它定位实验。

### Hand Query

在 DexManiSim 的 Pour 任务上训练 Hand Query，只需上传原始示教。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
NAME=remote01 ./scripts/remote.sh train hand_query pour dataset.max_train_episodes=100
RUN=experiments/hand_query/pour/remote01
```

### 3D FDP

先在本地[生成场景流标签并打包](README.md#3d-fdp-场景流标签)。训练包已包含点云、本体状态、动作和场景流，服务器只需这一份 Zarr。

```bash
DATA=robot_data/dexmani_sim/fdp3/pour_consistent.zarr
./scripts/remote.sh data "$DATA"
NAME=remote01 ./scripts/remote.sh train fdp3 pour zarr_path="$DATA" \
  dataset.max_train_episodes=100 dataset.val_episodes=50
RUN=experiments/fdp3/pour/remote01
```

### 语义点云策略

以 DexJoCo 的 Water Plant 任务为例。先准备[第三方权重](data/README.md)，上传示教和模型目录后，选择单阶段或两阶段训练。

```bash
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov3-small
```

#### 单阶段训练

直接训练 FlowMatch。

```bash
NAME=remote01 ./scripts/remote.sh train flowmatch water_plant eval=dexjoco
RUN=experiments/flowmatch/water_plant/remote01
```

#### 两阶段训练

以 [CoLA-Flow](README.md#两阶段训练) 为例，先训练时序 VAE，用 `PRE` 记录第一阶段目录。

```bash
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
./scripts/remote.sh log "$PRE"
```

确认第一阶段完成后，按 Ctrl+C 退出日志查看。第二阶段直接读取远端断点。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```

## 查看进度、续训与取回结果

训练在远端 `tmux` 中运行。退出日志查看或断开 SSH 后，训练仍会继续。

| 操作 | 本地命令 |
| --- | --- |
| 查看训练日志 | `./scripts/remote.sh log "$RUN"` |
| 原进程已退出且已有断点时续训 | `./scripts/remote.sh resume "$RUN"` |
| 取回最新断点、配置、日志、指标及已导出的码本或编码器 | `./scripts/remote.sh pull "$RUN"` |
| 取回完整实验目录 | `./scripts/remote.sh pull "$RUN" --all` |

`pull` 可能覆盖本地同名文件。取回主策略后，保持 `RUN` 不变，按对应环境的[评测与回放流程](README.md#闭环评测与回放)运行。
