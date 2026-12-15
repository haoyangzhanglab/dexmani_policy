# SSH 远程训练

本地准备[示教与权重](data/README.md)，服务器训练，本地取回断点做[闭环评测](README.md#闭环评测与回放)。以下命令均在**本地仓库根目录**执行。

## 首次配置

1. 本地安装 SSH 和 rsync，确认能登录服务器。服务器需要 GPU、Bash、rsync、tmux 和 Python 环境。
2. 在 [`scripts/remote.sh`](scripts/remote.sh) 开头填写主机别名 `HOST`、远端仓库目录 `REPO`、Python 解释器路径 `PYTHON` 和临时目录 `REMOTE_TMPDIR`。先在服务器创建 `REPO`。
3. 本地运行 `./scripts/remote.sh sync`。首次同步后，登录服务器，在 `REPO` 下用指定的 Python 环境按[安装说明](README.md#安装与数据准备)安装依赖。服务器只训练时无需安装模拟器。

> **请在本地修改源码。** `sync`、`train` 和 `resume` 都会同步本地工作区，包括未提交的修改。远端 `dexmani_policy/` 和 `scripts/` 中仅在服务器存在的文件会被删除。示教和权重用 `data` 单独上传，保留远端独有文件。

## 上传数据并启动训练

`data` 按仓库相对路径上传目录。`train <配方> <任务>` 后可追加[本地训练](README.md#训练)使用的 Hydra 参数。`GPU` 选择服务器显卡，默认使用 0 号卡。

### DexManiSim 上的 Hand Query

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 ./scripts/remote.sh train hand_query pour \
  dataset.max_train_episodes=100 training.total_steps=50000
```

### DexJoCo 上的 FlowMatch

```bash
./scripts/download_pretrained.sh dinov2
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov2-small
GPU=1 ./scripts/remote.sh train flowmatch water_plant env=dexjoco
```

## 保存实验路径

每次启动后，将终端打印的 `HOST`、`GPU`、`RUN`、`SESSION` 四行赋值复制到本地 Bash 执行。**`RUN` 是本次实验的相对路径**，格式为 `experiments/<配方>/<任务>/<运行名称>`。训练在远端 tmux 中运行，断开 SSH 后仍会继续。

做[两阶段训练](README.md#两阶段训练)时，先保存预训练目录。以 CoLA-Flow 为例，上传上面的 `water_plant` 示教和 DINOv2 权重后，运行 `./scripts/remote.sh train pretrain/temporal_vae water_plant`。复制这次启动打印的赋值，等 VAE 训练结束后再运行以下命令。

```bash
PRE="$RUN"
GPU="$GPU" ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
```

主策略启动后，再复制新打印的四行赋值。此时 `PRE` 指向 VAE，`RUN` 指向主策略。

## 查看进度与续训

```bash
./scripts/remote.sh log "$RUN"
```

按 Ctrl+C 只会退出日志查看。要暂停主策略训练，等训练循环开始后，向对应的远端会话发送中断信号。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

训练器会完成当前更新并保存断点。确认保存成功且原会话退出后，继续同一实验。

```bash
GPU="$GPU" ./scripts/remote.sh resume "$RUN"
```

可追加 `--total-steps` 指定包含已完成步数的总更新次数。VQ-VAE 按轮训练，断点只用于导出码本。

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

`pull` 将配置、日志、指标和最新断点取回本地同名目录。预训练导出的 `codebook.npz` 或 `encoder.pt` 也会一并取回。需要历史断点时用 `./scripts/remote.sh pull "$RUN" --all`。

取回主策略后，沿用 `RUN`，按训练环境选择[本地评测命令](README.md#运行评测)。结果写入 `$RUN/eval/`，可与本地实验一起[汇总](README.md#批量消融与结果汇总)。
