# SSH 远程训练

本地准备[示教和权重](data/README.md)，服务器用 GPU 训练，本地取回主策略断点做[闭环评测](README.md#闭环评测与回放)。下文的命令都在**本地仓库根目录**执行。

## 首次配置

1. 确认 SSH 可以登录，两端均有 `rsync`。服务器需要 Bash、tmux、GPU 环境和已创建的项目目录。
2. 在 [`scripts/remote.sh`](scripts/remote.sh) 开头填写主机别名 `HOST`、远端项目目录 `REPO`、Python 解释器 `PYTHON` 和可写的临时目录 `REMOTE_TMPDIR`。
3. 执行 `./scripts/remote.sh sync`。随后登录服务器，在 `REPO` 中用指定的 Python 环境[安装训练依赖](README.md#安装与数据准备)。离线训练无需安装模拟器。

> **代码同步以本地为准。** `sync`、`train` 和 `resume` 会同步未提交的修改，并删除远端 `dexmani_policy/` 和 `scripts/` 中本地没有的文件。示教和权重单独上传。

## 上传示教与权重

`data` 保留相对路径。同一份数据可供多个实验复用，按任务上传一次即可。

**DexManiSim · Hand Query**

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
```

**DexJoCo · FlowMatch 或 CoLA-Flow**

```bash
./scripts/download_pretrained.sh dinov2
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov2-small
```

## 启动训练

`train` 依次接收[配方名](README.md#策略配方)、任务名和 Hydra 参数。默认使用服务器的 0 号卡，若要改用 1 号卡，在本地先执行 `export GPU=1`。

**每次启动后，把输出中的 `RUN=...` 一行复制到本地终端执行。** `RUN` 是远端实验的相对路径，后续操作都用它定位实验。训练在远端 tmux 中运行，断开 SSH 后仍会继续。

### 单阶段训练

根据已上传的任务选择一条命令。

```bash
./scripts/remote.sh train hand_query pour \
  dataset.max_train_episodes=100 training.total_steps=50000
```

```bash
./scripts/remote.sh train flowmatch water_plant eval=dexjoco
```

### 两阶段训练

以 [CoLA-Flow](README.md#两阶段训练) 为例，先在 `water_plant` 上训练时序 VAE。

```bash
./scripts/remote.sh train pretrain/temporal_vae water_plant
```

预训练完成后，把它的 `RUN` 记为 `PRE`。主策略可直接读取服务器上的断点。

```bash
PRE="$RUN"
./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
```

后续使用主策略打印的新 `RUN`。

## 查看进度与续训

| 操作 | 本地命令 | 说明 |
| --- | --- | --- |
| 查看日志 | `./scripts/remote.sh log "$RUN"` | 按 Ctrl+C 退出查看，训练继续运行 |
| 断点续训 | `./scripts/remote.sh resume "$RUN"` | 确认断点已保存且原进程已退出，默认跑完剩余预算 |

[分段训练](README.md#断点续训)时，首次 `train` 用 `training.total_steps` 设好主策略总预算，加 `+max_updates=5000` 限制本次更新次数。续训时用 `--max-updates 5000` 限制追加的更新次数。

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

`pull` 将配置、日志、指标、最新断点和已有的 `codebook.npz`、`encoder.pt` 取回本地同名目录。需要历史断点时加 `--all`。

沿用 `RUN`，按模拟器选择[本地评测命令](README.md#运行评测)。结果写入 `$RUN/eval/`，可与本地实验一起[汇总](README.md#批量消融与结果汇总)。
