# SSH 远程训练

在本地准备代码、示教与权重，在服务器上用 GPU 训练，再取回主策略断点做[本地评测](README.md#闭环评测与回放)。服务器无需安装模拟器。以下 `remote.sh` 命令均在**本地仓库根目录**执行。

## 首次配置

> **代码同步以本地为准。** `sync`、`train` 和 `resume` 都会同步本地未提交的修改，并删除远端 `dexmani_policy/` 和 `scripts/` 中本地没有的文件。请为项目使用独立的远端目录。

1. 确认本地能通过 SSH 登录服务器，两端都已安装 `rsync`。在服务器上创建项目目录，准备 Python 环境、GPU 和 `tmux`。
2. 在本地编辑 [`scripts/remote.sh`](scripts/remote.sh) 开头的 `HOST`（SSH 主机别名）、`REPO`（远端项目目录）、`PYTHON`（远端 Python 解释器）和 `REMOTE_TMPDIR`（远端可写的临时目录）。
3. 在本地执行 `./scripts/remote.sh sync` 上传代码。随后登录服务器，进入 `REPO`，用 `PYTHON` 指向的环境[安装训练依赖](README.md#安装与数据准备)。

## 上传数据并启动训练

`data` 按仓库相对路径单独上传[示教和权重](data/README.md)，同一份数据可供多个实验复用。`train` 依次接收[配方名](README.md#策略配方)、任务名和 Hydra 参数。训练在远端 `tmux` 中运行，断开 SSH 后仍会继续。

默认使用服务器的 0 号 GPU。要换卡，可在本地执行 `export GPU=1`，再按任务选择下面一组命令。

### DexManiSim 上的 Hand Query

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr

NAME=remote01 ./scripts/remote.sh train hand_query pour \
  dataset.max_train_episodes=100 training.total_steps=50000
RUN=experiments/hand_query/pour/remote01
```

### DexJoCo 上的 FlowMatch

```bash
./scripts/download_pretrained.sh dinov2
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov2-small

NAME=remote01 ./scripts/remote.sh train flowmatch water_plant eval=dexjoco
RUN=experiments/flowmatch/water_plant/remote01
```

**后续命令都用 `RUN` 定位实验。** 上例用 `NAME=remote01` 固定目录名。再次训练同一策略和任务时，换一个新名称或省略 `NAME` 让脚本自动命名。将启动输出中的 `RUN=...` 一行复制到本地终端执行，即可切换到新实验。

## 查看进度与续训

```bash
./scripts/remote.sh log "$RUN"
```

按 Ctrl+C 退出日志查看，训练继续运行。若训练中断，确认原进程已经退出且 `checkpoints/latest.pt` 已保存，再从原实验目录续训。

```bash
./scripts/remote.sh resume "$RUN"
```

[分段训练](README.md#断点续训)时，首次 `train` 设好总预算，加 `+max_updates=5000` 限制首次更新次数。续训时可用 `./scripts/remote.sh resume "$RUN" --max-updates 5000` 再训练最多 5,000 步。

## 两阶段训练

以 [CoLA-Flow](README.md#两阶段训练) 为例，先执行上文 [FlowMatch](#dexjoco-上的-flowmatch) 的数据和权重上传命令。两个阶段都在服务器上运行，主策略可直接读取第一阶段的断点。

```bash
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
./scripts/remote.sh log "$PRE"
```

确认预训练完成后退出日志查看，再启动主策略。`PRE` 指向预训练目录，`RUN` 指向用于评测的主策略目录。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

`pull` 将配置、日志、指标和最新断点取回本地同名目录。取回预训练结果时用 `./scripts/remote.sh pull "$PRE"`，生成的 `codebook.npz` 或 `encoder.pt` 也会一并下载。需要历史断点时加 `--all`。

沿用相同的 `RUN`，按模拟器选择[本地评测命令](README.md#运行评测)。结果保存在 `$RUN/eval/`，可与本地训练的实验一起[汇总](README.md#批量消融与结果汇总)。
