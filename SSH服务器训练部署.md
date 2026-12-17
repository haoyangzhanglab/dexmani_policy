# SSH 远程训练

用本地工作区管理代码和示教，用服务器 GPU 训练，取回主策略断点后在本地做[闭环评测](README.md#闭环评测与回放)。服务器只需训练环境，无需安装模拟器。

以下 `./scripts/remote.sh` 命令均在**本地仓库根目录**执行。脚本使用仓库相对路径，实验在两端具有相同的目录结构。

## 首次配置

> **同步以本地代码为准。** `sync`、`train` 和 `resume` 会同步未提交的改动，并删除远端 `dexmani_policy/` 和 `scripts/` 中本地没有的文件。请将服务器独有的文件放在这两个目录之外。

| 顺序 | 执行位置 | 操作 |
| --- | --- | --- |
| 1 | 服务器 | 创建独立项目目录，准备 GPU、Python 环境、`tmux` 和 `rsync` |
| 2 | 本地 | 确认 SSH 登录和 `rsync` 可用。编辑 [`scripts/remote.sh`](scripts/remote.sh) 中的 `HOST`（SSH 别名）、`REPO`（远端项目目录）、`PYTHON`（远端解释器）和 `REMOTE_TMPDIR`（远端可写临时目录） |
| 3 | 本地 | 执行 `./scripts/remote.sh sync` 上传代码 |
| 4 | 服务器 | 进入 `REPO`，使用 `PYTHON` 对应的环境[安装训练依赖](README.md#安装与数据准备) |

## 上传数据并启动训练

用 `data` 上传[示教与权重](data/README.md)，多个实验可复用同一份数据。用 `train` 依次指定[策略配方](README.md#策略配方)、任务名和训练参数。训练在远端 `tmux` 中运行，断开 SSH 后仍会继续。

按任务选择下面一组命令。默认使用服务器的 0 号 GPU，换卡时可在本地执行 `export GPU=1`。

### DexManiSim 上的 Hand Query

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
NAME=remote01 ./scripts/remote.sh train hand_query pour dataset.max_train_episodes=100
RUN=experiments/hand_query/pour/remote01
```

### DexJoCo 上的 FlowMatch

```bash
./scripts/download_pretrained.sh
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov3-small
NAME=remote01 ./scripts/remote.sh train flowmatch water_plant eval=dexjoco
RUN=experiments/flowmatch/water_plant/remote01
```

**用启动输出中的 `RUN=...` 定位实验。** 新训练需要独立目录。再次运行同一任务时，更换 `NAME` 或省略它让脚本自动命名，并在本地终端更新 `RUN`。

## 查看进度与续训

```bash
./scripts/remote.sh log "$RUN"
```

按 Ctrl+C 退出日志查看，远端训练继续。训练中断时，先确认原进程已退出且 `$RUN/checkpoints/latest.pt` 存在，再从同一目录[续训](README.md#断点续训)。

```bash
./scripts/remote.sh resume "$RUN"
```

## 两阶段训练

以 [CoLA-Flow](README.md#两阶段训练) 为例，先按上方 [FlowMatch 示例](#dexjoco-上的-flowmatch)准备并上传 `water_plant` 示教与 DINOv3 权重。两个阶段都在服务器上运行。

第一阶段训练时序 VAE，使用 `PRE` 记录预训练目录。

```bash
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
./scripts/remote.sh log "$PRE"
```

确认预训练完成后退出日志查看。第二阶段直接加载远端 VAE 断点，使用新的 `RUN` 记录主策略目录。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

`pull` 将配置、日志、指标和最新断点下载到本地同名目录。取回预训练产物时用 `./scripts/remote.sh pull "$PRE"`，需要历史断点时加 `--all`。

保持 `RUN` 不变，按对应模拟器的[本地评测命令](README.md#运行评测)运行。结果保存在 `$RUN/eval/`，可与本地实验一起[汇总](README.md#批量消融与结果汇总)。
