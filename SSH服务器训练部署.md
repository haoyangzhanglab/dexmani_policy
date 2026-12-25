# SSH 远程训练

服务器负责 GPU 训练，无需安装模拟器。数据准备和[闭环评测](README.md#闭环评测与回放)在本地完成。以下命令都在**本地仓库根目录**执行。

## 首次配置

1. 配好 SSH 登录，两端安装 `rsync`。在服务器上准备独立的项目目录、Python 环境和 `tmux`。
2. 在 [`scripts/remote.sh`](scripts/remote.sh) 顶部填写 SSH 主机名 `HOST`，以及远端项目目录 `REPO` 和解释器 `PYTHON` 的绝对路径。
3. 在本地执行 `./scripts/remote.sh sync`。随后登录服务器，进入 `REPO`，在指定环境中[安装训练依赖](README.md#安装与数据准备)。

> **只在本地修改代码。** `sync`、`train` 和 `resume` 会同步本地未提交的修改，并删除远端 `dexmani_policy/` 和 `scripts/` 中本地没有的文件。

## 从上传到取回

**上传并训练**　用仓库相对路径上传示教或权重目录。示教未变时可跳过上传。`train` 后依次填写[配方名](README.md#策略配方)、任务名和可选的训练参数。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 NAME=remote01 ./scripts/remote.sh train dp3 pour dataset.max_train_episodes=100
```

**查看进度**　复制启动时打印的 `RUN=...`。`GPU` 默认是 `0`，`NAME` 省略时自动生成。重复训练同一任务和配方时请换用新名称。

```bash
RUN=experiments/dp3/pour/remote01
./scripts/remote.sh log "$RUN"
```

按 Ctrl+C 退出日志或断开 SSH 后，训练仍会继续。若训练中断，确认原进程已退出且已有 `checkpoints/latest.pt`，执行 `./scripts/remote.sh resume "$RUN"`。手姿 VQ-VAE 不支持续训。

**取回并评测**　训练完成后取回最新断点、配置和日志。需要完整目录时加 `--all`。注意 `pull` 可能覆盖本地同路径文件。

```bash
./scripts/remote.sh pull "$RUN"
python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

## 两阶段训练

以 DexJoCo 的 CoLA-Flow 为例。先上传 Water Plant 示教并训练时序 VAE。将第一阶段输出的 `RUN` 记为 `PRE`。

```bash
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
./scripts/remote.sh log "$PRE"
```

确认第一阶段训练完成后，按 Ctrl+C 退出日志。第二阶段直接使用服务器上的断点。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```

主策略训练完成后，执行 `./scripts/remote.sh pull "$RUN"`，按 [DexJoCo 评测说明](README.md#闭环评测与回放)运行。其他策略的预训练配方和加载参数见[两阶段训练](README.md#两阶段训练)。
