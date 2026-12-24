# SSH 远程训练

本地准备示教和权重，服务器负责 GPU 训练，取回策略后在本地做[闭环评测与回放](README.md#闭环评测与回放)。服务器无需安装模拟器。下文的 [`scripts/remote.sh`](scripts/remote.sh) 命令均在**本地仓库根目录**执行，使用仓库相对路径。

## 首次配置

1. 确认本地能通过 SSH 登录服务器，两端均已安装 `rsync`。在服务器上准备独立的项目目录、Python 环境和 `tmux`。
2. 在脚本顶部填写 `HOST`（SSH 主机名）、`REPO`（项目目录）、`PYTHON`（Python 解释器）和 `REMOTE_TMPDIR`（临时目录）。后三项均使用服务器上的绝对路径。
   训练和续训共用的 `REMOTE_TMPDIR` 应指向服务器本机可写目录（默认 `/tmp`），避免数据加载进程退出时因 NFS 占用 `.nfs*` 文件而清理失败。示教和实验目录可以继续放在 NFS 上。
3. 在本地执行 `./scripts/remote.sh sync`。随后登录服务器，进入 `REPO`，在 `PYTHON` 对应的环境中[安装训练依赖](README.md#安装与数据准备)。

> **请在本地修改代码。** `sync`、`train` 和 `resume` 都会用本地代码和配置覆盖远端版本，包括本地尚未提交的修改。远端 `dexmani_policy/` 和 `scripts/` 中仅在服务器存在的文件会被删除。示教和视觉权重需用 `data` 单独上传。

## 从上传到取回

### 1. 上传示教并启动训练

以 DexManiSim 的 Pour 任务为例，DP3 只需上传示教。已上传且内容未变的目录可以复用。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 NAME=remote01 ./scripts/remote.sh train dp3 pour dataset.max_train_episodes=100
```

`train` 后依次填写[配方名](README.md#策略配方)、任务名和 Hydra 覆盖项。`GPU` 默认为 `0`。同一配方和任务下，每次新训练使用不同的 `NAME`，省略时自动命名。

### 2. 查看进度与续训

复制启动命令输出的 `RUN=...`，在本地终端执行。后续操作都使用这个实验目录。

```bash
RUN=experiments/dp3/pour/remote01
./scripts/remote.sh log "$RUN"
```

训练在远端 `tmux` 中运行。按 Ctrl+C 退出日志查看或断开 SSH，训练会继续。

若训练中断，确认原进程已退出且已有 `checkpoints/latest.pt`，再执行 `./scripts/remote.sh resume "$RUN"`。主策略、时序 VAE 和 CordViP 编码器支持续训，手姿 VQ-VAE 不支持续训。

### 3. 取回结果并在本地评测

确认训练完成后，在已安装 DexManiSim 的本地环境中执行以下命令。**`pull` 会写入本地同一路径，可能覆盖同名文件。**

```bash
./scripts/remote.sh pull "$RUN"
python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

默认取回最新断点、配置、日志、指标和已导出的码本或编码器。如需完整目录（包括 VQ-VAE 的训练断点），使用 `./scripts/remote.sh pull "$RUN" --all`。

## 语义点云与两阶段训练

以 DexJoCo 的 Water Plant 任务为例。语义点云策略还需要[视觉权重](data/README.md)，默认使用 DINOv3。

```bash
./scripts/download_pretrained.sh dinov3
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov3-small
```

**单阶段训练**　FlowMatch 用 `eval=dexjoco` 切换示教与评测环境。

```bash
NAME=remote01 ./scripts/remote.sh train flowmatch water_plant eval=dexjoco
```

**两阶段训练**　CoLA-Flow 先训练时序 VAE。用 `PRE` 记录第一阶段输出的 `RUN` 路径。

```bash
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
./scripts/remote.sh log "$PRE"
```

确认时序 VAE 训练完成并保存最终断点后，退出日志查看，再启动主策略。两个配方默认使用 DexJoCo，需保持示教划分和动作窗口一致。第二阶段直接读取服务器上的断点。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```

训练完成后，只需取回第二阶段的 `RUN`，按 [DexJoCo 评测说明](README.md#闭环评测与回放)启动模拟器。DQ-RISE 和 CordViP 的配方与加载参数见[两阶段训练](README.md#两阶段训练)。
