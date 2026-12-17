# SSH 远程训练

本地准备代码和数据，服务器用 GPU 训练，取回断点后在本地[闭环评测](README.md#闭环评测与回放)。服务器无需安装模拟器。

所有 `./scripts/remote.sh` 命令均在**本地仓库根目录**执行。脚本使用仓库相对路径，两端的示教、权重和实验目录结构一致。

## 首次配置

> **同步以本地工作区为准。** `sync`、`train` 和 `resume` 会同步未提交的改动，并删除远端 `dexmani_policy/` 和 `scripts/` 中本地没有的文件。请将远端独有文件放在这两个目录之外。示教、权重和实验结果单独传输。

1. **服务器**　创建独立的项目目录，准备 GPU、Python 环境、`tmux` 和 `rsync`。
2. **本地**　确认 SSH 登录和 `rsync` 可用。编辑 [`scripts/remote.sh`](scripts/remote.sh) 中的 `HOST`（SSH 别名）、`REPO`（远端项目目录）、`PYTHON`（远端解释器）和 `REMOTE_TMPDIR`（远端可写临时目录）。
3. **本地**　执行 `./scripts/remote.sh sync` 上传代码。
4. **服务器**　进入 `REPO`，在 `PYTHON` 对应的环境中[安装训练依赖](README.md#安装与数据准备)。

## 选择实验并启动训练

按环境选择示例。用 `data` 上传[示教与权重](data/README.md)，已上传的目录可复用。`train` 后依次填写[策略配方](README.md#策略配方)、任务名和 Hydra 参数。

- 默认使用 GPU 0，换卡可在本地先执行 `export GPU=1`。
- 每次新训练更换 `NAME`，省略时自动命名。**在本地终端执行启动输出中的 `RUN=...`**，后续命令用它定位实验。示例路径对应 `NAME=remote01`。

### DexManiSim 上的 Hand Query

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
NAME=remote01 ./scripts/remote.sh train hand_query pour dataset.max_train_episodes=100
RUN=experiments/hand_query/pour/remote01
```

### DexJoCo 上的 FlowMatch 或 CoLA-Flow

两者都使用 `water_plant` 示教和 DINOv3 权重。上传后选择单阶段或两阶段训练。

```bash
./scripts/download_pretrained.sh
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

[CoLA-Flow](README.md#两阶段训练) 的第一阶段训练时序 VAE，用 `PRE` 记录预训练目录。

```bash
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
./scripts/remote.sh log "$PRE"
```

确认第一阶段完成后按 Ctrl+C 退出日志查看。第二阶段直接读取远端 VAE 断点，在潜空间训练动作策略。

```bash
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
RUN=experiments/cola_flow/water_plant/remote01
```

## 查看进度与续训

```bash
./scripts/remote.sh log "$RUN"
```

训练在远端 `tmux` 中运行，退出日志查看或断开 SSH 后仍会继续。若训练中断，先确认原进程已退出且远端 `$RUN/checkpoints/latest.pt` 存在，再执行 `./scripts/remote.sh resume "$RUN"`。

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

`pull` 下载配置、日志、指标、最新断点及已有的码本或编码器，可能覆盖本地同名文件。取回预训练产物用 `./scripts/remote.sh pull "$PRE"`，下载完整实验目录时加 `--all`。

保持 `RUN` 不变，按对应模拟器的[本地评测命令](README.md#运行评测)运行。结果保存在 `$RUN/eval/`，可与本地实验一起[汇总](README.md#批量消融与结果汇总)。
