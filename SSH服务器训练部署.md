# SSH 远程训练

本地准备[示教与权重](data/README.md)，服务器负责训练，本地取回模型做[闭环评测](README.md#闭环评测与回放)。以下 `./scripts/remote.sh` 命令均在**本地仓库根目录**执行。

## 首次配置

1. 本地安装 SSH 和 rsync，确认能登录服务器。服务器需要 GPU、Bash、rsync、tmux 和 Python 环境。
2. 在 [`remote.sh`](scripts/remote.sh) 开头设置主机别名 `HOST`、远端项目目录 `REPO`、远端解释器 `PYTHON` 和临时目录 `REMOTE_TMPDIR`。在服务器上创建 `REPO` 目录。
3. 本地运行 `./scripts/remote.sh sync`。进入服务器的 `REPO` 目录，在指定的 Python 环境中按[安装说明](README.md#安装与数据准备)安装依赖。离线训练无需安装模拟器。

> **请在本地维护源码。** `sync`、`train` 和 `resume` 会用本地工作区覆盖远端源码，包括尚未提交的修改。远端 `dexmani_policy/` 和 `scripts/` 中仅在服务器存在的文件会被删除。

## 上传数据并启动训练

`data` 按仓库相对路径上传目录，保留远端独有文件。`train <配方> <任务>` 自动同步代码，后面可追加[本地训练](README.md#训练)使用的 Hydra 参数。`GPU` 选择服务器显卡，默认用 0 号卡。

### DexManiSim 上的 Hand Query

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 ./scripts/remote.sh train hand_query pour \
  dataset.max_train_episodes=100 training.total_steps=50000
```

### DexJoCo 上的 FlowMatch

除示教外，还要上传预训练的 DINOv2-Small 权重。

```bash
./scripts/download_pretrained.sh
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov2-small
GPU=1 ./scripts/remote.sh train flowmatch water_plant env=dexjoco
```

[两阶段训练](README.md#两阶段训练)也使用 `train`，例如 `./scripts/remote.sh train pretrain/temporal_vae water_plant`。若第一阶段在本地完成，先用 `data` 上传产物目录，第二阶段通过 `initialization.*` 指向远端对应文件。

## 查看进度与续训

启动后，把终端打印的 `HOST`、`GPU`、`RUN`、`SESSION` 四行赋值复制到本地 Bash 执行。**`RUN` 是本次实验的相对路径**，查看日志、续训和取回结果都使用它。训练在远端 tmux 中运行，断开 SSH 后仍会继续。

```bash
./scripts/remote.sh log "$RUN"
```

Ctrl+C 只退出日志查看。要暂停主策略训练，等训练循环开始后从本地发送中断信号。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

训练器会完成当前更新并保存断点。确认保存成功且原会话已退出，再继续同一实验。VQ-VAE 按轮导出码本，不支持此续训流程。

```bash
GPU="$GPU" ./scripts/remote.sh resume "$RUN"
```

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

`pull` 将配置、日志、指标和最新断点取回本地同名目录。预训练产物 `codebook.npz` 或 `encoder.pt` 也会一并取回。需要历史断点和其他文件时，用 `./scripts/remote.sh pull "$RUN" --all`。

保留 `RUN`，根据训练环境选择[本地评测命令](README.md#运行评测)。结果写入 `$RUN/eval/`，可与本地实验一起[汇总](README.md#批量消融与结果汇总)。
