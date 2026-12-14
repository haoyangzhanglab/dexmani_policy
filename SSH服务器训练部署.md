# SSH 远程训练

在本地准备代码、[示教与权重](data/README.md)，在服务器上训练，再把实验目录取回本地做[闭环评测](README.md#闭环评测与回放)。以下 `./scripts/remote.sh` 命令均在**本地仓库根目录**执行。

## 首次配置

> **代码同步会覆盖远端修改。** `sync`、`train` 和 `resume` 都会同步本地源码，包括未提交的修改。远端 `dexmani_policy/` 和 `scripts/` 中仅在服务器存在的文件会被删除。请在本地维护源码。

1. 在服务器上创建项目目录，准备 Python 环境、GPU、Bash、rsync 和 tmux。本地需要 SSH 和 rsync。
2. 核对 [`remote.sh`](scripts/remote.sh) 开头的 SSH 主机 `HOST`、远端项目目录 `REPO`、解释器 `PYTHON` 和临时目录 `REMOTE_TMPDIR`。默认主机别名为 `dexserver`。
3. 在本地运行 `./scripts/remote.sh sync`，然后在服务器项目根目录用上一步指定的 Python 环境按[安装说明](README.md#安装与数据准备)安装依赖。仅做离线训练时无需安装模拟器。

## 上传数据并启动训练

`data` 按仓库相对路径上传整个目录，保留远端独有的文件。若重新导出的示教改变了字段或回合结构，请使用新目录并用 `zarr_path` 指定路径。

`train <配方> <任务>` 接受与[本地训练](README.md#训练)相同的 Hydra 参数。`GPU` 默认为 0，`NAME` 可指定新的实验名。以下示例任选一个。

### DexManiSim 上的 Hand Query

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 ./scripts/remote.sh train hand_query pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000
```

### DexJoCo 上的 FlowMatch

```bash
./scripts/download_pretrained.sh
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov2-small
GPU=1 ./scripts/remote.sh train flowmatch water_plant +eval=dexjoco_env
```

若在本地完成了[第一阶段预训练](README.md#两阶段训练)，用 `data` 上传产物所在目录，再把第二阶段的 `initialization.*` 参数指向服务器上的对应文件。

## 查看进度与续训

启动后，将终端输出的 `HOST`、`GPU`、`RUN`、`SESSION` 四行赋值复制到本地 Bash 执行。`RUN` 是远端实验的相对路径 `experiments/<配方>/<任务>/<运行名>`。训练在 tmux 中运行，断开 SSH 后仍会继续。

```bash
./scripts/remote.sh log "$RUN"
```

按 Ctrl+C 只会退出日志查看。需要暂停训练时，在训练循环开始后向远端会话发送中断信号。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

训练会完成当前参数更新并保存断点。确认日志显示已保存且原会话已退出后，从同一实验目录继续。

```bash
GPU="$GPU" ./scripts/remote.sh resume "$RUN"
```

续训默认沿用原计划。追加 `--total-steps 150000` 可将目标设为累计 15 万次参数更新，包含已完成的步数。

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

默认取回 `config.yaml`、`metrics.jsonl`、`train.log` 和 `checkpoints/latest.pt`，保存在本地同一相对路径。需要历史 checkpoint 或其他产物时，使用 `./scripts/remote.sh pull "$RUN" --all`。

保留当前 `RUN`，在本地按训练环境选择[评测与回放命令](README.md#闭环评测与回放)。评测结果写入本地 `$RUN/eval/`。
