# SSH 远程训练

在本地准备[示教与权重](data/README.md)，用服务器 GPU 训练，取回断点后在本地[闭环评测](README.md#闭环评测与回放)。以下命令均在**本地仓库根目录**执行。

## 首次配置

1. 确认本地能通过 SSH 登录服务器，两端均有 rsync。服务器还需 Bash、tmux 和可用的 GPU 环境。
2. 在服务器创建项目目录。在 [remote.sh](scripts/remote.sh) 开头填写主机别名 `HOST`、远端项目目录 `REPO`、Python 解释器路径 `PYTHON` 和可写的临时目录 `REMOTE_TMPDIR`。
3. 本地运行 `./scripts/remote.sh sync`，再登录服务器，在 `REPO` 下用指定的 Python 环境[安装训练依赖](README.md#安装与数据准备)。离线训练无需模拟器。

> **同步会覆盖远端代码。** `sync`、`train` 和 `resume` 都以本地工作区为准，包括未提交的修改。远端 `dexmani_policy/` 和 `scripts/` 中独有的文件会被删除。示教与权重通过 `data` 单独上传，保留远端独有文件。

## 上传数据并启动训练

`data` 按仓库相对路径上传目录。`train` 依次接收配方名、任务名和 [Hydra 参数](README.md#训练)。`GPU` 选择服务器显卡，默认使用 0 号卡。按环境选一组命令即可。

**DexManiSim · Hand Query**

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 ./scripts/remote.sh train hand_query pour \
  dataset.max_train_episodes=100 training.total_steps=50000
```

**DexJoCo · FlowMatch**

```bash
./scripts/download_pretrained.sh dinov2
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov2-small
GPU=1 ./scripts/remote.sh train flowmatch water_plant env=dexjoco
```

**将启动后打印的 `HOST`、`GPU`、`RUN`、`SESSION` 四行赋值复制到本地 Bash 执行。** `RUN` 是实验目录的相对路径，`SESSION` 是远端 tmux 会话名。断开 SSH 后训练会继续。

## 查看进度与续训

```bash
./scripts/remote.sh log "$RUN"
```

Ctrl+C 只退出日志查看。要暂停主策略训练，等训练循环开始后执行以下命令。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

训练器完成当前更新后保存断点。确认保存成功且原会话退出，再从同一目录续训。

```bash
GPU="$GPU" ./scripts/remote.sh resume "$RUN"
```

若计划[分段训练](README.md#断点续训)，可在 `train` 末尾加 `+max_updates=5000`，在 `resume` 末尾加 `--max-updates 5000`。两者都只限制本次更新次数。

## 取回结果并在本地评测

```bash
./scripts/remote.sh pull "$RUN"
```

`pull` 将配置、日志、指标、最新断点及已有的 `codebook.npz`、`encoder.pt` 取回本地同名目录。需要历史断点时，用 `./scripts/remote.sh pull "$RUN" --all` 取回完整目录。

沿用 `RUN`，按训练环境选择[本地评测命令](README.md#运行评测)。结果写入 `$RUN/eval/`，可与本地实验一起[汇总](README.md#批量消融与结果汇总)。

## 两阶段训练

以 [CoLA-Flow](README.md#两阶段训练) 为例，先执行上面 DexJoCo 示例中的下载和上传命令，再训练时序 VAE。

```bash
GPU=1 ./scripts/remote.sh train pretrain/temporal_vae water_plant
```

在本地执行打印的四行赋值。等 VAE 训练完成，将其远端目录记为 `PRE`，直接用服务器上的断点启动主策略。

```bash
PRE="$RUN"
GPU="$GPU" ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
```

执行新打印的四行赋值，后续查看日志、续训和取回结果都使用主策略的 `RUN`。
