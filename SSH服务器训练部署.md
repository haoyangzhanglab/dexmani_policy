# SSH 服务器训练部署

下面用 DP3 在远端 GPU 上训练 DexManiSim 的 `pick_apple_messy`。本地负责同步示教和发起训练，远端保存源码快照、训练日志和 checkpoint。除 SSH 配置外，以下命令均在**本地仓库根目录的同一个 Bash 会话**中运行。

## 1. 连接服务器，确定路径

本地需要 SSH 和 rsync，远端需要 Bash、rsync、tmux、GPU，以及已安装[训练依赖](README.md#安装与数据准备)的 Python 环境。连接示例服务器需要访问其内网。在本地 `~/.ssh/config` 中添加或复用以下别名。

```sshconfig
Host dexserver
    HostName 192.168.88.230
    Port 51822
    User zjuri
```

将 `REPO`、`DATA_ROOT` 和 `PYTHON` 改为远端实际的绝对路径。`REPO` 用于保存源码快照和日志，`DATA_ROOT` 用于示教、权重和本例的实验结果。先确认账号和主机。

```bash
HOST=dexserver
REPO=/home/zjuri/dexmani_policy
DATA_ROOT=/data/project
PYTHON=/home/zjuri/miniconda3/envs/policy/bin/python
ssh "$HOST" 'id -un && hostname'
```

## 2. 同步本次训练的数据

DP3 只需这项任务的 Zarr 示教，可以直接同步到远端的对应目录。其他策略若依赖外部模型，可用同一脚本把本地 `data/pretrained` 同步到 `$DATA_ROOT/data/pretrained`。自行训练的编码器或码本也需先传到服务器，并在启动时通过 `initialization.encoder` 或 `initialization.codebook` 指定远端路径。各策略所需文件见[数据与预训练权重](data/README.md)。

```bash
TASK=pick_apple_messy
DEMO="robot_data/dexmani_sim/$TASK.zarr"
ssh "$HOST" "mkdir -p -- '$DATA_ROOT/robot_data/dexmani_sim' '$DATA_ROOT/data'"
bash scripts/remote/sync_data.sh --host "$HOST" --local "$DEMO" --remote "$DATA_ROOT/$DEMO"
```

## 3. 启动训练并查看日志

每次新实验使用新的 `RUN`。启动脚本会上传当前本地源码的快照，并在远端 tmux 会话中运行。示例选择远端 GPU 0。`--` 之后是策略配方和 Hydra 参数，用法与本地训练一致。

```bash
SEED=42
LOCAL_RUN="experiments/train/dp3/$TASK/$(date +%Y-%m-%d_%H-%M-%S)_seed${SEED}"
RUN="$DATA_ROOT/$LOCAL_RUN"
REMOTE=(--host "$HOST" --repo "$REPO" --data-root "$DATA_ROOT"
        --run "$RUN" --python "$PYTHON" --gpu 0)

bash scripts/remote/train_remote.sh "${REMOTE[@]}" -- dp3 task_name="$TASK" training.seed="$SEED"
```

在 `--` 前加 `--dry-run` 可离线预览启动命令。实际启动后，记下脚本打印的 `Run` 和 `Session`。把会话名填入下例即可持续查看日志，按 Ctrl-C 结束日志查看，训练继续在后台运行。

```bash
SESSION='<启动时打印的 Session>'
ssh "$HOST" "tail -F -- '$REPO/logs/$SESSION.log'"
```

## 4. 停止、续训与取回结果

需要中断训练时，向训练会话发送一次 Ctrl-C。等日志显示 checkpoint 已保存、训练进程已退出后，再续训或取回结果。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

续训使用原来的 `RUN` 和示教。脚本根据 `config.yaml` 找到首次训练的源码快照，从 `checkpoints/latest.pt` 恢复。重新打开终端后，请用原实验路径设置变量。若需增加训练预算，可在下列命令末尾加 `-- --total-steps 150000`，将总更新次数设为 150,000。

```bash
bash scripts/remote/train_remote.sh "${REMOTE[@]}" --resume
```

训练完成或停止后，将实验目录同步回本地。同步后的 `$LOCAL_RUN` 可直接传给[闭环评测](README.md#闭环评测与回放)脚本。

```bash
bash scripts/remote/sync_down.sh --host "$HOST" --remote-run "$RUN" --local-run "$LOCAL_RUN"
```
