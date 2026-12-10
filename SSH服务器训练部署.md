# SSH 服务器训练部署

下面用 DP3 在远端 GPU 上训练 DexManiSim 的 `pick_apple_messy`。除 SSH 配置外，以下命令均在**本地仓库根目录的同一个 Bash 会话**中运行。

## 1. 连接服务器，确定路径

本地需要 SSH 和 rsync，并能访问跳板机。训练服务器需要 Bash、GNU `realpath`、rsync 3.1.3 或更新版本、tmux、GPU 和已安装训练依赖的 Python 环境。[训练依赖](README.md#安装与数据准备)

当前工作站已配置两跳公钥登录，运行 `ssh dexserver` 即可以 `zjuri` 身份进入训练服务器。SSH、rsync 和远程训练脚本都使用 `dexserver`，由本机通过 `dexjump` 建立连接。

本机 `~/.ssh/config` 的相关设置如下。两跳均使用 `IdentityFile` 指定的密钥。

```sshconfig
Host dexjump
    HostName 192.168.88.195
    Port 51822
    User zjurobot

Host dexserver
    HostName 192.168.88.230
    Port 51822
    User zjuri
    ProxyJump dexjump
    ControlMaster auto
    ControlPath ~/.ssh/dex-%C
    ControlPersist 1h
    ServerAliveInterval 60
    ServerAliveCountMax 5

Host dexjump dexserver
    IdentityFile ~/.ssh/id_rsa
    IdentitiesOnly yes
```

在新工作站上配置时，将 `IdentityFile` 换成该机的密钥路径，再按以下顺序登记对应的公钥。当前工作站已完成登记。

```bash
ssh-copy-id -i ~/.ssh/id_rsa.pub dexjump
ssh-copy-id -i ~/.ssh/id_rsa.pub dexserver
```

同一工作站上的多个终端可以复用训练机连接，空闲 1 小时后自动关闭。用 `ssh -O check dexserver` 查看复用状态，或用 `ssh -O exit dexserver` 提前关闭连接。

将 `REPO`、`DATA_ROOT` 和 `PYTHON` 改为远端实际的绝对路径。`REPO` 是训练和续训共用的项目目录，`DATA_ROOT` 用于示教、权重和实验结果。

```bash
HOST=dexserver
REPO=/home/zjuri/dexmani_policy
DATA_ROOT=/data/project
PYTHON=/home/zjuri/miniconda3/envs/policy/bin/python
ssh "$HOST" 'id -un && hostname'
```

## 2. 同步源码和训练数据

使用 rsync 镜像远程项目中的 `dexmani_policy/`、`scripts/` 和 `tests/`，并更新根目录的 `pyproject.toml`、`requirements.txt` 和 `README.md`。三个镜像路径专用于源码、脚本和测试，已存在的路径必须为实际目录。示教、权重、结果和日志可放在项目根目录下的 `robot_data/`、`data/`、`experiments/` 和 `logs/`。

先用 `--dry-run` 预览变更及 `*deleting` 条目。等使用该源码目录的训练退出后再同步。

```bash
bash scripts/remote/sync_code.sh --dry-run "$HOST" "$REPO"
bash scripts/remote/sync_code.sh "$HOST" "$REPO"
```

DP3 只需这项任务的 Zarr 示教。其他策略的外部权重可同步到 `$DATA_ROOT/data/pretrained`，通过对应的 `initialization` 参数指定远端绝对路径。配方使用相对于项目目录的默认路径时，也可以自行维护项目下的 `data` 或 `robot_data` 链接。[数据与预训练权重](data/README.md)

```bash
TASK=pick_apple_messy
DEMO="robot_data/dexmani_sim/$TASK.zarr"
ssh "$HOST" "mkdir -p -- '$DATA_ROOT/robot_data/dexmani_sim' '$DATA_ROOT/data'"
bash scripts/remote/sync_data.sh --host "$HOST" --local "$DEMO" --remote "$DATA_ROOT/$DEMO"
```

## 3. 启动训练并查看日志

每次新实验使用新的 `RUN`，同一实验目录同时只运行一个训练进程。脚本在远端项目目录启动 tmux 会话，训练配置、指标和 checkpoint 均写入 `--run` 指定的目录。示例选择远端 GPU 0，`--` 之后是策略配方和 Hydra 参数。

```bash
SEED=42
LOCAL_RUN="experiments/dp3/$TASK/$(date +%Y-%m-%d_%H-%M-%S)_seed${SEED}"
RUN="$DATA_ROOT/$LOCAL_RUN"
REMOTE=(--host "$HOST" --repo "$REPO" --run "$RUN" --python "$PYTHON" --gpu 0)

bash scripts/remote/train_remote.sh "${REMOTE[@]}" -- dp3 \
    task_name="$TASK" zarr_path="$DATA_ROOT/$DEMO" training.seed="$SEED"
```

Warm Start 使用新的 `RUN`，在策略配方后加 `initialization.policy=/absolute/path/to/checkpoint.pt`，从已有模型与 Normalizer 开始新的训练。

在 `--` 前加 `--dry-run` 可离线预览启动命令。交互式终端加 `--fg` 可通过 SSH 在前台运行，按 Ctrl-C 请求保存 checkpoint 并退出。后台启动后，记下脚本打印的 `Run` 和 `Session`。按 Ctrl-C 可结束日志查看，训练继续在后台运行。

```bash
SESSION='<启动时打印的 Session>'
ssh "$HOST" "tail -F -- '$REPO/logs/$SESSION.log'"
```

## 4. 停止、续训与取回结果

主策略默认每 20,000 个 optimizer updates 保存一次，可用 `training.save_interval_steps` 调整。正常结束或收到中断信号时也保存，并更新 `checkpoints/latest.pt`。需要中断时，向训练会话发送一次 Ctrl-C，等日志显示 checkpoint 已保存且进程退出后再续训或取回结果。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

续训在同一个项目目录中运行，从原实验的 `checkpoints/latest.pt` 恢复。[续训参数](README.md#训练)放在命令末尾的 `--` 后，例如 `-- --total-steps 150000` 或 `-- --zarr-path /new/data/pick_apple_messy.zarr`。

```bash
bash scripts/remote/train_remote.sh "${REMOTE[@]}" --resume
```

训练完成或停止后，将实验目录同步回本地，再用 `python -m dexmani_policy.evaluate "$LOCAL_RUN"` 运行闭环评测。需要取回 W&B 日志时加 `--with-wandb`。在无显示器的环境中评测 DexJoCo 时，先执行 `export MUJOCO_GL=egl`。[闭环评测与回放](README.md#闭环评测与回放)

```bash
bash scripts/remote/sync_down.sh --host "$HOST" --remote-run "$RUN" --local-run "$LOCAL_RUN"
```
