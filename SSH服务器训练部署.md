# SSH 服务器训练部署

在本地仓库根目录的同一个 Bash 会话中执行。示例使用 DP3 训练 `pick_apple_messy`。本地需要 SSH 和 rsync，远端需要 Bash、rsync、tmux、GPU 和已安装项目依赖的 Python 环境。

## SSH 登录

在能访问服务器内网的本机终端执行以下命令，按提示输入 `zjuri` 的密码。登录后用 `exit` 返回本机。

```bash
ssh -p 51822 zjuri@192.168.88.230
```

同步和训练脚本通过 `--host` 共用 SSH 别名。若本机 `~/.ssh/config` 已有相同地址和端口的 `dexserver` 条目，可直接复用，否则加入以下配置。

```sshconfig
Host dexserver
    HostName 192.168.88.230
    Port 51822
```

在本机设置后续命令共用的 `HOST`，显式指定登录账号。运行下面的检查，第一行应为 `zjuri`，第二行为远端主机名。

```bash
HOST=zjuri@dexserver
ssh "$HOST" 'id -un && hostname'
```

## 准备与同步

将以下示例路径改为远端实际的绝对路径。新训练使用新的 `RUN`。

```bash
REPO=/home/zjuri/dexmani_policy
DATA_ROOT=/data/project
SEED=42
LOCAL_RUN="experiments/train/dp3/pick_apple_messy/$(date +%Y-%m-%d_%H-%M-%S)_seed${SEED}"
RUN="$DATA_ROOT/$LOCAL_RUN"
PYTHON=/home/zjuri/miniconda3/envs/policy/bin/python

printf -v REMOTE_DIRS '%q ' "$DATA_ROOT/robot_data" "$DATA_ROOT/data"
ssh "$HOST" "mkdir -p -- $REMOTE_DIRS"
for name in robot_data data; do
  bash scripts/remote/sync_data.sh --host "$HOST" \
    --local "$name" --remote "$DATA_ROOT/$name"
done
```

同步命令加 `--dry-run` 可连接远端预览。策略若需要另行训练的编码器或码本，将权重同步到远端，再用初始化参数指定绝对路径。 [初始化权重](data/README.md)

## 启动与日志

新训练会同步一份源码快照，默认在远端 tmux 后台运行，产物写入 `RUN`。`config.yaml` 中的 `remote_source` 指向这份快照，`code_revision` 记录上传前本地源码的 Git commit 和 dirty 状态。

```bash
REMOTE=(--host "$HOST" --repo "$REPO" --data-root "$DATA_ROOT" \
  --run "$RUN" --python "$PYTHON" --gpu 0)

bash scripts/remote/train_remote.sh "${REMOTE[@]}" -- \
  dp3 task_name=pick_apple_messy training.seed="$SEED"
```

在 `--` 前加 `--dry-run` 可离线预览启动命令，加 `--fg` 可在 SSH 前台运行。`--gpu 0` 选择远端卡号，进程内用 `cuda:0` 访问所选 GPU。查看日志时，将 `LOG` 替换为脚本打印的路径。

```bash
LOG=/absolute/path/to/training.log
ssh "$HOST" "tail -F -- $(printf '%q' "$LOG")"
```

停止训练时，用脚本打印的 Session 替换示例值，向训练进程发送一次 Ctrl-C。等待训练保存并退出后再续训或取回结果。

```bash
SESSION=dex_20260101_120000_1234_5678
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

## 续训与取回

续训沿用原来的 `RUN`，读取首次训练的源码快照及 `checkpoints/latest.pt`。每个实验目录同时只运行一个训练进程。训练和续训使用同一份 Zarr，重新导出的数据用新路径和新实验目录。

```bash
bash scripts/remote/train_remote.sh "${REMOTE[@]}" --resume
```

需要把总预算设为 150,000 次 optimizer updates 时，在命令末尾加 `-- --total-steps 150000`。续训从保存的步数开始使用新预算对应的学习率。训练退出后可取回结果，加 `--dry-run` 可预览，加 `--with-wandb` 可同时取回 W&B 数据。

```bash
bash scripts/remote/sync_down.sh --host "$HOST" \
  --remote-run "$RUN" --local-run "$LOCAL_RUN"
```
