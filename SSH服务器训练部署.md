# SSH 服务器训练部署

## 首次准备

本地使用 Bash 和 rsync，通过 `dexserver` 连接训练机。工作站已有的 `~/.ssh/config` 如下。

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

在新工作站上，将密钥路径换成本机路径，再依次登记公钥。

```bash
ssh-copy-id -i ~/.ssh/id_rsa.pub dexjump
ssh-copy-id -i ~/.ssh/id_rsa.pub dexserver
ssh dexserver
```

本地和服务器均使用 rsync 3.1.3 或更新版本。训练机还需要 Bash 和 tmux。已有项目目录、数据目录或软链接的直接沿用。全新部署时，在**服务器**上将示教、权重和实验目录映射到大容量磁盘。

```bash
mkdir -p /home/zjuri/dexmani_policy /data/project/{robot_data,data,experiments}
cd /home/zjuri/dexmani_policy
ln -sT /data/project/robot_data robot_data
ln -sT /data/project/data data
ln -sT /data/project/experiments experiments
```

若服务器还没有项目文件，在**本地仓库根目录**上传首次安装所需的文件。

```bash
rsync -azs --exclude=__pycache__/ dexmani_policy pyproject.toml requirements.txt dexserver:/home/zjuri/dexmani_policy/
```

在服务器的 `policy` 环境安装依赖，确保 `/home/zjuri/miniconda3/envs/policy/bin/python` 可用。以后依赖变化时手动更新。服务器别名、项目路径和解释器路径集中在 `scripts/remote.sh` 顶部。[安装与数据准备](README.md#安装与数据准备)

## 日常使用

以下命令在**本地仓库根目录**运行。

### 上传示教和预训练权重

`data` 将指定目录的内容增量上传到服务器相同的项目相对路径。按实验需要选择单个 Zarr、整个数据目录或权重目录。远端独有的文件会保留，重新生成的 Zarr 如有结构变化，先手动清理对应的远端旧数据。[数据与预训练权重](data/README.md)

```bash
bash scripts/remote.sh data robot_data/dexmani_sim/pick_apple_messy.zarr
bash scripts/remote.sh data robot_data/dexjoco
bash scripts/remote.sh data data/pretrained
```

### 新训练

`train POLICY TASK` 先增量镜像本地 `dexmani_policy/`（含未提交修改），再从远端项目根目录启动后台 tmux 会话。常规实验共用这份源码。默认使用物理 GPU 0，可通过 `GPU` 切换，训练进程内始终使用 `cuda:0`。

```bash
GPU=2 bash scripts/remote.sh train hand_query pick_apple_messy
```

策略、数据与优化参数逐项传给 Hydra。任务由位置参数 `TASK` 指定，GPU 由 `GPU` 选择，日志和 checkpoint 共用启动时打印的 `Run` 目录。默认路径为 `experiments/<policy>/<task>/<时间戳>_gpu<GPU>/`。用 `NAME` 可指定新的实验目录名，重名会在写入日志前报错。

```bash
NAME=foresight_weight005_seed42 GPU=2 bash scripts/remote.sh train \
    hand_query_foresight pick_apple_messy \
    training.seed=42 agent.foresight_loss_weight=0.05 dataloader.batch_size=64
```

DexJoCo 实验使用对应的任务名和现有配方，例如 `GPU=1 bash scripts/remote.sh train dp3 water_plant +eval=dexjoco_env`。

### 查看日志、停止和续训

记下启动时打印的 `Run` 和 `Session`。例如上面的命名实验可以这样跟踪日志。按 Ctrl-C 退出查看，关闭 SSH 后训练也会继续。

```bash
RUN=experiments/hand_query_foresight/pick_apple_messy/foresight_weight005_seed42
SESSION=hand_query_foresight_pick_apple_messy_foresight_weight005_seed42
bash scripts/remote.sh log "$RUN"
```

查看 GPU、列出会话或请求停止训练，使用原生命令。

```bash
ssh dexserver nvidia-smi
ssh dexserver 'tmux -L dexmani_policy ls'
ssh dexserver "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

训练循环收到 Ctrl-C 后会在更新边界保存 checkpoint。待日志显示已保存且训练退出后，可在原目录续训。`resume` 使用服务器当前源码和原有 `checkpoints/latest.pt`，输出追加到同一个 `train.log`。如需延长训练，在命令末尾加 `--total-steps 150000`。

```bash
GPU=2 bash scripts/remote.sh resume "$RUN"
```

### 回传结果与本地评测

训练结束或停止后，默认取回 `config.yaml`、`metrics.jsonl`、`train.log` 和可独立加载的 `checkpoints/latest.pt`，随后可直接运行闭环评测。[闭环评测与回放](README.md#闭环评测与回放)

```bash
bash scripts/remote.sh pull "$RUN"
python -m dexmani_policy.evaluate "$RUN"
```

需要历史 checkpoint、W&B 日志或远端评测产物时，使用 `bash scripts/remote.sh pull "$RUN" --all`。完整回传保留 `latest.pt` 的相对软链接，跳过原子写入临时文件。两种模式都增量写入本地同一路径，保留本地独有的评测结果、视频和回放。
