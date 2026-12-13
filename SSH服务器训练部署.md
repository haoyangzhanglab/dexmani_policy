# SSH 服务器训练部署

从本地仓库根目录使用 `scripts/remote.sh` 同步代码、上传示教、启动训练和取回结果。新训练和续训都会先同步当前本地工作区，再在服务器的 tmux 会话中启动。断开 SSH 后训练仍会继续。

## Conda 环境

| 执行位置 | 环境名称 | 用途 |
| --- | --- | --- |
| 本地工作站 | `policy` | 开发、评测和回放 |
| 远程训练机 `dexserver`（账户 `zjuri`） | `dex_policy` | 安装上传的项目、训练和续训 |

## 远程项目目录

项目根目录为 `/home/zjuri/zhy/dexmani_policy/`。源码与 Hydra 配方放在家目录，示教、外部权重和实验产物放在 `/data_ssd/zhy/dexmani_policy/`。项目根目录通过三个软链接保留训练配置使用的相对路径。

```text
/home/zjuri/zhy/dexmani_policy/
├── dexmani_policy/                # Python 包，含 configs/
├── pyproject.toml
├── requirements.txt
├── robot_data   -> /data_ssd/zhy/dexmani_policy/robot_data
├── data/
│   └── pretrained -> /data_ssd/zhy/dexmani_policy/pretrained
└── experiments  -> /data_ssd/zhy/dexmani_policy/experiments

/data_ssd/zhy/dexmani_policy/
├── tmp/                          # 远程训练和续训进程的 TMPDIR
├── robot_data/
│   ├── dexmani_sim/<task>.zarr/
│   └── dexjoco/<task>.zarr/
├── pretrained/
│   └── dinov2-small/
└── experiments/
    ├── pretrain/<method>/<task>/<run>/   # 如 encoder.pt、codebook.npz
    └── <policy>/<task>/<run>/
        ├── config.yaml
        ├── metrics.jsonl
        ├── train.log
        ├── checkpoints/
        └── eval/<eval_run>/              # 在执行评测的机器上生成
```

## 首次准备

在本地 `~/.ssh/config` 中配置跳板机和训练机。以下为实验室服务器的配置。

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
```

确认本地能执行 `ssh dexserver`。两端需有 Bash 和 rsync 3.1.3 或更新版本，服务器还需 tmux。数据盘上的 `/data_ssd/zhy/` 已归训练账户 `zjuri` 所有。首次上传前，从本地仓库根目录执行以下命令，以该账户建立目录和软链接。

```bash
ssh dexserver 'bash -se' <<'REMOTE'
repo=/home/zjuri/zhy/dexmani_policy
storage=/data_ssd/zhy/dexmani_policy
mkdir -p "$repo/data"
for entry in robot_data data/pretrained experiments; do
    target="$storage/${entry##*/}"
    mkdir -p "$target"
    if [[ ! "$repo/$entry" -ef "$target" ]]; then
        ln -sT "$target" "$repo/$entry"
    fi
done
REMOTE
```

随后从本地同步项目。日后只更新服务器代码也使用同一命令。

```bash
./scripts/remote.sh sync
```

`sync` 按文件内容镜像本地的 `dexmani_policy/` 和 `scripts/`，包括未提交的修改，清除远端这两个目录中的过时文件，并更新安装文件与项目文档。源码和配方统一在本地修改。项目下的所有实验共用同一份远程源码，切换到另一份实现前，应先结束依赖当前实现的训练。

脚本会创建 `/data_ssd/zhy/dexmani_policy/tmp`，并显式传给 tmux 中的训练和续训进程。在服务器上手动运行 Python 或做首次 editable 安装时，可在当前 shell 设置相同的 `TMPDIR`。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate dex_policy
cd /home/zjuri/zhy/dexmani_policy
export TMPDIR=/data_ssd/zhy/dexmani_policy/tmp
python -m pip install -e .
```

本地 `scripts/remote.sh` 已指向上述项目根目录，使用 `/home/zjuri/.conda/envs/dex_policy/bin/python` 启动训练和续训。脚本通过 SSH 别名 `dexserver` 连接，上传和回传均使用项目相对路径。[远程脚本](scripts/remote.sh)

## 上传数据并启动训练

`data` 将本地目录上传到远端相同的项目相对路径，保留远端独有的文件。若重新生成的 Zarr 改变了字段或回合结构，应上传到新路径并通过 `zarr_path` 指向它。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pick_apple_messy.zarr
GPU=2 ./scripts/remote.sh train hand_query pick_apple_messy
```

按配方上传所需的额外目录。例如，默认 FlowMatch 还需执行 `./scripts/remote.sh data data/pretrained/dinov2-small`。[数据与预训练权重](data/README.md)

`train POLICY TASK` 默认使用物理 GPU 0，可用 `GPU` 切换。Hydra 参数直接追加在任务名后。以下示例使用 DexJoCo 示教和评测环境。

```bash
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
GPU=1 ./scripts/remote.sh train dp3 water_plant +eval=dexjoco_env
```

每次训练创建 `experiments/<policy>/<task>/<时间戳>_gpu<GPU>/`，也可用 `NAME` 指定新的实验目录名。将本次启动输出的 `HOST`、`GPU`、`RUN`、`SESSION` 四行赋值粘贴到本地 Bash，供下面的命令使用。

## 查看日志、停止与续训

```bash
./scripts/remote.sh log "$RUN"
```

按 Ctrl-C 退出日志查看。要停止训练，向对应会话发送 Ctrl-C，等待日志显示 checkpoint 已保存、训练进程退出。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

`resume` 同步当前本地代码后，用[统一续训入口](README.md#训练)读取原实验目录的 `checkpoints/latest.pt` 和其中的训练配方。要延长训练，可在末尾加 `--total-steps 150000` 指定包含已完成步数的总更新步数。

```bash
GPU="$GPU" ./scripts/remote.sh resume "$RUN"
```

## 回传结果与本地评测

训练结束后，默认回传 `config.yaml`、`metrics.jsonl`、`train.log` 和 `checkpoints/latest.pt` 到本地同一路径。需要历史 checkpoint 等完整产物时，执行 `./scripts/remote.sh pull "$RUN" --all`。在已装好对应模拟器的本地环境中运行评测。[闭环评测与回放](README.md#闭环评测与回放)

```bash
./scripts/remote.sh pull "$RUN"
conda activate policy
```

DexManiSim 使用 `python -m dexmani_policy.evaluate "$RUN"`。DexJoCo 使用与示教导出相同的数值设置，在本地项目根目录执行以下命令。

```bash
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```
