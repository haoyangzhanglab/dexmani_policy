# SSH 服务器训练部署

从本地仓库根目录使用 `scripts/remote.sh` 上传示教、启动训练和取回结果。训练在服务器的 tmux 会话中运行，断开 SSH 后仍会继续。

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

随后从本地上传源码和安装文件。

```bash
rsync -azs --exclude=__pycache__/ dexmani_policy pyproject.toml requirements.txt dexserver:/home/zjuri/zhy/dexmani_policy/
```

训练账户 `zjuri` 使用 Conda 环境 `dex_policy`，其中已安装训练依赖。上传源码后，在服务器上从项目根目录执行 editable 安装，使训练入口加载该目录中的代码。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate dex_policy
cd /home/zjuri/zhy/dexmani_policy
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

`train POLICY TASK` 会先将本地 `dexmani_policy/` 镜像到远端，包括未提交的源码和配置。服务器上的实验共用这份源码。默认使用物理 GPU 0，可用 `GPU` 切换。Hydra 参数直接追加在任务名后。以下示例使用 DexJoCo 示教和评测环境。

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

`resume` 直接使用服务器当前源码，从原实验目录的 `checkpoints/latest.pt` 继续。要延长训练，可在末尾加 `--total-steps 150000` 指定新的总更新步数。

```bash
GPU="$GPU" ./scripts/remote.sh resume "$RUN"
```

## 回传结果与本地评测

训练结束后，默认回传 `config.yaml`、`metrics.jsonl`、`train.log` 和 `checkpoints/latest.pt` 到本地同一路径。需要历史 checkpoint 等完整产物时，执行 `./scripts/remote.sh pull "$RUN" --all`。在已装好对应模拟器的本地环境中运行评测。[闭环评测与回放](README.md#闭环评测与回放)

```bash
./scripts/remote.sh pull "$RUN"
conda activate policy
python -m dexmani_policy.evaluate "$RUN"
```
