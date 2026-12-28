# SSH 远程训练

本地准备示教，服务器训练，本地评测。下方命令均在**本地仓库根目录**执行。

## 首次配置

1. 配好 SSH 登录，两端安装 `rsync`，服务器另需 `tmux` 和 Python 环境。
2. 在 [`scripts/remote.sh`](scripts/remote.sh) 中填写 SSH 主机名 `HOST`、远端独立项目目录 `REPO` 和解释器 `PYTHON`。后两项用绝对路径。
3. 执行 `./scripts/remote.sh sync`，再登录服务器，在 `REPO` 中用指定环境安装[训练依赖](UPGRADE.md)。点云下采样需要单独安装 [PyTorch3D](UPGRADE.md#点云策略)。无需安装模拟器。

> **代码以本地为准。** `sync`、`train` 和 `resume` 都会同步未提交的修改，并删除远端 `dexmani_policy/` 和 `scripts/` 下本地没有的文件。

## 训练与取回

以 DP3 的 Pour 任务为例。数据未变时可跳过上传。`train` 后依次填写[配方名](dexmani_policy/configs/)（不带 `.yaml`）、任务名和可选参数。

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 NAME=remote01 ./scripts/remote.sh train dp3 pour dataset.max_train_episodes=100
RUN=experiments/dp3/pour/remote01
```

`RUN` 取启动时打印的路径。重复实验时换一个 `NAME`，或省略它让脚本自动命名。

| 操作 | 本地命令 | 注意事项 |
| --- | --- | --- |
| 查看日志 | `./scripts/remote.sh log "$RUN"` | Ctrl+C 退出日志，断开 SSH 后训练继续 |
| 中断续训 | `./scripts/remote.sh resume "$RUN"` | 确认原进程已退出且有最新断点。手姿 VQ-VAE 不支持续训 |
| 取回结果 | `./scripts/remote.sh pull "$RUN"` | 默认取回最新断点、配置、日志和预训练产物。加 `--all` 取回全部文件 |
| 本地评测 | `python -m dexmani_policy.evaluate "$RUN" --action-steps 8` | 此例使用 DexManiSim，DexJoCo 需在命令前加 `bash ../dexjoco/scripts/run_policy.sh` |

**注意**　`pull` 可能覆盖本地同路径文件。

## 两阶段训练

以 DexJoCo 的 CoLA-Flow 为例，先训练时序 VAE。

```bash
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
NAME=remote01 ./scripts/remote.sh train pretrain/temporal_vae water_plant
```

**等第一阶段完成后**，用它的实验目录 `PRE` 直接加载服务器上的断点。

```bash
PRE=experiments/pretrain/temporal_vae/water_plant/remote01
NAME=remote01 ./scripts/remote.sh train cola_flow water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt"
```

取回和评测时使用第二阶段的 `RUN`。其他策略见[预训练配方](dexmani_policy/configs/pretrain/)。
