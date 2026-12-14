# SSH 服务器训练部署

在本地维护代码和配方，在服务器上训练，取回 checkpoint 后在本地[闭环评测与回放](README.md#闭环评测与回放)。以下 `./scripts/remote.sh` 命令都在**本地仓库根目录**执行。

## 首次准备

1. **本地**准备好 SSH 和 rsync，确认 `ssh dexserver` 可以登录。训练机需要 Bash、rsync、tmux 和可用的 GPU。
2. **服务器**准备 `dex_policy` 环境和项目目录。核对 [remote.sh](scripts/remote.sh) 开头的主机、项目目录、Python 路径与临时目录。项目下的 `robot_data/`、`data/pretrained/` 和 `experiments/` 分别存放示教、视觉权重和实验结果，可链接到数据盘。
3. **本地**执行 `./scripts/remote.sh sync` 上传项目，再在**服务器**的项目根目录按[安装说明](README.md#安装与数据准备)把项目装入 `dex_policy` 环境。只做离线训练时无需安装模拟器。

`train` 和 `resume` 会先同步当前工作区，包括未提交的修改。远端 `dexmani_policy/` 和 `scripts/` 会被本地版本覆盖，远端独有的源码文件也会删除。请在本地修改代码，并避免在同一项目目录混用不同版本。

## 上传示教并开始训练

`data` 按项目相对路径上传目录，并保留远端独有的文件。重新生成的 Zarr 若改变了字段或回合结构，请上传到新目录并用 `zarr_path` 指定。以下示例任选一个运行。

### DexManiSim 上的 Hand Query

```bash
./scripts/remote.sh data robot_data/dexmani_sim/pour.zarr
GPU=0 ./scripts/remote.sh train hand_query pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000
```

### DexJoCo 上的 FlowMatch

先在本地准备 [DINOv2-Small](data/README.md#视觉权重)，再把示教和权重目录一起传到训练机。`+eval=dexjoco_env` 让训练和之后的评测使用同一环境配方。

```bash
./scripts/download_pretrained.sh
./scripts/remote.sh data robot_data/dexjoco/water_plant.zarr
./scripts/remote.sh data data/pretrained/dinov2-small
GPU=1 ./scripts/remote.sh train flowmatch water_plant +eval=dexjoco_env
```

`train <配方> <任务>` 调用 [Hydra 训练入口](dexmani_policy/train.py)，任务名后可追加与本地相同的训练参数。`GPU` 默认为 0。新实验保存在 `experiments/<配方>/<任务>/<运行名>/`，可用 `NAME=run01` 指定新目录名。

[两阶段训练](README.md#两阶段训练)中，时序 VAE 可用 `train` 启动，VQ-VAE 和 CordViP 编码器使用各自的预训练入口。若在本地完成预训练，用 `./scripts/remote.sh data` 上传产物所在目录。第二阶段将 `initialization.codebook`、`initialization.action_vae` 或 `initialization.encoder` 指向远端的对应文件。

## 查看日志与续训

启动后，把终端打印的 `HOST`、`GPU`、`RUN`、`SESSION` 四行赋值复制到本地 Bash 执行。`RUN` 是本次实验的相对路径。训练在远端 tmux 中运行，断开 SSH 后仍会继续。

```bash
./scripts/remote.sh log "$RUN"
```

按 Ctrl+C 退出日志查看。需要中断训练时，向训练会话发送 Ctrl+C。

```bash
ssh "$HOST" "tmux -L dexmani_policy send-keys -t '=$SESSION:' C-c"
```

训练循环会在完成当前参数更新后保存断点。等日志显示已保存、训练进程退出后，从同一目录的 `checkpoints/latest.pt` 续训。

```bash
GPU="$GPU" ./scripts/remote.sh resume "$RUN"
```

默认沿用原训练计划。追加 `--total-steps 150000` 可将总更新次数调整为 15 万，包含已完成的步数。

## 取回结果与本地评测

```bash
./scripts/remote.sh pull "$RUN"
conda activate policy
```

默认取回 `config.yaml`、`metrics.jsonl`、`train.log` 和 `checkpoints/latest.pt`，保存在本地的同一相对路径。需要历史 checkpoint 或其他实验产物时，改用 `./scripts/remote.sh pull "$RUN" --all`。

在本地安装好对应模拟器后，沿用刚取回的 `RUN`，按训练环境选择一条命令。

```bash
# DexManiSim
python -m dexmani_policy.evaluate "$RUN"

# DexJoCo
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --action-steps 8 --deterministic-cudnn --skip-intermediate-observations
```

评测结果写入本地 `$RUN/eval/`。评测种子、成功率统计和回放示例见[闭环评测与回放](README.md#闭环评测与回放)。
