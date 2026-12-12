# DexMani Policy

从仿真或真机示教中学习灵巧操作策略，在 DexManiSim 和 DexJoCo 中进行闭环评测。

[策略配方](#策略配方) · [训练](#训练) · [两阶段训练](#两阶段训练) · [闭环评测与回放](#闭环评测与回放) · [远程训练](SSH服务器训练部署.md)

## 安装与数据准备

使用 Python 3.10，先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。点云采样和近邻查询还需 PyTorch3D。以下命令均在仓库根目录执行。

```bash
python -m pip install -r requirements.txt -e .
```

每个任务对应一个 Zarr 2 目录。用 `task_name` 选择任务，示教存放在其他位置时追加 `zarr_path=/path/to/task.zarr`。

| 示教来源 | 默认路径 | 本体状态 | 单臂动作 |
| --- | --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) · xArm7 + XHand | `robot_data/dexmani_sim/<task>.zarr` | `joint_state` | `action`，7 个手臂关节和 12 个手指关节的目标角度 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) · Panda + Allegro | `robot_data/dexjoco/<task>.zarr` | `proprio` | `action_rotvec`，末端位置、旋转向量和 16 个手指关节的目标角度 |

Zarr 中的 `data/` 按时间步存放观测和动作，观测采集于本步动作执行前。`meta/episode_ends` 记录回合边界。真机示教按 `source_episodes` 分组，避免同源片段跨越训练集和验证集。

`flowmatch`、`sat`、`dqrise`、`hantoken`、`cola_flow` 和 `ldp_flow` 需要 RGB、点云和相机内外参。首次训练前运行 `./scripts/download_pretrained.sh` 下载 [DINOv2-Small 权重](data/README.md)。

## 训练

用 `--config-name` 选择[策略配方](#策略配方)。实验默认保存到 `experiments/<策略>/<任务>/<运行名>/`，也可用 `hydra.run.dir` 指定新目录。首次训练 DQ-RISE、CoLA-Flow 或 LDP-Flow 时，先看[两阶段训练](#两阶段训练)。

**DexManiSim**　用 100 条 `pour` 示教训练 Hand Query 50,000 步。对照 SAR-HQ 时，将配方和目录名中的 `hand_query` 都换成 `sar_hq`。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 hydra.run.dir="$RUN"
```

**DexJoCo**　加上 `+eval=dexjoco_env` 同时切换示教与评测环境。六个单臂任务为 `water_plant`、`hammer_nail`、`pick_bucket`、`fold_glasses`、`pinch_tongs` 和 `click_mouse`。

```bash
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch +eval=dexjoco_env \
  task_name=water_plant hydra.run.dir="$RUN"
```

| 已有策略 | 操作 |
| --- | --- |
| 续训，恢复进度和优化器状态 | `python -m dexmani_policy.training.resume --run "$RUN"` |
| 热启动，沿用模型和归一化参数，从第 0 步开始 | 指定新输出目录，并在训练命令后追加 `initialization.policy="$RUN/checkpoints/latest.pt"` |

## 两阶段训练

两个阶段使用同一任务和训练回合。用 `dataset.seed` 固定划分，`dataset.max_train_episodes` 限定示教数量，`dataset.val_episodes` 留出验证回合。已有对应权重或码本时，可直接训练策略。

### DQ-RISE 手姿码本

以 DexJoCo 为例，先用 VQ-VAE 从单帧手指目标学习 Allegro 手姿码本，再训练 DQ-RISE。

```bash
TASK=water_plant
VQ_RUN="experiments/pretrain/vqvae/$TASK/run01"
python -m dexmani_policy.training.pretrain.action_repr.vqvae \
  --config pretrain/action_repr/vqvae_allegro task_name="$TASK" workspace.output_dir="$VQ_RUN"
python -m dexmani_policy.train --config-name=dqrise +eval=dexjoco_env \
  task_name="$TASK" initialization.codebook="$VQ_RUN/codebook.npz"
```

换用 DexManiSim 的 XHand 时，修改 `TASK`，第一步使用默认配方（省略 `--config` 及其参数），第二步省略 `+eval=dexjoco_env`。

### CoLA-Flow 与 LDP-Flow

按表选择一组 `POLICY` 和 `VAE`，两阶段使用相同的动作窗口。第二阶段冻结 VAE，在动作潜空间训练 FlowMatch。两阶段的热启动都限于同一任务和随机化组，验证集须避开上游用过的示教。

| 策略 `POLICY` | 预训练配方 `VAE` | VAE 编码器输入 |
| --- | --- | --- |
| `cola_flow` | [temporal_vae](dexmani_policy/configs/pretrain/action_repr/temporal_vae.yaml) | 仅动作序列 |
| `ldp_flow` | [conditional_temporal_vae](dexmani_policy/configs/pretrain/action_repr/conditional_temporal_vae.yaml) | 动作序列、点云和本体状态 |

```bash
TASK=water_plant
POLICY=cola_flow
VAE=temporal_vae
VAE_RUN="experiments/pretrain/$VAE/$TASK/run01"
python -m dexmani_policy.train --config-name="pretrain/action_repr/$VAE" \
  task_name="$TASK" hydra.run.dir="$VAE_RUN"
python -m dexmani_policy.train --config-name="$POLICY" +eval=dexjoco_env \
  task_name="$TASK" initialization.action_vae="$VAE_RUN/checkpoints/latest.pt"
```

### CordViP 观测编码器

编码器使用带接触标签的示教，策略使用原始示教。若已生成 `robot_data/dexmani_sim/cordvip/<task>.zarr`，可跳过标签生成。

```bash
TASK=pour
CORD_RUN="experiments/pretrain/cordvip/$TASK/run01"
split=(dataset.seed=42 dataset.max_train_episodes=100)

# 生成接触标签
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path "robot_data/dexmani_sim/$TASK.zarr"

python -m dexmani_policy.training.pretrain.obs.cordvip task_name="$TASK" "${split[@]}" \
  workspace.output_dir="$CORD_RUN"
python -m dexmani_policy.train --config-name=cordvip task_name="$TASK" "${split[@]}" \
  initialization.encoder="$CORD_RUN/encoder.pt" training.loop.total_train_steps=50000
```

## 闭环评测与回放

将 `RUN` 设为策略训练目录。默认读取 `$RUN/checkpoints/latest.pt`，用种子 0、1、2 各运行 50 回合。先按种子计算成功率，再报告**均值 ± 样本标准差**。逐回合结果保存在 `$RUN/eval/<评测目录>/result_details.json`。

以下示例假设模拟器仓库与本项目同级。首次评测时安装对应模拟器。

**DexManiSim**

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 固定使用 `rand_obj`。在 Conda 环境 `policy` 中安装，评测和回放均通过 `run_policy.sh` 启动。以下示例使用 EMA 权重，每执行 8 步重新规划。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --weights ema --action-steps 8 --deterministic-cudnn --skip-intermediate-observations
```

**回放**　在评测命令末尾追加 `--save-replay`，将 `EVAL_DIR` 设为包含 `result_details.json` 的目录。以下命令回放种子 0 的第一个回合。

```bash
# DexManiSim
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

```bash
# DexJoCo
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.replay_eval \
  --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

## 策略配方

CoLA-Flow 和 LDP-Flow 借鉴各自论文的动作表示，统一使用 FlowMatch 的观测编码器和 10 步 Rectified Flow，便于对照。

| 配方 | 仿真环境 | 方法 | 参考 |
| --- | --- | --- | --- |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | DexManiSim | 用腕部与指尖查询场景点云，触觉力调制指尖查询。 | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
| [sar_hq](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让动作 token 检索场景几何特征。 | [本仓库实现](dexmani_policy/agents/action_decoders/backbones/sar_ditx.py) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | DexManiSim | 利用手物接触和手臂、手指的协调关系学习观测表示。 | [CordViP](https://arxiv.org/abs/2502.08449) · [代码](https://github.com/xuanxuanzzzii/cordvip) |
| [dp](dexmani_policy/configs/dp.yaml) | 两者 | 根据 RGB 和本体状态，用扩散模型生成动作序列。 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) · [代码](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 两者 | 用 XYZ 点云和本体状态引导动作扩散。 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) · [代码](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 两者 | 以 XYZRGB 点云和本体状态为条件，结合流匹配与一致性训练。 | [ManiFlow](https://arxiv.org/abs/2509.01819) · [代码](https://github.com/geyan21/ManiFlow_Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 两者 | 融合 RGB 与点云，用流匹配生成动作。可选用 [DeCAL](https://arxiv.org/abs/2609.09119) 的手臂与手指动作分解。 | [Flow Matching](https://arxiv.org/abs/2210.02747) · [代码](https://github.com/facebookresearch/flow_matching) · [DeCAL 代码](https://github.com/AureleoPKU/DeCAL) |
| [sat](dexmani_policy/configs/sat.yaml) | 两者 | 将每个动作维度的完整轨迹编码为一个 token。 | [SAT](https://arxiv.org/abs/2603.03960) · [代码](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 两者 | 联合预测手臂动作和手姿排序值，查码本恢复手指目标。 | [DQ-RISE](https://arxiv.org/abs/2509.17450) · [代码](https://github.com/rise-policy/DQ-RISE) |
| [hantoken](dexmani_policy/configs/hantoken.yaml) | DexJoCo | 以当前腕部和手指状态初始化查询，一次预测 32 步动作。 | [HanToken](https://arxiv.org/html/2612.12561v1) · [项目](https://aus.bot/research/hantoken/) |
| [cola_flow](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | 用时序 VAE 压缩动作段，在潜空间做流匹配。 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) · [本仓库实现](dexmani_policy/agents/policies/cola_flow.py) |
| [ldp_flow](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | 用点云与本体状态约束动作潜空间，再训练流匹配策略。 | [LDP](https://arxiv.org/abs/2606.08657) · [本仓库实现](dexmani_policy/agents/policies/cola_flow.py) |

## 部署

用 [`load_policy()`](dexmani_policy/deployment.py) 加载策略目录或 checkpoint，再调用 `predict(observation)` 获取物理单位下的动作序列。
