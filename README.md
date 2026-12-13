# DexMani Policy

用仿真或真机示教训练灵巧操作策略，在 DexManiSim 和 DexJoCo 中进行闭环评测。

[安装与数据](#安装与数据) · [训练](#训练) · [策略配方](#策略配方) · [两阶段训练](#两阶段训练) · [闭环评测与回放](#闭环评测与回放) · [部署](#部署) · [远程训练](SSH服务器训练部署.md)

## 安装与数据

使用 Python 3.10，先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。点云策略还需安装 PyTorch3D。在仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt -e .
```

每个任务的示教存放在一个 Zarr 2 目录中，每步观测与随后执行的动作配对。训练时用 `task_name` 选择任务，也可用 `zarr_path` 指定数据路径。

| 环境 | 默认路径 | 单臂动作 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) · xArm7 + XHand | `robot_data/dexmani_sim/<task>.zarr` | 7 个手臂关节和 12 个手指关节的目标角度 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) · Panda + Allegro | `robot_data/dexjoco/<task>.zarr` | 末端位置、旋转向量和 16 个手指关节的目标角度 |

`flowmatch`、`sat`、`dqrise`、`hantoken`、`cola_flow` 和 `ldp_flow` 需要 RGB、点云和相机内外参。首次训练前运行 `./scripts/download_pretrained.sh` 下载 [DINOv2-Small 权重](data/README.md)。

## 训练

用 `--config-name` 选择[策略配方](#策略配方)。DQ-RISE、CoLA-Flow 和 LDP-Flow 需先完成[预训练](#两阶段训练)。以下示例用 `RUN` 指定新的实验目录，省略 `hydra.run.dir` 时自动保存到 `experiments/<策略>/<任务>/<运行名>/`。

### DexManiSim

用 100 条 `pour` 示教训练 Hand Query，更新 50,000 步。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 hydra.run.dir="$RUN"
```

对照 SAR-HQ 时，将配方和目录名中的 `hand_query` 换成 `sar_hq`。两种策略都保留腕部和五个指尖查询，只有指尖接收触觉力。

**无触觉消融**请加 `agent.encoder.use_tactile=false`，换新目录从头训练。仅将 `agent.encoder.tactile_residual_scale` 设为 0 时，该系数仍会学习。

### DexJoCo

加上 `+eval=dexjoco_env` 切换示教和评测环境。

```bash
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch +eval=dexjoco_env \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

将 `RUN` 设为策略、时序 VAE 或 CordViP 编码器的训练目录，从 `checkpoints/latest.pt` 继续训练。

```bash
python -m dexmani_policy.training.resume --run "$RUN"
```

默认沿用原训练步数。追加 `--total-steps 150000` 可将总步数调整为 15 万，包含已完成的步数。

## 策略配方

点击配方名查看配置。通用参数见 [common.yaml](dexmani_policy/configs/common.yaml)，策略实现见 [policies/](dexmani_policy/agents/policies)。

| 配方 | 环境 | 方法 | 参考 |
| --- | --- | --- | --- |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | DexManiSim | 用腕部与指尖查询点云，触觉力调制指尖查询 | [实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
| [sar_hq](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让动作 token 检索场景几何特征 | [实现](dexmani_policy/agents/action_decoders/backbones/sar_ditx.py) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | DexManiSim | 用手物接触与手臂、手指的协调关系学习观测表示 | [CordViP](https://arxiv.org/abs/2502.08449) · [代码](https://github.com/xuanxuanzzzii/cordvip) |
| [dp](dexmani_policy/configs/dp.yaml) | 两者 | 用 RGB 和本体状态引导动作扩散 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) · [代码](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 两者 | 用 XYZ 点云和本体状态引导动作扩散 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) · [代码](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 两者 | 以 XYZRGB 点云和本体状态为条件，结合流匹配与一致性训练 | [ManiFlow](https://arxiv.org/abs/2509.01819) · [代码](https://github.com/geyan21/ManiFlow_Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 两者 | 融合 RGB 与点云做流匹配，可选 [DeCAL](https://arxiv.org/abs/2609.09119) 手臂与手指动作分解 | [Flow Matching](https://arxiv.org/abs/2210.02747) · [代码](https://github.com/facebookresearch/flow_matching) · [DeCAL 代码](https://github.com/AureleoPKU/DeCAL) |
| [sat](dexmani_policy/configs/sat.yaml) | 两者 | 将每个动作维度的完整轨迹编码为一个 token | [SAT](https://arxiv.org/abs/2603.03960) · [代码](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 两者 | 联合预测手臂动作和手姿排序值，查码本恢复手指目标 | [DQ-RISE](https://arxiv.org/abs/2509.17450) · [代码](https://github.com/rise-policy/DQ-RISE) |
| [hantoken](dexmani_policy/configs/hantoken.yaml) | DexJoCo | 用当前腕部和手指状态初始化查询，一次预测 32 步动作 | [HanToken](https://arxiv.org/html/2612.12561v1) · [项目](https://aus.bot/research/hantoken/) |
| [cola_flow](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | 用时序 VAE 压缩动作段，在潜空间做流匹配 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) · [实现](dexmani_policy/agents/policies/cola_flow.py) |
| [ldp_flow](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | 用点云和本体状态约束动作潜空间 | [LDP](https://arxiv.org/abs/2606.08657) · [实现](dexmani_policy/agents/policies/cola_flow.py) |

DP、DP3（含 `agent.encoder.encoder_type=idp3`）和 CordViP 默认将动作映射到 `[-1, 1]`，并在 DDIM 采样时裁剪。改用均值和标准差归一化时，同时设置 `normalization.action=mean_std agent.decoder.clip_sample=false`。

## 两阶段训练

保持两个阶段的示教顺序和 `dataset.seed` 一致。拟合模型或选择码本用过的示教不能进入策略验证集。

`dataset.max_train_episodes` 限定训练示教条数，`dataset.val_episodes` 指定留出条数。同一次真机示教的多个片段按一条计。主策略只留出验证集，不计算验证损失。

### DQ-RISE 手姿码本

以 DexJoCo 的 Allegro 手为例，先训练 VQ-VAE，再用导出的码本训练策略。

```bash
TASK=water_plant
VQ_RUN="experiments/pretrain/vqvae/$TASK/run01"
python -m dexmani_policy.training.pretrain.action_repr.vqvae \
  --config pretrain/action_repr/vqvae_allegro task_name="$TASK" workspace.output_dir="$VQ_RUN"
python -m dexmani_policy.train --config-name=dqrise +eval=dexjoco_env \
  task_name="$TASK" initialization.codebook="$VQ_RUN/codebook.npz"
```

换用 DexManiSim 的 XHand 时，修改 `TASK`，第一步省略 `--config` 及其参数，第二步省略 `+eval=dexjoco_env`。

[XHand 选码本配方](dexmani_policy/configs/pretrain/action_repr/vqvae_xhand.yaml)（`--config pretrain/action_repr/vqvae_xhand`）按验证误差选择码本，这部分示教也计入训练预算。例如共有 150 条示教时，可用 90 条拟合、10 条选码本，再用这 100 条训练策略，另留 50 条验证。

### CoLA-Flow 与 LDP-Flow

两个阶段使用相同的任务、随机化组和训练窗口。第二阶段冻结 VAE，使用 FlowMatch 的观测编码器和 10 步 Rectified Flow。

| 策略 `POLICY` | 预训练配方 `VAE` | VAE 编码器输入 |
| --- | --- | --- |
| `cola_flow` | [temporal_vae](dexmani_policy/configs/pretrain/action_repr/temporal_vae.yaml) | 动作序列 |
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

首次预训练前生成接触标签。已有 `robot_data/dexmani_sim/cordvip/pour.zarr` 时跳过这一步。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

用带标签的示教预训练编码器，再用原始示教训练策略。

```bash
CORD_RUN=experiments/pretrain/cordvip/pour/run01
python -m dexmani_policy.training.pretrain.obs.cordvip task_name=pour \
  dataset.max_train_episodes=100 workspace.output_dir="$CORD_RUN"
python -m dexmani_policy.train --config-name=cordvip task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 \
  initialization.encoder="$CORD_RUN/encoder.pt"
```

## 闭环评测与回放

将 `RUN` 设为策略训练目录。下面假设模拟器仓库与本项目同级，首次使用时安装对应模拟器。

**DexManiSim**

```bash
python -m pip install -e ../DexMani_Sim
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 固定使用 `rand_obj`。在 Conda 环境 `policy` 中安装，通过 `run_policy.sh` 启动评测和回放。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
RUN=experiments/flowmatch/water_plant/run01
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --weights ema --action-steps 8 --deterministic-cudnn --skip-intermediate-observations
```

默认对同一份 `checkpoints/latest.pt` 用评测种子 0、1、2 各运行 50 回合。DexManiSim 每组内的场景不重复，组间可能重复。报告的**均值 ± 样本标准差**来自三组成功率。比较训练稳定性时，用不同的 `training.seed` 独立训练，再用相同的评测种子测试。

用 `--eval-seeds` 和 `--episodes-per-seed` 调整评测规模，用 `--action-steps` 指定每次重新规划前执行的动作步数。

结果保存在 `$RUN/eval/<评测目录>/result_details.json`。`avg_steps` 统计成功回合中首次满足成功条件的平均步数，`avg_steps_all` 统计全部回合实际执行的平均步数。

### 回放

评测时加 `--save-replay`，将 `EVAL_DIR` 设为包含 `result_details.json` 的目录。按环境选择一条命令，回放种子 0 的第一个回合。

```bash
# DexManiSim
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0

# DexJoCo
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.replay_eval \
  --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

## 部署

[`load_policy()`](dexmani_policy/deployment.py) 接受训练目录或 checkpoint 文件。训练启用 EMA 时默认使用 EMA 权重。每回合重置采样种子，用环境返回的首帧 `first_obs` 补齐观测历史。

```python
from collections import deque
from dexmani_policy.deployment import load_policy

policy = load_policy("experiments/hand_query/pour/run01")
info = policy.info
policy.reset_episode(seed=0)
history = {
    key: deque([first_obs[key].copy()] * info.n_obs_steps, maxlen=info.n_obs_steps)
    for key in info.observation_fields
}
plan = policy.predict(history)
actions = plan[:info.n_action_steps]
```

`plan` 从当前控制步开始，形状为 `[info.future_steps, info.control_action_dim]`，使用物理单位。以默认 Hand Query 为例，输入最近 2 帧，预测 15 步，每次执行前 8 步。

控制周期为 `info.control_dt_s` 秒。每执行一步，将新观测追加到对应的 `history[key]`，执行完本段后重新调用 `policy.predict(history)`。RGB 输入使用 `uint8`，按 `[T, H, W, 3]` 排列。

若 `info.supports_rtc` 为真，可将上一段计划中从当前步开始的剩余动作作为 `rtc_prefix`，并设置 `rtc_guidance_cap > 0` 启用引导。`delay_steps` 是推理期间预计执行的步数，不能超过前缀长度。
