# DexMani Policy

用仿真或真机示教学习灵巧操作策略，在 DexManiSim 和 DexJoCo 中闭环评测。项目把观测编码、动作表示和动作生成分开，便于在相同示教和评测条件下比较点云、视觉与触觉方法。

[整体架构](#整体架构) · [安装与数据准备](#安装与数据准备) · [训练](#训练) · [策略配方](#策略配方) · [两阶段训练](#两阶段训练) · [闭环评测与回放](#闭环评测与回放) · [部署](#部署) · [SSH 远程训练](SSH服务器训练部署.md)

## 整体架构

- **训练**　示教轨迹 → 采样观测与动作窗口 → 计算策略损失 → 更新模型 → 保存 checkpoint
- **闭环**　观测历史 → 预测动作序列 → 执行前几步 → 更新观测历史 → 重新预测

| 核心模块 | 职责 | 代码入口 |
| --- | --- | --- |
| 实验配方 | 选择策略、输入模态、动作空间和评测环境 | [策略配置](dexmani_policy/configs) · [环境配置](dexmani_policy/configs/eval) |
| 示教采样 | 按来源划分示教，在单条轨迹内采样对齐的观测和动作 | [数据集](dexmani_policy/datasets/demonstration.py) · [窗口采样](dexmani_policy/datasets/sampler.py) |
| 观测编码 | 将图像、点云、本体状态或触觉编码为动作预测的条件 | [观测编码器](dexmani_policy/agents/obs_encoder) · [多模态融合](dexmani_policy/agents/obs_encoder/rgb_point.py) |
| 动作生成 | 策略选择动作表示和训练目标，推理时将预测还原为物理动作 | [Policy](dexmani_policy/agents/policies/base.py) · [动作表示](dexmani_policy/agents/action_repr) · [扩散](dexmani_policy/agents/action_decoders/diffusion.py) · [流匹配](dexmani_policy/agents/action_decoders/flow.py) |
| 训练 | 拟合归一化参数，加载预训练权重，更新模型并保存断点 | [数据准备](dexmani_policy/training/data.py) · [初始化](dexmani_policy/training/initialization.py) · [Trainer](dexmani_policy/training/trainer.py) |
| 推理与评测 | 恢复策略，维护观测历史，执行动作并统计回合结果 | [部署接口](dexmani_policy/deployment.py) · [环境执行器](dexmani_policy/env_runner/base.py) · [评测](dexmani_policy/evaluation/rollout.py) |

以 Hand Query 为例，训练窗口长 16 步（`horizon`），覆盖上一步、当前步和之后的 14 步。策略读取最近 2 帧观测（`n_obs_steps`），返回从当前步起的 15 步动作。环境执行前 8 步（`n_action_steps`）后，策略根据最新两帧重新预测。

## 安装与数据准备

在 Python 3.10 环境中先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。使用最远点采样或近邻分组的点云模型还需安装匹配的 PyTorch3D。以下命令均在仓库根目录执行。

```bash
python -m pip install -r requirements.txt -e .
```

按[数据与视觉权重说明](data/README.md)准备任务对应的 Zarr 示教。以下两个示例分别使用 `robot_data/dexmani_sim/pour.zarr` 和 `robot_data/dexjoco/water_plant.zarr`。离线训练无需安装模拟器。

## 训练

[训练入口](dexmani_policy/train.py)用 `--config-name` 选择[策略配方](#策略配方)，用 `task_name` 选择任务。每次新实验使用独立目录，示例中用 `RUN` 表示。省略 `hydra.run.dir` 时，结果自动保存到 `experiments/<策略>/<任务>/<运行名>/`。

### DexManiSim

用 100 条 `pour` 示教训练 Hand Query，共进行 50,000 次优化器更新。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 \
  hydra.run.dir="$RUN"
```

将配方和目录名中的 `hand_query` 换成 `sar_hq` 可对比动作引导的场景检索。做无触觉消融时，换新目录并加 `agent.encoder.use_tactile=false`，保留腕部和指尖的位置查询。

### DexJoCo

加 `+eval=dexjoco_env` 同时切换示教路径、本体状态、动作目标和评测环境。FlowMatch 使用标定后的 RGB 和点云，首次训练前下载视觉权重。

```bash
./scripts/download_pretrained.sh
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch +eval=dexjoco_env \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

首次调试可在训练命令末尾加 `+max_updates=5`。训练会在 5 次优化器更新后保存退出，保留原学习率计划。启用梯度累积时，多批数据对应一次更新。

训练目录中的 `config.yaml` 记录实际配方，`metrics.jsonl` 记录训练指标。将 `RUN` 设为已有实验目录，用下面的命令从 `checkpoints/latest.pt` 继续训练。

```bash
python -m dexmani_policy.training.resume --run "$RUN"
```

[续训入口](dexmani_policy/training/resume.py)支持主策略、时序 VAE 和 CordViP 编码器。`--total-steps 150000` 把目标调整为累计 15 万次更新。若同一份示教移到了其他路径，用 `--zarr-path` 指定新位置。

## 策略配方

[公共配置](dexmani_policy/configs/common.yaml)定义窗口和训练默认值。下表按本仓库的[策略实现](dexmani_policy/agents/policies)列出支持的环境，点击配方名可查看 YAML。在训练命令后加 `--cfg job --resolve` 可预览 Hydra 合并后的配置。

| 配方 | 支持环境 | 主要方法 | 参考 |
| --- | --- | --- | --- |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | DexManiSim | 用腕部与五个指尖查询场景点云，触觉力调制对应的指尖查询 | [手部查询](dexmani_policy/agents/obs_encoder/hand_query.py) |
| [sar_hq](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让动作 token 直接检索场景几何特征 | [空间检索](dexmani_policy/agents/action_decoders/backbones/sar_ditx.py) |
| [dp](dexmani_policy/configs/dp.yaml) | 两者 | RGB 与本体状态引导动作扩散 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) · [代码](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 两者 | XYZ 点云与本体状态引导动作扩散 | [DP3](https://arxiv.org/abs/2403.03954) · [代码](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | DexManiSim | 用手部和物体点云建模交互，可用接触与协调任务预训练编码器 | [CordViP](https://arxiv.org/abs/2502.08449) · [代码](https://github.com/xuanxuanzzzii/cordvip) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 两者 | 以 XYZRGB 点云和本体状态为条件，联合训练流匹配与一致性目标 | [ManiFlow](https://arxiv.org/abs/2509.01819) · [代码](https://github.com/geyan21/ManiFlow_Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 两者 | 将 RGB 特征对齐到点云局部区域，用 DiT-X 预测动作速度场 | [Flow Matching](https://arxiv.org/abs/2210.02747) · [代码](https://github.com/facebookresearch/flow_matching) |
| [sat](dexmani_policy/configs/sat.yaml) | 两者 | 将每个动作维度的整段轨迹编码为一个 token | [SAT](https://arxiv.org/abs/2603.03960) · [代码](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 两者 | 联合预测手臂动作与手姿排序值，查码本恢复手指目标 | [DQ-RISE](https://arxiv.org/abs/2509.17450) · [代码](https://github.com/rise-policy/DQ-RISE) |
| [hantoken](dexmani_policy/configs/hantoken.yaml) | DexJoCo | 用当前腕部与手指状态初始化查询，一次预测 32 步动作 | [HanToken](https://aus.bot/research/hantoken/) |
| [cola_flow](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | 将动作段压缩到时序 VAE 的潜空间，在其中学习流匹配 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) |
| [ldp_flow](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | 编码动作段时加入点云与本体状态，再学习潜空间流匹配 | [LDP](https://arxiv.org/abs/2606.08657) |

- DP、DP3 和 CordViP 共用 [U-Net 与 DDIM](dexmani_policy/configs/diffusion.yaml)。DP3 可用 `agent.encoder.encoder_type=idp3` 切换点云编码器。
- Hand Query 与 FlowMatch 共用 [DiT-X 与 Rectified Flow](dexmani_policy/configs/ditx_flow.yaml)。可用 `agent.backbone.factorized=true` 对比 [DeCAL](https://github.com/AureleoPKU/DeCAL) 的手臂与手指分开编码方式。
- FlowMatch、SAT 和 HanToken 共用 [RGB 与点云融合配置](dexmani_policy/configs/rgb_point.yaml)。DQ-RISE、CoLA-Flow 和 LDP-Flow 继承 FlowMatch，主要改变动作表示。

## 两阶段训练

DQ-RISE 需要手姿码本，CoLA-Flow 和 LDP-Flow 需要时序 VAE。CordViP 的编码器预训练可选。两阶段保持示教顺序和 `dataset.seed` 一致，拟合模型或选择码本用过的示教都应计入训练预算，避免进入策略验证集。

### DQ-RISE 手姿码本

先在单帧手指关节目标上训练 VQ-VAE，再把 `codebook.npz` 传给策略。以下示例使用 DexJoCo 的 Allegro 手。

```bash
TASK=water_plant
VQ_RUN="experiments/pretrain/vqvae/$TASK/run01"
python -m dexmani_policy.training.pretrain.action_repr.vqvae \
  --config pretrain/action_repr/vqvae_allegro task_name="$TASK" workspace.output_dir="$VQ_RUN"
python -m dexmani_policy.train --config-name=dqrise +eval=dexjoco_env \
  task_name="$TASK" initialization.codebook="$VQ_RUN/codebook.npz"
```

DexManiSim 的 XHand 可用默认 [vqvae](dexmani_policy/configs/pretrain/action_repr/vqvae.yaml) 从最后一轮导出码本。将 `TASK` 换为 `pour`，省略第一步的 `--config pretrain/action_repr/vqvae_allegro` 和第二步的 `+eval=dexjoco_env`。也可用 [vqvae_xhand](dexmani_policy/configs/pretrain/action_repr/vqvae_xhand.yaml) 按留出示教上的关节角误差选择码本。

### CoLA-Flow 与 LDP-Flow

两阶段使用相同的任务、随机化组和训练窗口。时序 VAE 配方已选用 DexJoCo。第二阶段加载 `checkpoints/latest.pt`，冻结 VAE，在潜空间训练动作生成模型。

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

先为手部和物体点云生成接触标签。已有 `robot_data/dexmani_sim/cordvip/pour.zarr` 时跳过这一步。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

用带标签的数据预训练编码器，再加载 `encoder.pt`，在原始示教上训练扩散策略。

```bash
CORD_RUN=experiments/pretrain/cordvip/pour/run01
python -m dexmani_policy.training.pretrain.obs.cordvip task_name=pour \
  dataset.max_train_episodes=100 workspace.output_dir="$CORD_RUN"
python -m dexmani_policy.train --config-name=cordvip task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 \
  initialization.encoder="$CORD_RUN/encoder.pt"
```

## 闭环评测与回放

[评测入口](dexmani_policy/evaluate.py)从策略目录的 `checkpoints/latest.pt` 恢复模型和评测环境。训练启用 EMA 时默认使用 EMA 权重。下面假设模拟器与本仓库同级，首次评测时安装对应的模拟器。

**DexManiSim**

```bash
python -m pip install -e ../DexMani_Sim
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 使用 `rand_obj` 评测。在 Conda 环境 `policy` 中安装，评测和回放均通过 `run_policy.sh` 启动。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
RUN=experiments/flowmatch/water_plant/run01
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --action-steps 8 --deterministic-cudnn --skip-intermediate-observations
```

**评测协议**　默认对同一 checkpoint 用评测种子 0、1、2 各运行 50 回合，报告三组成功率的均值和样本标准差。比较训练稳定性时，用不同的 `training.seed` 独立训练，再用相同的评测种子测试各模型。

**结果解读**　`$RUN/eval/<评测目录>/result_details.json` 保存各回合结果和[汇总指标](dexmani_policy/evaluation/metrics.py)。`avg_steps` 统计成功回合首次满足成功条件的平均步数，`avg_steps_all` 统计全部回合实际执行的平均步数。

### 回放单个回合

评测时加 `--save-replay` 保存初始状态与动作，随后用 [replay_eval](dexmani_policy/replay_eval.py) 回放并导出到 `$EVAL_DIR/exports/`。下面以 DexManiSim 为例。在 DexJoCo 中使用对应的 `RUN`，并在两条 `python` 命令前加 `bash ../dexjoco/scripts/run_policy.sh`。

```bash
RUN=experiments/hand_query/pour/run01
EVAL_DIR="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL_DIR"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

## 部署

[`load_policy()`](dexmani_policy/deployment.py) 接受策略训练目录或 checkpoint 文件。每回合先重置采样种子，用环境返回的首帧 `first_obs` 补齐观测历史。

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

`plan` 是从当前步开始的物理动作序列，形状为 `[info.future_steps, info.control_action_dim]`。按 `info.control_dt_s` 指定的控制周期执行动作，每步将新观测追加到对应的 `history[key]`。执行完这一段后重新预测。

接入真机前核对 `info.action_mode`、坐标系、动作维度和控制周期。若 `info.supports_rtc` 为真，可用上一段计划中尚未执行的动作作为 `rtc_prefix`，配合正的 `rtc_guidance_cap` 启用 [RTC 前缀引导](dexmani_policy/agents/action_decoders/rtc.py)。
