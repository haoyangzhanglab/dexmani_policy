# DexMani Policy

DexMani Policy 用仿真或真机示教学习灵巧操作策略，在 DexManiSim 和 DexJoCo 中进行闭环评测。研究重点是如何利用视觉、点云和触觉感知手物关系，以及如何表示和生成连续的手臂与手指动作。

[示教与权重](data/README.md) · [本地训练](#安装与数据准备) · [SSH 远程训练](SSH服务器训练部署.md) · [闭环评测与回放](#闭环评测与回放) · [策略配方](#策略配方) · [两阶段训练](#两阶段训练) · [部署](#部署)

## 整体架构

**离线训练**时，策略从示教中学习根据观测历史预测动作序列。**闭环控制**时，机器人只执行这段序列的前几步，策略再根据最新观测重新规划。

| 阶段 | 核心模块 | 职责 |
| --- | --- | --- |
| 定义实验 | [策略配方](dexmani_policy/configs) · [环境配置](dexmani_policy/configs/eval) | 策略决定使用哪些观测、如何生成动作。环境决定示教路径、动作空间和评测接口 |
| 构造样本 | [示教数据集](dexmani_policy/datasets/demonstration.py) · [时间窗口](dexmani_policy/datasets/windows.py) | 按示教来源划分数据，在同一回合内采样对齐的观测与动作 |
| 构建策略 | [数据准备](dexmani_policy/training/data.py) · [模型初始化](dexmani_policy/training/initialization.py) | 从示教确定动作和本体状态的维度及控制周期，按配方加载预训练组件，在训练帧上拟合所需的归一化参数 |
| 优化策略 | [Policy](dexmani_policy/agents/policies/base.py) · [Trainer](dexmani_policy/training/trainer.py) | 策略计算训练目标与损失，训练器更新参数并保存 checkpoint |
| 闭环评测 | [策略恢复](dexmani_policy/deployment.py) · [回合执行](dexmani_policy/env_runner/rollout.py) | 从 checkpoint 恢复策略，交替执行动作与更新观测，记录每个回合的结果 |

### Hand Query 如何生成动作

1. **观测编码**用[腕部和五个指尖的查询](dexmani_policy/agents/policies/hand_query_flowmatch.py)从[场景点云](dexmani_policy/agents/encoders/pointcloud)提取手物交互特征。每个指尖的触觉力只调制对应的查询。
2. **动作表示**采用每步 19 维的关节目标，其中 7 维控制手臂，12 维控制手指。
3. **动作生成**由 [DiT-X](dexmani_policy/agents/backbones/ditx.py) 根据观测特征预测速度场，[流匹配解码器](dexmani_policy/agents/decoders/flow_matching.py)从噪声逐步生成动作序列。

在时刻 `t`，Hand Query 读取 `t−1` 和 `t` 两帧观测（`n_obs_steps=2`）。训练窗口从 `t−1` 到 `t+14`（`horizon=16`），推理返回从 `t` 开始的 15 步动作。默认执行前 8 步（`n_action_steps=8`），在 `t+8` 重新规划。

## 安装与数据准备

在 Python 3.10 环境中安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再从本仓库根目录安装项目。使用最远点采样或近邻分组的点云模型还需要匹配的 PyTorch3D。

```bash
python -m pip install -r requirements.txt -e .
```

按[示教数据与视觉权重](data/README.md)准备所选任务的 Zarr 数据。离线训练无需安装模拟器。以下命令均在本仓库根目录执行。

## 训练

[训练入口](dexmani_policy/train.py)用 `--config-name` 选择[策略配方](#策略配方)，用 `task_name` 选择任务。以下示例任选一个。`RUN` 是本次实验的目录，续训和评测沿用它。新实验请换用新目录，省略 `hydra.run.dir` 则自动生成目录名。

### DexManiSim 上的 Hand Query

从 `robot_data/dexmani_sim/pour.zarr` 选取最多 100 条示教，进行 50,000 次参数更新。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 \
  hydra.run.dir="$RUN"
```

对比动作引导的场景检索时，把配方名和目录中的 `hand_query` 换成 `sar_hq`。做无触觉消融时，在训练命令后加 `agent.encoder.use_tactile=false`，保留腕部与指尖的几何查询。

### DexJoCo 上的 FlowMatch

`+eval=dexjoco_env` 同时切换训练数据和评测环境。此例读取 `robot_data/dexjoco/water_plant.zarr`，将 RGB 特征对齐到点云局部区域，用 DINOv2-Small 初始化视觉骨干。

```bash
./scripts/download_pretrained.sh
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch +eval=dexjoco_env \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

首次试跑可在训练命令后加 `+max_updates=5`，完成 5 次参数更新后保存并退出，保留原学习率计划。`$RUN/config.yaml` 记录实际训练配置，`metrics.jsonl` 记录训练指标。

```bash
python -m dexmani_policy.training.resume --run "$RUN"
```

[续训](dexmani_policy/training/resume.py)从 `checkpoints/latest.pt` 恢复模型、归一化参数、优化器和训练进度。追加 `--total-steps 150000` 可把目标改为累计 15 万次更新。若同一份示教移到新位置，用 `--zarr-path` 指定路径。

## 闭环评测与回放

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#取回结果并在本地评测)的策略实验目录。[评测入口](dexmani_policy/evaluate.py)默认读取 `$RUN/checkpoints/latest.pt`，按其中的配置构建环境。训练启用了 EMA 时，默认使用 EMA 权重。

### 运行评测

以下示例假设模拟器与本仓库位于同一父目录。选择与训练任务对应的一组命令，安装命令仅需执行一次。

**DexManiSim** 在每个评测种子下从任务的场景池中无放回抽取回合。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 使用 `rand_obj` 设置，在每个回合重置物体布局。请在 Conda 的 `policy` 环境中安装模拟器。以下示例每执行 8 步重新规划一次。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --action-steps 8 --deterministic-cudnn --skip-intermediate-observations
```

### 结果与实验对比

[默认协议](dexmani_policy/evaluation/protocol.py)对同一 checkpoint 使用评测种子 0、1、2，每个种子运行 50 回合。`$RUN/eval/<评测目录>/result_details.json` 保存评测参数、逐回合结果和汇总指标。

- `success_rate_mean` 和 `success_rate_std` 分别为各评测种子成功率的均值和样本标准差。
- `avg_steps` 是成功回合首次满足成功条件的平均步数。`avg_steps_all` 是所有回合实际执行的平均步数。

比较策略时固定示教集合、`dataset.seed` 和评测协议。要衡量训练随机性，需改变 `training.seed` 独立训练多次，再对每个模型使用相同的评测种子。

### 回放单个回合

评测时加 `--save-replay` 保存回合初始化信息和执行过的动作。[回放](dexmani_policy/replay_eval.py)在模拟器中重放这些动作，导出多视角观测到 `$EVAL_DIR/exports/`。以下用 DexManiSim 记录并回放一个回合，`EVAL_DIR` 需为新目录或空目录。

```bash
EVAL_DIR="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL_DIR"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

使用 DexJoCo 时，在两条 `python` 命令前都加上 `bash ../dexjoco/scripts/run_policy.sh`。

## 策略配方

[公共配置](dexmani_policy/configs/base/policy.yaml)定义默认时间窗口、执行步数与训练计划。表中配方名对应 `--config-name`，实现链接指向本仓库的[策略代码](dexmani_policy/agents/policies)。「两者」指 DexManiSim 和 DexJoCo。

| 配方与实现 | 适用环境 | 核心方法 | 参考 |
| --- | --- | --- | --- |
| [`hand_query`](dexmani_policy/configs/hand_query.yaml) · [实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) | DexManiSim | 用腕部与五个指尖查询场景点云，触觉力只调制对应的指尖查询 | [点云特征](dexmani_policy/agents/encoders/pointcloud/transformer.py) |
| [`sar_hq`](dexmani_policy/configs/sar_hq.yaml) · [实现](dexmani_policy/agents/policies/sar_hq_flowmatch.py) | DexManiSim | 在手部查询之外，由 DiT-X 中的动作 token 直接检索场景几何特征 | [DiT-X](dexmani_policy/agents/backbones/ditx.py) |
| [`dp`](dexmani_policy/configs/dp.yaml) · [实现](dexmani_policy/agents/policies/dp.py) | 两者 | 用 RGB 和本体状态作为条件，扩散生成动作序列 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) · [代码](https://github.com/real-stanford/diffusion_policy) |
| [`dp3`](dexmani_policy/configs/dp3.yaml) · [实现](dexmani_policy/agents/policies/dp3.py) | 两者 | 用 XYZ 点云替换 DP 的图像输入，保留本体状态和扩散模型 | [DP3](https://arxiv.org/abs/2403.03954) · [代码](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) · [实现](dexmani_policy/agents/policies/cordvip.py) | DexManiSim | 用手部与物体点云建模交互，可先用接触与协调任务预训练编码器 | [CordViP](https://arxiv.org/abs/2502.08449) · [代码](https://github.com/xuanxuanzzzii/cordvip) |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) · [实现](dexmani_policy/agents/policies/maniflow.py) | 两者 | 以 XYZRGB 逐点特征和本体状态为条件，联合学习流匹配与一致性目标 | [ManiFlow](https://arxiv.org/abs/2509.01819) · [代码](https://github.com/geyan21/ManiFlow_Policy) |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) · [实现](dexmani_policy/agents/policies/flowmatch.py) | 两者 | 融合 RGB 与点云特征，用 DiT-X 预测动作速度场 | [Flow Matching](https://arxiv.org/abs/2210.02747) · [代码](https://github.com/facebookresearch/flow_matching) |
| [`sat`](dexmani_policy/configs/sat.yaml) · [实现](dexmani_policy/agents/policies/sat.py) | 两者 | 把每个动作维度的整段轨迹编码成一个 token，学习维度间的关系 | [SAT](https://arxiv.org/abs/2603.03960) · [代码](https://github.com/XiaohanLei/SAT) |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) · [实现](dexmani_policy/agents/policies/hantoken.py) | DexJoCo | 用当前腕部与手指状态初始化查询，一次前向预测 32 步动作 | [HanToken](https://aus.bot/research/hantoken/) |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) · [实现](dexmani_policy/agents/policies/dqrise.py) | 两者 | 联合生成手臂动作和手姿排序值，通过码本恢复手指关节目标 | [DQ-RISE](https://arxiv.org/abs/2509.17450) · [代码](https://github.com/rise-policy/DQ-RISE) |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) · [实现](dexmani_policy/agents/policies/cola_flow.py) | DexJoCo | 用时序 VAE 压缩动作段，在潜空间中学习流匹配 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) |
| [`ldp_flow`](dexmani_policy/configs/ldp_flow.yaml) · [实现](dexmani_policy/agents/policies/cola_flow.py) | DexJoCo | 将点云和本体状态作为条件加入时序 VAE 编码器，再学习潜空间流匹配 | [LDP](https://arxiv.org/abs/2606.08657) |

DP、DP3 和 CordViP 共用[条件 U-Net 与 DDIM](dexmani_policy/configs/base/diffusion.yaml)。Hand Query 和 FlowMatch 共用[DiT-X 与流匹配](dexmani_policy/configs/base/ditx_flow.yaml)。DQ-RISE、CoLA-Flow 和 LDP-Flow 以 FlowMatch 为基础，改变[动作表示](dexmani_policy/agents/action_repr)。

## 两阶段训练

DQ-RISE 需要手姿码本，CoLA-Flow 和 LDP-Flow 需要时序 VAE，CordViP 的编码器预训练可选。两阶段保持示教来源顺序和 `dataset.seed` 一致。用于拟合模型或选择码本的示教都应计入训练预算，并与主策略的留出集隔离。

### DQ-RISE 手姿码本

[手姿 VQ-VAE](dexmani_policy/training/pretrain/action_repr/vqvae.py)学习单帧手指关节目标，导出 `codebook.npz`。以下示例使用 DexJoCo 的 Allegro 手。

```bash
./scripts/download_pretrained.sh
VQ_RUN=experiments/pretrain/vqvae/water_plant/run01
python -m dexmani_policy.training.pretrain.action_repr.vqvae \
  --config pretrain/action_repr/vqvae_allegro task_name=water_plant workspace.output_dir="$VQ_RUN"
RUN=experiments/dqrise/water_plant/run01
python -m dexmani_policy.train --config-name=dqrise +eval=dexjoco_env \
  task_name=water_plant initialization.codebook="$VQ_RUN/codebook.npz" hydra.run.dir="$RUN"
```

在 DexManiSim 上训练 XHand 时，将两条命令和目录中的 `water_plant` 换成 `pour`，预训练省略 `--config pretrain/action_repr/vqvae_allegro`，策略训练省略 `+eval=dexjoco_env`。[默认配方](dexmani_policy/configs/pretrain/action_repr/vqvae.yaml)从最后一轮导出码本。[vqvae_xhand](dexmani_policy/configs/pretrain/action_repr/vqvae_xhand.yaml) 则按留出示教的关节角误差选择码本。

### CoLA-Flow 与 LDP-Flow

两阶段使用相同的 DexJoCo 任务、随机化设置与训练窗口。第二阶段冻结预训练的 VAE，在潜空间中生成动作，再用 VAE 解码为动作序列。按下表成对设置 `POLICY` 和 `VAE`。

| 策略 `POLICY` | 预训练配方 `VAE` | VAE 编码器输入 |
| --- | --- | --- |
| `cola_flow` | [temporal_vae](dexmani_policy/configs/pretrain/action_repr/temporal_vae.yaml) | 动作序列 |
| `ldp_flow` | [conditional_temporal_vae](dexmani_policy/configs/pretrain/action_repr/conditional_temporal_vae.yaml) | 动作序列、点云和本体状态 |

```bash
./scripts/download_pretrained.sh
POLICY=cola_flow
VAE=temporal_vae
VAE_RUN="experiments/pretrain/$VAE/water_plant/run01"
python -m dexmani_policy.train --config-name="pretrain/action_repr/$VAE" \
  task_name=water_plant hydra.run.dir="$VAE_RUN"
RUN="experiments/$POLICY/water_plant/run01"
python -m dexmani_policy.train --config-name="$POLICY" +eval=dexjoco_env \
  task_name=water_plant initialization.action_vae="$VAE_RUN/checkpoints/latest.pt" hydra.run.dir="$RUN"
```

### CordViP 观测编码器

先[生成接触标签](data/README.md#cordvip-接触标签)，用带标签的示教[预训练编码器](dexmani_policy/training/pretrain/obs/cordvip.py)。第二阶段加载 `encoder.pt`，在原始示教上训练扩散策略。

```bash
CORD_RUN=experiments/pretrain/cordvip/pour/run01
python -m dexmani_policy.training.pretrain.obs.cordvip task_name=pour \
  dataset.max_train_episodes=100 workspace.output_dir="$CORD_RUN"
RUN=experiments/cordvip/pour/run01
python -m dexmani_policy.train --config-name=cordvip task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 \
  initialization.encoder="$CORD_RUN/encoder.pt" hydra.run.dir="$RUN"
```

## 部署

[`load_policy`](dexmani_policy/deployment.py) 接受策略实验目录或 checkpoint 文件。仿真与真机共用同一套推理接口，完整的历史观测更新逻辑见 [`EpisodeRunner.rollout`](dexmani_policy/env_runner/rollout.py)。

1. 用 `policy = load_policy(run_dir)` 加载策略。每个回合开始时调用 `policy.reset_episode(seed=episode_seed)`，按 `policy.info.observation_fields` 为每个字段保留最近 `n_obs_steps` 帧，初始历史用首帧补齐。
2. 调用 `policy.predict(history)` 得到从当前步开始的物理动作序列，形状为 `[future_steps, control_action_dim]`。
3. 按 `control_dt_s` 指定的周期执行前 `n_action_steps` 步，随执行更新观测历史，再次预测。

接入真机前，先核对 `policy.info` 中的动作模式、维度与控制周期，并确认观测和动作的坐标系、单位及关节顺序与机器人一致。
